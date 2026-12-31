/*
 * Copyright (c) 2026 T-Head Semiconductor Co., Ltd. All rights reserved.
 *
 * Permission is hereby granted, free of charge, to any person obtaining
 * a copy of this software and associated documentation files
 * (the "Software"), to deal in the Software without restriction,
 * including without limitation the rights to use, copy, modify, merge,
 * publish, distribute, sublicense, and/or sell copies of the Software,
 * and to permit persons to whom the Software is furnished to do so,
 * subject to the following conditions:
 *
 * The above copyright notice and this permission notice shall be
 * included in all copies or substantial portions of the Software.
 *
 * THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND,
 * EXPRESS OR IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF
 * MERCHANTABILITY, FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT.
 * IN NO EVENT SHALL THE AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY
 * CLAIM, DAMAGES OR OTHER LIABILITY, WHETHER IN AN ACTION OF CONTRACT,
 * TORT OR OTHERWISE, ARISING FROM, OUT OF OR IN CONNECTION WITH THE
 * SOFTWARE OR THE USE OR OTHER DEALINGS IN THE SOFTWARE.
 */

// Lower TLE pipes to PPU named barriers, with shared-memory counters when the
// hardware barrier budget is exhausted. For capacity C, full[g][s] publishes a
// stage to reader group g; empty[s] permits the writer to refill that stage.
// A full barrier counts only the writer and one reader group, since readers
// may wait in different orders. An empty barrier counts all endpoints; readers
// arrive once at initialization to make the first acquire pass.
//
// Named barriers publish completed shared-memory stores, not pending cp.async
// copies. Cross-group commits normally drain their copy group before
// publishing. A single mixed pipe can defer this until its local reader
// consumes the slot, keeping younger groups in flight. Reusing a pending slot,
// blocking on another endpoint, or leaving the writer region drains pending
// publications. Pipes used within one group use local barriers and wait for
// copies at reader_wait.
//
// Each endpoint must visit stages in order and match its peers' lifecycle
// counts. Close tags use one shared i32 per stage. Software barriers use parity
// counters: one full counter per stage and one empty counter per stage and
// reader group. Each group updates its counter once after a local barrier. Spin
// loops contain no group barrier, since warps may leave them on different
// iterations.

#include "Dialect/TritonPPUGPU/IR/Dialect.h"
#include "TritonPPUGPUTransforms/Passes.h"

#include "mlir/Dialect/Arith/IR/Arith.h"
#include "mlir/Dialect/SCF/IR/SCF.h"
#include "mlir/Dialect/Utils/StaticValueUtils.h"
#include "mlir/IR/BuiltinOps.h"
#include "mlir/IR/IRMapping.h"
#include "mlir/Interfaces/SideEffectInterfaces.h"
#include "triton/Dialect/Triton/IR/Dialect.h"
#include "triton/Dialect/TritonGPU/IR/Dialect.h"
#include "triton/Dialect/TritonNvidiaGPU/IR/Dialect.h"
#include "llvm/ADT/MapVector.h"
#include "llvm/ADT/SmallBitVector.h"
#include "llvm/Support/MathExtras.h"
#ifdef __TLE__
#include "tle/dialect/include/IR/Dialect.h"
#include "tle/dialect/include/IR/NamedBarrierIds.h"
#include "tle/dialect/include/Transforms/TransformAttrs.h"
#endif

#include <algorithm>
#include <map>
#include <optional>
#include <string>

namespace mlir {
#define GEN_PASS_DEF_TRITONPPUTLELOWERPIPE
#include "TritonPPUGPUTransforms/Passes.h.inc"

namespace {
namespace tt = triton;
namespace ttg = triton::gpu;
namespace ttng = triton::nvidia_gpu;

#ifdef __TLE__
namespace tle = triton::tle;

// The named barrier id space is defined in TLE's NamedBarrierIds.h: the TLE
// named barrier allocator treats ids at or above
// tle::kFirstVirtualNamedBarrierId as virtual and maps them to physical ids 0
// to tle::kNumPhysicalNamedBarriers - 1 at the end of the TTGIR pipeline; the
// warp specialization lowering (BarrierIndex) takes the physical ids of the
// default warp group's barrier, the switch loop, then one per partition. The
// budget of a kernel is the physical ids left after them.

// The threads that execute an op: a ttg.warp_specialize worker partition, or
// the default warps (the default region and everything outside the op).
struct Partition {
  Region *region = nullptr;

  bool operator==(const Partition &other) const {
    return region == other.region;
  }
  bool operator!=(const Partition &other) const { return !(*this == other); }
};

static Partition getPartition(Operation *op) {
  for (Region *region = op->getParentRegion(); region;) {
    Operation *parent = region->getParentOp();
    if (!parent || isa<tt::FuncOp>(parent))
      break;
    if (isa<ttg::WarpSpecializePartitionsOp>(parent))
      return {region};
    region = parent->getParentRegion();
  }
  return {};
}

static int getThreadCount(Operation *op) {
  auto module = op->getParentOfType<ModuleOp>();
  return ttg::lookupNumWarps(op) *
         ttg::TritonGPUDialect::getThreadsPerWarp(module);
}

// A value used inside a worker partition is a region argument standing for a
// capture of the enclosing ttg.warp_specialize.
static Value canonicalizeCapture(Value value) {
  while (auto arg = dyn_cast<BlockArgument>(value)) {
    auto partitions = dyn_cast_or_null<ttg::WarpSpecializePartitionsOp>(
        arg.getOwner()->getParentOp());
    if (!partitions)
      break;
    auto ws = cast<ttg::WarpSpecializeOp>(partitions->getParentOp());
    OperandRange captures = ws.getExplicitCaptures();
    if (arg.getArgNumber() >= captures.size())
      break;
    value = captures[arg.getArgNumber()];
  }
  return value;
}

// The number of loops around `op` within its ttg.warp_specialize, or within
// the function for an op outside one. Loops around a warp_specialize count
// for neither its default region nor its partitions: a pipe that hands over
// between warp groups never sits in one (checkRunsOnce), and only such pipes
// compete for hardware barriers.
static int getLoopDepth(Operation *op) {
  int depth = 0;
  for (Operation *parent = op->getParentOp();
       parent &&
       !isa<tt::FuncOp, ttg::WarpSpecializeOp, ttg::WarpSpecializePartitionsOp>(
           parent);
       parent = parent->getParentOp())
    depth += isa<scf::ForOp, scf::WhileOp>(parent);
  return depth;
}

// Prints what a pipe field denotes: its allocation and the static offsets of
// the views taken of it, outermost first. A reader in a worker partition sees
// the field through a capture, and two pipes may ring through different
// stages of one allocation. Views that keep the whole buffer (an identity
// subslice, an alias at offset 0) and views at a dynamic index add nothing.
static void printFieldKey(raw_ostream &os, Value field) {
  SmallVector<std::string> views;
  Value value = canonicalizeCapture(field);
  while (Operation *def = value.getDefiningOp()) {
    if (auto index = dyn_cast<ttg::MemDescIndexOp>(def)) {
      if (std::optional<int64_t> constant =
              getConstantIntValue(index.getIndex()))
        views.push_back("[" + std::to_string(*constant) + "]");
    } else if (auto subslice = dyn_cast<ttg::MemDescSubsliceOp>(def)) {
      if (subslice.getType().getShape() !=
          subslice.getSrc().getType().getShape()) {
        std::string offsets;
        for (int32_t offset : subslice.getOffsets())
          offsets += std::to_string(offset) + ":";
        views.push_back("[" + offsets + "]");
      }
    } else if (auto alias = dyn_cast<tle::MemDescAliasOp>(def)) {
      if (alias.getOffsetBytes())
        views.push_back("+" + std::to_string(alias.getOffsetBytes()));
    } else if (!isa<ttg::MemDescTransOp, ttg::MemDescReinterpretOp>(def)) {
      break;
    }
    value = canonicalizeCapture(def->getOperand(0));
  }
  os << value.getAsOpaquePointer();
  for (const std::string &view : llvm::reverse(views))
    os << view;
}

// Makes `value` available at `useOp`, capturing it into the enclosing worker
// partition when it is defined outside.
static Value captureForUse(Operation *useOp, Value value) {
  Partition partition = getPartition(useOp);
  if (!partition.region)
    return value;
  if (auto arg = dyn_cast<BlockArgument>(value)) {
    if (partition.region->isAncestor(arg.getOwner()->getParent()))
      return value;
  } else if (partition.region->isAncestor(
                 value.getDefiningOp()->getParentRegion())) {
    return value;
  }
  auto partitions =
      cast<ttg::WarpSpecializePartitionsOp>(partition.region->getParentOp());
  auto ws = cast<ttg::WarpSpecializeOp>(partitions->getParentOp());
  for (auto [index, capture] : llvm::enumerate(ws.getExplicitCaptures()))
    if (capture == value)
      return partition.region->getArgument(index);
  ws->insertOperands(ws.getNumOperands(), value);
  for (Region *region : ws.getPartitionRegions())
    region->addArgument(value.getType(), value.getLoc());
  return partition.region->getArgument(ws.getNumOperands() - 1);
}

static OperandRange getPipeFields(Operation *op) {
  if (auto pipe = dyn_cast<tle::PipeCreateOp>(op))
    return pipe.getFields();
  if (auto pipe = dyn_cast<tle::PipeWriterAcquireOp>(op))
    return pipe.getFields();
  if (auto pipe = dyn_cast<tle::PipeWriterCommitOp>(op))
    return pipe.getFields();
  if (auto pipe = dyn_cast<tle::PipeWriterCloseOp>(op))
    return pipe.getFields();
  if (auto pipe = dyn_cast<tle::PipeReaderWaitOp>(op))
    return pipe.getFields();
  return cast<tle::PipeReaderReleaseOp>(op).getFields();
}

static bool isPipeLifecycleOp(Operation *op) {
  return isa<tle::PipeCreateOp, tle::PipeWriterAcquireOp,
             tle::PipeWriterCommitOp, tle::PipeWriterCloseOp,
             tle::PipeReaderWaitOp, tle::PipeReaderReleaseOp>(op);
}

// The lifecycle ops of one pipe share capacity, scope, name, field names and
// fields (printFieldKey).
static std::string getPipeKey(Operation *op) {
  std::string key;
  llvm::raw_string_ostream os(key);
  os << op->getAttrOfType<IntegerAttr>("capacity").getInt() << "|";
  op->getAttr("scope").print(os);
  os << "|";
  if (Attribute name = op->getAttr("pipe_name"))
    name.print(os);
  os << "|";
  op->getAttr("field_names").print(os);
  os << "|";
  for (Value field : getPipeFields(op)) {
    printFieldKey(os, field);
    os << ",";
  }
  return key;
}

static Value i32Const(OpBuilder &builder, Location loc, int64_t value) {
  return arith::ConstantIntOp::create(builder, loc, value, 32);
}

static void createNamedBarrier(OpBuilder &builder, Location loc, int64_t id,
                               int threads, bool arrive) {
  Value idValue = i32Const(builder, loc, id);
  Value threadsValue = i32Const(builder, loc, threads);
  if (arrive)
    ttng::NamedBarrierArriveOp::create(builder, loc, idValue, threadsValue);
  else
    ttng::NamedBarrierWaitOp::create(builder, loc, idValue, threadsValue);
}

// Runs `emit` for the stage selected at runtime: directly for a constant
// stage, otherwise in an scf.index_switch with one case per stage.
static void forStage(OpBuilder &builder, Location loc, Value stage,
                     int64_t capacity,
                     llvm::function_ref<void(OpBuilder &, int64_t)> emit) {
  if (capacity == 1) {
    emit(builder, 0);
    return;
  }
  if (std::optional<int64_t> constant = getConstantIntValue(stage)) {
    emit(builder, ((*constant % capacity) + capacity) % capacity);
    return;
  }
  Value index =
      arith::IndexCastOp::create(builder, loc, builder.getIndexType(), stage);
  SmallVector<int64_t> cases;
  for (int64_t s = 0; s + 1 < capacity; ++s)
    cases.push_back(s);
  auto switchOp = scf::IndexSwitchOp::create(builder, loc, TypeRange{}, index,
                                             cases, cases.size());
  OpBuilder::InsertionGuard guard(builder);
  auto fill = [&](Region &region, int64_t s) {
    Block *block = builder.createBlock(&region);
    builder.setInsertionPointToStart(block);
    emit(builder, s);
    scf::YieldOp::create(builder, loc);
  };
  for (auto [i, s] : llvm::enumerate(cases))
    fill(switchOp.getCaseRegions()[i], s);
  fill(switchOp.getDefaultRegion(), capacity - 1);
}

struct Endpoint {
  Partition partition;
  int threads = 0;
  // A reader that runs in the writer's warp group: it is ordered after the
  // writer by the group's own barrier instead of a hand-over barrier.
  bool inWriterGroup = false;
  // Index of a reader among the readers in other groups.
  int crossGroupIndex = -1;
  // One lifecycle op of this endpoint, for the checks and diagnostics that
  // need where it runs.
  Operation *op = nullptr;
};

struct Pipe {
  tle::PipeCreateOp create;
  int64_t capacity = 0;
  bool oneShot = false;
  // Declared reader names; empty for the single default reader "".
  SmallVector<std::string> readerNames;
  // Lifecycle ops other than create, in program order.
  SmallVector<Operation *> ops;
  std::optional<Endpoint> writer;
  std::map<std::string, Endpoint> readers;
  bool hasClose = false;
  bool usesIsClosed = false;
  bool hasCpAsyncCommit = false;
  // Deepest loop nesting of the pipe's ops within their warp group.
  int loopDepth = 0;

  // Readers outside the writer's warp group take part in the hand-over
  // barriers; none means the pipe only orders accesses within one group.
  int crossGroupReaders = 0;
  // Hardware barriers: virtual named barrier ids full[g][s] =
  // fullBase + g * capacity + s for reader group g, and empty[s] =
  // emptyBase + s. Software barriers: counters full[s] = s and
  // empty[g][s] = (1 + g) * capacity + s of `softwareCounters`.
  bool softwareBarriers = false;
  int64_t fullBase = -1;
  int64_t emptyBase = -1;
  Value softwareCounters;
  // Threads of the writer, and of each reader in another group (by
  // crossGroupIndex). A full barrier counts the writer and one reader: the
  // readers wait at different points of their program, so a barrier that
  // counted all of them would make each reader wait for the others. An empty
  // barrier counts the writer and every reader, since the readers only arrive.
  int writerThreads = 0;
  SmallVector<int> readerThreads;
  int emptyThreads = 0;

  Value closeTags;
  ttg::MemDescType closeTagSlotType;
};

using PipeMap =
    llvm::MapVector<std::string, Pipe, std::map<std::string, unsigned>>;

// The pipe's name in diagnostics.
static std::string getPipeName(const Pipe &pipe) {
  if (auto name = pipe.create->getAttrOfType<StringAttr>("pipe_name"))
    return name.getValue().str();
  return "<unnamed>";
}

static Attribute getI32SharedEncoding(MLIRContext *context, int64_t rank) {
  SmallVector<unsigned> order;
  for (int64_t dim = rank - 1; dim >= 0; --dim)
    order.push_back(static_cast<unsigned>(dim));
  return ttg::SwizzledSharedEncodingAttr::get(
      context, 1, 1, 1, order, ttg::CTAEncodingAttr::getDefault(context, rank));
}

// The tag tensor type depends on the warps of the partition that accesses it.
static RankedTensorType getI32SharedTensorType(Operation *op,
                                               OpBuilder &builder,
                                               ArrayRef<int64_t> shape) {
  MLIRContext *context = op->getContext();
  auto module = op->getParentOfType<ModuleOp>();
  Attribute encoding = ttg::getDefaultBlockedEncoding(
      context, shape, ttg::lookupNumWarps(op),
      ttg::TritonGPUDialect::getThreadsPerWarp(module),
      ttg::TritonGPUDialect::getNumCTAs(module));
  return RankedTensorType::get(shape, builder.getI32Type(), encoding);
}

static Value createI32SplatTensor(OpBuilder &builder, Location loc,
                                  RankedTensorType type, bool value) {
  Value scalar = i32Const(builder, loc, value ? 1 : 0);
  return tt::SplatOp::create(builder, loc, type, scalar);
}

static void createCloseTags(OpBuilder &builder, Pipe &pipe) {
  Operation *create = pipe.create.getOperation();
  Location loc = create->getLoc();
  MLIRContext *context = create->getContext();
  auto sharedMemorySpace = ttg::SharedMemorySpaceAttr::get(context);
  auto arrayType =
      ttg::MemDescType::get({pipe.capacity, 1}, builder.getI32Type(),
                            getI32SharedEncoding(context, 2), sharedMemorySpace,
                            /*mutableMemory=*/true);
  pipe.closeTagSlotType = ttg::MemDescType::get(
      {1}, builder.getI32Type(), getI32SharedEncoding(context, 1),
      sharedMemorySpace, /*mutableMemory=*/true);
  // Clear the stages one slot at a time: this runs once per kernel, and a
  // register tensor would need a power-of-two number of stages.
  pipe.closeTags = ttg::LocalAllocOp::create(builder, loc, arrayType);
  Value init = createI32SplatTensor(
      builder, loc, getI32SharedTensorType(create, builder, {1}), false);
  for (int64_t stage = 0; stage < pipe.capacity; ++stage) {
    Value slot = ttg::MemDescIndexOp::create(
        builder, loc, pipe.closeTagSlotType, pipe.closeTags,
        i32Const(builder, loc, stage));
    ttg::LocalStoreOp::create(builder, loc, init, slot);
  }
}

static Value createCloseTagSlot(OpBuilder &builder, Location loc,
                                const Pipe &pipe, Value stage, Operation *use) {
  Value tags = captureForUse(use, pipe.closeTags);
  return ttg::MemDescIndexOp::create(builder, loc, pipe.closeTagSlotType, tags,
                                     stage);
}

static void storeCloseTag(OpBuilder &builder, Location loc, const Pipe &pipe,
                          Value stage, Operation *use) {
  Value slot = createCloseTagSlot(builder, loc, pipe, stage, use);
  Value tag = createI32SplatTensor(
      builder, loc, getI32SharedTensorType(use, builder, {1}), true);
  ttg::LocalStoreOp::create(builder, loc, tag, slot);
}

static Value loadCloseTag(OpBuilder &builder, Location loc, const Pipe &pipe,
                          Value stage, Operation *use) {
  Value slot = createCloseTagSlot(builder, loc, pipe, stage, use);
  Value tag = ttg::LocalLoadOp::create(
      builder, loc, getI32SharedTensorType(use, builder, {1}), slot);
  Value scalar = tt::UnsplatOp::create(builder, loc, builder.getI32Type(), tag);
  return arith::CmpIOp::create(builder, loc, arith::CmpIPredicate::ne, scalar,
                               i32Const(builder, loc, 0));
}

static LogicalResult recordEndpoint(std::optional<Endpoint> &endpoint,
                                    Operation *op, StringRef role) {
  Endpoint current{getPartition(op), getThreadCount(op)};
  current.op = op;
  if (!endpoint) {
    endpoint = current;
    return success();
  }
  if (endpoint->partition != current.partition)
    return op->emitOpError("pipe ")
           << role
           << " ops must run in one warp group; PPU pipes hand over "
              "between warp groups with hardware barriers";
  return success();
}

// The warp_specialize an op runs in, in its default region or in one of its
// partitions; null outside any such op. Those two kinds of region are the ones
// that run at the same time, which is what a hand-over between warp groups
// needs; getPartition() alone cannot tell the default region of an op from the
// code around it, since neither is a partition.
static Operation *getEnclosingWarpSpecialize(Operation *op) {
  return op->getParentOfType<ttg::WarpSpecializeOp>();
}

// The endpoints of a cross-group pipe hand over through barriers that count
// the threads of both groups, so the groups have to run at the same time.
static InFlightDiagnostic reportDisjointGroups(Pipe &pipe, StringRef name,
                                               Operation *ws,
                                               Operation *readerWs,
                                               const Endpoint &reader) {
  InFlightDiagnostic diag = pipe.create.emitOpError("hands over to reader '");
  diag << name << "' between warp groups that do not run at the same time;";
  diag << " every endpoint of such a pipe runs in the default region or in";
  diag << " a partition of one warp_specialize";
  diag.attachNote(ws ? ws->getLoc() : pipe.writer->op->getLoc())
      << "the writer runs here";
  diag.attachNote(readerWs ? readerWs->getLoc() : reader.op->getLoc())
      << "this reader runs here";
  return diag;
}

// An endpoint is a set of ops, and only the first one of each is recorded in
// the Endpoint, so the partition comparison in analyzePipes and the checks of
// checkRunsOnce see one writer op and one op of each reader. The default
// region of a warp_specialize and the code around it are
// both outside any partition, so an op can sit on the wrong side of the
// warp_specialize and still pass the comparison of the partitions: a commit
// after the op, whose acquire is in its default region, would be waited for by
// a reader that only finishes once the op does. Every op of the pipe has to
// run in the warp_specialize that holds the first ones.
static LogicalResult checkEveryOpInWarpSpecialize(Pipe &pipe, Operation *ws) {
  for (Operation *op : pipe.ops) {
    if (getEnclosingWarpSpecialize(op) == ws)
      continue;
    InFlightDiagnostic diag = op->emitOpError(
        "runs outside the warp_specialize that holds the other endpoints of "
        "its pipe;");
    diag << " the hand-over barriers count the threads of both groups, so"
         << " this op would wait for threads that are not running, or be"
         << " waited for by threads that cannot get past the warp_specialize";
    diag.attachNote(ws->getLoc()) << "the other endpoints run here";
    return diag;
  }
  return success();
}

// The readers of a pipe arrive once on every empty barrier before their first
// wait, and the counters of the software path are zero filled once, at the
// create. The hardware keeps that state across executions, so a pipe that
// hands over between warp groups is created, and its warp_specialize runs,
// once per kernel: neither sits inside a loop. A one_shot pipe skips the
// initial arrivals, but its counters are zero filled once all the same, and
// nothing orders a second execution of its writer after the readers of the
// first: it is held to the same rule.
static LogicalResult checkRunsOnce(Pipe &pipe) {
  auto inLoop = [](Operation *op) {
    return op->getParentOfType<LoopLikeOpInterface>() != nullptr;
  };
  // A hand-over barrier counts the threads of both groups, so both have to be
  // running: the default region and the partitions of one warp_specialize are.
  // The partitions of two of them never run at the same time, and an endpoint
  // outside the op runs before or after those regions, so in either case the
  // barrier would wait for threads that never arrive. The loop the rule below
  // looks at is the one around that single op.
  Operation *ws = getEnclosingWarpSpecialize(pipe.writer->op);
  for (auto &[name, reader] : pipe.readers) {
    if (reader.inWriterGroup)
      continue;
    Operation *readerWs = getEnclosingWarpSpecialize(reader.op);
    if (ws && readerWs == ws)
      continue;
    return reportDisjointGroups(pipe, name, ws, readerWs, reader);
  }
  if (failed(checkEveryOpInWarpSpecialize(pipe, ws)))
    return failure();
  // The create allocates the pipe's state (close tags, counters). The groups
  // share it as captures of the warp_specialize, so it has to be made before
  // the op: one made in the default region is not visible to the partitions.
  if (ws && ws->isAncestor(pipe.create.getOperation()))
    return pipe.create.emitOpError(
        "is inside the warp_specialize that its readers run in; create a pipe "
        "that hands over between warp groups before the warp_specialize, so "
        "that its state is shared by all of them");
  if (!inLoop(pipe.create) && !(ws && inLoop(ws)))
    return success();
  return pipe.create.emitOpError(
      "hands over between warp groups inside a loop; the hardware barriers "
      "and the shared-memory counters keep their state across executions, so "
      "such a pipe is created and used by a warp_specialize that runs once "
      "per kernel");
}

// The close tags are zero filled once, at the create, and nothing clears them:
// a writer that runs its close a second time finds the stage already tagged,
// and the readers of that execution see the pipe closed before their first
// wait. A close inside a loop the pipe is created outside of does exactly
// that, so it is rejected rather than lowered into a silent early exit.
static LogicalResult checkClosesOnce(Pipe &pipe) {
  for (Operation *op : pipe.ops) {
    if (!isa<tle::PipeWriterCloseOp>(op))
      continue;
    auto loop = op->getParentOfType<LoopLikeOpInterface>();
    if (!loop || loop.getOperation()->isAncestor(pipe.create.getOperation()))
      continue;
    InFlightDiagnostic diag = op->emitOpError("closes the pipe inside a loop");
    diag << " the pipe is created outside of; the close tags are written once";
    diag << " and never cleared, so a second execution would start closed";
    diag.attachNote(pipe.create.getLoc()) << "pipe created here";
    return diag;
  }
  return success();
}

static FailureOr<std::string> getReaderName(const Pipe &pipe, Operation *op) {
  std::string name;
  if (auto attr = op->getAttrOfType<StringAttr>("reader_name"))
    name = attr.getValue().str();
  if (pipe.readerNames.empty()) {
    if (!name.empty())
      return op->emitOpError("names reader '")
                 << name << "' of a pipe without declared readers",
             failure();
    return name;
  }
  if (name.empty())
    return op->emitOpError("requires reader_name because pipe was created "
                           "with explicit readers"),
           failure();
  if (!llvm::is_contained(pipe.readerNames, name))
    return op->emitOpError("names reader '")
               << name << "' that the pipe does not declare",
           failure();
  return name;
}

// Collects the pipes of the module and checks what the lowering relies on.
static LogicalResult analyzePipes(ModuleOp module, PipeMap &pipes) {
  SmallVector<Operation *> ops;
  module.walk([&](Operation *op) {
    if (isPipeLifecycleOp(op))
      ops.push_back(op);
  });
  for (Operation *op : ops) {
    if (auto create = dyn_cast<tle::PipeCreateOp>(op)) {
      Pipe &pipe = pipes[getPipeKey(op)];
      if (pipe.create) {
        InFlightDiagnostic diag = create.emitOpError(
            "duplicates an earlier pipe.create of the same capacity, scope, "
            "name and fields");
        diag.attachNote(pipe.create.getLoc()) << "earlier pipe.create";
        return diag;
      }
      pipe.create = create;
      pipe.capacity = create.getCapacity();
      if (auto oneShot = create.getOneShotAttr())
        pipe.oneShot = oneShot.getValue();
      if (auto readers = create.getReadersAttr())
        for (Attribute reader : readers)
          pipe.readerNames.push_back(cast<StringAttr>(reader).getValue().str());
    }
  }
  for (Operation *op : ops) {
    if (isa<tle::PipeCreateOp>(op))
      continue;
    auto it = pipes.find(getPipeKey(op));
    if (it == pipes.end() || !it->second.create)
      return op->emitOpError(
          "has no matching pipe.create in this function; PPU pipes must be "
          "created and used in one kernel after inlining");
    Pipe &pipe = it->second;
    pipe.ops.push_back(op);
    pipe.loopDepth = std::max(pipe.loopDepth, getLoopDepth(op));
    if (isa<tle::PipeWriterAcquireOp, tle::PipeWriterCommitOp,
            tle::PipeWriterCloseOp>(op)) {
      if (failed(recordEndpoint(pipe.writer, op, "writer")))
        return failure();
      // A one_shot pipe has no close: is_closed stays false.
      if (pipe.oneShot && isa<tle::PipeWriterCloseOp>(op))
        return op->emitOpError("does not support close on one_shot pipe");
      pipe.hasClose |= isa<tle::PipeWriterCloseOp>(op);
      pipe.hasCpAsyncCommit |= op->hasAttr(tle::kTlePipeCommitCpAsyncAttr);
      continue;
    }
    FailureOr<std::string> name = getReaderName(pipe, op);
    if (failed(name))
      return failure();
    std::optional<Endpoint> endpoint;
    if (auto found = pipe.readers.find(*name); found != pipe.readers.end())
      endpoint = found->second;
    if (failed(recordEndpoint(endpoint, op, "reader")))
      return failure();
    pipe.readers[*name] = *endpoint;
    if (auto wait = dyn_cast<tle::PipeReaderWaitOp>(op))
      pipe.usesIsClosed |= !wait.getIsClosed().use_empty();
  }

  for (auto &[key, pipe] : pipes) {
    if (!pipe.writer || pipe.readers.empty())
      return pipe.create.emitOpError(
          "needs a writer and at least one reader in this kernel");
    pipe.writerThreads = pipe.writer->threads;
    pipe.emptyThreads = pipe.writer->threads;
    for (auto &[name, reader] : pipe.readers) {
      for (auto &[otherName, other] : pipe.readers)
        if (otherName != name && other.partition == reader.partition)
          return pipe.create.emitOpError("readers '")
                 << name << "' and '" << otherName
                 << "' run in the same warp group; one reader per group";
      reader.inWriterGroup = reader.partition == pipe.writer->partition;
      if (reader.inWriterGroup)
        continue;
      reader.crossGroupIndex = pipe.crossGroupReaders++;
      pipe.readerThreads.push_back(reader.threads);
      pipe.emptyThreads += reader.threads;
    }
    if (pipe.crossGroupReaders && failed(checkRunsOnce(pipe)))
      return failure();
    if (pipe.hasClose && failed(checkClosesOnce(pipe)))
      return failure();
  }
  return success();
}

// Hardware barriers left for pipes: all of them minus the ids the warp
// specialization lowering reserves, the physical ids in use and the virtual
// ids other TLE barriers already take.
static int64_t countFreeHardwareBarriers(ModuleOp module) {
  int64_t partitions = 0;
  module.walk([&](ttg::WarpSpecializeOp ws) {
    partitions = std::max<int64_t>(partitions, ws.getPartitionRegions().size());
  });
  llvm::SmallBitVector physical(tle::kNumPhysicalNamedBarriers);
  llvm::DenseSet<int64_t> virtualIds;
  auto visit = [&](Value id) {
    std::optional<int64_t> constant = getConstantIntValue(id);
    if (!constant)
      return;
    if (*constant >= tle::kFirstVirtualNamedBarrierId)
      virtualIds.insert(*constant);
    else if (*constant >= 0)
      physical.set(*constant);
  };
  module.walk([&](Operation *op) {
    if (auto wait = dyn_cast<ttng::NamedBarrierWaitOp>(op))
      visit(wait.getBar());
    else if (auto arrive = dyn_cast<ttng::NamedBarrierArriveOp>(op))
      visit(arrive.getBar());
  });
  // Match TleAllocateNamedBarriers: without a warp_specialize, ids 0 and 1
  // are not reserved by it (its allocation starts at 1).
  if (partitions > 0)
    for (int64_t id = 0;
         id < tle::kNumWarpSpecializeReservedBarriers + partitions; ++id)
      physical.set(id);
  return tle::kNumPhysicalNamedBarriers - physical.count() - virtualIds.size();
}

static int64_t findNextVirtualBarrierId(ModuleOp module) {
  int64_t next = tle::kFirstVirtualNamedBarrierId;
  auto visit = [&](Value id) {
    if (std::optional<int64_t> constant = getConstantIntValue(id))
      next = std::max(next, *constant + 1);
  };
  module.walk([&](Operation *op) {
    if (auto wait = dyn_cast<ttng::NamedBarrierWaitOp>(op))
      visit(wait.getBar());
    else if (auto arrive = dyn_cast<ttng::NamedBarrierArriveOp>(op))
      visit(arrive.getBar());
  });
  return next;
}

#ifdef __FLAGTREE_COMMON_IR__
static Operation *previousNonPureOp(Operation *op) {
  Operation *prev = op->getPrevNode();
  while (prev && !prev->getNumRegions() && isMemoryEffectFree(prev))
    prev = prev->getPrevNode();
  return prev;
}

// A copy may hand off its wait only when it fills the exact stage published by
// this commit and no intervening operation can observe its pending writes.
static void handOffCommonIRCopies(Pipe &pipe) {
  for (Operation *op : pipe.ops) {
    auto commit = dyn_cast<tle::PipeWriterCommitOp>(op);
    if (!commit)
      continue;
    Operation *cursor = commit;
    while (auto wait =
               dyn_cast_or_null<ttg::AsyncWaitOp>(previousNonPureOp(cursor))) {
      if (!wait->hasAttr(tle::kPPUCommonIRCopyWaitAttr) || wait.getNum() != 0 ||
          !wait.getRetToken().use_empty() || wait.getAsyncToken().size() != 1)
        break;
      auto group =
          wait.getAsyncToken().front().getDefiningOp<ttg::AsyncCommitGroupOp>();
      if (!group || group != previousNonPureOp(wait) ||
          !group.getAsyncToken().hasOneUse() || group.getInputTokens().empty())
        break;
      Operation *firstCopy = group;
      bool matchesStage =
          llvm::all_of(llvm::reverse(group.getInputTokens()), [&](Value token) {
            auto copy = token.getDefiningOp<ttg::AsyncCopyGlobalToLocalOp>();
            if (!copy || copy != previousNonPureOp(firstCopy) ||
                !token.hasOneUse())
              return false;
            auto slot = copy.getResult().getDefiningOp<ttg::MemDescIndexOp>();
            if (!slot || slot.getIndex() != commit.getStage() ||
                !llvm::is_contained(commit.getFields(), slot.getSrc()))
              return false;
            firstCopy = copy;
            return true;
          });
      if (!matchesStage)
        break;
      // The existing pipe lowering commits the copy group and completes it
      // when the stage is published or its local reader consumes it.
      commit->setAttr(tle::kTlePipeCommitCpAsyncAttr,
                      UnitAttr::get(commit.getContext()));
      pipe.hasCpAsyncCommit = true;
      wait.erase();
      group.erase();
      cursor = firstCopy;
    }
  }
}
#endif

// A pipe with a reader in its writer's warp group can complete its copies when
// that reader reaches a slot, leaving the younger groups in flight. Keep the
// queue in SSA registers, and drain it before blocking on another endpoint or
// reusing a pending slot. Limit this to one pipe and structured control flow:
// unrelated copy groups and arbitrary region control flow need a joint
// copy-group analysis. `reason` says why a pipe completes its copies at the
// commit instead.
static Region *getDeferredWriterRegion(Pipe &pipe, size_t numPipes,
                                       std::string &reason) {
  if (!pipe.hasCpAsyncCommit) {
    reason = "the pipe commits do not publish cp.async copies";
    return nullptr;
  }
  if (numPipes != 1) {
    reason = "the kernel has " + std::to_string(numPipes) +
             " pipes; only the single pipe of a kernel defers its waits";
    return nullptr;
  }
  if (pipe.capacity < 2 || pipe.capacity > 4) {
    reason = "capacity " + std::to_string(pipe.capacity) + " is not 2 to 4";
    return nullptr;
  }
  if (pipe.oneShot || pipe.hasClose) {
    reason = "one_shot pipes and closed pipes complete their copies at the "
             "commit";
    return nullptr;
  }
  if (llvm::none_of(pipe.readers, [](const auto &item) {
        return item.second.inWriterGroup;
      })) {
    reason = "no reader runs in the writer's warp group";
    return nullptr;
  }
  Region *region = nullptr;
  for (Operation *op : pipe.ops) {
    if (getPartition(op) != pipe.writer->partition)
      continue;
    if (isa<tle::PipeWriterCommitOp>(op) &&
        !op->hasAttr(tle::kTlePipeCommitCpAsyncAttr)) {
      reason = "a commit publishes no cp.async copies";
      return nullptr;
    }
    Region *candidate = op->getParentRegion();
    while (isa<scf::ForOp, scf::IfOp>(candidate->getParentOp()))
      candidate = candidate->getParentOp()->getParentRegion();
    if (region && candidate != region) {
      reason = "the writer's lifecycle ops span more than one structured "
               "region";
      return nullptr;
    }
    region = candidate;
  }
  if (!region || !region->hasOneBlock()) {
    reason = "the writer region is not a single block";
    return nullptr;
  }
  Operation *unsupported = nullptr;
  region->walk([&](Operation *op) {
    if ((op->getNumRegions() && !isa<scf::ForOp, scf::IfOp>(op)) ||
        isa<ttg::AsyncCommitGroupOp, ttg::AsyncWaitOp, tt::CallOp,
            tt::ElementwiseInlineAsmOp>(op) ||
        isa<tt::AIULoadOp, tt::ppu_gpu::AsyncAIUCopyGlobalToLocalOp>(op) ||
        op->hasAttr("tt.load.async")) {
      unsupported = op;
      return WalkResult::interrupt();
    }
    return WalkResult::advance();
  });
  if (unsupported) {
    reason =
        ("the writer region contains " + unsupported->getName().getStringRef())
            .str();
    return nullptr;
  }
  return region;
}

class PipeLowering {
public:
  PipeLowering(Pipe &pipe) : pipe(pipe) {}

  void lowerCreate() {
    Operation *create = pipe.create.getOperation();
    OpBuilder builder(create);
    if (pipe.hasClose || (pipe.usesIsClosed && !pipe.oneShot))
      createCloseTags(builder, pipe);
    if (!pipe.crossGroupReaders)
      return;
    if (pipe.softwareBarriers) {
      createSoftwareCounters(builder);
      return;
    }
    if (pipe.oneShot)
      return;
    // Every stage starts empty: the readers arrive once on each empty barrier
    // before their first wait, which lets the writer's first acquire pass.
    for (auto &[name, reader] : pipe.readers) {
      if (reader.inWriterGroup)
        continue;
      if (reader.partition.region)
        builder.setInsertionPointToStart(&reader.partition.region->front());
      else
        builder.setInsertionPointAfter(create);
      for (int64_t stage = 0; stage < pipe.capacity; ++stage)
        createNamedBarrier(builder, create->getLoc(),
                           barrierId(/*full=*/false, stage, 0),
                           barrierThreads(/*full=*/false, 0),
                           /*arrive=*/true);
    }
  }

  void lower(Operation *op) {
    OpBuilder builder(op);
    Location loc = op->getLoc();
    currentOp = op;
    currentPhase = Value();
    if (auto acquire = dyn_cast<tle::PipeWriterAcquireOp>(op))
      currentPhase = acquire.getPhase();
    else if (auto close = dyn_cast<tle::PipeWriterCloseOp>(op))
      currentPhase = close.getPhase();
    else if (auto wait = dyn_cast<tle::PipeReaderWaitOp>(op))
      currentPhase = wait.getPhase();
    if (auto acquire = dyn_cast<tle::PipeWriterAcquireOp>(op)) {
      if (!pipe.oneShot)
        waitEmpty(builder, loc, acquire.getStage());
    } else if (auto commit = dyn_cast<tle::PipeWriterCommitOp>(op)) {
      commitCopies(builder, loc, op);
      publish(builder, loc, commit.getStage());
    } else if (auto close = dyn_cast<tle::PipeWriterCloseOp>(op)) {
      waitEmpty(builder, loc, close.getStage());
      storeCloseTag(builder, loc, pipe, close.getStage(), op);
      publish(builder, loc, close.getStage());
    } else if (auto wait = dyn_cast<tle::PipeReaderWaitOp>(op)) {
      waitFull(builder, loc, wait.getStage(), readerOf(op));
      if (!wait.getIsClosed().use_empty()) {
        Value isClosed =
            pipe.oneShot
                ? arith::ConstantIntOp::create(builder, loc, 0, 1).getResult()
                : loadCloseTag(builder, loc, pipe, wait.getStage(), op);
        wait.getIsClosed().replaceAllUsesWith(isClosed);
      }
    } else if (auto release = dyn_cast<tle::PipeReaderReleaseOp>(op)) {
      if (!pipe.oneShot && !readerOf(op).inWriterGroup)
        forStage(builder, loc, release.getStage(), pipe.capacity,
                 [&](OpBuilder &b, int64_t s) {
                   arrive(b, loc, /*full=*/false, s,
                          readerOf(op).crossGroupIndex);
                 });
    }
    op->erase();
  }

  void lowerDeferred(Region &region) {
    bool savedDeferred = deferredWait;
    deferredWait = true;
    std::string reason;
    if (lowerRegularSchedule(region, reason)) {
      deferredWait = savedDeferred;
      return;
    }
    pipe.create.emitRemark()
        << "pipe '" << getPipeName(pipe)
        << "' tracks its pending stages in a queue: " << reason;
    OpBuilder builder(&region.front(), region.front().begin());
    Location loc = pipe.create.getLoc();
    Pending pending{i32Const(builder, loc, 0), i32Const(builder, loc, 0)};
    pending = lowerDeferredBlock(region.front(), pending);
    Operation *end = region.front().getTerminator();
    builder.setInsertionPoint(end);
    drainIfPending(builder, end, pending);
    deferredWait = savedDeferred;
  }

private:
  // Guarding a second schedule can outweigh the saved queue control for small
  // four-stage transfers. Require at least 16 payload bytes per writer thread
  // at that capacity; smaller queues also benefit on narrow transfers.
  bool shouldSpecializeFifo() {
    if (pipe.capacity < 4)
      return true;
    uint64_t bits = 0;
    for (Value field : pipe.create.getFields()) {
      auto type = cast<ttg::MemDescType>(field.getType());
      if (!isa<IntegerType, FloatType>(type.getElementType()))
        return false;
      uint64_t fieldBits = type.getElementType().getIntOrFloatBitWidth();
      for (int64_t dim : type.getShape().drop_front())
        fieldBits = llvm::SaturatingMultiply(fieldBits, uint64_t(dim));
      bits = llvm::SaturatingAdd(bits, fieldBits);
    }
    return bits >= uint64_t(pipe.writerThreads) * 128;
  }

  // Recognize a bounded prefetch followed by consume/refill in FIFO order.
  // The loop bounds prove every committed stage is consumed exactly once, so
  // its wait distance needs no dynamic queue or slot-membership checks.
  // `reason` says what the writer region lacks when it keeps the queue.
  bool lowerRegularSchedule(Region &region, std::string &reason) {
    if (!shouldSpecializeFifo()) {
      reason = "four-stage transfers of fewer than 16 payload bytes per "
               "writer thread keep the queue";
      return false;
    }
    SmallVector<scf::ForOp> loops;
    for (Operation &op : region.front())
      if (auto loop = dyn_cast<scf::ForOp>(op))
        loops.push_back(loop);
    if (region.front().getTerminator()->getNumOperands() || loops.size() != 2) {
      reason = "the writer region must be a prefetch loop followed by a "
               "consume loop";
      return false;
    }
    auto prefetch = loops[0], consume = loops[1];
    reason = "the prefetch loop must run min(n, depth) signed iterations "
             "from 0 with a constant depth of 1 to the capacity, the consume "
             "loop n";
    for (auto loop : loops)
      if (loop.getUnsignedCmp() ||
          getConstantIntValue(loop.getLowerBound()) != 0 ||
          getConstantIntValue(loop.getStep()) != 1)
        return false;
    auto bound = prefetch.getUpperBound().getDefiningOp<arith::MinSIOp>();
    if (!bound)
      return false;
    Value limit = consume.getUpperBound();
    if (!limit.getType().isInteger(32))
      return false;
    Value depthValue =
        bound.getLhs() == limit ? bound.getRhs() : bound.getLhs();
    auto depth = getConstantIntValue(depthValue);
    if ((bound.getLhs() != limit && bound.getRhs() != limit) || !depth ||
        *depth < 1 || *depth > pipe.capacity)
      return false;

    SmallVector<Operation *> endpoints;
    for (Operation *op : pipe.ops)
      if (getPartition(op) == pipe.writer->partition)
        endpoints.push_back(op);
    if (endpoints.size() != 6) {
      reason = "the writer must acquire and commit once in each loop and "
               "wait and release once in the consume loop";
      return false;
    }
    tle::PipeWriterAcquireOp initialAcquire, refillAcquire;
    tle::PipeWriterCommitOp initialCommit, refillCommit;
    tle::PipeReaderWaitOp readerWait;
    tle::PipeReaderReleaseOp readerRelease;
    for (Operation *op : endpoints) {
      if (auto acquire = dyn_cast<tle::PipeWriterAcquireOp>(op)) {
        if (op->getBlock() == prefetch.getBody())
          initialAcquire = acquire;
        else
          refillAcquire = acquire;
      } else if (auto commit = dyn_cast<tle::PipeWriterCommitOp>(op)) {
        if (op->getBlock() == prefetch.getBody())
          initialCommit = commit;
        else
          refillCommit = commit;
      } else if (auto wait = dyn_cast<tle::PipeReaderWaitOp>(op))
        readerWait = wait;
      else if (auto release = dyn_cast<tle::PipeReaderReleaseOp>(op))
        readerRelease = release;
    }
    reason = "the consume loop body must wait, release, then refill under "
             "if (position + depth < n), in that order";
    if (!initialAcquire || !initialCommit || !refillAcquire || !refillCommit ||
        !readerWait || !readerRelease ||
        readerWait->getBlock() != consume.getBody() ||
        readerRelease->getBlock() != consume.getBody() ||
        &readerOf(readerWait) != &readerOf(readerRelease))
      return false;
    auto refill = dyn_cast<scf::IfOp>(refillAcquire->getParentOp());
    if (!refill || refill->getBlock() != consume.getBody() ||
        refillAcquire->getBlock() != &refill.getThenRegion().front() ||
        refillCommit->getBlock() != refillAcquire->getBlock() ||
        !initialAcquire->isBeforeInBlock(initialCommit) ||
        !refillAcquire->isBeforeInBlock(refillCommit) ||
        !readerWait->isBeforeInBlock(readerRelease) ||
        !readerRelease->isBeforeInBlock(refill))
      return false;
    auto condition = refill.getCondition().getDefiningOp<arith::CmpIOp>();
    if (!condition || condition.getPredicate() != arith::CmpIPredicate::slt ||
        condition.getRhs() != limit)
      return false;
    Value next = condition.getLhs();
    auto increment = next.getDefiningOp<arith::AddIOp>();
    if (!increment || !((increment.getLhs() == consume.getInductionVar() &&
                         getConstantIntValue(increment.getRhs()) == depth) ||
                        (increment.getRhs() == consume.getInductionVar() &&
                         getConstantIntValue(increment.getLhs()) == depth)))
      return false;
    auto matchesStage = [&](Value stage, Value position) {
      if (auto rem = stage.getDefiningOp<arith::RemSIOp>())
        return rem.getLhs() == position &&
               getConstantIntValue(rem.getRhs()) == pipe.capacity;
      if (auto mask = stage.getDefiningOp<arith::AndIOp>())
        return llvm::isPowerOf2_64(pipe.capacity) &&
               mask.getLhs() == position &&
               getConstantIntValue(mask.getRhs()) == pipe.capacity - 1;
      return false;
    };
    if (!matchesStage(initialAcquire.getStage(), prefetch.getInductionVar()) ||
        !matchesStage(initialCommit.getStage(), prefetch.getInductionVar()) ||
        !matchesStage(readerWait.getStage(), consume.getInductionVar()) ||
        !matchesStage(readerRelease.getStage(), consume.getInductionVar()) ||
        !matchesStage(refillAcquire.getStage(), next) ||
        !matchesStage(refillCommit.getStage(), next)) {
      reason = "the stage operands must be the position modulo the capacity";
      return false;
    }

    Operation *unsafe = nullptr;
    region.walk([&](Operation *op) {
      if ((op->getNumRegions() && op != prefetch && op != consume &&
           op != refill) ||
          isa<ttng::NamedBarrierWaitOp, tt::AtomicRMWOp, tt::AtomicCASOp>(op) ||
          (isa<tt::LoadOp>(op) && cast<tt::LoadOp>(op).getIsVolatile())) {
        unsafe = op;
        return WalkResult::interrupt();
      }
      if (isa<ttg::AsyncCopyGlobalToLocalOp>(op)) {
        auto acquire = op->getBlock() == prefetch.getBody() ? initialAcquire
                                                            : refillAcquire;
        auto commit =
            op->getBlock() == prefetch.getBody() ? initialCommit : refillCommit;
        if (op->getBlock() != acquire->getBlock() ||
            !acquire->isBeforeInBlock(op) || !op->isBeforeInBlock(commit)) {
          unsafe = op;
          return WalkResult::interrupt();
        }
      }
      return WalkResult::advance();
    });
    if (unsafe) {
      reason =
          ("the writer region contains " + unsafe->getName().getStringRef() +
           " outside the schedule's acquire..commit ranges or control "
           "flow")
              .str();
      return false;
    }

    // The refill expression is signed i32 addition. Above this bound it may
    // wrap, so preserve the general lowering instead of assuming small inputs.
    OpBuilder guardBuilder(prefetch);
    Location guardLoc = prefetch.getLoc();
    Value bounded = arith::CmpIOp::create(
        guardBuilder, guardLoc, arith::CmpIPredicate::sle, limit,
        i32Const(guardBuilder, guardLoc, INT32_MAX - *depth));
    auto schedules =
        scf::IfOp::create(guardBuilder, guardLoc, TypeRange{}, bounded, true);
    Block &fast = schedules.getThenRegion().front();
    Block &general = schedules.getElseRegion().front();
    IRMapping mapping;
    SmallVector<Operation *> suffix;
    for (Operation *op = prefetch; !op->hasTrait<OpTrait::IsTerminator>();
         op = op->getNextNode())
      suffix.push_back(op);
    OpBuilder fallback(general.getTerminator());
    for (Operation *op : suffix)
      fallback.clone(*op, mapping);
    for (Operation *op : suffix)
      op->moveBefore(fast.getTerminator());
    // No publications precede the prefetch, and the fast schedule consumes
    // each committed group once. The fallback retains the original queue,
    // reuse checks, blocking-operation drains and exit drain.
    OpBuilder pendingBuilder(&general, general.begin());
    Pending pending{i32Const(pendingBuilder, guardLoc, 0),
                    i32Const(pendingBuilder, guardLoc, 0)};
    pending = lowerDeferredBlock(general, pending);
    pendingBuilder.setInsertionPoint(general.getTerminator());
    drainIfPending(pendingBuilder, general.getTerminator(), pending);

    OpBuilder b(readerWait);
    Location loc = readerWait.getLoc();
    Value remaining =
        arith::SubIOp::create(b, loc, limit, consume.getInductionVar());
    remaining = arith::SubIOp::create(b, loc, remaining, i32Const(b, loc, 1));
    Value keep =
        arith::MinSIOp::create(b, loc, remaining, i32Const(b, loc, *depth - 1));
    waitCopies(b, loc, keep, *depth);
    currentOp = readerWait;
    publish(b, loc, readerWait.getStage());
    for (auto loop : loops)
      loop->setAttr("tt.num_stages", b.getI32IntegerAttr(1));
    for (Operation *op : endpoints) {
      if (isa<tle::PipeWriterCommitOp>(op)) {
        b.setInsertionPoint(op);
        ttg::AsyncCommitGroupOp::create(
            b, op->getLoc(), ttg::AsyncTokenType::get(b.getContext()),
            ValueRange{});
        op->erase();
      } else
        lower(op);
    }
    return true;
  }

  // Up to four stages, packed into two bits each, oldest in the low bits.
  struct Pending {
    Value count;
    Value stages;
  };

  Value queueStage(OpBuilder &b, Location loc, Pending pending, int index) {
    Value bits = pending.stages;
    if (index)
      bits = arith::ShRUIOp::create(b, loc, bits, i32Const(b, loc, 2 * index));
    return arith::AndIOp::create(b, loc, bits, i32Const(b, loc, 3));
  }

  Value queueContains(OpBuilder &b, Location loc, Pending pending,
                      Value stage) {
    Value found = arith::ConstantIntOp::create(b, loc, 0, 1);
    for (int i = 0; i < pipe.capacity; ++i) {
      Value occupied =
          arith::CmpIOp::create(b, loc, arith::CmpIPredicate::sgt,
                                pending.count, i32Const(b, loc, i));
      Value matches =
          arith::CmpIOp::create(b, loc, arith::CmpIPredicate::eq,
                                queueStage(b, loc, pending, i), stage);
      found = arith::OrIOp::create(
          b, loc, found, arith::AndIOp::create(b, loc, occupied, matches));
    }
    return found;
  }

  // Emit only constant wait counts, as required by cp.async.wait_group.
  void waitCopies(OpBuilder &b, Location loc, Value keep, int64_t counts = 0) {
    forStage(b, loc, keep, counts ? counts : pipe.capacity,
             [&](OpBuilder &nested, int64_t n) {
               auto wait = ttg::AsyncWaitOp::create(
                   nested, loc, ttg::AsyncTokenType::get(b.getContext()),
                   ValueRange{}, nested.getI32IntegerAttr(n));
               // The queue crosses structured joins through scalar registers
               // rather than async tokens. updateWaits cannot reconstruct its
               // distance.
               wait->setAttr(tle::kTlePipeWaitAttr, nested.getUnitAttr());
             });
  }

  // Complete every pending group and publish its slot, oldest first.
  Pending drain(OpBuilder &b, Operation *anchor, Pending pending) {
    Location loc = anchor->getLoc();
    currentOp = anchor;
    Value none = i32Const(b, loc, 0);
    waitCopies(b, loc, none);
    auto loop =
        scf::ForOp::create(b, loc, none, pending.count, i32Const(b, loc, 1),
                           ValueRange{pending.stages});
    {
      OpBuilder::InsertionGuard guard(b);
      b.setInsertionPointToStart(loop.getBody());
      Value stages = loop.getRegionIterArgs()[0];
      Value stage = arith::AndIOp::create(b, loc, stages, i32Const(b, loc, 3));
      publish(b, loc, stage);
      Value rest = arith::ShRUIOp::create(b, loc, stages, i32Const(b, loc, 2));
      scf::YieldOp::create(b, loc, ValueRange{rest});
    }
    return {none, loop.getResult(0)};
  }

  template <typename Emit>
  Pending conditionally(OpBuilder &b, Operation *anchor, Value condition,
                        Pending pending, Emit emit) {
    Location loc = anchor->getLoc();
    auto branch = scf::IfOp::create(
        b, loc, TypeRange{b.getI32Type(), b.getI32Type()}, condition, true);
    {
      OpBuilder::InsertionGuard guard(b);
      b.setInsertionPointToStart(&branch.getThenRegion().front());
      Pending next = emit(b, pending);
      scf::YieldOp::create(b, loc, ValueRange{next.count, next.stages});
      b.setInsertionPointToStart(&branch.getElseRegion().front());
      scf::YieldOp::create(b, loc, ValueRange{pending.count, pending.stages});
    }
    return {branch.getResult(0), branch.getResult(1)};
  }

  Pending drainIfPending(OpBuilder &b, Operation *anchor, Pending pending) {
    Value nonempty =
        arith::CmpIOp::create(b, anchor->getLoc(), arith::CmpIPredicate::ne,
                              pending.count, i32Const(b, anchor->getLoc(), 0));
    return conditionally(
        b, anchor, nonempty, pending,
        [&](OpBuilder &nested, Pending p) { return drain(nested, anchor, p); });
  }

  Pending consume(OpBuilder &b, Operation *anchor, Pending pending,
                  Value stage) {
    Location loc = anchor->getLoc();
    Value nonempty = arith::CmpIOp::create(b, loc, arith::CmpIPredicate::ne,
                                           pending.count, i32Const(b, loc, 0));
    Value oldest = arith::CmpIOp::create(b, loc, arith::CmpIPredicate::eq,
                                         queueStage(b, loc, pending, 0), stage);
    Value ready = arith::AndIOp::create(b, loc, nonempty, oldest);
    auto branch = scf::IfOp::create(
        b, loc, TypeRange{b.getI32Type(), b.getI32Type()}, ready, true);
    {
      OpBuilder::InsertionGuard guard(b);
      b.setInsertionPointToStart(&branch.getThenRegion().front());
      Value younger =
          arith::SubIOp::create(b, loc, pending.count, i32Const(b, loc, 1));
      waitCopies(b, loc, younger);
      currentOp = anchor;
      publish(b, loc, stage);
      Value rest =
          arith::ShRUIOp::create(b, loc, pending.stages, i32Const(b, loc, 2));
      scf::YieldOp::create(b, loc, ValueRange{younger, rest});
      b.setInsertionPointToStart(&branch.getElseRegion().front());
      Value found = queueContains(b, loc, pending, stage);
      Pending next = conditionally(b, anchor, found, pending,
                                   [&](OpBuilder &nested, Pending p) {
                                     return drain(nested, anchor, p);
                                   });
      scf::YieldOp::create(b, loc, ValueRange{next.count, next.stages});
    }
    return {branch.getResult(0), branch.getResult(1)};
  }

  Pending lowerDeferredBlock(Block &block, Pending pending) {
    // getDeferredWriterRegion leaves closed pipes to the general path.
    assert(!pipe.hasClose &&
           "a closed pipe completes its copies at the commit");
    SmallVector<Operation *> original;
    for (Operation &op : block.without_terminator())
      original.push_back(&op);
    for (Operation *op : original) {
      OpBuilder b(op);
      Location loc = op->getLoc();
      currentOp = op;
      if (auto loop = dyn_cast<scf::ForOp>(op)) {
        SmallVector<Value> init(loop.getInitArgs());
        init.append({pending.count, pending.stages});
        auto replacement =
            scf::ForOp::create(b, loc, loop.getLowerBound(),
                               loop.getUpperBound(), loop.getStep(), init,
                               /*bodyBuilder=*/nullptr, loop.getUnsignedCmp());
        replacement->setAttrs(loop->getAttrs());
        // This explicit schedule owns the writer's copy groups. Later automatic
        // pipelining must not insert untracked groups between them.
        replacement->setAttr("tt.num_stages", b.getI32IntegerAttr(1));
        replacement.getBody()->erase();
        replacement.getRegion().getBlocks().splice(
            replacement.getRegion().getBlocks().begin(),
            loop.getRegion().getBlocks());
        replacement.getBody()->addArgument(b.getI32Type(), loc);
        replacement.getBody()->addArgument(b.getI32Type(), loc);
        auto args = replacement.getRegionIterArgs();
        Pending next = lowerDeferredBlock(*replacement.getBody(),
                                          {args[args.size() - 2], args.back()});
        replacement.getBody()->getTerminator()->insertOperands(
            loop.getNumResults(), ValueRange{next.count, next.stages});
        loop.replaceAllUsesWith(
            replacement.getResults().take_front(loop.getNumResults()));
        pending = {replacement.getResults()[loop.getNumResults()],
                   replacement.getResults().back()};
        loop.erase();
      } else if (auto branch = dyn_cast<scf::IfOp>(op)) {
        SmallVector<Type> types(branch.getResultTypes());
        types.append({b.getI32Type(), b.getI32Type()});
        auto replacement =
            scf::IfOp::create(b, loc, types, branch.getCondition(), true);
        replacement->setAttrs(branch->getAttrs());
        replacement.getThenRegion().takeBody(branch.getThenRegion());
        if (!branch.getElseRegion().empty())
          replacement.getElseRegion().takeBody(branch.getElseRegion());
        else {
          OpBuilder::InsertionGuard guard(b);
          b.setInsertionPointToStart(&replacement.getElseRegion().front());
          scf::YieldOp::create(b, loc);
        }
        for (Region *region :
             {&replacement.getThenRegion(), &replacement.getElseRegion()}) {
          Pending next = lowerDeferredBlock(region->front(), pending);
          region->front().getTerminator()->insertOperands(
              branch.getNumResults(), ValueRange{next.count, next.stages});
        }
        branch.replaceAllUsesWith(
            replacement.getResults().take_front(branch.getNumResults()));
        pending = {replacement.getResults()[branch.getNumResults()],
                   replacement.getResults().back()};
        branch.erase();
      } else if (auto acquire = dyn_cast<tle::PipeWriterAcquireOp>(op)) {
        Value reused = queueContains(b, loc, pending, acquire.getStage());
        pending = conditionally(
            b, op, reused, pending,
            [&](OpBuilder &nested, Pending p) { return drain(nested, op, p); });
        lower(op);
      } else if (auto commit = dyn_cast<tle::PipeWriterCommitOp>(op)) {
        ttg::AsyncCommitGroupOp::create(
            b, loc, ttg::AsyncTokenType::get(b.getContext()), ValueRange{});
        Value shift =
            arith::MulIOp::create(b, loc, pending.count, i32Const(b, loc, 2));
        Value stageBits =
            arith::ShLIOp::create(b, loc, commit.getStage(), shift);
        pending = {
            arith::AddIOp::create(b, loc, pending.count, i32Const(b, loc, 1)),
            arith::OrIOp::create(b, loc, pending.stages, stageBits)};
        op->erase();
      } else if (auto wait = dyn_cast<tle::PipeReaderWaitOp>(op)) {
        pending = consume(b, op, pending, wait.getStage());
        lower(op);
      } else if (isa<tle::PipeReaderReleaseOp>(op)) {
        lower(op);
      } else if (isa<ttng::NamedBarrierWaitOp, tt::AtomicRMWOp,
                     tt::AtomicCASOp>(op) ||
                 (isa<tt::LoadOp>(op) &&
                  cast<tt::LoadOp>(op).getIsVolatile())) {
        // The op may block on another warp group, which may be waiting for a
        // pending stage: complete and publish the queue first.
        op->emitRemark() << "completes the pending cp.async copies of pipe '"
                         << getPipeName(pipe) << "' before this operation";
        pending = drainIfPending(b, op, pending);
      }
    }
    return pending;
  }

  const Endpoint &readerOf(Operation *op) {
    std::string name;
    if (auto attr = op->getAttrOfType<StringAttr>("reader_name"))
      name = attr.getValue().str();
    return pipe.readers.at(name);
  }

  // Before the writer refills a stage: wait for its readers to release it. A
  // reader in the writer's group released it in program order.
  void waitEmpty(OpBuilder &builder, Location loc, Value stage) {
    if (pipe.oneShot)
      return;
    if (!pipe.crossGroupReaders) {
      ttg::LocalBarrierOp::create(builder, loc);
      return;
    }
    // The readers released the previous use of the stage; its generation has
    // the parity of this acquire's phase.
    forStage(builder, loc, stage, pipe.capacity, [&](OpBuilder &b, int64_t s) {
      wait(b, loc, /*full=*/false, s, /*readerIndex=*/0,
           /*invertPhase=*/false);
    });
  }

  // A stage written by cp.async is committed as one copy group, which the
  // writer drains before it publishes (the hardware barrier only covers the
  // warp's completed shared-memory stores). When only the writer's own group
  // reads the stage, it drains the group at its wait instead, so that the
  // copies of later stages stay in flight meanwhile.
  void commitCopies(OpBuilder &builder, Location loc, Operation *commit) {
    if (!commit->hasAttr(tle::kTlePipeCommitCpAsyncAttr))
      return;
    auto tokenType = ttg::AsyncTokenType::get(builder.getContext());
    Value group =
        ttg::AsyncCommitGroupOp::create(builder, loc, tokenType, ValueRange{});
    if (pipe.crossGroupReaders) {
      auto wait =
          ttg::AsyncWaitOp::create(builder, loc, tokenType, ValueRange{group},
                                   builder.getI32IntegerAttr(0));
      wait->setAttr(tle::kTlePipeWaitAttr, builder.getUnitAttr());
    }
  }

  // After the writer filled a stage: let the readers in other groups go. Each
  // reader group has its own full barrier; software barriers share one counter.
  void publish(OpBuilder &builder, Location loc, Value stage) {
    if (!pipe.crossGroupReaders)
      return;
    forStage(builder, loc, stage, pipe.capacity, [&](OpBuilder &b, int64_t s) {
      if (pipe.softwareBarriers) {
        arrive(b, loc, /*full=*/true, s, /*readerIndex=*/0);
        return;
      }
      for (int reader = 0; reader < pipe.crossGroupReaders; ++reader)
        arrive(b, loc, /*full=*/true, s, reader);
    });
  }

  // Before a reader uses a stage: wait for the writer to publish it. In the
  // writer's group that is the group's barrier, after the group's own copies
  // when nobody drained them at the commit.
  void waitFull(OpBuilder &builder, Location loc, Value stage,
                const Endpoint &reader) {
    if (reader.inWriterGroup) {
      if (pipe.hasCpAsyncCommit && !pipe.crossGroupReaders && !deferredWait)
        ttg::AsyncWaitOp::create(builder, loc,
                                 ttg::AsyncTokenType::get(builder.getContext()),
                                 ValueRange{}, builder.getI32IntegerAttr(0));
      ttg::LocalBarrierOp::create(builder, loc);
      return;
    }
    // The writer published this use of the stage: one generation beyond the
    // parity of the wait's phase.
    forStage(builder, loc, stage, pipe.capacity, [&](OpBuilder &b, int64_t s) {
      wait(b, loc, /*full=*/true, s, reader.crossGroupIndex,
           /*invertPhase=*/true);
    });
  }

  // The hardware barrier of a stage: full[reader group][stage] (the writer
  // arrives, that reader group synchronizes) or empty[stage] (every reader
  // group arrives, the writer synchronizes).
  int64_t barrierId(bool full, int64_t stage, int readerIndex) {
    if (full)
      return pipe.fullBase + readerIndex * pipe.capacity + stage;
    return pipe.emptyBase + stage;
  }

  // A full barrier counts the writer and one reader group, so a reader never
  // waits for the other readers, which reach their waits in a different order.
  // An empty barrier counts the writer and every reader group.
  int barrierThreads(bool full, int readerIndex) {
    if (full)
      return pipe.writerThreads + pipe.readerThreads[readerIndex];
    return pipe.emptyThreads;
  }

  // Arrival of the current op's group on full[reader group][stage] (the
  // writer) or on empty[stage] (the reader group `readerIndex`).
  void arrive(OpBuilder &b, Location loc, bool full, int64_t stage,
              int readerIndex) {
    if (!pipe.softwareBarriers) {
      createNamedBarrier(b, loc, barrierId(full, stage, readerIndex),
                         barrierThreads(full, readerIndex), /*arrive=*/true);
      return;
    }
    if (full)
      readerIndex = -1;
    // The group's accesses to the stage are complete before the counter
    // advances: the group barrier orders the group's own warps, and the
    // release of the update orders this warp's accesses to the stage before
    // the counter becomes visible to the other group. A scalar atomic executes
    // once per group, not per thread.
    ttg::LocalBarrierOp::create(b, loc);
    MLIRContext *ctx = b.getContext();
    tt::AtomicRMWOp::create(
        b, loc, b.getI32Type(), tt::RMWOpAttr::get(ctx, tt::RMWOp::ADD),
        counterPointer(b, loc, full, stage, readerIndex), i32Const(b, loc, 1),
        /*mask=*/Value(),
        tt::MemSemanticAttr::get(ctx, tt::MemSemantic::RELEASE),
        tt::MemSyncScopeAttr::get(ctx, tt::MemSyncScope::CTA));
  }

  // Wait until full[stage], or every empty[stage] counter, reaches the
  // generation whose parity is the current op's phase (inverted for full,
  // which the writer advances once before the readers' first wait).
  void wait(OpBuilder &b, Location loc, bool full, int64_t stage,
            int readerIndex, bool invertPhase) {
    if (!pipe.softwareBarriers) {
      createNamedBarrier(b, loc, barrierId(full, stage, readerIndex),
                         barrierThreads(full, readerIndex), /*arrive=*/false);
      return;
    }
    // Each warp leaves the spin loop after its own number of iterations, so the
    // loop must not contain a group barrier. This barrier settles, before the
    // loop, the shared-memory hazards of the counters (their zero fill, the
    // group's own counter updates) that the barrier analysis would otherwise
    // resolve with a barrier in front of the load inside the loop.
    //
    // No fence follows the loop. The peer's stage accesses completed before
    // its counter advanced (the group barrier and the release in arrive), and
    // this warp's accesses to the stage are control dependent on the counter
    // value: the loop exits on the value the volatile load returned, and the
    // load is a shared-memory access that the compiler does not reorder with
    // the accesses after the loop. This rests on the order of one warp's
    // shared-memory accesses, as the shared-memory fence of the hardware
    // barriers (BarrierUtility.h) does, and on the SDK's cp.async and tsm
    // counter model, which the PPU runtime tests of the software-barrier
    // pipes cover (test_pipe_software_barrier_fallback and the three-group
    // topology); the SDK documents no memory model to cite.
    ttg::LocalBarrierOp::create(b, loc);
    Value wanted = arith::ExtUIOp::create(b, loc, b.getI32Type(), currentPhase);
    if (invertPhase)
      wanted = arith::XOrIOp::create(b, loc, wanted, i32Const(b, loc, 1));
    int counters = full ? 1 : pipe.crossGroupReaders;
    for (int index = 0; index < counters; ++index) {
      Value counter = counterPointer(b, loc, full, stage, full ? -1 : index);
      auto whileOp = scf::WhileOp::create(b, loc, TypeRange{}, ValueRange{});
      OpBuilder::InsertionGuard guard(b);
      Block *before = b.createBlock(&whileOp.getBefore());
      b.setInsertionPointToStart(before);
      Value current = tt::LoadOp::create(
          b, loc, counter, tt::CacheModifier::NONE, tt::EvictionPolicy::NORMAL,
          /*isVolatile=*/true);
      Value parity =
          arith::AndIOp::create(b, loc, current, i32Const(b, loc, 1));
      Value pending = arith::CmpIOp::create(b, loc, arith::CmpIPredicate::ne,
                                            parity, wanted);
      scf::ConditionOp::create(b, loc, pending, ValueRange{});
      Block *after = b.createBlock(&whileOp.getAfter());
      b.setInsertionPointToStart(after);
      scf::YieldOp::create(b, loc);
    }
  }

  // The zeroed counters, allocated where the pipe is created.
  void createSoftwareCounters(OpBuilder &builder) {
    Operation *create = pipe.create.getOperation();
    Location loc = create->getLoc();
    MLIRContext *context = create->getContext();
    int64_t counters =
        (pipe.oneShot ? 1 : 1 + pipe.crossGroupReaders) * pipe.capacity;
    int64_t size = llvm::PowerOf2Ceil(counters);
    auto type = ttg::MemDescType::get(
        {size}, builder.getI32Type(), getI32SharedEncoding(context, 1),
        ttg::SharedMemorySpaceAttr::get(context), /*mutableMemory=*/true);
    Value zeros = createI32SplatTensor(
        builder, loc, getI32SharedTensorType(create, builder, {size}), false);
    pipe.softwareCounters =
        ttg::LocalAllocOp::create(builder, loc, type, zeros);
  }

  int64_t counterIndex(bool full, int64_t stage, int readerIndex) {
    return (full ? 0 : (1 + readerIndex) * pipe.capacity) + stage;
  }

  // The counter as a scalar shared-memory pointer.
  Value counterPointer(OpBuilder &b, Location loc, bool full, int64_t stage,
                       int readerIndex) {
    Value counters = captureForUse(currentOp, pipe.softwareCounters);
    return tle::LocalPointersOp::create(
        b, loc, tt::PointerType::get(b.getI32Type(), 3), counters,
        ValueRange{i32Const(b, loc, counterIndex(full, stage, readerIndex))});
  }

  Pipe &pipe;
  // The op being lowered and its phase operand (acquire, close, wait).
  Operation *currentOp = nullptr;
  Value currentPhase;
  // While lowering a deferred writer region the pending queue owns the
  // cp.async waits, so an in-writer-group reader wait only synchronizes the
  // group and must not emit a second wait for all groups.
  bool deferredWait = false;
};
#endif // __TLE__

class TritonPPUTleLowerPipe
    : public impl::TritonPPUTleLowerPipeBase<TritonPPUTleLowerPipe> {
public:
  using impl::TritonPPUTleLowerPipeBase<
      TritonPPUTleLowerPipe>::TritonPPUTleLowerPipeBase;

  void runOnOperation() override {
#ifdef __TLE__
    ModuleOp module = getOperation();
    PipeMap pipes;
    if (failed(analyzePipes(module, pipes))) {
      signalPassFailure();
      return;
    }
#ifdef __FLAGTREE_COMMON_IR__
    for (auto &[key, pipe] : pipes)
      handOffCommonIRCopies(pipe);
    module.walk([](ttg::AsyncWaitOp wait) {
      wait->removeAttr(tle::kPPUCommonIRCopyWaitAttr);
    });
#endif
    if (pipes.empty())
      return;

    int64_t nextId = findNextVirtualBarrierId(module);
    int64_t freeBarriers = countFreeHardwareBarriers(module);
    SmallVector<Pipe *> byPriority;
    for (auto &[key, pipe] : pipes)
      byPriority.push_back(&pipe);
    llvm::stable_sort(byPriority, [](const Pipe *a, const Pipe *b) {
      return a->loopDepth > b->loopDepth;
    });
    for (Pipe *pipePtr : byPriority) {
      Pipe &pipe = *pipePtr;
      if (!pipe.crossGroupReaders)
        continue;
      // One full barrier per stage and reader group, one empty barrier per
      // stage.
      int64_t fullBarriers = pipe.crossGroupReaders * pipe.capacity;
      int64_t needed = fullBarriers + (pipe.oneShot ? 0 : pipe.capacity);
      if (needed > freeBarriers) {
        pipe.softwareBarriers = true;
        pipe.create.emitRemark()
            << "pipe '" << getPipeName(pipe)
            << "' synchronizes through shared-memory counters: it needs "
            << needed << " hardware barriers and " << freeBarriers
            << " are free";
        continue;
      }
      freeBarriers -= needed;
      pipe.fullBase = nextId;
      nextId += fullBarriers;
      if (!pipe.oneShot) {
        pipe.emptyBase = nextId;
        nextId += pipe.capacity;
      }
    }

    for (auto &[key, pipe] : pipes) {
      PipeLowering lowering(pipe);
      lowering.lowerCreate();
      std::string reason;
      if (Region *writer =
              getDeferredWriterRegion(pipe, pipes.size(), reason)) {
        SmallVector<Operation *> remote;
        for (Operation *op : pipe.ops)
          if (!writer->isAncestor(op->getParentRegion()))
            remote.push_back(op);
        lowering.lowerDeferred(*writer);
        for (Operation *op : remote)
          lowering.lower(op);
      } else {
        // The writer completes each stage's copies at its commit
        // (commitCopies), so nothing of the next stage is in flight meanwhile.
        if (pipe.hasCpAsyncCommit && pipe.crossGroupReaders)
          pipe.create.emitRemark()
              << "pipe '" << getPipeName(pipe)
              << "' completes its cp.async copies at every commit: " << reason;
        for (Operation *op : pipe.ops)
          lowering.lower(op);
      }
      // The handle is virtual on PPU: every op of the pipe is a barrier or a
      // counter by now. A warp_specialize that captured the handle to hand it
      // to its writer partition still lists it as an operand, and the
      // partition reads it nowhere after the lowering. Give that operand a
      // value of its own so that the create does not outlive its use.
      Value handle = pipe.create.getIdentity();
      if (!handle.use_empty()) {
        for (Operation *user : handle.getUsers())
          assert(isa<ttg::WarpSpecializeOp>(user) &&
                 "a pipe op outlived its lowering");
        OpBuilder builder(pipe.create);
        Value unused =
            arith::ConstantIntOp::create(builder, pipe.create.getLoc(), 0, 32)
                .getResult();
        handle.replaceAllUsesWith(unused);
      }
      pipe.create.erase();
    }
#endif
  }
};

} // namespace
} // namespace mlir
