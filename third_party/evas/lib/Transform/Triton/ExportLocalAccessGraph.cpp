// Copyright 2025-     FlagOS Contributors
// SPDX-License-Identifier: MIT
// Export only the data-independent address/mask slice. The runtime evaluates
// this bounded integer graph; it never executes the kernel's numerical body.
#include "evas/Support/CompilerLimits.h"
#include "evas/Transform/Triton/Passes.h"
#include "mlir/Dialect/Arith/IR/Arith.h"
#include "mlir/Dialect/SCF/IR/SCF.h"
#include "mlir/IR/BuiltinOps.h"
#include "mlir/Interfaces/CallInterfaces.h"
#include "triton/Dialect/Triton/IR/Dialect.h"
#include "llvm/ADT/DenseMap.h"
#include "llvm/ADT/StringSet.h"
#include "llvm/Support/FileSystem.h"
#include "llvm/Support/FormatVariadic.h"
#include "llvm/Support/JSON.h"
#include "llvm/Support/raw_ostream.h"

namespace mlir::triton::evas {
namespace {
class LocalAccessGraph {
public:
  explicit LocalAccessGraph(triton::FuncOp entry) : entry(entry) {}

  llvm::json::Object exportGraph() {
    llvm::json::Array accesses;
    this->entry.walk([&](Operation *op) {
      // Standalone CLI runs may inspect uninlined or atomic IR directly; reject
      // side-effecting ops explicitly instead of emitting a vacuously empty
      // `supported: true` access graph.
      if (isa<CallOpInterface>(op)) {
        this->reject(
            "function calls are not supported by local access analysis");
        return;
      }
      if (isa<triton::AtomicRMWOp, triton::AtomicCASOp>(op)) {
        this->reject("atomic memory operations are not supported by local "
                     "access analysis");
        return;
      }
      bool load = isa<triton::LoadOp>(op);
      if (!load && !isa<triton::StoreOp>(op))
        return;
      auto pointer = this->pointer(op->getOperand(0));
      int mask = -1;
      if (auto value = load ? cast<triton::LoadOp>(op).getMask()
                            : cast<triton::StoreOp>(op).getMask())
        mask = this->expression(value);
      llvm::json::Array contexts;
      SmallVector<Operation *> parents;
      for (Operation *parent = op->getParentOp(); parent != this->entry;
           parent = parent->getParentOp())
        parents.push_back(parent);
      for (Operation *parent : llvm::reverse(parents)) {
        if (auto loop = dyn_cast<scf::ForOp>(parent)) {
          contexts.push_back(llvm::json::Object{
              {"kind", "for"},
              {"id", this->loopId(parent)},
              {"lower", this->expression(loop.getLowerBound())},
              {"upper", this->expression(loop.getUpperBound())},
              {"step", this->expression(loop.getStep())}});
        } else if (auto branch = dyn_cast<scf::IfOp>(parent)) {
          Operation *child = op;
          while (child->getParentOp() != parent)
            child = child->getParentOp();
          contexts.push_back(llvm::json::Object{
              {"kind", "if"},
              {"condition", this->expression(branch.getCondition())},
              {"then", child->getParentRegion() == &branch.getThenRegion()}});
        } else {
          this->reject("unsupported memory control flow");
        }
      }
      accesses.push_back(llvm::json::Object{{"argument", pointer.first},
                                            {"offset", pointer.second},
                                            {"mask", mask},
                                            {"write", !load},
                                            {"contexts", std::move(contexts)}});
    });
    llvm::json::Object result{{"supported", this->reason.empty()},
                              {"reason", this->reason}};
    if (this->reason.empty()) {
      llvm::json::Array elementBytes;
      for (Type type : this->entry.getArgumentTypes()) {
        auto pointer = dyn_cast<triton::PointerType>(type);
        Type element = pointer ? pointer.getPointeeType() : Type();
        elementBytes.push_back(element && element.isIntOrFloat()
                                   ? (element.getIntOrFloatBitWidth() + 7) / 8
                                   : 0);
      }
      result["element_bytes"] = std::move(elementBytes);
      result["nodes"] = std::move(this->nodes);
      result["accesses"] = std::move(accesses);
    }
    return result;
  }

private:
  int reject(StringRef reason) {
    if (this->reason.empty())
      this->reason = reason.str();
    return -1;
  }

  int loopId(Operation *op) {
    auto found = this->loops.find(op);
    if (found != this->loops.end())
      return found->second;
    int id = this->loops.size();
    this->loops[op] = id;
    return id;
  }

  int append(llvm::json::Object node, Type type, bool offset = false) {
    llvm::json::Array shape;
    Type element = type;
    if (auto tensor = dyn_cast<RankedTensorType>(type)) {
      if (!tensor.hasStaticShape() ||
          tensor.getNumElements() >
              triton::evas::limits::kMaxAddressTensorElements)
        return this->reject(
            "address tensor exceeds the bounded analysis limit");
      for (int64_t dim : tensor.getShape())
        shape.push_back(dim);
      element = tensor.getElementType();
    }
    auto integer = dyn_cast<IntegerType>(element);
    if (!offset && (!integer || integer.getWidth() > 64))
      return this->reject("non-integer address dependency");
    node["shape"] = std::move(shape);
    node["bits"] = offset ? 64 : integer.getWidth();
    int id = this->nodes.size();
    this->nodes.push_back(std::move(node));
    return id;
  }

  int expression(Value value) {
    if (auto found = this->values.find(value); found != this->values.end())
      return found->second;
    int id = this->buildExpression(value);
    this->values[value] = id;
    return id;
  }

  int buildExpression(Value value) {
    if (auto arg = dyn_cast<BlockArgument>(value)) {
      if (arg.getOwner() == &this->entry.getBody().front())
        return this->append(
            llvm::json::Object{{"op", "arg"}, {"index", arg.getArgNumber()}},
            value.getType());
      if (auto loop = dyn_cast<scf::ForOp>(arg.getOwner()->getParentOp())) {
        if (value == loop.getInductionVar())
          return this->append(
              llvm::json::Object{{"op", "iv"}, {"index", this->loopId(loop)}},
              value.getType());
      }
      return this->reject("loop-carried or unknown address dependency");
    }
    Operation *op = value.getDefiningOp();
    if (!op || op->getNumResults() != 1)
      return this->reject("unsupported address producer");
    if (auto constant = dyn_cast<arith::ConstantOp>(op)) {
      llvm::json::Object node{{"op", "const"}};
      if (auto integer = dyn_cast<IntegerAttr>(constant.getValue())) {
        node["value"] = integer.getValue().getBitWidth() == 1
                            ? int64_t(integer.getValue().getZExtValue())
                            : integer.getInt();
      } else if (auto dense =
                     dyn_cast<DenseIntElementsAttr>(constant.getValue())) {
        if (!dense.isSplat())
          return this->reject("non-splat integer constant");
        auto element = dense.getSplatValue<APInt>();
        node["value"] = element.getBitWidth() == 1
                            ? int64_t(element.getZExtValue())
                            : element.getSExtValue();
      } else {
        return this->reject("address depends on non-integer constant");
      }
      return this->append(std::move(node), value.getType());
    }
    if (auto pid = dyn_cast<triton::GetProgramIdOp>(op))
      return this->append(
          llvm::json::Object{{"op", "pid"}, {"axis", int(pid.getAxis())}},
          value.getType());
    if (auto grid = dyn_cast<triton::GetNumProgramsOp>(op))
      return this->append(
          llvm::json::Object{{"op", "grid"}, {"axis", int(grid.getAxis())}},
          value.getType());
    StringRef name = op->getName().getStringRef();
    static const llvm::StringSet<> supported = {
        "arith.addi",   "arith.subi",     "arith.muli",    "arith.divsi",
        "arith.remsi",  "arith.minsi",    "arith.maxsi",   "arith.cmpi",
        "arith.andi",   "arith.ori",      "arith.extsi",   "arith.extui",
        "arith.trunci", "arith.select",   "tt.make_range", "tt.splat",
        "tt.broadcast", "tt.expand_dims", "tt.reshape",    "tt.trans"};
    if (!supported.contains(name))
      return this->reject("data-dependent or unsupported address operation: " +
                          name.str());
    llvm::json::Array args;
    for (Value operand : op->getOperands())
      args.push_back(this->expression(operand));
    llvm::json::Object node{{"op", name.str()}, {"args", std::move(args)}};
    if (auto cmp = dyn_cast<arith::CmpIOp>(op))
      node["predicate"] =
          arith::stringifyCmpIPredicate(cmp.getPredicate()).str();
    if (auto range = dyn_cast<triton::MakeRangeOp>(op)) {
      node["start"] = range.getStart();
      node["end"] = range.getEnd();
    }
    attachShapeAttrs(op, node);
    return this->append(std::move(node), value.getType());
  }

  static void attachShapeAttrs(Operation *op, llvm::json::Object &node) {
    if (auto expand = dyn_cast<triton::ExpandDimsOp>(op))
      node["axis"] = expand.getAxis();
    if (auto trans = dyn_cast<triton::TransOp>(op)) {
      llvm::json::Array order;
      for (int32_t dim : trans.getOrder())
        order.push_back(dim);
      node["order"] = std::move(order);
    }
  }

  std::pair<int, int> pointer(Value value) {
    if (auto arg = dyn_cast<BlockArgument>(value)) {
      if (arg.getOwner() == &this->entry.getBody().front())
        return {int(arg.getArgNumber()),
                this->append(llvm::json::Object{{"op", "const"}, {"value", 0}},
                             value.getType(), true)};
      this->reject("loop-carried pointer");
      return {-1, -1};
    }
    Operation *op = value.getDefiningOp();
    if (!op || op->getNumOperands() == 0) {
      this->reject("unknown pointer producer");
      return {-1, -1};
    }
    if (!isa<triton::AddPtrOp, triton::SplatOp, triton::BroadcastOp,
             triton::ExpandDimsOp, triton::ReshapeOp, triton::TransOp>(op)) {
      this->reject("unsupported pointer transformation");
      return {-1, -1};
    }
    auto source = this->pointer(op->getOperand(0));
    llvm::json::Array args{source.second};
    bool isAddPtr = isa<triton::AddPtrOp>(op);
    if (isAddPtr)
      args.push_back(this->expression(op->getOperand(1)));
    llvm::json::Object node{
        {"op", isAddPtr ? "arith.addi" : op->getName().getStringRef().str()},
        {"args", std::move(args)}};
    attachShapeAttrs(op, node);
    return {source.first, this->append(std::move(node), value.getType(), true)};
  }

  triton::FuncOp entry;
  llvm::DenseMap<Value, int> values;
  llvm::DenseMap<Operation *, int> loops;
  llvm::json::Array nodes;
  std::string reason;
};

struct ExportLocalAccessGraphPass
    : PassWrapper<ExportLocalAccessGraphPass, OperationPass<ModuleOp>> {
  MLIR_DEFINE_EXPLICIT_INTERNAL_INLINE_TYPE_ID(ExportLocalAccessGraphPass)
  ExportLocalAccessGraphPass() = default;
  ExportLocalAccessGraphPass(const ExportLocalAccessGraphPass &other)
      : PassWrapper(other) {}
  Option<std::string> output{*this, "output",
                             llvm::cl::desc("Access graph JSON output")};
  StringRef getArgument() const final { return "evas-export-local-access"; }
  StringRef getDescription() const final {
    return "Export bounded, data-independent Triton access expressions";
  }
  void runOnOperation() override {
    std::error_code error;
    llvm::raw_fd_ostream stream(this->output, error, llvm::sys::fs::OF_Text);
    if (error) {
      this->getOperation().emitError("cannot write access graph: ")
          << error.message();
      this->signalPassFailure();
      return;
    }
    stream << exportLocalAccessGraph(getOperation());
  }
};
} // namespace

std::string exportLocalAccessGraph(ModuleOp module) {
  SmallVector<triton::FuncOp> entries;
  for (auto fn : module.getOps<triton::FuncOp>())
    if (!fn.isPrivate() && !fn.isExternal())
      entries.push_back(fn);
  llvm::json::Object result{{"supported", false},
                            {"reason", "expected one public entry"}};
  if (entries.size() == 1)
    result = LocalAccessGraph(entries.front()).exportGraph();
  return llvm::formatv("{0:2}\n", llvm::json::Value(std::move(result))).str();
}

void registerExportLocalAccessGraphPass() {
  PassRegistration<ExportLocalAccessGraphPass>();
}
} // namespace mlir::triton::evas
