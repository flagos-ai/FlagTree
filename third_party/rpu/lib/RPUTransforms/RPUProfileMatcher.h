#pragma once

#include "RPUPlan/IR/Dialect.h"
#include "RPUPlanModel.h"
#include "RPUProfileContract.h"
#include "RPUTTIRPatternMatcher.h"
#include "mlir/Dialect/Arith/IR/Arith.h"
#include "mlir/Dialect/SCF/IR/SCF.h"
#include "mlir/IR/BuiltinOps.h"
#include "triton/Dialect/Triton/IR/Dialect.h"
#include "llvm/ADT/ArrayRef.h"
#include "llvm/ADT/DenseSet.h"
#include "llvm/ADT/StringExtras.h"
#include "llvm/ADT/StringRef.h"
#include <cstdint>
#include <optional>
#include <string>
#include <vector>

namespace mlir {
namespace rpu {

// Family-specific graph recognition contracts. Both recognizers are declared
// here so that Plan construction, emitters and the verifier share one surface;
// the data they consume (packed layout/ABI rows) also lives in this header.

namespace packed_compat {

// One row set per recognised layout/ABI contract. This is the single data
// source for the packed FlashAttention compatibility path: recognizers and
// Plan builders read these rows instead of hard-coding profile constants.
// The order of rows is the recognition contract and must stay stable.
// One row set per recognised layout/ABI contract. This is the single data
// source for the packed FlashAttention compatibility path: recognizers and
// Plan builders read these rows instead of hard-coding profile constants.
// The order of rows is the recognition contract and must stay stable.

struct RequiredAttr {
  unsigned arg;
  llvm::StringRef name;
  int64_t value;
};
inline constexpr RequiredAttr abiRequired[] = {
    {2, "tt.rpu.fa_abi_kind", 2},
    {3, "tt.rpu.fa_abi_kind", 2},
    {6, "tt.rpu.fa_abi_kind", 3},
    {7, "tt.rpu.fa_abi_kind", 3},
};
inline constexpr RequiredAttr namedLayoutRequired[] = {
    {2, "tt.rpu.fa_prepacked_layout", 1},
    {3, "tt.rpu.fa_prepacked_layout", 2},
};
inline constexpr RequiredAttr familyRequired[] = {
    {0, "tt.rpu.fa_profile", 1},        {0, "tt.rpu.fa_batch", 1},
    {0, "tt.rpu.fa_seq_q", 512},        {0, "tt.rpu.fa_seq_k", 512},
    {0, "tt.rpu.fa_head_dim", 128},     {0, "tt.rpu.fa_q_heads", 16},
    {0, "tt.rpu.fa_kv_heads", 8},       {0, "tt.rpu.fa_cores", 8},
    {0, "tt.rpu.fa_block_q", 128},      {0, "tt.rpu.fa_block_kv", 128},
    {0, "tt.rpu.fa_grid_x", 4},         {0, "tt.rpu.fa_grid_y", 2},
    {0, "tt.rpu.fa_warps_per_core", 8}, {0, "tt.rpu.fa_causal", 1},
    {0, "tt.rpu.fa_no_scale", 1},       {0, "tt.rpu.fa_cache_len", 0},
};
inline constexpr RequiredAttr packed_aRequired[] = {
    {0, "tt.rpu.fa_profile", 2},         {0, "tt.rpu.fa_batch", 3},
    {0, "tt.rpu.fa_seq_q", 768},         {0, "tt.rpu.fa_seq_k", 256},
    {0, "tt.rpu.fa_head_dim", 80},       {0, "tt.rpu.fa_logical_head_dim", 72},
    {0, "tt.rpu.fa_per_image_ctx", 256}, {0, "tt.rpu.fa_q_heads", 16},
    {0, "tt.rpu.fa_kv_heads", 16},       {0, "tt.rpu.fa_cores", 8},
    {0, "tt.rpu.fa_block_q", 128},       {0, "tt.rpu.fa_block_kv", 256},
    {0, "tt.rpu.fa_grid_x", 6},          {0, "tt.rpu.fa_grid_y", 2},
    {0, "tt.rpu.fa_warps_per_core", 8},  {0, "tt.rpu.fa_causal", 0},
    {0, "tt.rpu.fa_no_scale", 0},        {0, "tt.rpu.fa_cache_len", 0},
};
inline constexpr RequiredAttr packed_bRequired[] = {
    {0, "tt.rpu.fa_profile", 3},
    {0, "tt.rpu.fa_batch", 1},
    {0, "tt.rpu.fa_seq_q", 400},
    {0, "tt.rpu.fa_seq_k", 800},
    {0, "tt.rpu.fa_head_dim", 256},
    {0, "tt.rpu.fa_logical_head_dim", 256},
    {0, "tt.rpu.fa_q_heads", 8},
    {0, "tt.rpu.fa_kv_heads", 8},
    {0, "tt.rpu.fa_logical_kv_heads", 1},
    {0, "tt.rpu.fa_cores", 8},
    {0, "tt.rpu.fa_block_q", 128},
    {0, "tt.rpu.fa_block_kv", 80},
    {0, "tt.rpu.fa_grid_x", 4},
    {0, "tt.rpu.fa_grid_y", 1},
    {0, "tt.rpu.fa_warps_per_core", 8},
    {0, "tt.rpu.fa_causal", 0},
    {0, "tt.rpu.fa_no_scale", 0},
    {0, "tt.rpu.fa_mask_kind", 2},
    {0, "tt.rpu.fa_tail_q", 16},
    {0, "tt.rpu.fa_s_qry_acc", 400},
    {0, "tt.rpu.fa_cache_len", 0},
    {2, "tt.rpu.fa_descriptor_layout", 3},
    {3, "tt.rpu.fa_descriptor_layout", 4},
};
inline constexpr RequiredAttr packed_cRequired[] = {
    {0, "tt.rpu.fa_profile", 4},
    {0, "tt.rpu.fa_batch", 1},
    {0, "tt.rpu.fa_seq_q", 50},
    {0, "tt.rpu.fa_physical_seq_q", 64},
    {0, "tt.rpu.fa_seq_k", 850},
    {0, "tt.rpu.fa_mask_physical_k", 864},
    {0, "tt.rpu.fa_head_dim", 256},
    {0, "tt.rpu.fa_logical_head_dim", 256},
    {0, "tt.rpu.fa_q_heads", 8},
    {0, "tt.rpu.fa_kv_heads", 8},
    {0, "tt.rpu.fa_logical_kv_heads", 1},
    {0, "tt.rpu.fa_cores", 8},
    {0, "tt.rpu.fa_block_q", 64},
    {0, "tt.rpu.fa_block_kv", 176},
    {0, "tt.rpu.fa_grid_x", 1},
    {0, "tt.rpu.fa_grid_y", 1},
    {0, "tt.rpu.fa_warps_per_core", 8},
    {0, "tt.rpu.fa_causal", 0},
    {0, "tt.rpu.fa_no_scale", 0},
    {0, "tt.rpu.fa_mask_kind", 2},
    {0, "tt.rpu.fa_tail_q", 14},
    {0, "tt.rpu.fa_tail_k", 14},
    {0, "tt.rpu.fa_s_qry_acc", 800},
    {0, "tt.rpu.fa_cache_len", 800},
    {2, "tt.rpu.fa_descriptor_layout", 3},
    {3, "tt.rpu.fa_descriptor_layout", 4},
};

struct FlashAttentionOperands {
  TraceAnchor anchor;
  RPUProfileContract contract;
  int64_t profile = 0;
  int64_t batch = 0;
  int64_t seqQ = 0;
  int64_t seqK = 0;
  int64_t physicalSeqQ = 0;
  int64_t maskPhysicalK = 0;
  int64_t headDim = 0;
  int64_t logicalHeadDim = 0;
  int64_t perImageCtx = 0;
  int64_t qHeads = 0;
  int64_t kvHeads = 0;
  int64_t logicalKvHeads = 0;
  int64_t cores = 0;
  int64_t blockQ = 0;
  int64_t blockKV = 0;
  int64_t gridX = 0;
  int64_t gridY = 0;
  int64_t warpsPerCore = 0;
  int64_t cacheLen = 0;
  int64_t maskKind = 0;
  int64_t tailQ = 0;
  int64_t tailK = 0;
  bool causal = false;
  bool noScale = false;
  bool online = false;
  int64_t out = -1;
  int64_t q = -1;
  int64_t k = -1;
  int64_t v = -1;
  int64_t mask = -1;
  int64_t sQryAcc = -1;
  int64_t kScratch = -1;
  int64_t vScratch = -1;
};
FailureOr<FlashAttentionOperands> recognizeFlashAttention(triton::FuncOp);
RPUPlan makeFlashAttentionPlan(triton::FuncOp, const FlashAttentionOperands &);
FailureOr<std::string> emitFlashAttentionProgram(plan::KernelOp,
                                                 const RPUPlan &);
// Profile id -> required attribute rows. Recognition reads this table instead
// of branching on individual profile numbers; adding a layout means adding a
// row, not another if-chain.
struct ProfileRequiredRow {
  int64_t profile;
  bool namedLayout;
  llvm::ArrayRef<RequiredAttr> required;
};

inline constexpr ProfileRequiredRow kProfileRequiredRows[] = {
    {1, true, llvm::ArrayRef<RequiredAttr>(familyRequired)},
    {2, true, llvm::ArrayRef<RequiredAttr>(packed_aRequired)},
    {3, false, llvm::ArrayRef<RequiredAttr>(packed_bRequired)},
    {4, false, llvm::ArrayRef<RequiredAttr>(packed_cRequired)},
};

// Operand/layout shape of each accepted packed FA profile. Recognition and Plan
// construction read this row instead of branching on profile numbers.
struct PackedLayoutRow {
  int64_t profile, batch, seqQ, seqK, physicalSeqQ, maskPhysicalK, headDim,
      logicalHeadDim, perImageCtx, qHeads, kvHeads, logicalKvHeads, blockQ,
      blockKV, gridX, gridY, cacheLen, maskKind, tailQ, tailK;
  bool causal, noScale;
};

inline constexpr PackedLayoutRow kPackedLayoutRows[] = {
    {1, 1,   512, 512, 512, 512, 128, 128, 0, 16,   8,
     8, 128, 128, 4,   2,   0,   1,   0,   0, true, true},
    {2,  3,   768, 256, 768, 256, 80, 72, 256, 16,    16,
     16, 128, 256, 6,   2,   0,   0,  0,  0,   false, false},
    {3, 1,   400, 800, 400, 800, 256, 256, 0, 8,     8,
     1, 128, 80,  4,   1,   0,   2,   16,  0, false, false},
    {4, 1,  50,  850, 64, 864, 256, 256, 0,  8,     8,
     1, 64, 176, 1,   1,  800, 2,   14,  14, false, false},
};

} // namespace packed_compat

// ParallelLinear semantic matcher: proves the complete Triton value/address
// graph before a packed-PL Plan may be built or emitted.
namespace pl_detail {
// Exact symbolic lane expressions, not sampled fixture evaluation. Broadcast
// and expand_dims transport symbolic coordinates; unsupported ops fail closed.
using E = std::string;
inline bool integer(const E &s, int64_t &v) {
  return !s.empty() && !llvm::StringRef(s).getAsInteger(10, v);
}
inline E num(int64_t v) { return std::to_string(v); }
inline E op(E name, E a, E b) {
  if (a.empty() || b.empty())
    return {};
  int64_t x, y;
  if (integer(a, x) && integer(b, y)) {
    int64_t value;
    if (name == "+")
      return __builtin_add_overflow(x, y, &value) ? E{} : num(value);
    if (name == "*")
      return __builtin_mul_overflow(x, y, &value) ? E{} : num(value);
    if (name == "/" && y)
      return num(x / y);
    if (name == "%" && y)
      return num(x % y);
    if (name == "<")
      return num(x < y);
  }
  if (name == "+" && a == "0")
    return b;
  if (name == "+" && b == "0")
    return a;
  if (name == "*" && (a == "0" || b == "0"))
    return "0";
  if (name == "*" && a == "1")
    return b;
  if (name == "*" && b == "1")
    return a;
  if ((name == "+" || name == "*" || name == "&") && b < a)
    std::swap(a, b);
  return name + "(" + a + "," + b + ")";
}
inline E add(E a, E b) { return op("+", a, b); }
inline E mul(E a, int64_t b) { return op("*", a, num(b)); }
inline E less(E a, int64_t b) { return op("<", a, num(b)); }
inline E both(E a, E b) { return op("&", a, b); }
inline bool zero(Value v) {
  auto c = v.getDefiningOp<arith::ConstantOp>();
  if (!c)
    return false;
  if (auto d = dyn_cast<DenseElementsAttr>(c.getValue())) {
    if (!d.isSplat())
      return false;
    if (d.getElementType().isIntOrIndex())
      return d.getSplatValue<APInt>().isZero();
    if (isa<FloatType>(d.getElementType()))
      return d.getSplatValue<APFloat>().isZero();
  }
  return false;
}
inline E expr(Value v, std::vector<E> at, unsigned depth = 0) {
  if (depth > 96)
    return {};
  auto t = dyn_cast<RankedTensorType>(v.getType());
  if (t) {
    if (at.size() != size_t(t.getRank()))
      return {};
    for (int i = 0; i < t.getRank(); ++i)
      if (t.getDimSize(i) == 1)
        at[i] = "0";
  } else if (!at.empty())
    return {};
  if (auto arg = dyn_cast<BlockArgument>(v)) {
    if (auto loop = dyn_cast<scf::ForOp>(arg.getOwner()->getParentOp()))
      return arg == loop.getInductionVar() ? "kb" : E{};
    return "arg" + num(arg.getArgNumber());
  }
  Operation *p = v.getDefiningOp();
  if (!p || p->getNumRegions())
    return {};
  auto unary = [&](Value a, std::vector<E> ix) {
    return expr(a, ix, depth + 1);
  };
  if (auto c = dyn_cast<arith::ConstantOp>(p)) {
    if (auto n = dyn_cast<IntegerAttr>(c.getValue()))
      return num(n.getInt());
    if (auto d = dyn_cast<DenseIntElementsAttr>(c.getValue()); d && d.isSplat())
      return num(d.getSplatValue<APInt>().getSExtValue());
    return {};
  }
  if (auto r = dyn_cast<triton::MakeRangeOp>(p)) {
    if (at.size() != 1 || r.getStart() != 0 || r.getEnd() != t.getDimSize(0))
      return {};
    return at[0];
  }
  if (auto pid = dyn_cast<triton::GetProgramIdOp>(p))
    return "pid" + num(static_cast<int>(pid.getAxis()));
  if (auto s = dyn_cast<triton::SplatOp>(p))
    return unary(s.getSrc(), {});
  if (auto b = dyn_cast<triton::BroadcastOp>(p))
    return unary(b.getSrc(), at);
  if (auto e = dyn_cast<triton::ExpandDimsOp>(p)) {
    at.erase(at.begin() + e.getAxis());
    return unary(e.getSrc(), at);
  }
  E kind;
  if (isa<triton::AddPtrOp, arith::AddIOp>(p))
    kind = "+";
  else if (isa<arith::MulIOp>(p))
    kind = "*";
  else if (isa<arith::DivSIOp>(p))
    kind = "/";
  else if (isa<arith::RemSIOp>(p))
    kind = "%";
  else if (isa<arith::AndIOp>(p))
    kind = "&";
  else if (auto c = dyn_cast<arith::CmpIOp>(p);
           c && (c.getPredicate() == arith::CmpIPredicate::slt ||
                 c.getPredicate() == arith::CmpIPredicate::eq))
    kind = c.getPredicate() == arith::CmpIPredicate::slt ? "<" : "==";
  else
    return {};
  if (p->getNumOperands() != 2)
    return {};
  auto a = p->getOperand(0), b = p->getOperand(1);
  return op(
      kind,
      unary(a, isa<RankedTensorType>(a.getType()) ? at : std::vector<E>{}),
      unary(b, isa<RankedTensorType>(b.getType()) ? at : std::vector<E>{}));
}
inline bool load(Value v, ArrayRef<int64_t> shape, Type element, E address,
                 E mask, std::vector<E> axes) {
  auto l = v.getDefiningOp<triton::LoadOp>();
  if (!l || !l.getMask() || !l.getOther())
    return false;
  auto t = dyn_cast<RankedTensorType>(v.getType());
  return t && t.getShape() == shape && t.getElementType() == element &&
         zero(l.getOther()) && expr(l.getPtr(), axes) == address &&
         expr(l.getMask(), axes) == mask;
}

// Logical row-major source, packed board ABI. Every output chunk must own an
// exact full-K FP32 dot recurrence; the packing promise alone never admits IR.
inline std::optional<RPUProfileContract> recognizeFullK(triton::FuncOp f) {
  auto attr = [&](unsigned arg, const char *name) -> int64_t {
    auto value = f.getArgAttrOfType<IntegerAttr>(arg, name);
    return value && value.getType().isSignlessInteger(32) ? value.getInt() : -1;
  };
  if (f.getNumArguments() < 3 || f.getNumArguments() > 4 ||
      !f.getBody().hasOneBlock() || f.getFunctionType().getNumResults())
    return {};
  RPUProfileContract c;
  c.family = "parallel_linear";
  c.fullKAccumulation = true;
  c.warps = 1;
  c.m = attr(0, "tt.rpu.pl_m");
  c.cores = attr(0, "tt.rpu.pl_cores");
  int64_t partition = attr(0, "tt.rpu.pl_partition");
  const int64_t localN = attr(0, "tt.rpu.pl_n");
  if ((partition != 0 && partition != 1) || c.cores < 1 || c.cores > 8 ||
      localN <= 0 || localN > 65520)
    return {};
  c.row = partition == 1;
  c.n = localN * (c.row ? 1 : c.cores);
  c.k = attr(0, "tt.rpu.pl_k_full");
  c.tileM = attr(0, "tt.rpu.pl_tile_m");
  c.tileN = attr(0, "tt.rpu.pl_tile_n");
  c.gridX = attr(0, "tt.rpu.pl_grid_x");
  c.gridY = attr(0, "tt.rpu.pl_grid_y");
  c.gridZ = c.cores;
  c.bias = f.getNumArguments() == 4;
  if (c.validate(f.getNumArguments()) || attr(0, "tt.rpu.pl_profile") != 2 ||
      attr(0, "tt.rpu.pl_accumulation") != 1 ||
      attr(0, "tt.rpu.pl_tile_k") != 128 ||
      attr(0, "tt.rpu.pl_k_local") != c.localK() ||
      attr(0, "tt.rpu.pl_bias") != c.bias ||
      attr(2, "tt.rpu.memory_space") != 1 ||
      attr(2, "tt.rpu.prepacked_layout") != (c.row ? 1 : 2) ||
      attr(2, "tt.rpu.logical_n") != c.n ||
      attr(2, "tt.rpu.logical_k") != c.k ||
      (c.bias && (attr(0, "tt.rpu.pl_out_alignment") != 32 ||
                  attr(3, "tt.rpu.pl_bias_alignment") != 32)))
    return {};
  const auto half = Float16Type::get(f.getContext());
  for (Value arg : f.getArguments()) {
    auto pointer = dyn_cast<triton::PointerType>(arg.getType());
    if (!pointer || pointer.getPointeeType() != half)
      return {};
  }
  SmallVector<triton::StoreOp> stores;
  unsigned loadCount = 0, dotCount = 0;
  for (Operation &op : f.getBody().front()) {
    if (auto store = dyn_cast<triton::StoreOp>(op))
      stores.push_back(store);
    else if (isa<triton::LoadOp>(op))
      ++loadCount;
    else if (isa<triton::DotOp>(op))
      ++dotCount;
    else if (!isa<triton::ReturnOp, triton::AddPtrOp, triton::MakeRangeOp,
                  triton::ExpandDimsOp, triton::BroadcastOp, triton::SplatOp,
                  triton::TransOp, triton::GetProgramIdOp, arith::ConstantOp,
                  arith::AddIOp, arith::MulIOp, arith::CmpIOp, arith::AndIOp,
                  arith::TruncFOp, arith::ExtFOp, arith::AddFOp>(op))
      return {};
  }
  auto chunks = [](int64_t size) {
    SmallVector<std::pair<int64_t, int64_t>> result;
    int64_t base = 0;
    for (int64_t width = 1024; width >= 16; width /= 2)
      if (size & width) {
        result.emplace_back(base, width);
        base += width;
      }
    return result;
  };
  auto rows = chunks(c.tileM), cols = chunks(c.tileN);
  if (stores.size() != rows.size() * cols.size())
    return {};
  llvm::DenseSet<Operation *> usedLoads, usedDots, usedStores;
  auto matchBias = [&](Value value, int64_t rm, int64_t cn,
                       const E &column) -> bool {
    auto broadcast = value.getDefiningOp<triton::BroadcastOp>();
    auto expand = broadcast
                      ? broadcast.getSrc().getDefiningOp<triton::ExpandDimsOp>()
                      : triton::ExpandDimsOp{};
    auto ext = expand ? expand.getSrc().getDefiningOp<arith::ExtFOp>()
                      : arith::ExtFOp{};
    if (!expand || expand.getAxis() != 0 || !ext)
      return false;
    auto l = ext.getIn().getDefiningOp<triton::LoadOp>();
    E mask = less(column, c.localN());
    if (c.row)
      mask = both(mask, op("==", "pid2", "0"));
    E offset = c.row ? column : add(mul("pid2", c.localN()), column);
    if (!l ||
        !load(l.getResult(), {cn}, half, add("arg3", offset), mask, {"j"}))
      return false;
    usedLoads.insert(l.getOperation());
    return true;
  };
  for (auto [rb, rm] : rows)
    for (auto [cb, cn] : cols) {
      E r = add(add(mul("pid1", c.tileM), num(rb)), "i");
      E n = add(add(mul("pid0", c.tileN), num(cb)), "j");
      E out = add(
          add(add("arg0", mul(r, c.localN())), mul("pid2", c.m * c.localN())),
          n);
      triton::StoreOp store;
      for (auto s : stores)
        if (expr(s.getPtr(), {"i", "j"}) == out && s.getMask() &&
            expr(s.getMask(), {"i", "j"}) ==
                both(less(r, c.m), less(n, c.localN()))) {
          if (store)
            return {};
          store = s;
        }
      if (!store || !usedStores.insert(store.getOperation()).second)
        return {};
      auto trunc = store.getValue().getDefiningOp<arith::TruncFOp>();
      if (!trunc)
        return {};
      Value current = trunc.getIn();
      bool fusedBias = false;
      if (c.bias) {
        if (auto addBias = current.getDefiningOp<arith::AddFOp>()) {
          if (matchBias(addBias.getRhs(), rm, cn, n))
            current = addBias.getLhs();
          else if (matchBias(addBias.getLhs(), rm, cn, n))
            current = addBias.getRhs();
          else
            return {};
        } else {
          if (c.localK() > 128)
            return {};
          fusedBias = true;
        }
        if (!fusedBias && !current.getDefiningOp<triton::DotOp>())
          return {};
      }
      for (int64_t kb = (c.localK() - 1) / 128 * 128; kb >= 0; kb -= 128) {
        auto dot = current.getDefiningOp<triton::DotOp>();
        auto type = dyn_cast<RankedTensorType>(current.getType());
        if (!dot || !type || type.getShape() != ArrayRef<int64_t>({rm, cn}) ||
            !type.getElementType().isF32() ||
            !usedDots.insert(dot.getOperation()).second)
          return {};
        auto trans = dot.getB().getDefiningOp<triton::TransOp>();
        if (!trans || trans.getOrder() != ArrayRef<int32_t>({1, 0}))
          return {};
        E ar = add(add(mul("pid1", c.tileM), num(rb)), "i");
        E bc = add(add(mul("pid0", c.tileN), num(cb)), "i");
        E ap = add(add("arg1", mul(ar, c.localK())),
                   c.row ? mul("pid2", c.m * c.localK()) : "0");
        ap = add(add(ap, num(kb)), "j");
        E bp =
            add(add(add("arg2", mul(bc, c.k)),
                    mul("pid2", c.row ? c.localK() : c.localN() * c.localK())),
                num(kb));
        bp = add(bp, "j");
        E am = less(ar, c.m), bm = less(bc, c.localN());
        if (kb + 128 > c.localK()) {
          am = both(am, less("j", c.localK() - kb));
          bm = both(bm, less("j", c.localK() - kb));
        }
        if (!load(dot.getA(), {rm, 128}, half, ap, am, {"i", "j"}) ||
            !load(trans.getSrc(), {cn, 128}, half, bp, bm, {"i", "j"}))
          return {};
        usedLoads.insert(dot.getA().getDefiningOp());
        usedLoads.insert(trans.getSrc().getDefiningOp());
        current = dot.getC();
      }
      if (fusedBias ? !matchBias(current, rm, cn, n) : !zero(current))
        return {};
    }
  if (usedLoads.size() != loadCount || usedDots.size() != dotCount ||
      usedStores.size() != stores.size())
    return {};
  return c;
}

inline std::optional<RPUProfileContract> recognize(triton::FuncOp f) {
  if (f.getNumArguments() && f.getArgAttr(0, "tt.rpu.pl_profile"))
    return recognizeFullK(f);
  auto module = f->getParentOfType<ModuleOp>();
  RPUProfileContract c;
  c.family = "parallel_linear";
  c.warps = 1;
  auto read = [&](const char *key, int64_t &v) {
    auto a = module->getAttrOfType<IntegerAttr>(key);
    if (!a)
      return false;
    v = a.getInt();
    return true;
  };
  int64_t row, bias;
  if (!read("rpu.pl_m", c.m) || !read("rpu.pl_n", c.n) ||
      !read("rpu.pl_k", c.k) || !read("rpu.pl_cores", c.cores) ||
      !read("rpu.pl_tm", c.tileM) || !read("rpu.pl_tn", c.tileN) ||
      !read("rpu.pl_row", row) || !read("rpu.pl_bias", bias) ||
      (row != 0 && row != 1) || (bias != 0 && bias != 1))
    return {};
  c.row = row;
  c.bias = bias;
  if (c.cores <= 0 || c.tileM <= 0 || c.tileN <= 0)
    return {};
  c.gridX = (c.localN() + c.tileN - 1) / c.tileN;
  c.gridY = (c.m + c.tileM - 1) / c.tileM;
  c.gridZ = c.cores;
  if (c.validate(f.getNumArguments()) || f.getBody().getBlocks().size() != 1)
    return {};
  auto ctx = f.getContext();
  auto half = Float16Type::get(ctx);
  auto fp32 = Float32Type::get(ctx);
  for (unsigned i = 0; i < 5; ++i) {
    auto p = dyn_cast<triton::PointerType>(f.getArgument(i).getType());
    if (!p || p.getPointeeType() != half)
      return {};
  }
  triton::StoreOp store;
  triton::DotOp dot;
  unsigned loads = 0;
  scf::ForOp kLoop;
  SmallVector<Operation *> operations;
  for (auto &p : f.getBody().front()) {
    if (auto loop = dyn_cast<scf::ForOp>(p)) {
      if (kLoop || c.localK() <= 128 || expr(loop.getLowerBound(), {}) != "0" ||
          expr(loop.getUpperBound(), {}) != num((c.localK() + 127) / 128) ||
          expr(loop.getStep(), {}) != "1" || loop.getNumResults() != 1 ||
          !zero(loop.getInitArgs()[0]))
        return {};
      kLoop = loop;
      for (auto &nested : loop.getBody()->without_terminator())
        operations.push_back(&nested);
    } else
      operations.push_back(&p);
  }
  if (bool(kLoop) != (c.localK() > 128))
    return {};
  for (Operation *op : operations) {
    auto &p = *op;
    if (p.getNumRegions())
      return {};
    if (auto s = dyn_cast<triton::StoreOp>(p)) {
      if (store)
        return {};
      store = s;
    } else if (auto d = dyn_cast<triton::DotOp>(p)) {
      if (dot)
        return {};
      dot = d;
    } else if (isa<triton::LoadOp>(p))
      ++loads;
    else if (!isa<triton::ReturnOp, triton::MakeRangeOp, triton::GetProgramIdOp,
                  triton::SplatOp, triton::BroadcastOp, triton::ExpandDimsOp,
                  triton::AddPtrOp, arith::ConstantOp, arith::AddIOp,
                  arith::MulIOp, arith::DivSIOp, arith::RemSIOp, arith::AndIOp,
                  arith::CmpIOp, arith::TruncFOp, arith::ExtFOp>(p) &&
             !(c.bias && isa<arith::AddFOp, arith::SelectOp>(p)))
      return {};
  }
  if (!dot || !store || loads != 2u + unsigned(c.bias) ||
      store->getBlock() != &f.getBody().front())
    return {};
  if (kLoop) {
    auto seed = dot.getC().getDefiningOp<arith::ExtFOp>();
    if (dot->getBlock() != kLoop.getBody() || !seed ||
        seed.getIn() != kLoop.getRegionIterArgs()[0])
      return {};
  } else if (!zero(dot.getC()))
    return {};
  E r = add(mul("pid1", c.tileM), "i"), n = add(mul("pid0", c.tileN), "j");
  // Each K128 dot rounds back to half before the next panel can consume it.
  if (!dot.getResult().hasOneUse())
    return {};
  auto rounded = dyn_cast<arith::TruncFOp>(*dot.getResult().getUsers().begin());
  if (!rounded ||
      !cast<RankedTensorType>(rounded.getType()).getElementType().isF16())
    return {};
  Value acc = rounded.getResult();
  if (kLoop) {
    if (kLoop.getBody()->getTerminator()->getOperand(0) != acc)
      return {};
    acc = kLoop.getResult(0);
  }
  if (c.bias) {
    auto addBias = store.getValue().getDefiningOp<arith::AddFOp>();
    if (!addBias || (addBias.getLhs() != acc && addBias.getRhs() != acc))
      return {};
    Value bias = addBias.getLhs() == acc ? addBias.getRhs() : addBias.getLhs();
    auto broadcast = bias.getDefiningOp<triton::BroadcastOp>();
    if (!broadcast)
      return {};
    auto expand = broadcast.getSrc().getDefiningOp<triton::ExpandDimsOp>();
    if (!expand || expand.getAxis() != 0)
      return {};
    bias = expand.getSrc();
    if (c.row) {
      auto select = bias.getDefiningOp<arith::SelectOp>();
      if (!select || !zero(select.getFalseValue()))
        return {};
      auto cond = select.getCondition().getDefiningOp<triton::SplatOp>();
      auto eq =
          cond ? cond.getSrc().getDefiningOp<arith::CmpIOp>() : arith::CmpIOp{};
      if (!eq || eq.getPredicate() != arith::CmpIPredicate::eq ||
          expr(eq.getLhs(), {}) != "pid2" || expr(eq.getRhs(), {}) != "0")
        return {};
      bias = select.getTrueValue();
    }
    int64_t bn = 1;
    while (bn < c.tileN)
      bn *= 2;
    E index = c.row ? n : add(mul("pid2", c.localN()), n);
    if (!load(bias, {bn}, half, add("arg3", index),
              both(less("j", c.tileN), less(n, c.localN())), {"j"}))
      return {};
  } else if (store.getValue() != acc)
    return {};
  auto dt = cast<RankedTensorType>(dot.getResult().getType());
  int64_t bm = 1;
  while (bm < c.tileM)
    bm *= 2;
  int64_t bn = 1;
  while (bn < c.tileN)
    bn *= 2;
  if (dt.getShape() != ArrayRef<int64_t>({bm, bn}) ||
      dt.getElementType() != fp32)
    return {};
  E kb = kLoop ? mul("kb", 128) : "0";
  E ak = add(kb, "j"), wk = add(kb, "i");
  E am = both(both(less("i", c.tileM), less(r, c.m)), less(ak, c.localK()));
  E ap = add(
      add(add("arg0", mul("pid2", c.m * c.localK())), mul(r, c.localK())), ak);
  if (!load(dot.getA(), {bm, 128}, half, ap, am, {"i", "j"}))
    return {};
  constexpr int pack = 16;
  E wi = op("/", n, "16");
  wi = mul(wi, c.localK() / pack);
  wi = add(wi, op("/", wk, num(pack)));
  wi = add(mul(wi, c.cores), "pid2");
  wi = add(mul(wi, 16), op("%", n, "16"));
  wi = add(mul(wi, pack), op("%", wk, num(pack)));
  E wm =
      both(both(less(wk, c.localK()), less("j", c.tileN)), less(n, c.localN()));
  if (!load(dot.getB(), {128, bn}, half, add("arg1", wi), wm, {"i", "j"}))
    return {};
  E out = add(
      add(add("arg4", mul("pid2", c.m * c.localN())), mul(r, c.localN())), n);
  E mask =
      both(both(both(less("i", c.tileM), less(r, c.m)), less("j", c.tileN)),
           less(n, c.localN()));
  if (expr(store.getPtr(), {"i", "j"}) != out || !store.getMask() ||
      expr(store.getMask(), {"i", "j"}) != mask)
    return {};
  return c;
}
} // namespace pl_detail

} // namespace rpu
} // namespace mlir
