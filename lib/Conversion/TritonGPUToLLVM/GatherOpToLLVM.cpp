/*
 * Copyright 2018-2020 Philippe Tillet
 * Copyright 2020-2022 OpenAI
 * Copyright 2025-     FlagOS Contributors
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

#include "triton/Conversion/TritonGPUToLLVM/PatternTritonGPUOpToLLVM.h"
#include "triton/Conversion/TritonGPUToLLVM/Utility.h"
#include "triton/Dialect/TritonGPU/IR/LinearLayoutConversions.h"
#include "triton/Tools/LayoutUtils.h"
#include "llvm/Support/MathExtras.h"

using namespace mlir;
using namespace mlir::triton;
using namespace mlir::triton::gpu;

namespace {
class GatherOpConversion : public ConvertOpToLLVMPattern<GatherOp> {
public:
  GatherOpConversion(LLVMTypeConverter &typeConverter,
                     const TargetInfoBase &targetInfo, PatternBenefit benefit,
                     const GatherPlans *plans)
      : ConvertOpToLLVMPattern(typeConverter, benefit), targetInfo(targetInfo),
        plans(plans) {}

  LogicalResult
  matchAndRewrite(GatherOp op, OpAdaptor adaptor,
                  ConversionPatternRewriter &rewriter) const override;

private:
  // Codegen the gather by storing the source tensor into shared memory and then
  // gathering directly from shared memory.
  void emitGatherInShared(GatherOp op, OpAdaptor adaptor,
                          ConversionPatternRewriter &rewriter) const;
  // Codegen a warp-local gather by shuffling elements across the warp and
  // selecting from them.
  void emitWarpLocalGather(GatherOp op, OpAdaptor adaptor,
                           ConversionPatternRewriter &rewriter,
                           const GatherPlan &plan) const;

  const TargetInfoBase &targetInfo;
  const GatherPlans *plans;
};

LogicalResult
GatherOpConversion::matchAndRewrite(GatherOp op, OpAdaptor adaptor,
                                    ConversionPatternRewriter &rewriter) const {
  GatherPlan plan;
  if (plans) {
    auto it = plans->find(op);
    if (it == plans->end())
      return op.emitOpError("missing gather allocation plan");
    plan = it->second;
  } else if (GatherLoweringHelper(op).isWarpLocal()) {
    plan.scope = GatherScope::Warp;
  }
  if (plan.scope == GatherScope::Shared)
    emitGatherInShared(op, adaptor, rewriter);
  else
    emitWarpLocalGather(op, adaptor, rewriter, plan);
  return success();
}

static Value convertIndexToI32(Location loc, Value index,
                               ConversionPatternRewriter &rewriter) {
  auto b = TritonLLVMOpBuilder(loc, rewriter);
  unsigned idxWidth = index.getType().getIntOrFloatBitWidth();
  // The LL index computations are performed with 32 bit integers. If the
  // indices are something else, cast them to i32.
  if (idxWidth > 32) {
    index = b.trunc(i32_ty, index);
  } else if (idxWidth < 32) {
    // Negative indices don't make sense, so zero-extend.
    index = b.zext(i32_ty, index);
  }
  return index;
}

void GatherOpConversion::emitGatherInShared(
    GatherOp op, OpAdaptor adaptor, ConversionPatternRewriter &rewriter) const {
  Location loc = op.getLoc();
  auto b = TritonLLVMOpBuilder(loc, rewriter);
  RankedTensorType srcType = op.getSrc().getType();

  // Compute the src subtensor shape owned by this CTA.
  SmallVector<unsigned> srcShapePerCTA =
      convertType<unsigned>(triton::gpu::getShapePerCTA(srcType));

  // Grab the src values in this thread.
  SmallVector<Value> srcValues =
      unpackLLElements(loc, adaptor.getSrc(), rewriter);

  // Emit the indices of the src values owned by this thread.
  SmallVector<SmallVector<Value>> srcIndices =
      emitIndices(loc, rewriter, targetInfo, srcType.getEncoding(),
                  op.getSrc().getType(), /*withCTAOffset=*/true);

  // Store the src values owned by the thread into their respective location in
  // the scratch memory.
  assert(srcValues.size() == srcIndices.size());

  // Get the base pointer to the scratch memory.
  Value smemBase = LLVM::getSharedMemoryBase(loc, rewriter, targetInfo, op);

  // For each src element owned by the thread, index into the scratch memory and
  // then store it.
  Type elemType = getTypeConverter()->convertType(srcType.getElementType());
  for (auto [value, indices] : llvm::zip(srcValues, srcIndices)) {
    // Convert the index at each dim into a single offset given the shape of the
    // tensor.
    Value offset = LLVM::linearize(rewriter, loc, indices, srcShapePerCTA);
    // Emit the offset into the shared memory and then store the value.
    Value ptr = b.gep(smemBase.getType(), elemType, smemBase, offset);
    b.store(value, ptr);
  }

  // Synchronize the whole CTA.
  b.barrier();

  // Grab the index values owned by this thread.
  SmallVector<Value> idxValues =
      unpackLLElements(loc, adaptor.getIndices(), rewriter);

  // Apply the layout of the destination tensor to obtain the indices of the
  // column to gather along, then for each column, replace the index along the
  // gather axis with the appropriate index value.
  //
  // I = LL(pid)
  // idx = indices[I]
  // I_gather = [I[d] if d != axis else idx for d in range(len(I))]
  // out[I] = src[I_gather]
  RankedTensorType dstType = op.getType();
  SmallVector<SmallVector<Value>> dstIndices =
      emitIndices(loc, rewriter, targetInfo, dstType.getEncoding(), dstType,
                  /*withCTAOffset=*/true);

  unsigned axis = op.getAxis();
  SmallVector<Value> results(dstIndices.size());
  for (auto [i, idx, indices] : llvm::enumerate(idxValues, dstIndices)) {
    indices[axis] = convertIndexToI32(loc, idx, rewriter);
    Value offset = LLVM::linearize(rewriter, loc, indices, srcShapePerCTA);
    Value ptr = b.gep(smemBase.getType(), elemType, smemBase, offset);
    results[i] = b.load(elemType, ptr);
  }

  Value packed =
      packLLElements(loc, getTypeConverter(), results, rewriter, dstType);
  rewriter.replaceOp(op, packed);
}

// For an aligned column, enumerate the image of the gather axis in the
// source registers. A remapping can also depend on the querying lane or
// warp. In that case enumerate every subset of the variable register bits.
// The base for a given query register is XORed in at the point of use.
static SmallVector<int32_t> getRegisterOffsets(const LinearLayout &inverse,
                                               StringAttr axis, StringAttr reg,
                                               std::optional<unsigned> mask) {
  SmallVector<int32_t> offsets;
  if (mask) {
    unsigned bits = 0;
    do {
      offsets.push_back(bits);
      bits = (bits - *mask) & *mask;
    } while (bits);
  } else {
    auto varying = inverse.sublayout(axis, reg).removeZeroBasesAlongDim(axis);
    for (int i = 0; i < varying.getInDimSize(axis); ++i)
      offsets.push_back(varying.apply({{axis, i}}).front().second);
  }
  return offsets;
}

// If the offsets enumerate independent bits, each level of a balanced
// selection tree needs just one predicate, even for a long chain of gathers.
static Value selectRegister(TritonLLVMOpBuilder &b, ArrayRef<Value> src,
                            ArrayRef<int32_t> offsets, int32_t base,
                            Value reg) {
  unsigned used = 0;
  for (unsigned i = 1; i < offsets.size(); i *= 2) {
    unsigned mask = offsets[i];
    if (!llvm::isPowerOf2_32(mask) || (used & mask))
      return {};
    used |= mask;
  }
  SmallVector<Value> values;
  for (int32_t offset : offsets)
    values.push_back(src[base ^ offset]);
  for (unsigned i = 1; i < offsets.size(); i *= 2) {
    int32_t mask = offsets[i];
    Value upper =
        b.icmp_ne(b.and_(reg, b.i32_val(mask)), b.i32_val(base & mask));
    for (unsigned j = 0; j < values.size() / 2; ++j)
      values[j] = b.select(upper, values[2 * j + 1], values[2 * j]);
    values.resize(values.size() / 2);
  }
  return values.front();
}

void GatherOpConversion::emitWarpLocalGather(
    GatherOp op, OpAdaptor adaptor, ConversionPatternRewriter &rewriter,
    const GatherPlan &plan) const {
  MLIRContext *ctx = op.getContext();
  Location loc = op.getLoc();
  auto b = TritonLLVMOpBuilder(loc, rewriter);
  RankedTensorType srcType = op.getSrc().getType();
  RankedTensorType idxType = op.getIndices().getType();

  // Layout dimension names.
  StringAttr kBlock = str_attr("block");
  StringAttr kWarp = str_attr("warp");
  StringAttr kLane = str_attr("lane");
  StringAttr kRegister = str_attr("register");
  StringAttr kGatherDim = rewriter.getStringAttr("dim" + Twine(op.getAxis()));
  SmallVector<StringAttr> allDims, otherDims;
  for (unsigned dim = 0, rank = srcType.getRank(); dim < rank; ++dim) {
    allDims.push_back(str_attr("dim" + Twine(dim)));
    if (dim != op.getAxis()) {
      otherDims.push_back(allDims.back());
    }
  }

  bool isThreadLocal = plan.scope == GatherScope::Thread;
  LinearLayout srcLayout = toLinearLayout(srcType);
  LinearLayout idxLayout = toLinearLayout(idxType);
  // (lane, register) = source^-1(query_column, dynamic_index).
  // The allocation plan already proved the warp can supply this column.
  LinearLayout invSrcLayout = srcLayout.pseudoinvert();

  // Sanity check: the warp must be invariant to the index because otherwise the
  // gather would need to read across warps!
  assert(invSrcLayout.sublayoutIsZero(kGatherDim, {kWarp, kBlock}) &&
         "expected a warp-local gather");
  invSrcLayout = invSrcLayout.sublayout(allDims, {kRegister, kLane});

  LinearLayout idxColLayout =
      idxLayout.sublayout({kBlock, kWarp, kLane, kRegister}, otherDims);

  SmallVector<Value> srcValues =
      unpackLLElements(loc, adaptor.getSrc(), rewriter);
  SmallVector<Value> idxValues =
      unpackLLElements(loc, adaptor.getIndices(), rewriter);

  auto [laneId, warpId] = getLaneAndWarpId(rewriter, loc);
  Value blockId = targetInfo.getClusterCTAId(rewriter, loc);

  assert(srcLayout.getInDimSize(kRegister) == srcValues.size());
  auto offsets = getRegisterOffsets(invSrcLayout, kGatherDim, kRegister,
                                    plan.registerMask);
  auto idxRegToCol = idxLayout.sublayout(kRegister, otherDims);
  auto invertSrcRegMapColPart = invSrcLayout.sublayout(otherDims, kRegister);
  unsigned pack = plan.pack;
  assert(offsets.size() % pack == 0);

  SmallVector<Value> results;
  for (auto [idxReg, idxVal] : llvm::enumerate(idxValues)) {
    SmallVector<std::pair<StringAttr, Value>> column =
        applyLinearLayout(loc, rewriter, idxColLayout,
                          {{kRegister, b.i32_val(idxReg)},
                           {kLane, laneId},
                           {kWarp, warpId},
                           {kBlock, blockId}});
    assert(column.size() == otherDims.size());

    // Combine the computed column with the data-dependent gather index.
    column.insert(column.begin() + op.getAxis(),
                  {kGatherDim, convertIndexToI32(loc, idxVal, rewriter)});
    SmallVector<std::pair<StringAttr, Value>> srcLaneAndReg =
        applyLinearLayout(loc, rewriter, invSrcLayout, column);

    auto [srcRegName, srcReg] = srcLaneAndReg.front();
    auto [srcLaneName, srcLane] = srcLaneAndReg.back();
    assert(srcLaneName == kLane && srcRegName == kRegister);

    assert(!srcValues.empty() && "can't gather from an empty tensor");

    // Figure out which src registers we need to index shuffle from. This is
    // invariant to anything else.
    SmallVector<std::pair<StringAttr, int32_t>> normalizedColumn =
        idxRegToCol.apply({{kRegister, idxReg}});
    int32_t srcBase =
        invertSrcRegMapColPart.apply(normalizedColumn).front().second;

    auto registerIndex = [&](unsigned i) { return srcBase ^ offsets[i]; };
    // Preserve the streaming schedule for independent, loaded indices.
    if (isThreadLocal && offsets.size() > 2 &&
        !op.getIndices().getDefiningOp<LoadOp>()) {
      if (Value value =
              selectRegister(b, srcValues, offsets, srcBase, srcReg)) {
        results.push_back(value);
        continue;
      }
    }
    Value result = b.undef(srcValues.front().getType());
    auto consume = [&](int32_t reg, Value value) {
      result = b.select(b.icmp_eq(b.i32_val(reg), srcReg), value, result);
    };
    for (unsigned i = 0; i != offsets.size(); i += pack) {
      if (pack == 1) {
        int32_t reg = registerIndex(i);
        bool remote = !isThreadLocal && !plan.selectAtSource;
        if (!plan.slots.empty()) {
          auto choices = plan.slots[idxReg];
          if (!(choices.possible & (1u << reg)))
            continue;
          remote = choices.remote & (1u << reg);
        }
        Value value = srcValues[reg];
        if (remote)
          value = targetInfo.shuffleIdx(rewriter, loc, value, srcLane);
        consume(reg, value);
        continue;
      }
      SmallVector<Value> values;
      for (unsigned j = i; j < i + pack; ++j) {
        // An unused, possibly poisoned slot must not affect its neighbors
        // when the vector is bitcast to a single word.
        Value slot = srcValues[registerIndex(j)];
        values.push_back(rewriter.create<LLVM::FreezeOp>(loc, slot));
      }
      auto vec = packLLVector(loc, values, rewriter);
      auto word =
          targetInfo.shuffleIdx(rewriter, loc, b.bitcast(vec, i32_ty), srcLane);
      values = unpackLLVector(loc, b.bitcast(word, vec.getType()), rewriter);
      for (auto [j, value] : llvm::enumerate(values))
        consume(registerIndex(i + j), value);
    }
    if (plan.selectAtSource)
      result = targetInfo.shuffleIdx(rewriter, loc, result, srcLane);
    results.push_back(result);
  }

  rewriter.replaceOp(op, packLLElements(loc, getTypeConverter(), results,
                                        rewriter, op.getType()));
}

} // namespace

void triton::populateGatherOpToLLVMPatterns(LLVMTypeConverter &typeConverter,
                                            RewritePatternSet &patterns,
                                            const TargetInfoBase &targetInfo,
                                            PatternBenefit benefit) {
  patterns.insert<GatherOpConversion>(typeConverter, targetInfo, benefit,
                                      /*plans=*/nullptr);
}

namespace mlir::triton {
void populateGatherOpToLLVMPatternsWithPlans(LLVMTypeConverter &typeConverter,
                                             RewritePatternSet &patterns,
                                             const TargetInfoBase &targetInfo,
                                             PatternBenefit benefit,
                                             const GatherPlans &plans) {
  patterns.insert<GatherOpConversion>(typeConverter, targetInfo, benefit,
                                      &plans);
}
} // namespace mlir::triton
