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

#include "PatternTritonGPUOpToLLVM.h"
#include "TargetInfo.h"
#include "lib/Conversion/TritonGPUToLLVM/ReduceScanCommon.h"
#include "mlir/Dialect/Arith/IR/Arith.h"
#include "mlir/Dialect/GPU/IR/GPUDialect.h"
#include "mlir/Interfaces/FunctionInterfaces.h"
#include "mlir/Support/LLVM.h"
#include "triton/Conversion/TritonGPUToLLVM/Utility.h"
#include "triton/Dialect/Triton/IR/Dialect.h"
#include "triton/Dialect/TritonGPU/IR/Dialect.h"
#include "llvm/Support/MathExtras.h"
#include <optional>

using namespace mlir;
using namespace mlir::triton;
using namespace mlir::triton::ppu;

using ::mlir::LLVM::linearize;
using ::mlir::triton::gpu::DistributedEncodingTrait;
using ::mlir::triton::gpu::getTotalElemsPerThread;

namespace {

constexpr StringRef kSubgroupBarrierAttr = "ppu.subgroup_barrier";

struct DisjointSubgroupInfo {
  unsigned log2InterWarps;
  unsigned numSubgroupThreads;

  bool operator==(const DisjointSubgroupInfo &other) const {
    return log2InterWarps == other.log2InterWarps &&
           numSubgroupThreads == other.numSubgroupThreads;
  }
  bool operator!=(const DisjointSubgroupInfo &other) const {
    return !(*this == other);
  }
};

bool hasNamedBarrierOrWarpSpecialize(FunctionOpInterface func) {
  bool found = false;
  func.walk([&](Operation *child) {
    StringRef name = child->getName().getStringRef();
    if (name == "ttg.warp_specialize" || name.contains("barrier_named"))
      found = true;
  });
  return found;
}

bool canDirectGatherInterWarp(triton::ReduceOp op, ReduceOpHelper &helper,
                              ArrayRef<unsigned> smemShape) {
  unsigned sizeInterWarps = helper.getInterWarpSizeWithUniqueData();
  if (sizeInterWarps != 2 && sizeInterWarps != 4 && sizeInterWarps != 8)
    return false;
  if (smemShape[op.getAxis()] != sizeInterWarps)
    return false;
  for (unsigned i = 0; i < op.getNumOperands(); ++i) {
    Type elemTy =
        cast<RankedTensorType>(op.getInputTypes()[i]).getElementType();
    if (!elemTy.isIntOrFloat())
      return false;
    unsigned bw = elemTy.getIntOrFloatBitWidth();
    if (bw != 16 && bw != 32 && bw != 64)
      return false;
    if ((sizeInterWarps * bw) % 32 != 0)
      return false;
  }
  return true;
}

// Determine whether warps partition into disjoint reduction subgroups whose
// scratch slices never overlap, and whether physical named barrier ids
// [1 .. numSubgroups] are free within the enclosing function.
std::optional<DisjointSubgroupInfo>
getDisjointReduceSubgroup(triton::ReduceOp op, ReduceOpHelper &helper,
                          unsigned numLanes) {
  unsigned sizeInterWarps = helper.getInterWarpSizeWithUniqueData();
  unsigned numWarps = triton::gpu::lookupNumWarps(op);
  if (sizeInterWarps <= 1 || sizeInterWarps >= numWarps ||
      !llvm::isPowerOf2_32(sizeInterWarps) || !llvm::isPowerOf2_32(numWarps))
    return std::nullopt;

  unsigned numSubgroups = numWarps / sizeInterWarps;
  if (1 + numSubgroups > 16)
    return std::nullopt;

  auto func = op->getParentOfType<FunctionOpInterface>();
  if (!func || hasNamedBarrierOrWarpSpecialize(func))
    return std::nullopt;

  if (!isa<RankedTensorType>(op.getResult()[0].getType()))
    return std::nullopt;

  auto srcTy = cast<RankedTensorType>(op.getInputTypes()[0]);
  auto srcLL = mlir::triton::gpu::toLinearLayout(srcTy);
  auto kWarp = StringAttr::get(op.getContext(), "warp");
  // Subgroup barriers require every warp to be representative (no broadcast
  // warp bits) and upper warp bits to index disjoint slices.
  if (!srcLL.hasInDim(kWarp) || srcLL.getFreeVariableMasks().lookup(kWarp) != 0)
    return std::nullopt;

  const auto &warpBases = srcLL.getBases().lookup(kWarp);
  if (warpBases.size() != llvm::Log2_32(numWarps))
    return std::nullopt;

  unsigned k = llvm::Log2_32(sizeInterWarps);
  unsigned axis = op.getAxis();
  unsigned rank = srcTy.getRank();
  SmallVector<unsigned> subgroupMask(rank, 0);
  SmallVector<unsigned> innerMask(rank, 0);
  for (unsigned bit = 0; bit < warpBases.size(); ++bit) {
    const auto &basis = warpBases[bit];
    if (bit < k) {
      if (basis[axis] == 0)
        return std::nullopt;
      for (unsigned d = 0; d < rank; ++d)
        if (d != axis && basis[d] != 0)
          return std::nullopt;
    } else {
      if (basis[axis] != 0)
        return std::nullopt;
      bool hasNonAxis = false;
      for (unsigned d = 0; d < rank; ++d) {
        if (d != axis && basis[d] != 0) {
          hasNonAxis = true;
          subgroupMask[d] |= static_cast<unsigned>(basis[d]);
        }
      }
      if (!hasNonAxis)
        return std::nullopt;
    }
  }
  for (const auto &entry : srcLL.getBases()) {
    if (entry.first == kWarp)
      continue;
    for (const auto &basis : entry.second)
      for (unsigned d = 0; d < rank; ++d)
        innerMask[d] |= static_cast<unsigned>(basis[d]);
  }
  for (unsigned d = 0; d < rank; ++d) {
    if (d != axis && (subgroupMask[d] & innerMask[d]) != 0)
      return std::nullopt;
  }
  return DisjointSubgroupInfo{k, sizeInterWarps * numLanes};
}

struct PPUReduceOpConversion
    : public ConvertTritonGPUReduceScanToLLVMPattern<triton::ReduceOp> {
public:
  PPUReduceOpConversion(LLVMTypeConverter &typeConverter,
                        const ppu::TargetInfo &targetInfo,
                        PatternBenefit benefit)
      : ConvertTritonGPUReduceScanToLLVMPattern<triton::ReduceOp>(typeConverter,
                                                                  benefit),
        targetInfo(targetInfo) {}

  LogicalResult
  matchAndRewrite(triton::ReduceOp op, OpAdaptor adaptor,
                  ConversionPatternRewriter &rewriter) const override {
    ReduceOpHelper helper(op);
    if (!helper.isReduceWithinCTA() || helper.isWarpSynchronous())
      return failure();

    auto smemShape = helper.getScratchRepShape();
    if (!canDirectGatherInterWarp(op, helper, smemShape))
      return failure();

    for (unsigned i = 0; i < op.getNumOperands(); ++i) {
      Type elemTy = getElementType(op, i);
      if (!elemTy.isIntOrFloat())
        return failure();
      unsigned bw = elemTy.getIntOrFloatBitWidth();
      if ((bw != 16 && bw != 32 && bw != 64) ||
          ((helper.getInterWarpSizeWithUniqueData() * bw) % 32 != 0))
        return failure();
    }

    Location loc = op->getLoc();
    auto srcValues = unpackInputs(loc, op, adaptor, rewriter);
    std::map<SmallVector<unsigned>, SmallVector<Value>> accs;
    std::map<SmallVector<unsigned>, SmallVector<Value>> indices;

    reduceWithinThreads(helper, srcValues, accs, indices, rewriter);
    reduceWithinWarps(helper, accs, rewriter);

    SmallVector<Value> smemBases =
        getSmemBases(op, product<unsigned>(smemShape), rewriter, targetInfo);
    storeWarpReduceToSharedMemory(helper, accs, indices, smemBases, rewriter);
    syncInterWarp(rewriter, loc, op, helper);
    directGatherAndPackResult(helper, smemShape, smemBases, rewriter);
    return success();
  }

private:
  const ppu::TargetInfo &targetInfo;

  void accumulate(Location loc, ConversionPatternRewriter &rewriter,
                  Region &combineOp, SmallVector<Value> &acc, ValueRange cur,
                  Value pred = {}) const {
    auto results = applyCombineOp(loc, rewriter, combineOp, acc, cur, pred);
    if (acc.size() < results.size())
      acc.resize(results.size());
    for (unsigned i = 0; i < acc.size(); ++i)
      acc[i] = results[i];
  }

  SmallVector<SmallVector<Value>>
  unpackInputs(Location loc, triton::ReduceOp op, OpAdaptor adaptor,
               ConversionPatternRewriter &rewriter) const {
    auto types = op.getInputTypes();
    auto operands = adaptor.getOperands();
    unsigned srcElems = getTotalElemsPerThread(types[0]);
    SmallVector<SmallVector<Value>> srcValues(srcElems);
    for (unsigned i = 0; i < op.getNumOperands(); ++i) {
      auto values = unpackLLElements(loc, operands[i], rewriter);
      assert(values.size() == srcValues.size());
      for (unsigned j = 0; j < srcValues.size(); ++j)
        srcValues[j].push_back(values[j]);
    }
    return srcValues;
  }

  void reduceWithinThreads(
      ReduceOpHelper &helper, SmallVector<SmallVector<Value>> &srcValues,
      std::map<SmallVector<unsigned>, SmallVector<Value>> &accs,
      std::map<SmallVector<unsigned>, SmallVector<Value>> &indices,
      ConversionPatternRewriter &rewriter) const {
    triton::ReduceOp op = helper.getOperation();
    RankedTensorType operandType = op.getInputTypes()[0];
    SmallVector<SmallVector<unsigned>> offsets =
        emitOffsetForLayout(helper.getSrcLayout(), operandType);

    llvm::MapVector<ArrayRef<unsigned>, int> uniqueOffsets;
    for (int i = 0; i < static_cast<int>(offsets.size()); ++i)
      uniqueOffsets.insert({offsets[i], i});

    auto *combineOp = &op.getCombineOp();
    auto srcIndices = emitIndices(op.getLoc(), rewriter, targetInfo,
                                  helper.getSrcLayout(), operandType, true);
    for (const auto &[_, i] : uniqueOffsets) {
      SmallVector<unsigned> key = offsets[i];
      key[op.getAxis()] = 0;
      bool isFirst = accs.find(key) == accs.end();
      accumulate(op.getLoc(), rewriter, *combineOp, accs[key], srcValues[i]);
      if (isFirst)
        indices[key] = srcIndices[i];
    }
  }

  void warpReduce(ConversionPatternRewriter &rewriter, Location loc,
                  SmallVector<Value> &acc, triton::ReduceOp op,
                  unsigned numLaneToReduce, unsigned interleave,
                  Value pred = {}) const {
    if (targetInfo.warpReduce(rewriter, loc, acc, op, numLaneToReduce,
                              interleave))
      return;

    for (unsigned N = numLaneToReduce / 2; N > 0; N >>= 1) {
      SmallVector<Value> shfl(acc.size());
      for (unsigned i = 0; i < acc.size(); ++i)
        shfl[i] = targetInfo.shuffleXor(rewriter, loc, acc[i], N * interleave);
      accumulate(op.getLoc(), rewriter, op.getCombineOp(), acc, shfl, pred);
    }
  }

  void
  reduceWithinWarps(ReduceOpHelper &helper,
                    std::map<SmallVector<unsigned>, SmallVector<Value>> &accs,
                    ConversionPatternRewriter &rewriter) const {
    triton::ReduceOp op = helper.getOperation();
    unsigned sizeIntraWarps = helper.getIntraWarpSizeWithUniqueData();
    unsigned threadOffsetOnReductionAxis =
        helper.getThreadOffsetOnReductionAxis();
    for (auto &it : accs) {
      warpReduce(rewriter, op.getLoc(), it.second, op, sizeIntraWarps,
                 threadOffsetOnReductionAxis);
    }
  }

  void storeWarpReduceToSharedMemory(
      ReduceOpHelper &helper,
      std::map<SmallVector<unsigned>, SmallVector<Value>> &accs,
      std::map<SmallVector<unsigned>, SmallVector<Value>> &indices,
      SmallVector<Value> &smemBases,
      ConversionPatternRewriter &rewriter) const {
    triton::ReduceOp op = helper.getOperation();
    Location loc = op.getLoc();
    auto b = TritonLLVMOpBuilder(loc, rewriter);
    auto srcLayout =
        mlir::cast<DistributedEncodingTrait>(helper.getSrcLayout());
    auto [laneId, warpId] = getLaneAndWarpId(rewriter, loc);
    unsigned axis = op.getAxis();
    auto smemShape = helper.getScratchRepShape();

    auto srcShape = helper.getSrcShape();
    auto kLane = rewriter.getStringAttr("lane");
    auto [multiDimLaneId, isRepresentativeLane] =
        delinearize(rewriter, loc, srcLayout, srcShape, kLane, laneId);
    auto kWarp = rewriter.getStringAttr("warp");
    auto [multiDimWarpId, isRepresentativeWarp] =
        delinearize(rewriter, loc, srcLayout, srcShape, kWarp, warpId);

    Value laneIdAxis = multiDimLaneId[axis];
    Value laneZero = b.icmp_eq(laneIdAxis, b.i32_val(0));
    Value write =
        b.and_(b.and_(isRepresentativeLane, isRepresentativeWarp), laneZero);

    Value warpIdAxis = multiDimWarpId[axis];

    auto smemOrder = helper.getOrderWithAxisAtBeginning();
    for (auto &it : accs) {
      const SmallVector<unsigned> &key = it.first;
      SmallVector<Value> &acc = it.second;

      SmallVector<Value> writeIdx = indices[key];
      writeIdx[axis] = warpIdAxis;
      Value writeOffset =
          linearize(rewriter, loc, writeIdx, smemShape, smemOrder);
      for (unsigned i = 0; i < op.getNumOperands(); ++i) {
        auto elemTy = getElementType(op, i);
        Value writePtr =
            b.gep(smemBases[i].getType(), elemTy, smemBases[i], writeOffset);
        targetInfo.storeShared(rewriter, loc, writePtr, acc[i], write);
      }
    }
  }

  void syncInterWarp(ConversionPatternRewriter &rewriter, Location loc,
                     triton::ReduceOp op, ReduceOpHelper &helper) const {
    auto mod = op->getParentOfType<ModuleOp>();
    unsigned numLanes = triton::gpu::TritonGPUDialect::getThreadsPerWarp(mod);
    if (auto sg = getDisjointReduceSubgroup(op, helper, numLanes)) {
      auto b = TritonLLVMOpBuilder(loc, rewriter);
      auto [laneId, warpId] = getLaneAndWarpId(rewriter, loc);
      Value subgroupId = b.lshr(warpId, b.i32_val(sg->log2InterWarps));
      if (targetInfo.subgroupBarrier(loc, rewriter, subgroupId,
                                     sg->numSubgroupThreads))
        return;
    }
    targetInfo.barrier(loc, rewriter, /*isWarpSync=*/false);
  }

  // Directly vector-load all sizeInterWarps contiguous partials from SMEM and
  // combine them locally in registers, eliminating the second warp-0 shuffle,
  // SMEM write-back, and second CTA barrier.
  void directGatherAndPackResult(ReduceOpHelper &helper,
                                 SmallVector<unsigned> smemShape,
                                 SmallVector<Value> &smemBases,
                                 ConversionPatternRewriter &rewriter) const {
    triton::ReduceOp op = helper.getOperation();
    Location loc = op.getLoc();
    auto b = TritonLLVMOpBuilder(loc, rewriter);
    unsigned axis = op.getAxis();
    unsigned sizeInterWarps = helper.getInterWarpSizeWithUniqueData();
    auto smemOrder = helper.getOrderWithAxisAtBeginning();
    unsigned numOps = op.getNumOperands();

    auto gatherAtOffset = [&](Value readOffset) -> SmallVector<Value> {
      SmallVector<SmallVector<Value>> laneAccs(sizeInterWarps);
      for (unsigned w = 0; w < sizeInterWarps; ++w)
        laneAccs[w].reserve(numOps);

      for (unsigned i = 0; i < numOps; ++i) {
        Type elemTy = getElementType(op, i);
        unsigned bw = elemTy.getIntOrFloatBitWidth();
        unsigned vecWidth = std::min<unsigned>(sizeInterWarps, 128 / bw);
        unsigned numVecs = sizeInterWarps / vecWidth;
        for (unsigned v = 0; v < numVecs; ++v) {
          Value off = (v == 0) ? readOffset
                               : b.add(readOffset, b.i32_val(v * vecWidth));
          Value readPtr =
              b.gep(smemBases[i].getType(), elemTy, smemBases[i], off);
          if (vecWidth > 1) {
            auto vecTy =
                VectorType::get({static_cast<int64_t>(vecWidth)}, elemTy);
            Value vec = b.load(vecTy, readPtr);
            for (unsigned u = 0; u < vecWidth; ++u)
              laneAccs[v * vecWidth + u].push_back(
                  b.extract_element(vec, b.i32_val(u)));
          } else {
            laneAccs[v].push_back(b.load(elemTy, readPtr));
          }
        }
      }
      // Binary-tree combine matching warpReduce order: (0 op N/2), ...
      for (unsigned step = sizeInterWarps / 2; step >= 1; step >>= 1) {
        for (unsigned w = 0; w < step; ++w) {
          accumulate(loc, rewriter, op.getCombineOp(), laneAccs[w],
                     laneAccs[w + step]);
        }
      }
      return laneAccs[0];
    };

    SmallVector<Value> results(numOps);
    if (auto resultTy0 =
            dyn_cast<RankedTensorType>(op.getResult()[0].getType())) {
      auto resultLayout = cast<SliceEncodingAttr>(resultTy0.getEncoding());
      unsigned resultElems = getTotalElemsPerThread(resultTy0);
      auto resultIndices =
          emitIndices(loc, rewriter, targetInfo, resultLayout, resultTy0, true);
      auto resultShape = resultTy0.getShape();
      assert(resultIndices.size() == resultElems);

      SmallVector<SmallVector<Value>> allResultVals(
          numOps, SmallVector<Value>(resultElems));
      for (unsigned j = 0; j < resultElems; ++j) {
        SmallVector<Value> readIdx = resultIndices[j];
        readIdx.insert(readIdx.begin() + axis, b.i32_val(0));
        for (size_t resultIdx = 0, resultDim = resultShape.size();
             resultIdx < resultDim; ++resultIdx) {
          auto smemIdx = resultIdx < axis ? resultIdx : resultIdx + 1;
          if (resultShape[resultIdx] > smemShape[smemIdx]) {
            readIdx[smemIdx] =
                b.urem(readIdx[smemIdx], b.i32_val(smemShape[smemIdx]));
          }
        }
        Value readOffset =
            linearize(rewriter, loc, readIdx, smemShape, smemOrder);
        auto combined = gatherAtOffset(readOffset);
        for (unsigned i = 0; i < numOps; ++i)
          allResultVals[i][j] = combined[i];
      }
      for (unsigned i = 0; i < numOps; ++i) {
        auto resTy = cast<RankedTensorType>(op.getResult()[i].getType());
        results[i] = packLLElements(loc, getTypeConverter(), allResultVals[i],
                                    rewriter, resTy);
      }
    } else {
      auto combined = gatherAtOffset(b.i32_val(0));
      for (unsigned i = 0; i < numOps; ++i)
        results[i] = combined[i];
    }
    rewriter.replaceOp(op, results);
  }
};

struct SubgroupLocalBarrierOpConversion
    : public ConvertOpToLLVMPattern<triton::gpu::LocalBarrierOp> {
  SubgroupLocalBarrierOpConversion(const LLVMTypeConverter &converter,
                                   const ppu::TargetInfo &targetInfo,
                                   PatternBenefit benefit)
      : ConvertOpToLLVMPattern<triton::gpu::LocalBarrierOp>(converter, benefit),
        targetInfo(targetInfo) {}

  LogicalResult
  matchAndRewrite(triton::gpu::LocalBarrierOp op, OpAdaptor adaptor,
                  ConversionPatternRewriter &rewriter) const override {
    auto sgAttr = op->getAttrOfType<DenseI32ArrayAttr>(kSubgroupBarrierAttr);
    if (!sgAttr)
      return failure();
    ArrayRef<int32_t> vals = sgAttr.asArrayRef();
    if (vals.size() != 2)
      return failure();
    Location loc = op.getLoc();
    auto b = TritonLLVMOpBuilder(loc, rewriter);
    auto [laneId, warpId] = getLaneAndWarpId(rewriter, loc);
    Value subgroupId = b.lshr(warpId, b.i32_val(vals[0]));
    if (!targetInfo.subgroupBarrier(loc, rewriter, subgroupId,
                                    static_cast<unsigned>(vals[1])))
      return failure();
    rewriter.eraseOp(op);
    return success();
  }

private:
  const ppu::TargetInfo &targetInfo;
};

} // namespace

void mlir::triton::ppu::populateReduceOpToLLVMPatterns(
    LLVMTypeConverter &typeConverter, const TargetInfo &targetInfo,
    RewritePatternSet &patterns, PatternBenefit benefit) {
  // Higher benefit than default ReduceOpConversion so PPU direct-gather
  // inter-warp reductions match first while other reduces fall through.
  patterns.add<PPUReduceOpConversion>(typeConverter, targetInfo,
                                      benefit.getBenefit() + 1);
  // Higher benefit than default and backend local barrier patterns so tagged
  // inter-reduce barriers lower to subgroup syncs.
  patterns.add<SubgroupLocalBarrierOpConversion>(typeConverter, targetInfo,
                                                 benefit.getBenefit() + 2);
}

void mlir::triton::ppu::tagInterReduceSubgroupBarriers(ModuleOp mod) {
  MLIRContext *context = mod.getContext();
  unsigned numLanes = triton::gpu::TritonGPUDialect::getThreadsPerWarp(mod);
  auto getEligibleSubgroup =
      [&](triton::ReduceOp red) -> std::optional<DisjointSubgroupInfo> {
    ReduceOpHelper helper(red);
    if (!helper.isReduceWithinCTA() || helper.isWarpSynchronous())
      return std::nullopt;
    auto smemShape = helper.getScratchRepShape();
    if (!canDirectGatherInterWarp(red, helper, smemShape))
      return std::nullopt;
    return getDisjointReduceSubgroup(red, helper, numLanes);
  };

  mod.walk([&](FunctionOpInterface func) {
    if (hasNamedBarrierOrWarpSpecialize(func))
      return;
    func.walk([&](triton::gpu::LocalBarrierOp barOp) {
      auto isPureRegOp = [](Operation *op) {
        if (op->getNumRegions() > 0)
          return false;
        if (isMemoryEffectFree(op))
          return true;
        return isa<triton::ExpandDimsOp, triton::BroadcastOp, triton::SplatOp,
                   triton::TransOp, triton::BitcastOp>(op);
      };
      Operation *prev = barOp->getPrevNode();
      while (prev && isPureRegOp(prev))
        prev = prev->getPrevNode();
      auto prevRed = dyn_cast_or_null<triton::ReduceOp>(prev);
      if (!prevRed)
        return;
      Operation *next = barOp->getNextNode();
      while (next && isPureRegOp(next))
        next = next->getNextNode();
      auto nextRed = dyn_cast_or_null<triton::ReduceOp>(next);
      if (!nextRed)
        return;
      auto sgPrev = getEligibleSubgroup(prevRed);
      auto sgNext = getEligibleSubgroup(nextRed);
      if (!sgPrev || !sgNext || *sgPrev != *sgNext)
        return;
      // Require identical scratch slice layout and uniform operand width so
      // each subgroup reuses only its own bytes across consecutive reduces.
      if (prevRed.getAxis() != nextRed.getAxis() ||
          prevRed.getNumOperands() != nextRed.getNumOperands() ||
          prevRed.getInputTypes()[0] != nextRed.getInputTypes()[0])
        return;
      unsigned baseBitWidth = cast<RankedTensorType>(prevRed.getInputTypes()[0])
                                  .getElementType()
                                  .getIntOrFloatBitWidth();
      auto hasUniformBitWidth = [&](triton::ReduceOp red) {
        for (Type ty : red.getInputTypes()) {
          Type elemTy = cast<RankedTensorType>(ty).getElementType();
          if (!elemTy.isIntOrFloat() ||
              elemTy.getIntOrFloatBitWidth() != baseBitWidth)
            return false;
        }
        return true;
      };
      if (!hasUniformBitWidth(prevRed) || !hasUniformBitWidth(nextRed))
        return;
      // Ensure no cross-subgroup SMEM write before prevRed relies on barOp,
      // and no SMEM buffer read before prevRed is overwritten after nextRed
      // before the next full barrier.
      DenseSet<Value> readBeforePrev;
      for (Operation *cur = prevRed->getPrevNode(); cur;
           cur = cur->getPrevNode()) {
        if (isa<triton::gpu::LocalBarrierOp, mlir::gpu::BarrierOp>(cur))
          break;
        if (isa<triton::gpu::LocalStoreOp,
                triton::gpu::AsyncCopyGlobalToLocalOp>(cur))
          return;
        if (auto load = dyn_cast<triton::gpu::LocalLoadOp>(cur))
          readBeforePrev.insert(load.getSrc());
      }
      for (Operation *cur = nextRed->getNextNode(); cur;
           cur = cur->getNextNode()) {
        if (isa<triton::gpu::LocalBarrierOp, mlir::gpu::BarrierOp>(cur))
          break;
        if (auto st = dyn_cast<triton::gpu::LocalStoreOp>(cur))
          if (readBeforePrev.contains(st.getDst()))
            return;
        if (auto cp = dyn_cast<triton::gpu::AsyncCopyGlobalToLocalOp>(cur))
          if (readBeforePrev.contains(cp.getResult()))
            return;
      }
      barOp->setAttr(
          kSubgroupBarrierAttr,
          DenseI32ArrayAttr::get(
              context, {static_cast<int32_t>(sgPrev->log2InterWarps),
                        static_cast<int32_t>(sgPrev->numSubgroupThreads)}));
    });
  });
}
