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

#include "BarrierUtility.h"
#include "PatternTritonGPUOpToLLVM.h"
#include "TargetInfo.h"
#include "lib/Conversion/TritonGPUToLLVM/ReduceScanCommon.h"
#include "mlir/Dialect/Arith/IR/Arith.h"
#include "mlir/Dialect/GPU/IR/GPUDialect.h"
#include "mlir/Dialect/LLVMIR/LLVMDialect.h"
#include "mlir/IR/BuiltinOps.h"
#include "mlir/Interfaces/ControlFlowInterfaces.h"
#include "mlir/Interfaces/FunctionInterfaces.h"
#include "mlir/Interfaces/SideEffectInterfaces.h"
#include "mlir/Support/LLVM.h"
#include "triton/Analysis/Allocation.h"
#include "triton/Analysis/Utility.h"
#include "triton/Conversion/TritonGPUToLLVM/Utility.h"
#include "triton/Dialect/Triton/IR/Dialect.h"
#include "triton/Dialect/Triton/IR/Utility.h"
#include "triton/Dialect/TritonGPU/IR/Dialect.h"
#include "triton/Dialect/TritonNvidiaGPU/IR/Dialect.h"
#include "llvm/ADT/MapVector.h"
#include "llvm/ADT/SetVector.h"
#include "llvm/Support/MathExtras.h"
#include <algorithm>
#include <deque>
#include <limits>
#include <map>
#include <numeric>
#include <optional>
#include <set>

using namespace mlir;
using namespace mlir::triton;
using namespace mlir::triton::ppu;

using ::mlir::LLVM::linearize;
using ::mlir::triton::gpu::getTotalElemsPerThread;

namespace {

constexpr StringRef kSubgroupBarrierAttr = "ppu.subgroup_barrier";

struct DisjointSubgroupInfo {
  unsigned log2InterWarps = 0;
  unsigned numSubgroupThreads = 0;

  bool operator==(const DisjointSubgroupInfo &other) const {
    return log2InterWarps == other.log2InterWarps &&
           numSubgroupThreads == other.numSubgroupThreads;
  }
  bool operator!=(const DisjointSubgroupInfo &other) const {
    return !(*this == other);
  }
  bool operator<(const DisjointSubgroupInfo &other) const {
    return std::tie(log2InterWarps, numSubgroupThreads) <
           std::tie(other.log2InterWarps, other.numSubgroupThreads);
  }
};

// Complete physical byte-to-subgroup ownership signature for a reduction's
// scratch buffer. Two reductions with identical physical scratch intervals and
// identical SubgroupSliceSig guarantee that every byte offset within the
// scratch interval is accessed exclusively by the exact same warp subgroup.
struct SubgroupSliceSig {
  DisjointSubgroupInfo sg;
  unsigned axis = 0;
  SmallVector<unsigned> smemShape;
  SmallVector<unsigned> smemOrder;
  SmallVector<unsigned> operandBitWidths;
  SmallVector<SmallVector<int32_t>> upperWarpBases;

  bool operator==(const SubgroupSliceSig &other) const {
    return sg == other.sg && axis == other.axis &&
           smemShape == other.smemShape && smemOrder == other.smemOrder &&
           operandBitWidths == other.operandBitWidths &&
           upperWarpBases == other.upperWarpBases;
  }
  bool operator!=(const SubgroupSliceSig &other) const {
    return !(*this == other);
  }
  bool operator<(const SubgroupSliceSig &other) const {
    return std::tie(sg, axis, smemShape, smemOrder, operandBitWidths,
                    upperWarpBases) <
           std::tie(other.sg, other.axis, other.smemShape, other.smemOrder,
                    other.operandBitWidths, other.upperWarpBases);
  }
};

bool hasUnsupportedSyncOrWarpSpecialize(FunctionOpInterface func) {
  bool found = false;
  func.walk([&](Operation *child) {
    // Triton inline assembly is still opaque here. It becomes LLVM inline
    // assembly only after the barrier plan has been computed.
    auto asmOp = dyn_cast<triton::ElementwiseInlineAsmOp>(child);
    if (asmOp && !asmOp.getPure())
      found = true;
    StringRef name = child->getName().getStringRef();
    if (name == "ttg.warp_specialize" ||
        name == "ttg.warp_specialize_partitions" ||
        name.contains("barrier_named") || isa<LLVM::InlineAsmOp>(child)) {
      found = true;
    }
  });
  return found;
}

// Check legality and profitability of PPU direct inter-warp vector gather vs
// upstream two-stage shuffle reduction.
//
// Direct gather eliminates the second warp-0 shuffle, SMEM write-back, and
// second barrier, but replicates the inter-warp gather loads and (W-1) combine
// operations across every thread holding an output element. For large
// multi-operand or complex-combiner reductions (e.g. 2D ArgMax/Welford or wide
// 64-bit reductions), this replication increases register pressure and
// instruction count over two-stage reduction, so we gate it with explicit
// register, vector-load, and combine-op ceilings.
bool shouldUseDirectGather(triton::ReduceOp op, ReduceOpHelper &helper,
                           ArrayRef<unsigned> smemShape) {
  unsigned sizeInterWarps = helper.getInterWarpSizeWithUniqueData();
  if (sizeInterWarps != 2 && sizeInterWarps != 4 && sizeInterWarps != 8)
    return false;
  if (smemShape[op.getAxis()] != sizeInterWarps)
    return false;

  Region &combineRegion = op.getCombineOp();
  if (!combineRegion.hasOneBlock())
    return false;
  unsigned combineOpCount = 0;
  for (Operation &bodyOp : combineRegion.front().without_terminator()) {
    if (bodyOp.getNumRegions() > 0 || !isMemoryEffectFree(&bodyOp))
      return false;
    ++combineOpCount;
  }

  unsigned gatherRegsPerOutput = 0;
  unsigned vecLoadsPerOutput = 0;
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
    unsigned vecWidth = std::min<unsigned>(sizeInterWarps, 128 / bw);
    vecLoadsPerOutput += sizeInterWarps / vecWidth;
    gatherRegsPerOutput += (sizeInterWarps * bw) / 32;
  }

  unsigned numUniqueOutputs = 1;
  if (auto resultTy0 =
          dyn_cast<RankedTensorType>(op.getResult()[0].getType())) {
    auto resultLayout = cast<SliceEncodingAttr>(resultTy0.getEncoding());
    auto offsets = emitOffsetForLayout(resultLayout, resultTy0);
    std::set<SmallVector<unsigned>> uniqueOffsets(offsets.begin(),
                                                  offsets.end());
    numUniqueOutputs = static_cast<unsigned>(uniqueOffsets.size());
  }

  // Calibrated on PPU-ZW810E across W in {2, 4, 8}, 16/32/64-bit dtypes, and
  // 1D/2D single- and multi-operand reductions: total per-thread gather
  // pressure >= 16 32-bit registers (e.g. fp64 W=8, 4-row/thread W>=4 2D
  // softmax, or multi-row 2D ArgMax/Welford) regresses vs two-stage reduction
  // due to replicated wide SMEM loads and combine ALU ops.
  constexpr unsigned kMaxTotalGatherRegs = 8;
  constexpr unsigned kMaxTotalVecLoads = 4;
  constexpr unsigned kMaxTotalCombineOps = 16;
  if (numUniqueOutputs * gatherRegsPerOutput > kMaxTotalGatherRegs)
    return false;
  if (numUniqueOutputs * vecLoadsPerOutput > kMaxTotalVecLoads)
    return false;
  if (numUniqueOutputs * (sizeInterWarps - 1) * combineOpCount >
      kMaxTotalCombineOps)
    return false;
  return true;
}

// Determine whether warps partition into disjoint reduction subgroups whose
// scratch slices never overlap, and whether physical named barrier ids
// [1 .. numSubgroups] are free within the enclosing function.
std::optional<SubgroupSliceSig>
getDisjointReduceSubgroupSig(triton::ReduceOp op, ReduceOpHelper &helper,
                             unsigned numLanes) {
  unsigned sizeInterWarps = helper.getInterWarpSizeWithUniqueData();
  unsigned numWarps = triton::gpu::lookupNumWarps(op);
  if (sizeInterWarps <= 1 || sizeInterWarps >= numWarps ||
      !llvm::isPowerOf2_32(sizeInterWarps) || !llvm::isPowerOf2_32(numWarps))
    return std::nullopt;

  unsigned numSubgroups = numWarps / sizeInterWarps;
  if (1 + numSubgroups > kPPUNumBarriers)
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
  SmallVector<SmallVector<int32_t>> upperWarpBases;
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
      upperWarpBases.emplace_back(basis.begin(), basis.end());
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

  SubgroupSliceSig sig;
  sig.sg = DisjointSubgroupInfo{k, sizeInterWarps * numLanes};
  sig.axis = axis;
  sig.smemShape = helper.getScratchRepShape();
  sig.smemOrder = helper.getOrderWithAxisAtBeginning();
  for (Type ty : op.getInputTypes()) {
    Type elemTy = cast<RankedTensorType>(ty).getElementType();
    if (!elemTy.isIntOrFloat())
      return std::nullopt;
    sig.operandBitWidths.push_back(elemTy.getIntOrFloatBitWidth());
  }
  sig.upperWarpBases = std::move(upperWarpBases);
  return sig;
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
    if (!shouldUseDirectGather(op, helper, smemShape))
      return failure();

    Location loc = op->getLoc();
    auto srcValues = unpackInputs(loc, op, adaptor, rewriter);
    std::map<SmallVector<unsigned>, SmallVector<Value>> accs;
    std::map<SmallVector<unsigned>, SmallVector<Value>> indices;

    reduceWithinThreads(helper, srcValues, accs, indices, rewriter);
    reduceWithinWarps(helper, accs, rewriter);

    SmallVector<unsigned> opBaseAligns;
    SmallVector<Value> smemBases = getPPUSmemBasesAndAligns(
        op, product<unsigned>(smemShape), rewriter, opBaseAligns);
    storeWarpReduceToSharedMemory(helper, accs, indices, smemBases, rewriter);
    syncInterWarp(rewriter, loc, op);
    directGatherAndPackResult(helper, smemShape, smemBases, opBaseAligns,
                              rewriter);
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
    for (auto &it : accs)
      warpReduce(rewriter, op.getLoc(), it.second, op, sizeIntraWarps,
                 threadOffsetOnReductionAxis);
  }

  // Compute PPU scratch base pointers and provable byte alignments in a single
  // deterministic layout pass (bitwidth descending, operand index ascending)
  // shared by both the inter-warp store and direct vector gather loads.
  SmallVector<Value>
  getPPUSmemBasesAndAligns(triton::ReduceOp op, unsigned elems,
                           ConversionPatternRewriter &rewriter,
                           SmallVectorImpl<unsigned> &opBaseAligns) const {
    unsigned numOps = op.getNumOperands();
    if (numOps == 0) {
      opBaseAligns.clear();
      return {};
    }

    auto loc = op.getLoc();
    auto b = TritonLLVMOpBuilder(loc, rewriter);
    SmallVector<unsigned> indices(numOps);
    std::iota(indices.begin(), indices.end(), 0);
    auto elemTypes = op.getElementTypes();
    std::sort(indices.begin(), indices.end(), [&](unsigned i, unsigned j) {
      unsigned bwI = elemTypes[i].getIntOrFloatBitWidth();
      unsigned bwJ = elemTypes[j].getIntOrFloatBitWidth();
      if (bwI != bwJ)
        return bwI > bwJ;
      return i < j;
    });

    auto basePtr =
        LLVM::getSharedMemoryBase(loc, rewriter, targetInfo, op.getOperation());

    // Starting alignment comes from `global_smem` (created with 16-byte
    // alignment in TritonGPUToLLVM.cpp::initSharedMemory) intersected with
    // this op's `allocation.offset` (128-byte aligned in Allocation.cpp,
    // including device-function call-site frames).
    unsigned curAlign = 1;
    if (auto mod = op->getParentOfType<ModuleOp>()) {
      if (auto globalBase = mod.lookupSymbol<LLVM::GlobalOp>("global_smem")) {
        if (auto align = globalBase.getAlignment())
          curAlign = static_cast<unsigned>(*align);
      }
    }
    if (auto func = op->getParentOfType<FunctionOpInterface>();
        func && !triton::isKernel(func)) {
      curAlign = std::gcd(curAlign, 128u);
    }
    if (auto offsetAttr = op->getAttrOfType<IntegerAttr>("allocation.offset")) {
      uint64_t offset = offsetAttr.getValue().getZExtValue();
      if (offset != 0)
        curAlign = static_cast<unsigned>(std::gcd<uint64_t>(curAlign, offset));
    }

    opBaseAligns.assign(numOps, 1);
    SmallVector<Value> smemBases(numOps);
    for (unsigned i = 0; i < numOps; ++i) {
      unsigned idx = indices[i];
      if (i == 0) {
        smemBases[idx] = basePtr;
      } else {
        unsigned prevIdx = indices[i - 1];
        smemBases[idx] = b.gep(basePtr.getType(), getElementType(op, prevIdx),
                               smemBases[prevIdx], b.i32_val(elems));
      }
      opBaseAligns[idx] = curAlign;
      unsigned elemBytes =
          (getElementType(op, idx).getIntOrFloatBitWidth() + 7) / 8;
      curAlign = std::gcd(curAlign, elems * elemBytes);
    }
    return smemBases;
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
    auto srcLayout = mlir::cast<triton::gpu::DistributedEncodingTrait>(
        helper.getSrcLayout());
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

  // Only emit a subgroup barrier when planSubgroupReduceBarriers has proven
  // whole-function CFG & SMEM safety and tagged this ReduceOp.
  void syncInterWarp(ConversionPatternRewriter &rewriter, Location loc,
                     triton::ReduceOp op) const {
    if (auto sgAttr =
            op->getAttrOfType<DenseI32ArrayAttr>(kSubgroupBarrierAttr)) {
      ArrayRef<int32_t> vals = sgAttr.asArrayRef();
      if (vals.size() == 2) {
        auto b = TritonLLVMOpBuilder(loc, rewriter);
        auto [laneId, warpId] = getLaneAndWarpId(rewriter, loc);
        Value subgroupId = b.lshr(warpId, b.i32_val(vals[0]));
        if (targetInfo.subgroupBarrier(loc, rewriter, subgroupId,
                                       static_cast<unsigned>(vals[1])))
          return;
      }
    }
    targetInfo.barrier(loc, rewriter, /*isWarpSync=*/false);
  }

  // Directly vector-load all sizeInterWarps contiguous partials from SMEM and
  // combine them locally in registers, eliminating the second warp-0 shuffle,
  // SMEM write-back, and second CTA barrier.
  void directGatherAndPackResult(ReduceOpHelper &helper,
                                 SmallVector<unsigned> smemShape,
                                 SmallVector<Value> &smemBases,
                                 ArrayRef<unsigned> opBaseAligns,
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
        unsigned elemBytes = bw / 8;
        unsigned vecWidth = std::min<unsigned>(sizeInterWarps, 128 / bw);
        unsigned numVecs = sizeInterWarps / vecWidth;
        unsigned vecBytes = vecWidth * elemBytes;
        unsigned loadAlign = std::min<unsigned>(
            vecBytes, std::gcd(opBaseAligns[i], sizeInterWarps * elemBytes));
        for (unsigned v = 0; v < numVecs; ++v) {
          Value off = (v == 0) ? readOffset
                               : b.add(readOffset, b.i32_val(v * vecWidth));
          Value readPtr =
              b.gep(smemBases[i].getType(), elemTy, smemBases[i], off);
          if (vecWidth > 1) {
            auto vecTy =
                VectorType::get({static_cast<int64_t>(vecWidth)}, elemTy);
            auto loadOp = b.load(vecTy, readPtr);
            loadOp.setAlignment(loadAlign);
            Value vec = loadOp.getResult();
            for (unsigned u = 0; u < vecWidth; ++u)
              laneAccs[v * vecWidth + u].push_back(
                  b.extract_element(vec, b.i32_val(u)));
          } else {
            auto loadOp = b.load(elemTy, readPtr);
            loadOp.setAlignment(loadAlign);
            laneAccs[v].push_back(loadOp.getResult());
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
      auto resultOffsets = emitOffsetForLayout(resultLayout, resultTy0);
      auto resultIndices =
          emitIndices(loc, rewriter, targetInfo, resultLayout, resultTy0, true);
      auto resultShape = resultTy0.getShape();
      assert(resultIndices.size() == resultElems);

      // Deduplicate broadcasted output registers by layout offset so each
      // unique output element is gathered and combined only once per thread.
      std::map<SmallVector<unsigned>, SmallVector<Value>> gatheredByOffset;
      SmallVector<SmallVector<Value>> allResultVals(
          numOps, SmallVector<Value>(resultElems));
      for (unsigned j = 0; j < resultElems; ++j) {
        auto it = gatheredByOffset.find(resultOffsets[j]);
        if (it == gatheredByOffset.end()) {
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
          it = gatheredByOffset
                   .emplace(resultOffsets[j], gatherAtOffset(readOffset))
                   .first;
        }
        for (unsigned i = 0; i < numOps; ++i)
          allResultVals[i][j] = it->second[i];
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

//===----------------------------------------------------------------------===//
// Whole-function CFG & physical-SMEM subgroup barrier verifier
//===----------------------------------------------------------------------===//

using BlameSet = std::set<Operation *>;
using SmemInterval = Interval<size_t>;
using VirtualBlock = std::pair<Block *, Operation *>;

struct CandidateReduceInfo {
  SmemInterval interval;
  SubgroupSliceSig sig;
};

struct SgPendingKey {
  SmemInterval interval;
  SubgroupSliceSig sig;

  bool operator==(const SgPendingKey &o) const {
    return interval == o.interval && sig == o.sig;
  }
  bool operator<(const SgPendingKey &o) const {
    return std::tie(interval, sig) < std::tie(o.interval, o.sig);
  }
};

struct SgPendingState {
  bool synced = false;
  BlameSet blame;

  bool operator==(const SgPendingState &o) const {
    return synced == o.synced && blame == o.blame;
  }
  void join(const SgPendingState &o) {
    // Conservative join: synced only if synced on ALL incoming paths.
    synced = synced && o.synced;
    blame.insert(o.blame.begin(), o.blame.end());
  }
};

struct VerifyState {
  // Pending CTA-wide reads/writes with the set of downgraded subgroup ops
  // crossed since the access was issued. Empty blame means MembarAnalysis has
  // already verified the access up to this point without crossing a downgrade.
  std::map<SmemInterval, BlameSet> ctaReads;
  std::map<SmemInterval, BlameSet> ctaWrites;
  // Pending subgroup-only reduce accesses awaiting either matching same-slice
  // subgroup synchronization or a full CTA barrier.
  std::map<SgPendingKey, SgPendingState> sgPending;
  // Hardware named-barrier topologies currently active since the last full CTA
  // barrier. Mixing distinct topologies without an intervening CTA barrier
  // risks barrier-ID [1..numSubgroups] collision across warps.
  std::map<DisjointSubgroupInfo, BlameSet> activeSgEpochs;

  bool operator==(const VerifyState &o) const {
    return ctaReads == o.ctaReads && ctaWrites == o.ctaWrites &&
           sgPending == o.sgPending && activeSgEpochs == o.activeSgEpochs;
  }

  void clearCTA() {
    ctaReads.clear();
    ctaWrites.clear();
    sgPending.clear();
    activeSgEpochs.clear();
  }

  void join(const VerifyState &o) {
    for (const auto &[iv, blame] : o.ctaReads) {
      auto &dst = ctaReads[iv];
      dst.insert(blame.begin(), blame.end());
    }
    for (const auto &[iv, blame] : o.ctaWrites) {
      auto &dst = ctaWrites[iv];
      dst.insert(blame.begin(), blame.end());
    }
    for (const auto &[key, st] : o.sgPending) {
      auto [it, inserted] = sgPending.emplace(key, st);
      if (!inserted)
        it->second.join(st);
    }
    for (const auto &[sg, blame] : o.activeSgEpochs) {
      auto &dst = activeSgEpochs[sg];
      dst.insert(blame.begin(), blame.end());
    }
  }
};

SmemInterval allSharedInterval() {
  return SmemInterval(0, std::numeric_limits<size_t>::max());
}

void addBlameToAllCta(VerifyState &state, Operation *downgradedOp) {
  for (auto &[_, blame] : state.ctaReads)
    blame.insert(downgradedOp);
  for (auto &[_, blame] : state.ctaWrites)
    blame.insert(downgradedOp);
}

// Matches shared MemDescType and address-space-3 Triton pointers (scalar,
// tensor pointer, or tensor of pointers) for conservative SMEM tracking when
// an op's explicit memory effect lacks a local Allocation buffer ID.
bool isSharedMemoryValue(Value value) {
  Type type = value.getType();
  if (auto memDesc = dyn_cast<triton::gpu::MemDescType>(type))
    return isa_and_nonnull<triton::gpu::SharedMemorySpaceAttr>(
        memDesc.getMemorySpace());
  if (auto tensor = dyn_cast<RankedTensorType>(type))
    type = tensor.getElementType();
  if (auto pointer = dyn_cast<triton::PointerType>(type))
    return pointer.getAddressSpace() == 3;
  return false;
}

void collectExplicitMemEffects(Operation *op, Allocation *alloc,
                               SmallVectorImpl<SmemInterval> &reads,
                               SmallVectorImpl<SmemInterval> &writes) {
  bool sawAnyExplicitEffect = false;
  if (auto memEffectOp = dyn_cast<MemoryEffectOpInterface>(op)) {
    SmallVector<SideEffects::EffectInstance<MemoryEffects::Effect>> effects;
    memEffectOp.getEffects(effects);
    for (const auto &eff : effects) {
      bool isWrite = isa<MemoryEffects::Write>(eff.getEffect());
      bool isRead = isa<MemoryEffects::Read>(eff.getEffect());
      if (!isWrite && !isRead)
        continue;
      Value val = eff.getValue();
      if (!val) {
        if (isa<triton::gpu::SharedMemory, triton::SharedMemory>(
                eff.getResource())) {
          (isWrite ? writes : reads).push_back(allSharedInterval());
          sawAnyExplicitEffect = true;
        }
        continue;
      }
      auto bufferIds = alloc->getBufferIds(val);
      bool addedForVal = false;
      for (auto bufId : bufferIds) {
        if (bufId == Allocation::InvalidBufferId)
          continue;
        SmemInterval iv = alloc->getAllocatedInterval(bufId);
        (isWrite ? writes : reads).push_back(iv);
        addedForVal = true;
        sawAnyExplicitEffect = true;
      }
      if (!addedForVal && (isSharedMemoryValue(val) ||
                           isa<triton::gpu::SharedMemory>(eff.getResource()))) {
        (isWrite ? writes : reads).push_back(allSharedInterval());
        sawAnyExplicitEffect = true;
      }
    }
  }
  // LocalAllocOp with an initializer tensor writes its allocated buffer.
  if (auto allocOp = dyn_cast<triton::gpu::LocalAllocOp>(op)) {
    if (allocOp.getSrc()) {
      for (auto bufId : alloc->getBufferIds(allocOp.getResult())) {
        if (bufId != Allocation::InvalidBufferId)
          writes.push_back(alloc->getAllocatedInterval(bufId));
      }
    }
    return;
  }
  // Pure ops (e.g. MemDesc views, tle.local_pointers, pointer arithmetic) and
  // LocalDeallocOp do not read or write SMEM contents.
  if (isMemoryEffectFree(op) || isa<triton::gpu::LocalDeallocOp>(op))
    return;
  // Conservatively track any backend/dialect op that touches shared-memory
  // values without declaring matching explicit MemoryEffectOpInterface effects
  // (e.g. async AIU copies).
  if (!sawAnyExplicitEffect) {
    auto addSharedValue = [&](Value v) {
      if (!isSharedMemoryValue(v))
        return;
      auto bufferIds = alloc->getBufferIds(v);
      bool added = false;
      for (auto bufId : bufferIds) {
        if (bufId != Allocation::InvalidBufferId) {
          SmemInterval iv = alloc->getAllocatedInterval(bufId);
          reads.push_back(iv);
          writes.push_back(iv);
          added = true;
        }
      }
      if (!added) {
        reads.push_back(allSharedInterval());
        writes.push_back(allSharedInterval());
      }
    };
    for (Value v : op->getOperands())
      addSharedValue(v);
    for (Value v : op->getResults())
      addSharedValue(v);
  }
}

void checkCtaAccessConflicts(const VerifyState &state,
                             ArrayRef<SmemInterval> reads,
                             ArrayRef<SmemInterval> writes,
                             SmallVectorImpl<BlameSet> &conflicts) {
  for (const auto &rIv : reads) {
    for (const auto &[wIv, blame] : state.ctaWrites) {
      if (!blame.empty() && rIv.intersects(wIv))
        conflicts.push_back(blame);
    }
    for (const auto &[sgKey, sgSt] : state.sgPending) {
      if (rIv.intersects(sgKey.interval))
        conflicts.push_back(sgSt.blame);
    }
  }
  for (const auto &wIv : writes) {
    for (const auto &[rIv, blame] : state.ctaReads) {
      if (!blame.empty() && wIv.intersects(rIv))
        conflicts.push_back(blame);
    }
    for (const auto &[prevWIv, blame] : state.ctaWrites) {
      if (!blame.empty() && wIv.intersects(prevWIv))
        conflicts.push_back(blame);
    }
    for (const auto &[sgKey, sgSt] : state.sgPending) {
      if (wIv.intersects(sgKey.interval))
        conflicts.push_back(sgSt.blame);
    }
  }
}

bool collectSuccessors(Operation *termOrRegionOp,
                       SmallVectorImpl<VirtualBlock> &successors) {
  if (isa<BranchOpInterface>(termOrRegionOp)) {
    for (Block *succ : termOrRegionOp->getSuccessors())
      successors.emplace_back(succ, nullptr);
    return true;
  }
  if (auto br = dyn_cast<RegionBranchOpInterface>(termOrRegionOp)) {
    SmallVector<RegionSuccessor> regions;
    br.getSuccessorRegions(RegionBranchPoint::parent(), regions);
    for (RegionSuccessor &region : regions) {
      if (region.isParent())
        successors.emplace_back(br->getBlock(), br.getOperation());
      else
        successors.emplace_back(&region.getSuccessor()->front(), nullptr);
    }
    return true;
  }
  auto rbr = dyn_cast<RegionBranchTerminatorOpInterface>(termOrRegionOp);
  if (rbr && isa<RegionBranchOpInterface>(rbr->getParentOp())) {
    SmallVector<Attribute> operands(rbr->getNumOperands());
    SmallVector<RegionSuccessor> regions;
    rbr.getSuccessorRegions(operands, regions);
    for (RegionSuccessor &region : regions) {
      if (region.isParent()) {
        Operation *parent = rbr->getParentOp();
        successors.emplace_back(parent->getBlock(), parent);
      } else {
        successors.emplace_back(&region.getSuccessor()->front(), nullptr);
      }
    }
    return true;
  }
  if (termOrRegionOp->hasTrait<OpTrait::ReturnLike>())
    return true;
  return false;
}

void planSubgroupReduceBarriersForFunc(
    FunctionOpInterface func, Allocation *alloc, unsigned numLanes,
    const DenseSet<Operation *> &preExistingBarriers) {
  if (!alloc || func.isExternal() || !triton::isKernel(func) ||
      hasUnsupportedSyncOrWarpSpecialize(func))
    return;

  // Collect candidate reduces (S_red) and freshly Membar-inserted barriers
  // (S_bar), along with a deterministic program-order index for retraction.
  DenseMap<Operation *, CandidateReduceInfo> candidateReduces;
  DenseSet<Operation *> candidateBarriers;
  DenseMap<Operation *, unsigned> opOrder;
  unsigned nextOpIdx = 0;
  func.walk([&](Operation *op) {
    opOrder[op] = nextOpIdx++;
    if (auto red = dyn_cast<triton::ReduceOp>(op)) {
      ReduceOpHelper helper(red);
      if (!helper.isReduceWithinCTA() || helper.isWarpSynchronous())
        return;
      auto smemShape = helper.getScratchRepShape();
      if (!shouldUseDirectGather(red, helper, smemShape))
        return;
      auto sig = getDisjointReduceSubgroupSig(red, helper, numLanes);
      if (!sig)
        return;
      auto bufId = alloc->getBufferId(red);
      if (bufId == Allocation::InvalidBufferId)
        return;
      candidateReduces.try_emplace(
          red.getOperation(),
          CandidateReduceInfo{alloc->getAllocatedInterval(bufId),
                              std::move(*sig)});
      return;
    }
    if (auto bar = dyn_cast<triton::gpu::LocalBarrierOp>(op)) {
      if (preExistingBarriers.contains(op))
        return;
      // Never downgrade barriers inserted immediately after async_wait /
      // tma_store_wait to publish async memory operations CTA-wide.
      if (Operation *prev = op->getPrevNode();
          prev &&
          isa<triton::gpu::AsyncWaitOp, triton::nvidia_gpu::TMAStoreWaitOp>(
              prev))
        return;
      candidateBarriers.insert(op);
    }
  });

  if (candidateReduces.empty())
    return;

  // Iterative verification + retraction fixed point. Each retraction shrinks
  // (candidateReduces U candidateBarriers) by at least 1 op, guaranteeing
  // termination and whole-function soundness.
  DenseMap<Operation *, std::set<DisjointSubgroupInfo>> finalBarTopologies;
  while (!candidateReduces.empty()) {
    DenseMap<VirtualBlock, VerifyState> inStates;
    DenseMap<VirtualBlock, VerifyState> outStates;
    std::deque<VirtualBlock> worklist;
    SmallVector<BlameSet> conflicts;
    DenseMap<Operation *, std::set<DisjointSubgroupInfo>> barSeenTopologies;
    bool unhandledControlFlow = false;

    func.walk<WalkOrder::PreOrder>([&](Block *block) {
      if (block->isEntryBlock() &&
          !isa<RegionBranchOpInterface>(block->getParentOp()))
        worklist.emplace_back(block, nullptr);
    });

    while (!worklist.empty() && !unhandledControlFlow) {
      VirtualBlock vblk = worklist.front();
      worklist.pop_front();
      VerifyState state = inStates[vblk];
      SmallVector<VirtualBlock> successors;
      Block::iterator startIt = vblk.second
                                    ? std::next(vblk.second->getIterator())
                                    : vblk.first->begin();

      for (Operation &op : llvm::make_range(startIt, vblk.first->end())) {
        if (op.hasTrait<OpTrait::IsTerminator>() ||
            isa<RegionBranchOpInterface>(op)) {
          if (!collectSuccessors(&op, successors))
            unhandledControlFlow = true;
          break;
        }

        // 1. Barriers (CTA vs candidate subgroup barrier)
        if (isa<mlir::gpu::BarrierOp, triton::gpu::LocalBarrierOp>(op)) {
          if (candidateBarriers.contains(&op)) {
            std::set<DisjointSubgroupInfo> seen;
            for (const auto &[sgKey, _] : state.sgPending)
              seen.insert(sgKey.sig.sg);
            for (const auto &[sg, _] : state.activeSgEpochs)
              seen.insert(sg);
            barSeenTopologies[&op].insert(seen.begin(), seen.end());
            if (seen.size() > 1) {
              conflicts.push_back(BlameSet{&op});
            } else if (seen.size() == 1) {
              DisjointSubgroupInfo sg = *seen.begin();
              state.activeSgEpochs[sg].insert(&op);
              for (auto &[sgKey, sgSt] : state.sgPending) {
                if (sgKey.sig.sg == sg) {
                  sgSt.synced = true;
                  sgSt.blame.insert(&op);
                }
              }
            }
            addBlameToAllCta(state, &op);
          } else {
            state.clearCTA();
          }
          continue;
        }

        // 2. Candidate subgroup ReduceOp
        if (auto redIt = candidateReduces.find(&op);
            redIt != candidateReduces.end()) {
          const CandidateReduceInfo &info = redIt->second;
          const SmemInterval &iv = info.interval;
          const SubgroupSliceSig &sig = info.sig;

          // Phase 1: subgroup writes to iv.
          for (const auto &[rIv, blame] : state.ctaReads) {
            if (iv.intersects(rIv)) {
              BlameSet b = blame;
              if (b.empty())
                b.insert(&op);
              conflicts.push_back(std::move(b));
            }
          }
          for (const auto &[wIv, blame] : state.ctaWrites) {
            if (iv.intersects(wIv)) {
              BlameSet b = blame;
              if (b.empty())
                b.insert(&op);
              conflicts.push_back(std::move(b));
            }
          }
          BlameSet inheritedBlame{&op};
          for (const auto &[sgKey, sgSt] : state.sgPending) {
            if (!iv.intersects(sgKey.interval))
              continue;
            if (sgKey.interval == iv && sgKey.sig == sig && sgSt.synced) {
              inheritedBlame.insert(sgSt.blame.begin(), sgSt.blame.end());
            } else {
              BlameSet b = sgSt.blame;
              b.insert(&op);
              conflicts.push_back(std::move(b));
            }
          }

          // Phase 2: internal subgroup barrier (check named-barrier epoch).
          for (const auto &[epochSg, epochBlame] : state.activeSgEpochs) {
            if (epochSg != sig.sg) {
              BlameSet b = epochBlame;
              b.insert(&op);
              conflicts.push_back(std::move(b));
            }
          }
          state.activeSgEpochs[sig.sg].insert(&op);
          addBlameToAllCta(state, &op);
          for (auto &[sgKey, sgSt] : state.sgPending) {
            if (sgKey.sig.sg == sig.sg) {
              sgSt.synced = true;
              sgSt.blame.insert(&op);
            } else {
              sgSt.blame.insert(&op);
            }
          }

          // Phase 3: subgroup reads from iv.
          SgPendingKey key{iv, sig};
          state.sgPending[key] =
              SgPendingState{/*synced=*/false, std::move(inheritedBlame)};
          continue;
        }

        // 3. Conservative handling of calls, ArriveBarrierOp, and unexpected
        //    region-bearing ops.
        if (isa<triton::CallOp, triton::nvidia_gpu::ArriveBarrierOp>(op) ||
            (op.getNumRegions() > 0 &&
             !isa<triton::ReduceOp, triton::ScanOp>(op))) {
          SmemInterval allIv = allSharedInterval();
          SmallVector<SmemInterval, 1> allVec{allIv};
          checkCtaAccessConflicts(state, allVec, allVec, conflicts);
          state.ctaReads[allIv];
          state.ctaWrites[allIv];
          continue;
        }

        // 4. Explicit SMEM accesses + scratch-buffer ops (including Pure ops
        //    such as ConvertLayoutOp, GatherOp, HistogramOp, ScanOp, non-
        //    candidate ReduceOp, Atomic*).
        SmallVector<SmemInterval> reads;
        SmallVector<SmemInterval> writes;
        collectExplicitMemEffects(&op, alloc, reads, writes);

        auto scratchBufId = alloc->getBufferId(&op);
        if (scratchBufId != Allocation::InvalidBufferId) {
          SmemInterval scratchIv = alloc->getAllocatedInterval(scratchBufId);
          writes.push_back(scratchIv);
          checkCtaAccessConflicts(state, reads, writes, conflicts);

          // Reserving scratch is not a synchronization guarantee. In
          // particular, static TLE tile operations can lower entirely to
          // register permutations. Retain pending accesses and named barrier
          // epochs unless the selected lowering synchronizes the whole CTA.
          bool hasCTABarrier = isa<triton::ReduceOp, triton::ScanOp,
                                   triton::GatherOp, triton::HistogramOp>(op);
          if (auto cvt = dyn_cast<triton::gpu::ConvertLayoutOp>(op)) {
            auto srcTy = cast<RankedTensorType>(cvt.getSrc().getType());
            auto dstTy = cast<RankedTensorType>(cvt.getType());
            hasCTABarrier =
                !mlir::isCvtWarpSync(triton::gpu::toLinearLayout(srcTy),
                                     triton::gpu::toLinearLayout(dstTy));
          }
          if (hasCTABarrier) {
            state.clearCTA();
          } else {
            for (const auto &rIv : reads)
              state.ctaReads[rIv];
            for (const auto &wIv : writes)
              state.ctaWrites[wIv];
          }
          state.ctaReads[scratchIv];
        } else if (!reads.empty() || !writes.empty()) {
          checkCtaAccessConflicts(state, reads, writes, conflicts);
          for (const auto &rIv : reads)
            state.ctaReads[rIv];
          for (const auto &wIv : writes)
            state.ctaWrites[wIv];
        }
      }

      if (unhandledControlFlow)
        break;
      auto outIt = outStates.find(vblk);
      if (outIt != outStates.end() && outIt->second == state)
        continue;
      outStates[vblk] = state;
      for (const VirtualBlock &succ : successors) {
        inStates[succ].join(state);
        worklist.push_back(succ);
      }
    }

    if (unhandledControlFlow)
      return;

    // Retract any candidate barrier that saw 0 or >1 subgroup topologies at
    // fixed point (e.g. a barrier between non-reduce CTA ops).
    bool retracted = false;
    SmallVector<Operation *> deadBars;
    for (Operation *bar : candidateBarriers) {
      auto it = barSeenTopologies.find(bar);
      if (it == barSeenTopologies.end() || it->second.size() != 1)
        deadBars.push_back(bar);
    }
    if (!deadBars.empty()) {
      for (Operation *bar : deadBars)
        candidateBarriers.erase(bar);
      retracted = true;
    }

    if (!conflicts.empty()) {
      // Pick one blamed op to retract: prefer restoring the latest explicit
      // LocalBarrierOp in program order to a CTA barrier over retracting a
      // ReduceOp, because a single CTA barrier at the conflict boundary keeps
      // earlier inter-reduce chains on subgroup syncs.
      Operation *victim = nullptr;
      unsigned victimOrder = 0;
      for (const BlameSet &blame : conflicts) {
        for (Operation *op : blame) {
          if (candidateBarriers.contains(op)) {
            unsigned ord = opOrder.lookup(op);
            if (!victim || ord > victimOrder) {
              victim = op;
              victimOrder = ord;
            }
          }
        }
      }
      if (!victim) {
        for (const BlameSet &blame : conflicts) {
          for (Operation *op : blame) {
            if (candidateReduces.contains(op)) {
              unsigned ord = opOrder.lookup(op);
              if (!victim || ord > victimOrder) {
                victim = op;
                victimOrder = ord;
              }
            }
          }
        }
      }
      if (!victim)
        return;
      if (!candidateBarriers.erase(victim))
        candidateReduces.erase(victim);
      retracted = true;
    }

    if (!retracted) {
      finalBarTopologies = std::move(barSeenTopologies);
      break;
    }
  }

  // Tag all verified subgroup ReduceOps and verified inter-reduce
  // LocalBarrierOps with [log2InterWarps, numSubgroupThreads].
  MLIRContext *context = func.getContext();
  auto setSgAttr = [&](Operation *op, const DisjointSubgroupInfo &sg) {
    op->setAttr(kSubgroupBarrierAttr,
                DenseI32ArrayAttr::get(
                    context, {static_cast<int32_t>(sg.log2InterWarps),
                              static_cast<int32_t>(sg.numSubgroupThreads)}));
  };
  for (const auto &[op, info] : candidateReduces)
    setSgAttr(op, info.sig.sg);
  for (Operation *bar : candidateBarriers) {
    auto it = finalBarTopologies.find(bar);
    if (it != finalBarTopologies.end() && it->second.size() == 1)
      setSgAttr(bar, *it->second.begin());
  }
}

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

void mlir::triton::ppu::planSubgroupReduceBarriers(
    ModuleOp mod, ModuleAllocation &allocation,
    const DenseSet<Operation *> &preExistingBarriers) {
  // Only this invocation can certify a downgrade. Discard input tags even
  // when a function or the entire module is ineligible for planning.
  mod.walk([](Operation *op) {
    if (isa<triton::ReduceOp, triton::gpu::LocalBarrierOp>(op))
      op->removeAttr(kSubgroupBarrierAttr);
  });
  if (triton::gpu::TritonGPUDialect::getNumCTAs(mod) != 1)
    return;
  unsigned numLanes = triton::gpu::TritonGPUDialect::getThreadsPerWarp(mod);
  mod.walk([&](FunctionOpInterface func) {
    Allocation *funcAlloc = allocation.getFuncData(func);
    planSubgroupReduceBarriersForFunc(func, funcAlloc, numLanes,
                                      preExistingBarriers);
  });
}
