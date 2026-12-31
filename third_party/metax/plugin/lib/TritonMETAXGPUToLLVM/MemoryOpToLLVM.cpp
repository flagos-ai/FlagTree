#include "PatternTritonGPUOpToLLVM.h"
#include "TargetInfo.h"
#include "Utility.h"
#include "mlir/Conversion/LLVMCommon/Pattern.h"
#include "mlir/Conversion/LLVMCommon/TypeConverter.h"
#include "mlir/IR/PatternMatch.h"
#include "triton/Conversion/TritonGPUToLLVM/PatternTritonGPUOpToLLVM.h"
#include "triton/Conversion/TritonGPUToLLVM/TargetInfoBase.h"
#include "triton/Conversion/TritonGPUToLLVM/Utility.h"
#include "triton/Dialect/TritonGPU/IR/Dialect.h"
#include "triton/Tools/LayoutUtils.h"

namespace {

#define TT_MODE 2
using namespace mlir;
using namespace mlir::triton;
using namespace mlir::triton::gpu;

/**
 * Lds and perm for bf16/fp16 tensor
 * For example, consider dotOprand B with shape = [K, N] (rowmajor)
 * the smem of B is of shape [K, N] and order [1, 0]
 * load and perm a little tile with shape [2, elemsN] at a time
 * so the LinearLayout of permTile has bases
 * {"register":{{N},{1},{2}...{maxPowerOf2SmallerThan(elemsN)}}} if B is of
 * shape [64, 128], and elemsN = 4, then bases = {"register":{{128}, {1}, {2}}}
 */
SmallVector<Value>
lowerLocalLdPerm(Location loc, MLIRContext *ctx,
                 LinearLayout cvt, // Map from registers to offset
                 Type llvmElemTy, triton::gpu::MemDescType srcTy,
                 SharedMemoryObject smemObj, RewriterBase &rewriter,
                 const TargetInfoBase &targetInfo, Operation *localLoadOp,
                 int elemsPerVec) {

  assert(cvt.getNumOutDims() == 1);
  assert(*cvt.getOutDimNames().begin() == str_attr("offset"));
  auto b = TritonLLVMOpBuilder(loc, rewriter);
  auto kReg = str_attr("register");
  auto kLane = str_attr("lane");
  auto kWarp = str_attr("warp");
  auto kOffset = str_attr("offset");
  auto bitwidth = llvmElemTy.getIntOrFloatBitWidth();
  auto smemPtrTy = ptr_ty(ctx, 3);
  SmallVector<Value> outVals(cvt.getInDimSize(kReg));

  auto affineOffset = smemObj.getShmemOffset(loc, rewriter, srcTy);
  auto maskSpanAffineOffset = smemObj.getMaskSpanOffsets(srcTy);

  // Remove broadcasting in the registers
  auto removeBroadcastSrc = actionRemoveBroadcastedRegs(cvt);
  if (!removeBroadcastSrc.isIdentity()) {
    auto prmtCvt = removeBroadcastSrc.apply(cvt);
    outVals = lowerLocalLdPerm(loc, ctx, prmtCvt, llvmElemTy, srcTy, smemObj,
                               rewriter, targetInfo, localLoadOp, elemsPerVec);
    outVals = broadcastAs(outVals, cvt);
    return outVals;
  }

  while (elemsPerVec * bitwidth > 128) {
    elemsPerVec /= 2;
  }

  int ord = getOrder(srcTy)[0];
  int smemNumCols = srcTy.getShape()[ord];
  // create LL permTile = [2, elemVec]
  // because permTile is not surjective for, so create by define and concat the
  // base
  auto elemsVec1D = LinearLayout::identity1D(elemsPerVec, kReg, kOffset);
  std::vector<std::vector<int32_t>> permBases = {{smemNumCols}};
  auto outSize = llvm::NextPowerOf2(smemNumCols);
  for (auto &basis : elemsVec1D.getBases().lookup(kReg)) {
    permBases.push_back(basis);
    outSize = std::max<int32_t>(outSize, llvm::NextPowerOf2(basis[0]));
  }
  auto permTile =
      LinearLayout({{kReg, std::move(permBases)}}, {{kOffset, outSize}},
                   /*requireSurjective*/ false);

  auto maybePermutation = regPermForDivide(cvt, permTile, /*left=*/true);
  // fall back to default localLoad
  if (!maybePermutation.has_value()) {
    return lowerLocalLdSt(loc, ctx, cvt, {}, llvmElemTy, srcTy, smemObj,
                          rewriter, targetInfo, localLoadOp);
  }
  LinearLayout permCvt = maybePermutation.value().apply(cvt);
  // divideLeft can't handle this situation
  // so replace permTile with zerosLikeTile by change basis in permCvt directly
  // auto maybeQuot = divideLeft(permCvt, permTile);
  // if (!maybeQuot.has_value()) {
  //   return lowerLocalLdSt(loc, ctx, cvt, {}, llvmElemTy, srcTy,
  //                         smemObj, rewriter, targetInfo, localLoadOp);
  // }
  // LinearLayout reps = zerosLike(permTile) * maybeQuot.value();

  bool maybeQuot = true;
  auto bases = permCvt.getBases();
  auto &regBases = bases[kReg];
  auto tileBases = permTile.getBases().lookup(kReg);
  for (int r = 0; r < permTile.getInDimSizeLog2(kReg); r++) {
    if (regBases[r] != tileBases[r]) {
      maybeQuot = false;
      break;
    }
    regBases[r] = {0};
  }
  // check other basis,
  // don't have same outdim bit with permTile basis (don't need xor)
  for (auto dim : cvt.getInDimNames()) {
    for (auto basis : bases[dim]) {
      for (auto tileBasis : tileBases) {
        if (basis[0] & tileBasis[0]) {
          maybeQuot = false;
          break;
        }
      }
    }
  }
  // fall back to default localLoad
  if (!maybeQuot) {
    return lowerLocalLdSt(loc, ctx, cvt, {}, llvmElemTy, srcTy, smemObj,
                          rewriter, targetInfo, localLoadOp);
  }
  LinearLayout reps = LinearLayout(bases, permCvt.getOutDims(), false);

  // additive tile
  LinearLayout addrLayout =
      LinearLayout({{kLane, reps.getBases().lookup(kLane)},
                    {kWarp, reps.getBases().lookup(kWarp)}},
                   reps.getOutDims(), false);
  auto [nAdditive, permStrides] =
      actionAdditiveStrides(reps, addrLayout, maskSpanAffineOffset);
  reps = permStrides.apply(reps);

  auto i8Tile =
      zerosLike(LinearLayout::identity1D(bitwidth / 8, kReg, kOffset));
  auto i8AddrLayout = i8Tile * addrLayout;

  // lane warp i8 base
  auto [laneId, warpId] = getLaneAndWarpId(rewriter, loc);
  auto regBaseI8 =
      applyLinearLayout(
          loc, rewriter, i8AddrLayout,
          {{kReg, b.i32_val(0)}, {kLane, laneId}, {kWarp, warpId}})[0]
          .second;

  // It's fine that we don't compute the offset in bytes as affineOffset
  // will be folded into a constant
  auto affineOffsetI8 = b.mul(affineOffset, b.i32_val(bitwidth / 8));
  // xor for add base offset
  regBaseI8 = b.xor_(regBaseI8, affineOffsetI8);

  auto smemBase = smemObj.getBase();

  for (int i = 0; i < permCvt.getInDimSize(kReg); i += nAdditive) {
    auto regIdx = reps.apply({{kReg, i}, {kLane, 0}, {kWarp, 0}})[0].second;
    auto regIdxI8 = regIdx * (bitwidth / 8);
    Value offset = b.xor_(regBaseI8, b.i32_val(regIdxI8));

    for (int j = 0; j < nAdditive; j += 2 * elemsPerVec) {
      // firstKVec = load <elemsPerVec/2 * i32> （k==0）
      // secondKVec = load <elemsPerVec/2 * i32> （k==1)
      // for _ from 0 to elemsPerVec/2:
      //   k01_n0 = perm(firstKVec, secondKVec, front)
      //   k01_n1 = perm(firstKVec, secondKVec, back)
      //   insert_to_outVals
      auto firstRegIdxAdd =
          reps.apply({{kReg, j}, {kLane, 0}, {kWarp, 0}})[0].second;
      auto firstRegIdxAddI8 = firstRegIdxAdd * (bitwidth / 8);
      Value firstInnerOffset = b.add(offset, b.i32_val(firstRegIdxAddI8));
      auto firstVecAddr = b.gep(smemPtrTy, i8_ty, smemBase, firstInnerOffset,
                                LLVM::GEPNoWrapFlags::inbounds);

      auto secondRegIdxAdd = permTile.apply({{kReg, 1}})[0].second;
      auto secondRegIdxAddI8 = secondRegIdxAdd * (bitwidth / 8);
      Value secondInnerOffset =
          b.add(firstInnerOffset, b.i32_val(secondRegIdxAddI8));
      auto secondVecAddr = b.gep(smemPtrTy, i8_ty, smemBase, secondInnerOffset,
                                 LLVM::GEPNoWrapFlags::inbounds);

      // emit lds
      Type i32VecTy = vec_ty(i32_ty, elemsPerVec / 2);
      Type elemV2Ty = vec_ty(llvmElemTy, 2);
      // Value firstKVec = undef(smemPtrTy);
      // Value secondKVec = undef(smemPtrTy);
      auto firstKVec =
          b.load(i32VecTy, firstVecAddr, /*align=*/elemsPerVec * bitwidth / 8);
      auto secondKVec =
          b.load(i32VecTy, secondVecAddr, /*align=*/elemsPerVec * bitwidth / 8);

      auto emit_perm_builtin = [&](Value firstVec, Value secondVec, int i32Idx,
                                   bool is_back) -> Value {
        std::string intrinsicPermName = "llvm.mxc.byte.perm";
        StringRef permName(intrinsicPermName);

        Value offsetFront = b.i32_val(0x01000504);
        Value offsetBack = b.i32_val(0x03020706);

        SmallVector<Value> inputs(3);
        if (is_back) {
          inputs[2] = offsetBack;
        } else {
          inputs[2] = offsetFront;
        }
        inputs[0] = b.extract_element(firstVec, b.i32_val(i32Idx));
        inputs[1] = b.extract_element(secondVec, b.i32_val(i32Idx));
        ValueRange permValueRange(inputs);
        Value res = b.undef(i32_ty);
        res = mlir::LLVM::createBuiltinFunc(rewriter, loc, localLoadOp,
                                            permName, i32_ty, permValueRange);
        return res;
      };

      for (int vec2idx = 0; vec2idx < elemsPerVec / 2; ++vec2idx) {
        auto permValueI32Front =
            emit_perm_builtin(firstKVec, secondKVec, vec2idx, /*is_back*/ 0);
        auto permValueI32Back =
            emit_perm_builtin(firstKVec, secondKVec, vec2idx, /*is_back*/ 1);
        auto halfValuex2Front = b.bitcast(permValueI32Front, elemV2Ty);
        auto halfValuex2Back = b.bitcast(permValueI32Back, elemV2Ty);

        outVals[i + j + (vec2idx * 2) * 2] =
            b.extract_element(halfValuex2Front, b.i32_val(0));
        outVals[i + j + (vec2idx * 2) * 2 + 1] =
            b.extract_element(halfValuex2Front, b.i32_val(1));

        outVals[i + j + (vec2idx * 2 + 1) * 2] =
            b.extract_element(halfValuex2Back, b.i32_val(0));
        outVals[i + j + (vec2idx * 2 + 1) * 2 + 1] =
            b.extract_element(halfValuex2Back, b.i32_val(1));
      }
    }
  }

  auto invPermStrides = permStrides.inverse();
  outVals = invPermStrides.apply(outVals);
  if (maybePermutation.has_value()) {
    auto invPerm = maybePermutation.value().inverse();
    outVals = invPerm.apply(outVals);
  }

  return outVals;
}

/**
 * Lds for bf16/fp16 tensor and currently only support pipelineTT.
 * after lds, perm operations will be performed on permOp.
 * TODO():When supporting gluon in the future,
 * it is necessary to check whether the usage point of the operation is permOp,
 * otherwise it will cause the case to throw an exception.
 */
SmallVector<Value>
lowerLocalLdswithoutPerm(Location loc, MLIRContext *ctx,
                         LinearLayout cvt, // Map from registers to offset
                         Type llvmElemTy, triton::gpu::MemDescType srcTy,
                         SharedMemoryObject smemObj, RewriterBase &rewriter,
                         const TargetInfoBase &targetInfo,
                         Operation *localLoadOp, int elemsPerVec) {

  assert(cvt.getNumOutDims() == 1);
  assert(*cvt.getOutDimNames().begin() == str_attr("offset"));
  auto b = TritonLLVMOpBuilder(loc, rewriter);
  auto kReg = str_attr("register");
  auto kLane = str_attr("lane");
  auto kWarp = str_attr("warp");
  auto kOffset = str_attr("offset");
  auto bitwidth = llvmElemTy.getIntOrFloatBitWidth();
  auto smemPtrTy = ptr_ty(ctx, 3);
  SmallVector<Value> outVals(cvt.getInDimSize(kReg));

  auto affineOffset = smemObj.getShmemOffset(loc, rewriter, srcTy);
  auto maskSpanAffineOffset = smemObj.getMaskSpanOffsets(srcTy);

  // Remove broadcasting in the registers
  auto removeBroadcastSrc = actionRemoveBroadcastedRegs(cvt);
  if (!removeBroadcastSrc.isIdentity()) {
    auto prmtCvt = removeBroadcastSrc.apply(cvt);
    outVals = lowerLocalLdswithoutPerm(loc, ctx, prmtCvt, llvmElemTy, srcTy,
                                       smemObj, rewriter, targetInfo,
                                       localLoadOp, elemsPerVec);
    outVals = broadcastAs(outVals, cvt);
    return outVals;
  }

  while (elemsPerVec * bitwidth > 128) {
    elemsPerVec /= 2;
  }

  int ord = getOrder(srcTy)[0];
  int smemNumCols = srcTy.getShape()[ord];
  // create LL permTile = [2, elemVec]
  // because permTile is not surjective for, so create by define and concat the
  // base
  auto elemsVec1D = LinearLayout::identity1D(elemsPerVec, kReg, kOffset);
  std::vector<std::vector<int32_t>> permBases = {{smemNumCols}};
  auto outSize = llvm::NextPowerOf2(smemNumCols);
  for (auto &basis : elemsVec1D.getBases().lookup(kReg)) {
    permBases.push_back(basis);
    outSize = std::max<int32_t>(outSize, llvm::NextPowerOf2(basis[0]));
  }

  auto permTile =
      LinearLayout({{kReg, std::move(permBases)}}, {{kOffset, outSize}},
                   /*requireSurjective*/ false);

  auto maybePermutation = regPermForDivide(cvt, permTile, /*left=*/true);
  // fall back to default localLoad
  if (!maybePermutation.has_value()) {
    return lowerLocalLdSt(loc, ctx, cvt, {}, llvmElemTy, srcTy, smemObj,
                          rewriter, targetInfo, localLoadOp);
  }

  LinearLayout permCvt = maybePermutation.value().apply(cvt);
  // divideLeft can't handle this situation
  // so replace permTile with zerosLikeTile by change basis in permCvt directly
  bool maybeQuot = true;
  auto bases = permCvt.getBases();
  auto &regBases = bases[kReg];
  auto tileBases = permTile.getBases().lookup(kReg);
  for (int r = 0; r < permTile.getInDimSizeLog2(kReg); r++) {
    if (regBases[r] != tileBases[r]) {
      maybeQuot = false;
      break;
    }
    regBases[r] = {0};
  }
  // check other basis,
  // don't have same outdim bit with permTile basis (don't need xor)
  for (auto dim : cvt.getInDimNames()) {
    for (auto basis : bases[dim]) {
      for (auto tileBasis : tileBases) {
        if (basis[0] & tileBasis[0]) {
          maybeQuot = false;
          break;
        }
      }
    }
  }
  // fall back to default localLoad
  if (!maybeQuot) {
    return lowerLocalLdSt(loc, ctx, cvt, {}, llvmElemTy, srcTy, smemObj,
                          rewriter, targetInfo, localLoadOp);
  }
  LinearLayout reps = LinearLayout(bases, permCvt.getOutDims(), false);

  // additive tile
  LinearLayout addrLayout =
      LinearLayout({{kLane, reps.getBases().lookup(kLane)},
                    {kWarp, reps.getBases().lookup(kWarp)}},
                   reps.getOutDims(), false);
  auto [nAdditive, permStrides] =
      actionAdditiveStrides(reps, addrLayout, maskSpanAffineOffset);
  reps = permStrides.apply(reps);

  if (!permStrides.isIdentity()) {
    assert(false &&
           "Currently does not support changing the order of registers");
  }

  auto i8Tile =
      zerosLike(LinearLayout::identity1D(bitwidth / 8, kReg, kOffset));
  auto i8AddrLayout = i8Tile * addrLayout;

  // lane warp i8 base
  auto [laneId, warpId] = getLaneAndWarpId(rewriter, loc);
  auto regBaseI8 =
      applyLinearLayout(
          loc, rewriter, i8AddrLayout,
          {{kReg, b.i32_val(0)}, {kLane, laneId}, {kWarp, warpId}})[0]
          .second;

  // It's fine that we don't compute the offset in bytes as affineOffset
  // will be folded into a constant
  auto affineOffsetI8 = b.mul(affineOffset, b.i32_val(bitwidth / 8));
  // xor for add base offset
  regBaseI8 = b.xor_(regBaseI8, affineOffsetI8);

  auto smemBase = smemObj.getBase();

  for (int i = 0; i < permCvt.getInDimSize(kReg); i += nAdditive) {
    auto regIdx = reps.apply({{kReg, i}, {kLane, 0}, {kWarp, 0}})[0].second;
    auto regIdxI8 = regIdx * (bitwidth / 8);
    Value offset = b.xor_(regBaseI8, b.i32_val(regIdxI8));

    for (int j = 0; j < nAdditive / 2; j += 2 * elemsPerVec) {
      // firstKVec = load <elemsPerVec/2 * i32> （k==0）
      // secondKVec = load <elemsPerVec/2 * i32> （k==1)
      // firstKVec = load <elemsPerVec/2 * i32 + 512> （k==0）
      // secondKVec = load <elemsPerVec/2 * i32 + 512> （k==1)
      // for _ from 0 to elemsPerVec/2:
      //   k01_n0 = perm(firstKVec, secondKVec, front)
      //   k01_n1 = perm(firstKVec, secondKVec, back)
      //   insert_to_outVals
      auto firstRegIdxAdd =
          reps.apply({{kReg, j}, {kLane, 0}, {kWarp, 0}})[0].second;
      auto firstRegIdxAddI8 = firstRegIdxAdd * (bitwidth / 8);
      Value firstInnerOffset = b.add(offset, b.i32_val(firstRegIdxAddI8));
      auto firstVecAddr = b.gep(smemPtrTy, i8_ty, smemBase, firstInnerOffset,
                                LLVM::GEPNoWrapFlags::inbounds);

      auto secondRegIdxAdd = permTile.apply({{kReg, 1}})[0].second;
      auto secondRegIdxAddI8 = secondRegIdxAdd * (bitwidth / 8);
      Value secondInnerOffset =
          b.add(firstInnerOffset, b.i32_val(secondRegIdxAddI8));
      auto secondVecAddr = b.gep(smemPtrTy, i8_ty, smemBase, secondInnerOffset,
                                 LLVM::GEPNoWrapFlags::inbounds);

      // emit lds
      Type i32VecTy = vec_ty(i32_ty, elemsPerVec / 2);
      Type elemV2Ty = vec_ty(llvmElemTy, 2);

      Type int32Ty = type::i32Ty(ctx);
      Type int32xnTy = vec_ty(type::i32Ty(ctx), 2);
      Type int32xnPtrTy = ptr_ty(rewriter.getContext(), 3);
      Type elemType;
      if (llvmElemTy.isF16()) {
        elemType = type::f16Ty(ctx);
      } else if (llvmElemTy.isBF16() || llvmElemTy.isSignlessInteger(16)) {
        elemType = type::i16Ty(ctx);
      } else if (llvmElemTy.isF32()) { // TF32
        elemType = type::f32Ty(ctx);
      } else {
        assert(false && "Invalid smem load");
      }
      // Type elem_ptr_ty = ptr_ty(rewriter.getContext(), elemType, 3);
      Type elem_ptr_ty = ptr_ty(rewriter.getContext(), 3);
      std::string lds_intrinsic = "llvm.mxc.lds";
      mlir::LLVM::METAX::appendIntrinsicModifer(lds_intrinsic, 2, int32Ty);
      auto localloadOp = dyn_cast<triton::gpu::LocalLoadOp>(localLoadOp);

      // first lds
      auto fisrtVecPtr =
          b.bitcast(b.gep(elem_ptr_ty, elemType, firstVecAddr, b.i32_val(0)),
                    int32xnPtrTy);
      Value firstKVec = b.undef(int32xnPtrTy);
      firstKVec = mlir::LLVM::createBuiltinFunc<triton::gpu::LocalLoadOp>(
          rewriter, loc, localloadOp, lds_intrinsic, int32xnTy, {fisrtVecPtr});

      auto fisrtVecPtrSt =
          b.bitcast(b.gep(elem_ptr_ty, elemType, firstVecAddr, b.i32_val(512)),
                    int32xnPtrTy);
      Value firstKVecSt = b.undef(int32xnPtrTy);
      firstKVecSt = mlir::LLVM::createBuiltinFunc<triton::gpu::LocalLoadOp>(
          rewriter, loc, localloadOp, lds_intrinsic, int32xnTy,
          {fisrtVecPtrSt});

      // second lds
      auto secondVecPtr =
          b.bitcast(b.gep(elem_ptr_ty, elemType, secondVecAddr, b.i32_val(0)),
                    int32xnPtrTy);
      Value secondKVec = b.undef(int32xnPtrTy);
      secondKVec = mlir::LLVM::createBuiltinFunc<triton::gpu::LocalLoadOp>(
          rewriter, loc, localloadOp, lds_intrinsic, int32xnTy, {secondVecPtr});

      auto secondVecPtrSt =
          b.bitcast(b.gep(elem_ptr_ty, elemType, secondVecAddr, b.i32_val(512)),
                    int32xnPtrTy);
      Value secondKVecSt = b.undef(int32xnPtrTy);
      secondKVecSt = mlir::LLVM::createBuiltinFunc<triton::gpu::LocalLoadOp>(
          rewriter, loc, localloadOp, lds_intrinsic, int32xnTy,
          {secondVecPtrSt});

      int halfOfElemsSize = permCvt.getInDimSize(kReg) / 2;
      for (int vec2idx = 0; vec2idx < elemsPerVec / 2; ++vec2idx) {
        outVals[i + j + (vec2idx * 2) * 2] =
            b.extract_element(firstKVec, b.i32_val(vec2idx));
        outVals[i + j + (vec2idx * 2) * 2 + 1] =
            b.extract_element(secondKVec, b.i32_val(vec2idx));
        outVals[i + j + (vec2idx * 2 + 1) * 2] =
            b.extract_element(firstKVec, b.i32_val(vec2idx));
        outVals[i + j + (vec2idx * 2 + 1) * 2 + 1] =
            b.extract_element(secondKVec, b.i32_val(vec2idx));

        outVals[i + j + (vec2idx * 2) * 2 + halfOfElemsSize] =
            b.extract_element(firstKVecSt, b.i32_val(vec2idx));
        outVals[i + j + (vec2idx * 2) * 2 + 1 + halfOfElemsSize] =
            b.extract_element(secondKVecSt, b.i32_val(vec2idx));

        outVals[i + j + (vec2idx * 2 + 1) * 2 + halfOfElemsSize] =
            b.extract_element(firstKVecSt, b.i32_val(vec2idx));
        outVals[i + j + (vec2idx * 2 + 1) * 2 + 1 + halfOfElemsSize] =
            b.extract_element(secondKVecSt, b.i32_val(vec2idx));
      }
    }
  }

  return outVals;
}

// Partition register basis columns [startIdx, numBases) into additive
// (disjoint from baseBits and every non-additive register basis) and
// non-additive (kept as XOR) sets via fixed point.
static std::pair<SmallVector<size_t>, SmallVector<size_t>>
partitionAdditiveRegBases(ArrayRef<std::vector<int32_t>> regBases,
                          size_t startIdx, uint64_t baseBits) {
  const size_t numBases = regBases.size();
  startIdx = std::min(startIdx, numBases);
  auto getBasis = [&](size_t idx) -> uint64_t {
    return static_cast<uint64_t>(static_cast<uint32_t>(regBases[idx][0]));
  };
  SmallVector<bool> isFront(numBases, false);
  for (size_t idx = startIdx; idx < numBases; ++idx) {
    if ((getBasis(idx) & baseBits) == 0)
      isFront[idx] = true;
  }
  bool changed = true;
  while (changed) {
    changed = false;
    uint64_t backBits = baseBits;
    for (size_t idx = startIdx; idx < numBases; ++idx) {
      if (!isFront[idx])
        backBits |= getBasis(idx);
    }
    for (size_t idx = startIdx; idx < numBases; ++idx) {
      if (isFront[idx] && (getBasis(idx) & backBits) != 0) {
        isFront[idx] = false;
        changed = true;
      }
    }
  }
  SmallVector<size_t> front, back;
  front.reserve(numBases);
  for (size_t idx = 0; idx < startIdx; ++idx)
    front.push_back(idx);
  for (size_t idx = startIdx; idx < numBases; ++idx)
    (isFront[idx] ? front : back).push_back(idx);
  return {std::move(front), std::move(back)};
}

// Exact inverse of actionRemoveBroadcastedRegs (which strips all-zero register
// basis columns, even when non-zero register bases are linearly dependent).
static SmallVector<Value> expandZeroRegBases(ArrayRef<Value> values,
                                             const LinearLayout &layout,
                                             StringAttr kReg) {
  const auto &bases = layout.getBases().lookup(kReg);
  size_t total = size_t{1} << bases.size();
  SmallVector<Value> expanded;
  expanded.reserve(total);
  for (size_t i = 0; i < total; ++i) {
    size_t srcIdx = 0;
    size_t bit = 0;
    for (size_t b = 0; b < bases.size(); ++b) {
      if (llvm::any_of(bases[b], [](int32_t x) { return x != 0; })) {
        if ((i >> b) & 1)
          srcIdx |= (size_t{1} << bit);
        ++bit;
      }
    }
    expanded.push_back(values[srcIdx]);
  }
  return expanded;
}

struct PackedI8Plan {
  LinearLayout origCvt;
  ColumnAction removeBroadcast;
  LinearLayout words;
  ColumnAction order;
  int laneBits[2];
};

// A descriptor may reach a pipelined load through different stage pointers.
// Check the backing allocations as well as the offset within the view.
static bool hasAlignedWordBase(Value descriptor) {
  SmallVector<Value> pending{descriptor};
  bool foundAllocation = false;
  llvm::SmallDenseSet<Value> seen;
  while (!pending.empty()) {
    Value value = pending.pop_back_val();
    if (!seen.insert(value).second)
      continue;
    if (auto castOp = value.getDefiningOp<UnrealizedConversionCastOp>()) {
      if (castOp.getInputs().size() != 1)
        return false;
      pending.push_back(castOp.getInputs().front());
      continue;
    }
    if (auto alloc = value.getDefiningOp<LocalAllocOp>()) {
      foundAllocation = true;
      int32_t align = alloc.getAlignmentOrDefault();
      if (!alloc.isSharedMemoryAlloc() || align < 4 || (align % 4) != 0)
        return false;
      if (auto offAttr = alloc->getAttrOfType<IntegerAttr>("allocation.offset");
          offAttr && (offAttr.getValue().getZExtValue() & 3) != 0)
        return false;
      continue;
    }
    if (auto index = value.getDefiningOp<MemDescIndexOp>()) {
      auto ty = index.getType();
      if (isa<PaddedSharedEncodingAttr>(ty.getEncoding()) ||
          (product(getAllocationShapePerCTA(ty.getEncoding(), ty.getShape())) *
           ty.getElementTypeBitWidth()) %
              32)
        return false;
      pending.push_back(index.getSrc());
      continue;
    }
    if (auto subslice = value.getDefiningOp<MemDescSubsliceOp>()) {
      auto srcTy = subslice.getSrc().getType();
      auto dstTy = subslice.getType();
      if (srcTy.getShape() == dstTy.getShape() &&
          llvm::any_of(subslice.getOffsets(),
                       [](int32_t off) { return off != 0; }))
        return false;
      pending.push_back(subslice.getSrc());
      continue;
    }
    if (auto trans = value.getDefiningOp<MemDescTransOp>()) {
      pending.push_back(trans.getSrc());
      continue;
    }
    auto arg = dyn_cast<BlockArgument>(value);
    if (!arg || arg.getOwner()->hasNoPredecessors())
      return false;
    for (auto &use : arg.getOwner()->getUses()) {
      auto br = dyn_cast<BranchOpInterface>(use.getOwner());
      if (!br)
        return false;
      auto succOps = br.getSuccessorOperands(use.getOperandNumber());
      if (arg.getArgNumber() >= succOps.size() ||
          succOps.isOperandProduced(arg.getArgNumber()))
        return false;
      Value incoming = succOps[arg.getArgNumber()];
      if (!incoming)
        return false;
      pending.push_back(incoming);
    }
  }
  return foundAllocation;
}

// Move the two byte-address bits into the register dimension. Dividing out
// this tile gives the address of each aligned word, including any swizzle.
static std::optional<PackedI8Plan> planPackedI8(MLIRContext *ctx,
                                                const LinearLayout &cvt,
                                                MemDescType memTy,
                                                bool isStore) {
  if (!memTy.getElementType().isIntOrFloat() ||
      memTy.getElementType().getIntOrFloatBitWidth() != 8 ||
      isa<PaddedSharedEncodingAttr>(memTy.getEncoding()) ||
      memTy.getAllocShape().size() < memTy.getShape().size() ||
      memTy.getAllocShape().size() - memTy.getShape().size() > 1 ||
      (SharedMemoryObject::getMaskSpanOffsets(memTy) & 3))
    return std::nullopt;
  auto kReg = str_attr("register");
  auto kLane = str_attr("lane");
  auto kOffset = str_attr("offset");
  auto removeBroadcast = actionRemoveBroadcastedRegs(cvt);
  LinearLayout compactCvt =
      removeBroadcast.isIdentity() ? cvt : removeBroadcast.apply(cvt);
  auto bases = compactCvt.getBases();
  auto &regs = bases[kReg];
  auto &lanes = bases[kLane];
  if (regs.size() < 2 || lanes.size() != 6)
    return std::nullopt;

  int laneBits[] = {-1, -1};
  SmallVector<size_t> order;
  for (int bit = 0; bit < 2; ++bit) {
    auto matches = [bit](const auto &basis) { return basis[0] == (1 << bit); };
    auto byte = llvm::find_if(regs, matches);
    if (byte != regs.end()) {
      if (isStore)
        return std::nullopt;
      order.push_back(byte - regs.begin());
      continue;
    }
    auto peer = llvm::find_if(lanes, matches);
    if (peer == lanes.end())
      return std::nullopt;
    auto row = llvm::find_if(
        regs, [](const auto &basis) { return basis[0] && !(basis[0] & 3); });
    if (row == regs.end())
      return std::nullopt;
    order.push_back(row - regs.begin());
    laneBits[bit] = peer - lanes.begin();
    std::swap(*row, *peer);
  }
  if (laneBits[0] >= 0 && laneBits[1] >= 0 &&
      lanes[laneBits[0]] == lanes[laneBits[1]])
    return std::nullopt;
  bool intraThread = laneBits[0] < 0 && laneBits[1] < 0;
  // For an intra-thread transpose the first four logical registers must
  // form a K fragment. Already contiguous fragments use the usual LDS path.
  if (intraThread && (regs.size() < 4 || order[0] < 2 || order[1] < 2 ||
                      !regs[0][0] || !regs[1][0] || regs[0] == regs[1]))
    return std::nullopt;
  for (size_t i = 0; i < regs.size(); ++i)
    if (!llvm::is_contained(order, i))
      order.push_back(i);

  ColumnAction perm(order, kReg, regs.size());
  auto packed = perm.apply(LinearLayout(bases, compactCvt.getOutDims(), false));
  auto words = divideLeft(packed, LinearLayout::identity1D(4, kReg, kOffset));
  if (!words)
    return std::nullopt;
  return PackedI8Plan{cvt,
                      std::move(removeBroadcast),
                      *words,
                      std::move(perm),
                      {laneBits[0], laneBits[1]}};
}

static SmallVector<Value> emitPackedI8(Operation *op, const PackedI8Plan &plan,
                                       MemDescType memTy,
                                       SharedMemoryObject smem,
                                       ArrayRef<Value> input,
                                       ConversionPatternRewriter &rewriter) {
  auto loc = op->getLoc();
  auto *ctx = op->getContext();
  auto b = TritonLLVMOpBuilder(loc, rewriter);
  auto kReg = str_attr("register");
  auto kLane = str_attr("lane");
  auto kWarp = str_attr("warp");
  auto kOffset = str_attr("offset");
  auto perm = [&](Value hi, Value lo, Value selector) {
    return LLVM::createBuiltinFunc(rewriter, loc, op, "llvm.mxc.byte.perm",
                                   i32_ty, ValueRange{hi, lo, selector});
  };
  auto [lane, warp] = getLaneAndWarpId(rewriter, loc);
  Value selectors[2];
  for (int bit = 0; bit < 2; ++bit) {
    if (plan.laneBits[bit] < 0)
      continue;
    Value mask = b.i32_val(1 << plan.laneBits[bit]);
    Value odd = b.icmp_ne(b.and_(lane, mask), b.i32_val(0));
    selectors[bit] =
        bit == 0 ? b.select(odd, b.i32_val(0x03070105), b.i32_val(0x06020400))
                 : b.select(odd, b.i32_val(0x03020706), b.i32_val(0x05040100));
  }
  // Each stage exchanges one bit of the lane index with one byte-index bit.
  // These swaps commute and are their own inverse for the store direction.
  auto transposeLanes = [&](Value word) {
    for (int bit = 0; bit < 2; ++bit) {
      if (!selectors[bit])
        continue;
      int laneBit = plan.laneBits[bit];
      Value peer;
      if (laneBit < 2) {
        // The quad selector encodes source lanes [1,0,3,2] or [2,3,0,1].
        auto quad = b.i32_val(laneBit == 0 ? 0xb1 : 0x4e);
        peer = LLVM::createBuiltinFunc(
            rewriter, loc, op, "llvm.mxc.mov.raw.shfl.i32", i32_ty,
            ValueRange{word, quad, b.i32_val(15), b.i32_val(15),
                       b.false_val()});
      } else {
        peer = LLVM::METAX::shuffleXorIntrinsic(loc, rewriter, word,
                                                1 << laneBit, op);
      }
      word = perm(peer, word, selectors[bit]);
    }
    return word;
  };
  SmallVector<Value> words;
  if (!input.empty()) {
    SmallVector<Value> compactInput =
        plan.removeBroadcast.isIdentity()
            ? to_vector(input)
            : plan.removeBroadcast.apply(to_vector(input));
    auto values = plan.order.apply(compactInput);
    for (size_t i = 0; i < values.size(); i += 4)
      words.push_back(transposeLanes(b.bitcast(
          packLLVector(loc, ArrayRef(values).slice(i, 4), rewriter), i32_ty)));
  }

  // Partition word register bases with full fixed-point overlap checking
  // against lane, warp, subslice mask, and non-additive register bases so
  // additive offsets are always bitwise-disjoint from XOR terms.
  const auto &wordRegBases = plan.words.getBases().lookup(kReg);
  const auto &wordLaneBases = plan.words.getBases().lookup(kLane);
  const auto &wordWarpBases = plan.words.getBases().lookup(kWarp);
  uint64_t wordBaseBits =
      static_cast<uint64_t>(smem.getMaskSpanOffsets(memTy) >> 2);
  for (const auto &basis : wordLaneBases)
    wordBaseBits |= static_cast<uint64_t>(static_cast<uint32_t>(basis[0]));
  for (const auto &basis : wordWarpBases)
    wordBaseBits |= static_cast<uint64_t>(static_cast<uint32_t>(basis[0]));
  auto [front, back] =
      partitionAdditiveRegBases(wordRegBases, /*startIdx=*/0, wordBaseBits);
  SmallVector<size_t> wordPerm = front;
  llvm::append_range(wordPerm, back);
  ColumnAction wordOrder(wordPerm, kReg, wordRegBases.size());
  LinearLayout orderedWords = wordOrder.apply(plan.words);
  size_t nAdditive = size_t{1} << front.size();

  std::vector<std::vector<int32_t>> byteLaneBases;
  byteLaneBases.reserve(wordLaneBases.size());
  for (const auto &basis : wordLaneBases)
    byteLaneBases.push_back({basis[0] << 2});
  std::vector<std::vector<int32_t>> byteWarpBases;
  byteWarpBases.reserve(wordWarpBases.size());
  for (const auto &basis : wordWarpBases)
    byteWarpBases.push_back({basis[0] << 2});
  LinearLayout byteAddrLayout(
      {{kLane, std::move(byteLaneBases)}, {kWarp, std::move(byteWarpBases)}},
      {{kOffset, plan.words.getOutDimSize(kOffset) * 4}},
      /*requireSurjective=*/false);
  Value byteBase = applyLinearLayout(loc, rewriter, byteAddrLayout,
                                     {{kLane, lane}, {kWarp, warp}})[0]
                       .second;
  byteBase = b.xor_(byteBase, smem.getShmemOffset(loc, rewriter, memTy));
  auto smemPtrTy = ptr_ty(ctx, 3);
  size_t numWords = plan.words.getInDimSize(kReg);
  if (!input.empty()) {
    words = wordOrder.apply(words);
    for (size_t i = 0; i < numWords; i += nAdditive) {
      uint32_t outerWord =
          orderedWords.apply({{kReg, i}, {kLane, 0}, {kWarp, 0}})[0].second;
      Value outerByte =
          outerWord ? b.xor_(byteBase, b.i32_val(outerWord << 2)) : byteBase;
      for (size_t j = 0; j < nAdditive; ++j) {
        uint32_t innerWord =
            orderedWords.apply({{kReg, j}, {kLane, 0}, {kWarp, 0}})[0].second;
        Value innerByte =
            innerWord ? b.add(outerByte, b.i32_val(innerWord << 2)) : outerByte;
        Value ptr = b.gep(smemPtrTy, i8_ty, smem.getBase(), innerByte,
                          LLVM::GEPNoWrapFlags::inbounds);
        b.store(words[i + j], ptr, /*align=*/4);
      }
    }
    return {};
  }

  SmallVector<Value> orderedOutWords;
  orderedOutWords.reserve(numWords);
  for (size_t i = 0; i < numWords; i += nAdditive) {
    uint32_t outerWord =
        orderedWords.apply({{kReg, i}, {kLane, 0}, {kWarp, 0}})[0].second;
    Value outerByte =
        outerWord ? b.xor_(byteBase, b.i32_val(outerWord << 2)) : byteBase;
    for (size_t j = 0; j < nAdditive; ++j) {
      uint32_t innerWord =
          orderedWords.apply({{kReg, j}, {kLane, 0}, {kWarp, 0}})[0].second;
      Value innerByte =
          innerWord ? b.add(outerByte, b.i32_val(innerWord << 2)) : outerByte;
      Value ptr = b.gep(smemPtrTy, i8_ty, smem.getBase(), innerByte,
                        LLVM::GEPNoWrapFlags::inbounds);
      orderedOutWords.push_back(b.load(i32_ty, ptr, /*align=*/4));
    }
  }
  words = wordOrder.inverse().apply(orderedOutWords);

  auto bytesTy = vec_ty(smem.getBaseElemType(), 4);
  SmallVector<Value> values(words.size() * 4);
  if (!selectors[0] && selectors[1] && words.size() >= 2) {
    // Two rows per word, two adjacent columns per row. Assemble each column
    // before unpacking so an MMA operand can consume the four K bytes directly.
    for (size_t i = 0; i < words.size(); i += 2) {
      Value lo = transposeLanes(words[i]);
      Value hi = transposeLanes(words[i + 1]);
      for (int col = 0; col < 2; ++col) {
        Value column = perm(hi, lo, b.i32_val(col ? 0x07050301 : 0x06040200));
        Value bytes = b.bitcast(column, bytesTy);
        for (int row = 0; row < 4; ++row)
          values[4 * i + row * 2 + col] =
              b.extract_element(bytes, b.i32_val(row));
      }
    }
  } else if (selectors[0] || selectors[1]) {
    for (auto [i, word] : llvm::enumerate(words)) {
      auto bytes = b.bitcast(transposeLanes(word), bytesTy);
      for (int j = 0; j < 4; ++j)
        values[4 * i + j] = b.extract_element(bytes, b.i32_val(j));
    }
  } else {
    for (size_t i = 0; i < words.size(); i += 4) {
      for (int pair = 0; pair < 2; ++pair) {
        Value half = b.i32_val(pair ? 0x07030602 : 0x05010400);
        Value lo = perm(words[i + 1], words[i], half);
        Value hi = perm(words[i + 3], words[i + 2], half);
        for (int j = 0; j < 2; ++j) {
          Value column = perm(hi, lo, b.i32_val(j ? 0x07060302 : 0x05040100));
          Value bytes = b.bitcast(column, bytesTy);
          for (int row = 0; row < 4; ++row)
            values[(i + row) * 4 + pair * 2 + j] =
                b.extract_element(bytes, b.i32_val(row));
        }
      }
    }
  }
  values = plan.order.inverse().apply(values);
  if (!plan.removeBroadcast.isIdentity())
    values = expandZeroRegBases(values, plan.origCvt, kReg);
  return values;
}

template <typename Op>
struct PackedI8StoreConversion : ConvertOpToLLVMPattern<Op> {
  PackedI8StoreConversion(const LLVMTypeConverter &converter,
                          const TargetInfoBase &target, PatternBenefit benefit)
      : ConvertOpToLLVMPattern<Op>(converter, benefit), target(target) {}

  LogicalResult
  matchAndRewrite(Op op, typename Op::Adaptor adaptor,
                  ConversionPatternRewriter &rewriter) const override {
    MemDescType memTy;
    if constexpr (std::is_same_v<Op, LocalAllocOp>) {
      int32_t align = op.getAlignmentOrDefault();
      if (!op.isSharedMemoryAlloc() || !op.getSrc() || align < 4 ||
          (align % 4) != 0)
        return failure();
      if (auto offAttr =
              op->template getAttrOfType<IntegerAttr>("allocation.offset");
          offAttr && (offAttr.getValue().getZExtValue() & 3) != 0)
        return failure();
      memTy = op.getType();
    } else {
      memTy = op.getDst().getType();
    }
    auto srcTy = dyn_cast<RankedTensorType>(op.getSrc().getType());
    if (!srcTy || !isa<DistributedEncodingTrait>(srcTy.getEncoding()))
      return failure();
    auto elemTy = this->getTypeConverter()->convertType(memTy.getElementType());
    if (!elemTy || !elemTy.isInteger(8) ||
        isa<PaddedSharedEncodingAttr>(memTy.getEncoding()) ||
        memTy.getAllocShape().size() < memTy.getShape().size() ||
        memTy.getAllocShape().size() - memTy.getShape().size() > 1)
      return failure();
    auto *ctx = op.getContext();
    auto cvt = toLinearLayout(srcTy).invertAndCompose(toLinearLayout(memTy));
    if (!cvt.isTrivialOver({str_attr("block")}))
      return failure();
    cvt = cvt.sublayout(
        {str_attr("register"), str_attr("lane"), str_attr("warp")},
        {str_attr("offset")});
    auto plan = planPackedI8(ctx, cvt, memTy, true);
    if (!plan)
      return failure();
    if constexpr (std::is_same_v<Op, LocalStoreOp>)
      if (!hasAlignedWordBase(op.getDst()))
        return failure();
    auto loc = op.getLoc();
    auto smem = [&]() {
      if constexpr (std::is_same_v<Op, LocalAllocOp>) {
        Value base = LLVM::getSharedMemoryBase(loc, rewriter, target, op);
        return SharedMemoryObject(base, elemTy, memTy.getRank(), loc, rewriter);
      } else {
        return LLVM::getSharedMemoryObjectFromStruct(loc, adaptor.getDst(),
                                                     elemTy, rewriter);
      }
    }();
    emitPackedI8(op, *plan, memTy, smem,
                 unpackLLElements(loc, adaptor.getSrc(), rewriter), rewriter);
    if constexpr (std::is_same_v<Op, LocalAllocOp>)
      rewriter.replaceOp(op,
                         getStructFromSharedMemoryObject(loc, smem, rewriter));
    else
      rewriter.eraseOp(op);
    return success();
  }
  const TargetInfoBase &target;
};

struct LocalLoadOpConversion : public ConvertOpToLLVMPattern<LocalLoadOp> {
public:
  LocalLoadOpConversion(LLVMTypeConverter &typeConverter,
                        const TargetInfoBase &targetInfo,
                        PatternBenefit benefit = 1)
      : ConvertOpToLLVMPattern(typeConverter, benefit), targetInfo(targetInfo) {
  }

  LogicalResult
  matchAndRewrite(LocalLoadOp op, OpAdaptor adaptor,
                  ConversionPatternRewriter &rewriter) const override {
    auto loc = op.getLoc();
    auto *ctx = op.getContext();
    auto memDescVal = op.getSrc();
    auto regVal = op.getResult();
    auto memDescTy = cast<triton::gpu::MemDescType>(memDescVal.getType());
    auto regTy = cast<RankedTensorType>(regVal.getType());
    auto typeConverter = getTypeConverter();

    auto llvmElemTy = typeConverter->convertType(memDescTy.getElementType());
    auto smemObj = LLVM::getSharedMemoryObjectFromStruct(loc, adaptor.getSrc(),
                                                         llvmElemTy, rewriter);

    auto sharedEnc =
        cast<triton::gpu::SharedEncodingTrait>(memDescTy.getEncoding());
    auto kReg = str_attr("register");
    auto kLane = str_attr("lane");
    auto kWarp = str_attr("warp");
    auto kOffset = str_attr("offset");
    auto regLayout = toLinearLayout(regTy);
    auto paddedEnc = dyn_cast<triton::gpu::PaddedSharedEncodingAttr>(sharedEnc);
    LinearLayout cvt = LinearLayout::empty();
    if (paddedEnc) {
      const auto &sharedLL = paddedEnc.getLinearComponent();
      cvt = regLayout.invertAndCompose(sharedLL);
    } else {
      auto sharedLayout = toLinearLayout(memDescTy);
      // cvt: reg to offset LL
      cvt = regLayout.invertAndCompose(sharedLayout);
    }
    auto kBlock = str_attr("block");
    // NYI. We would need to emit a map.shared::cluster instruction.
    if (!cvt.isTrivialOver({kBlock})) {
      return failure();
    }
    // remove block dim
    cvt = cvt.sublayout({kReg, kLane, kWarp}, {kOffset});

    // if can perm:
    const int elemBytes = llvmElemTy.getIntOrFloatBitWidth() / 8;
    bool canMatrixPerm = false;
    auto dotOpEnc = mlir::dyn_cast<DotOperandEncodingAttr>(regTy.getEncoding());
    int elemsPerVec;
    if (!paddedEnc && dotOpEnc) {
      auto mmaEnc = mlir::dyn_cast<MACAMmaEncodingAttr>(dotOpEnc.getParent());
      if (mmaEnc) {
        // shared to dot
        assert(!mmaEnc.getIsATrans() && !mmaEnc.getIsBTrans() &&
               "lds trans not supported yet");

        auto regOrder = mmaEnc.getRepOrderForOperand(dotOpEnc.getOpIdx());
        auto smemOrder = getOrder(memDescTy);

        auto elemMNK = mmaEnc.getElementsMNK();
        elemsPerVec = elemMNK[dotOpEnc.getOpIdx()];
        int elemsK = elemMNK[2];
        if (regOrder != smemOrder && elemBytes == 2 && elemsPerVec % 2 == 0 &&
            elemsK % 2 == 0) {
          canMatrixPerm = true;
        }
      }
    }

    SmallVector<Value> outVals;
    auto packed = llvmElemTy && llvmElemTy.isInteger(8) && dotOpEnc &&
                          isa<MACAMmaEncodingAttr>(dotOpEnc.getParent())
                      ? planPackedI8(ctx, cvt, memDescTy, false)
                      : std::nullopt;
    if (packed && hasAlignedWordBase(memDescVal)) {
      outVals = emitPackedI8(op, *packed, memDescTy, smemObj, {}, rewriter);
    } else if (canMatrixPerm) {
      if (std::getenv("TRITON_DISABLE_SPLIT_PERM") == nullptr &&
          op.getMmaMode() == TT_MODE) {
        // only lds and perm as a standalone operation.
        outVals = lowerLocalLdswithoutPerm(loc, ctx, cvt, llvmElemTy, memDescTy,
                                           smemObj, rewriter, targetInfo, op,
                                           elemsPerVec);
      } else {
        // shared to dot && need perm
        outVals =
            lowerLocalLdPerm(loc, ctx, cvt, llvmElemTy, memDescTy, smemObj,
                             rewriter, targetInfo, op, elemsPerVec);
      }
    } else {
      outVals = lowerLocalLdSt(loc, ctx, cvt, {}, llvmElemTy, memDescTy,
                               smemObj, rewriter, targetInfo, op);
    }

    Value result = packLLElements(loc, typeConverter, outVals, rewriter, regTy);
    rewriter.replaceOp(op, result);

    return success();
  }

private:
  const TargetInfoBase &targetInfo;
};

} // namespace

void mlir::triton::METAX::populateMemoryOpToLLVMPatterns(
    LLVMTypeConverter &typeConverter, const TargetInfoBase &targetInfo,
    RewritePatternSet &patterns, PatternBenefit benefit) {
  patterns.add<LocalLoadOpConversion, PackedI8StoreConversion<LocalStoreOp>,
               PackedI8StoreConversion<LocalAllocOp>>(typeConverter, targetInfo,
                                                      benefit.getBenefit() + 1);
  mlir::triton::populateMemoryOpToLLVMPatterns(typeConverter, targetInfo,
                                               patterns, benefit);
}
