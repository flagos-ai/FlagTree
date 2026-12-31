#include "AsyncUtility.h"
#include "Dialect/TritonHCUGPU/IR/Dialect.h"
#include "PatternTritonGPUOpToLLVM.h"
#include "TritonHCUGPUToLLVM/TargetUtils.h"
#include "mlir/Dialect/LLVMIR/ROCDLDialect.h"
#include "mlir/Interfaces/ControlFlowInterfaces.h"
#include "triton/Conversion/TritonGPUToLLVM/Utility.h"
#include "triton/Dialect/TritonGPU/IR/Attributes.h"
#include "triton/Dialect/TritonGPU/IR/Dialect.h"
#include "triton/Dialect/TritonGPU/IR/Types.h"
#include "triton/Tools/LayoutUtils.h"
#include "triton/Tools/LinearLayout.h"
#include <limits>

using ::mlir::triton::gpu::MemDescType;

namespace {
static bool isPositivePowerOfTwoShape(ArrayRef<int64_t> shape) {
  return llvm::all_of(shape, [](int64_t dim) {
    return dim >= 1 && dim <= std::numeric_limits<uint32_t>::max() &&
           llvm::isPowerOf2_32(static_cast<uint32_t>(dim));
  });
}

// Match the shared memory encodings handled by toLinearLayout(MemDescType) so
// specialized encodings such as HCUMlsSharedEncodingAttr fall through to their
// own lowering patterns without triggering an assertion.
static bool isSupportedLinearSharedMemDesc(MemDescType memDescTy) {
  Attribute enc = memDescTy.getEncoding();
  if (!isa<triton::gpu::SwizzledSharedEncodingAttr,
           triton::gpu::SharedLinearEncodingAttr,
           triton::gpu::NVMMASharedEncodingAttr,
           triton::gpu::AMDRotatingSharedEncodingAttr>(enc))
    return false;
  return isPositivePowerOfTwoShape(
      memDescTy.getAllocShape().take_back(memDescTy.getRank()));
}

static Value applyPaddedOffset(Location loc, RewriterBase &rewriter,
                               triton::gpu::PaddedSharedEncodingAttr paddedEnc,
                               unsigned bitWidth, Value smemOffset) {
  if (!paddedEnc)
    return smemOffset;
  TritonLLVMOpBuilder b(loc, rewriter);
  Value padOffset = emitPadding(loc, rewriter, paddedEnc, bitWidth, smemOffset,
                                /*offsetInBytes=*/true);
  return b.add(smemOffset, padOffset);
}

static FailureOr<LinearLayout>
buildSharedToRegLayout(MemDescType srcTy, RankedTensorType dstTy,
                       unsigned minPaddedInterval, unsigned requiredPaddedAlign,
                       bool requireSupportedLinearShared) {
  auto *ctx = srcTy.getContext();
  auto paddedEnc =
      dyn_cast<triton::gpu::PaddedSharedEncodingAttr>(srcTy.getEncoding());
  LinearLayout cvtDstLL = LinearLayout::empty();
  if (paddedEnc) {
    if (paddedEnc.getMinInterval() < minPaddedInterval)
      return failure();
    if (requiredPaddedAlign > 1 &&
        llvm::any_of(paddedEnc.getPaddings(), [&](unsigned pad) {
          return pad % requiredPaddedAlign != 0;
        }))
      return failure();
    cvtDstLL = triton::gpu::toLinearLayout(dstTy).invertAndCompose(
        paddedEnc.getLinearComponent());
  } else {
    if (requireSupportedLinearShared && !isSupportedLinearSharedMemDesc(srcTy))
      return failure();
    auto sharedLL = triton::gpu::toLinearLayout(srcTy);
    cvtDstLL = triton::gpu::toLinearLayout(dstTy).invertAndCompose(sharedLL);
  }
  auto kBlock = StringAttr::get(ctx, "block");
  auto maybeSublayout = cvtDstLL.quotient({kBlock});
  if (!maybeSublayout)
    return failure();
  return *maybeSublayout;
}

static LinearLayout buildTransposedAddrLayout(
    const LinearLayout &fullTile, const LinearLayout &reps, StringAttr kLane,
    StringAttr kWarp, StringAttr kOffset, StringAttr kAddr) {
  LinearLayout addrToOffset = fullTile.invert().compose(reps);
  return LinearLayout({{kLane, addrToOffset.getBases().lookup(kAddr)},
                       {kWarp, reps.getBases().lookup(kWarp)}},
                      {{kOffset, reps.getOutDimSize(kOffset)}},
                      /*requireSurjective=*/false);
}

static void emitTransposedLocalLoadLoop(
    RewriterBase &rewriter, TritonLLVMOpBuilder &b, const LinearLayout &reps,
    StringAttr kReg, StringAttr kLane, StringAttr kWarp, Value smemBase,
    Value regBase, unsigned elemBytes, int nAdditive, int elemsPerInstr,
    bool hoistOuterPtr, VectorType vecElemTy, Type llvmElemTy, int keepElems,
    llvm::function_ref<Value(Value /*outerOffset*/, Value /*outerPtr*/,
                             int /*regIdxAddBytes*/)>
        emitLoad,
    SmallVector<Value> &outVals) {
  auto smemPtrTy = ptr_ty(rewriter.getContext(), 3);
  for (int i = 0; i < reps.getInDimSize(kReg); i += nAdditive) {
    int regIdxBytes =
        reps.apply({{kReg, i}, {kLane, 0}, {kWarp, 0}})[0].second * elemBytes;
    Value outerOffset =
        regIdxBytes ? b.xor_(regBase, b.i32_val(regIdxBytes)) : regBase;
    Value outerPtr = hoistOuterPtr
                         ? b.gep(smemPtrTy, i8_ty, smemBase, outerOffset,
                                 LLVM::GEPNoWrapFlags::inbounds)
                         : Value();
    for (int j = 0; j < nAdditive; j += elemsPerInstr) {
      int regIdxAddBytes =
          reps.apply({{kReg, j}, {kLane, 0}, {kWarp, 0}})[0].second * elemBytes;
      Value rawVec = emitLoad(outerOffset, outerPtr, regIdxAddBytes);
      Value vecVal = b.bitcast(rawVec, vecElemTy);
      for (int v = 0; v < keepElems; ++v)
        outVals.push_back(b.extract_element(llvmElemTy, vecVal, b.i32_val(v)));
    }
  }
}

class TransLocalLoadOpConversion
    : public ConvertOpToLLVMPattern<triton::gpu::LocalLoadOp> {
public:
  TransLocalLoadOpConversion(const LLVMTypeConverter &converter,
                             const HCU::TargetInfo &targetInfo,
                             PatternBenefit benefit = 2)
      : ConvertOpToLLVMPattern<triton::gpu::LocalLoadOp>(converter, benefit),
        targetInfo(targetInfo) {}
  using OpAdaptor = typename triton::gpu::LocalLoadOp::Adaptor;

  LogicalResult
  matchAndRewrite(triton::gpu::LocalLoadOp op, OpAdaptor adaptor,
                  ConversionPatternRewriter &rewriter) const override {
    auto ctx = rewriter.getContext();
    auto loc = op.getLoc();
    MemDescType srcTy = op.getSrc().getType();
    RankedTensorType dstTy = op.getType();
    auto typeConverter = this->getTypeConverter();
    auto llvmElemTy = typeConverter->convertType(dstTy.getElementType());
    unsigned bitWidth = getIntOrFloatOrPtrBitWidth(llvmElemTy);

    // FP4 is represented as i8 and, when packed along K, can be
    // transposed using ds_read_tr8 which doesn't change packing.
    if (bitWidth != 16 && bitWidth != 8) {
      return failure();
    }
    auto ldsParams = targetInfo.queryLDSTransLoadParams(bitWidth);
    if (!ldsParams)
      return failure();

    auto paddedEnc =
        dyn_cast<triton::gpu::PaddedSharedEncodingAttr>(srcTy.getEncoding());
    auto maybeCvtDstLL = buildSharedToRegLayout(
        srcTy, dstTy, /*minPaddedInterval=*/ldsParams->tileSize,
        /*requiredPaddedAlign=*/1, /*requireSupportedLinearShared=*/false);
    if (failed(maybeCvtDstLL))
      return failure();
    LinearLayout cvtDstLL = *maybeCvtDstLL;
    auto smemObj = LLVM::getSharedMemoryObjectFromStruct(loc, adaptor.getSrc(),
                                                         llvmElemTy, rewriter);
    auto smemBase = smemObj.getBase();
    auto affineOffset = smemObj.getShmemOffset(loc, rewriter, srcTy);
    auto maskSpanAffineOffset = smemObj.getMaskSpanOffsets(srcTy);
    auto calcPaddedOffset = [&](Value smemOffset) {
      return applyPaddedOffset(loc, rewriter, paddedEnc, bitWidth, smemOffset);
    };

    llvm::SmallVector<Value> values;
    auto result =
        lowerDsReadTr(op, ldsParams.value(), loc, cvtDstLL, values, smemBase,
                      affineOffset, maskSpanAffineOffset, calcPaddedOffset,
                      llvmElemTy, rewriter, targetInfo);
    if (failed(result)) {
      return failure();
    }

    auto structTy = LLVM::LLVMStructType::getLiteral(
        ctx, SmallVector<Type>(values.size(), llvmElemTy));
    auto value = packLLElements(loc, typeConverter, values, rewriter, structTy);

    rewriter.replaceOp(op, value);
    return success();
  }

private:
  LogicalResult lowerDsReadTr(
      triton::gpu::LocalLoadOp op,
      ::triton::HCU::TargetInfo::LDSTransLoadParams ldsParams, Location loc,
      LinearLayout cvt,
      SmallVector<Value> &vals, // Input for stmatrix, output for ldmatrix
      Value smemBase, Value affineOffset, uint64_t maskSpanAffineOffset,
      std::function<Value(Value)> calcPaddedOffset, Type llvmElemTy,
      ConversionPatternRewriter &rewriter,
      const ::triton::HCU::TargetInfo &targetInfo) const {

    auto b = TritonLLVMOpBuilder(loc, rewriter);
    auto *ctx = rewriter.getContext();

    auto S = [ctx](StringRef v) { return StringAttr::get(ctx, v); };
    auto kReg = S("register");
    auto kLane = S("lane");
    auto kWarp = S("warp");
    auto kOffset = S("offset");
    auto kAddr = S("addr");
    auto smemPtrTy = ptr_ty(ctx, 3);
    auto bitWidth = getIntOrFloatOrPtrBitWidth(llvmElemTy);

    // Map onto offsets (contiguous part) and addr (non-contiguous part)
    LinearLayout fullTile;
    // Contiguous tile
    LinearLayout tile;
    // ds_read_tr*_b64 performs a cooperative transposed load across 16
    // threads. The instruction processes an Nx16 tile (N=4 for 16-bit, N=8 for
    // 8-bit). The loaded tile is re-packed/transposed where lane i will
    // receive the i-th column.
    //
    // Loaded tile layout (input):     Register layout (output after transpose):
    //     K0  K1  ... K15               R0  R1  R2  R3
    // M0[ ............... ]    =>  T0 [ .   .   .   . ]
    // M1[ ............... ]        T1 [ .   .   .   . ]
    // M2[ ............... ]        ...
    // M3[ ............... ]        T15[ .   .   .   . ]
    //
    // Each lane loads 64 contiguous bits from LDS. After the transpose,
    // lane i receives column i from the input (elements strided by 16
    // the loaded tile).
    //
    // For example with N=4 (16-bit):
    // - Lane 0 receives elements from column 0: originally at [t0,t4,t8,t12]
    // - Lane 1 receives elements from column 1: originally at [t0,t4,t8,t12]
    //   These are the second 16 bits loaded by the same lanes before repacking
    // - Lane 4 receives elements from column 4: originally at [t1,t5,t9,t13]
    //
    // Note that there is no restriction on where elements are loaded
    // from, only that each lane needs to load 64 contiguous bits from shared
    // memory. We require N number of lanes to be contiguous since they read
    // consecutive 64 bits loaded from the same lanes.
    tile = LinearLayout::identity1D(ldsParams.tileSize, kLane, kOffset);

    const auto isaFamily = targetInfo.getISAFamily();
    // B8 types on gfx1250 require a different tile with double the contiguity
    bool doubleB8Contiguity =
        isaFamily == HCU::ISAFamily::GFX1250 && bitWidth == 8;
    const unsigned missingLanes =
        targetInfo.getWarpSize() / tile.getInDimSize(kLane);
    unsigned otherLanes = 1;
    if (isaFamily == HCU::ISAFamily::CDNA4) {
      otherLanes = (bitWidth == 8) ? 2 : 4;
    } else if (doubleB8Contiguity) {
      otherLanes = 2;
    }

    if (doubleB8Contiguity) {
      fullTile =
          tile * LinearLayout::identity1D(ldsParams.tileSize / 2, kReg, kAddr) *
          LinearLayout::identity1D(otherLanes, kLane, kAddr) *
          LinearLayout::identity1D(2, kReg, kAddr) *
          LinearLayout::identity1D(missingLanes / otherLanes, kLane, kAddr);
    } else {
      fullTile =
          tile * LinearLayout::identity1D(otherLanes, kLane, kAddr) *
          LinearLayout::identity1D(ldsParams.tileSize, kReg, kAddr) *
          LinearLayout::identity1D(missingLanes / otherLanes, kLane, kAddr);
    }
    // Add warp dimension so we can invert and compose with reps later
    fullTile *= LinearLayout::identity1D(1, kWarp, kAddr);

    if (cvt.getInDimSize(kReg) < fullTile.getInDimSize(kReg)) {
      return failure();
    }

    auto maybeQuot = divideLeft(cvt, tile);
    if (!maybeQuot.has_value()) {
      return failure();
    }

    // From here on we perform the lowering
    auto reps = zerosLike(tile) * maybeQuot.value();

    // Sanity check
    assert(fullTile.getInDimSize(kReg) * bitWidth == ldsParams.instBitWidth);

    // If we are lowering a subslice, the subslice offsets shall not touch the
    // contiguous part of the tile
    if (maskSpanAffineOffset & (tile.getOutDimSizeLog2(kOffset) - 1)) {
      return failure();
    }

    LinearLayout addrLayout =
        buildTransposedAddrLayout(fullTile, reps, kLane, kWarp, kOffset, kAddr);

    // Compute the bits that are moved by one instruction
    // Compute elements for which we can swap the xor by an add
    auto [nAdditive, permStrides] =
        actionAdditiveStrides(reps, addrLayout, maskSpanAffineOffset);
    reps = permStrides.apply(reps);

    // Perform computation in bytes, LLVM optimises this better
    assert(bitWidth >= 8);
    auto i8Tile =
        zerosLike(LinearLayout::identity1D(bitWidth / 8, kReg, kOffset));
    auto i8AddrLayout = i8Tile * addrLayout;

    auto [laneId, warpId] = getLaneAndWarpId(rewriter, loc);
    auto regBase =
        applyLinearLayout(
            loc, rewriter, i8AddrLayout,
            {{kReg, b.i32_val(0)}, {kLane, laneId}, {kWarp, warpId}})[0]
            .second;

    // It's fine that we don't compute the offset in bytes as affineOffset
    // will be folded into a constant
    auto affineOffsetI8 = b.mul(affineOffset, b.i32_val(bitWidth / 8));
    regBase = b.xor_(regBase, affineOffsetI8);

    // Elements per op
    auto elemsPerInstr = fullTile.getInDimSize(kReg);
    auto elemsPerVec = ldsParams.instBitWidth / bitWidth;
    auto vecTy = vec_ty(llvmElemTy, elemsPerVec);
    auto numElemsI32 = (vecTy.getNumElements() * bitWidth / 32);
    auto vTyI32 = VectorType::get(numElemsI32, i32_ty);

    emitTransposedLocalLoadLoop(
        rewriter, b, reps, kReg, kLane, kWarp, smemBase, regBase, bitWidth / 8,
        nAdditive, elemsPerInstr, /*hoistOuterPtr=*/false, vecTy, llvmElemTy,
        vecTy.getNumElements(),
        [&](Value outerOffset, Value /*outerPtr*/, int regIdxAddBytes) {
          Value innerOffset = b.add(outerOffset, b.i32_val(regIdxAddBytes));
          Value vecAddr =
              b.gep(smemPtrTy, i8_ty, smemBase, calcPaddedOffset(innerOffset),
                    LLVM::GEPNoWrapFlags::inbounds);
          Value dsReadTr;
          switch (targetInfo.getISAFamily()) {
          case HCU::ISAFamily::GFX1250: {
            if (bitWidth == 16) {
              dsReadTr = LLVM::createLLVMIntrinsicCallOp(
                             rewriter, loc, "llvm.amdgcn.ds.load.tr16.b128",
                             {vecTy}, {vecAddr})
                             .getResult(0);
            } else {
              dsReadTr = LLVM::createLLVMIntrinsicCallOp(
                             rewriter, loc, "llvm.amdgcn.ds.load.tr8.b64",
                             {vTyI32}, {vecAddr})
                             .getResult(0);
            }
            break;
          }
          case HCU::ISAFamily::CDNA4: {
            if (bitWidth == 16) {
              dsReadTr = ROCDL::ds_read_tr16_b64::create(rewriter, loc, vecTy,
                                                         vecAddr);
            } else {
              dsReadTr = ROCDL::ds_read_tr8_b64::create(rewriter, loc, vTyI32,
                                                        vecAddr);
            }
            break;
          }
          default:
            llvm_unreachable("unsupported ISA family for ds_read_tr");
          }
          // GFX1250 is currently using LLVM intrinsics so it cannot cast it to
          // AliasAnalysisOpInterface
          if (targetInfo.getISAFamily() != HCU::ISAFamily::GFX1250)
            HCU::addLocalLoadNoAliasScope(
                op,
                cast<LLVM::AliasAnalysisOpInterface>(dsReadTr.getDefiningOp()));
          return dsReadTr;
        },
        vals);
    // apply all the inverse permutations in the reverse order
    assert(vals.size() == cvt.getInDimSize(kReg));
    vals = permStrides.inverse().apply(vals);

    return success();
  }

private:
  const HCU::TargetInfo &targetInfo;
};

// Shared -> dot operand B (opIdx = 1, kWidth = 4, 16-bit) through the matrix
// transposing LDS read ds_read_m32x16. One instruction returns, per lane,
// 4 consecutive k rows of two adjacent 16-column groups: for a [16 k, 32 n]
// tile whose n index is contiguous in LDS, out(L, j < 4) = V[4 * (L / 16) + j]
// [L % 16] and out(L, j >= 4) = V[4 * (L / 16) + j - 4][16 + L % 16], which is
// the operand layout of mmac_16x16x16. Every lane supplies its own address
// (row 4 * (L / 16) + (L % 16) / 4, 16 byte chunk L % 4), so any row pitch and
// any swizzle that keeps 8 elements contiguous works. This replaces the
// element-wise LDS read (or the register transpose in front of it) for a
// V tile that is stored once in its natural [k, n] order.
//
// Opt-in per kernel: the `lds_dot_operands` launch option marks the module.
class LocalLoadDsReadM32x16OpConversion
    : public ConvertOpToLLVMPattern<triton::gpu::LocalLoadOp> {
public:
  LocalLoadDsReadM32x16OpConversion(const LLVMTypeConverter &converter,
                                    const HCU::TargetInfo &targetInfo,
                                    PatternBenefit benefit)
      : ConvertOpToLLVMPattern<triton::gpu::LocalLoadOp>(converter, benefit),
        targetInfo(targetInfo) {}
  using OpAdaptor = typename triton::gpu::LocalLoadOp::Adaptor;

  LogicalResult
  matchAndRewrite(triton::gpu::LocalLoadOp op, OpAdaptor adaptor,
                  ConversionPatternRewriter &rewriter) const override {
    // Opt-in per kernel: the `lds_dot_operands` launch option marks the module.
    auto mod = op->getParentOfType<ModuleOp>();
    if (!mod || !mod->hasAttr("hcu.ds_read_m32x16"))
      return failure();
    if (!targetInfo.getArch().starts_with("gfx938"))
      return failure();

    auto ctx = rewriter.getContext();
    auto loc = op.getLoc();
    auto b = TritonLLVMOpBuilder(loc, rewriter);
    MemDescType srcTy = op.getSrc().getType();
    RankedTensorType dstTy = op.getType();

    auto dotEnc =
        dyn_cast<triton::gpu::DotOperandEncodingAttr>(dstTy.getEncoding());
    if (!dotEnc || dotEnc.getOpIdx() != 1 || dotEnc.getKWidth() != 4)
      return failure();
    auto mfma = dyn_cast<triton::gpu::AMDMfmaEncodingAttr>(dotEnc.getParent());
    if (!mfma || !mfma.isHCUMmac())
      return failure();
    auto elemTy = dstTy.getElementType();
    if (!elemTy.isBF16() && !elemTy.isF16())
      return failure();
    if (dstTy.getRank() != 2 || srcTy.getRank() != 2)
      return failure();
    if (!isa<triton::gpu::SwizzledSharedEncodingAttr>(srcTy.getEncoding()))
      return failure();
    if (SharedMemoryObject::getMaskSpanOffsets(srcTy) != 0)
      return failure();

    auto kReg = str_attr("register");
    auto kLane = str_attr("lane");
    auto kWarp = str_attr("warp");
    auto kBlock = str_attr("block");
    auto kOffset = str_attr("offset");
    auto dim0 = str_attr("dim0");
    auto dim1 = str_attr("dim1");

    // The operand layout has to be the one the instruction produces: lanes
    // 0-15 walk n, lane bits 4 and 5 walk k in steps of 4.
    LinearLayout dstLL = triton::gpu::toLinearLayout(dstTy);
    if (dstLL.getOutDimNames().begin()->str() != "dim0")
      return failure();
    std::vector<std::vector<int32_t>> expectLane = {{0, 1}, {0, 2}, {0, 4},
                                                    {0, 8}, {4, 0}, {8, 0}};
    if (dstLL.getBases().lookup(kLane) != expectLane)
      return failure();

    // The shared layout must keep 8 consecutive n elements contiguous.
    LinearLayout sharedLL = triton::gpu::toLinearLayout(srcTy);
    {
      auto offBases = sharedLL.getBases().lookup(kOffset);
      if (offBases.size() < 3)
        return failure();
      for (int i = 0; i < 3; ++i)
        if (offBases[i] != std::vector<int32_t>{0, 1 << i})
          return failure();
    }
    LinearLayout sharedOffsetLL = sharedLL.sublayout({kOffset}, {dim0, dim1});
    if (!sharedOffsetLL.isInvertible())
      return failure();
    LinearLayout sharedInv = sharedOffsetLL.invert();

    // One instruction yields 4 consecutive k for two column groups of 16: the
    // lane's own column and a second one that the pointer lanes may aim
    // anywhere. The layout decides where it has to point: the register basis
    // that moves along n (columns held by one lane, as opposed to by another
    // warp).
    int colStride = 0;
    for (auto &base : dstLL.getBases().lookup(kReg))
      if (base[0] == 0 && base[1] >= 16) {
        colStride = base[1];
        break;
      }
    if (colStride == 0 || (colStride & (colStride - 1)))
      return failure();

    int numRegs = dstLL.getInDimSize(kReg);
    std::map<std::pair<int, int>, int> coordToReg;
    SmallVector<std::pair<int, int>> coords(numRegs);
    for (int r = 0; r < numRegs; ++r) {
      auto out = dstLL.apply({{kReg, r}, {kLane, 0}, {kWarp, 0}, {kBlock, 0}});
      coords[r] = {out[0].second, out[1].second};
      coordToReg[coords[r]] = r;
    }
    struct Inst {
      int kb, nb;
      std::array<int, 8> regs;
    };
    SmallVector<Inst> insts;
    std::vector<bool> covered(numRegs, false);
    for (int r = 0; r < numRegs; ++r) {
      auto [k, n] = coords[r];
      if (k % 4 != 0 || (n & colStride))
        continue;
      Inst inst{k, n, {}};
      for (int j = 0; j < 8; ++j) {
        auto it = coordToReg.find({k + (j & 3), n + colStride * (j >> 2)});
        if (it == coordToReg.end() || covered[it->second])
          return failure();
        inst.regs[j] = it->second;
        covered[it->second] = true;
      }
      insts.push_back(inst);
    }
    if (llvm::count(covered, true) != numRegs)
      return failure();

    auto llvmElemTy = getTypeConverter()->convertType(elemTy);
    auto smemObj = LLVM::getSharedMemoryObjectFromStruct(loc, adaptor.getSrc(),
                                                         llvmElemTy, rewriter);
    auto smemPtrTy = ptr_ty(ctx, 3);
    auto [laneId, warpId] = getLaneAndWarpId(rewriter, loc);

    // The warp's own origin inside the operand (zero when warps broadcast).
    SmallVector<std::pair<StringAttr, Value>> warpIdx;
    for (auto name : dstLL.getInDimNames())
      warpIdx.push_back({name, name == kWarp ? warpId : b.i32_val(0)});
    auto warpOrigin = applyLinearLayout(loc, rewriter, dstLL, warpIdx);

    // Pointer lane decomposition of the instruction.
    Value rowInTile = b.add(b.shl(b.lshr(laneId, b.i32_val(4)), b.i32_val(2)),
                            b.and_(b.lshr(laneId, b.i32_val(2)), b.i32_val(3)));
    Value chunk = b.and_(laneId, b.i32_val(3));
    Value upper = b.lshr(chunk, b.i32_val(1));
    Value colInTile = b.add(b.shl(b.and_(chunk, b.i32_val(1)), b.i32_val(3)),
                            b.mul(upper, b.i32_val(colStride)));
    Value k0 = b.add(warpOrigin[0].second, rowInTile);
    Value n0 = b.add(warpOrigin[1].second, colInTile);

    auto vecI32Ty = vec_ty(i32_ty, 4);
    auto vecElemTy = vec_ty(llvmElemTy, 8);
    SmallVector<Value> outVals(numRegs);
    for (const Inst &inst : insts) {
      Value kk = b.add(k0, b.i32_val(inst.kb));
      Value nn = b.add(n0, b.i32_val(inst.nb));
      auto off =
          applyLinearLayout(loc, rewriter, sharedInv, {{dim0, kk}, {dim1, nn}});
      Value byteOff = b.shl(off[0].second, b.i32_val(1));
      Value addr = b.gep(smemPtrTy, i8_ty, smemObj.getBase(), byteOff,
                         LLVM::GEPNoWrapFlags::inbounds);
      Value raw = LLVM::createLLVMIntrinsicCallOp(
                      rewriter, loc, "llvm.hcu.ds.read.m32x16.b16", {vecI32Ty},
                      {addr, b.i32_val(0)})
                      .getResult(0);
      Value vec = b.bitcast(raw, vecElemTy);
      for (int j = 0; j < 8; ++j)
        outVals[inst.regs[j]] =
            b.extract_element(llvmElemTy, vec, b.i32_val(j));
    }

    auto structTy = LLVM::LLVMStructType::getLiteral(
        ctx, SmallVector<Type>(numRegs, llvmElemTy));
    Value result =
        packLLElements(loc, getTypeConverter(), outVals, rewriter, structTy);
    rewriter.replaceOp(op, result);
    return success();
  }

private:
  const HCU::TargetInfo &targetInfo;
};

class LocalLoadPackedTransposedOpConversion
    : public ConvertOpToLLVMPattern<
          triton::hcugpu::LocalLoadPackedTransposedOp> {
public:
  LocalLoadPackedTransposedOpConversion(const LLVMTypeConverter &converter,
                                        const HCU::TargetInfo &targetInfo,
                                        PatternBenefit benefit = 2)
      : ConvertOpToLLVMPattern<triton::hcugpu::LocalLoadPackedTransposedOp>(
            converter, benefit),
        targetInfo(targetInfo) {}
  using OpAdaptor =
      typename triton::hcugpu::LocalLoadPackedTransposedOp::Adaptor;

  LogicalResult
  matchAndRewrite(triton::hcugpu::LocalLoadPackedTransposedOp op,
                  OpAdaptor adaptor,
                  ConversionPatternRewriter &rewriter) const override {
    MemDescType srcTy = op.getSrc().getType();
    RankedTensorType dstTy = op.getType();
    auto typeConverter = this->getTypeConverter();
    auto llvmElemTy = typeConverter->convertType(dstTy.getElementType());
    unsigned bitWidth = llvmElemTy.getIntOrFloatBitWidth();

    // FP4 is represented as i8 and
    if (bitWidth != 8) {
      return failure();
    }
    // FP4 packed along M/N are not supported yet on GFX1250
    if (targetInfo.getISAFamily() == HCU::ISAFamily::GFX1250) {
      return failure();
    }

    return lowerSharedToDotOperandTransLL(op, adaptor, typeConverter, rewriter);
  }

private:
  LogicalResult
  lowerSharedToDotOperandTransLL(triton::hcugpu::LocalLoadPackedTransposedOp op,
                                 OpAdaptor adaptor,
                                 const LLVMTypeConverter *typeConverter,
                                 ConversionPatternRewriter &rewriter) const {
    auto ctx = rewriter.getContext();
    auto loc = op.getLoc();
    auto b = TritonLLVMOpBuilder(loc, rewriter);
    auto kReg = str_attr("register");
    auto kLane = str_attr("lane");
    auto kWarp = str_attr("warp");
    auto kOffset = str_attr("offset");
    auto dstTy = cast<RankedTensorType>(op.getType());
    auto srcTy = cast<MemDescType>(op.getSrc().getType());
    auto llvmElemTy = typeConverter->convertType(dstTy.getElementType());
    auto bitWidth = llvmElemTy.getIntOrFloatBitWidth();
    auto smemObj = LLVM::getSharedMemoryObjectFromStruct(loc, adaptor.getSrc(),
                                                         llvmElemTy, rewriter);
    mlir::Type retTy = dstTy;
    auto [laneId, warpId] = getLaneAndWarpId(rewriter, loc);
    auto affineOffset = smemObj.getShmemOffset(loc, rewriter, srcTy);
    auto maskSpanAffineOffset = smemObj.getMaskSpanOffsets(srcTy);
    auto calcPaddedOffset = [&](Value smemOffset) {
      return applyPaddedOffset(
          loc, rewriter,
          dyn_cast<triton::gpu::PaddedSharedEncodingAttr>(srcTy.getEncoding()),
          bitWidth, smemOffset);
    };

    auto shape = srcTy.getShape();
    auto ldsTransLoadParams = targetInfo.queryLDSTransLoadParams(bitWidth);
    if (!ldsTransLoadParams)
      return failure();
    // FP4 are packed into i8 so the real bitWidth is different
    auto llBitWidth = 4;
    auto ldsTransLayout = triton::gpu::chooseDsReadTrLayout(
        dstTy.getEncoding(), shape, llBitWidth,
        ldsTransLoadParams->instBitWidth,
        ldsTransLoadParams->numLanesInShuffleGroup);

    // Check that we have computed a layout
    if (!ldsTransLayout) {
      return failure();
    }

    auto smemPtrTy = ptr_ty(ctx, 3);
    auto paddedEnc =
        dyn_cast<triton::gpu::PaddedSharedEncodingAttr>(srcTy.getEncoding());
    LinearLayout cvt = LinearLayout::empty();
    if (paddedEnc) {
      const auto &sharedLL = paddedEnc.getLinearComponent();
      cvt = ldsTransLayout->invertAndCompose(sharedLL);
    } else {
      auto sharedLL = triton::gpu::toLinearLayout(srcTy);
      cvt = ldsTransLayout->invertAndCompose(sharedLL);
    }
    // Check that we will be able to vectorize the load.
    // Need to have exactly ldsTransLoadParams->tileSize,
    // otherwise we can't use ds_read_tr
    auto [elemsPerVec, permutation] =
        largestVectorisation(ctx, cvt, bitWidth, ldsTransLoadParams->tileSize);

    if (paddedEnc)
      elemsPerVec = std::min<int>(elemsPerVec, paddedEnc.getMinInterval());

    if (elemsPerVec != ldsTransLoadParams->tileSize)
      return failure();

    cvt = cvt.sublayout({kReg, kLane, kWarp}, {kOffset});
    auto lowerInst = [&](RewriterBase &rewriter, Location loc,
                         ArrayRef<Value> inVals, Value vecAddr, int idx,
                         VectorType vTy) -> SmallVector<Value> {
      auto numElemsI32 = (vTy.getNumElements() * bitWidth / 32);
      auto vTyI32 = VectorType::get(numElemsI32, i32_ty);
      Value dsReadTr =
          ROCDL::ds_read_tr4_b64::create(rewriter, loc, vTyI32, vecAddr);
      Value vecVal = b.bitcast(dsReadTr, vTy);
      SmallVector<Value> loadedVals;
      for (int v = 0; v < vTy.getNumElements(); v++) {
        loadedVals.push_back(
            b.extract_element(llvmElemTy, vecVal, b.i32_val(v)));
      }

      return loadedVals;
    };

    SmallVector<Value> outVals = lowerLdSt(
        loc, rewriter.getContext(), cvt, {}, // Input for store, output for load
        llvmElemTy, smemObj.getBase(), calcPaddedOffset, affineOffset,
        maskSpanAffineOffset, laneId, warpId, rewriter, targetInfo,
        ldsTransLoadParams->tileSize, lowerInst);
    Value result = packLLElements(loc, typeConverter, outVals, rewriter, retTy);
    rewriter.replaceOp(op, result);
    return success();
  }

private:
  const HCU::TargetInfo &targetInfo;
};

class LocalBarrierOpConversion
    : public ConvertOpToLLVMPattern<triton::gpu::LocalBarrierOp> {
public:
  LocalBarrierOpConversion(const LLVMTypeConverter &converter,
                           const HCU::TargetInfo &targetInfo,
                           PatternBenefit benefit)
      : ConvertOpToLLVMPattern<triton::gpu::LocalBarrierOp>(converter, benefit),
        targetInfo(targetInfo) {}
  using OpAdaptor = typename triton::gpu::LocalBarrierOp::Adaptor;

  LogicalResult
  matchAndRewrite(triton::gpu::LocalBarrierOp op, OpAdaptor adaptor,
                  ConversionPatternRewriter &rewriter) const override {
    if (!isCDNA(targetInfo.getISAFamily()))
      return failure();
    // In CDNA we can lower local_barrier to s_waitcnt + s_barrier
    // - s_waitcnt specifies how many operations to VMEM/LDS can be outstanding
    //   when the instruction completes.
    //   In this case we require 0 outstanding LDS operations
    //   hcugpu::MemoryCounterWaitOp will lower s_waitcnt
    // - s_barrier syncronizes the execution for the CTA
    auto dsAttr = rewriter.getI32IntegerAttr(0);
    rewriter.create<hcugpu::MemoryCounterWaitOp>(
        op->getLoc(), /* load= */ nullptr, /* store= */ nullptr,
        /* ds= */ dsAttr);
    rewriter.replaceOpWithNewOp<ROCDL::SBarrierOp>(op);

    return success();
  }

private:
  const HCU::TargetInfo &targetInfo;
};

/// Encodes the waitcnt value for HCUGPU architectures.
///
/// Note: This function duplicates the bitpacking logic from HCUGPU backend
/// (llvm/lib/Target/HCUGPU/Utils/HCUGPUBaseInfo.h), as it's not accessible from
/// llvm/include. The logic handles different encoding schemes across
/// various GPU architecture versions (pre-gfx9 to gfx11).
///
/// The waitcnt encoding uses different bit positions for each counter
/// based on the ISA version:
/// - Vmcnt (vector memory counter): tracks pending vector memory operations
/// - Expcnt (export counter): tracks pending export operations
/// - Lgkmcnt (LDS/GDS/scalar memory counter): tracks pending LDS/GDS/scalar
/// memory ops
///
/// Each architecture version has its own bit layout, Vmcnt, Expcnt and Lgkmcnt
/// are decoded as follows:
///     Vmcnt = Waitcnt[3:0]        (pre-gfx9)
///     Vmcnt = Waitcnt[15:14,3:0]  (gfx9,10)
///     Vmcnt = Waitcnt[15:10]      (gfx11)
///     Expcnt = Waitcnt[6:4]       (pre-gfx11)
///     Expcnt = Waitcnt[2:0]       (gfx11)
///     Lgkmcnt = Waitcnt[11:8]     (pre-gfx10)
///     Lgkmcnt = Waitcnt[13:8]     (gfx10)
///     Lgkmcnt = Waitcnt[9:4]      (gfx11)
static FailureOr<unsigned> encodeWaitcnt(llvm::AMDGPU::IsaVersion isaVersion,
                                         unsigned vmcnt, unsigned lgkmcnt) {
  if (isaVersion.Major == 9) {
    vmcnt = std::min(63u, vmcnt);
    unsigned expcnt = 0x7;
    lgkmcnt = std::min(15u, lgkmcnt);
    unsigned lowBits = vmcnt & 0xF;
    unsigned highBits = (vmcnt >> 4) << 14;
    unsigned otherCnts = (expcnt << 4) | (lgkmcnt << 8);
    return lowBits | highBits | otherCnts;
  }
  if (isaVersion.Major == 10) {
    vmcnt = std::min(63u, vmcnt);
    unsigned expcnt = 0x7;
    lgkmcnt = std::min(63u, lgkmcnt);
    unsigned lowBits = vmcnt & 0xF;
    unsigned highBits = (vmcnt >> 4) << 14;
    unsigned otherCnts = (expcnt << 4) | (lgkmcnt << 8);
    return lowBits | highBits | otherCnts;
  }
  if (isaVersion.Major == 11) {
    vmcnt = std::min(63u, vmcnt);
    unsigned expcnt = 0x7;
    lgkmcnt = std::min(63u, lgkmcnt);
    return (vmcnt << 10) | expcnt | (lgkmcnt << 4);
  }
  return failure();
}

struct MemoryCounterWaitOpConversion
    : public ConvertOpToLLVMPattern<hcugpu::MemoryCounterWaitOp> {
  MemoryCounterWaitOpConversion(const LLVMTypeConverter &converter,
                                const HCU::TargetInfo &targetInfo,
                                PatternBenefit benefit)
      : ConvertOpToLLVMPattern(converter, benefit), targetInfo(targetInfo) {}

  LogicalResult
  matchAndRewrite(hcugpu::MemoryCounterWaitOp op, OpAdaptor adaptor,
                  ConversionPatternRewriter &rewriter) const override {
    auto isaVersion = targetInfo.getIsaVersion();

    /// If major version >= fgx12, lower  to
    ///   * ROCDL::WaitDscntOp if ds is present
    ///   * ROCDL::WaitLoadcntOp if load is present
    ///   * ROCDL::WaitStorecntOp if store is present
    if (isaVersion.Major >= 12) {
      Location loc = op.getLoc();
      if (std::optional<int> ds = adaptor.getDs())
        ROCDL::WaitDscntOp::create(rewriter, loc, *ds);

      if (std::optional<int> load = adaptor.getLoad())
        ROCDL::WaitLoadcntOp::create(rewriter, loc, *load);

      if (std::optional<int> store = adaptor.getStore())
        ROCDL::WaitStorecntOp::create(rewriter, loc, *store);

      rewriter.eraseOp(op);
      return success();
    }

    /// Otherwise, lower to ROCDL::SWaitcntOp
    auto getVal = [](Attribute attr) -> unsigned {
      if (attr)
        return cast<IntegerAttr>(attr).getInt();

      // This value will be clamped to the maximum value for the target version.
      return 1024;
    };
    unsigned ds = getVal(adaptor.getDsAttr());

    unsigned vmcnt = 1024;
    Attribute load = adaptor.getLoadAttr();
    Attribute store = adaptor.getStoreAttr();
    if (load && store) {
      vmcnt = getVal(load) + getVal(store);
    } else if (load) {
      vmcnt = getVal(load);
    } else if (store) {
      vmcnt = getVal(store);
    }

    FailureOr<unsigned> waitcnt = encodeWaitcnt(isaVersion, vmcnt, ds);
    if (failed(waitcnt))
      return op.emitOpError("unsupported chipset");

    rewriter.replaceOpWithNewOp<ROCDL::SWaitcntOp>(op, *waitcnt);
    return success();
  }

private:
  const HCU::TargetInfo &targetInfo;
};

static LLVM::LLVMFuncOp
getOrInsertHcuDsReadM32x32B8Intrinsic(ModuleOp moduleOp, Location loc,
                                      RewriterBase &rewriter) {
  constexpr StringRef kIntrinsicName = "llvm.hcu.ds.read.m32x32.b8.v4i32.p3";
  if (auto fn = moduleOp.lookupSymbol<LLVM::LLVMFuncOp>(kIntrinsicName))
    return fn;
  auto *ctx = rewriter.getContext();
  auto v4i32Ty = vec_ty(i32_ty, 4);
  auto smemPtrTy = ptr_ty(ctx, 3);
  auto fnTy = LLVM::LLVMFunctionType::get(v4i32Ty, {smemPtrTy, i32_ty});
  RewriterBase::InsertionGuard guard(rewriter);
  rewriter.setInsertionPointToStart(moduleOp.getBody());
  return LLVM::LLVMFuncOp::create(rewriter, loc, kIntrinsicName, fnTy,
                                  LLVM::Linkage::External);
}

// Partition outer register basis columns [startIdx, numBases) into additive
// (disjoint from baseBits and every non-additive register basis, with OR-sum <=
// maxAdditiveOffset) and non-additive (kept as XOR) sets via fixed point.
static std::pair<SmallVector<size_t>, SmallVector<size_t>>
partitionAdditiveRegBases(
    ArrayRef<std::vector<int32_t>> regBases, size_t startIdx, uint64_t baseBits,
    uint64_t maxAdditiveOffset = std::numeric_limits<uint64_t>::max()) {
  const size_t numBases = regBases.size();
  startIdx = std::min(startIdx, numBases);
  auto getBasis = [&](size_t idx) -> uint64_t {
    return static_cast<uint64_t>(static_cast<uint32_t>(regBases[idx][0]));
  };
  SmallVector<bool> isFront(numBases, false);
  for (size_t idx = startIdx; idx < numBases; ++idx) {
    uint64_t b = getBasis(idx);
    if ((b & baseBits) == 0 && b <= maxAdditiveOffset)
      isFront[idx] = true;
  }
  auto propagateConflicts = [&]() {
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
  };
  propagateConflicts();
  while (true) {
    uint64_t frontOr = 0;
    size_t evictIdx = numBases;
    for (size_t idx = startIdx; idx < numBases; ++idx) {
      if (isFront[idx]) {
        frontOr |= getBasis(idx);
        evictIdx = idx;
      }
    }
    if (frontOr <= maxAdditiveOffset || evictIdx == numBases)
      break;
    isFront[evictIdx] = false;
    propagateConflicts();
  }
  SmallVector<size_t> front, back;
  front.reserve(numBases);
  for (size_t idx = 0; idx < startIdx; ++idx)
    front.push_back(idx);
  for (size_t idx = startIdx; idx < numBases; ++idx)
    (isFront[idx] ? front : back).push_back(idx);
  return {std::move(front), std::move(back)};
}

// Exact inverse of actionRemoveBroadcastedRegs (which strips zero register
// basis columns, even when non-zero register bases are linearly dependent).
static SmallVector<Value> expandZeroRegBases(const SmallVector<Value> &values,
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

// Conservative base-pointer alignment proof for HCU INT8 fast paths (runs
// after inlining and scf-to-cf). Unproven sources return false and fall back
// untouched to generic Triton lowering.
static bool hasProvenSharedBaseAlignmentImpl(Value val, uint64_t requiredAlign,
                                             DenseSet<Value> &visited,
                                             bool &sawAlloc) {
  if (!val)
    return false;
  if (!visited.insert(val).second)
    return true;
  if (auto allocOp = val.getDefiningOp<triton::gpu::LocalAllocOp>()) {
    if (!allocOp.isSharedMemoryAlloc())
      return false;
    int32_t align = allocOp.getAlignmentOrDefault();
    auto offAttr = allocOp->getAttrOfType<IntegerAttr>("allocation.offset");
    if (align <= 0 || (static_cast<uint64_t>(align) % requiredAlign) != 0 ||
        !offAttr || (offAttr.getValue().getZExtValue() % requiredAlign) != 0)
      return false;
    auto func = allocOp->getParentOfType<FunctionOpInterface>();
    auto mod = allocOp->getParentOfType<ModuleOp>();
    if (!func || !mod || !triton::isKernel(func))
      return false;
    if (auto llvmFn = dyn_cast<LLVM::LLVMFuncOp>(func.getOperation());
        llvmFn && llvmFn.getLinkage() != LLVM::Linkage::External)
      return false;
    auto globalBase = mod.lookupSymbol<LLVM::GlobalOp>("global_smem");
    if (!globalBase)
      return false;
    uint64_t gAlign = globalBase.getAlignment().value_or(1);
    if (gAlign < requiredAlign || (gAlign % requiredAlign) != 0)
      return false;
    sawAlloc = true;
    return true;
  }
  if (auto transOp = val.getDefiningOp<triton::gpu::MemDescTransOp>())
    return hasProvenSharedBaseAlignmentImpl(transOp.getSrc(), requiredAlign,
                                            visited, sawAlloc);
  if (auto subOp = val.getDefiningOp<triton::gpu::MemDescSubsliceOp>()) {
    auto srcTy = subOp.getSrc().getType();
    auto dstTy = subOp.getType();
    auto offsets = subOp.getOffsets();
    // Guard against MemDescSubsliceOp::verify() allowing non-zero offsets on
    // identity subslices (srcShape == dstShape).
    if (srcTy.getShape() == dstTy.getShape() &&
        llvm::any_of(offsets, [](int32_t off) { return off != 0; }))
      return false;
    return hasProvenSharedBaseAlignmentImpl(subOp.getSrc(), requiredAlign,
                                            visited, sawAlloc);
  }
  if (auto indexOp = val.getDefiningOp<triton::gpu::MemDescIndexOp>()) {
    MemDescType dstTy = indexOp.getResult().getType();
    int elemBits = getIntOrFloatOrPtrBitWidth(dstTy.getElementType());
    if (elemBits <= 0 || (elemBits % 8) != 0)
      return false;
    uint64_t elemBytes = static_cast<uint64_t>(elemBits / 8);
    uint64_t strideMod = elemBytes % requiredAlign;
    for (int64_t dim : triton::gpu::getAllocationShapePerCTA(
             dstTy.getEncoding(), dstTy.getShape())) {
      if (dim < 0)
        return false;
      strideMod = (strideMod * (static_cast<uint64_t>(dim) % requiredAlign)) %
                  requiredAlign;
    }
    if (strideMod != 0)
      return false;
    if (auto padEnc = dyn_cast<triton::gpu::PaddedSharedEncodingAttr>(
            dstTy.getEncoding())) {
      if (llvm::any_of(padEnc.getPaddings(), [&](unsigned pad) {
            return ((static_cast<uint64_t>(pad) % requiredAlign) *
                    (elemBytes % requiredAlign)) %
                       requiredAlign !=
                   0;
          }))
        return false;
    }
    return hasProvenSharedBaseAlignmentImpl(indexOp.getSrc(), requiredAlign,
                                            visited, sawAlloc);
  }
  if (auto castOp = val.getDefiningOp<UnrealizedConversionCastOp>())
    return castOp.getNumOperands() == 1 && castOp.getNumResults() == 1 &&
           hasProvenSharedBaseAlignmentImpl(castOp.getOperand(0), requiredAlign,
                                            visited, sawAlloc);
  if (auto blockArg = dyn_cast<BlockArgument>(val)) {
    Block *block = blockArg.getOwner();
    if (!block || block->isEntryBlock() || block->hasNoPredecessors())
      return false;
    unsigned argIdx = blockArg.getArgNumber();
    for (Block *pred : block->getPredecessors()) {
      auto br = dyn_cast<BranchOpInterface>(pred->getTerminator());
      if (!br)
        return false;
      for (auto [succIdx, succ] : llvm::enumerate(br->getSuccessors())) {
        if (succ != block)
          continue;
        SuccessorOperands ops = br.getSuccessorOperands(succIdx);
        if (argIdx >= ops.size() || ops.isOperandProduced(argIdx) ||
            !hasProvenSharedBaseAlignmentImpl(ops[argIdx], requiredAlign,
                                              visited, sawAlloc))
          return false;
      }
    }
    return true;
  }
  return false;
}

static bool hasProvenSharedBaseAlignment(Value memdesc,
                                         uint64_t requiredAlign) {
  DenseSet<Value> visited;
  bool sawAlloc = false;
  return hasProvenSharedBaseAlignmentImpl(memdesc, requiredAlign, visited,
                                          sawAlloc) &&
         sawAlloc;
}

// Lowers transposed 8-bit shared-memory loads (including memdesc_subview
// subslices) on HCU gfx936 to hardware ds_read_m32x32_b8 via the LLVM
// intrinsic @llvm.hcu.ds.read.m32x32.b8.v4i32.p3.
//
// Each lane L in wave64 supplies one 16-byte-aligned LDS address. Across the
// wavefront, lanes L = (row << 1) | half (row in 0..31, half in 0..1) supply a
// 32x32-byte tile. After hardware transpose, lane l receives 16 bytes (<4xi32>)
// from column (l & 15):
//   byte b in 0..7  (v[0:1]): srcLane = ((((l >> 4) * 8) + b) << 1) | 0
//   byte b in 8..15 (v[2:3]): srcLane = ((((l >> 4) * 8) + (b - 8)) << 1) | 1
class HcuMatrixTransLocalLoadOpConversion
    : public ConvertOpToLLVMPattern<triton::gpu::LocalLoadOp> {
public:
  HcuMatrixTransLocalLoadOpConversion(const LLVMTypeConverter &converter,
                                      const HCU::TargetInfo &targetInfo,
                                      PatternBenefit benefit = 2)
      : ConvertOpToLLVMPattern<triton::gpu::LocalLoadOp>(converter, benefit),
        targetInfo(targetInfo) {}
  using OpAdaptor = typename triton::gpu::LocalLoadOp::Adaptor;

  LogicalResult
  matchAndRewrite(triton::gpu::LocalLoadOp op, OpAdaptor adaptor,
                  ConversionPatternRewriter &rewriter) const override {
    if (!targetInfo.supportsHcuMatrixTransLoadB8() ||
        targetInfo.getWarpSize() != 64)
      return failure();

    auto *ctx = rewriter.getContext();
    auto loc = op.getLoc();
    MemDescType srcTy = op.getSrc().getType();
    RankedTensorType dstTy = op.getType();
    const auto *typeConverter = this->getTypeConverter();
    Type llvmElemTy = typeConverter->convertType(dstTy.getElementType());
    if (!llvmElemTy || !llvmElemTy.isInteger(8))
      return failure();

    if (!isa<triton::gpu::DistributedEncodingTrait>(dstTy.getEncoding()) ||
        !isPositivePowerOfTwoShape(dstTy.getShape()) ||
        !isa<triton::gpu::SharedEncodingTrait>(srcTy.getEncoding()) ||
        srcTy.getAllocShape().size() < srcTy.getShape().size() ||
        srcTy.getAllocShape().size() - srcTy.getShape().size() > 1)
      return failure();
    if (!hasProvenSharedBaseAlignment(op.getSrc(), /*requiredAlign=*/16))
      return failure();

    // gfx936 ds_read_m32x32_b8 silently masks the low 4 address bits (16-byte
    // alignment required), so every padded interval must be >= 16 bytes and
    // every padding must be a multiple of 16 bytes (1 element == 1 byte).
    // Validate the shared encoding before querying getMaskSpanOffsets(), which
    // may call toLinearLayout() on subslice descriptors.
    auto paddedEnc =
        dyn_cast<triton::gpu::PaddedSharedEncodingAttr>(srcTy.getEncoding());
    auto maybeCvtDstLL = buildSharedToRegLayout(
        srcTy, dstTy, /*minPaddedInterval=*/16, /*requiredPaddedAlign=*/16,
        /*requireSupportedLinearShared=*/true);
    if (failed(maybeCvtDstLL))
      return failure();
    LinearLayout cvtDstLL = *maybeCvtDstLL;

    // Check subslice alignment statically before touching the IR.
    // Subslice offset must not perturb the 16-byte contiguous lane tile (also
    // conservatively falls back for padded subslices whose mask is ~0).
    uint64_t maskSpanAffineOffset =
        SharedMemoryObject::getMaskSpanOffsets(srcTy);
    if ((maskSpanAffineOffset & 15) != 0)
      return failure();

    auto kReg = str_attr("register");
    auto kLane = str_attr("lane");
    auto kWarp = str_attr("warp");
    auto kOffset = str_attr("offset");
    auto kAddr = str_attr("addr");

    auto removeBroadcast = actionRemoveBroadcastedRegs(cvtDstLL);
    LinearLayout cvt = removeBroadcast.isIdentity()
                           ? cvtDstLL
                           : removeBroadcast.apply(cvtDstLL);
    if (cvt.getInDimSize(kLane) != 64 || cvt.getInDimSize(kReg) < 8)
      return failure();

    // Verify 16-byte contiguity across lane[0..3].
    LinearLayout tile = LinearLayout::identity1D(16, kLane, kOffset);
    auto maybeQuot = divideLeft(cvt, tile);
    if (!maybeQuot)
      return failure();

    // All legality checks passed; begin IR emission.
    LinearLayout reps = zerosLike(tile) * *maybeQuot;
    bool isHalfTile = cvt.getInDimSize(kReg) == 8;
    if (isHalfTile) {
      // Pad single 8-register (32x16) tile to 16 registers by duplicating
      // half32=0 into half32=1; we only keep the low 8 bytes (v[0:1]).
      reps = reps * LinearLayout::zeros1D(2, kReg, kOffset);
    }

    // Hardware bijective tile: (kReg[16], kLane[64], kWarp[1]) ->
    // (kOffset[16], kAddr[64]).
    LinearLayout fullTile(
        {{kReg, {{0, 2}, {0, 4}, {0, 8}, {0, 1}}},
         {kLane, {{1, 0}, {2, 0}, {4, 0}, {8, 0}, {0, 16}, {0, 32}}},
         {kWarp, {}}},
        {{kOffset, 16}, {kAddr, 64}}, /*requireSurjective=*/true);

    LinearLayout addrLayout =
        buildTransposedAddrLayout(fullTile, reps, kLane, kWarp, kOffset, kAddr);

    // Split outer register bases (idx >= 4) into additive (disjoint bits from
    // lane/warp/affine and all non-additive register bases, folding into
    // ds_read_m32x32_b8's 16-bit immediate offset when unpadded) and
    // non-additive (XORed into the outer base offset).
    uint64_t baseBits = maskSpanAffineOffset | 15u;
    for (const auto &basis : addrLayout.getBases().lookup(kLane))
      baseBits |= static_cast<uint64_t>(static_cast<uint32_t>(basis[0]));
    for (const auto &basis : addrLayout.getBases().lookup(kWarp))
      baseBits |= static_cast<uint64_t>(static_cast<uint32_t>(basis[0]));

    const auto &regBases = reps.getBases().lookup(kReg);
    uint64_t maxAdditiveOffset =
        paddedEnc ? std::numeric_limits<uint64_t>::max() : 65535u;
    auto [front, back] = partitionAdditiveRegBases(regBases, /*startIdx=*/4,
                                                   baseBits, maxAdditiveOffset);
    SmallVector<size_t> perm = front;
    llvm::append_range(perm, back);
    ColumnAction permStrides(perm, kReg, regBases.size());
    reps = permStrides.apply(reps);
    int nAdditive = 1 << front.size();

    auto b = TritonLLVMOpBuilder(loc, rewriter);
    auto smemPtrTy = ptr_ty(ctx, 3);
    auto v16ElemTy = vec_ty(llvmElemTy, 16);
    auto smemObj = LLVM::getSharedMemoryObjectFromStruct(loc, adaptor.getSrc(),
                                                         llvmElemTy, rewriter);
    Value smemBase = smemObj.getBase();
    Value affineOffset = smemObj.getShmemOffset(loc, rewriter, srcTy);

    auto [laneId, warpId] = getLaneAndWarpId(rewriter, loc);
    Value regBase = applyLinearLayout(loc, rewriter, addrLayout,
                                      {{kLane, laneId}, {kWarp, warpId}})[0]
                        .second;
    regBase = b.xor_(regBase, affineOffset);

    auto moduleOp = op->getParentOfType<ModuleOp>();
    LLVM::LLVMFuncOp intrinFunc =
        getOrInsertHcuDsReadM32x32B8Intrinsic(moduleOp, loc, rewriter);

    SmallVector<Value> outVals;
    outVals.reserve(cvt.getInDimSize(kReg));
    int keepElems = isHalfTile ? 8 : 16;
    emitTransposedLocalLoadLoop(
        rewriter, b, reps, kReg, kLane, kWarp, smemBase, regBase,
        /*elemBytes=*/1, nAdditive, /*elemsPerInstr=*/16,
        /*hoistOuterPtr=*/!paddedEnc, v16ElemTy, llvmElemTy, keepElems,
        [&](Value outerOffset, Value outerPtr, int regIdxAddBytes) {
          if (paddedEnc) {
            Value innerOff = regIdxAddBytes
                                 ? b.add(outerOffset, b.i32_val(regIdxAddBytes))
                                 : outerOffset;
            Value paddedOff = applyPaddedOffset(loc, rewriter, paddedEnc,
                                                /*bitWidth=*/8, innerOff);
            Value ptr = b.gep(smemPtrTy, i8_ty, smemBase, paddedOff,
                              LLVM::GEPNoWrapFlags::inbounds);
            return LLVM::CallOp::create(rewriter, loc, intrinFunc,
                                        ValueRange{ptr, b.i32_val(0)})
                .getResult();
          }
          return LLVM::CallOp::create(
                     rewriter, loc, intrinFunc,
                     ValueRange{outerPtr, b.i32_val(regIdxAddBytes)})
              .getResult();
        },
        outVals);

    if (!isHalfTile)
      outVals = permStrides.inverse().apply(outVals);
    if (!removeBroadcast.isIdentity())
      outVals = expandZeroRegBases(outVals, cvtDstLL, kReg);

    auto structTy = LLVM::LLVMStructType::getLiteral(
        ctx, SmallVector<Type>(outVals.size(), llvmElemTy));
    Value packed =
        packLLElements(loc, typeConverter, outVals, rewriter, structTy);
    rewriter.replaceOp(op, packed);
    return success();
  }

private:
  const HCU::TargetInfo &targetInfo;
};

struct PackedI8StorePlan {
  LinearLayout cvt;
  LinearLayout addrLayout;
  ColumnAction removeBroadcast;
  ColumnAction permAction;
  int laneBit0 = -1;
  int laneBit1 = -1;
  int nAdditive = 4;
};

// Analyze whether an 8-bit shared-memory store with scalar register stride
// (elemsPerVec == 1) can be repacked across a 4-lane warp group into aligned
// 32-bit stores (ds_write_b32) using 2 butterfly shuffles + v_perm_b32.
static std::optional<PackedI8StorePlan>
planPackedI8LocalStore(MLIRContext *ctx, RankedTensorType regTy,
                       MemDescType memDescTy, bool isZeroOffset,
                       const HCU::TargetInfo &targetInfo) {
  if (!targetInfo.supportsPackedB8LocalStore() ||
      targetInfo.getWarpSize() != 64)
    return std::nullopt;
  if (getIntOrFloatOrPtrBitWidth(memDescTy.getElementType()) != 8)
    return std::nullopt;
  if (!isa<triton::gpu::DistributedEncodingTrait>(regTy.getEncoding()) ||
      !isPositivePowerOfTwoShape(regTy.getShape()) ||
      !isa<triton::gpu::SharedEncodingTrait>(memDescTy.getEncoding()) ||
      isa<triton::gpu::PaddedSharedEncodingAttr>(memDescTy.getEncoding()) ||
      memDescTy.getAllocShape().size() < memDescTy.getShape().size() ||
      memDescTy.getAllocShape().size() - memDescTy.getShape().size() > 1 ||
      !isSupportedLinearSharedMemDesc(memDescTy))
    return std::nullopt;
  // Query getMaskSpanOffsets() only after confirming target, dtype, and
  // LinearLayout-supported shared encoding so special encodings (e.g. MLS)
  // fall back cleanly without asserting.
  uint64_t maskSpanAffineOffset =
      isZeroOffset ? 0 : SharedMemoryObject::getMaskSpanOffsets(memDescTy);
  if ((maskSpanAffineOffset & 3) != 0)
    return std::nullopt;

  auto kReg = str_attr("register");
  auto kLane = str_attr("lane");
  auto kWarp = str_attr("warp");
  auto kBlock = str_attr("block");
  auto kOffset = str_attr("offset");

  LinearLayout regLayout = triton::gpu::toLinearLayout(regTy);
  LinearLayout sharedLayout = triton::gpu::toLinearLayout(memDescTy);
  LinearLayout cvt = regLayout.invertAndCompose(sharedLayout);
  if (!cvt.isTrivialOver({kBlock}))
    return std::nullopt;
  cvt = cvt.sublayout({kReg, kLane, kWarp}, {kOffset});

  ColumnAction removeBroadcast = actionRemoveBroadcastedRegs(cvt);
  if (!removeBroadcast.isIdentity())
    cvt = removeBroadcast.apply(cvt);

  auto [elemsPerVec, _] = largestVectorisation(ctx, cvt, /*bitwidth=*/8);
  if (elemsPerVec != 1)
    return std::nullopt;

  const auto &regBases = cvt.getBases().lookup(kReg);
  const auto &laneBases = cvt.getBases().lookup(kLane);
  const auto &warpBases = cvt.getBases().lookup(kWarp);
  if (regBases.size() < 2 || laneBases.size() != 6)
    return std::nullopt;

  int laneBit0 = -1;
  int laneBit1 = -1;
  for (int l = 0; l < static_cast<int>(laneBases.size()); ++l) {
    int basis = laneBases[l][0];
    if (basis == 1) {
      if (laneBit0 != -1)
        return std::nullopt;
      laneBit0 = l;
    } else if (basis == 2) {
      if (laneBit1 != -1)
        return std::nullopt;
      laneBit1 = l;
    } else if ((basis & 3) != 0) {
      return std::nullopt;
    }
  }
  if (laneBit0 == -1 || laneBit1 == -1)
    return std::nullopt;

  for (const auto &basis : regBases) {
    if ((basis[0] & 3) != 0)
      return std::nullopt;
  }
  for (const auto &basis : warpBases) {
    if ((basis[0] & 3) != 0)
      return std::nullopt;
  }
  if (regBases[0][0] == regBases[1][0])
    return std::nullopt;

  // Lightweight profitability gate calibrated on gfx936 (BW1000):
  // laneBit 0/1 lower to 1x DPP quad_perm and laneBit 4 lowers to 1x
  // ds_swizzle_b32 (cost 1), whereas laneBit 2/3 lower to 2x DPP row_shl/shr +
  // moves and laneBit 5 lowers to ds_bpermute_b32 + address VALU (cost 2).
  // When both shuffle stages need multi-instruction lowering (cost >= 4, e.g.
  // (2,3)/(2,5)/(3,5)) at high per-thread register counts (>= 32 bytes),
  // VALU/VGPR pressure outweighs the 4x ds_write reduction.
  auto shuffleXorCost = [](int laneBit) -> int {
    return (laneBit == 0 || laneBit == 1 || laneBit == 4) ? 1 : 2;
  };
  int shuffleCost = shuffleXorCost(laneBit0) + shuffleXorCost(laneBit1);
  if (shuffleCost >= 4 && cvt.getInDimSize(kReg) >= 32)
    return std::nullopt;

  // Swap (regBit0, regBit1) <-> (laneBit0, laneBit1) so each lane in the
  // 4-lane group owns 4 consecutive bytes destined for a 4-byte-aligned dword.
  auto packedLaneBases = laneBases;
  packedLaneBases[laneBit0] = regBases[0];
  packedLaneBases[laneBit1] = regBases[1];

  LinearLayout addrLayout({{kLane, packedLaneBases}, {kWarp, warpBases}},
                          {{kOffset, cvt.getOutDimSize(kOffset)}},
                          /*requireSurjective=*/false);

  uint64_t baseBits = maskSpanAffineOffset | 3u;
  for (const auto &basis : packedLaneBases)
    baseBits |= static_cast<uint64_t>(static_cast<uint32_t>(basis[0]));
  for (const auto &basis : warpBases)
    baseBits |= static_cast<uint64_t>(static_cast<uint32_t>(basis[0]));

  auto [front, back] =
      partitionAdditiveRegBases(regBases, /*startIdx=*/2, baseBits);
  SmallVector<size_t> perm = front;
  llvm::append_range(perm, back);
  ColumnAction permAction(perm, kReg, regBases.size());

  PackedI8StorePlan plan;
  plan.cvt = permAction.apply(cvt);
  plan.addrLayout = std::move(addrLayout);
  plan.removeBroadcast = std::move(removeBroadcast);
  plan.permAction = std::move(permAction);
  plan.laneBit0 = laneBit0;
  plan.laneBit1 = laneBit1;
  plan.nAdditive = 1 << front.size();
  return plan;
}

static void emitPackedI8LocalStore(Location loc, MLIRContext *ctx,
                                   const PackedI8StorePlan &plan,
                                   ArrayRef<Value> inVals, Type llvmElemTy,
                                   MemDescType memDescTy,
                                   SharedMemoryObject smemObj,
                                   ConversionPatternRewriter &rewriter,
                                   const HCU::TargetInfo &targetInfo) {
  auto b = TritonLLVMOpBuilder(loc, rewriter);
  auto smemPtrTy = ptr_ty(ctx, 3);
  auto v4ElemTy = vec_ty(llvmElemTy, 4);
  auto kReg = str_attr("register");
  auto kLane = str_attr("lane");
  auto kWarp = str_attr("warp");

  SmallVector<Value> vals = to_vector(inVals);
  if (!plan.removeBroadcast.isIdentity())
    vals = plan.removeBroadcast.apply(vals);
  vals = plan.permAction.apply(vals);

  auto [laneId, warpId] = getLaneAndWarpId(rewriter, loc);
  Value regBase = applyLinearLayout(loc, rewriter, plan.addrLayout,
                                    {{kLane, laneId}, {kWarp, warpId}})[0]
                      .second;
  Value affineOffset = smemObj.getShmemOffset(loc, rewriter, memDescTy);
  regBase = b.xor_(regBase, affineOffset);

  int stride0 = 1 << plan.laneBit0;
  int stride1 = 1 << plan.laneBit1;
  Value bit0 = b.icmp_ne(b.and_(laneId, b.i32_val(stride0)), b.i32_val(0));
  Value bit1 = b.icmp_ne(b.and_(laneId, b.i32_val(stride1)), b.i32_val(0));
  // llvm.amdgcn.perm(src0_hi, src1_lo, byte_sel): bytes 0..3 from src1_lo
  // (self), bytes 4..7 from src0_hi (peer).
  Value sel0 = b.select(bit0, b.i32_val(0x03070105), b.i32_val(0x06020400));
  Value sel1 = b.select(bit1, b.i32_val(0x03020706), b.i32_val(0x05040100));

  int numRegs = plan.cvt.getInDimSize(kReg);
  for (int i = 0; i < numRegs; i += plan.nAdditive) {
    int regIdx = plan.cvt.apply({{kReg, i}, {kLane, 0}, {kWarp, 0}})[0].second;
    Value outerOffset = regIdx ? b.xor_(regBase, b.i32_val(regIdx)) : regBase;
    for (int j = 0; j < plan.nAdditive; j += 4) {
      Value vec = b.undef(v4ElemTy);
      for (int k = 0; k < 4; ++k)
        vec = b.insert_element(vec, vals[i + j + k], b.i32_val(k));
      Value p = b.bitcast(vec, i32_ty);

      Value peer0 = targetInfo.shuffleXor(rewriter, loc, p, stride0);
      Value t =
          LLVM::createLLVMIntrinsicCallOp(rewriter, loc, "llvm.amdgcn.perm",
                                          {i32_ty}, {peer0, p, sel0})
              .getResult(0);

      Value peer1 = targetInfo.shuffleXor(rewriter, loc, t, stride1);
      Value packed =
          LLVM::createLLVMIntrinsicCallOp(rewriter, loc, "llvm.amdgcn.perm",
                                          {i32_ty}, {peer1, t, sel1})
              .getResult(0);

      int regIdxAdd =
          plan.cvt.apply({{kReg, j}, {kLane, 0}, {kWarp, 0}})[0].second;
      Value innerOff =
          regIdxAdd ? b.add(outerOffset, b.i32_val(regIdxAdd)) : outerOffset;
      Value ptr = b.gep(smemPtrTy, i8_ty, smemObj.getBase(), innerOff,
                        LLVM::GEPNoWrapFlags::inbounds);
      b.store(packed, ptr, /*alignment=*/4);
    }
  }
}

class HcuPackedI8LocalStoreOpConversion
    : public ConvertOpToLLVMPattern<triton::gpu::LocalStoreOp> {
public:
  HcuPackedI8LocalStoreOpConversion(const LLVMTypeConverter &converter,
                                    const HCU::TargetInfo &targetInfo,
                                    PatternBenefit benefit = 2)
      : ConvertOpToLLVMPattern<triton::gpu::LocalStoreOp>(converter, benefit),
        targetInfo(targetInfo) {}
  using OpAdaptor = typename triton::gpu::LocalStoreOp::Adaptor;

  LogicalResult
  matchAndRewrite(triton::gpu::LocalStoreOp op, OpAdaptor adaptor,
                  ConversionPatternRewriter &rewriter) const override {
    auto loc = op.getLoc();
    auto *ctx = op.getContext();
    auto regTy = cast<RankedTensorType>(op.getSrc().getType());
    auto memDescTy = cast<MemDescType>(op.getDst().getType());
    const auto *typeConverter = getTypeConverter();
    Type llvmElemTy = typeConverter->convertType(memDescTy.getElementType());
    if (!llvmElemTy || !llvmElemTy.isInteger(8))
      return failure();
    if (!hasProvenSharedBaseAlignment(op.getDst(), /*requiredAlign=*/4))
      return failure();

    // Validate all static legality, encoding, and profitability preconditions
    // before querying getMaskSpanOffsets() or extracting the shared memory
    // object from IR.
    auto plan = planPackedI8LocalStore(ctx, regTy, memDescTy,
                                       /*isZeroOffset=*/false, targetInfo);
    if (!plan)
      return failure();

    auto smemObj = LLVM::getSharedMemoryObjectFromStruct(loc, adaptor.getDst(),
                                                         llvmElemTy, rewriter);
    auto inVals = unpackLLElements(loc, adaptor.getSrc(), rewriter);
    emitPackedI8LocalStore(loc, ctx, *plan, inVals, llvmElemTy, memDescTy,
                           smemObj, rewriter, targetInfo);
    rewriter.eraseOp(op);
    return success();
  }

private:
  const HCU::TargetInfo &targetInfo;
};

class HcuPackedI8LocalAllocOpConversion
    : public ConvertOpToLLVMPattern<triton::gpu::LocalAllocOp> {
public:
  HcuPackedI8LocalAllocOpConversion(const LLVMTypeConverter &converter,
                                    const HCU::TargetInfo &targetInfo,
                                    PatternBenefit benefit = 2)
      : ConvertOpToLLVMPattern<triton::gpu::LocalAllocOp>(converter, benefit),
        targetInfo(targetInfo) {}
  using OpAdaptor = typename triton::gpu::LocalAllocOp::Adaptor;

  LogicalResult
  matchAndRewrite(triton::gpu::LocalAllocOp op, OpAdaptor adaptor,
                  ConversionPatternRewriter &rewriter) const override {
    if (!op.isSharedMemoryAlloc() || !op.getSrc())
      return failure();

    auto loc = op.getLoc();
    auto *ctx = op.getContext();
    auto regTy = cast<RankedTensorType>(op.getSrc().getType());
    auto memDescTy = cast<MemDescType>(op.getType());
    const auto *typeConverter = getTypeConverter();
    Type llvmElemTy = typeConverter->convertType(memDescTy.getElementType());
    if (!llvmElemTy || !llvmElemTy.isInteger(8))
      return failure();
    if (!hasProvenSharedBaseAlignment(op.getResult(), /*requiredAlign=*/4))
      return failure();

    // LocalAlloc always allocates at offset 0 (maskSpanAffineOffset == 0).
    auto plan = planPackedI8LocalStore(ctx, regTy, memDescTy,
                                       /*isZeroOffset=*/true, targetInfo);
    if (!plan)
      return failure();

    Value smemBase =
        LLVM::getSharedMemoryBase(loc, rewriter, targetInfo, op.getOperation());
    auto smemObj = SharedMemoryObject(smemBase, llvmElemTy, memDescTy.getRank(),
                                      loc, rewriter);
    auto inVals = unpackLLElements(loc, adaptor.getSrc(), rewriter);
    emitPackedI8LocalStore(loc, ctx, *plan, inVals, llvmElemTy, memDescTy,
                           smemObj, rewriter, targetInfo);
    Value retVal = getStructFromSharedMemoryObject(loc, smemObj, rewriter);
    rewriter.replaceOp(op, retVal);
    return success();
  }

private:
  const HCU::TargetInfo &targetInfo;
};

} // namespace

void mlir::triton::HCU::populateMemoryOpToLLVMPatterns(
    LLVMTypeConverter &typeConverter, RewritePatternSet &patterns,
    const TargetInfo &targetInfo, PatternBenefit benefit) {
  PatternBenefit transBenefit = PatternBenefit(benefit.getBenefit() + 1);
  PatternBenefit barrierBenefit = PatternBenefit(benefit.getBenefit() + 1);

  patterns.add<TransLocalLoadOpConversion, HcuMatrixTransLocalLoadOpConversion,
               HcuPackedI8LocalStoreOpConversion,
               HcuPackedI8LocalAllocOpConversion>(typeConverter, targetInfo,
                                                  transBenefit);
  patterns.add<LocalLoadDsReadM32x16OpConversion>(
      typeConverter, targetInfo, PatternBenefit(benefit.getBenefit() + 2));
  patterns.add<LocalLoadPackedTransposedOpConversion>(typeConverter, targetInfo,
                                                      benefit);
  patterns.add<LocalBarrierOpConversion, MemoryCounterWaitOpConversion>(
      typeConverter, targetInfo, barrierBenefit);
}
