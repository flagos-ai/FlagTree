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
#include "llvm/ADT/DenseSet.h"
using ::mlir::triton::gpu::MemDescType;

namespace {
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
    unsigned bitWidth = llvmElemTy.getIntOrFloatBitWidth();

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
    LinearLayout cvtDstLL = LinearLayout::empty();
    if (paddedEnc) {
      const auto &sharedLL = paddedEnc.getLinearComponent();
      cvtDstLL = triton::gpu::toLinearLayout(dstTy).invertAndCompose(sharedLL);
      if (paddedEnc.getMinInterval() < ldsParams->tileSize)
        return failure();
    } else {
      auto sharedLL = triton::gpu::toLinearLayout(srcTy);
      cvtDstLL = triton::gpu::toLinearLayout(dstTy).invertAndCompose(sharedLL);
    }
    auto kBlock = StringAttr::get(ctx, "block");
    auto maybeSublayout = cvtDstLL.quotient({kBlock});
    if (!maybeSublayout) {
      return failure();
    }
    cvtDstLL = maybeSublayout.value();
    auto smemObj = LLVM::getSharedMemoryObjectFromStruct(loc, adaptor.getSrc(),
                                                         llvmElemTy, rewriter);
    auto smemBase = smemObj.getBase();
    auto affineOffset = smemObj.getShmemOffset(loc, rewriter, srcTy);
    auto maskSpanAffineOffset = smemObj.getMaskSpanOffsets(srcTy);
    auto calcPaddedOffset = [&](Value smemOffset) {
      TritonLLVMOpBuilder b(loc, rewriter);
      if (paddedEnc) {
        // Apply the offset needed for padding.
        Value padOffset = emitPadding(loc, rewriter, paddedEnc, bitWidth,
                                      smemOffset, /*offsetInBytes=*/true);
        smemOffset = b.add(smemOffset, padOffset);
      }
      return smemOffset;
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

    // fullTile.invert() is a map from kOffset, kAddr into kReg, kLane, kWarp
    // addrToOffset gives us a map from kAddr into kOffset, which is the map of
    // the addresses each lane should hold
    auto addrToOffset = fullTile.invert().compose(reps);
    // sanity check
    assert(addrToOffset.getInDimSizeLog2(kAddr) >= 3 &&
           addrToOffset.getInDimSizeLog2(kAddr) <= 6);

    LinearLayout addrLayout =
        LinearLayout({{kLane, addrToOffset.getBases().lookup(kAddr)},
                      {kWarp, reps.getBases().lookup(kWarp)}},
                     {{kOffset, reps.getOutDimSize(kOffset)}}, false);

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

    auto lowerInst = [&](RewriterBase &rewriter, Location loc, Value vecAddr,
                         int idx, VectorType vTy) -> SmallVector<Value> {
      assert(bitWidth == 16 || bitWidth == 8);
      Value dsReadTr;
      // tr16 instructions return vectors of bf16/f16 while "tr8" instructions
      // return vectors of i32. Generate the corresponding i32 vector
      auto numElemsI32 = (vTy.getNumElements() * bitWidth / 32);
      auto vTyI32 = VectorType::get(numElemsI32, i32_ty);
      switch (targetInfo.getISAFamily()) {
      case HCU::ISAFamily::GFX1250: {
        if (bitWidth == 16) {
          dsReadTr = LLVM::createLLVMIntrinsicCallOp(
                         rewriter, loc, "llvm.amdgcn.ds.load.tr16.b128", {vTy},
                         {vecAddr})
                         .getResult(0);
        } else
          dsReadTr = LLVM::createLLVMIntrinsicCallOp(
                         rewriter, loc, "llvm.amdgcn.ds.load.tr8.b64", {vTyI32},
                         {vecAddr})
                         .getResult(0);
        break;
      }
      case HCU::ISAFamily::CDNA4: {
        if (bitWidth == 16) {
          dsReadTr =
              ROCDL::ds_read_tr16_b64::create(rewriter, loc, vTy, vecAddr);
        } else {
          dsReadTr =
              ROCDL::ds_read_tr8_b64::create(rewriter, loc, vTyI32, vecAddr);
        }
        break;
      }
      default:
        return {};
      }
      // GFX1250 is currently using LLVM intrinsics so it cannot cast it to
      // AliasAnalysisOpInterface
      if (targetInfo.getISAFamily() != HCU::ISAFamily::GFX1250)
        HCU::addLocalLoadNoAliasScope(
            op, cast<LLVM::AliasAnalysisOpInterface>(dsReadTr.getDefiningOp()));
      Value vecVal = b.bitcast(dsReadTr, vTy);
      SmallVector<Value> loadedVals;
      for (int v = 0; v < vTy.getNumElements(); v++) {
        loadedVals.push_back(
            b.extract_element(llvmElemTy, vecVal, b.i32_val(v)));
      }

      return loadedVals;
    };

    // Elements per op
    auto elemsPerInstr = fullTile.getInDimSize(kReg);
    auto elemsPerVec = ldsParams.instBitWidth / bitWidth;
    auto vecTy = vec_ty(llvmElemTy, elemsPerVec);
    for (int i = 0; i < cvt.getInDimSize(kReg); i += nAdditive) {
      auto regIdx = reps.apply({{kReg, i}, {kLane, 0}, {kWarp, 0}})[0].second;
      auto regIdxI8 = regIdx * (bitWidth / 8);
      Value offset = b.xor_(regBase, b.i32_val(regIdxI8));
      for (int i2 = 0; i2 < nAdditive; i2 += elemsPerInstr) {
        // all these constants will go as immediate values to ds_read_tr
        auto regIdxAdd =
            reps.apply({{kReg, i2}, {kLane, 0}, {kWarp, 0}})[0].second;
        auto regIdxAddI8 = regIdxAdd * (bitWidth / 8);
        Value innerOffset = b.add(offset, b.i32_val(regIdxAddI8));
        auto vecAddr =
            b.gep(smemPtrTy, i8_ty, smemBase, calcPaddedOffset(innerOffset),
                  LLVM::GEPNoWrapFlags::inbounds);
        llvm::append_range(vals,
                           lowerInst(rewriter, loc, vecAddr, i + i2, vecTy));
      }
    }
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

// The pipeline carries a whole tile through CFG block arguments after
// SCF-to-CF. Check every incoming descriptor, including the loop backedge
// and the zero-trip edge into the drain. Do not infer provenance from the
// first predecessor alone.
static triton::gpu::LocalAllocOp getMatrixReadAllocation(Value tile) {
  using namespace triton::gpu;
  if (auto alloc = tile.getDefiningOp<LocalAllocOp>())
    return alloc;

  auto ty = cast<MemDescType>(tile.getType());
  // MemDescIndexOpConversion advances the descriptor base by the physical
  // per-CTA stride. For unpadded FP8 this is also the stride in bytes.
  // An arbitrary slot index therefore preserves 16-byte alignment.
  auto shape = getAllocationShapePerCTA(ty.getEncoding(), ty.getShape());
  if (shape.size() != 2 || (shape[0] * shape[1]) % 16 ||
      getNumCTAs(ty.getEncoding()) != 1)
    return {};

  SmallVector<Value> pending{tile};
  llvm::SmallDenseSet<Value, 8> visited;
  LocalAllocOp root;
  while (!pending.empty()) {
    Value value = pending.pop_back_val();
    if (!visited.insert(value).second)
      continue;
    if (auto arg = dyn_cast<BlockArgument>(value)) {
      Block *block = arg.getOwner();
      if (block->isEntryBlock() || block->hasNoPredecessors())
        return {};
      for (auto *pred : block->getPredecessors()) {
        auto br = dyn_cast<BranchOpInterface>(pred->getTerminator());
        if (!br)
          return {};
        for (auto [i, dest] : llvm::enumerate(br->getSuccessors())) {
          if (dest != block)
            continue;
          auto operands = br.getSuccessorOperands(i);
          unsigned n = arg.getArgNumber();
          if (n >= operands.size() || !operands[n] ||
              operands[n].getType() != ty)
            return {};
          pending.push_back(operands[n]);
        }
      }
      continue;
    }
    auto view = value.getDefiningOp<MemDescIndexOp>();
    if (!view)
      return {};
    auto alloc = view.getSrc().getDefiningOp<LocalAllocOp>();
    if (!alloc || (root && root != alloc))
      return {};
    auto src = view.getSrc().getType();
    if (src.getRank() != 3 || src.getShape()[0] != 2 ||
        src.getShape() != src.getAllocShape() ||
        src.getShape().drop_front() != ty.getShape() ||
        src.getEncoding() != ty.getEncoding() ||
        src.getElementType() != ty.getElementType())
      return {};
    root = alloc;
  }
  return root;
}

// FP8 matrix read, gfx938 wave64. Like the 16-bit path above, match
// the *actual* local_load result, not the shape of a particular GEMM.
// Byte j of lane l comes from byte (l % 16) of the address provided by
// lane 16*(l/16) + 2*(j%8) + j/8. Invert that mapping into the consumer
// layout. An aligned, contiguous group of 16 bytes must exist in LDS.
class LocalLoadDsReadM32x32OpConversion
    : public ConvertOpToLLVMPattern<triton::gpu::LocalLoadOp> {
public:
  LocalLoadDsReadM32x32OpConversion(const LLVMTypeConverter &converter,
                                    const HCU::TargetInfo &targetInfo,
                                    ModuleOp module, PatternBenefit benefit)
      : ConvertOpToLLVMPattern(converter, benefit), targetInfo(targetInfo) {
    // Resolve CFG provenance before dialect conversion rewrites block
    // arguments to LLVM structs and obscures the originating allocation.
    if (targetInfo.getArch() == "gfx938" &&
        module->hasAttr("hcug.fp8_matrix_read"))
      module.walk([&](triton::gpu::LocalLoadOp load) {
        auto ty = load.getSrc().getType();
        if (ty.getRank() == 2 && isa<Float8E4M3FNType>(ty.getElementType()) &&
            isa<triton::gpu::SwizzledSharedEncodingAttr>(ty.getEncoding()))
          if (auto root = getMatrixReadAllocation(load.getSrc()))
            allocations.try_emplace(load.getOperation(), root);
      });
  }

private:
  llvm::DenseMap<Operation *, triton::gpu::LocalAllocOp> allocations;

public:
  LogicalResult
  matchAndRewrite(triton::gpu::LocalLoadOp op, OpAdaptor adaptor,
                  ConversionPatternRewriter &rewriter) const override {
    auto mod = op->getParentOfType<ModuleOp>();
    if (!mod || !mod->hasAttr("hcug.fp8_matrix_read") ||
        targetInfo.getArch() != "gfx938" || targetInfo.getWarpSize() != 64)
      return failure();
    MemDescType src = op.getSrc().getType();
    RankedTensorType dst = op.getType();
    auto enc = dyn_cast_or_null<triton::gpu::DotOperandEncodingAttr>(
        dst.getEncoding());
    if (!enc || enc.getKWidth() != 8 || dst.getRank() != 2 ||
        src.getRank() != 2 || !isa<Float8E4M3FNType>(dst.getElementType()) ||
        !isa<triton::gpu::SwizzledSharedEncodingAttr>(src.getEncoding()) ||
        SharedMemoryObject::getMaskSpanOffsets(src) != 0)
      return failure();
    auto mma = dyn_cast<triton::gpu::AMDMfmaEncodingAttr>(enc.getParent());
    if (!mma || !mma.isHCUMmac() || mma.getInstrShape().size() != 3 ||
        mma.getInstrShape()[0] != 16 || mma.getInstrShape()[1] != 16 ||
        mma.getInstrShape()[2] != 32 || triton::gpu::getNumCTAs(mma) != 1)
      return failure();
    // Use the root solely to prove alignment. The converted descriptor
    // below already includes the dynamic slot offset.
    auto alloc = allocations.lookup(op.getOperation());
    if (!alloc || !alloc.isSharedMemoryAlloc() ||
        alloc.getAlignmentOrDefault() < 16 ||
        alloc.getAlignmentOrDefault() % 16)
      return failure();
    auto off = alloc->getAttrOfType<IntegerAttr>("allocation.offset");
    auto global = mod.lookupSymbol<LLVM::GlobalOp>("global_smem");
    if (!off || off.getInt() % 16 || !global ||
        global.getAlignment().value_or(1) < 16)
      return failure();
    auto ctx = rewriter.getContext();
    auto reg = str_attr("register"), lane = str_attr("lane");
    auto warp = str_attr("warp"), block = str_attr("block");
    auto ll = triton::gpu::toLinearLayout(dst);
    auto shared = triton::gpu::toLinearLayout(src);
    auto map = ll.invertAndCompose(shared).quotient({block});
    if (!map || map->getInDimSize(lane) != 64 || map->getInDimSize(reg) < 16)
      return failure();
    // Each output lane's low four bits must index a contiguous 16B
    // segment. Every other basis must preserve its alignment.
    unsigned varying = 0;
    for (auto dim : map->getInDimNames()) {
      for (int i = 0; i < map->getInDimSizeLog2(dim); ++i) {
        int val = map->getBasis(dim, i)[0];
        if ((dim == reg && i < 4) || (dim == lane && i >= 4) || dim == warp)
          varying |= val;
        if (dim == lane && i < 4 ? val != (1 << i) : (val & 15) != 0)
          return failure();
      }
    }
    auto loc = op.getLoc();
    auto b = TritonLLVMOpBuilder(loc, rewriter);
    auto elem = getTypeConverter()->convertType(dst.getElementType());
    auto smem = LLVM::getSharedMemoryObjectFromStruct(loc, adaptor.getSrc(),
                                                      elem, rewriter);
    auto [l, w] = getLaneAndWarpId(rewriter, loc);
    Value logicalLane = b.and_(l, b.i32_val(48));
    Value logicalReg = b.add(b.lshr(b.and_(l, b.i32_val(14)), b.i32_val(1)),
                             b.shl(b.and_(l, b.i32_val(1)), b.i32_val(3)));
    auto base =
        applyLinearLayout(loc, rewriter, *map,
                          {{reg, logicalReg}, {lane, logicalLane}, {warp, w}});
    SmallVector<Value> values;
    for (int r = 0; r < map->getInDimSize(reg); r += 16) {
      auto delta = map->apply({{reg, r}, {lane, 0}, {warp, 0}})[0].second;
      // Fold XOR into the instruction immediate only when addition
      // cannot carry into any varying address bit.
      bool imm = delta >= 0 && delta < 65536 && !(varying & delta);
      Value byteOffset = base[0].second;
      if (!imm)
        byteOffset = b.xor_(byteOffset, b.i32_val(delta));
      Value addr = b.gep(ptr_ty(ctx, 3), i8_ty, smem.getBase(), byteOffset,
                         LLVM::GEPNoWrapFlags::inbounds);
      auto raw = LLVM::createLLVMIntrinsicCallOp(
                     rewriter, loc, "llvm.hcu.ds.read.m32x32.b8",
                     {vec_ty(i32_ty, 4)}, {addr, b.i32_val(imm ? delta : 0)})
                     .getResult(0);
      Value bytes = b.bitcast(raw, vec_ty(elem, 16));
      for (int j = 0; j < 16; ++j)
        values.push_back(b.extract_element(elem, bytes, b.i32_val(j)));
    }
    auto packed = LLVM::LLVMStructType::getLiteral(
        ctx, SmallVector<Type>(values.size(), elem));
    rewriter.replaceOp(
        op, packLLElements(loc, getTypeConverter(), values, rewriter, packed));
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
      TritonLLVMOpBuilder b(loc, rewriter);
      auto bitWidth = llvmElemTy.getIntOrFloatBitWidth();
      if (auto paddedLayout = dyn_cast<triton::gpu::PaddedSharedEncodingAttr>(
              srcTy.getEncoding())) {
        // Apply the offset needed for padding.
        Value padOffset = emitPadding(loc, rewriter, paddedLayout, bitWidth,
                                      smemOffset, /*offsetInBytes=*/true);
        smemOffset = b.add(smemOffset, padOffset);
      }
      return smemOffset;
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

} // namespace

void mlir::triton::HCU::populateMemoryOpToLLVMPatterns(
    LLVMTypeConverter &typeConverter, RewritePatternSet &patterns,
    const TargetInfo &targetInfo, ModuleOp module, PatternBenefit benefit) {
  PatternBenefit transBenefit = PatternBenefit(benefit.getBenefit() + 1);
  PatternBenefit barrierBenefit = PatternBenefit(benefit.getBenefit() + 1);

  patterns.add<TransLocalLoadOpConversion>(typeConverter, targetInfo,
                                           transBenefit);
  patterns.add<LocalLoadDsReadM32x32OpConversion>(
      typeConverter, targetInfo, module,
      PatternBenefit(benefit.getBenefit() + 2));
  patterns.add<LocalLoadDsReadM32x16OpConversion>(
      typeConverter, targetInfo, PatternBenefit(benefit.getBenefit() + 2));
  patterns.add<LocalLoadPackedTransposedOpConversion>(typeConverter, targetInfo,
                                                      benefit);
  patterns.add<LocalBarrierOpConversion, MemoryCounterWaitOpConversion>(
      typeConverter, targetInfo, barrierBenefit);
}
