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

#include "TritonPPUGPUToLLVM/AIUUtility.h"
#include "TritonPPUGPUToLLVM/TIXAsmFormat.h"
#include "Utility.h"
#include "mlir/IR/Matchers.h"
#include "mlir/Support/LLVM.h"
#include <functional>
#include <memory>

using namespace mlir;

using ValueTable = std::map<std::array<int, 3>, Value>;
using ::mlir::LLVM::delinearize;
using ::mlir::triton::gpu::DotOperandEncodingAttr;
using ::mlir::triton::gpu::getShapePerCTA;
using ::mlir::triton::gpu::MemDescType;
using ::mlir::triton::gpu::PPUAIUSharedEncodingAttr;

namespace SharedToDotOperandPPUAIUV1 {

std::tuple<Value, Value, Value, Value>
loadX4(ConversionPatternRewriter &rewriter, Location loc, Value smemBase,
       Value start_coord_y, Value start_coord_x, Value cube_h, Value cube_w,
       Value cube_n, Value channel_offset, Type matTy, bool needTrans) {
  auto b = TritonLLVMOpBuilder(loc, rewriter);
  // The struct should have exactly the same element types.
  auto resTy = cast<LLVM::LLVMStructType>(matTy);
  Type elemTy = cast<LLVM::LLVMStructType>(matTy).getBody()[0];

  int elemBits;
  if (auto gepOp = smemBase.getDefiningOp<LLVM::GEPOp>()) {
    Type elemType = gepOp.getElemType();
    elemBits = elemType.getIntOrFloatBitWidth();
  }

  // For some reasons, LLVM backend inserts unnecessary (?) integer
  // instructions to pack & unpack b.sub-word integers. A workaround is to
  // store the results of ldmatrix in i32
  if (auto vecElemTy = dyn_cast<VectorType>(elemTy)) {
    Type elemElemTy = vecElemTy.getElementType();
    MLIRContext *ctx = elemElemTy.getContext();
    if (auto intTy = dyn_cast<IntegerType>(elemElemTy)) {
      if (intTy.getWidth() <= 16) {
        elemTy = rewriter.getI32Type();
        resTy =
            LLVM::LLVMStructType::getLiteral(ctx, SmallVector<Type>(4, elemTy));
      }
    }
  }

  mlir::triton::ppu::TIXBuilder builder;
  // ldmatrix.m8n8.x4 returns 4x2xfp16(that is 4xb32) elements for a
  // thread.
  auto resArgs = builder.newListOperand(4, "=r");
  auto sbase = builder.newAddrOperand(smemBase, "r");
  auto Args = builder.newListOperand();
  Args->listAppend(builder.newOperand(start_coord_y, "r"));
  Args->listAppend(builder.newOperand(start_coord_x, "r"));
  Args->listAppend(builder.newOperand(cube_h, "r"));
  Args->listAppend(builder.newOperand(cube_w, "r"));
  Args->listAppend(builder.newOperand(cube_n, "r"));
  Args->listAppend(builder.newOperand(channel_offset, "r"));

  std::string ldstring;
  if (!needTrans) {
    ldstring = "ppu.ldmatrix.sync.aligned.m8n8.x4.swzl";
  } else {
    ldstring = "ppu.ldmatrix.sync.aligned.m16n16.x1.swzl.trans";
  }

  auto ldmatrix = builder.create(ldstring)->o("shared.b16");

  // compiler will lowering correctly.
  if (elemBits == 32 && needTrans)
    ldmatrix = builder.create("ppu.ldmatrix.swzl.sync.aligned.m8n16.x1.trans")
                   ->o("shared.b32");

  ldmatrix(resArgs, sbase, Args);

  // The result type is 4xi32, each i32 is composed of 2xf16
  // elements (adjacent two columns in a row) or a single f32 element.
  Value resV4 = builder.launch(rewriter, loc, resTy);
  return {b.extract_val(elemTy, resV4, 0), b.extract_val(elemTy, resV4, 1),
          b.extract_val(elemTy, resV4, 2), b.extract_val(elemTy, resV4, 3)};
}

Type getSharedMemTy(Type argType) {
  MLIRContext *ctx = argType.getContext();
  if (argType.isF16())
    return type::f16Ty(ctx);
  else if (argType.isBF16())
    return type::bf16Ty(ctx);
  else if (argType.isF32())
    return type::f32Ty(ctx);
  else if (argType.getIntOrFloatBitWidth() == 8)
    return type::i8Ty(ctx);
  else
    llvm::report_fatal_error("mma16816 data type not supported");
}

Value composeValuesToDotOperandLayoutStruct(
    const ValueTable &vals, int batch, int n0, int n1,
    const LLVMTypeConverter *typeConverter, Location loc,
    ConversionPatternRewriter &rewriter) {
  std::vector<Value> elems;
  for (int b = 0; b < batch; ++b)
    for (int m = 0; m < n0; ++m)
      for (int k = 0; k < n1; ++k) {
        elems.push_back(vals.at({b, 2 * m, 2 * k}));
        elems.push_back(vals.at({b, 2 * m, 2 * k + 1}));
        elems.push_back(vals.at({b, 2 * m + 1, 2 * k}));
        elems.push_back(vals.at({b, 2 * m + 1, 2 * k + 1}));
      }
  assert(!elems.empty());

  Type elemTy = elems[0].getType();
  MLIRContext *ctx = elemTy.getContext();
  Type structTy = LLVM::LLVMStructType::getLiteral(
      ctx, SmallVector<Type>(elems.size(), elemTy));
  auto result = packLLElements(loc, typeConverter, elems, rewriter, structTy);
  return result;
}

std::function<void(int, int, int)> getLoadMatrixFn(
    MemDescType descTy, const SharedMemoryObject &smemObj,
    PPUMmaEncodingAttr mmaLayout, int warpsPerTile, uint32_t kOrder, int kWidth,
    SmallVector<int> instrShape, SmallVector<int> matShape,
    SmallVector<Value> multiDimWarpId, Value lane, ValueTable &vals, bool isA,
    const LLVMTypeConverter *typeConverter, ConversionPatternRewriter &rewriter,
    Location loc, Value sliceKOffset, ArrayRef<unsigned> aiuLoad) {
  auto shapePerCTA = getShapePerCTA(descTy);
  Type eltTy = descTy.getElementType();
  // We assumes that the input operand of Dot should be from shared layout.
  // TODO(Superjomn) Consider other layouts if needed later.
  auto sharedLayout =
      mlir::cast<PPUAIUSharedEncodingAttr>(descTy.getEncoding());
  const int elemBytes = descTy.getElementTypeBitWidth() / 8;
  auto order = sharedLayout.getOrder();

  // [FLAGTREE-PPU-AIU-SUBSLICE] A `memdesc_subslice` of an AIU tile shifts the
  // *logical* origin of the tile; the physical placement is a 2D cube tiling
  // (cubeC x cubeW), so the shift must enter the cube coordinate math below
  // (`tileCOff` / `tileWOff`) and must NOT be added as a linear byte offset.
  // `smemObj` here is the rank-3 expansion, hence indexing by the expanded
  // `order`.  With all-zero offsets (every kernel that does not slice) both
  // values are constant zero and the generated IR is unchanged.
  auto smemOffsetsForSlice = smemObj.getOffsets();
  Value sliceOffC =
      smemOffsetsForSlice.size() == 3 ? smemOffsetsForSlice[order[0]] : Value();
  Value sliceOffW =
      smemOffsetsForSlice.size() == 3 ? smemOffsetsForSlice[order[1]] : Value();

  int nPerWarp =
      std::max<int>(shapePerCTA[2] / mmaLayout.getWarpsPerCTA()[2], 16);

  // (a, b) is the coordinate.
  auto load = [=, &rewriter, &vals](int batch, int a, int b) {
    auto builder = TritonLLVMOpBuilder(loc, rewriter);
    unsigned warpM = mmaLayout.getWarpsPerCTA()[1];
    unsigned warpN = mmaLayout.getWarpsPerCTA()[2];
    Type smemTy = getSharedMemTy(eltTy);
    unsigned shapePerWarpM = 16;
    unsigned shapePerWarpN = 16;
    Value warpIdx = builder.udiv(lane, builder.i32_val(32));
    Value warpIdxM = multiDimWarpId[1];
    Value warpIdxN = multiDimWarpId[2];
    Value warpMOff = builder.mul(warpIdxM, builder.i32_val(shapePerWarpM));
    Value warpNOff = builder.mul(warpIdxN, builder.i32_val(shapePerWarpN));
    Value warpOff = warpMOff;
    if (!isA)
      warpOff = warpNOff;

    unsigned cubeC = aiuLoad[0];
    unsigned cubeW = aiuLoad[1];
    unsigned aiuWarpCopyC = aiuLoad[2];
    unsigned aiuWarpCopyW = aiuLoad[3];

    unsigned cubeElems = cubeC * cubeW;
    unsigned cubeElemsPerCopy = cubeElems * aiuWarpCopyC * aiuWarpCopyW;
    unsigned cubeCElemsPerCopy = cubeC * aiuWarpCopyC;
    unsigned replicaMN = a >> 1;
    unsigned replicaK = b >> 1;
    unsigned replicaMNElements = shapePerWarpM * warpsPerTile;
    assert(elemBytes > 0 && "elemBytes must be greater than 0");
    unsigned replicaKElements = 32 / elemBytes;
    unsigned replicaMNOff = replicaMNElements * replicaMN;
    unsigned replicaKOff = replicaKElements * replicaK;

    Value start_coord_y = builder.i32_val(0);
    Value start_coord_x;
    Value cube_h = builder.i32_val(1);
    Value cube_w = builder.i32_val(cubeW);
    Value cube_n = builder.i32_val(1);
    Value channel_offset;
    Value smemBase;
    Value smemStride =
        mlir::LLVM::PPU::getStrides(smemObj, descTy, loc, rewriter)[order[1]];

    auto needTrans = kOrder != order[0];
    if (elemBytes == 1) {
      assert(!needTrans && "needTrans should be false for fp8/int8 aiu");
    }
    bool hasSliceOffset = false;
    for (Value off : smemObj.getOffsets()) {
      if (!mlir::matchPattern(off, mlir::m_Zero())) {
        hasSliceOffset = true;
        break;
      }
    }
    if (!needTrans) {
      // w/x offset of the origin aiu load tile
      Value tileWOff = builder.add(builder.i32_val(replicaMNOff), warpOff);
      if (hasSliceOffset && sliceOffW)
        tileWOff = builder.add(tileWOff, sliceOffW);
      // operandA has no aiu instruciton copy split in W/X, only warpM split
      // aiuWarpCopyIdxW is the orginal tile split
      Value aiuWarpCopyIdxW = builder.udiv(tileWOff, cube_w);
      // W/X offset inside of cube
      start_coord_x = builder.urem(tileWOff, cube_w);
      // channel first iterated
      Value shMemOffsetAIUWarpW = builder.mul(
          aiuWarpCopyIdxW, builder.i32_val(cubeElems * aiuWarpCopyC));

      // c/z offset of the origin aiu load tile
      // operandA may have slice split in K
      Value tileCOff = builder.add(sliceKOffset, builder.i32_val(replicaKOff));
      if (hasSliceOffset && sliceOffC)
        tileCOff = builder.add(tileCOff, sliceOffC);
      // the instruction copy index for channel
      Value copyIdx =
          builder.udiv(tileCOff, builder.i32_val(cubeCElemsPerCopy));
      // channel elements inside of copy
      Value channelElemsInnerCopy =
          builder.urem(tileCOff, builder.i32_val(cubeCElemsPerCopy));
      // aiu copy WarpN index inside of an instruction copy
      Value aiuWarpCopyIdxC =
          builder.udiv(channelElemsInnerCopy, builder.i32_val(cubeC));
      // channel offset inside of a cube
      channel_offset = builder.mul(
          builder.urem(channelElemsInnerCopy, builder.i32_val(cubeC)),
          builder.i32_val(elemBytes));
      Value shMemOffsetCopy =
          builder.mul(copyIdx, builder.i32_val(cubeElemsPerCopy));
      Value shMemOffsetAIUWarpC =
          builder.mul(aiuWarpCopyIdxC, builder.i32_val(cubeElems));
      Value shMemOffset =
          builder.add(shMemOffsetCopy,
                      builder.add(shMemOffsetAIUWarpW, shMemOffsetAIUWarpC));
      // For a non-zero memdesc_subslice, getBaseBeforeSlice would subtract the
      // linear slice offset already accounted for in tileCOff/tileWOff.
      smemBase = hasSliceOffset
                     ? smemObj.getBase()
                     : smemObj.getBaseBeforeSlice(order[0], loc, rewriter);
      smemBase = builder.gep(smemObj.getBase().getType(),
                             smemObj.getBaseElemType(), smemBase, shMemOffset);

    } else {
      // operandB may have slice split in W/X.  In this (transposed) orientation
      // the reduction axis lives in the *W* cube coordinate, so the logical
      // slice offset that must ride along with `sliceKOffset`/`replicaKOff` is
      // `sliceOffW` (taken at `order[1]`, the W/row dim), not `sliceOffC`
      // (`order[0]`).
      Value tileWOff = builder.add(sliceKOffset, builder.i32_val(replicaKOff));
      if (hasSliceOffset && sliceOffW)
        tileWOff = builder.add(tileWOff, sliceOffW);
      Value aiuWarpCopyIdxW = builder.udiv(tileWOff, cube_w);
      // Value numCubeWIdx = builder.udiv(x_off, cube_w);
      //  W/X offset inside of cube
      start_coord_x = builder.urem(tileWOff, cube_w);
      // Value cubeOuterWOff = builder.mul(numCubeWIdx, cube_w);
      Value shMemOffsetAIUWarpW = builder.mul(
          aiuWarpCopyIdxW, builder.i32_val(cubeElems * aiuWarpCopyC));
      Value tileCOff = builder.add(builder.i32_val(replicaMNOff), warpOff);
      if (hasSliceOffset && sliceOffC)
        tileCOff = builder.add(tileCOff, sliceOffC);
      // Value copyIdx = builder.udiv(tileCOff, builder.i32_val(cubeC));
      Value copyIdx =
          builder.udiv(tileCOff, builder.i32_val(cubeCElemsPerCopy));
      Value channelElemsInnerCopy =
          builder.urem(tileCOff, builder.i32_val(cubeCElemsPerCopy));
      Value aiuWarpCopyIdxC =
          builder.udiv(channelElemsInnerCopy, builder.i32_val(cubeC));
      // channel_offset = builder.mul(builder.urem(tileCOff,
      // builder.i32_val(cubeC)), builder.i32_val(elemBytes));
      channel_offset = builder.mul(
          builder.urem(channelElemsInnerCopy, builder.i32_val(cubeC)),
          builder.i32_val(elemBytes));
      Value sliceElemsOffset = builder.sub(
          builder.i32_val(0), builder.mul(sliceKOffset, smemStride));
      Value shMemOffsetCopy =
          builder.mul(copyIdx, builder.i32_val(cubeElemsPerCopy));
      Value shMemOffsetAIUWarpC =
          builder.mul(aiuWarpCopyIdxC, builder.i32_val(cubeElems));
      Value shMemOffset =
          builder.add(shMemOffsetCopy,
                      builder.add(shMemOffsetAIUWarpW, shMemOffsetAIUWarpC));
      shMemOffset = builder.add(shMemOffset, sliceElemsOffset);
      smemBase =
          builder.gep(smemObj.getBase().getType(), smemObj.getBaseElemType(),
                      smemObj.getBase(), shMemOffset);
    }

    auto matTy = LLVM::LLVMStructType::getLiteral(eltTy.getContext(),
                                                  SmallVector<Type>(4, i32_ty));

    // actually load from shared memory
    auto [ha0, ha1, ha2, ha3] =
        loadX4(rewriter, loc, smemBase, start_coord_y, start_coord_x, cube_h,
               cube_w, cube_n, channel_offset, matTy, needTrans);

    vals[{batch, a, b}] = ha0;
    vals[{batch, a, b + 1}] = ha1;
    vals[{batch, a + 1, b}] = ha2;
    vals[{batch, a + 1, b + 1}] = ha3;
  };

  return load;
}

Value loadArg(ConversionPatternRewriter &rewriter, Location loc,
              MemDescType descTy, DotOperandEncodingAttr encoding,
              const SharedMemoryObject &smemObj,
              const LLVMTypeConverter *typeConverter, Value thread, bool isA,
              Value sliceKOffset, ArrayRef<unsigned> aiuLoad) {
  auto shapePerCTA = getShapePerCTA(descTy);
  int bitwidth = descTy.getElementTypeBitWidth();
  auto mmaLayout = mlir::cast<PPUMmaEncodingAttr>(encoding.getParent());
  auto builder = TritonLLVMOpBuilder(loc, rewriter);

  ValueTable vals;
  int mmaInstrM = 16, mmaInstrN = 16, mmaInstrK = 4 * 64 / bitwidth;
  int matShapeM = 8, matShapeN = 8, matShapeK = 2 * 64 / bitwidth;

  int kWidth = encoding.getKWidth();
  auto numRep = mmaLayout.getRepForOperand(shapePerCTA, bitwidth, kWidth,
                                           encoding.getOpIdx());

  auto rank = shapePerCTA.size();
  auto warpsPerCTA = mmaLayout.getWarpsPerCTA();
  //   auto order = mmaLayout.getDefaultOrder();
  auto order = mlir::triton::gpu::getMatrixOrder(rank, /*rowMajor*/ true);

  Value warp = builder.udiv(thread, builder.i32_val(32));
  warp = LLVM::PPU::toUniformB32(loc, rewriter, warp);
  Value lane = builder.urem(thread, builder.i32_val(32));

  SmallVector<Value> multiDimWarpId =
      delinearize(rewriter, loc, warp, warpsPerCTA, order);

  Value warpB =
      builder.urem(multiDimWarpId[0], builder.i32_val(shapePerCTA[0]));
  int warpsPerTile;

  Value warpM =
      builder.urem(multiDimWarpId[1], builder.i32_val(shapePerCTA[1] / 16));
  Value warpN =
      builder.urem(multiDimWarpId[2], builder.i32_val(shapePerCTA[2] / 16));
  if (isA)
    warpsPerTile = std::min<int>(warpsPerCTA[1], shapePerCTA[1] / 16);
  else
    warpsPerTile = std::min<int>(warpsPerCTA[2], shapePerCTA[2] / 16);
  std::function<void(int, int, int)> loadFn;
  if (isA)
    loadFn = getLoadMatrixFn(
        descTy, smemObj, mmaLayout, warpsPerTile /*warpsPerTile*/, 2 /*kOrder*/,
        kWidth, {1, mmaInstrM, mmaInstrK} /*instrShape*/,
        {1, matShapeM, matShapeK} /*matShape*/,
        {warpB, warpM, warpN} /*multiDimWarpId*/, lane /*laneId*/,
        vals /*vals*/, isA /*isA*/, typeConverter /* typeConverter */,
        rewriter /*rewriter*/, loc /*loc*/, sliceKOffset, aiuLoad);
  else
    loadFn = getLoadMatrixFn(
        descTy, smemObj, mmaLayout, warpsPerTile /*warpsPerTile*/, 1 /*kOrder*/,
        kWidth, {1, mmaInstrK, mmaInstrN} /*instrShape*/,
        {1, matShapeK, matShapeN} /*matShape*/,
        {warpB, warpM, warpN} /*multiDimWarpId*/, lane /*laneId*/,
        vals /*vals*/, isA /*isA*/, typeConverter /* typeConverter */,
        rewriter /*rewriter*/, loc /*loc*/, sliceKOffset, aiuLoad);

  // Perform loading.
  int numRepBatch = numRep[0];
  int numRepOuter = isA ? numRep[1] : std::max<int>(numRep[2], 1);
  int numRepK = isA ? numRep[2] : numRep[1];
  for (int b = 0; b < numRepBatch; ++b)
    for (int m = 0; m < numRepOuter; ++m)
      for (int k = 0; k < numRepK; ++k)
        loadFn(b, 2 * m, 2 * k);

  // Format the values to LLVM::Struct to passing to mma codegen.
  return composeValuesToDotOperandLayoutStruct(
      vals, numRepBatch, numRepOuter, numRepK, typeConverter, loc, rewriter);
}

// [FLAGTREE-PPU-DOT-INLINE] Lazy per-tile B operand loads.  `loadArg` above
// emits *every* B fragment at once; this exposes the same loader per tile so
// the dot lowering interleaves the reads with the MMAs.
//
// IMPORTANT: `loadArg` requires the **rank-3 expanded** descriptor / encoding /
// smem object (it indexes shapePerCTA[2], warpsPerCTA[2], multiDimWarpId[2]);
// passing the rank-2 forms asserts in SmallVector::operator[].
//
// The four returned i32 are in the producer order of
// `composeValuesToDotOperandLayoutStruct`
//   {(b,2m,2k), (b,2m,2k+1), (b,2m+1,2k), (b,2m+1,2k+1)}
// while the consumer assigns them to
//   {(b,2n,2k), (b,2n+1,2k), (b,2n,2k+1), (b,2n+1,2k+1)}
// i.e. the two middle slots are swapped for B; the caller applies that swap.
struct LazyBTile {
  int repBatch = 0;
  int repOuter = 0;
  int repK = 0;
  std::function<SmallVector<Value>(int b, int m2, int k2)> load;
};

LazyBTile makeLazyBTile(ConversionPatternRewriter &rewriter, Location loc,
                        Value mdValue, triton::gpu::MemDescType descTy,
                        DotOperandEncodingAttr encoding,
                        const SharedMemoryObject &smemObj,
                        const LLVMTypeConverter *typeConverter, Value thread,
                        ArrayRef<unsigned> aiuLoad) {
  // Expand to 3D exactly like convertLayout below.
  auto expandedDescTy = mlir::LLVM::PPU::getExpandedDesc(descTy);
  auto expandedEncoding = cast<DotOperandEncodingAttr>(
      mlir::LLVM::PPU::getExpandedEncoding(encoding));
  auto expandedSmemObj = mlir::LLVM::PPU::getExpandedSharedMemoryObject(
      rewriter, loc, smemObj, descTy.getShape());
  Value sliceKOffset =
      mlir::LLVM::PPU::getSliceKOffset(rewriter, loc, mdValue, /*opIdx=*/1);

  auto shapePerCTA = getShapePerCTA(expandedDescTy);
  int bitwidth = expandedDescTy.getElementTypeBitWidth();
  auto mmaLayout = mlir::cast<mlir::triton::gpu::PPUMmaEncodingAttr>(
      expandedEncoding.getParent());
  auto builder = TritonLLVMOpBuilder(loc, rewriter);

  int mmaInstrN = 16, mmaInstrK = 4 * 64 / bitwidth;
  int matShapeN = 8, matShapeK = 2 * 64 / bitwidth;

  int kWidth = expandedEncoding.getKWidth();
  auto numRep = mmaLayout.getRepForOperand(shapePerCTA, bitwidth, kWidth,
                                           expandedEncoding.getOpIdx());
  auto rank = shapePerCTA.size();
  auto warpsPerCTA = mmaLayout.getWarpsPerCTA();
  auto order = mlir::triton::gpu::getMatrixOrder(rank, /*rowMajor*/ true);

  Value warp = builder.udiv(thread, builder.i32_val(32));
  warp = LLVM::PPU::toUniformB32(loc, rewriter, warp);
  Value lane = builder.urem(thread, builder.i32_val(32));
  SmallVector<Value> multiDimWarpId =
      delinearize(rewriter, loc, warp, warpsPerCTA, order);
  Value warpB =
      builder.urem(multiDimWarpId[0], builder.i32_val(shapePerCTA[0]));
  Value warpM =
      builder.urem(multiDimWarpId[1], builder.i32_val(shapePerCTA[1] / 16));
  Value warpN =
      builder.urem(multiDimWarpId[2], builder.i32_val(shapePerCTA[2] / 16));
  int warpsPerTile = std::min<int>(warpsPerCTA[2], shapePerCTA[2] / 16);

  auto vals = std::make_shared<ValueTable>();
  auto loadFn = getLoadMatrixFn(
      expandedDescTy, expandedSmemObj, mmaLayout, warpsPerTile /*warpsPerTile*/,
      1 /*kOrder*/, kWidth, {1, mmaInstrK, mmaInstrN} /*instrShape*/,
      {1, matShapeK, matShapeN} /*matShape*/,
      {warpB, warpM, warpN} /*multiDimWarpId*/, lane /*laneId*/, *vals /*vals*/,
      /*isA=*/false, typeConverter, rewriter, loc, sliceKOffset, aiuLoad);

  LazyBTile out;
  out.repBatch = numRep[0];
  out.repOuter = std::max<int>(numRep[2], 1);
  out.repK = numRep[1];
  out.load = [loadFn, vals](int b, int m2, int k2) {
    loadFn(b, m2, k2);
    return SmallVector<Value>{(*vals)[{b, m2, k2}], (*vals)[{b, m2, k2 + 1}],
                              (*vals)[{b, m2 + 1, k2}],
                              (*vals)[{b, m2 + 1, k2 + 1}]};
  };
  return out;
}

Value convertLayout(int opIdx, ConversionPatternRewriter &rewriter,
                    Location loc, Value tensor, DotOperandEncodingAttr encoding,
                    const SharedMemoryObject &smemObj,
                    const LLVMTypeConverter *typeConverter, Value thread,
                    ArrayRef<unsigned> aiuLoad) {
  // Expand shared/dotOp to 3D before calling loadArg.
  auto descTy = cast<MemDescType>(tensor.getType());
  auto expandedDescTy = mlir::LLVM::PPU::getExpandedDesc(descTy);
  auto expandedEncoding = cast<DotOperandEncodingAttr>(
      mlir::LLVM::PPU::getExpandedEncoding(encoding));
  auto expandedSmemObj = mlir::LLVM::PPU::getExpandedSharedMemoryObject(
      rewriter, loc, smemObj, descTy.getShape());

  Value sliceKOffset =
      mlir::LLVM::PPU::getSliceKOffset(rewriter, loc, tensor, opIdx);
  if (opIdx == 0) {
    return loadArg(rewriter, loc, expandedDescTy, expandedEncoding,
                   expandedSmemObj, typeConverter, thread, true, sliceKOffset,
                   aiuLoad);
  } else {
    assert(opIdx == 1);
    return loadArg(rewriter, loc, expandedDescTy, expandedEncoding,
                   expandedSmemObj, typeConverter, thread, false, sliceKOffset,
                   aiuLoad);
  }
}
} // namespace SharedToDotOperandPPUAIUV1
