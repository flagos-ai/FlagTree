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

#include "Dialect/TritonPPUGPU/IR/Dialect.h"
#include "TritonPPUGPUToLLVM/TIXAsmFormat.h"
#include "Utility.h"
#include "mlir/Support/LLVM.h"
#include "triton/Conversion/TritonGPUToLLVM/Utility.h"
#include "triton/Dialect/TritonGPU/IR/Attributes.h"
#include "llvm/ADT/STLFunctionalExtras.h"
#include "llvm/ADT/SmallVector.h"

using namespace mlir;
using namespace mlir::triton;

using ::mlir::triton::gpu::DotOperandEncodingAttr;
using ::mlir::triton::gpu::getOrderForDotOperand;
using ::mlir::triton::gpu::PPUMmaEncodingAttr;

// [FLAGTREE-PPU-DOT-INLINE] Defined in SharedToDotOperandPPUAIUV1.cpp.
namespace SharedToDotOperandPPUAIUV1 {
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
                        ArrayRef<unsigned> aiuLoad);
} // namespace SharedToDotOperandPPUAIUV1

namespace {

using ValueTableV2 = std::map<std::array<int, 3>, Value>;

Value loadC(Value tensor, Value llTensor,
            const LLVMTypeConverter *typeConverter, Location loc,
            ConversionPatternRewriter &rewriter) {
  auto b = TritonLLVMOpBuilder(loc, rewriter);
  MLIRContext *ctx = tensor.getContext();
  auto tensorTy = cast<RankedTensorType>(tensor.getType());
  size_t fcSize = triton::gpu::getTotalElemsPerThread(tensor.getType());

  assert(isa<PPUMmaEncodingAttr>(tensorTy.getEncoding()) &&
         "Currently, we only support $c with a mma layout.");
  // Load a normal C tensor with mma layout, that should be a
  // LLVM::struct with fcSize elements.
  auto structTy = cast<LLVM::LLVMStructType>(llTensor.getType());
  assert(structTy.getBody().size() == fcSize &&
         "DotOp's $c operand should pass the same number of values as $d in "
         "mma layout.");

  auto numMmaRets = tensorTy.getElementType().getIntOrFloatBitWidth() / 4;
  assert(numMmaRets == 8 || numMmaRets == 4);
  if (numMmaRets == 8) {
    return llTensor;
  } else if (numMmaRets == 4) {
    auto cPack = SmallVector<Value>();
    auto cElemTy = tensorTy.getElementType();
    int numCPackedElem = 8 / numMmaRets;
    Type cPackTy = vec_ty(cElemTy, numCPackedElem);
    for (int i = 0; i < fcSize; i += numCPackedElem) {
      Value pack = rewriter.create<LLVM::UndefOp>(loc, cPackTy);
      for (int j = 0; j < numCPackedElem; ++j) {
        pack = b.insert_element(cPackTy, pack,
                                b.extract_val(cElemTy, llTensor, i + j),
                                b.i32_val(j));
      }
      cPack.push_back(pack);
    }

    Type structTy = LLVM::LLVMStructType::getLiteral(
        ctx, SmallVector<Type>(cPack.size(), cPackTy));
    Value result =
        packLLElements(loc, typeConverter, cPack, rewriter, structTy);
    return result;
  }

  return llTensor;
}

ValueTableV2 getValuesFromDotOperandLayoutStruct(
    const LLVMTypeConverter *typeConverter, Location loc,
    ConversionPatternRewriter &rewriter, Value value, int batch, int repOuter,
    int repK, RankedTensorType type) {
  auto b = TritonLLVMOpBuilder(loc, rewriter);
  auto elems = unpackLLElements(loc, value, rewriter);
  auto eltTy = typeConverter->convertType(type.getElementType());
  int offset{};
  ValueTableV2 vals;
  auto bitwidth = eltTy.getIntOrFloatBitWidth();
  auto numElemsPerVec = 32 / bitwidth;
  auto vecTy = vec_ty(eltTy, numElemsPerVec);

  auto packVec = [&](std::array<int, 3> dstIdx) {
    Value vec = b.undef(vecTy);
    for (auto i = 0; i < numElemsPerVec; ++i) {
      vec = b.insert_element(vec, b.bitcast(elems[offset + i], eltTy),
                             b.i32_val(i));
    }
    vals[dstIdx] = b.bitcast(vec, i32_ty);
    offset += numElemsPerVec;
  };

  auto dot = cast<DotOperandEncodingAttr>(type.getEncoding());
  auto kWidth = dot.getKWidth();
  auto largeK = bitwidth * kWidth > 32;
  if (largeK) {
    // For layouts with a large K dimension, the original register layout needs
    // to be divided into multiple MMAs, where each MMA has contiguous 32 bits
    // along the K dimension per thread.
    // Using kWidth = 8 and bitwidth = 2 as an example,
    // we split the MMA into 4 sub-MMAs, each with a stride 4 x 32-bit along the
    // K dimension.
    llvm::SmallVector<unsigned> si;
    auto kIters = kWidth / (32 / bitwidth);

    if (dot.getOpIdx() == 0) {
      // Original register layout:
      //
      //   [0, 1, 2, 3, 4, 5, 6, 7], [8, 9, 10, 11, 12, 13, 14, 15]
      //   [16, 17, 18, 19, 20, 21, 22, 23, 23], [24, 25, 26, 27, 28, 29, 30,
      //   31]
      //
      // Each element in the layout is a single bf16.
      //
      // To derive four independent MMA operations, a stride of 4 is applied to
      // the original register layout:
      //
      //  1st MMA: [[0, 1], [2, 3], [16, 17], [18, 19]]
      //  2nd MMA: [[4, 5], [6, 7], [20, 21], [22, 23]]
      //  3rd MMA: [[8, 9], [10, 11], [24, 25], [26, 27]]
      //  4th MMA: [[12, 13], [14, 15], [28, 29], [30, 31]]
      if (kIters <= repK) {
        for (size_t kRep = 0; kRep < kWidth / numElemsPerVec; ++kRep)
          for (size_t tile = 0; tile < 4; ++tile)
            for (size_t e = 0; e < numElemsPerVec; ++e) {
              si.push_back(kRep * numElemsPerVec * 2 + tile / 2 * 2 * kWidth +
                           tile % 2 * numElemsPerVec + e);
            }
      } else {
        // Suppose kWidth=4 and type=fp32, so numElemsPerVec=1.
        // Each tile of the dot operand layout has a size of 16x32.
        // However, if the triton tensor size is 16x16, elements along the k
        // dimension are duplicated. Within each tile, each register
        // contains 2x8 elements arranged as follows:
        //
        //       tile0/0           tile0/1
        //   |<--kWidth=4-->|   |<--kWidth-->|
        //   |<-mmaWidth=2->|
        //   [0,  1,  2,  3]    [0,  1,  2,  3]
        //   [4,  5,  6,  7]    [4,  5,  6,  7]
        //
        // tile0/1 replicates the elements in tile0/0 along the k dimension.
        // For a tensor size of 32x32, the next tile on the m dimension is as
        // follows:
        //
        //       tile1/0              tile1/1
        //   |<--kWidth-->|       |<--kWidth-->|
        //   [8,  9, 10, 11],     [8,  9, 10, 11]
        //   [12, 13, 14, 15],    [12, 13, 14, 15]
        //
        // Within a single tile, we can perform two MMAs, and the
        // resulting register layout for each MMA is as follows:
        //
        //   1st MMA: [0, 4, 1, 5]
        //   2nd MMA: [2, 6, 3, 7]
        //   3rd MMA: [8, 12, 9, 13]
        //   4th MMA: [10, 14, 11, 15]
        //
        // Additionally, we should reorder the elements by moving the duplicated
        // elements to the end.  In the example above, we convert the order from
        // tile0/0, tile0/1, tile1/0, tile1/1 to tile0/0, tile1/0, tile0/1,
        // tile1/1, so that only the first two tiles will be used in the
        // computation.
        size_t elemsPerTile = 2 * 2 * kWidth;
        size_t elemsPerMma = 2 * 2 * numElemsPerVec;
        size_t mmaWidth = kWidth / numElemsPerVec / 2;
        size_t repMma = elemsPerTile / (mmaWidth * elemsPerMma);
        for (size_t rep = 0; rep < repMma; ++rep)
          for (size_t tile = 0; tile < elems.size() / elemsPerTile; ++tile)
            for (size_t mmaKWidth = 0; mmaKWidth < mmaWidth; ++mmaKWidth)
              for (size_t mTile = 0; mTile < 2; ++mTile)
                for (size_t kTile = 0; kTile < 2; ++kTile)
                  for (size_t e = 0; e < numElemsPerVec; ++e) {
                    si.push_back(rep * kWidth + tile * elemsPerTile +
                                 mmaKWidth * 2 * numElemsPerVec +
                                 mTile * kWidth * 2 + kTile * numElemsPerVec +
                                 e);
                  }
      }
    } else {
      // Original register layout:
      //
      //   [0, 1, 2, 3, 4, 5, 6, 7]^T, [8, 9, 10, 11, 12, 13, 14, 15]^T
      //
      // A stride of 4 is applied to derive four independent MMA operations:
      //
      //  1st MMA: [[0, 1], [8, 9]]
      //  2nd MMA: [[2, 3], [10, 11]]
      //  3rd MMA: [[4, 5], [12, 13]]
      //  4th MMA: [[6, 7], [14, 15]]
      if (kIters <= repK) {
        for (size_t kRep = 0; kRep < kWidth / numElemsPerVec; ++kRep)
          for (size_t tile = 0; tile < 4; ++tile)
            for (size_t e = 0; e < numElemsPerVec; ++e) {
              si.push_back(kRep * numElemsPerVec * 2 + tile / 2 * 2 * kWidth +
                           tile % 2 * numElemsPerVec + e);
            }
      } else {
        // Suppose kWidth=4 and type=fp32.
        // Original register layout:
        //
        //       tile0/0        tile0/1
        //   [0, 1, 2, 3]^T, [0, 1, 2, 3]^T
        //
        // Similar to the opIdx=0 situation, we should reorder the elements by
        // moving the duplicated elements to the end.
        size_t elemsPerTile = 2 * kWidth * 2;
        size_t elemsPerMma = 2 * numElemsPerVec * 2;
        size_t mmaWidth = kWidth / numElemsPerVec / 2;
        size_t repMma = elemsPerTile / (mmaWidth * elemsPerMma);
        for (size_t rep = 0; rep < repMma; ++rep)
          for (size_t tile = 0; tile < elems.size() / elemsPerTile; ++tile)
            for (size_t mmaKWidth = 0; mmaKWidth < mmaWidth; ++mmaKWidth)
              for (size_t nTile = 0; nTile < 2; ++nTile)
                for (size_t kTile = 0; kTile < 2; ++kTile)
                  for (size_t e = 0; e < numElemsPerVec; ++e) {
                    si.push_back(rep * kWidth + tile * elemsPerTile +
                                 mmaKWidth * 2 * numElemsPerVec +
                                 nTile * kWidth * 2 + kTile * numElemsPerVec +
                                 e);
                  }
      }
    }

    auto step = si.size();
    SmallVector<Value> perm(step);
    for (auto i = 0; i < elems.size() / step; ++i) {
      for (auto j = 0; j < step; ++j) {
        perm[j] = elems[i * step + si[j]];
      }
      std::copy(perm.begin(), perm.end(), elems.begin() + i * step);
    }
  }

  if (dot.getOpIdx() == 0) {
    for (auto b = 0; b < batch; ++b)
      for (auto m = 0; m < repOuter; ++m)
        for (auto k = 0; k < repK; ++k) {
          packVec({b, 2 * m, 2 * k});
          packVec({b, 2 * m + 1, 2 * k});
          packVec({b, 2 * m, 2 * k + 1});
          packVec({b, 2 * m + 1, 2 * k + 1});
        }
  } else {
    for (auto b = 0; b < batch; ++b)
      for (auto n = 0; n < repOuter; ++n)
        for (auto k = 0; k < repK; ++k) {
          packVec({b, 2 * n, 2 * k});
          packVec({b, 2 * n + 1, 2 * k});
          packVec({b, 2 * n, 2 * k + 1});
          packVec({b, 2 * n + 1, 2 * k + 1});
        }
  }
  return vals;
}

enum class TensorCoreType : uint8_t {
  // floating-point tensor core instr
  FP32_FP16_FP16_FP32 = 0, // default
  FP32_BF16_BF16_FP32,
  FP32_TF32_TF32_FP32,
  FP16_FP16_FP16_FP16,
  FP32_FP8E5M2_FP8E5M2_FP32,
  FP32_FP8E5M2_FP8E4M3FN_FP32,
  FP32_FP8E4M3FN_FP8E5M2_FP32,
  FP32_FP8E4M3FN_FP8E4M3FN_FP32,
  // integer tensor core instr
  INT32_INT1_INT1_INT32, // Not implemented
  INT32_INT4_INT4_INT32, // Not implemented
  INT32_INT8_INT8_INT32, // Not implemented
  //
  NOT_APPLICABLE,
};

Type getMmaRetType(TensorCoreType mmaType, MLIRContext *ctx) {
  Type fp32Ty = type::f32Ty(ctx);
  Type fp16Ty = type::f16Ty(ctx);
  Type i32Ty = type::i32Ty(ctx);
  Type fp32x8Ty =
      LLVM::LLVMStructType::getLiteral(ctx, SmallVector<Type>(8, fp32Ty));
  Type i32x8Ty =
      LLVM::LLVMStructType::getLiteral(ctx, SmallVector<Type>(8, i32Ty));
  Type fp16x2Pack4Ty = LLVM::LLVMStructType::getLiteral(
      ctx, SmallVector<Type>(4, vec_ty(fp16Ty, 2)));
  switch (mmaType) {
  case TensorCoreType::FP32_FP16_FP16_FP32:
    return fp32x8Ty;
  case TensorCoreType::FP32_BF16_BF16_FP32:
    return fp32x8Ty;
  case TensorCoreType::FP32_TF32_TF32_FP32:
    return fp32x8Ty;
  case TensorCoreType::FP16_FP16_FP16_FP16:
    return fp16x2Pack4Ty;
  case TensorCoreType::FP32_FP8E5M2_FP8E5M2_FP32:
  case TensorCoreType::FP32_FP8E5M2_FP8E4M3FN_FP32:
  case TensorCoreType::FP32_FP8E4M3FN_FP8E5M2_FP32:
  case TensorCoreType::FP32_FP8E4M3FN_FP8E4M3FN_FP32:
    return fp32x8Ty;
  case TensorCoreType::INT32_INT8_INT8_INT32:
    return i32x8Ty;
  default:
    llvm::report_fatal_error("Unsupported mma type found");
  }

  return Type{};
}

TensorCoreType getMmaTypeFromTypes(Type aElem, Type bElem, Type dElem,
                                   InputPrecision precision) {
  if (dElem.isF32()) {
    if (aElem.isF16() && bElem.isF16())
      return TensorCoreType::FP32_FP16_FP16_FP32;
    if (aElem.isBF16() && bElem.isBF16())
      return TensorCoreType::FP32_BF16_BF16_FP32;
    if (llvm::isa<Float8E5M2Type>(aElem) && llvm::isa<Float8E5M2Type>(bElem))
      return TensorCoreType::FP32_FP8E5M2_FP8E5M2_FP32;
    if (llvm::isa<Float8E5M2Type>(aElem) && llvm::isa<Float8E4M3FNType>(bElem))
      return TensorCoreType::FP32_FP8E5M2_FP8E4M3FN_FP32;
    if (llvm::isa<Float8E4M3FNType>(aElem) && llvm::isa<Float8E5M2Type>(bElem))
      return TensorCoreType::FP32_FP8E4M3FN_FP8E5M2_FP32;
    if (llvm::isa<Float8E4M3FNType>(aElem) &&
        llvm::isa<Float8E4M3FNType>(bElem))
      return TensorCoreType::FP32_FP8E4M3FN_FP8E4M3FN_FP32;
    if (aElem.isF32() && bElem.isF32() && precision == InputPrecision::TF32)
      return TensorCoreType::FP32_TF32_TF32_FP32;
  } else if (dElem.isInteger(32)) {
    if (aElem.isInteger(8) && bElem.isInteger(8))
      return TensorCoreType::INT32_INT8_INT8_INT32;
  } else if (dElem.isF16()) {
    if (aElem.isF16() && bElem.isF16())
      return TensorCoreType::FP16_FP16_FP16_FP16;
  }
  return TensorCoreType::NOT_APPLICABLE;
}

TensorCoreType getMmaType(triton::DotOp op) {
  return getMmaTypeFromTypes(op.getA().getType().getElementType(),
                             op.getB().getType().getElementType(),
                             op.getD().getType().getElementType(),
                             op.getInputPrecision());
}

inline static const std::map<TensorCoreType, std::string> mmaInstrTix = {
    {TensorCoreType::FP32_FP16_FP16_FP32,
     "ppu.mma.sync.aligned.m16n16k16.row.col.f32.f16.f16.f32"},
    {TensorCoreType::FP32_BF16_BF16_FP32,
     "ppu.mma.sync.aligned.m16n16k16.row.col.f32.bf16.bf16.f32"},
    {TensorCoreType::FP32_TF32_TF32_FP32,
     "ppu.mma.sync.aligned.m16n16k8.row.col.f32.tf32.tf32.f32"},

    {TensorCoreType::INT32_INT1_INT1_INT32,
     "ppu.mma.sync.aligned.m16n16k256.row.col.s32.b1.b1.s32.xor.popc"},
    {TensorCoreType::INT32_INT4_INT4_INT32,
     "ppu.mma.sync.aligned.m16n8k64.row.col.satfinite.s32.s4.s4.s32"},
    {TensorCoreType::INT32_INT8_INT8_INT32,
     "ppu.mma.sync.aligned.m16n16k32.row.col.satfinite.s32.s8.s8.s32"},

    {TensorCoreType::FP16_FP16_FP16_FP16,
     "ppu.mma.sync.aligned.m16n16k16.row.col.f16.f16.f16.f16"},

    {TensorCoreType::FP32_FP8E5M2_FP8E5M2_FP32,
     "ppu.mma.sync.aligned.m16n8k32.row.col.f32.e5m2.e5m2.f32"},
    {TensorCoreType::FP32_FP8E5M2_FP8E4M3FN_FP32,
     "ppu.mma.sync.aligned.m16n8k32.row.col.f32.e5m2.e4m3.f32"},
    {TensorCoreType::FP32_FP8E4M3FN_FP8E5M2_FP32,
     "ppu.mma.sync.aligned.m16n8k32.row.col.f32.e4m3.e5m2.f32"},
    {TensorCoreType::FP32_FP8E4M3FN_FP8E4M3FN_FP32,
     "ppu.mma.sync.aligned.m16n8k32.row.col.f32.e4m3.e4m3.f32"},
};

static void callMmaV1(mlir::triton::ppu::TIXBuilder &builder, int b, int m,
                      int n, int k, mlir::triton::ppu::TIXInstr &mma,
                      unsigned numMmaRets, unsigned colsPerThread,
                      int numCPackedElem, unsigned batchOffset,
                      ValueTableV2 &ha, ValueTableV2 &hb,
                      const SmallVector<Value> &fc, bool isAccF16,
                      bool isIntMMA) {
  auto retArgs =
      builder.newListOperand(numMmaRets, isIntMMA || isAccF16 ? "=r" : "=f");
  auto cArgs = builder.newListOperand();
  for (int i = 0; i < numMmaRets; ++i) {
    cArgs->listAppend(builder.newOperand(
        fc[(m * colsPerThread + 4 * n) / numCPackedElem + i + batchOffset * b],
        std::to_string(i)));
    // reuse the output registers
  }
  auto aArgs = builder.newListOperand({
      {ha[{b, m, k}], "r"},
      {ha[{b, m + 1, k}], "r"},
      {ha[{b, m, k + 1}], "r"},
      {ha[{b, m + 1, k + 1}], "r"},
  });

  auto bArgs = builder.newListOperand({{hb[{b, n, k}], "r"},
                                       {hb[{b, n + 1, k}], "r"},
                                       {hb[{b, n, k + 1}], "r"},
                                       {hb[{b, n + 1, k + 1}], "r"}});
  mma(retArgs, aArgs, bArgs, cArgs);
}

LogicalResult emitPPUMmaV1Loop(
    Operation *op, RankedTensorType aTensorTy, RankedTensorType bTensorTy,
    RankedTensorType dTensorTy, TensorCoreType mmaType, Value loadedA,
    Value loadedC, int repBatch, int repM, int repN, int repK, int windowW,
    ValueTableV2 &hb,
    llvm::function_ref<void(int bb, int k, int n0, int n1, ValueTableV2 &hb)>
        fillBWindow,
    const LLVMTypeConverter *typeConverter,
    ConversionPatternRewriter &rewriter) {
  (void)bTensorTy;
  auto loc = op->getLoc();
  auto tb = TritonLLVMOpBuilder(loc, rewriter);
  MLIRContext *ctx = op->getContext();

  auto ha = getValuesFromDotOperandLayoutStruct(
      typeConverter, loc, rewriter, loadedA, repBatch, repM, repK, aTensorTy);
  auto fc = unpackLLElements(loc, loadedC, rewriter);
  auto numMmaRets = dTensorTy.getElementType().getIntOrFloatBitWidth() / 4;
  int numCPackedElem = 8 / numMmaRets;

  const auto &mmaInstructions = mmaInstrTix;
  auto rank = dTensorTy.getRank();
  auto elemsPerThread = triton::gpu::getElemsPerThread(dTensorTy);
  auto batchOffset =
      elemsPerThread[rank - 2] * elemsPerThread[rank - 1] / numCPackedElem;
  auto callMma = [&](unsigned b, unsigned m, unsigned n, unsigned k) {
    unsigned colsPerThread = repN * 4;
    mlir::triton::ppu::TIXBuilder builder;
    auto &mma = *builder.create(mmaInstructions.at(mmaType));
    bool isIntMMA = dTensorTy.getElementType().isInteger(32);
    bool isAccF16 = dTensorTy.getElementType().isF16();

    callMmaV1(builder, b, m, n, k, mma, numMmaRets, colsPerThread,
              numCPackedElem, batchOffset, ha, hb, fc, isAccF16, isIntMMA);

    Value mmaOut = builder.launch(rewriter, loc, getMmaRetType(mmaType, ctx));

    Type elemTy = cast<LLVM::LLVMStructType>(mmaOut.getType()).getBody()[0];
    for (int i = 0; i < numMmaRets; ++i) {
      fc[(m * colsPerThread + 4 * n) / numCPackedElem + i + batchOffset * b] =
          tb.extract_val(elemTy, mmaOut, i);
    }
  };

  for (int bb = 0; bb < repBatch; ++bb)
    for (int k = 0; k < repK; ++k)
      for (int n0 = 0; n0 < repN; n0 += windowW) {
        const int n1 = std::min(n0 + windowW, repN);
        fillBWindow(bb, k, n0, n1, hb);
        for (int m = 0; m < repM; ++m)
          for (int n = n0; n < n1; ++n)
            callMma(bb, 2 * m, 2 * n, 2 * k);
      }

  Type resElemTy = dTensorTy.getElementType();
  Type structTy = LLVM::LLVMStructType::getLiteral(
      ctx, SmallVector<Type>(fc.size() * numCPackedElem, resElemTy));
  SmallVector<Value> results(fc.size() * numCPackedElem);
  for (int i = 0; i < (int)fc.size(); ++i) {
    for (int j = 0; j < numCPackedElem; ++j) {
      results[i * numCPackedElem + j] =
          numCPackedElem > 1
              ? tb.bitcast(tb.extract_element(fc[i], tb.i32_val(j)), resElemTy)
              : tb.bitcast(fc[i], resElemTy);
    }
  }
  Value res = packLLElements(loc, typeConverter, results, rewriter, structTy);
  rewriter.replaceOp(op, res);
  return success();
}

LogicalResult convertDot(const LLVMTypeConverter *typeConverter,
                         ConversionPatternRewriter &rewriter, Location loc,
                         Value a, Value b, Value c, Value d, Value loadedA,
                         Value loadedB, Value loadedC, DotOp op,
                         DotOpAdaptor adaptor) {
  auto aTensorTy = cast<RankedTensorType>(a.getType());
  auto bTensorTy = cast<RankedTensorType>(b.getType());
  auto dTensorTy = cast<RankedTensorType>(d.getType());

  auto aShapePerCTA = triton::gpu::getShapePerCTA(aTensorTy);
  auto bShapePerCTA = triton::gpu::getShapePerCTA(bTensorTy);
  int bitwidth = aTensorTy.getElementType().getIntOrFloatBitWidth();
  auto dotOpA = cast<DotOperandEncodingAttr>(aTensorTy.getEncoding());
  int kWidth = dotOpA.getKWidth();
  auto repA =
      cast<PPUMmaEncodingAttr>(dotOpA.getParent())
          .getRepForOperand(aShapePerCTA, bitwidth, kWidth, dotOpA.getOpIdx());
  auto dotOpB = cast<DotOperandEncodingAttr>(bTensorTy.getEncoding());
  auto repB =
      cast<PPUMmaEncodingAttr>(dotOpB.getParent())
          .getRepForOperand(bShapePerCTA, bitwidth, kWidth, dotOpB.getOpIdx());

  assert(repA[2] == repB[1]);
  assert(repA[0] == repB[0]);
  int repM = repA[1], repN = repB[2], repK = repA[2], repBatch = repA[0];

  assert(dotOpA.getRepOrder() == getOrderForDotOperand(dotOpA.getOpIdx(),
                                                       aShapePerCTA.size(),
                                                       /*kContig=*/true));
  assert(dotOpB.getRepOrder() == getOrderForDotOperand(dotOpB.getOpIdx(),
                                                       bShapePerCTA.size(),
                                                       /*kContig=*/true));
  auto hb = getValuesFromDotOperandLayoutStruct(
      typeConverter, loc, rewriter, loadedB, repBatch, std::max(repN, 1), repK,
      bTensorTy);
  return emitPPUMmaV1Loop(
      op.getOperation(), aTensorTy, bTensorTy, dTensorTy, getMmaType(op),
      loadedA, loadedC, repBatch, repM, repN, repK, std::max(repN, 1), hb,
      [](int, int, int, int, ValueTableV2 &) {}, typeConverter, rewriter);
}

LogicalResult convertMMA(triton::DotOp op, triton::DotOp::Adaptor adaptor,
                         const LLVMTypeConverter *typeConverter,
                         ConversionPatternRewriter &rewriter) {
  assert(mlir::isa<DotOperandEncodingAttr>(op.getA().getType().getEncoding()) &&
         mlir::isa<DotOperandEncodingAttr>(op.getB().getType().getEncoding()) &&
         "Both $a and %b should be DotOperand layout.");

  Value loadedC =
      loadC(op.getC(), adaptor.getC(), typeConverter, op.getLoc(), rewriter);
  return convertDot(typeConverter, rewriter, op.getLoc(), op.getA(), op.getB(),
                    op.getC(), op.getD(), adaptor.getA(), adaptor.getB(),
                    loadedC, op, adaptor);
}

LogicalResult convertInlineDot(ppu_gpu::InlineDotOp op,
                               ppu_gpu::InlineDotOp::Adaptor adaptor,
                               const LLVMTypeConverter *typeConverter,
                               ConversionPatternRewriter &rewriter) {
  auto loc = op.getLoc();
  auto aTensorTy = cast<RankedTensorType>(op.getA().getType());
  auto bTensorTy = dyn_cast<RankedTensorType>(op.getBType());
  auto dTensorTy = cast<RankedTensorType>(op.getResult().getType());
  auto srcTy = dyn_cast<triton::gpu::MemDescType>(op.getB().getType());
  if (!bTensorTy || !srcTy)
    return failure();

  auto aShapePerCTA = triton::gpu::getShapePerCTA(aTensorTy);
  auto bShapePerCTA = triton::gpu::getShapePerCTA(bTensorTy);
  int bitwidth = aTensorTy.getElementType().getIntOrFloatBitWidth();
  auto dotOpA = cast<DotOperandEncodingAttr>(aTensorTy.getEncoding());
  int kWidth = dotOpA.getKWidth();
  auto repA =
      cast<PPUMmaEncodingAttr>(dotOpA.getParent())
          .getRepForOperand(aShapePerCTA, bitwidth, kWidth, dotOpA.getOpIdx());
  auto dotOpB = cast<DotOperandEncodingAttr>(bTensorTy.getEncoding());
  auto repB =
      cast<PPUMmaEncodingAttr>(dotOpB.getParent())
          .getRepForOperand(bShapePerCTA, bitwidth, kWidth, dotOpB.getOpIdx());
  assert(repA[2] == repB[1]);
  assert(repA[0] == repB[0]);
  int repM = repA[1], repN = repB[2], repK = repA[2], repBatch = repA[0];

  assert(dotOpA.getRepOrder() == getOrderForDotOperand(dotOpA.getOpIdx(),
                                                       aShapePerCTA.size(),
                                                       /*kContig=*/true));
  assert(dotOpB.getRepOrder() == getOrderForDotOperand(dotOpB.getOpIdx(),
                                                       bShapePerCTA.size(),
                                                       /*kContig=*/true));

  auto llvmElemTy = typeConverter->convertType(srcTy.getElementType());
  auto smemObj = ::mlir::LLVM::getSharedMemoryObjectFromStruct(
      loc, adaptor.getB(), llvmElemTy, rewriter);
  auto aiuLoad =
      cast<triton::gpu::PPUAIUSharedEncodingAttr>(srcTy.getEncoding())
          .getAIUStrategy();
  auto lazyB = SharedToDotOperandPPUAIUV1::makeLazyBTile(
      rewriter, loc, op.getB(), srcTy, dotOpB, smemObj, typeConverter,
      getThreadId(rewriter, loc), aiuLoad);
  Value loadedC =
      loadC(op.getC(), adaptor.getC(), typeConverter, loc, rewriter);
  auto mmaType = getMmaTypeFromTypes(
      aTensorTy.getElementType(), bTensorTy.getElementType(),
      dTensorTy.getElementType(), InputPrecision::IEEE);
  ValueTableV2 hb;
  return emitPPUMmaV1Loop(
      op.getOperation(), aTensorTy, bTensorTy, dTensorTy, mmaType,
      adaptor.getA(), loadedC, repBatch, repM, repN, repK,
      std::max(1, static_cast<int>(op.getBInline())), hb,
      [&](int bb, int k, int n0, int n1, ValueTableV2 &bTable) {
        for (int n = n0; n < n1; ++n) {
          auto v = lazyB.load(bb, 2 * n, 2 * k);
          bTable[{bb, 2 * n, 2 * k}] = v[0];
          bTable[{bb, 2 * n + 1, 2 * k}] = v[1];
          bTable[{bb, 2 * n, 2 * k + 1}] = v[2];
          bTable[{bb, 2 * n + 1, 2 * k + 1}] = v[3];
        }
      },
      typeConverter, rewriter);
}

struct InlineDotOpConversion
    : public ConvertOpToLLVMPattern<ppu_gpu::InlineDotOp> {
  using ConvertOpToLLVMPattern::ConvertOpToLLVMPattern;
  LogicalResult
  matchAndRewrite(ppu_gpu::InlineDotOp op, OpAdaptor adaptor,
                  ConversionPatternRewriter &rewriter) const override {
    return convertInlineDot(op, adaptor, getTypeConverter(), rewriter);
  }
};

} // namespace

// Convert to mma.m16n16k16
LogicalResult convertPPUMmaV1(triton::DotOp op, triton::DotOp::Adaptor adaptor,
                              const LLVMTypeConverter *typeConverter,
                              ConversionPatternRewriter &rewriter) {
  return convertMMA(op, adaptor, typeConverter, rewriter);
}

namespace mlir::triton::ppu {
void registerInlineDotOpPattern(LLVMTypeConverter &typeConverter,
                                RewritePatternSet &patterns,
                                int computeCapability, PatternBenefit benefit) {
  (void)computeCapability;
  patterns.add<InlineDotOpConversion>(typeConverter, benefit);
}
} // namespace mlir::triton::ppu
