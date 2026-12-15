#include "PatternTritonGPUOpToLLVM.h"
#include "Utility.h"

#include "mlir/Conversion/LLVMCommon/Pattern.h"
#include "mlir/IR/TypeUtilities.h"
#include "mlir/IR/ValueRange.h"
#include "mlir/Transforms/DialectConversion.h"
#include "triton/Conversion/TritonGPUToLLVM/Utility.h"
#include "llvm/ADT/SmallVector.h"

using namespace mlir;
using namespace mlir::triton;
using namespace mlir::triton::gpu;
using ::mlir::LLVM::ILUVATAR::permute;

namespace {
// Software upcast of 8 mxfp4 (e2m1) elements packed in a single i32 register
// into 8 bf16/fp16 elements, using a byte-LUT implemented via llvm.nvvm.prmt.
//
// MXFP4 has 4 bits S.EE.M. For a specific sign, there are 8 magnitude bit
// patterns; prmt selects 4 bytes from 8 input bytes, so it can implement a
// 4-entry byte LUT in one instruction. The two bytes of each 16-bit result
// are selected separately, and the sign byte is OR-ed in afterwards.
//
//   FP4    | BF16   | FP16   | Value
//   ------ | ------ | ------ | -----
//   0.00.0 | 0x0000 | 0x0000 | + 0.0
//   0.00.1 | 0x3F00 | 0x3800 | + 0.5
//   0.01.0 | 0x3F80 | 0x3C00 | + 1.0
//   0.01.1 | 0x3FC0 | 0x3E00 | + 1.5
//   0.10.0 | 0x4000 | 0x4000 | + 2.0
//   0.10.1 | 0x4040 | 0x4200 | + 3.0
//   0.11.0 | 0x4080 | 0x4400 | + 4.0
//   0.11.1 | 0x40C0 | 0x4600 | + 6.0
static SmallVector<Value> upcast8xMxfp4SW(Location loc, RewriterBase &rewriter,
                                          bool toFp16, Value packedVec) {
  auto b = TritonLLVMOpBuilder(loc, rewriter);

  // Start with 8 mxfp4 elements in a single i32 register
  // | e7e6 | e5e4 | e3e2 | e1e0 |
  Value input = b.bitcast(packedVec, i32_ty);

  // Encode Byte #0 (M) for BF16/FP16 in a LUT. It is always 0 for fp16.
  Value resB0LutLo = toFp16 ? b.i32_val(0) : b.i32_val(0xc0800000);
  Value resB0LutHi = toFp16 ? b.i32_val(0) : b.i32_val(0xc0804000);
  // Encode Byte #1 (EM, non-S part) for BF16/FP16 in a LUT.
  Value resB1LutLoNoS = toFp16 ? b.i32_val(0x3e3c3800) : b.i32_val(0x3f3f3f00);
  Value resB1LutHiNoS = toFp16 ? b.i32_val(0x46444240) : b.i32_val(0x40404040);

  // Step 1: extract EM bits for elements 0,2,4,6 and 1,3,5,7 respectively.
  // e2m1_6420_idx = | 0[0e6EM] | 0[0e4EM] | 0[0e2EM] | 0[0e0EM] |
  Value e2m1_6420_idx = b.and_(input, b.i32_val(0x07070707));
  // e2m1_7531_idx = | [0e7EM]0 | [0e5EM]0 | [0e3EM]0 | [0e1EM]0 |
  Value e2m1_7531_idx = b.and_(input, b.i32_val(0x70707070));
  // e2m1_7531_idx = | 0[0e7EM] | 0[0e5EM] | 0[0e3EM] | 0[0e1EM] |
  e2m1_7531_idx = b.lshr(e2m1_7531_idx, b.i32_val(4));

  // Step 2: extract S bit for elements 0,2,4,6 and 1,3,5,7
  // s_6420 = | 0[e6S000] | 0[e4S000] | 0[e2S000] | 0[e0S000] |
  Value s_6420 = b.and_(input, b.i32_val(0x08080808));
  // s_6420 = | [e6S000]0 | [e4S000]0 | [e2S000]0 | [e0S000]0 |
  s_6420 = b.shl(s_6420, b.i32_val(4));
  // s_7531 = | [e7S000]0 | [e5S000]0 | [e3S000]0 | [e1S000]0 |
  Value s_7531 = b.and_(input, b.i32_val(0x80808080));

  // Step 3: Upcast elements 0,2,4,6 to 4 16-bit elements
  Value resB0_6420 = b.i32_val(0);
  if (!toFp16) {
    resB0_6420 = permute(loc, rewriter, resB0LutHi, resB0LutLo, e2m1_6420_idx);
  }
  Value resB1NoS_6420 =
      permute(loc, rewriter, resB1LutHiNoS, resB1LutLoNoS, e2m1_6420_idx);
  Value resB1_6420 = b.or_(resB1NoS_6420, s_6420);
  // res_20 = | e2_f16 | e0_f16 |
  Value res_20 =
      permute(loc, rewriter, resB1_6420, resB0_6420, b.i32_val(0x05010400));
  // res_64 = | e6_f16 | e4_f16 |
  Value res_64 =
      permute(loc, rewriter, resB1_6420, resB0_6420, b.i32_val(0x07030602));

  // Step 4: Upcast elements 1,3,5,7 to 4 16-bit elements
  Value resB0_7531 = b.i32_val(0);
  if (!toFp16) {
    resB0_7531 = permute(loc, rewriter, resB0LutHi, resB0LutLo, e2m1_7531_idx);
  }
  Value resB1NoS_7531 =
      permute(loc, rewriter, resB1LutHiNoS, resB1LutLoNoS, e2m1_7531_idx);
  Value resB1_7531 = b.or_(resB1NoS_7531, s_7531);
  // res_31 = | e3_f16 | e1_f16 |
  Value res_31 =
      permute(loc, rewriter, resB1_7531, resB0_7531, b.i32_val(0x05010400));
  // res_75 = | e7_f16 | e5_f16 |
  Value res_75 =
      permute(loc, rewriter, resB1_7531, resB0_7531, b.i32_val(0x07030602));

  // Step 5: Reorder 16-bit elements to be 0,1,2,3,4,5,6,7
  Value res_10 = permute(loc, rewriter, res_31, res_20, b.i32_val(0x05040100));
  Value res_32 = permute(loc, rewriter, res_31, res_20, b.i32_val(0x07060302));
  Value res_54 = permute(loc, rewriter, res_75, res_64, b.i32_val(0x05040100));
  Value res_76 = permute(loc, rewriter, res_75, res_64, b.i32_val(0x07060302));

  SmallVector<Value, 4> pkVals{res_10, res_32, res_54, res_76};
  Type elmTy = toFp16 ? f16_ty : bf16_ty;
  SmallVector<Value> results;
  for (int j = 0; j < 4; j++) {
    Value elements = b.bitcast(pkVals[j], vec_ty(elmTy, 2));
    results.push_back(b.extract_element(elements, b.i32_val(0)));
    results.push_back(b.extract_element(elements, b.i32_val(1)));
  }
  return results;
}

class Fp4ToFpOpPattern : public ConvertOpToLLVMPattern<Fp4ToFpOp> {
public:
  Fp4ToFpOpPattern(LLVMTypeConverter &typeConverter, PatternBenefit benefit)
      : ConvertOpToLLVMPattern<Fp4ToFpOp>(typeConverter, benefit) {}

  LogicalResult
  matchAndRewrite(Fp4ToFpOp op, OpAdaptor adaptor,
                  ConversionPatternRewriter &rewriter) const override {
    auto loc = op.getLoc();
    auto elemType = op.getType().getElementType();
    assert(elemType == f16_ty || elemType == bf16_ty);
    bool toFp16 = elemType == f16_ty;

    auto xVals = unpackLLElements(loc, adaptor.getSrc(), rewriter);

    SmallVector<Value> results;
    results.reserve(xVals.size() * 2);
    assert(xVals.size() % 4 == 0);
    auto b = TritonLLVMOpBuilder(loc, rewriter);
    for (int i = 0; i < xVals.size(); i += 4) {
      Value packedVec = b.undef(vec_ty(i8_ty, 4));
      for (int j = 0; j < 4; ++j) {
        packedVec = b.insert_element(packedVec, xVals[i + j], b.i32_val(j));
      }
      SmallVector<Value> upcast =
          upcast8xMxfp4SW(loc, rewriter, toFp16, packedVec);
      results.append(upcast.begin(), upcast.end());
    }

    Value result = packLLElements(loc, getTypeConverter(), results, rewriter,
                                  op.getType());
    rewriter.replaceOp(op, result);
    return success();
  }
};
} // anonymous namespace

void mlir::triton::ILUVATAR::populateFp4ToFpToLLVMPatterns(
    LLVMTypeConverter &typeConverter, RewritePatternSet &patterns,
    PatternBenefit benefit) {
  patterns.add<Fp4ToFpOpPattern>(typeConverter, benefit);
}
