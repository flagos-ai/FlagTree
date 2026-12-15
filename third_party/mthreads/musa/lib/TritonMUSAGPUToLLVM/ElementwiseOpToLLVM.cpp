#include "PatternTritonGPUOpToLLVM.h"
#include "TritonMUSACommon/RlcAttrs.h"
#include "TritonMUSAGPUToLLVM/TargetInfo.h"
#include "mlir/Dialect/Arith/IR/Arith.h"
#include "mlir/Dialect/LLVMIR/LLVMDialect.h"
#include "mlir/Dialect/Math/IR/Math.h"
#include "triton/Conversion/TritonGPUToLLVM/ElementwiseOpToLLVMBase.h"
#include "triton/Conversion/TritonGPUToLLVM/PatternTritonGPUOpToLLVM.h"
#include "triton/Dialect/Triton/IR/Dialect.h"

#include <algorithm>
#include <optional>
#include <type_traits>
#include <utility>

using namespace mlir;
using namespace mlir::triton;
using namespace mlir::triton::gpu;

namespace {

static Value createI32SignedDivCall(Operation *op, Location loc,
                                    ConversionPatternRewriter &rewriter,
                                    Value lhs, Value rhs) {
  Type funcType = LLVM::LLVMFunctionType::get(i32_ty, {i32_ty, i32_ty});
  LLVM::LLVMFuncOp funcOp =
      appendOrGetExternFuncOp(rewriter, op, "__mt_sdiv_i32", funcType);
  return LLVM::createLLVMCallOp(rewriter, loc, funcOp, ValueRange{lhs, rhs})
      .getResult();
}

struct DivSIOpConversion
    : ElementwiseOpConversionBase<arith::DivSIOp, DivSIOpConversion> {
  using Base = ElementwiseOpConversionBase<arith::DivSIOp, DivSIOpConversion>;
  using Base::Base;
  using Adaptor = typename Base::OpAdaptor;

  SmallVector<Value> createDestOps(arith::DivSIOp op, Adaptor adaptor,
                                   ConversionPatternRewriter &rewriter,
                                   Type elemTy, MultipleOperandsRange operands,
                                   Location loc) const {
    Value lhs = operands[0][0];
    Value rhs = operands[0][1];

    auto intTy = dyn_cast<IntegerType>(elemTy);
    if (!intTy || intTy.getWidth() != 16) {
      SmallVector<Value> divOperands{lhs, rhs};
      Value out = LLVM::SDivOp::create(rewriter, loc, elemTy, divOperands,
                                       op->getAttrs());
      return {out};
    }

    Type widenedTy = rewriter.getI32Type();
    Value lhsWide = LLVM::SExtOp::create(rewriter, loc, widenedTy, lhs);
    Value rhsWide = LLVM::SExtOp::create(rewriter, loc, widenedTy, rhs);
    Value outWide = createI32SignedDivCall(op, loc, rewriter, lhsWide, rhsWide);
    Value out = LLVM::TruncOp::create(rewriter, loc, elemTy, outWide);
    return {out};
  }
};

struct RemSIOpConversion
    : ElementwiseOpConversionBase<arith::RemSIOp, RemSIOpConversion> {
  using Base = ElementwiseOpConversionBase<arith::RemSIOp, RemSIOpConversion>;
  using Base::Base;
  using Adaptor = typename Base::OpAdaptor;

  SmallVector<Value> createDestOps(arith::RemSIOp op, Adaptor adaptor,
                                   ConversionPatternRewriter &rewriter,
                                   Type elemTy, MultipleOperandsRange operands,
                                   Location loc) const {
    Value lhs = operands[0][0];
    Value rhs = operands[0][1];

    auto intTy = dyn_cast<IntegerType>(elemTy);
    if (!intTy || intTy.getWidth() != 16) {
      Value out = LLVM::SRemOp::create(rewriter, loc, elemTy, lhs, rhs);
      return {out};
    }

    Type widenedTy = rewriter.getI32Type();
    Value lhsWide = LLVM::SExtOp::create(rewriter, loc, widenedTy, lhs);
    Value rhsWide = LLVM::SExtOp::create(rewriter, loc, widenedTy, rhs);
    Value remWide =
        LLVM::SRemOp::create(rewriter, loc, widenedTy, lhsWide, rhsWide);
    Value out = LLVM::TruncOp::create(rewriter, loc, elemTy, remWide);
    return {out};
  }
};

struct FpToFpOpConversion
    : public ElementwiseOpConversionBase<triton::FpToFpOp, FpToFpOpConversion> {
  using Base =
      ElementwiseOpConversionBase<triton::FpToFpOp, FpToFpOpConversion>;
  using OpAdaptor = typename Base::OpAdaptor;

  explicit FpToFpOpConversion(LLVMTypeConverter &typeConverter,
                              ModuleAxisInfoAnalysis &axisAnalysisPass,
                              bool enableFp8Burst2, bool enableVectorArithmetic,
                              PatternBenefit benefit = patternBenefitDefault,
                              bool nativeBf16Cvt = false)
      : Base(typeConverter, axisAnalysisPass, benefit),
        nativeBf16Cvt(nativeBf16Cvt), enableFp8Burst2(enableFp8Burst2),
        enableVectorArithmetic(enableVectorArithmetic) {}

  const bool nativeBf16Cvt;

  struct Fp8ConversionDesc {
    StringRef funcName;
    size_t numElements;
  };

  static bool isFp8Type(Type ty) {
    return isa<Float8E4M3FNType, Float8E5M2Type>(ty);
  }

  static StringRef getFp8ConversionIntrinsic(StringRef funcName) {
    if (funcName == "__mt_tt_f16_to_e4m3")
      return "llvm.musa.f162e4m3.rn";
    if (funcName == "__mt_tt_f16_to_e5m2")
      return "llvm.musa.f162e5m2.rn";
    return {};
  }

  std::pair<StringRef, size_t>
  getFp8ConversionFunc(Type srcTy, Type dstTy,
                       std::optional<RoundingMode> roundingMode,
                       bool enableFp8Burst2) const {
    auto F8E4M3TyID = TypeID::get<Float8E4M3FNType>();
    auto F8E5M2TyID = TypeID::get<Float8E5M2Type>();
    auto F16TyID = TypeID::get<Float16Type>();
    auto BF16TyID = TypeID::get<BFloat16Type>();
    auto F32TyID = TypeID::get<Float32Type>();
    auto undefRounding = static_cast<RoundingMode>(-1);

    static DenseMap<std::tuple<TypeID, TypeID, RoundingMode>,
                    SmallVector<Fp8ConversionDesc>>
        conversionTable = {
            // F8 -> F32
            {{F8E4M3TyID, F32TyID, undefRounding},
             {{"__mt_tt_v2e4m3_to_v2f32", 2}, {"__mt_tt_e4m3_to_f32", 1}}},
            {{F8E5M2TyID, F32TyID, undefRounding},
             {{"__mt_tt_v2e5m2_to_v2f32", 2}, {"__mt_tt_e5m2_to_f32", 1}}},
            // F8 -> F16
            {{F8E4M3TyID, F16TyID, undefRounding},
             {{"__mt_tt_v2e4m3_to_v2f16", 2}, {"__mt_tt_e4m3_to_f16", 1}}},
            {{F8E5M2TyID, F16TyID, undefRounding},
             {{"__mt_tt_v2e5m2_to_v2f16", 2}, {"__mt_tt_e5m2_to_f16", 1}}},
            // F8 -> BF16
            {{F8E4M3TyID, BF16TyID, undefRounding},
             {{"__mt_tt_v2e4m3_to_v2bf16", 2}, {"__mt_tt_e4m3_to_bf16", 1}}},
            {{F8E5M2TyID, BF16TyID, undefRounding},
             {{"__mt_tt_v2e5m2_to_v2bf16", 2}, {"__mt_tt_e5m2_to_bf16", 1}}},
            // F32 -> F8
            {{F32TyID, F8E4M3TyID, RoundingMode::RTNE},
             {{"__mt_tt_v2f32_to_v2e4m3", 2}, {"__mt_tt_f32_to_e4m3", 1}}},
            {{F32TyID, F8E5M2TyID, RoundingMode::RTNE},
             {{"__mt_tt_v2f32_to_v2e5m2", 2}, {"__mt_tt_f32_to_e5m2", 1}}},
            // F16 -> F8
            {{F16TyID, F8E4M3TyID, RoundingMode::RTNE},
             {{"__mt_tt_v2f16_to_v2e4m3", 2}, {"__mt_tt_f16_to_e4m3", 1}}},
            {{F16TyID, F8E5M2TyID, RoundingMode::RTNE},
             {{"__mt_tt_v2f16_to_v2e5m2", 2}, {"__mt_tt_f16_to_e5m2", 1}}},
            // BF16 -> F8
            {{BF16TyID, F8E4M3TyID, RoundingMode::RTNE},
             {{"__mt_tt_v2bf16_to_v2e4m3", 2}, {"__mt_tt_bf16_to_e4m3", 1}}},
            {{BF16TyID, F8E5M2TyID, RoundingMode::RTNE},
             {{"__mt_tt_v2bf16_to_v2e5m2", 2}, {"__mt_tt_bf16_to_e5m2", 1}}},
        };

    auto key = std::make_tuple(srcTy.getTypeID(), dstTy.getTypeID(),
                               roundingMode.value_or(undefRounding));
    auto it = conversionTable.find(key);
    if (it == conversionTable.end()) {
      llvm::report_fatal_error("Unsupported MUSA fp8 conversion");
    }
    const auto &entries = it->second;
    const auto &entry = enableFp8Burst2 ? entries.front() : entries.back();
    return {entry.funcName, entry.numElements};
  }

  static SmallVector<Value>
  convertFp8(const LLVMTypeConverter *typeConverter, FpToFpOp op, Location loc,
             ConversionPatternRewriter &rewriter, const SmallVector<Value> &v,
             Type srcElementType, Type dstElementType, StringRef funcName) {
    TritonLLVMOpBuilder b(loc, rewriter);
    const size_t numElements = v.size();
    Type inpType;
    Type outType;
    Value inVals;

    if (numElements == 1) {
      inpType = typeConverter->convertType(srcElementType);
      outType = typeConverter->convertType(dstElementType);
      inVals = v[0];
    } else {
      inpType = vec_ty(typeConverter->convertType(srcElementType), numElements);
      outType = vec_ty(typeConverter->convertType(dstElementType), numElements);
      inVals = b.undef(inpType);
      for (size_t i = 0; i < numElements; ++i)
        inVals = b.insert_element(inpType, inVals, v[i], b.i32_val(i));
    }

    Value outVals;
    if (numElements == 1) {
      if (StringRef intrinsicName = getFp8ConversionIntrinsic(funcName);
          !intrinsicName.empty()) {
        auto intrinsic = LLVM::createLLVMIntrinsicCallOp(
            rewriter, loc, intrinsicName, TypeRange{outType},
            ValueRange{inVals});
        outVals = intrinsic.getResult(0);
      }
    }
    if (!outVals) {
      Type funcType = LLVM::LLVMFunctionType::get(outType, inpType);
      LLVM::LLVMFuncOp funcOp =
          appendOrGetExternFuncOp(rewriter, op, funcName, funcType);
      outVals =
          LLVM::createLLVMCallOp(rewriter, loc, funcOp, ValueRange{inVals})
              .getResult();
    }

    SmallVector<Value> ret;
    Type outElemType = typeConverter->convertType(dstElementType);
    for (size_t i = 0; i < numElements; ++i) {
      ret.push_back(numElements == 1 ? outVals
                                     : b.extract_element(outElemType, outVals,
                                                         b.i32_val(i)));
    }
    return ret;
  }

  // The intrinsic selects the same FOP.MOV as a bare fpext/fptrunc on PH1+,
  // and the call boundary stops InstCombine from fusing conversions into
  // forms mtcc cannot select (e.g. fpext bfloat->double).
  static Value convertBf16ToFp32(Location loc,
                                 ConversionPatternRewriter &rewriter,
                                 const Value &v) {
    return LLVM::createLLVMIntrinsicCallOp(
               rewriter, loc, "llvm.musa.bfloat162float", f32_ty, {v})
        .getResult(0);
  }

  static Value convertFp32ToBf16(Location loc,
                                 ConversionPatternRewriter &rewriter,
                                 const Value &v, RoundingMode rounding,
                                 bool nativeBf16) {
    if (rounding == RoundingMode::RTZ) {
      if (nativeBf16)
        return LLVM::createLLVMIntrinsicCallOp(
                   rewriter, loc, "llvm.musa.float2bfloat16.rz", bf16_ty, {v})
            .getResult(0);
      TritonLLVMOpBuilder b(loc, rewriter);
      auto asInt32 = b.bitcast(v, i32_ty);
      auto shifted = b.lshr(i32_ty, asInt32, b.i32_val(16));
      auto truncated = b.trunc(i16_ty, shifted);
      return b.bitcast(truncated, bf16_ty);
    }
    return LLVM::createLLVMIntrinsicCallOp(
               rewriter, loc, "llvm.musa.float2bfloat16", bf16_ty, {v})
        .getResult(0);
  }

  static Value convertFp32ToFp16(Location loc,
                                 ConversionPatternRewriter &rewriter,
                                 const Value &v, RoundingMode rounding) {
    switch (rounding) {
    case RoundingMode::RTNE:
      return LLVM::createLLVMIntrinsicCallOp(rewriter, loc, "llvm.musa.f2h.rn",
                                             f16_ty, {v})
          .getResult(0);
    case RoundingMode::RTZ:
      return LLVM::createLLVMIntrinsicCallOp(rewriter, loc, "llvm.musa.f2h.rz",
                                             f16_ty, {v})
          .getResult(0);
    default:
      emitError(loc) << "unsupported rounding mode for f32->f16 conversion: "
                     << stringifyRoundingMode(rounding);
      llvm::report_fatal_error(
          "unsupported rounding mode for f32->f16 conversion");
    }
  }

  static Value convertSrcFpToFp32(Location loc,
                                  ConversionPatternRewriter &rewriter, Value v,
                                  Type srcTy) {
    if (srcTy.isF32())
      return v;
    if (srcTy.isF16())
      return LLVM::FPExtOp::create(rewriter, loc, f32_ty, v);
    if (srcTy.isBF16())
      return convertBf16ToFp32(loc, rewriter, v);
    llvm::report_fatal_error("Unsupported MUSA fp8 RTZ source type");
  }

  static Value clearFp32SignBit(Location loc,
                                ConversionPatternRewriter &rewriter, Value v) {
    TritonLLVMOpBuilder b(loc, rewriter);
    Value bits = b.bitcast(v, i32_ty);
    Value absBits = b.and_(bits, b.i32_val(0x7fffffff));
    return b.bitcast(absBits, f32_ty);
  }

  static Value convertFp8Scalar(const LLVMTypeConverter *typeConverter,
                                FpToFpOp op, Location loc,
                                ConversionPatternRewriter &rewriter, Value v,
                                Type srcElementType, Type dstElementType,
                                StringRef funcName) {
    auto outVals = convertFp8(typeConverter, op, loc, rewriter, {v},
                              srcElementType, dstElementType, funcName);
    assert(outVals.size() == 1 && "expected scalar fp8 conversion");
    return outVals.front();
  }

  Value convertFp8DowncastRTZ(Location loc, ConversionPatternRewriter &rewriter,
                              FpToFpOp op, Value src, Type srcElemTy,
                              Type dstElemTy) const {
    TritonLLVMOpBuilder b(loc, rewriter);
    Value srcFp32 = convertSrcFpToFp32(loc, rewriter, src, srcElemTy);

    auto [downcastFuncName, _] =
        getFp8ConversionFunc(f32_ty, dstElemTy, RoundingMode::RTNE, false);
    Value rtneFp8 =
        convertFp8Scalar(getTypeConverter(), op, loc, rewriter, srcFp32, f32_ty,
                         dstElemTy, downcastFuncName);

    auto [upcastFuncName, __] =
        getFp8ConversionFunc(dstElemTy, f32_ty, std::nullopt, false);
    Value rtneRoundTrip =
        convertFp8Scalar(getTypeConverter(), op, loc, rewriter, rtneFp8,
                         dstElemTy, f32_ty, upcastFuncName);

    Value absSrc = clearFp32SignBit(loc, rewriter, srcFp32);
    Value absRtneRoundTrip = clearFp32SignBit(loc, rewriter, rtneRoundTrip);
    Value roundedAwayFromZero = b.fcmp_ogt(absRtneRoundTrip, absSrc);
    Value rtzFp8 = b.sub(rtneFp8, b.i8_val(1));
    return b.select(roundedAwayFromZero, rtzFp8, rtneFp8);
  }

  SmallVector<Value> createDestOps(triton::FpToFpOp op, OpAdaptor adaptor,
                                   ConversionPatternRewriter &rewriter,
                                   Type elemTy, MultipleOperandsRange operands,
                                   Location loc) const {
    TritonLLVMOpBuilder b(loc, rewriter);
    auto srcElemTy = getElementTypeOrSelf(op.getSrc().getType());
    auto dstElemTy = getElementTypeOrSelf(op.getType());
    Value src = operands[0][0];

    auto roundingMode = op.getRounding();

    bool isFp8Conversion = isFp8Type(srcElemTy) || isFp8Type(dstElemTy);
    if (isFp8Conversion) {
      if (isFp8Type(dstElemTy)) {
        if (roundingMode.has_value() &&
            roundingMode.value() == RoundingMode::RTZ) {
          if (!isa<Float16Type, BFloat16Type, Float32Type>(srcElemTy)) {
            llvm::report_fatal_error(
                "Unsupported MUSA fp8 RTZ downcast source type");
          }
          SmallVector<Value> outVals;
          outVals.reserve(operands.size());
          for (unsigned i = 0; i < operands.size(); ++i) {
            outVals.push_back(convertFp8DowncastRTZ(
                loc, rewriter, op, operands[i][0], srcElemTy, dstElemTy));
          }
          return outVals;
        }
        if (!roundingMode.has_value() ||
            roundingMode.value() != RoundingMode::RTNE) {
          llvm::report_fatal_error(
              "MUSA fp8 downcast requires RTNE rounding mode");
        }
      }
      auto module = op->getParentOfType<ModuleOp>();
      auto burst4 =
          module
              ? module->getAttrOfType<IntegerAttr>("musa.fp8_downcast_burst4")
              : IntegerAttr();
      if ((enableVectorArithmetic || (burst4 && burst4.getInt())) &&
          srcElemTy.isF32() && isa<Float8E4M3FNType>(dstElemTy) &&
          roundingMode == RoundingMode::RTNE && operands.size() >= 4) {
        // MP31 packs four independent RTNE E4M3 conversions in one register.
        // This is target lowering of an ordinary fp_to_fp op, without changing
        // the source layout, rounding mode or any caller-generated IR.
        Value input = b.undef(vec_ty(f32_ty, 4));
        for (unsigned i = 0; i < 4; ++i)
          input = b.insert_element(input.getType(), input, operands[i][0],
                                   b.i32_val(i));
        auto bytesTy = vec_ty(i8_ty, 4);
        // The device SDK recognizes the intrinsic. Declare it explicitly for
        // host-side MLIR builds without the MUSA intrinsic table.
        auto fnType = LLVM::LLVMFunctionType::get(bytesTy, {input.getType()});
        auto fn = appendOrGetExternFuncOp(rewriter, op,
                                          "llvm.musa.f2e4m3.rn.bst4", fnType);
        fn.setMemoryEffectsAttr(LLVM::MemoryEffectsAttr::get(
            rewriter.getContext(),
            SmallVector<LLVM::ModRefInfo>(6, LLVM::ModRefInfo::NoModRef)));
        fn.setNoUnwind(true);
        Value bytes =
            LLVM::createLLVMCallOp(rewriter, loc, fn, ValueRange{input})
                .getResult();
        SmallVector<Value> result;
        for (unsigned i = 0; i < 4; ++i)
          result.push_back(b.extract_element(i8_ty, bytes, b.i32_val(i)));
        return result;
      }
      auto [funcName, numElements] = getFp8ConversionFunc(
          srcElemTy, dstElemTy, roundingMode, enableFp8Burst2);
      SmallVector<Value> inVals;
      for (unsigned i = 0; i < std::min(numElements, operands.size()); ++i)
        inVals.push_back(operands[i][0]);
      inVals.resize(numElements,
                    b.undef(typeConverter->convertType(srcElemTy)));
      auto outVals = convertFp8(getTypeConverter(), op, loc, rewriter, inVals,
                                srcElemTy, dstElemTy, funcName);
      outVals.resize(std::min(numElements, operands.size()));
      return outVals;
    }

    if (srcElemTy.isBF16() && dstElemTy.isF32()) {
      return {convertBf16ToFp32(loc, rewriter, src)};
    }
    if (srcElemTy.isF32() && dstElemTy.isBF16()) {
      auto rounding = op.getRounding().value_or(RoundingMode::RTNE);
      return {convertFp32ToBf16(loc, rewriter, src, rounding, nativeBf16Cvt)};
    }
    if (srcElemTy.isF16() && dstElemTy.isF32()) {
      return {LLVM::FPExtOp::create(rewriter, loc, f32_ty, src)};
    }
    if (srcElemTy.isF32() && dstElemTy.isF16()) {
      auto rounding = op.getRounding().value_or(RoundingMode::RTNE);
      return {convertFp32ToFp16(loc, rewriter, src, rounding)};
    }
    if (srcElemTy.isF16() && dstElemTy.isBF16()) {
      Value tmp = LLVM::FPExtOp::create(rewriter, loc, f32_ty, src);
      auto rounding = op.getRounding().value_or(RoundingMode::RTNE);
      return {convertFp32ToBf16(loc, rewriter, tmp, rounding, nativeBf16Cvt)};
    }
    if (srcElemTy.isBF16() && dstElemTy.isF16()) {
      Value tmp = convertBf16ToFp32(loc, rewriter, src);
      return {convertFp32ToFp16(loc, rewriter, tmp, RoundingMode::RTNE)};
    }
    if (srcElemTy == dstElemTy) {
      return {src};
    }

    // Fallback to LLVM FP trunc/ext when applicable.
    if (isa<FloatType>(srcElemTy) && isa<FloatType>(dstElemTy)) {
      if (srcElemTy.getIntOrFloatBitWidth() < dstElemTy.getIntOrFloatBitWidth())
        return {LLVM::FPExtOp::create(
            rewriter, loc, typeConverter->convertType(dstElemTy), src)};
      if (srcElemTy.getIntOrFloatBitWidth() > dstElemTy.getIntOrFloatBitWidth())
        return {LLVM::FPTruncOp::create(
            rewriter, loc, typeConverter->convertType(dstElemTy), src)};
    }

    return {};
  }

private:
  bool enableFp8Burst2 = false;
  bool enableVectorArithmetic;
};

// Lower triton.precise_sqrt through f64 for better f32 precision.
struct PreciseSqrtOpConversion
    : public ElementwiseOpConversionBase<triton::PreciseSqrtOp,
                                         PreciseSqrtOpConversion> {
  using Base = ElementwiseOpConversionBase<triton::PreciseSqrtOp,
                                           PreciseSqrtOpConversion>;
  using Base::Base;
  using Adaptor = typename Base::OpAdaptor;

  explicit PreciseSqrtOpConversion(LLVMTypeConverter &typeConverter,
                                   ModuleAxisInfoAnalysis &axisAnalysisPass,
                                   PatternBenefit benefit)
      : Base(typeConverter, axisAnalysisPass, benefit) {}

  SmallVector<Value> createDestOps(triton::PreciseSqrtOp op, Adaptor adaptor,
                                   ConversionPatternRewriter &rewriter,
                                   Type elemTy, MultipleOperandsRange operands,
                                   Location loc) const {
    // precise_sqrt is defined for f32; compute in f64 and cast back for
    // improved precision.
    Type f64Ty = rewriter.getF64Type();
    Type f32Ty = rewriter.getF32Type();
    Value inputF64 =
        LLVM::FPExtOp::create(rewriter, loc, f64Ty, operands[0][0]);

    Type funcType = getFunctionType(f64Ty, ValueRange{inputF64});
    LLVM::LLVMFuncOp funcOp =
        appendOrGetExternFuncOp(rewriter, op, "__mt_sqrt_f64", funcType);
    Value sqrtResultF64 =
        LLVM::createLLVMCallOp(rewriter, loc, funcOp, ValueRange{inputF64})
            .getResult();
    Value resultF32 =
        LLVM::FPTruncOp::create(rewriter, loc, f32Ty, sqrtResultF64);
    return {resultF32};
  }
};

struct PreciseDivOpConversion
    : public ElementwiseOpConversionBase<triton::PreciseDivFOp,
                                         PreciseDivOpConversion> {
  using Base = ElementwiseOpConversionBase<triton::PreciseDivFOp,
                                           PreciseDivOpConversion>;
  using Base::Base;
  using Adaptor = typename Base::OpAdaptor;

  explicit PreciseDivOpConversion(LLVMTypeConverter &typeConverter,
                                  ModuleAxisInfoAnalysis &axisAnalysisPass,
                                  PatternBenefit benefit)
      : Base(typeConverter, axisAnalysisPass, benefit) {}

  SmallVector<Value> createDestOps(triton::PreciseDivFOp op, Adaptor adaptor,
                                   ConversionPatternRewriter &rewriter,
                                   Type elemTy, MultipleOperandsRange operands,
                                   Location loc) const {
    // precise_divf is defined for f32; compute in f64 and cast back for
    // improved precision.
    Type f64Ty = rewriter.getF64Type();
    Type f32Ty = rewriter.getF32Type();
    Value lhsF64 = LLVM::FPExtOp::create(rewriter, loc, f64Ty, operands[0][0]);
    Value rhsF64 = LLVM::FPExtOp::create(rewriter, loc, f64Ty, operands[0][1]);
    Value divResultF64 =
        LLVM::FDivOp::create(rewriter, loc, f64Ty, lhsF64, rhsF64);
    Value resultF32 =
        LLVM::FPTruncOp::create(rewriter, loc, f32Ty, divResultF64);
    return {resultF32};
  }
};

struct FDivOpConversion
    : ElementwiseOpConversionBase<arith::DivFOp, FDivOpConversion> {
  using Base = ElementwiseOpConversionBase<arith::DivFOp, FDivOpConversion>;
  using Adaptor = typename Base::OpAdaptor;

  explicit FDivOpConversion(LLVMTypeConverter &typeConverter,
                            ModuleAxisInfoAnalysis &axisAnalysisPass,
                            PatternBenefit benefit, bool nativeBf16Cvt)
      : Base(typeConverter, axisAnalysisPass, benefit),
        nativeBf16Cvt(nativeBf16Cvt) {}

  const bool nativeBf16Cvt;

  SmallVector<Value> createDestOps(arith::DivFOp op, OpAdaptor adaptor,
                                   ConversionPatternRewriter &rewriter,
                                   Type elemTy, MultipleOperandsRange operands,
                                   Location loc) const {
    // Only tl.fdiv reaches here with bf16 (`/` is promoted to f32 by the
    // frontend). mtcc cannot expand fdiv bfloat on QY1/QY2, and PH1's
    // expansion is identical to this promote, so keep it for all targets.
    if (getElementType(op.getLhs()).isBF16() &&
        getElementType(op.getRhs()).isBF16()) {
      auto lhs =
          FpToFpOpConversion::convertBf16ToFp32(loc, rewriter, operands[0][0]);
      auto rhs =
          FpToFpOpConversion::convertBf16ToFp32(loc, rewriter, operands[0][1]);
      auto result = LLVM::FDivOp::create(rewriter, loc, f32_ty, lhs, rhs);
      return {FpToFpOpConversion::convertFp32ToBf16(
          loc, rewriter, result, RoundingMode::RTNE, nativeBf16Cvt)};
    }
    Value out = LLVM::FDivOp::create(rewriter, loc, elemTy, operands[0][0],
                                     operands[0][1]);
    return {out};
  }
};

// RemoveLayoutConversions tags an i32 -> f32 conversion whose per-thread vector
// width must survive lowering. Emit the whole group as one width-wide vector
// cast. Return std::nullopt for an untagged op and an empty result (pattern
// failure) when the tag does not fit the operands.
template <typename CastOp, typename SourceOp>
static std::optional<SmallVector<Value>>
lowerWidthPreservingIntToFp(SourceOp op, const LLVMTypeConverter *typeConverter,
                            ConversionPatternRewriter &rewriter, Type elemTy,
                            MultipleOperandsRange operands, Location loc) {
  auto widthAttr = op->template getAttrOfType<IntegerAttr>(
      musa::kRlcPreserveIntToFpVectorWidthAttr);
  if (!widthAttr)
    return std::nullopt;

  Type inElemTy = getElementType(op.getIn());
  Type outElemTy = getElementType(op.getOut());
  int64_t width = widthAttr.getInt();
  if ((width != 2 && width != 4) || !inElemTy.isInteger(32) ||
      !outElemTy.isF32() || operands.size() < width)
    return SmallVector<Value>{};

  TritonLLVMOpBuilder b(loc, rewriter);
  Type inputVectorType = vec_ty(typeConverter->convertType(inElemTy), width);
  Type outputVectorType = vec_ty(elemTy, width);
  Value inputVector = b.undef(inputVectorType);
  for (int64_t i = 0; i < width; ++i)
    inputVector = b.insert_element(inputVectorType, inputVector, operands[i][0],
                                   b.i32_val(i));
  Value outputVector =
      CastOp::create(rewriter, loc, outputVectorType, inputVector);
  SmallVector<Value> outputs;
  for (int64_t i = 0; i < width; ++i)
    outputs.push_back(b.extract_element(elemTy, outputVector, b.i32_val(i)));
  return outputs;
}

struct SIToFPOpConversion
    : ElementwiseOpConversionBase<arith::SIToFPOp, SIToFPOpConversion> {
  using Base = ElementwiseOpConversionBase<arith::SIToFPOp, SIToFPOpConversion>;
  using Adaptor = typename Base::OpAdaptor;

  explicit SIToFPOpConversion(LLVMTypeConverter &typeConverter,
                              ModuleAxisInfoAnalysis &axisAnalysisPass,
                              PatternBenefit benefit, bool nativeBf16Cvt,
                              bool enableVectorArithmetic)
      : Base(typeConverter, axisAnalysisPass, benefit),
        nativeBf16Cvt(nativeBf16Cvt),
        enableVectorArithmetic(enableVectorArithmetic) {}

  const bool nativeBf16Cvt;
  const bool enableVectorArithmetic;

  SmallVector<Value> createDestOps(arith::SIToFPOp op, OpAdaptor adaptor,
                                   ConversionPatternRewriter &rewriter,
                                   Type elemTy, MultipleOperandsRange operands,
                                   Location loc) const {
    if (auto preserved = lowerWidthPreservingIntToFp<LLVM::SIToFPOp>(
            op, this->getTypeConverter(), rewriter, elemTy, operands, loc))
      return std::move(*preserved);

    // Pre-PH1 cannot select a bare bf16 cvt; detour through f32 explicitly.
    Type outElemTy = getElementType(op.getOut());
    if (enableVectorArithmetic && operands.size() >= 4 && outElemTy.isF32() &&
        operands[0][0].getType().isInteger(32)) {
      TritonLLVMOpBuilder b(loc, rewriter);
      auto intsTy = vec_ty(i32_ty, 4);
      Value ints = b.undef(intsTy);
      for (unsigned i = 0; i < 4; ++i)
        ints = b.insert_element(intsTy, ints, operands[i][0], b.i32_val(i));
      Value fp = LLVM::SIToFPOp::create(rewriter, loc, vec_ty(f32_ty, 4), ints);
      SmallVector<Value> result;
      for (unsigned i = 0; i < 4; ++i)
        result.push_back(b.extract_element(f32_ty, fp, b.i32_val(i)));
      return result;
    }
    if (outElemTy.isBF16() && !nativeBf16Cvt) {
      Value f32Val =
          LLVM::SIToFPOp::create(rewriter, loc, f32_ty, operands[0][0]);
      return {FpToFpOpConversion::convertFp32ToBf16(
          loc, rewriter, f32Val, RoundingMode::RTNE, nativeBf16Cvt)};
    }
    return {LLVM::SIToFPOp::create(rewriter, loc, elemTy, operands[0][0])};
  }
};

struct UIToFPOpConversion
    : ElementwiseOpConversionBase<arith::UIToFPOp, UIToFPOpConversion> {
  using Base = ElementwiseOpConversionBase<arith::UIToFPOp, UIToFPOpConversion>;
  using Base::Base;
  using Adaptor = typename Base::OpAdaptor;

  SmallVector<Value> createDestOps(arith::UIToFPOp op, OpAdaptor adaptor,
                                   ConversionPatternRewriter &rewriter,
                                   Type elemTy, MultipleOperandsRange operands,
                                   Location loc) const {
    if (auto preserved = lowerWidthPreservingIntToFp<LLVM::UIToFPOp>(
            op, this->getTypeConverter(), rewriter, elemTy, operands, loc))
      return std::move(*preserved);

    return {LLVM::UIToFPOp::create(rewriter, loc, elemTy, operands[0][0])};
  }
};

struct FPToSIOpConversion
    : ElementwiseOpConversionBase<arith::FPToSIOp, FPToSIOpConversion> {
  using Base = ElementwiseOpConversionBase<arith::FPToSIOp, FPToSIOpConversion>;
  using Adaptor = typename Base::OpAdaptor;

  explicit FPToSIOpConversion(LLVMTypeConverter &typeConverter,
                              ModuleAxisInfoAnalysis &axisAnalysisPass,
                              PatternBenefit benefit, bool nativeBf16Cvt)
      : Base(typeConverter, axisAnalysisPass, benefit),
        nativeBf16Cvt(nativeBf16Cvt) {}

  const bool nativeBf16Cvt;

  SmallVector<Value> createDestOps(arith::FPToSIOp op, OpAdaptor adaptor,
                                   ConversionPatternRewriter &rewriter,
                                   Type elemTy, MultipleOperandsRange operands,
                                   Location loc) const {
    // Pre-PH1 detours through f32 like SIToFP. mtcc currently mis-lowers
    // fptosi bfloat -> 64-bit int (test_int_bf16_cast.py xfail).
    Type inElemTy = getElementType(op.getIn());
    if (inElemTy.isBF16() && !nativeBf16Cvt) {
      Value f32Val =
          FpToFpOpConversion::convertBf16ToFp32(loc, rewriter, operands[0][0]);
      return {LLVM::FPToSIOp::create(rewriter, loc, elemTy, f32Val)};
    }
    return {LLVM::FPToSIOp::create(rewriter, loc, elemTy, operands[0][0])};
  }
};

struct ExtFOpConversion
    : ElementwiseOpConversionBase<arith::ExtFOp, ExtFOpConversion> {
  using Base = ElementwiseOpConversionBase<arith::ExtFOp, ExtFOpConversion>;
  using Adaptor = typename Base::OpAdaptor;

  using Base::Base;

  SmallVector<Value> createDestOps(arith::ExtFOp op, OpAdaptor adaptor,
                                   ConversionPatternRewriter &rewriter,
                                   Type elemTy, MultipleOperandsRange operands,
                                   Location loc) const {
    auto inElemTy = getElementType(op.getIn());
    Value src = operands[0][0];
    if (inElemTy.isBF16()) {
      // The frontend splits wider bf16 conversions at f32.
      auto outElemTy = getElementType(op.getOut());
      assert(outElemTy.isF32() && "unsupported conversion");
      return {FpToFpOpConversion::convertBf16ToFp32(loc, rewriter, src)};
    }
    Value out = LLVM::FPExtOp::create(rewriter, loc, elemTy, src);
    return {out};
  }
};

struct TruncFOpConversion
    : ElementwiseOpConversionBase<arith::TruncFOp, TruncFOpConversion> {
  using Base = ElementwiseOpConversionBase<arith::TruncFOp, TruncFOpConversion>;
  using Adaptor = typename Base::OpAdaptor;

  explicit TruncFOpConversion(LLVMTypeConverter &typeConverter,
                              ModuleAxisInfoAnalysis &axisAnalysisPass,
                              PatternBenefit benefit, bool nativeBf16Cvt)
      : Base(typeConverter, axisAnalysisPass, benefit),
        nativeBf16Cvt(nativeBf16Cvt) {}

  const bool nativeBf16Cvt;

  SmallVector<Value> createDestOps(arith::TruncFOp op, OpAdaptor adaptor,
                                   ConversionPatternRewriter &rewriter,
                                   Type elemTy, MultipleOperandsRange operands,
                                   Location loc) const {
    auto inElemTy = getElementType(op.getIn());
    auto outElemTy = getElementType(op.getOut());
    Value src = operands[0][0];
    // The bf16 helper takes an f32 input; wider sources fall through to a
    // bare fptrunc for mtcc to legalize.
    if (outElemTy.isBF16() && inElemTy.isF32())
      return {FpToFpOpConversion::convertFp32ToBf16(
          loc, rewriter, src, RoundingMode::RTNE, nativeBf16Cvt)};
    Value out = LLVM::FPTruncOp::create(rewriter, loc, elemTy, src);
    return {out};
  }
};

// Vectorize ordinary FP32 exp2 while retaining the scalar libdevice subnormal
// treatment. The per-kernel width is a backend option; short fragments retain
// the existing burst-2 path. Width one selects the generic scalar lowering.
// Explicit native mode uses the hardware's approximate/FTZ behavior instead.
struct Exp2OpConversionBurst2
    : ElementwiseOpConversionBase<math::Exp2Op, Exp2OpConversionBurst2> {
  using Base =
      ElementwiseOpConversionBase<math::Exp2Op, Exp2OpConversionBurst2>;
  using Base::Base;
  using Adaptor = typename Base::OpAdaptor;

  SmallVector<Value> createDestOps(math::Exp2Op op, Adaptor adaptor,
                                   ConversionPatternRewriter &rewriter,
                                   Type elemTy, MultipleOperandsRange operands,
                                   Location loc) const {
    unsigned width = 1;
    bool native = false;
    if (auto module = op->getParentOfType<ModuleOp>()) {
      if (auto attr =
              module->getAttrOfType<IntegerAttr>("musa.exp2_vector_width"))
        width = attr.getInt();
      if (auto attr = module->getAttrOfType<IntegerAttr>("musa.exp2_native"))
        native = attr.getInt() != 0;
    }
    if (width != 2 && width != 4)
      return {};
    unsigned resultWidth = width;
    if (operands.size() < width) {
      resultWidth = width = 2;
    }
    if (!elemTy.isF32() || operands.size() < resultWidth)
      return {};
    TritonLLVMOpBuilder b(loc, rewriter);
    auto vectorTy = vec_ty(f32_ty, width);
    Value input = b.undef(vectorTy);
    SmallVector<Value> conditions;
    for (unsigned i = 0; i < width; ++i) {
      Value x = operands[i % resultWidth][0];
      if (native) {
        input = b.insert_element(vectorTy, input, x, b.i32_val(i));
        continue;
      }
      Value bits = b.bitcast(x, i32_ty);
      Value subnormal =
          LLVM::ICmpOp::create(rewriter, loc, LLVM::ICmpPredicate::ugt, bits,
                               b.i32_val(-1023672320));
      Value adjusted = b.select(subnormal, b.fmul(x, b.f32_val(0.5)), x);
      input = b.insert_element(vectorTy, input, adjusted, b.i32_val(i));
      conditions.push_back(subnormal);
    }
    auto fnType = LLVM::LLVMFunctionType::get(vectorTy, {vectorTy});
    auto fn = appendOrGetExternFuncOp(
        rewriter, op,
        width == 4 ? "llvm.musa.exp2.f.bst4" : "llvm.musa.exp2.f.bst2", fnType);
    // These register-only hardware operations have no memory effects. The
    // target-independent LLVM used for middle-end optimization does not know
    // the SDK intrinsic IDs, so make the contract explicit before translation.
    // Otherwise calls become opaque memory barriers and inhibit scheduling.
    fn.setMemoryEffectsAttr(LLVM::MemoryEffectsAttr::get(
        rewriter.getContext(),
        SmallVector<LLVM::ModRefInfo>(6, LLVM::ModRefInfo::NoModRef)));
    fn.setNoUnwind(true);
    auto result = LLVM::createLLVMCallOp(rewriter, loc, fn, ValueRange{input})
                      .getResult();
    SmallVector<Value> output;
    for (unsigned i = 0; i < resultWidth; ++i) {
      Value y = b.extract_element(f32_ty, result, b.i32_val(i));
      output.push_back(native ? y : b.select(conditions[i], b.fmul(y, y), y));
    }
    return output;
  }
};

// Componentwise FP32 vectors retain the standard LLVM intrinsic semantics.
// No contraction/reassociation flags are changed. Scalar/short fragments use
// the existing lowering. This is independent of FP8 and attention.
template <typename Op>
struct Fp32VectorIntrinsic
    : ElementwiseOpConversionBase<Op, Fp32VectorIntrinsic<Op>> {
  using Base = ElementwiseOpConversionBase<Op, Fp32VectorIntrinsic<Op>>;
  using Base::Base;
  using Adaptor = typename Base::OpAdaptor;
  SmallVector<Value> createDestOps(Op op, Adaptor adaptor,
                                   ConversionPatternRewriter &rewriter,
                                   Type elemTy, MultipleOperandsRange operands,
                                   Location loc) const {
    auto module = op->template getParentOfType<ModuleOp>();
    auto attr = module ? module->template getAttrOfType<IntegerAttr>(
                             "musa.fp32_vector_width")
                       : IntegerAttr();
    if (!attr || attr.getInt() != 4 || !elemTy.isF32() || operands.size() < 4)
      return {};
    if constexpr (std::is_same_v<Op, arith::SIToFPOp>) {
      if (!operands[0][0].getType().isInteger(32))
        return {};
      TritonLLVMOpBuilder b(loc, rewriter);
      auto inputTy = vec_ty(i32_ty, 4);
      auto outputTy = vec_ty(f32_ty, 4);
      Value input = b.undef(inputTy);
      for (unsigned i = 0; i < 4; ++i)
        input = b.insert_element(inputTy, input, operands[i][0], b.i32_val(i));
      Value result = LLVM::SIToFPOp::create(rewriter, loc, outputTy, input);
      SmallVector<Value> output;
      for (unsigned i = 0; i < 4; ++i)
        output.push_back(b.extract_element(f32_ty, result, b.i32_val(i)));
      return output;
    }
    constexpr unsigned arity = std::is_same_v<Op, math::FmaOp> ? 3 : 2;
    StringRef symbol;
    if constexpr (std::is_same_v<Op, math::FmaOp>)
      symbol = "llvm.fma.v4f32";
    else if constexpr (std::is_same_v<Op, arith::MaxNumFOp>)
      symbol = "llvm.maxnum.v4f32";
    else
      symbol = "llvm.maximum.v4f32";
    TritonLLVMOpBuilder b(loc, rewriter);
    auto vectorTy = vec_ty(f32_ty, 4);
    SmallVector<Value> inputs;
    for (unsigned arg = 0; arg < arity; ++arg) {
      Value input = b.undef(vectorTy);
      for (unsigned i = 0; i < 4; ++i)
        input =
            b.insert_element(vectorTy, input, operands[i][arg], b.i32_val(i));
      inputs.push_back(input);
    }
    auto fn = appendOrGetExternFuncOp(
        rewriter, op, symbol,
        LLVM::LLVMFunctionType::get(vectorTy,
                                    SmallVector<Type>(arity, vectorTy)));
    auto result = LLVM::createLLVMCallOp(rewriter, loc, fn, inputs).getResult();
    SmallVector<Value> output;
    for (unsigned i = 0; i < 4; ++i)
      output.push_back(b.extract_element(f32_ty, result, b.i32_val(i)));
    return output;
  }
};

struct ExpOpConversionApprox
    : ElementwiseOpConversionBase<math::ExpOp, ExpOpConversionApprox> {
  using Base = ElementwiseOpConversionBase<math::ExpOp, ExpOpConversionApprox>;
  using Base::Base;
  using Adaptor = typename Base::OpAdaptor;

  SmallVector<Value> createDestOps(math::ExpOp op, Adaptor adaptor,
                                   ConversionPatternRewriter &rewriter,
                                   Type elemTy, MultipleOperandsRange operands,
                                   Location loc) const {
    if (getIntOrFloatOrPtrBitWidth(elemTy) != 32)
      return {};

    TritonLLVMOpBuilder b(loc, rewriter);
    constexpr double log2e = 1.4426950408889634;
    Value prod = b.fmul(f32_ty, operands[0][0], b.f32_val(log2e));
    return {math::Exp2Op::create(rewriter, loc, f32_ty, prod,
                                 adaptor.getAttributes().getValue())};
  }
};

} // namespace

void mlir::triton::MUSA::populateElementwiseOpToLLVMPatterns(
    LLVMTypeConverter &typeConverter, RewritePatternSet &patterns,
    ModuleAxisInfoAnalysis &axisInfoAnalysis, int computeCapability,
    bool enableFp8Burst2, bool enableVectorArithmetic,
    const TargetInfo &targetInfo, PatternBenefit benefit) {
  PatternBenefit priorityBenefit(benefit.getBenefit() + 1);
  // Pre-PH1 cannot select plain bf16 cvt ops and uses intrinsics instead.
  const bool nativeBf16Cvt = computeCapability >= 31;
  // Use higher priority than generic TritonGPU elementwise lowering so the
  // MUSA-specific FP/bfloat/math lowering is selected first.
  patterns.add<FDivOpConversion>(typeConverter, axisInfoAnalysis,
                                 priorityBenefit, nativeBf16Cvt);
  patterns.add<DivSIOpConversion>(typeConverter, axisInfoAnalysis,
                                  priorityBenefit);
  patterns.add<RemSIOpConversion>(typeConverter, axisInfoAnalysis,
                                  priorityBenefit);
#define POPULATE_OP(SRC_OP, DST_OP)                                            \
  patterns.add<ElementwiseOpConversion<SRC_OP, DST_OP>>(                       \
      typeConverter, axisInfoAnalysis, priorityBenefit)
  POPULATE_OP(arith::SubFOp, LLVM::FSubOp);
  POPULATE_OP(arith::AddFOp, LLVM::FAddOp);
  POPULATE_OP(arith::MulFOp, LLVM::FMulOp);
#undef POPULATE_OP
  patterns.add<ExtFOpConversion>(typeConverter, axisInfoAnalysis, benefit);
  patterns.add<TruncFOpConversion>(typeConverter, axisInfoAnalysis, benefit,
                                   nativeBf16Cvt);
  patterns.add<FPToSIOpConversion>(typeConverter, axisInfoAnalysis, benefit,
                                   nativeBf16Cvt);
  patterns.add<SIToFPOpConversion>(typeConverter, axisInfoAnalysis,
                                   enableVectorArithmetic ? priorityBenefit
                                                          : benefit,
                                   nativeBf16Cvt, enableVectorArithmetic);
  patterns.add<UIToFPOpConversion>(typeConverter, axisInfoAnalysis,
                                   priorityBenefit);
  patterns.add<FpToFpOpConversion>(typeConverter, axisInfoAnalysis,
                                   enableFp8Burst2, enableVectorArithmetic,
                                   benefit, nativeBf16Cvt);
  patterns.add<PreciseSqrtOpConversion>(typeConverter, axisInfoAnalysis,
                                        priorityBenefit);
  patterns.add<PreciseDivOpConversion>(typeConverter, axisInfoAnalysis,
                                       priorityBenefit);
  patterns.add<ExpOpConversionApprox>(typeConverter, axisInfoAnalysis,
                                      priorityBenefit);
  if (computeCapability >= 31)
    patterns.add<Exp2OpConversionBurst2>(typeConverter, axisInfoAnalysis,
                                         priorityBenefit);
  if (computeCapability >= 31)
    patterns.add<Fp32VectorIntrinsic<math::FmaOp>,
                 Fp32VectorIntrinsic<arith::MaxNumFOp>,
                 Fp32VectorIntrinsic<arith::MaximumFOp>,
                 Fp32VectorIntrinsic<arith::SIToFPOp>>(
        typeConverter, axisInfoAnalysis, priorityBenefit);
  mlir::triton::populateElementwiseOpToLLVMPatterns(
      typeConverter, patterns, axisInfoAnalysis, targetInfo, benefit);
  bool hwNanPropagationSupported = targetInfo.supportMaximumMinimum();
  mlir::triton::populateMinMaxFOpToLLVMPattern(
      typeConverter, patterns, axisInfoAnalysis, hwNanPropagationSupported,
      benefit);
  mlir::triton::populateClampFOpToLLVMPattern(
      typeConverter, patterns, axisInfoAnalysis, targetInfo, benefit);
}
