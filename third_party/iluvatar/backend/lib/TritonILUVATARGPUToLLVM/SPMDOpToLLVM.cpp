#include "Dialect/TritonILUVATARGPU/IR/Dialect.h"
#include "PatternTritonGPUOpToLLVM.h"
#include "TritonILUVATARGPUToLLVM/Utility.h"
#include "Utility.h"

using namespace mlir;

namespace {

struct GetNumProgramsOpConversion
    : public ConvertOpToLLVMPattern<triton::GetNumProgramsOp> {
  using ConvertOpToLLVMPattern::ConvertOpToLLVMPattern;

  LogicalResult
  matchAndRewrite(triton::GetNumProgramsOp op, OpAdaptor adaptor,
                  ConversionPatternRewriter &rewriter) const override {
    static constexpr mlir::gpu::Dimension dims[] = {mlir::gpu::Dimension::x,
                                                    mlir::gpu::Dimension::y,
                                                    mlir::gpu::Dimension::z};
    Location loc = op->getLoc();
    assert(op.getAxisAsInt() < 3);
    Value blockId =
        ::mlir::gpu::GridDimOp::create(rewriter, loc, dims[op.getAxisAsInt()]);
    rewriter.replaceOpWithNewOp<arith::TruncIOp>(op, i32_ty, blockId);
    return success();
  }
};

struct AluBarrierOpConversion
    : public ConvertOpToLLVMPattern<triton::iluvatargpu::AluBarrierOp> {
  using ConvertOpToLLVMPattern::ConvertOpToLLVMPattern;
  LogicalResult
  matchAndRewrite(triton::iluvatargpu::AluBarrierOp op, OpAdaptor adaptor,
                  ConversionPatternRewriter &rewriter) const override {
    LLVM::createLLVMIntrinsicCallOp(rewriter, op.getLoc(),
                                    "llvm.bi.sl.barrier.alu", {}, {});
    rewriter.eraseOp(op);
    return success();
  }
};

struct EmptyAsmRegInputsOpConversion
    : public ConvertOpToLLVMPattern<triton::iluvatargpu::EmptyAsmRegInputsOp> {
  using ConvertOpToLLVMPattern::ConvertOpToLLVMPattern;

  LogicalResult
  matchAndRewrite(triton::iluvatargpu::EmptyAsmRegInputsOp op,
                  OpAdaptor adaptor,
                  ConversionPatternRewriter &rewriter) const override {
    Location loc = op.getLoc();
    TritonLLVMOpBuilder b(loc, rewriter);
    auto elements = unpackLLElements(loc, adaptor.getValue(), rewriter);
    Type elemTy =
        cast<RankedTensorType>(op.getValue().getType()).getElementType();
    unsigned perRegister = 32 / elemTy.getIntOrFloatBitWidth();
    SmallVector<Value> packed;
    std::string constraints;
    for (unsigned i = 0; i < elements.size(); i += perRegister) {
      Value value = elements[i];
      if (perRegister > 1) {
        value = b.undef(vec_ty(elements[i].getType(), perRegister));
        for (unsigned j = 0; j < perRegister && i + j < elements.size(); ++j)
          value = b.insert_element(value, elements[i + j], b.i32_val(j));
      }
      packed.push_back(value);
      if (!constraints.empty())
        constraints += ',';
      // Append an input-only register constraint, not a read/write '+r'.
      constraints += 'r';
    }
    LLVM::InlineAsmOp::create(
        rewriter, loc, void_ty(op.getContext()), packed, "", constraints,
        /*has_side_effects=*/true, /*is_align_stack=*/false,
        LLVM::TailCallKind::None,
        LLVM::AsmDialectAttr::get(op.getContext(), LLVM::AsmDialect::AD_ATT),
        ArrayAttr());
    rewriter.eraseOp(op);
    return success();
  }
};

} // namespace

void mlir::triton::ILUVATAR::populateSPMDOpToLLVMPattern(
    LLVMTypeConverter &typeConverter, RewritePatternSet &patterns,
    PatternBenefit benefit) {
  patterns.add<GetNumProgramsOpConversion>(typeConverter, benefit);
  patterns.add<EmptyAsmRegInputsOpConversion>(typeConverter, benefit);
  patterns.add<AluBarrierOpConversion>(typeConverter, benefit);
}
