#ifndef TRITON_METAX_COMMON_IR_SET_LAYOUT_H
#define TRITON_METAX_COMMON_IR_SET_LAYOUT_H

#include "mlir/IR/BuiltinOps.h"

namespace mlir {
class ConversionTarget;
class RewritePatternSet;
class TypeConverter;

namespace triton::metax {

void populateCommonIRTensorPatternsAndLegality(TypeConverter &typeConverter,
                                               RewritePatternSet &patterns,
                                               ConversionTarget &target);

// Apply explicit CommonIR layout hints and insert required conversions.
LogicalResult applyCommonIRLayoutHints(ModuleOp module);

} // namespace triton::metax
} // namespace mlir

#endif
