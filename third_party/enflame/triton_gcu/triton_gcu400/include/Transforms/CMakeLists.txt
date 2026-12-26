
set(LLVM_TARGET_DEFINITIONS Passes.td)
# Passes.td includes Dialect/GCUWS/IR/GCUWSDialect.td; explicit file dep needed
# because depfiles are disabled and the TableGen *.td GLOB is non-recursive.
list(APPEND LLVM_TARGET_DEPENDS
  ${CMAKE_CURRENT_SOURCE_DIR}/../Dialect/GCUWS/IR/GCUWSDialect.td)
mlir_tablegen(Passes.h.inc -gen-pass-decls -name TritonGCUTransforms)
mlir_tablegen(Passes.capi.h.inc -gen-pass-capi-header --prefix TritonGCUTransforms)
mlir_tablegen(Passes.capi.cpp.inc -gen-pass-capi-impl --prefix TritonGCUTransforms)
add_mlir_doc(Passes TritonGCUTransformsPasses transforms/ -gen-pass-doc)

add_public_tablegen_target(TritonGCUTransformsPassIncGen_${arch})
