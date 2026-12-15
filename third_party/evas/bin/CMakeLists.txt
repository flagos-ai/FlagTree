# Copyright 2025-     FlagOS Contributors
# SPDX-License-Identifier: MIT

find_package(Threads REQUIRED)

add_llvm_executable(triton-opt triton-opt.cpp PARTIAL_SOURCES_INTENDED)
set_target_properties(triton-opt PROPERTIES
  RUNTIME_OUTPUT_DIRECTORY "${PROJECT_BINARY_DIR}/bin"
)
llvm_update_compile_flags(triton-opt)

get_property(dialect_libs GLOBAL PROPERTY MLIR_DIALECT_LIBS)
get_property(conversion_libs GLOBAL PROPERTY MLIR_CONVERSION_LIBS)

target_link_libraries(triton-opt PRIVATE
  EvasFrontend
  EvasLinalgTransforms
  EvasTritonTransforms
  TritonIR
  TritonGPUIR
  TritonGPUTransforms
  TritonNvidiaGPUTransforms
  TritonTransforms
  TensorViewIR
  TritonSharedAnalysis
  TritonToLinalg
  TritonToLinalgExperimental
  TritonToStructured
  TritonToUnstructured
  TritonArithToLinalg
  StructuredToMemref
  UnstructuredToMemref
  TritonPtrToMemref
  ReconcilePtrCasts
  ${dialect_libs}
  ${conversion_libs}
  MLIROptLib
  MLIRPass
  MLIRTransforms
  MLIRRegisterAllDialects
  MLIRRegisterAllPasses
  MLIRRegisterAllExtensions
  MLIRMemRefTransforms
  MLIRSparseTensorTransforms
  MLIRControlFlowTransforms
  MLIRTensorInferTypeOpInterfaceImpl
  Threads::Threads
)

mlir_check_all_link_libraries(triton-opt)
if(DEFINED _GCC11_LIBSTDCXX AND _GCC11_LIBSTDCXX)
  target_link_libraries(triton-opt PRIVATE "${_GCC11_LIBSTDCXX}")
endif()
