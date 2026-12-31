add_triton_ut(
  NAME TestOptimizeLDS
  SRCS OptimizeLDSTest.cpp FP8StoreAddressTest.cpp FP8ConsumerTest.cpp
  LIBS
    TritonAnalysis
    TritonIR
    TritonGPUIR
    TritonHCUGPUToLLVM
    MLIRUBToLLVM
    TritonHCUUtils
    TritonHCUAnalysis
    TritonHCUGPUTransforms
    TritonHCUGPUDialectToLLVM
)
