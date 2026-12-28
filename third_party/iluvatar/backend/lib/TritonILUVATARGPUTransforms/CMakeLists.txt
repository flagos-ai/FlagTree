add_triton_library(TritonILUVATARGPUTransforms
  CorexSmeTile.cpp
  SmeLoad.cpp
  HoistLayoutConversions.cpp
  ReorderInstructions.cpp
  OptimizeEpilogue.cpp
  MMAReduceThreadLocality.cpp
  ChainDotKRotate.cpp
  FAPipeline.cpp
  AccelerateMatmul.cpp
  UpdateAsyncWaitCount.cpp

  DEPENDS
  TritonILUVATARGPUTransformsIncGen
  TritonGPUIR

  LINK_LIBS PUBLIC
  TritonILUVATARGPUIR
)

target_include_directories(TritonILUVATARGPUTransforms PUBLIC ${CMAKE_CURRENT_SOURCE_DIR}/../../include)
target_include_directories(TritonILUVATARGPUTransforms PUBLIC ${CMAKE_CURRENT_BINARY_DIR}/../../include)
