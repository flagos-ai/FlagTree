# Passes.h includes the PPUGPU dialect header and, with TLE, the TLE dialect
# header. Both pull in generated .inc headers, so those must be generated
# before this library compiles: a clean parallel build otherwise races them.
if(FLAGTREE_TLE)
  set(_TLE_DEPENDS TleTableGen)
else()
  set(_TLE_DEPENDS "")
endif()

add_triton_library(TritonPPUGPUTransforms
  AcceleratePPUMatmul.cpp
  AIULowering.cpp
  AutoAIUShared.cpp
  SplitDotKChunk.cpp
  TlePromoteAsyncLoadToAIU.cpp
  TleLowerPipe.cpp
  TleLowerTmaCopy.cpp

  DEPENDS
  TritonPPUGPUTransformsIncGen
  PPUGPUTableGen
  PPUGPUAttrDefsIncGen
  TritonGPUIR
  TritonNvidiaGPUIR
  ${_TLE_DEPENDS}

  LINK_LIBS PUBLIC
  TritonGPUIR
  TritonNvidiaGPUIR
  TritonPPUGPUIR
  MLIRSCFDialect
)

target_include_directories(TritonPPUGPUTransforms PUBLIC ${CMAKE_CURRENT_SOURCE_DIR}/../../include)
target_include_directories(TritonPPUGPUTransforms PUBLIC ${CMAKE_CURRENT_BINARY_DIR}/../../include)
