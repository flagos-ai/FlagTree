# Slim shared TLE transforms needed for FlagCX node-transfer fusion on MUSA.
# Avoids the full TritonTLETransforms library (NVWS / NVIDIA-only passes).

set(_TLE_TRANSFORMS_DIR
    ${CMAKE_SOURCE_DIR}/third_party/tle/dialect/lib/Transforms)

add_triton_library(TritonTLENodeTransferTransforms
  ${_TLE_TRANSFORMS_DIR}/TleFuseNodeRemoteTransfers.cpp
  ${_TLE_TRANSFORMS_DIR}/TleAddDistributedParams.cpp

  DEPENDS
  TritonTLETransformsIncGen
  TleTableGen
  TritonGPUTableGen
  TritonGPUAttrDefsIncGen
  ${TLE_TRITON_GPU_ATTR_DEPENDS}
  TritonGPUTypeInterfacesIncGen
  TritonGPUOpInterfacesIncGen

  LINK_LIBS PUBLIC
  TleIR
  TritonIR
  TritonGPUIR
  MLIRArithDialect
)

target_include_directories(TritonTLENodeTransferTransforms PUBLIC
  ${CMAKE_SOURCE_DIR}/third_party/tle/dialect/include
  ${CMAKE_SOURCE_DIR}/include
)
# mthreads LoadOp lacks flagtree_hints; skip that check in the shared fuse pass.
target_compile_definitions(TritonTLENodeTransferTransforms PRIVATE
  TRITON_MTHREADS_BACKEND=1)
