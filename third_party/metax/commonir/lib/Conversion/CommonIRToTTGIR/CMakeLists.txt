add_triton_library(MetaxCommonIRToTTGIR
  CommonIRSetLayout.cpp

  DEPENDS
  MetaxCommonIRToTTGIRPassIncGen

  LINK_LIBS PUBLIC
  MLIRArithDialect
  MLIRSCFDialect
  MLIRTransforms
  CommonIRIR
  CommonIRTransforms
  CommonIRToTritonGPU
  TritonIR
  TritonGPUIR
  TritonAnalysis
  TritonTools
)

# Layout planning uses TTGIR transforms. Keep it separate from the conversion
# library consumed by TritonToTritonGPU, which those transforms depend on.
add_triton_library(MetaxCommonIRLayouts
  CommonIRCoalesceAsyncCopy.cpp
  CommonIRLowerAsyncGroups.cpp
  CommonIROptimizeSharedLayouts.cpp
  DotLayoutPlanner.cpp

  DEPENDS
  MetaxCommonIRToTTGIRPassIncGen

  LINK_LIBS PUBLIC
  CommonIRTransforms
  MLIRAnalysis
  MLIRSCFDialect
  MLIRTransforms
  TritonGPUIR
  TritonGPUTransforms
  TritonAnalysis
  TritonTools
)
