add_triton_library(TritonILUVATARUtils
  CommonUtils.cpp
  PipelinerUtility.cpp
  TleExplicitLayout.cpp

  LINK_LIBS PUBLIC
  MLIRAnalysis
  MLIRIR
  MLIRSCFDialect
  MLIRLLVMDialect
  TritonIR
  TritonGPUIR
)
