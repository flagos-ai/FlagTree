add_triton_library(TritonPPUGPUIR
  Dialect.cpp
  AIULayout.cpp

  DEPENDS
  TritonPPUGPUTableGen
  TritonPPUGPUAttrDefsIncGen

  LINK_LIBS PUBLIC
  MLIRLLVMDialect
  TritonIR
  TritonGPUIR
)
