add_triton_library(TleDistributedToHIVM
  TleDistributedToHIVM.cpp

  DEPENDS
  TleDistributedToHIVMPassIncGen

  LINK_LIBS PUBLIC
  BiShengIRHIVMDialect
  BiShengIRHACCDialect
  TleIR
  TritonIR
  MLIRArithDialect
  MLIRFuncDialect
  MLIRIR
  MLIRPass
  MLIRTransforms
  MLIRSupport
)
