add_triton_library(TleDistributedToHIVM
  TleDistributedToHIVM.cpp

  DEPENDS
  TleDistributedToHIVMPassIncGen

  LINK_LIBS PUBLIC
  BiShengIRHIVMDialect
  TleIR
  TritonIR
  MLIRIR
  MLIRPass
  MLIRTransforms
  MLIRSupport
)
