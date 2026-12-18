add_triton_library(TritonToHFusion
  TritonToHFusion.cpp
  LegalizeCastStorage.cpp

  DEPENDS
    TritonToHFusionConversionPassIncGen

  LINK_LIBS
    BiShengIRAnnotationDialect
    BiShengIRHACCDialect
    BiShengIRHFusionDialect
    MLIRArithDialect
    MLIRMathDialect
    MLIRSCFTransforms
    MLIRSCFDialect
    MLIRTensorDialect
    MLIRIR
    MLIRPass
    MLIRTransforms
    MLIRSupport
    TritonIR
    TritonTransforms
)
