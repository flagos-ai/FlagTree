add_triton_library(TritonToHFusion
  TritonToHFusion.cpp

  DEPENDS
    TritonToHFusionConversionPassIncGen

  LINK_LIBS
    BiShengIRAnnotationDialect
    BiShengIRHACCDialect
    BiShengIRHFusionDialect
    MLIRArithDialect
    MLIRMathDialect
    MLIRIR
    MLIRPass
    MLIRTransforms
    MLIRSupport
    TritonIR
)
