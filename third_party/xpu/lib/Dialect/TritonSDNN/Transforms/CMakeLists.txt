# The pinned 0.3.6.9.2 package and the new package have distinct pass sets.
# Keep validation strict for both, including a partially updated installation.
set(_transform_dir "${XPU_SDNN_ROOT}/lib/Dialect/TritonSDNN/Transforms")
if(EXISTS "${_transform_dir}/CombinePatternsArch5.cpp.o")
  set(_versioned_passes CombinePatternsArch5 FlattenMxScale LowerDotScaled
      MxTmLayout EventColoring EWLiteScheduling FuseMmaVectorBias RemoveDsOp
      StructuredIds InjectDMAFormat MxScaleLayout)
else()
  set(_versioned_passes MergeLoopDma ManualIssue UniformGatherBroadcast)
endif()
list(TRANSFORM _versioned_passes PREPEND "${CMAKE_CURRENT_SOURCE_DIR}/")
list(TRANSFORM _versioned_passes APPEND ".cpp.o")

add_xpu_sdnn_object(TritonSDNNTransforms
  ${CMAKE_CURRENT_SOURCE_DIR}/TritonSDNNConversion.cpp.o
  ${CMAKE_CURRENT_SOURCE_DIR}/Bufferize.cpp.o
  ${CMAKE_CURRENT_SOURCE_DIR}/ConvertType.cpp.o
  ${CMAKE_CURRENT_SOURCE_DIR}/DSACopy.cpp.o
  ${CMAKE_CURRENT_SOURCE_DIR}/EWActTable.cpp.o
  ${CMAKE_CURRENT_SOURCE_DIR}/Legalize.cpp.o
  ${CMAKE_CURRENT_SOURCE_DIR}/LegalizePatterns.cpp.o
  ${CMAKE_CURRENT_SOURCE_DIR}/MergeExternEW.cpp.o
  ${CMAKE_CURRENT_SOURCE_DIR}/CombinePatterns.cpp.o
  ${CMAKE_CURRENT_SOURCE_DIR}/CombineBefore.cpp.o
  ${CMAKE_CURRENT_SOURCE_DIR}/ResolveLayoutConflict.cpp.o
  ${CMAKE_CURRENT_SOURCE_DIR}/FusePtrBitcastRetype.cpp.o
  ${_versioned_passes}
  ${CMAKE_CURRENT_SOURCE_DIR}/SdnnArchSpecArch3.cpp.o
  ${CMAKE_CURRENT_SOURCE_DIR}/WrapFallbackCompute.cpp.o
  ${CMAKE_CURRENT_SOURCE_DIR}/HoistDS.cpp.o
  ${CMAKE_CURRENT_SOURCE_DIR}/HoistIfBuffer.cpp.o
  ${CMAKE_CURRENT_SOURCE_DIR}/TransposeMMA.cpp.o
  ${CMAKE_CURRENT_SOURCE_DIR}/TransposeEW.cpp.o
  ${CMAKE_CURRENT_SOURCE_DIR}/LoopGrid.cpp.o
  ${CMAKE_CURRENT_SOURCE_DIR}/LoopUnroll.cpp.o
  ${CMAKE_CURRENT_SOURCE_DIR}/CoprocessorInterleaving.cpp.o
  ${CMAKE_CURRENT_SOURCE_DIR}/Pipeline.cpp.o
  ${CMAKE_CURRENT_SOURCE_DIR}/MultipleBuffer.cpp.o
  ${CMAKE_CURRENT_SOURCE_DIR}/HoistLoopInvariantDma.cpp.o
  ${CMAKE_CURRENT_SOURCE_DIR}/FuseReluActivation.cpp.o
  ${CMAKE_CURRENT_SOURCE_DIR}/EliminateMmaAccZero.cpp.o
  ${CMAKE_CURRENT_SOURCE_DIR}/OptimizeRcLayout.cpp.o
  ${CMAKE_CURRENT_SOURCE_DIR}/LowerRcSubview.cpp.o
  ${CMAKE_CURRENT_SOURCE_DIR}/KLoopAccModification.cpp.o
  ${CMAKE_CURRENT_SOURCE_DIR}/Utility.cpp.o
  ${CMAKE_CURRENT_SOURCE_DIR}/SchedulePrintOp.cpp.o
  ${CMAKE_CURRENT_SOURCE_DIR}/StripAllOp.cpp.o

  LINK_LIBS
  TritonIR
  TritonSDNNIR
  MLIRTransformUtils
  MLIRLinalgTransformOps
  MLIRLinalgTransforms
  MLIRLinalgDialect
  MLIRControlFlowDialect
  MLIRControlFlowTransforms
  MLIRSCFDialect
  MLIRSCFTransforms
  MLIRArithDialect
  MLIRArithTransforms
  MLIRArithValueBoundsOpInterfaceImpl
  MLIRAffineDialect
  MLIRAffineTransforms
  MLIRTensorDialect
  MLIRTensorTransforms
  MLIRTensorInferTypeOpInterfaceImpl
  MLIRBufferizationDialect
  MLIRBufferizationTransforms
  MLIRMemRefDialect
  MLIRMemRefTransforms
)
