set(TritonGPUTransformsTleSources)
if(FLAGTREE_TLE)
  # MetaX CommonIR uses the slim frontend and does not generate TleTableGen.
  if(NOT (FLAGTREE_BACKEND STREQUAL "metax" AND FLAGTREE_COMMON_IR_ENABLED))
    list(APPEND TritonGPUTransformsTleSources
      ${CMAKE_SOURCE_DIR}/third_party/tle/dialect/lib/Transforms/EncodingRematerialization.cpp
    )
  endif()
  list(APPEND TritonGPUTransformsTleSources
    Pipeliner/TleWGMMAAnalysis.cpp
    Pipeliner/TleWGMMAUserPromisePipeline.cpp
  )
endif()

# The pass needs ttg.concat_dot_operand, which tablegen only emits when
# __FLAGTREE_CONCAT_DOT_OPERAND__ is defined (see cmake/FlagTreeOptions.cmake).
set(TritonGPUTransformsConcatDotOperandSources)
if(NOT FLAGTREE_BACKEND)
  list(APPEND TritonGPUTransformsConcatDotOperandSources
    ConcatDotOperand.cpp
  )
endif()

# The pass definition is only emitted by tablegen when
# __FLAGTREE_PIPELINE_ENHANCE__ is defined; both the define and this source
# list follow FLAGTREE_PIPELINE_ENHANCE (see cmake/FlagTreeOptions.cmake).
set(TritonGPUTransformsPipelineEnhanceSources)
if(FLAGTREE_PIPELINE_ENHANCE)
  list(APPEND TritonGPUTransformsPipelineEnhanceSources
    Pipeliner/MergeDuplicateLoads.cpp
  )
endif()

set(TritonGPUTransformsSharedMemoryHintSources ProcessSharedMemoryHint.cpp)
set(TritonGPUTransformsWarpSpecializationSources
  WarpSpecialization/AutomaticWarpSpecialization.cpp
  WarpSpecialization/PartitionLoops.cpp
)
set(TritonGPUTransformsBackendLibs
  NVWSIR
  NVWSTransforms
)
if(FLAGTREE_BACKEND STREQUAL "iluvatar")
  set(TritonGPUTransformsSharedMemoryHintSources)
  set(TritonGPUTransformsWarpSpecializationSources)
  set(TritonGPUTransformsBackendLibs TritonILUVATARUtils)
endif()

add_triton_library(TritonGPUTransforms
  AccelerateMatmul.cpp
  ${TritonGPUTransformsConcatDotOperandSources}
  ${TritonGPUTransformsSharedMemoryHintSources}
  Coalesce.cpp
  F32DotTC.cpp
  FuseNestedLoops.cpp
  CombineTensorSelectAndIf.cpp
  DecomposeScaledBlocked.cpp
  HoistTMEMAlloc.cpp
  ReduceDataDuplication.cpp
  OptimizeAccumulatorInit.cpp
  OptimizeDotOperands.cpp
  OptimizeThreadLocality.cpp
  Pipeliner/AssignLatencies.cpp
  Pipeliner/LowerLoops.cpp
  Pipeliner/MMAv5PipelineUtility.cpp
  Pipeliner/ScheduleLoops.cpp
  ${TritonGPUTransformsTleSources}
  ${TritonGPUTransformsPipelineEnhanceSources}
  Pipeliner/WGMMAPipeline.cpp
  Pipeliner/PipelineExpander.cpp
  Pipeliner/TestPipelineLowerLoop.cpp
  Pipeliner/SoftwarePipeliner.cpp
  Pipeliner/TMAStoresPipeline.cpp
  Pipeliner/MMAv5PipelineUtility.cpp
  Pipeliner/PipeliningUtility.cpp
  Pipeliner/Schedule.cpp
  Prefetch.cpp
  RemoveLayoutConversions.cpp
  ReorderInstructions.cpp
  CoalesceAsyncCopy.cpp
  Utility.cpp
  CoalesceUtils.cpp
  LayoutPropagationUtility.cpp
  ${TritonGPUTransformsWarpSpecializationSources}
  WarpSpecialization/Partition.cpp
  WarpSpecialization/OptimizePartitionWarps.cpp
  WarpSpecialization/PartitionBuilder.cpp
  WarpSpecialization/PartitionScheduling.cpp

  DEPENDS
  TritonGPUTransformsIncGen
  # flagtree: fix missing Triton dependency
  TritonTableGen
  TritonGPUTableGen
  TritonGPUAttrDefsIncGen
  TritonGPUCTAAttrIncGen
  TritonGPUTypeInterfacesIncGen
  TritonGPUOpInterfacesIncGen

  LINK_LIBS PUBLIC
  MLIRTransforms
  MLIRTransformUtils
  TritonAnalysis
  TritonIR
  TritonTransforms
  TritonGPUIR
  TritonNvidiaGPUIR
  ${TritonGPUTransformsBackendLibs}
  TritonToTritonGPU
  TritonInstrumentIR
  MLIRTransformUtils
)
