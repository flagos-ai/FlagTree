add_triton_library(TritonXPUTransforms
  AddDistributedParams.cpp
  Alloca.cpp
  AsyncLoadSchedule.cpp
  CoreTiling.cpp
  CreateGM2LM.cpp
  DtypeConvert.cpp
  InsertDeviceInit.cpp
  Legalize.cpp
  TLEDtypeConvert.cpp
  TLELegalize.cpp
  TLECoreTiling.cpp
  TLESharedMemAlloc.cpp
  TLEPipeline.cpp
  LoopGrid.cpp
  LoopInvariantStaging.cpp
  LowerPrint.cpp
  Mask.cpp
  OffsetAnalysis.cpp
  ScalarAnalysis.cpp
  SDNNActivation.cpp
  TileAnalysisPass.cpp
  TileDecidePass.cpp
  VectorizabilityAnalysisPass.cpp
  Normalize.cpp
  Vectorize.cpp
  MemoryAsync.cpp
  UnrollControl.cpp
  Interleave.cpp
  StoreControl.cpp
  OtherSim.cpp
  MemoryCache.cpp
  MemoryInplace.cpp
  FuncConvert.cpp
  CFToSCF.cpp
  LegalizeExternEW.cpp

  DEPENDS
  TritonXPUTransformsIncGen
  TritonXPUTableGen
  TritonXPUAttrDefsIncGen

  LINK_LIBS PUBLIC
  TritonXPUAnalysis
  MLIRControlFlowToSCF
)

target_include_directories(TritonXPUTransforms BEFORE PRIVATE
  ${PROJECT_SOURCE_DIR}/third_party/xpu/include
  ${PROJECT_BINARY_DIR}/third_party/xpu/include
)
