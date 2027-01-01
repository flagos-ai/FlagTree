add_library(TritonXPUAnalysisSDNN STATIC IMPORTED)
set(_sdnn_analysis "${XPU_SDNN_ROOT}/lib/Analysis/SDNN/libTritonXPUAnalysisSDNN.a")
if(NOT XPU_SDNN_PACKAGE_DIR)
  set(_sdnn_analysis "${CMAKE_CURRENT_SOURCE_DIR}/SDNN/libTritonXPUAnalysisSDNN.a")
endif()
set_target_properties(TritonXPUAnalysisSDNN PROPERTIES
    IMPORTED_LOCATION "${_sdnn_analysis}"
)

add_mlir_library(TritonXPUAnalysis
  MaskAnalysis.cpp
  OpFoldResultUtils.cpp
  PtrAnalysis.cpp
  StructuredIdAnalysis.cpp
  UseAnalysis.cpp
  Utility.cpp
  ../ScalarAnalysis.cpp
  ../TileAnalysis.cpp
  ../TileDecision.cpp
  ../VectorizabilityAnalysis.cpp

  DEPENDS
  # Utility and tiling headers also use the core and GPU IR declarations.
  TritonTableGen
  TritonGPUTableGen
  TritonGPUAttrDefsIncGen
  TritonGPUCTAAttrIncGen
  TritonGPUTypeInterfacesIncGen
  TritonGPUOpInterfacesIncGen
  # Dialect.h includes the XPU attribute-interface declarations.
  TritonXPUAttrDefsIncGen
  TritonXPUTableGen
)

target_link_libraries(TritonXPUAnalysis PRIVATE TritonXPUAnalysisSDNN)
