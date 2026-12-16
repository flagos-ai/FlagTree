add_triton_library(TleCommonIRToTTGIR
  CommonIRToTTGIR.cpp

  DEPENDS
  TleCommonIRToTTGIRPassIncGen

  LINK_LIBS PUBLIC
  MLIRArithDialect
  MLIRSCFDialect
  MLIRTransformUtils
  CommonIRIR
  TritonIR
  TritonGPUIR
)

if(FLAGTREE_BACKEND MATCHES "^(enflame|hcu|iluvatar|metax|mthreads|ppu)$")
  target_compile_definitions(TleCommonIRToTTGIR PRIVATE FLAGTREE_COMMON_IR_MASKED_COPY)
endif()

if(FLAGTREE_BACKEND STREQUAL "mthreads")
  target_compile_definitions(TleCommonIRToTTGIR PRIVATE FLAGTREE_COMMON_IR_MTHREADS)
endif()

if(FLAGTREE_BACKEND STREQUAL "metax")
  target_include_directories(TleCommonIRToTTGIR PRIVATE ${PROJECT_SOURCE_DIR}/third_party/metax/commonir/include)
endif()
