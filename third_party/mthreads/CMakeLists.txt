include_directories(${CMAKE_CURRENT_SOURCE_DIR})
include_directories(${CMAKE_CURRENT_BINARY_DIR})
include_directories(${CMAKE_CURRENT_SOURCE_DIR}/include)
include_directories(${CMAKE_CURRENT_BINARY_DIR}/include)
include_directories(${CMAKE_CURRENT_SOURCE_DIR}/musa/include)
include_directories(${CMAKE_CURRENT_BINARY_DIR}/musa/include)
include_directories(${CMAKE_CURRENT_SOURCE_DIR}/tle/dialect/include)
include_directories(${CMAKE_CURRENT_BINARY_DIR}/tle/dialect/include)
include_directories(${CMAKE_CURRENT_SOURCE_DIR}/tle/frontend/include)
include_directories(${CMAKE_CURRENT_BINARY_DIR}/tle/frontend/include)
if(FLAGTREE_MTHREADS_TLE)
  # The mthreads TLE frontend emits the backend-independent tle.pipe ops, but
  # the standalone TLE plugin is intentionally disabled for mthreads builds.
  # Build only the common TLE IR contract needed by the backend adapter.
  add_subdirectory(
    ${CMAKE_SOURCE_DIR}/third_party/tle/dialect/include/IR
    ${CMAKE_BINARY_DIR}/third_party/tle/dialect/include/IR)
  add_subdirectory(
    ${CMAKE_SOURCE_DIR}/third_party/tle/dialect/lib/IR
    ${CMAKE_BINARY_DIR}/third_party/tle/dialect/lib/IR)
  if(FLAGCX_ENABLED)
    # Slim FlagCX/distributed lowering only. The full shared TleToLLVM pulls in
    # NVIDIA TargetInfo / NVGPU tablegen that are incompatible with mthreads.
    include_directories(${CMAKE_SOURCE_DIR}/third_party/tle/dialect/include)
    include_directories(${CMAKE_BINARY_DIR}/third_party/tle/dialect/include)
    include_directories(${CMAKE_SOURCE_DIR}/third_party/mthreads/proton/Dialect/include)
    add_subdirectory(
      ${CMAKE_SOURCE_DIR}/third_party/tle/dialect/include/Transforms
      ${CMAKE_BINARY_DIR}/third_party/tle/dialect/include/Transforms)
    add_subdirectory(
      ${CMAKE_SOURCE_DIR}/third_party/tle/dialect/lib/Tools
      ${CMAKE_BINARY_DIR}/third_party/tle/dialect/lib/Tools)
    add_subdirectory(tle/dialect/lib/RemoteTransfer)
    add_subdirectory(tle/dialect/lib/Conversion/FlagCxToLLVM)
  endif()
  add_subdirectory(tle)
endif()
add_subdirectory(include)
add_subdirectory(lib)
add_subdirectory(musa)
if(TRITON_BUILD_PYTHON_MODULE)
  if(FLAGTREE_MTHREADS_TLE)
    set(_MTHREADS_TLE_PLUGIN_SOURCES
        ${CMAKE_CURRENT_SOURCE_DIR}/tle/dialect/triton_mthreads_tle.cc
        ${CMAKE_CURRENT_SOURCE_DIR}/tle/frontend/triton_mthreads_frontend.cc)
    if(FLAGCX_ENABLED)
      list(APPEND _MTHREADS_TLE_PLUGIN_SOURCES
           ${CMAKE_CURRENT_SOURCE_DIR}/tle/dialect/triton_mthreads_tle_flagcx.cc)
    endif()
    set(_MTHREADS_TLE_PLUGIN_LIBS
        MUSATLEIR MUSATLETransforms MUSATLEFrontendTransforms TleIR)
    set(_MTHREADS_TLE_PLUGIN_DEPS
        MUSATLETableGen
        MUSATLETransforms
        MUSATLEFrontendTransformsIncGen
        MUSATLEFrontendTransforms
        TleTableGen)
    if(FLAGCX_ENABLED)
      list(APPEND _MTHREADS_TLE_PLUGIN_LIBS TritonTLERemoteTransferTransforms)
      list(APPEND _MTHREADS_TLE_PLUGIN_DEPS TritonTLETransformsIncGen)
    endif()
  else()
    set(_MTHREADS_TLE_PLUGIN_SOURCES "")
    set(_MTHREADS_TLE_PLUGIN_LIBS "")
    set(_MTHREADS_TLE_PLUGIN_DEPS "")
  endif()
  add_triton_plugin(TritonMthreads ${CMAKE_CURRENT_SOURCE_DIR}/triton_mthreads.cc
                              ${_MTHREADS_TLE_PLUGIN_SOURCES}
                    LINK_LIBS TritonMUSAGPUToLLVM MTGPUToLLVM
                              TritonMUSAGPUTransforms
                              ${_MTHREADS_TLE_PLUGIN_LIBS}
                              MLIRMTVMToLLVMIRTranslation)
  add_dependencies(TritonMthreads
                   MUSATableGen
                   MUSAAttrDefsIncGen
                   ${_MTHREADS_TLE_PLUGIN_DEPS}
                   MTGPUTableGen
                   MTGPUTypesIncGen
                   MTGPUConversionPassIncGen
                   TritonMUSAGPUConversionPassIncGen
                   TritonMUSAGPUTransformsIncGen)
  target_link_libraries(TritonMthreads PRIVATE Python3::Module pybind11::headers)
endif()
add_subdirectory(bin)
