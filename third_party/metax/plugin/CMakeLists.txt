include_directories(${CMAKE_CURRENT_SOURCE_DIR}/include)
include_directories(${CMAKE_CURRENT_SOURCE_DIR}/lib)
include_directories(${CMAKE_CURRENT_BINARY_DIR}/include)
add_subdirectory(include)
add_subdirectory(lib)
if(TRITON_BUILD_PYTHON_MODULE)
  # FlagCx lowering patterns only; the frontend bindings live in libtriton
  # (see third_party/metax/CMakeLists.txt) so they share ir::getBuilderClass().
  set(_METAX_PLUGIN_EXTRA_LIBS "")
  if(FLAGCX_ENABLED AND TARGET FlagCxToLLVM)
    list(APPEND _METAX_PLUGIN_EXTRA_LIBS FlagCxToLLVM TleIR TleTools)
  endif()

  # Compile the MetaX passes straight into libtriton (object form). The MACA
  # dialect is a static library hidden behind --exclude-libs, so a separately
  # linked metaxTritonPlugin.so cannot satisfy libtriton's MACA references.
  add_triton_plugin(TritonMETAX ${CMAKE_CURRENT_SOURCE_DIR}/triton_metax.cc
    LINK_LIBS TritonMETAXGPUToLLVM MLIRMACADialect MLIRGPUToMACATransforms
              ${_METAX_PLUGIN_EXTRA_LIBS}
  )
  add_library(metaxTritonPlugin SHARED
    ${CMAKE_CURRENT_SOURCE_DIR}/triton_metax.cc
  )
  set_target_properties(metaxTritonPlugin PROPERTIES
    PREFIX ""
    LIBRARY_OUTPUT_DIRECTORY ${CMAKE_BINARY_DIR}/lib
    POSITION_INDEPENDENT_CODE ON
  )
  set_target_properties(metaxTritonPlugin PROPERTIES
    LINK_FLAGS "-Wl,--exclude-libs,ALL"
  )
  add_dependencies(metaxTritonPlugin
    TritonMETAXGPUToLLVM
    TritonMETAXGPUTransforms
    MLIRMACADialect
    MLIRGPUToMACATransforms
  )
  target_sources(metaxTritonPlugin PRIVATE
    $<TARGET_OBJECTS:TritonMETAXGPUToLLVM>
    $<TARGET_OBJECTS:TritonMETAXGPUTransforms>
  )
  target_link_libraries(metaxTritonPlugin PRIVATE
    ${_METAX_PLUGIN_EXTRA_LIBS}
    $<TARGET_FILE:MLIRMACADialect>
    $<TARGET_FILE:MLIRGPUToMACATransforms>
    Python3::Module
    pybind11::headers
  )
endif()
