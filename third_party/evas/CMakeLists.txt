# Copyright 2025-     FlagOS Contributors
# SPDX-License-Identifier: MIT

set(EVAS_SOURCE_DIR "${CMAKE_CURRENT_SOURCE_DIR}")
set(EVAS_BINARY_DIR "${CMAKE_CURRENT_BINARY_DIR}")
include(cmake/FLIR.cmake)

include_directories(${EVAS_SOURCE_DIR}/include)
include_directories(${EVAS_BINARY_DIR}/include)
include_directories(${TRITON_SHARED_SOURCE_DIR}/include)
include_directories(${TRITON_SHARED_BINARY_DIR}/include)

add_subdirectory(include/evas/Dialect/Evas/IR)
add_subdirectory(include/evas/Dialect/Kernel/IR)
add_subdirectory(include/evas/Transform/Linalg)
add_subdirectory(lib/Dialect/Evas/IR)
add_subdirectory(lib/Dialect/Kernel/IR)
add_subdirectory(lib/Transform/Linalg)
add_subdirectory(lib/Transform/Triton)
add_subdirectory(lib/Conversion/UnstructuredMemory)
add_subdirectory(lib/Conversion/StructuredToMemref)
add_subdirectory(lib/Conversion/TritonToEvas)
if(FLAGTREE_BACKEND STREQUAL "evas")
  add_subdirectory(bin)
  add_subdirectory(test)
endif()

# Common/AMD CMake registers these targets for developer tools and tests.
function(evas_exclude_dev_targets)
  foreach(target PrintLoadStoreMemSpaces TritonAMDGPUTestAnalysis)
    if(TARGET ${target})
      set_target_properties(${target} PROPERTIES EXCLUDE_FROM_ALL TRUE)
    endif()
  endforeach()
endfunction()
cmake_language(DEFER DIRECTORY "${PROJECT_SOURCE_DIR}" CALL evas_exclude_dev_targets)

if(TRITON_BUILD_PYTHON_MODULE)
  add_triton_plugin(TritonEVAS ${EVAS_SOURCE_DIR}/triton_evas.cc
                    LINK_LIBS EvasIR EvasFrontend EvasTritonTransforms)
  target_link_libraries(TritonEVAS PRIVATE Python3::Module pybind11::headers)
endif()
