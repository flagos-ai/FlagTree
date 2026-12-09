# TritonGPUIR reads FLIR hints. Its consumers also use the MetaX async-group header.
target_include_directories(TritonGPUIR
  PRIVATE ${PROJECT_SOURCE_DIR}/third_party/flir/include
  INTERFACE ${CMAKE_CURRENT_SOURCE_DIR}/include)

add_subdirectory(${PROJECT_SOURCE_DIR}/third_party/flir/lib/Conversion/CommonIRToTritonGPU
  ${PROJECT_BINARY_DIR}/third_party/flir/lib/Conversion/CommonIRToTritonGPU)
add_subdirectory(include/triton/Conversion/CommonIRToTTGIR
  ${PROJECT_BINARY_DIR}/include/triton/Conversion/CommonIRToTTGIR)
add_subdirectory(lib/Conversion/CommonIRToTTGIR)
target_link_libraries(TritonToTritonGPU PUBLIC MetaxCommonIRToTTGIR)
