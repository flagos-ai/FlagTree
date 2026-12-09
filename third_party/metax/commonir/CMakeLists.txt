# TritonGPUIR reads FLIR layout hints.
target_include_directories(TritonGPUIR PRIVATE ${PROJECT_SOURCE_DIR}/third_party/flir/include)

add_subdirectory(${PROJECT_SOURCE_DIR}/third_party/flir/lib/Conversion/CommonIRToTritonGPU
  ${PROJECT_BINARY_DIR}/third_party/flir/lib/Conversion/CommonIRToTritonGPU)
add_subdirectory(include/triton/Conversion/CommonIRToTTGIR
  ${PROJECT_BINARY_DIR}/include/triton/Conversion/CommonIRToTTGIR)
add_subdirectory(lib/Conversion/CommonIRToTTGIR)
target_include_directories(MetaxCommonIRToTTGIR PUBLIC ${CMAKE_CURRENT_SOURCE_DIR}/include)
target_link_libraries(TritonToTritonGPU PUBLIC MetaxCommonIRToTTGIR)
