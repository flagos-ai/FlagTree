# A stale prebuilt with the by-reference ABI links on Linux but fails on
# Python import. Check the object also when invoking CMake without setup.py.
set(sdnn_lowering "${CMAKE_CURRENT_SOURCE_DIR}/TritonSDNNToLLVM.cpp.o")
if(CMAKE_NM AND EXISTS "${sdnn_lowering}")
  set_property(DIRECTORY APPEND PROPERTY CMAKE_CONFIGURE_DEPENDS "${sdnn_lowering}")
  execute_process(COMMAND "${CMAKE_NM}" -u -C "${sdnn_lowering}"
                  OUTPUT_VARIABLE sdnn_imports RESULT_VARIABLE sdnn_nm_status)
  if(NOT sdnn_nm_status EQUAL 0)
    message(FATAL_ERROR "Cannot read SDNN object ${sdnn_lowering}")
  endif()
  if(sdnn_imports MATCHES "mlir::LLVM::XPU::createDeviceCall[(][^\n]*mlir::ValueRange&")
    message(FATAL_ERROR
      "Stale SDNN createDeviceCall ABI in ${sdnn_lowering}. "
      "Reinstall the xpu-sdnn-objects version pinned in python/setup_tools/utils/xpu.py.")
  endif()
endif()

add_xpu_sdnn_object(TritonSDNNToLLVM
  ${CMAKE_CURRENT_SOURCE_DIR}/TritonSDNNToLLVM.cpp.o
  ${CMAKE_CURRENT_SOURCE_DIR}/TritonSDNNToLLVMPass.cpp.o
  ${CMAKE_CURRENT_SOURCE_DIR}/Utility.cpp.o

  LINK_LIBS
  MLIRIR
  MLIRPass
  TritonXPUAnalysis
  TritonIR
  TritonSDNNIR
  TritonSDNNTransforms
  MLIRAffineToStandard
  MLIRTargetLLVMIRImport
)
