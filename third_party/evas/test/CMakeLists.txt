# Copyright 2025-     FlagOS Contributors
# SPDX-License-Identifier: MIT

set(LIT_SCRIPT "")
list(APPEND LIT_SCRIPT "import lit.llvm")
list(APPEND LIT_SCRIPT "config.CMAKE_CURRENT_BINARY_DIR='${CMAKE_CURRENT_BINARY_DIR}'")
list(APPEND LIT_SCRIPT "config.evas_tools_dir=r'$<TARGET_FILE_DIR:triton-opt>'")
list(APPEND LIT_SCRIPT "config.llvm_tools_dir=r'${LLVM_TOOLS_BINARY_DIR}'")
list(APPEND LIT_SCRIPT "lit.llvm.initialize(lit_config, config)")
list(APPEND LIT_SCRIPT "lit_config.load_config(config, '${CMAKE_CURRENT_SOURCE_DIR}/lit.cfg.py')")
list(JOIN LIT_SCRIPT "\n" LIT_SCRIPT)
file(GENERATE OUTPUT "${CMAKE_CURRENT_BINARY_DIR}/lit.site.cfg.py" CONTENT "${LIT_SCRIPT}\n")

if(LLVM_EXTERNAL_LIT)
  add_lit_testsuite(check-evas "Running EVAS compiler regression tests"
    ${CMAKE_CURRENT_BINARY_DIR}
    DEPENDS triton-opt)
endif()
