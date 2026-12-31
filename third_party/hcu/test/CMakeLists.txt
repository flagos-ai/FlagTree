add_subdirectory(lib)

if(COMMAND configure_lit_site_cfg)
  configure_lit_site_cfg(
    ${CMAKE_CURRENT_SOURCE_DIR}/lit.site.cfg.py.in
    ${CMAKE_CURRENT_BINARY_DIR}/lit.site.cfg.py
    MAIN_CONFIG ${CMAKE_CURRENT_SOURCE_DIR}/lit.cfg.py
  )

  # The HCU tools are defined after this directory.
  function(hcu_add_lit_tests)
    if(TARGET triton-opt AND COMMAND add_lit_testsuite)
      get_directory_property(test_dir DIRECTORY "${CMAKE_CURRENT_FUNCTION_LIST_DIR}" BINARY_DIR)
      add_lit_testsuite(check-triton-hcu-lit-tests "Running the Triton HCU regression tests"
        "${test_dir}" DEPENDS triton-opt)
    endif()
  endfunction()

  cmake_language(DEFER DIRECTORY "${CMAKE_SOURCE_DIR}" CALL hcu_add_lit_tests)
endif()
