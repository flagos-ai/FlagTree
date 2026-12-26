# Global Triton build configuration shared by kurama and flagtree.
# kurama includes this from its root CMakeLists.txt; flagtree includes it from
# the top-level enflame CMakeLists.txt. Keep this file byte-identical in both
# trees.

# TRITON_VERSION: upstream Triton version selector (e.g. 35/36/37/38).
# Configure-time only: pass -DTRITON_VERSION=<value>. Cached so the build and
# package stages, which run as separate cmake invocations, see the value this
# configure resolved.
set(TRITON_VERSION "36" CACHE STRING
  "Triton version to build against (e.g. 35, 36, 37, 38)")
#unify TRITON_VERSION, remove dot; write the normalized form back to the cache
string(REPLACE "." "" _triton_version "${TRITON_VERSION}")
set(TRITON_VERSION "${_triton_version}" CACHE STRING
  "Triton version to build against (e.g. 35, 36, 37, 38)" FORCE)
message(STATUS "TRITON_VERSION = ${TRITON_VERSION}")
set(TRITON_VERDIR "triton${TRITON_VERSION}")

# TARGET_PROFILE: build profile (e.g. default/gcu300_legacy/gcu300).
# Configure-time only: pass -DTARGET_PROFILE=<value>. Cached for the same reason.
set(TARGET_PROFILE "default" CACHE STRING "Build profile (e.g. default, gcu400)")

# Emit the VERSION file (read at runtime by the python backend's
# _triton_version()) into the build dir. Packaging copies it next to the backend
# module. Written under bin/ to match the binaries' output directory.
# copy_if_different preserves mtime when content is unchanged (wheel DEPENDS).
execute_process(
  COMMAND git rev-parse HEAD
  WORKING_DIRECTORY "${CMAKE_CURRENT_LIST_DIR}"
  OUTPUT_VARIABLE _triton_global_commit
  OUTPUT_STRIP_TRAILING_WHITESPACE
  ERROR_QUIET)
if(NOT _triton_global_commit)
  set(_triton_global_commit "unknown")
endif()
file(MAKE_DIRECTORY "${CMAKE_BINARY_DIR}/bin")
set(_triton_global_version_file "${CMAKE_BINARY_DIR}/bin/VERSION")
set(_triton_global_version_tmp "${_triton_global_version_file}.tmp")
file(WRITE "${_triton_global_version_tmp}"
  "COMMIT=${_triton_global_commit}\nTRITON_VERSION=${TRITON_VERSION}\nTARGET_PROFILE=${TARGET_PROFILE}\n")
execute_process(
  COMMAND ${CMAKE_COMMAND} -E copy_if_different
          "${_triton_global_version_tmp}" "${_triton_global_version_file}"
  RESULT_VARIABLE _triton_global_version_rc)
file(REMOVE "${_triton_global_version_tmp}")
if(NOT _triton_global_version_rc EQUAL 0)
  message(FATAL_ERROR "triton_global: failed to update ${_triton_global_version_file}")
endif()
