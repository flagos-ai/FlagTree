# The launch_kernel_runner CLI builds two ways:
#   * standalone:
#       cmake -S . -B build -DCMAKE_PREFIX_PATH=<rhino-launch-kernel install prefix>
#       cmake --build build
#   * as part of the RPU backend build, via -DRPU_BUILD_LAUNCH_RUNNER=ON
#       (declared in ../../CMakeLists.txt).
# When pulled in with add_subdirectory the parent project has already configured
# CMake, so the project() scaffolding below only runs for the standalone build.
# Either way, point RPU_LK_RUNNER at the resulting launch_kernel_runner.
if(CMAKE_CURRENT_SOURCE_DIR STREQUAL CMAKE_SOURCE_DIR)
  cmake_minimum_required(VERSION 3.10)
  project(rpu_launch_runner CXX)
  set(CMAKE_CXX_STANDARD 17)
  set(CMAKE_CXX_STANDARD_REQUIRED ON)
  set(CMAKE_POSITION_INDEPENDENT_CODE ON)
endif()

# Some board environments expose the SDK through its runtime library directory.
file(TO_CMAKE_PATH "$ENV{LD_LIBRARY_PATH}" _rhino_launch_libdirs)
find_package(rhino_launch 1.0 CONFIG REQUIRED
    PATHS ${_rhino_launch_libdirs} PATH_SUFFIXES cmake/rhino_launch)

# rhino_launch transitively depends on libHxil.so + librpu_api.so. Link the
# system-installed versions (the vendor's real device libraries), not any
# build-tree stubs, otherwise RpuInit fails at runtime.
add_executable(launch_kernel_runner launch_kernel_runner.cc)
add_executable(profile_runner profile_runner.cc)
get_target_property(_rhino_launch_location rhino_launch::rhino_launch IMPORTED_LOCATION)
if(NOT _rhino_launch_location)
  get_target_property(_rhino_launch_location rhino_launch::rhino_launch IMPORTED_LOCATION_RELEASE)
endif()
if(_rhino_launch_location)
  get_filename_component(_rhino_launch_libdir "${_rhino_launch_location}" DIRECTORY)
elseif(CMAKE_PREFIX_PATH)
  list(GET CMAKE_PREFIX_PATH 0 _rhino_launch_prefix)
  set(_rhino_launch_libdir "${_rhino_launch_prefix}/lib")
endif()

foreach(runner launch_kernel_runner profile_runner)
  target_compile_features(${runner} PRIVATE cxx_std_17)
  target_link_libraries(${runner}
      PRIVATE rhino_launch::rhino_launch Hxil rpu_api pthread)
  if(_rhino_launch_libdir)
    set_target_properties(${runner} PROPERTIES
        BUILD_RPATH "${_rhino_launch_libdir}"
        INSTALL_RPATH "${_rhino_launch_libdir}")
  endif()
endforeach()

option(RPU_BUILD_TLE_LAUNCHER "Build the native TLE DDR launcher" OFF)
if(RPU_BUILD_TLE_LAUNCHER)
  find_program(RPU_TLE_HXCC NAMES hxcc HINTS "$ENV{HXCC_ROOT}/bin")
  if(NOT RPU_TLE_HXCC)
    message(FATAL_ERROR "An Hxcc toolchain is required for the native TLE launcher")
  endif()
  set(_tle_transport "${CMAKE_CURRENT_SOURCE_DIR}/tle_transfer_packet.rc")
  set(_tle_upload "${CMAKE_CURRENT_BINARY_DIR}/tle_packet_upload.ref")
  set(_tle_download "${CMAKE_CURRENT_BINARY_DIR}/tle_packet_download.ref")
  add_custom_command(
      OUTPUT "${_tle_upload}" "${_tle_download}"
      COMMAND "${RPU_TLE_HXCC}" -x rpu -std=c++17 -O2 -DRPU_TLE_UPLOAD
              -c "${_tle_transport}" -o "${_tle_upload}"
      COMMAND "${RPU_TLE_HXCC}" -x rpu -std=c++17 -O2
              -c "${_tle_transport}" -o "${_tle_download}"
      DEPENDS "${_tle_transport}" "${RPU_TLE_HXCC}"
      VERBATIM)
  add_custom_target(rpu_tle_transport DEPENDS "${_tle_upload}" "${_tle_download}")
  add_library(rpu_tle_launcher SHARED tle_launcher.cc)
  target_compile_features(rpu_tle_launcher PRIVATE cxx_std_17)
  target_link_libraries(rpu_tle_launcher
      PRIVATE rhino_launch::rhino_launch Hxil rpu_api pthread)
  add_dependencies(rpu_tle_launcher rpu_tle_transport)
  if(_rhino_launch_libdir)
    set_target_properties(rpu_tle_launcher PROPERTIES
        BUILD_RPATH "${_rhino_launch_libdir}")
  endif()
endif()
