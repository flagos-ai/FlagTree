# [metax+CommonIR] Strip the global __TLE__ define: MetaX's own lowering is
# compiled against its fork's non-TLE headers.
remove_definitions(-D__TLE__)
list(REMOVE_ITEM LLVM_TABLEGEN_FLAGS -D__TLE__)

# The shared Triton core targets are created by FlagTreeOptions.cmake. Keep
# this backend CMake file focused on MetaX-only sources and plugins.
target_sources(TritonTools PRIVATE
  ${CMAKE_CURRENT_SOURCE_DIR}/spec_cpp/lib/Tools/SwizzleDumpUtils.cpp
)

if(FLAGTREE_COMMON_IR_ENABLED)
  add_subdirectory(commonir)
endif()

if(FLAGTREE_PLUGIN)
  set(PLUGIN_DIR "${Python3_SITELIB}/triton/_C")
elseif(EDITABLE_MODE)
  set(PLUGIN_DIR "${CMAKE_CURRENT_SOURCE_DIR}")
else()
  set(PLUGIN_DIR "$ENV{HOME}/.flagtree/${FLAGTREE_BACKEND}")
endif()

# flagtree tle distributed: FlagCX-backed primitives need the shared TLE IR
# (FlagCxOps), its tools and the slim FlagCx lowering, which the MetaX slim
# CommonIR path does not build. Non-FlagCX builds keep the previous surface.
if(FLAGCX_ENABLED AND FLAGTREE_TLE)
  # Two include styles are in play: "tle/dialect/include/IR/*.inc" (resolved via
  # ${PROJECT_*_DIR}/third_party from the top level) and "IR/Dialect.h" from
  # FlagcxUtils.h (resolved via the tle dialect include dir), so keep both. The
  # tablegen binary dirs must stay under third_party for the former.
  include_directories(${CMAKE_SOURCE_DIR}/third_party/tle/dialect/include)
  include_directories(${CMAKE_BINARY_DIR}/third_party/tle/dialect/include)
  add_subdirectory(${CMAKE_SOURCE_DIR}/third_party/tle/dialect/include/IR
                   ${CMAKE_BINARY_DIR}/third_party/tle/dialect/include/IR)
  add_subdirectory(${CMAKE_SOURCE_DIR}/third_party/tle/dialect/lib/IR
                   ${CMAKE_BINARY_DIR}/third_party/tle/dialect/lib/IR)
  add_subdirectory(${CMAKE_SOURCE_DIR}/third_party/tle/dialect/lib/Tools
                   ${CMAKE_BINARY_DIR}/third_party/tle/dialect/lib/Tools)
  # Defined here, not in plugin/lib: the wheel build only configures the
  # per-backend plugin tree under FLAGTREE_PLUGIN, yet nvidia's
  # TritonNVIDIAGPUToLLVM (built here) links FlagCxToLLVM whenever FLAGCX is on.
  add_subdirectory(plugin/lib/FlagCxToLLVM)
  # The slim TLE plugin is created later (flagtree_configure_tle_plugin runs after
  # the backend directories), so hand the bindings translation unit up through the
  # parent scope instead of appending sources to a target that does not exist yet.
  # This keeps the shared TLE sources free of backend paths: they consume the
  # variable only when a backend provides one.
  set(TLE_SLIM_FLAGCX_SOURCES
      "${CMAKE_CURRENT_SOURCE_DIR}/plugin/triton_metax_tle_flagcx.cc"
      PARENT_SCOPE)
endif()

if(TRITON_BUILD_PYTHON_MODULE)
  if(BUILD_MCTLE)
    include_directories(${CMAKE_CURRENT_SOURCE_DIR}/plugin)
    include_directories(${CMAKE_CURRENT_BINARY_DIR}/plugin)
    add_subdirectory(plugin/mctle)
  endif()

  if(FLAGTREE_PLUGIN)
    include_directories(plugin)
    add_subdirectory(plugin)
  else()
    find_library(BackendTritonPluginLib
      NAMES
        metaxTritonPlugin.so
      PATHS
        ${PLUGIN_DIR}
      REQUIRED
    )
    add_triton_plugin(TritonMetax
      SHARED_LIB ${BackendTritonPluginLib}
    )
    list(APPEND CMAKE_BUILD_RPATH "$ORIGIN")
    set(CMAKE_BUILD_RPATH "${CMAKE_BUILD_RPATH}" PARENT_SCOPE)
  endif()
endif()

if(BUILD_MCTLE)
  add_dependencies(TritonAnalysis McTleTableGen)
  # FlagPrism：generate MCTLE headers before compiling MetaX TritonGPUIR sources.
  add_dependencies(TritonGPUIR McTleTableGen)
  # FlagPrism end
  target_link_libraries(TritonToTritonGPU PUBLIC McTleIR)
endif()
