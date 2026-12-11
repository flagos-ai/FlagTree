# MetaX FlagCX / distributed TLE→LLVM lowering.
#
# Only the distributed subset of the shared TLE conversion is built: MetaX
# lowers tile ops through McTle/CommonIR, but tle.distributed_barrier,
# tle.remote and tle.signal need the shared FlagCx lowering. The full
# TleToLLVM library also drags in NVGPU tablegen and NVIDIA TargetInfo; the
# cluster/grid/submesh barrier spaces live in DistributedBarrierNVOpToLLVM.cpp
# which is simply not listed here, so no preprocessor switch is involved.

set(_TLE_TO_LLVM_DIR
    ${CMAKE_SOURCE_DIR}/third_party/tle/dialect/lib/Conversion/TleToLLVM)

# The target name must stay FlagCxToLLVM: third_party/nvidia's
# TritonNVIDIAGPUToLLVM (built for MetaX too) appends "FlagCxToLLVM" to its TLE
# libs whenever FLAGCX_ENABLED, and a missing target degrades into -lFlagCxToLLVM.
include_directories(${CMAKE_CURRENT_SOURCE_DIR})

add_triton_library(FlagCxToLLVM
    ${_TLE_TO_LLVM_DIR}/FlagCxOpToLLVM/FlagCxBarrierOpToLLVM.cpp
    ${_TLE_TO_LLVM_DIR}/FlagCxOpToLLVM/FlagCxSignalOpToLLVM.cpp
    ${_TLE_TO_LLVM_DIR}/FlagCxOpToLLVM/FlagCxOpToLLVM.cpp
    ${_TLE_TO_LLVM_DIR}/FlagCxOpToLLVM/GetLocalRankOpToLLVM.cpp
    ${_TLE_TO_LLVM_DIR}/FlagCxOpToLLVM/GetWorldRankOpToLLVM.cpp
    ${_TLE_TO_LLVM_DIR}/GetDeviceIdToFlagCX.cpp
    DistributedBarrierOpToLLVM.cpp
    ${_TLE_TO_LLVM_DIR}/SignalOpToLLVM.cpp
    # tle.remote_pointers / tle.local_pointers. The remote pattern does not use
    # the target info, and the NVIDIA-only cluster pointer mapping stays in its
    # NVVM branch, which needs the NVVM dialect library linked.
    ${_TLE_TO_LLVM_DIR}/LocalPointersOpToLLVM.cpp

    DEPENDS
    TleTableGen
    TritonGPUTableGen
    TritonGPUAttrDefsIncGen
    ${TLE_TRITON_GPU_ATTR_DEPENDS}
    TritonGPUTypeInterfacesIncGen
    TritonGPUOpInterfacesIncGen
    TleTools

    LINK_LIBS PUBLIC
    TleIR
    TleTools
    MLIRNVVMDialect
)
