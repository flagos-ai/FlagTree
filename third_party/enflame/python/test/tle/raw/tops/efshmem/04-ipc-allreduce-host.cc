// Copyright 2026 Enflame. All Rights Reserved.
// TLE-Raw TOPS Backend: IPC all-reduce -- host side.
//
// Port of tutorials/tle/raw/nvshmem/04-cuda-ipc-allreduce/allreduce-host.cu.
//
// TOPS has a native IPC API (topsIpcGetMemHandle / topsIpcOpenMemHandle /
// topsIpcCloseMemHandle), so this is the same design as the CUDA version:
// export a handle for an allocation, exchange it over torch.distributed, open
// it on the peers, and hand the resulting pointers to the kernel as an int64
// table. The exported `tle_ipc_*` names are kept identical so the Python side
// stays a line-for-line port.

#include <tops/tops_runtime.h>
#include <tops_runtime.h>

#include <cstddef>
#include <cstdint>
#include <cstring>

namespace {

constexpr int kMaxBlocks = 36;
constexpr int kMaxRanks = 8;

struct Signal {
  alignas(128) uint32_t start[kMaxBlocks][kMaxRanks];
  alignas(128) uint32_t end[kMaxBlocks][kMaxRanks];
  alignas(128) uint32_t epoch[kMaxBlocks];
};

int as_int(topsError_t result) { return static_cast<int>(result); }

} // namespace

extern "C" size_t tle_ipc_handle_size() { return sizeof(topsIpcMemHandle_t); }

extern "C" size_t tle_ipc_signal_size() { return sizeof(Signal); }

extern "C" int tle_ipc_allocate(void **pointer, unsigned char *handle,
                                size_t bytes) {
  void *allocation = nullptr;
  // topsMalloc() memory cannot be opened by a process whose GCU is a different
  // card ("IpcOpenMemHandle Out of Memory"), even with peer access enabled.
  // Allocating host-accessible (topsMallocHostAccessable) makes the mapping
  // openable across cards -- this is what efshmem's own symmetric heap does.
  topsError_t result =
      topsExtMallocWithFlags(&allocation, bytes, topsMallocHostAccessable);
  if (result != topsSuccess) {
    return as_int(result);
  }

  result = topsMemset(allocation, 0, bytes);
  if (result != topsSuccess) {
    topsFree(allocation);
    return as_int(result);
  }
  result = topsDeviceSynchronize();
  if (result != topsSuccess) {
    topsFree(allocation);
    return as_int(result);
  }

  topsIpcMemHandle_t ipc_handle;
  result = topsIpcGetMemHandle(&ipc_handle, allocation);
  if (result != topsSuccess) {
    topsFree(allocation);
    return as_int(result);
  }

  std::memcpy(handle, &ipc_handle, sizeof(ipc_handle));
  *pointer = allocation;
  return as_int(topsSuccess);
}

extern "C" int tle_ipc_export_pointer(const void *pointer,
                                      unsigned char *handle, size_t *offset) {
  void *allocation_base = nullptr;
  const topsError_t attr_result = topsPointerGetAttribute(
      &allocation_base, TOPS_POINTER_ATTRIBUTE_RANGE_START_ADDR,
      const_cast<void *>(pointer));
  if (attr_result != topsSuccess) {
    return as_int(attr_result);
  }

  topsIpcMemHandle_t ipc_handle;
  topsError_t result = topsIpcGetMemHandle(&ipc_handle, allocation_base);
  if (result != topsSuccess) {
    return as_int(result);
  }

  const size_t pointer_offset = static_cast<const char *>(pointer) -
                                static_cast<const char *>(allocation_base);
  std::memcpy(handle, &ipc_handle, sizeof(ipc_handle));
  *offset = pointer_offset;
  return as_int(topsSuccess);
}

extern "C" int tle_ipc_open(const unsigned char *handle, void **pointer) {
  topsIpcMemHandle_t ipc_handle;
  std::memcpy(&ipc_handle, handle, sizeof(ipc_handle));
  // Both flags=0 and topsIpcMemLazyEnablePeerAccess are accepted for
  // host-accessible allocations on this driver; 0 is enough because the
  // mappings are peer-accessible without lazy enablement.
  return as_int(topsIpcOpenMemHandle(pointer, ipc_handle, 0u));
}

extern "C" int tle_ipc_close(void *pointer) {
  return as_int(topsIpcCloseMemHandle(pointer));
}

extern "C" int tle_ipc_free(void *pointer) {
  return as_int(topsFree(pointer));
}

extern "C" const char *tle_ipc_error_string(int error) {
  return topsGetErrorString(static_cast<topsError_t>(error));
}
