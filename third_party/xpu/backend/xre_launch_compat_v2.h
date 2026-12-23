#ifndef TRITON_XPU_XRE_LAUNCH_COMPAT_V2_H
#define TRITON_XPU_XRE_LAUNCH_COMPAT_V2_H

#include "xre_launch_abi.h"

// The packaged XPU3 archive still calls the legacy memory API as well as
// the three launch functions emitted by the device stubs. These constants
// belong to that archive's ABI, not to the installed runtime's headers.
#pragma GCC visibility push(hidden)
extern "C" {

int xpu_malloc(void **dev_ptr, uint64_t size, int kind) {
  if (kind != 0) // Only XPU_MEM_MAIN has a corresponding xpuMalloc.
    return -1;
  return xpuMalloc(dev_ptr, size);
}

int xpu_free(void *dev_ptr) { return xpuFree(dev_ptr); }

int xpu_memcpy(void *dst, const void *src, uint64_t count, int kind) {
  switch (kind) {
  case 0: // XPU_DEVICE_TO_HOST
    return xpuMemcpy(dst, src, count, XRE_MEMCPY_DEVICE_TO_HOST);
  case 1: // XPU_HOST_TO_DEVICE
    return xpuMemcpy(dst, src, count, XRE_MEMCPY_HOST_TO_DEVICE);
  case 2: // XPU_DEVICE_TO_DEVICE
    return xpuMemcpy(dst, src, count, XRE_MEMCPY_DEVICE_TO_DEVICE);
  default:
    return -1;
  }
}

int xpu_launch_config(int nclusters, int ncores, XPUStream stream) {
  return xpuLaunchConfig(nclusters, ncores, stream);
}

int xpu_launch_argument_set(const void *arg, size_t size, size_t offset) {
  return xpuLaunchArgumentSet(arg, size, offset);
}

int xpu_launch_async(XPUFunc func) { return xpuLaunchAsync(func); }

} // extern "C"
#pragma GCC visibility pop

#endif // TRITON_XPU_XRE_LAUNCH_COMPAT_V2_H
