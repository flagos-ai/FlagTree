#ifndef TRITON_XPU_XRE_LAUNCH_COMPAT_V1_H
#define TRITON_XPU_XRE_LAUNCH_COMPAT_V1_H

#include "xre_launch_abi.h"
#include <xpu/runtime.h>

// An archive built against the new ABI can also use the packaged XRE.
// Keep the shims local to this launcher, not visible to other runtimes.
#pragma GCC visibility push(hidden)
extern "C" {

int xpuMalloc(void **dev_ptr, size_t size) { return xpu_malloc(dev_ptr, size); }

int xpuFree(void *dev_ptr) { return xpu_free(dev_ptr); }

int xpuMemcpy(void *dst, const void *src, size_t count, int kind) {
  switch (kind) {
  case XRE_MEMCPY_HOST_TO_DEVICE:
    return xpu_memcpy(dst, src, count, XPU_HOST_TO_DEVICE);
  case XRE_MEMCPY_DEVICE_TO_HOST:
    return xpu_memcpy(dst, src, count, XPU_DEVICE_TO_HOST);
  case XRE_MEMCPY_DEVICE_TO_DEVICE:
    return xpu_memcpy(dst, src, count, XPU_DEVICE_TO_DEVICE);
  default:
    return -XPUERR_INVALID_PARAM;
  }
}

int xpuLaunchConfig(int nclusters, int ncores, XPUStream stream) {
  return xpu_launch_config(nclusters, ncores, stream);
}

int xpuLaunchArgumentSet(const void *arg, size_t size, size_t offset) {
  return xpu_launch_argument_set(arg, size, offset);
}

int xpuLaunchAsync(XPUFunc func) { return xpu_launch_async(func); }

} // extern "C"
#pragma GCC visibility pop

#endif // TRITON_XPU_XRE_LAUNCH_COMPAT_V1_H
