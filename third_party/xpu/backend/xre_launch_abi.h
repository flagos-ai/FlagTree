#ifndef TRITON_XPU_XRE_LAUNCH_ABI_H
#define TRITON_XPU_XRE_LAUNCH_ABI_H

#include <stddef.h>
#include <stdint.h>

// C ABI between the host launch archive and the runtime. Do not include
// vendor API headers here: the two generations use different enum types.
typedef void *XPUFunc;
typedef void *XPUStream;

enum {
  XRE_MEMCPY_HOST_TO_HOST = 0,
  XRE_MEMCPY_HOST_TO_DEVICE = 1,
  XRE_MEMCPY_DEVICE_TO_HOST = 2,
  XRE_MEMCPY_DEVICE_TO_DEVICE = 3,
  XRE_MEMCPY_DEFAULT = 4,
};

#ifdef __cplusplus
extern "C" {
#endif

int xpuMalloc(void **dev_ptr, size_t size);
int xpuFree(void *dev_ptr);
int xpuMemcpy(void *dst, const void *src, size_t count, int kind);
int xpuLaunchConfig(int nclusters, int ncores, XPUStream stream);
int xpuLaunchArgumentSet(const void *arg, size_t size, size_t offset);
int xpuLaunchAsync(XPUFunc func);

#ifdef __cplusplus
}
#endif

#endif // TRITON_XPU_XRE_LAUNCH_ABI_H
