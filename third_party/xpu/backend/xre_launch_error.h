#ifndef TRITON_XPU_XRE_LAUNCH_ERROR_H
#define TRITON_XPU_XRE_LAUNCH_ERROR_H

// The active defs.h may come from the wheel rather than the runtime.
// Its non-template error helper wins over the matching fallback below.
namespace triton_xre_detail {
template <int = 0> static inline const char *xpuLegacyErrorString(int) {
  return nullptr;
}
template <int = 0> static inline const char *xpu_strerror(int) {
  return nullptr;
}
} // namespace triton_xre_detail

static inline const char *triton_xpu_legacy_strerror(int code) {
  using namespace triton_xre_detail;
  if (const char *msg = xpuLegacyErrorString(code))
    return msg;
  if (const char *msg = xpu_strerror(code))
    return msg;
  return "Unknown error";
}

#endif // TRITON_XPU_XRE_LAUNCH_ERROR_H
