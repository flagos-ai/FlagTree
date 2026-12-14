#ifndef TRITON_HCU_DIRECT_TO_LDS_COPY_H
#define TRITON_HCU_DIRECT_TO_LDS_COPY_H

#include "triton/Analysis/AxisInfo.h"
#include "triton/Dialect/TritonGPU/IR/Dialect.h"
#include "triton/Dialect/TritonGPU/IR/LinearLayoutConversions.h"
#include <algorithm>

namespace mlir::triton::HCU {

inline unsigned directToLDSVectorLimit(gpu::MemDescType dest, Value mask,
                                       unsigned contiguity, unsigned hint,
                                       ModuleAxisInfoAnalysis &axisInfo) {
  if (mask)
    contiguity = std::min(contiguity, axisInfo.getMaskAlignment(mask));
  unsigned vec = std::max(contiguity, hint);
  if (auto padded = dyn_cast<gpu::PaddedSharedEncodingAttr>(dest.getEncoding()))
    vec = std::min(vec, padded.getMinInterval());
  return vec;
}

inline gpu::MemDescType directToLDSAddressType(gpu::MemDescType dest,
                                               bool swizzleSource) {
  if (!swizzleSource)
    return dest;
  auto encoding = cast<gpu::SwizzledSharedEncodingAttr>(dest.getEncoding());
  auto flat = gpu::SwizzledSharedEncodingAttr::get(
      dest.getContext(), encoding.getVec(), 1, 1, encoding.getOrder(),
      encoding.getCTALayout());
  return gpu::MemDescType::get(dest.getShape(), dest.getElementType(), flat,
                               dest.getMemorySpace());
}

inline LinearLayout directToLDSLayout(const LinearLayout &src,
                                      gpu::MemDescType dest) {
  if (auto padded = dyn_cast<gpu::PaddedSharedEncodingAttr>(dest.getEncoding()))
    return src.invertAndCompose(padded.getLinearComponent());
  return src.invertAndCompose(gpu::toLinearLayout(dest));
}

} // namespace mlir::triton::HCU

#endif
