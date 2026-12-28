#ifndef TRITON_THIRD_PARTY_ILUVATAR_INCLUDE_TRITONILUVATARGPUTOLLVM_TARGETUTILS_H_
#define TRITON_THIRD_PARTY_ILUVATAR_INCLUDE_TRITONILUVATARGPUTOLLVM_TARGETUTILS_H_

#include "Dialect/TritonILUVATARGPU/IR/CorexCapabilities.h"
#include "llvm/ADT/StringRef.h"

namespace mlir::triton::ILUVATAR {

// The device generation an arch string names: ivcore11/20/30 are MR/QS/CQ. The
// vocabulary is shared with IluvatarMmaEncodingAttr::versionMajor, so a dot
// laid out for CQ and a module lowered for ivcore30 compare equal. An arch
// string this does not recognize gives Unknown, which every caller has to
// handle: the pass is registered with an empty arch by default.
gpu::CorexGeneration deduceCorexGeneration(llvm::StringRef arch);

} // namespace mlir::triton::ILUVATAR

#endif // TRITON_THIRD_PARTY_ILUVATAR_INCLUDE_TRITONILUVATARGPUTOLLVM_TARGETUTILS_H_
