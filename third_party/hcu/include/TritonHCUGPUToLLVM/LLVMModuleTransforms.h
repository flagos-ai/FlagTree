#ifndef TRITON_HCU_LLVM_MODULE_TRANSFORMS_H
#define TRITON_HCU_LLVM_MODULE_TRANSFORMS_H
#include "llvm/Support/Error.h"
#include <string>
namespace llvm {
class Module;
}
namespace mlir::triton::HCU {
unsigned preserveLdsBarrierOrder(llvm::Module *module, const std::string &arch);
unsigned preserveBufferLoadByteOffsets(llvm::Module *module,
                                       const std::string &arch);
llvm::Expected<std::string>
adaptBufferResourcesForClang18(const std::string &source);
} // namespace mlir::triton::HCU
#endif
