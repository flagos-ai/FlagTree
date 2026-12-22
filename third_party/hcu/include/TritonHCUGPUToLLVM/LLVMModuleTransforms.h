#ifndef TRITON_HCU_LLVM_MODULE_TRANSFORMS_H
#define TRITON_HCU_LLVM_MODULE_TRANSFORMS_H
#include <string>
namespace llvm {
class Module;
}
namespace mlir::triton::HCU {
unsigned preserveLdsBarrierOrder(llvm::Module *module, const std::string &arch);
unsigned preserveBufferLoadByteOffsets(llvm::Module *module,
                                       const std::string &arch);
} // namespace mlir::triton::HCU
#endif
