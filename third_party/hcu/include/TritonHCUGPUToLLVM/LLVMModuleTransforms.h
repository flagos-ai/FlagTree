#ifndef TRITON_HCU_LLVM_MODULE_TRANSFORMS_H
#define TRITON_HCU_LLVM_MODULE_TRANSFORMS_H
#include "llvm/Support/Error.h"
#include <string>
namespace llvm {
class Module;
}
namespace mlir::triton::HCU {
unsigned preserveLdsBarrierOrder(llvm::Module *module, const std::string &arch);
llvm::Expected<unsigned>
stripSynchronousBarrierMarkers(llvm::Module *module, const std::string &arch);
llvm::Expected<unsigned> lowerTaggedLocalBarriers(llvm::Module *module,
                                                  const std::string &arch);
unsigned preserveUniformResourceIndices(llvm::Module *module,
                                        const std::string &arch);
unsigned preserveBufferLoadByteOffsets(llvm::Module *module,
                                       const std::string &arch);
unsigned preferReadySharedLoads(llvm::Module *module, const std::string &arch);
unsigned annotateLdsObjectScopes(llvm::Module *module, const std::string &arch,
                                 unsigned waveSize);
unsigned preserveLdsDmaAliasScopes(llvm::Module *module,
                                   const std::string &arch);
} // namespace mlir::triton::HCU
#endif
