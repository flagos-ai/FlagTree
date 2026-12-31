#pragma once
namespace llvm {
class Function;
}
namespace mlir::triton::HCU {
unsigned sinkFP8StoreAddresses(llvm::Function &fn);
}
