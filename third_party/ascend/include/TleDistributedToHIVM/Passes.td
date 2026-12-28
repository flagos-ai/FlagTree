#ifndef TRITON_TLE_DISTRIBUTED_TO_HIVM_PASSES
#define TRITON_TLE_DISTRIBUTED_TO_HIVM_PASSES

include "mlir/Pass/PassBase.td"

def TleDistributedToHIVM
    : Pass<"tle-distributed-to-hivm", "mlir::ModuleOp"> {
  let summary = "Lower TLE FlagCX distributed ops to HIVM custom ops";
  let constructor = "triton::createTleDistributedToHIVMPass()";
  let dependentDialects = [
    "mlir::triton::TritonDialect",
    "mlir::triton::tle::TleDialect",
    "mlir::hivm::HIVMDialect"
  ];
  let options = [
    Option<"bitcodePath", "bitcode-path", "std::string", "\"\"",
           "Path to the TLE FlagCX device wrapper bitcode">
  ];
}

#endif // TRITON_TLE_DISTRIBUTED_TO_HIVM_PASSES
