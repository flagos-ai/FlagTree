#ifndef TRITON_TLE_DISTRIBUTED_TO_HIVM_PASSES
#define TRITON_TLE_DISTRIBUTED_TO_HIVM_PASSES

include "mlir/Pass/PassBase.td"

def TleDistributedToHIVM
    : Pass<"tle-distributed-to-hivm", "mlir::ModuleOp"> {
  let summary = "Lower TLE FlagCX distributed ops to HIVM custom ops";
  let constructor = "triton::createTleDistributedToHIVMPass()";
  let dependentDialects = [
    "mlir::arith::ArithDialect",
    "mlir::triton::TritonDialect",
    "mlir::triton::tle::TleDialect",
    "mlir::hivm::HIVMDialect"
  ];
  let options = [
    Option<"bitcodePath", "bitcode-path", "std::string", "\"\"",
           "Path to the TLE FlagCX device wrapper bitcode">
  ];
}

def TleDistributedFfts
    : Pass<"tle-distributed-ffts", "mlir::ModuleOp"> {
  let summary = "Install the FFTS base address in TLE FlagCX distributed kernels";
  let constructor = "triton::createTleDistributedFftsPass()";
  let dependentDialects = [
    "mlir::func::FuncDialect",
    "mlir::hivm::HIVMDialect",
    "mlir::hacc::HACCDialect"
  ];
  let options = [
    Option<"enable", "enable", "bool", "false",
           "Install the FFTS base address for kernels using FlagCX device calls">
  ];
}

#endif // TRITON_TLE_DISTRIBUTED_TO_HIVM_PASSES
