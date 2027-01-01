// Load the same plugin without asking LLVM to construct an XPU TargetMachine.
// Public LLVM can parse XPU IR but its opt rejects the triple before plugins
// run.
#include "llvm/IR/LLVMContext.h"
#include "llvm/IR/Module.h"
#include "llvm/IR/Verifier.h"
#include "llvm/IRReader/IRReader.h"
#include "llvm/Passes/PassBuilder.h"
#if LLVM_VERSION_MAJOR >= 22
#include "llvm/Plugins/PassPlugin.h"
#else
#include "llvm/Passes/PassPlugin.h"
#endif
#include "llvm/Support/SourceMgr.h"

using namespace llvm;

int main(int argc, char **argv) {
  if (argc != 5)
    return 1;
  LLVMContext context;
  SMDiagnostic diagnostic;
  auto module = parseIRFile(argv[2], diagnostic, context);
  if (!module) {
    diagnostic.print(argv[0], errs());
    return 1;
  }
  bool kl2 = StringRef(argv[3]) == "xpu2";
  if (kl2) {
#if LLVM_VERSION_MAJOR >= 22
    module->setTargetTriple(Triple("xpu2-baidu-none-gnu"));
#else
    module->setTargetTriple("xpu2-baidu-none-gnu");
#endif
  }
  if (Triple(module->getTargetTriple()).getArchName() != argv[3] ||
      verifyModule(*module, &errs()))
    return 1;

  ExitOnError fail;
  auto plugin = fail(PassPlugin::Load(argv[1]));
  PassBuilder builder;
  plugin.registerPassBuilderCallbacks(builder);
  ModuleAnalysisManager analyses;
  builder.registerModuleAnalyses(analyses);
  ModulePassManager pipeline;
  fail(builder.parsePassPipeline(
      pipeline, kl2 ? "kl3-grouped-exp" : "kl3-grouped-exp,kl3-grouped-exp"));
  pipeline.run(*module, analyses);
  if (verifyModule(*module, &errs()))
    return 1;
  std::error_code ec;
  raw_fd_ostream out(argv[4], ec);
  if (ec) {
    errs() << ec.message() << "\n";
    return 1;
  }
  module->print(out, nullptr);
  return 0;
}
