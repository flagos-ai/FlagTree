#include "Dialect/TritonILUVATARGPU/Utility/CommonUtils.h"
#include "mlir/Pass/Pass.h"

using namespace mlir;

namespace {
struct TestIluvatarDotChainPass
    : PassWrapper<TestIluvatarDotChainPass, OperationPass<ModuleOp>> {
  MLIR_DEFINE_EXPLICIT_INTERNAL_INLINE_TYPE_ID(TestIluvatarDotChainPass);
  StringRef getArgument() const final { return "test-iluvatar-dot-chain"; }
  StringRef getDescription() const final {
    return "Annotate direct dot-chain operand relationships";
  }
  void runOnOperation() override {
    getOperation().walk([&](triton::DotOpInterface dot) {
      LLVM::ILUVATAR::DotChainInfo info;
      LLVM::ILUVATAR::analyzeDotChain(dot, info);
      int32_t flags[] = {info.useAsA, info.useAsB, info.defAsA, info.defAsB};
      dot->setAttr("test.chain", DenseI32ArrayAttr::get(&getContext(), flags));
    });
  }
};
} // namespace

namespace mlir::test {
void registerTestIluvatarDotChainPass() {
  PassRegistration<TestIluvatarDotChainPass>();
}
} // namespace mlir::test
