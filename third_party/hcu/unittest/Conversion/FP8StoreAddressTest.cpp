#include "TritonHCUGPUToLLVM/FP8StoreAddress.h"
#include "llvm/AsmParser/Parser.h"
#include "llvm/IR/Module.h"
#include "llvm/IR/Verifier.h"
#include "llvm/Support/SourceMgr.h"
#include "gtest/gtest.h"

using namespace llvm;
namespace {
constexpr const char *testIR = R"(
declare <4 x float> @llvm.hcu.mmac.f32.16x16x32.fp8.fp8(<2 x i32>, <2 x i32>, <4 x float>, i1, i1)
declare i16 @llvm.hcu.cvt.bf16.f32(float, i1, i1)
declare void @llvm.amdgcn.raw.ptr.buffer.store.i16(i16, ptr addrspace(8), i32, i32, i32 immarg)
declare void @boundary()
define void @run(i32 %row, i32 %col, i32 %base, i1 %valid, ptr addrspace(8) %out) {
  %acc = call <4 x float> @llvm.hcu.mmac.f32.16x16x32.fp8.fp8(<2 x i32> zeroinitializer, <2 x i32> zeroinitializer, <4 x float> zeroinitializer, i1 true, i1 false)
  %v = extractelement <4 x float> %acc, i32 0
  %part = or i32 %row, %col
  %index = add i32 %part, %base
  %bf = call i16 @llvm.hcu.cvt.bf16.f32(float %v, i1 false, i1 false)
  %addr = shl i32 %index, 1
  %masked = select i1 %valid, i32 %addr, i32 -8
  call void @llvm.amdgcn.raw.ptr.buffer.store.i16(i16 %bf, ptr addrspace(8) %out, i32 %masked, i32 0, i32 0)
  ret void
}
)";

void check(StringRef from, StringRef to, unsigned expected) {
  std::string ir(testIR);
  if (!from.empty())
    ir.replace(ir.find(from.str()), from.size(), to.str());
  LLVMContext ctx;
  SMDiagnostic err;
  auto mod = parseAssemblyString(ir, err, ctx);
  ASSERT_TRUE(mod) << err.getMessage().str();
  ASSERT_FALSE(verifyModule(*mod, &errs()));
  auto &fn = *mod->getFunction("run");
  EXPECT_EQ(mlir::triton::HCU::sinkFP8StoreAddresses(fn), expected);
  EXPECT_EQ(mlir::triton::HCU::sinkFP8StoreAddresses(fn), 0u);
  ASSERT_FALSE(verifyModule(*mod, &errs()));
  if (expected) {
    for (auto &i : fn.getEntryBlock())
      if (i.getName() == "bf") {
        ASSERT_NE(i.getNextNode(), nullptr);
        EXPECT_EQ(i.getNextNode()->getName(), "part");
        EXPECT_EQ(i.getNextNode()->getNextNode()->getName(), "index");
      }
  }
}
TEST(FP8StoreAddress, SingleUse) { check("", "", 1); }
TEST(FP8StoreAddress, Unmasked) { check("i32 %masked,", "i32 %addr,", 0); }
TEST(FP8StoreAddress, SharedOffset) {
  check("  %bf =", "  %also = add i32 %index, 2\n  %bf =", 0);
}
TEST(FP8StoreAddress, SideEffects) {
  check("  %addr =", "  call void @boundary()\n  %addr =", 0);
}
TEST(FP8StoreAddress, DifferentSource) { check("float %v,", "float 1.0,", 0); }
} // namespace
