#include "TritonHCUGPUToLLVM/FP8Consumer.h"
#include "llvm/IR/IRBuilder.h"
#include "llvm/IR/IntrinsicsAMDGPU.h"
#include "llvm/IR/Module.h"
#include "llvm/IR/Verifier.h"
#include "gtest/gtest.h"

using namespace llvm;
using namespace mlir::triton::HCU;

namespace {
struct ConsumerTest : testing::Test {
  LLVMContext ctx;
  Module module{"test", ctx};
  IRBuilder<> b{ctx};
  Function *fn;
  BasicBlock *loop;
  SmallVector<LoadInst *> reads;
  SmallVector<CallInst *> mmacs;
  CallInst *wait;

  void makeLoop(bool sharedA, unsigned steps = 1, bool narrow = false,
                unsigned count = 16) {
    auto *ptr = b.getPtrTy(3);
    auto *v4 = FixedVectorType::get(b.getInt32Ty(), 4);
    auto *v2 = FixedVectorType::get(b.getInt32Ty(), 2);
    auto *acc = FixedVectorType::get(b.getFloatTy(), 4);
    fn = Function::Create(
        FunctionType::get(b.getVoidTy(), {ptr, v2, b.getInt1Ty()}, false),
        Function::ExternalLinkage, "kernel", module);
    auto *entry = BasicBlock::Create(ctx, "entry", fn);
    loop = BasicBlock::Create(ctx, "loop", fn);
    auto *exit = BasicBlock::Create(ctx, "exit", fn);
    b.SetInsertPoint(entry);
    b.CreateBr(loop);
    b.SetInsertPoint(loop);
    auto sync = [&](Intrinsic::ID id, int value) {
      return b.CreateCall(Intrinsic::getOrInsertDeclaration(&module, id),
                          {b.getInt32(value)});
    };
    for (unsigned i = 0; i < count * steps; ++i) {
      auto *addr = b.CreateConstGEP1_32(v4, fn->getArg(0), i);
      reads.push_back(
          b.CreateAlignedLoad(narrow ? v2 : v4, addr, Align(narrow ? 8 : 16)));
    }
    if (!narrow) {
      sync(Intrinsic::amdgcn_sched_barrier, 0);
      wait = sync(Intrinsic::amdgcn_s_waitcnt, 0xc07f);
      sync(Intrinsic::amdgcn_sched_barrier, 0);
    }
    auto mac = module.getOrInsertFunction(fp8::fp8Mmac, acc, v2, v2, acc,
                                          b.getInt1Ty(), b.getInt1Ty());
    for (unsigned i = 0; i < 2 * count; ++i) {
      Value *c = Constant::getNullValue(acc);
      for (unsigned k = 0; k < steps; ++k) {
        auto *ld = reads[(i % count) * steps + k];
        for (int half : {0, 2}) {
          Value *x = b.CreateShuffleVector(ld, ArrayRef<int>({half, half + 1}));
          Value *y = fn->getArg(1);
          if (!sharedA)
            std::swap(x, y);
          auto *call = b.CreateCall(mac, {x, y, c, b.getTrue(), b.getFalse()});
          mmacs.push_back(call);
          c = call;
          if (narrow)
            break;
        }
      }
    }
    if (narrow) {
      sync(Intrinsic::amdgcn_s_waitcnt, 0xc07f);
      sync(Intrinsic::amdgcn_sched_barrier, 0);
    }
    b.CreateCall(Intrinsic::getOrInsertDeclaration(
        &module, Intrinsic::amdgcn_s_barrier));
    b.CreateCondBr(fn->getArg(2), loop, exit);
    b.SetInsertPoint(exit);
    b.CreateRetVoid();
    ASSERT_FALSE(verifyFunction(*fn, &errs()));
  }
};

TEST_F(ConsumerTest, GroupBySource) {
  makeLoop(false);
  auto groups = fp8::planIssueGroups(*loop);
  ASSERT_EQ(groups.size(), 1u);
  ASSERT_EQ(groups[0].fragments.size(), 16u);
  for (auto &f : groups[0].fragments)
    EXPECT_EQ(f.consumers.size(), 4u);
  EXPECT_EQ(scheduleFP8Consumers(*fn), 1u);
  unsigned done = 0, waits = 0, barriers = 0, completions = 0;
  SmallVector<unsigned> positions;
  for (auto &inst : *loop) {
    if (isa<LoadInst>(inst))
      positions.push_back(done);
    if (auto *call = dyn_cast<CallInst>(&inst)) {
      done += call->getCalledFunction()->getName() == fp8::fp8Mmac;
      waits += call->getIntrinsicID() == Intrinsic::amdgcn_s_waitcnt;
      barriers += call->getIntrinsicID() == Intrinsic::amdgcn_s_barrier;
      if (call->getMetadata("hcu.fp8.lds.complete")) {
        ++completions;
        EXPECT_EQ(done, 48u);
        EXPECT_TRUE(reads.back()->comesBefore(call));
      }
    }
  }
  EXPECT_EQ(positions, SmallVector<unsigned>({0, 0, 0, 0, 4, 4, 4, 4, 20, 20,
                                              20, 20, 36, 36, 36, 36}));
  EXPECT_TRUE(reads.back()->getMetadata("hcu.fp8.lds.last"));
  EXPECT_EQ(done, 64u);
  EXPECT_EQ(waits, 4u);
  EXPECT_EQ(completions, 1u);
  EXPECT_EQ(barriers, 1u);
  EXPECT_EQ(scheduleFP8Consumers(*fn), 0u);
  EXPECT_FALSE(verifyFunction(*fn, &errs()));
}

TEST_F(ConsumerTest, SharedAInterleavedK) {
  makeLoop(true, 2);
  ASSERT_EQ(fp8::planIssueGroups(*loop).size(), 2u);
  EXPECT_EQ(scheduleFP8Consumers(*fn), 1u);
  for (unsigned i = 0; i < mmacs.size(); ++i)
    if (i % 4)
      EXPECT_TRUE(mmacs[i - 1]->comesBefore(mmacs[i]));
  EXPECT_FALSE(verifyFunction(*fn, &errs()));
}

TEST_F(ConsumerTest, PreserveVMWait) {
  makeLoop(false);
  wait->setArgOperand(0, b.getInt32(0));
  EXPECT_EQ(scheduleFP8Consumers(*fn), 0u);
}

TEST_F(ConsumerTest, RejectAliasingWrite) {
  makeLoop(false);
  b.SetInsertPoint(reads[5]);
  b.CreateStore(b.getInt32(0), fn->getArg(0));
  EXPECT_EQ(scheduleFP8Consumers(*fn), 0u);
}

TEST_F(ConsumerTest, RejectVolatile) {
  makeLoop(false);
  reads[1]->setVolatile(true);
  EXPECT_EQ(scheduleFP8Consumers(*fn), 0u);
}

TEST_F(ConsumerTest, NarrowReadBeforeDrain) {
  makeLoop(false, 1, true);
  ASSERT_EQ(mmacs.size(), 32u);
  EXPECT_EQ(scheduleFP8Consumers(*fn), 1u);
  EXPECT_TRUE(reads.back()->getMetadata("hcu.fp8.lds.last"));
  EXPECT_FALSE(verifyFunction(*fn, &errs()));
}

TEST_F(ConsumerTest, RejectPartialAlignment) {
  makeLoop(true);
  reads.back()->setAlignment(Align(8));
  EXPECT_EQ(scheduleFP8Consumers(*fn), 0u);
}

TEST_F(ConsumerTest, RejectUnknownReader) {
  makeLoop(false);
  b.SetInsertPoint(reads[6]);
  b.CreateLoad(reads[0]->getType(), reads[0]->getPointerOperand());
  EXPECT_EQ(scheduleFP8Consumers(*fn), 0u);
}
TEST_F(ConsumerTest, NoSteadyState) {
  makeLoop(true, 1, false, 8);
  EXPECT_EQ(scheduleFP8Consumers(*fn), 0u);
  EXPECT_FALSE(verifyFunction(*fn, &errs()));
}
} // namespace
