//===----------------------------------------------------------------------===//
// TODO: Pass Description
//===----------------------------------------------------------------------===//

#include "mlir/Dialect/SCF/IR/SCF.h"
#include "mlir/IR/Dominance.h"
#include "triton/Dialect/TritonXPU/IR/Dialect.h"
#include "triton/Dialect/TritonXPU/Transforms/Passes.h"
#include "triton/Tools/Sys/GetEnv.hpp"
#include "llvm/ADT/DenseSet.h"
#include <climits>

#define DEBUG_TYPE "tritonxpu-lm-inplace"
#include <map>
#include <queue>
#include <set>
#include <tuple>

namespace mlir {
namespace triton {
namespace xpu {

#define GEN_PASS_DEF_TRITONXPUMEMORYINPLACE
#include "triton/Dialect/TritonXPU/Transforms/Passes.h.inc"

namespace {

struct MemoryBlock {
  unsigned start;
  unsigned end;
  Operation *op;
  bool forbidsReuse;
  bool cache;
  MemoryBlock(Operation *_op, unsigned _start, unsigned _end,
              bool _forbidsReuse, bool _cache)
      : op(_op), start(_start), end(_end), forbidsReuse(_forbidsReuse),
        cache(_cache) {}
  bool operator<(const MemoryBlock &other) const {
    if (start == other.start)
      return end < other.end;
    return start < other.start;
  }
};

bool compare(const MemoryBlock &a, const MemoryBlock &b) {
  if (a.start == b.start)
    return a.end < b.end;
  return a.start < b.start;
}

Type getLMElementType(Type resTy) {
  if (auto tensorTy = dyn_cast<RankedTensorType>(resTy))
    return cast<triton::PointerType>(tensorTy.getElementType())
        .getPointeeType();
  return cast<triton::PointerType>(resTy).getPointeeType();
}

struct BucketKey {
  Type elemTy;
  unsigned elemsPerCore;
  unsigned typeKind;
  bool operator<(const BucketKey &other) const {
    return std::make_tuple(elemsPerCore, typeKind,
                           elemTy.getAsOpaquePointer()) <
           std::make_tuple(other.elemsPerCore, other.typeKind,
                           other.elemTy.getAsOpaquePointer());
  }
};

using FreeEntry = std::tuple<unsigned, unsigned, Operation *>;

// Bucket the interval reuse uses to group same-shaped, same-typed buffer
// slots. `typeKind` distinguishes scalar from rank-1/2/... tensor pointers.
BucketKey bucketKeyOf(Value allocaResult) {
  Type resTy = allocaResult.getType();
  unsigned typeKind = 0;
  if (auto rtt = dyn_cast<RankedTensorType>(resTy))
    typeKind = rtt.getRank() + 1;
  return BucketKey{getLMElementType(resTy), getTotalElemsPerThread(resTy),
                   typeKind};
}

bool sameBucket(const BucketKey &a, const BucketKey &b) {
  return a.elemTy == b.elemTy && a.elemsPerCore == b.elemsPerCore &&
         a.typeKind == b.typeKind;
}

bool vetoesReuse(OffsetState state) {
  return state == OffsetState::Discrete || state == OffsetState::DiscreteSame;
}

bool isReusableBlock(const MemoryBlock &block) {
  return !block.cache && !block.forbidsReuse;
}

bool canReplaceAllUsesWith(DominanceInfo &domInfo, Operation *replacedAlloca,
                           Operation *keptAlloca) {
  Value keptBuf = keptAlloca->getResult(0);
  for (Operation *user : replacedAlloca->getUsers())
    if (!domInfo.properlyDominates(keptBuf, user))
      return false;
  return true;
}

Operation *findSurvivingAlloca(const DenseMap<Operation *, Operation *> &maps,
                               Operation *alloca) {
  Operation *next = maps.lookup(alloca);
  assert(next && "alloca is not self-mapped in allocaMaps");
  while (next != alloca) {
    alloca = next;
    next = maps.lookup(alloca);
    assert(next && "alloca is not self-mapped in allocaMaps");
  }
  return alloca;
}

unsigned firstLineOf(Operation *loop,
                     const DenseMap<Operation *, unsigned> &op2Line,
                     DenseMap<Operation *, unsigned> &firstLineCache) {
  auto cached = firstLineCache.find(loop);
  if (cached != firstLineCache.end())
    return cached->second;
  unsigned first = op2Line.lookup(loop);
  loop->walk([&](Operation *inner) {
    auto it = op2Line.find(inner);
    if (it != op2Line.end())
      first = std::min(first, it->second);
  });
  firstLineCache[loop] = first;
  return first;
}

std::pair<unsigned, Operation *>
lastUseLine(ArrayRef<Operation *> writers, Operation *user,
            const DenseMap<Operation *, unsigned> &op2Line,
            DominanceInfo &domInfo) {
  unsigned line = op2Line.lookup(user);
  Operation *wrappedLoop = nullptr;
  for (Operation *parent = user->getParentOp();
       parent && !isa<triton::FuncOp>(parent); parent = parent->getParentOp()) {
    if (!isa<scf::ForOp, scf::WhileOp>(parent))
      continue;
    if (llvm::any_of(writers, [&](Operation *w) {
          return parent->isAncestor(w) && domInfo.properlyDominates(w, user);
        }))
      break;
    line = op2Line.lookup(parent);
    if (llvm::any_of(writers,
                     [&](Operation *w) { return parent->isAncestor(w); }))
      wrappedLoop = parent;
  }
  return {line, wrappedLoop};
}
} // namespace

struct TritonXPUMemoryInplace
    : public impl::TritonXPUMemoryInplaceBase<TritonXPUMemoryInplace> {

public:
  using impl::TritonXPUMemoryInplaceBase<
      TritonXPUMemoryInplace>::TritonXPUMemoryInplaceBase;

  TritonXPUMemoryInplace() = default;
  TritonXPUMemoryInplace(unsigned bufferSize, unsigned coreNum) {
    this->bufferSize = bufferSize;
    this->coreNum = coreNum;
  }

  // Return the innermost enclosing loop (ForOp/WhileOp) of `op`, or nullptr.
  static Operation *getEnclosingLoop(Operation *op) {
    Operation *p = op->getParentOp();
    while (p && !isa<triton::FuncOp>(p)) {
      if (isa<scf::ForOp, scf::WhileOp>(p))
        return p;
      p = p->getParentOp();
    }
    return nullptr;
  }

  triton::xpu::StoreOp getPositionLockedSink(triton::xpu::AllocaOp alloca,
                                             Operation *&loop,
                                             DominanceInfo &domInfo) {
    loop = nullptr;
    triton::xpu::StoreOp theStore = nullptr;
    for (Operation *user : alloca->getUsers()) {
      if (auto st = dyn_cast<triton::xpu::StoreOp>(user)) {
        if (theStore)
          return nullptr; // more than one write: not a clean sink
        theStore = st;
      } else if (!isa<triton::xpu::LM2GMOp, triton::xpu::LM2GMMaskOp>(user)) {
        return nullptr; // any read / unexpected use disqualifies a sink
      }
    }
    if (!theStore)
      return nullptr;
    loop = getEnclosingLoop(theStore);
    if (!loop)
      return nullptr;

    bool externalDrain = false;
    for (Operation *user : alloca->getUsers())
      if (isa<triton::xpu::LM2GMOp, triton::xpu::LM2GMMaskOp>(user) &&
          domInfo.properlyDominates(loop, user))
        externalDrain = true;
    return externalDrain ? theStore : nullptr;
  }

  bool isPositionLockedSource(triton::xpu::AllocaOp src, Operation *loop,
                              triton::xpu::StoreOp storeOp,
                              const DenseMap<Operation *, unsigned> &op2Line,
                              DominanceInfo &domInfo) {
    Value storeIdx = storeOp.getIndex();
    if (!storeIdx)
      return false;
    Operation *storeOpRaw = storeOp.getOperation();
    Block *storeBlock = storeOpRaw->getBlock();
    unsigned storeLine = op2Line.lookup(storeOpRaw);

    bool fillBeforeLoop = false;
    bool sawRead = false;

    auto checkRead = [&](triton::xpu::LoadOp ld) -> bool {
      if (!loop->isAncestor(ld) || ld->getBlock() != storeBlock)
        return false;
      Value ldIdx = ld.getIndex();
      if (!ldIdx || ldIdx != storeIdx)
        return false;
      if (op2Line.lookup(ld.getOperation()) >= storeLine)
        return false; // must read before the overwrite
      sawRead = true;
      return true;
    };

    for (Operation *user : src->getUsers()) {
      if (auto ld = dyn_cast<triton::xpu::LoadOp>(user)) {
        if (!checkRead(ld))
          return false;
      } else if (auto gm = dyn_cast<triton::xpu::GM2LMOp>(user)) {
        if (loop->isAncestor(gm))
          return false; // refilled inside the loop: not a loop-outer input
        for (Operation *guser : gm->getUsers()) {
          auto ld = dyn_cast<triton::xpu::LoadOp>(guser);
          if (!ld || !checkRead(ld))
            return false;
        }
        fillBeforeLoop |= domInfo.properlyDominates(gm.getOperation(), loop);
      } else if (auto gm = dyn_cast<triton::xpu::GM2LMMaskOp>(user)) {
        if (loop->isAncestor(gm))
          return false;
        for (Operation *guser : gm->getUsers()) {
          auto ld = dyn_cast<triton::xpu::LoadOp>(guser);
          if (!ld || !checkRead(ld))
            return false;
        }
        fillBeforeLoop |= domInfo.properlyDominates(gm.getOperation(), loop);
      } else if (isa<triton::xpu::StoreOp>(user)) {
        if (loop->isAncestor(user))
          return false; // src must not be written inside the loop
      } else {
        return false; // lm2gm / pack / unpack: not a pure source buffer
      }
    }
    return fillBeforeLoop && sawRead;
  }

  void extendLifetimeForDiscreteInLoop(triton::xpu::AllocaOp allocaOp,
                                       bool forbidsReuse,
                                       DenseMap<Operation *, unsigned> &op2Line,
                                       unsigned &start, unsigned &end) {
    if (!forbidsReuse)
      return;

    Operation *gm2lmLoop = nullptr;
    for (auto user : allocaOp->getUsers()) {
      if (isa<triton::xpu::GM2LMOp, triton::xpu::GM2LMMaskOp>(user)) {
        gm2lmLoop = getEnclosingLoop(user);
        break;
      }
    }

    for (auto user : allocaOp->getUsers()) {
      Operation *userLoop = getEnclosingLoop(user);
      if (!userLoop || userLoop == gm2lmLoop)
        continue;
      if (op2Line.count(userLoop))
        start = std::min(start, op2Line[userLoop]);
      userLoop->walk([&](Operation *innerOp) {
        if (op2Line.count(innerOp))
          end = std::max(end, op2Line[innerOp]);
      });
    }
  }

  void lmInplace(ModuleOp &m) {
    // 1. Get Alloca Life Time
    DenseMap<Operation *, unsigned> op2Line;
    getOpLine(m, op2Line);

    DominanceInfo domInfo(m);
    DenseMap<Operation *, unsigned> loopFirstLine;

    std::vector<MemoryBlock> memoryBlocks;
    DenseMap<Operation *, Operation *> allocaMaps;
    m.walk([&](triton::xpu::AllocaOp allocaOp) {
      allocaMaps[allocaOp] = allocaOp;
      unsigned start = op2Line.size();
      unsigned end = 0;
      bool forbidsReuse = false;
      bool cache = false;

      auto forbidReuseIf = [&](OffsetState state) {
        forbidsReuse |= vetoesReuse(state);
      };

      SmallVector<Operation *> writers;
      SmallVector<Operation *> allUsers;
      for (Operation *user : allocaOp->getUsers()) {
        allUsers.push_back(user);
        if (isa<triton::xpu::GM2LMOp, triton::xpu::GM2LMMaskOp,
                triton::xpu::StoreOp>(user))
          writers.push_back(user);
      }

      auto extendStart = [&](Operation *writer) {
        start = std::min(start, op2Line.lookup(writer));
        for (Operation *parent = writer->getParentOp();
             parent && !isa<triton::FuncOp>(parent);
             parent = parent->getParentOp()) {
          if (!isa<scf::ForOp, scf::WhileOp>(parent))
            continue;
          if (llvm::any_of(allUsers, [&](Operation *u) {
                return !parent->isAncestor(u);
              }))
            start =
                std::min(start, firstLineOf(parent, op2Line, loopFirstLine));
        }
      };

      auto extendEnd = [&](Operation *touchingOp) {
        auto [line, wrappedLoop] =
            lastUseLine(writers, touchingOp, op2Line, domInfo);
        end = std::max(end, line);

        if (wrappedLoop)
          start =
              std::min(start, firstLineOf(wrappedLoop, op2Line, loopFirstLine));
      };

      // Extend a staged buffer's lifetime over every load of the staged
      // value and veto reuse when any of those loads is discrete: a discrete
      // load reads every lane of a run from the run's first LM slot, so an
      // aliased writer would clobber slots that later lanes still read.
      // Shared by the GM2LMOp and GM2LMMaskOp arms below.
      auto foldStagedLoadsIntoLifetime = [&](auto gm2lmOp) {
        forbidReuseIf(static_cast<OffsetState>(gm2lmOp.getOffsetState()));
        cache |= gm2lmOp.getCache();
        extendStart(gm2lmOp);
        for (auto gm2lmUser : gm2lmOp->getUsers()) {
          extendEnd(gm2lmUser);
          if (auto userLoadOp = dyn_cast<triton::xpu::LoadOp>(gm2lmUser)) {
            if (userLoadOp.getIsDiscrete())
              forbidReuseIf(OffsetState::Discrete);
            continue;
          }
          for (Operation *downstream :
               findAllTypeUserOps<triton::xpu::LoadOp>(gm2lmUser)) {
            auto userLoadOp = cast<triton::xpu::LoadOp>(downstream);
            if (userLoadOp.getIsDiscrete())
              forbidReuseIf(OffsetState::Discrete);
            extendEnd(userLoadOp);
          }
        }
      };

      for (auto user : allocaOp->getUsers()) {
        if (auto gm2lmOp = dyn_cast<triton::xpu::GM2LMOp>(user)) {
          foldStagedLoadsIntoLifetime(gm2lmOp);
        } else if (auto gm2lmOp = dyn_cast<triton::xpu::GM2LMMaskOp>(user)) {
          foldStagedLoadsIntoLifetime(gm2lmOp);
        } else if (auto loadOp = dyn_cast<triton::xpu::LoadOp>(user)) {
          if (loadOp.getIsDiscrete())
            forbidReuseIf(OffsetState::Discrete);
          extendEnd(loadOp);
        } else if (auto storeOp = dyn_cast<triton::xpu::StoreOp>(user)) {
          extendStart(storeOp);
        } else if (auto lm2gmOp = dyn_cast<triton::xpu::LM2GMOp>(user)) {
          forbidReuseIf(static_cast<OffsetState>(lm2gmOp.getOffsetState()));
          extendEnd(lm2gmOp);
        } else if (auto lm2gmOp = dyn_cast<triton::xpu::LM2GMMaskOp>(user)) {
          forbidReuseIf(static_cast<OffsetState>(lm2gmOp.getOffsetState()));
          extendEnd(lm2gmOp);
        } else if (isa<triton::xpu::PackOp, triton::xpu::UnpackOp>(user)) {
          start = std::min(start, op2Line[user]);
          end = std::max(end, op2Line[user]);
        } else {
          llvm_unreachable("The User of AllocaOp can only be "
                           "GM2LMOp/LoadOp/StoreOp/LM2GMOp/PackOp/UnpackOp");
        }
      }
      extendLifetimeForDiscreteInLoop(allocaOp, forbidsReuse, op2Line, start,
                                      end);
      if (end > start) {
        MemoryBlock memoryBlock(allocaOp, start, end, forbidsReuse, cache);
        memoryBlocks.emplace_back(memoryBlock);
      }
    });

    DenseMap<Operation *, Operation *> posLockedAlias; // Q -> P
    DenseSet<Operation *> posLockedClaimed;            // {Q, P}
    for (auto &qb : memoryBlocks) {
      auto qAlloca = dyn_cast<triton::xpu::AllocaOp>(qb.op);
      if (!qAlloca || qb.forbidsReuse || qb.cache)
        continue;
      if (posLockedClaimed.count(qAlloca))
        continue;
      Operation *loop = nullptr;
      auto storeOp = getPositionLockedSink(qAlloca, loop, domInfo);
      if (!storeOp)
        continue;
      BucketKey qKey = bucketKeyOf(qAlloca.getResult());
      for (auto &pb : memoryBlocks) {
        auto pAlloca = dyn_cast<triton::xpu::AllocaOp>(pb.op);
        if (!pAlloca || pAlloca == qAlloca)
          continue;
        if (pb.forbidsReuse || pb.cache)
          continue;
        if (posLockedClaimed.count(pAlloca))
          continue;
        if (!sameBucket(qKey, bucketKeyOf(pAlloca.getResult())))
          continue;
        if (!isPositionLockedSource(pAlloca, loop, storeOp, op2Line, domInfo))
          continue;
        posLockedAlias[qAlloca] = pAlloca;
        posLockedClaimed.insert(qAlloca);
        posLockedClaimed.insert(pAlloca);
        break;
      }
    }
    for (auto &entry : posLockedAlias)
      allocaMaps[entry.first] = entry.second;

    // Map Blocks to Sizes
    std::map<BucketKey, std::vector<MemoryBlock>> sizeBlockMaps;
    for (auto &memoryBlock : memoryBlocks) {
      if (!isReusableBlock(memoryBlock))
        continue;
      if (posLockedClaimed.count(memoryBlock.op))
        continue;
      auto allocaOp = cast<triton::xpu::AllocaOp>(memoryBlock.op);
      Type resTy = allocaOp.getResult().getType();
      unsigned typeKind = 0;
      if (auto rtt = dyn_cast<RankedTensorType>(resTy))
        typeKind = rtt.getRank() + 1;
      BucketKey key{getLMElementType(resTy), getTotalElemsPerThread(resTy),
                    typeKind};
      sizeBlockMaps[key].emplace_back(memoryBlock);
    }

    // 2. Get Min Heap
    for (auto &sizeBlockMap : sizeBlockMaps) {
      auto &blocks = sizeBlockMap.second;
      std::sort(blocks.begin(), blocks.end(), compare);
      std::priority_queue<FreeEntry, std::vector<FreeEntry>,
                          std::greater<FreeEntry>>
          minHeap;
      std::set<FreeEntry> freePool;
      for (auto &memoryBlock : blocks) {
        while (!minHeap.empty() &&
               std::get<0>(minHeap.top()) <= memoryBlock.start) {
          unsigned freeLine = std::get<0>(minHeap.top());
          Operation *freed =
              findSurvivingAlloca(allocaMaps, std::get<2>(minHeap.top()));
          minHeap.pop();
          freePool.emplace(freeLine, op2Line[freed], freed);
        }
        for (auto it = freePool.begin(); it != freePool.end(); ++it) {
          Operation *candidate = std::get<2>(*it);
          if (canReplaceAllUsesWith(domInfo, memoryBlock.op, candidate)) {
            allocaMaps[memoryBlock.op] = candidate;
            freePool.erase(it);
            break;
          }
        }
        minHeap.emplace(memoryBlock.end, op2Line[memoryBlock.op],
                        memoryBlock.op);
      }
    }

    // 3. Reuse Alloca
    // Remap to Get Root Alloca
    for (auto &allocaMap : allocaMaps)
      allocaMap.second = findSurvivingAlloca(allocaMaps, allocaMap.second);
    // Replace All Uses of oriAlloca with reusedAlloca
    for (auto allocaMap : allocaMaps) {
      auto oriAlloca = cast<triton::xpu::AllocaOp>(allocaMap.first);
      auto reusedAlloca = cast<triton::xpu::AllocaOp>(allocaMap.second);
      if (oriAlloca != reusedAlloca) {
        oriAlloca.getResult().replaceAllUsesWith(reusedAlloca.getResult());
      }
    }
    // Erase Use Empty Alloca
    for (auto allocaMap : allocaMaps) {
      auto oriAlloca = allocaMap.first;
      if (oriAlloca->use_empty()) {
        oriAlloca->erase();
      }
    }
  }

  // Report-only LM accounting (step 2.5), the one observation point whose
  // number is comparable to what XTDK sees: `[Alloca]` runs before the tile
  // decision, `[UnrollControl][lm]` before the reuse above folds aliasable
  // buffers together. Measured: tiling defeats the reuse rather than adding
  // buffers (findings.md 1.43). Advisory only; no LM capacity check lives here.
  void reportLM(ModuleOp &m) {
    int64_t totalBytes = 0;
    int64_t inLoopBytes = 0;
    unsigned numAllocas = 0;
    m.walk([&](triton::xpu::AllocaOp allocaOp) {
      auto ty = allocaOp.getResult().getType();
      int64_t bytes =
          getTotalElemsPerThread(ty) * triton::getPointeeBitWidth(ty) / 8;
      bytes = (bytes + 63) / 64 * 64; // LM allocas are 64-byte aligned
      totalBytes += bytes;
      ++numAllocas;
      if (allocaOp->getParentOfType<scf::ForOp>())
        inLoopBytes += bytes;
    });
    llvm::errs() << "[MemoryInplace][lm] allocas=" << numAllocas
                 << " lmBytes=" << totalBytes << " inLoopBytes=" << inLoopBytes
                 << " (post-reuse, per core, 64B-aligned)\n";
  }

  void runOnOperation() override {
    ModuleOp m = getOperation();
    lmInplace(m);
    if (mlir::triton::tools::getBoolEnv("TRITONXPU_LM_REPORT"))
      reportLM(m);
  }
};

} // namespace xpu
} // namespace triton
} // namespace mlir
