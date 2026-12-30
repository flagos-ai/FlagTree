
//===----------------------------------------------------------------------===//
// TODO[dyq]: Pass Description
//===----------------------------------------------------------------------===//

#include "triton/Dialect/TritonXPU/IR/Dialect.h"
#include "triton/Dialect/TritonXPU/Transforms/Passes.h"
#include "triton/Tools/Sys/GetEnv.hpp"

namespace mlir {
namespace triton {
namespace xpu {
#define GEN_PASS_DEF_TRITONXPUDTYPECONVERT
#include "triton/Dialect/TritonXPU/Transforms/Passes.h.inc"

struct TritonXPUDtypeConvert
    : public impl::TritonXPUDtypeConvertBase<TritonXPUDtypeConvert> {

  using impl::TritonXPUDtypeConvertBase<
      TritonXPUDtypeConvert>::TritonXPUDtypeConvertBase;

  void runOnOperation() override {
    mlir::ModuleOp m = getOperation();
    llvm::SetVector<Operation *> visitedOps;
    llvm::SmallVector<llvm::SetVector<Operation *>> allOpTrees;

    m.walk([&](triton::xpu::StoreOp currStoreOp) {
      if (!visitedOps.contains(currStoreOp)) {
        // Get the opTree on the storeOp val path
        llvm::SetVector<Operation *> allOpTree;
        getOpTreeBwd(allOpTree, visitedOps,
                     currStoreOp.getValue().getDefiningOp());
        if (!hasUnpromotableOp(allOpTree))
          allOpTrees.emplace_back(allOpTree);
      }
    });
    // Collect yieldMap
    llvm::DenseMap<Operation *, llvm::SetVector<int>> yieldMap;
    for (auto allOpTree : allOpTrees) {
      for (auto op : allOpTree) {
        // YieldOp: scf.for/scf.if/while-after
        // ConditionOp: scf.while-before
        if (isa<scf::YieldOp, scf::ConditionOp>(op)) {
          for (auto [i, operand] : llvm::enumerate(op->getOperands())) {
            if (isPromotedLowPrec(operand.getType()))
              yieldMap[op].insert(i);
          }
        }
      }
    }
    // fp16tofp32/bf16tofp32. tt.reduce/tt.scan results are decided after this
    // loop, not inside it -- see the deferred pass below.
    SmallVector<Operation *> deferredReduceScan;
    SmallVector<Value> roundToBf16;
    for (auto allOpTree : allOpTrees) {
      for (auto op : allOpTree) {
        auto builder = mlir::OpBuilder(op);
        auto loc = op->getLoc();
        if (auto constOp = dyn_cast<arith::ConstantOp>(op)) {
          if (isPromotedLowPrec(constOp.getType())) {
            // A loop's carried init must keep the low-precision entry type, so
            // skip those uses -- and skip the rewrite entirely when every use
            // is one.
            SmallVector<std::pair<Operation *, unsigned>> constRewrite;
            for (auto user : constOp.getResult().getUsers())
              for (unsigned i = 0; i < user->getNumOperands(); ++i)
                if (user->getOperand(i) == constOp.getResult() &&
                    !isLoopCarriedInit(user, i))
                  constRewrite.emplace_back(user, i);
            if (!constRewrite.empty()) {
              Operation *extfOp;
              if (mlir::isa<mlir::TensorType>(constOp.getType())) {
                auto tensorType = RankedTensorType::get(
                    mlir::cast<RankedTensorType>(constOp.getType()).getShape(),
                    builder.getF32Type(),
                    mlir::cast<RankedTensorType>(constOp.getType())
                        .getEncoding());
                extfOp = builder.create<arith::ExtFOp>(
                    loc, tensorType, constOp.getResult(),
                    arith::FastMathFlagsAttr{});
              } else {
                extfOp = builder.create<arith::ExtFOp>(
                    loc, builder.getF32Type(), constOp.getResult(),
                    arith::FastMathFlagsAttr{});
              }
              extfOp->moveAfter(constOp);
              for (auto [user, i] : constRewrite)
                user->setOperand(i, extfOp->getResult(0));
            }
          }
        } else {
          for (auto [i, operand] : llvm::enumerate(op->getOperands())) {
            // Loop-carried init keeps the entry type: no extf here either.
            if (isLoopCarriedInit(op, i))
              continue;
            if (!operand.getDefiningOp()) {
              if (isPromotedLowPrec(operand.getType())) {
                Operation *extfOp;
                if (mlir::isa<mlir::TensorType>(operand.getType())) {
                  auto tensorType = RankedTensorType::get(
                      mlir::cast<RankedTensorType>(operand.getType())
                          .getShape(),
                      builder.getF32Type(),
                      mlir::cast<RankedTensorType>(operand.getType())
                          .getEncoding());
                  extfOp = builder.create<arith::ExtFOp>(
                      loc, tensorType, operand, arith::FastMathFlagsAttr{});
                } else {
                  extfOp = builder.create<arith::ExtFOp>(
                      loc, builder.getF32Type(), operand,
                      arith::FastMathFlagsAttr{});
                }
                extfOp->moveBefore(op);
                op->setOperand(i, extfOp->getResult(0));
              }
            }
          }

          if (yieldMap.find(op) != yieldMap.end()) {
            for (auto [i, operand] : llvm::enumerate(op->getOperands())) {
              if (yieldMap[op].contains(i)) {
                Type truncTy =
                    xpuArch == 3 ? builder.getBF16Type() : builder.getF16Type();
                Operation *truncfOp;
                if (mlir::isa<mlir::TensorType>(operand.getType())) {
                  auto tensorType = RankedTensorType::get(
                      mlir::cast<RankedTensorType>(operand.getType())
                          .getShape(),
                      truncTy,
                      mlir::cast<RankedTensorType>(operand.getType())
                          .getEncoding());
                  truncfOp =
                      builder.create<arith::TruncFOp>(loc, tensorType, operand);
                } else {
                  truncfOp =
                      builder.create<arith::TruncFOp>(loc, truncTy, operand);
                }
                truncfOp->moveBefore(op);
                op->setOperand(i, truncfOp->getResult(0));
              }
            }
          }

          if (!hasPinnedResultTypes(op)) {
            // tt.reduce/tt.scan need their result to agree with their operand,
            // but this loop visits consumers BEFORE producers (getOpTreeBwd's
            // DFS order), so the operand type is not final yet. Decide after
            // the whole tree has settled; see below.
            if (isa<triton::ReduceOp, triton::ScanOp>(op)) {
              deferredReduceScan.push_back(op);
            } else {
              for (auto [i, res] : llvm::enumerate(op->getResults())) {
                if (isPromotedLowPrec(res.getType())) {
                  if (xpuArch == 3 && isa<arith::TruncFOp, arith::AddFOp>(op) &&
                      op->removeAttr("triton_xpu.membership_score"))
                    roundToBf16.push_back(res);
                  if (mlir::isa<mlir::TensorType>(res.getType())) {
                    auto tensorType = RankedTensorType::get(
                        mlir::cast<RankedTensorType>(res.getType()).getShape(),
                        builder.getF32Type(),
                        mlir::cast<RankedTensorType>(res.getType())
                            .getEncoding());
                    res.setType(tensorType);
                  } else {
                    res.setType(builder.getF32Type());
                  }
                }
              }
            }
          }
        }
      }
    }

    // Operand types are final now. Note the polarity: promote the result only
    // when the matching operand IS f32. An operand left low-precision (a pinned
    // loop result, say) must keep its result low-precision too, or the op fails
    // "operand types and result types must agree".
    for (Operation *op : deferredReduceScan) {
      auto builder = mlir::OpBuilder(op);
      for (auto [i, res] : llvm::enumerate(op->getResults())) {
        if (!isPromotedLowPrec(res.getType()))
          continue;
        if (i >= op->getNumOperands() ||
            !getElementTypeOrSelf(op->getOperand(i).getType()).isF32())
          continue;
        if (mlir::isa<mlir::TensorType>(res.getType())) {
          auto tensorType = RankedTensorType::get(
              mlir::cast<RankedTensorType>(res.getType()).getShape(),
              builder.getF32Type(),
              mlir::cast<RankedTensorType>(res.getType()).getEncoding());
          res.setType(tensorType);
        } else {
          res.setType(builder.getF32Type());
        }
      }
    }

    // Give a promoted consumer the extf it needs when its operand was PINNED
    // low (scf.for/while/if results, and the reduce/scan results left narrow
    // above), else "arith.addf requires the same type for all operands and
    // results". The entry extf above covers only block args, never a pinned
    // result. Tree-scoped: a tree hasUnpromotableOp refused was never promoted,
    // and the trees are disjoint components, so nothing else is missed.
    for (auto &allOpTree : allOpTrees) {
      for (Operation *op : allOpTree) {
        // A cast is *supposed* to have differently typed operand and result
        if (isa<mlir::CastOpInterface>(op) || isa<triton::BitcastOp>(op))
          continue;
        auto isF32 = [](Type t) { return getElementTypeOrSelf(t).isF32(); };
        // Look at operands as well as results: arith.cmpf yields i1, so only
        // its operands reveal that one side was widened and the other pinned.
        if (!needsF32Operands(op) &&
            !llvm::any_of(op->getResultTypes(), isF32) &&
            !llvm::any_of(op->getOperandTypes(), isF32))
          continue;
        for (auto [i, operand] : llvm::enumerate(op->getOperands())) {
          if (isPinnedLowPrecOperand(op, i))
            continue;
          if (!isPromotedLowPrec(operand.getType()))
            continue;
          auto builder = mlir::OpBuilder(op);
          Type f32Ty;
          if (auto tt = dyn_cast<RankedTensorType>(operand.getType()))
            f32Ty = RankedTensorType::get(tt.getShape(), builder.getF32Type(),
                                          tt.getEncoding());
          else
            f32Ty = builder.getF32Type();
          auto extfOp = builder.create<arith::ExtFOp>(
              op->getLoc(), f32Ty, operand, arith::FastMathFlagsAttr{});
          extfOp->moveBefore(op);
          op->setOperand(i, extfOp.getResult());
        }
      }
    }

    // getOpTreeBwd never descends into regions, so a promoted reduce/scan is
    // left with f32 operands but bf16 combine block args -> "type mismatch on
    // combine operation". Re-type each combine to agree with its srcs.
    m.walk([&](triton::ScanOp op) { fixCombineRegion(op); });
    m.walk([&](triton::ReduceOp op) { fixCombineRegion(op); });

    for (Value v : roundToBf16)
      preserveBf16Rounding(v);

    m.walk([&](arith::ExtFOp extfOp) {
      if (extfOp.getIn().getType() == extfOp.getType()) {
        extfOp.getOut().replaceAllUsesWith(extfOp.getIn());
        extfOp.erase();
      }
    });

    m.walk([&](arith::TruncFOp truncfOp) {
      if (truncfOp.getIn().getType() == truncfOp.getType()) {
        truncfOp.getOut().replaceAllUsesWith(truncfOp.getIn());
        truncfOp.erase();
      }
    });

    // An init can drift to f32 while its region block arg stays low-precision
    // ("scf.for init(f32) != iter_arg(bf16)"). Truncate it back.
    // Not LoopLikeOpInterface::getInits(): scf::WhileOp does not declare
    // getInitsMutable and the interface default returns {} -- a silent no-op.
    m.walk([&](Operation *loop) {
      OperandRange inits = loop->getOperands();
      Block::BlockArgListType carried;
      unsigned initOffset = 0;
      if (auto forOp = dyn_cast<scf::ForOp>(loop)) {
        inits = forOp.getInitArgs();
        carried = forOp.getRegionIterArgs();
        initOffset = forOp.getNumControlOperands();
      } else if (auto whileOp = dyn_cast<scf::WhileOp>(loop)) {
        inits = whileOp.getInits();
        carried = whileOp.getBeforeArguments();
        initOffset = 0;
      } else {
        return;
      }
      if (inits.empty() || carried.size() != inits.size())
        return;
      for (auto [i, init] : llvm::enumerate(inits)) {
        Type carriedElem = getElementTypeOrSelf(carried[i].getType());
        if (!isPromotedLowPrec(carriedElem) ||
            !getElementTypeOrSelf(init.getType()).isF32())
          continue;
        OpBuilder b(loop);
        Type wantTy;
        if (auto tt = dyn_cast<RankedTensorType>(init.getType()))
          wantTy = RankedTensorType::get(tt.getShape(), carriedElem,
                                         tt.getEncoding());
        else
          wantTy = carriedElem;
        auto truncf = b.create<arith::TruncFOp>(loop->getLoc(), wantTy, init);
        loop->setOperand(i + initOffset, truncf.getResult());
      }
    });

    if (this->fp16Fast) {
      // Gather first, mutate after: the extf consuming a fp16 load is the next
      // op in the block, and m.walk's early-increment iterator has already
      // advanced to it -- erasing it inside the walk is a use-after-free
      // segfault (which the python layer reports as "uni_sram").
      SmallVector<arith::ExtFOp> stripExtfs;
      m.walk([&](triton::xpu::LoadOp loadOp) {
        auto res = loadOp.getResult();
        auto resElemTy = getElementTypeOrSelf(res.getType());
        if (isa<Float16Type>(resElemTy)) {
          if (res.hasOneUse()) {
            auto userBegin = res.user_begin();
            if (auto extfOp = dyn_cast<arith::ExtFOp>(*userBegin)) {
              stripExtfs.push_back(extfOp);
            }
          }
        }
      });

      // Phase 1: strip every candidate extf (keep the load in f16), recording
      // the compares they fed so any residual operand-type mismatch can be
      // reconciled once all strips are done.
      llvm::SetVector<Operation *> cmpsToReconcile;
      for (auto extfOp : stripExtfs) {
        for (auto *user : extfOp.getOut().getUsers()) {
          if (isa<arith::CmpFOp>(user))
            cmpsToReconcile.insert(user);
        }
        extfOp.getOut().replaceAllUsesWith(extfOp.getIn());
        extfOp.erase();
      }

      // Phase 2: a fused scalar compare now mixes the f16 load with a surviving
      // f32 operand, which arith.cmpf rejects, so truncate the f32 side. A
      // tensor-tensor compare had both extfs stripped and skips this loop --
      // reconciling only after all strips avoids creating an f16->f16 truncf.
      // Scoped to cmpf so no result type can cascade (cmpf yields i1).
      for (auto *consumer : cmpsToReconcile) {
        for (auto [i, operand] : llvm::enumerate(consumer->getOperands())) {
          if (getElementTypeOrSelf(operand.getType()).isF32()) {
            OpBuilder b(consumer);
            Type truncTy;
            if (auto tt = dyn_cast<RankedTensorType>(operand.getType())) {
              truncTy = RankedTensorType::get(tt.getShape(), b.getF16Type(),
                                              tt.getEncoding());
            } else {
              truncTy = b.getF16Type();
            }
            auto truncf =
                b.create<arith::TruncFOp>(consumer->getLoc(), truncTy, operand);
            consumer->setOperand(i, truncf.getResult());
          }
        }
      }
    }
  }

private:
  // Keep round-to-nearest-even at the original bf16 score boundaries.
  static void preserveBf16Rounding(Value v) {
    OpBuilder b(v.getDefiningOp());
    b.setInsertionPointAfter(v.getDefiningOp());
    Location loc = v.getLoc();
    auto tensor = dyn_cast<RankedTensorType>(v.getType());
    Type i32 = b.getI32Type();
    if (tensor)
      i32 = tensor.clone(b.getI32Type());
    auto constant = [&](int32_t n) -> Value {
      auto attr = b.getI32IntegerAttr(n);
      if (tensor)
        return b.create<arith::ConstantOp>(
            loc, DenseElementsAttr::get(cast<RankedTensorType>(i32), attr));
      return b.create<arith::ConstantOp>(loc, attr);
    };
    auto bitcast = [&](Value x, Type dst) -> Value {
      if (tensor)
        return b.create<triton::BitcastOp>(loc, dst, x);
      return b.create<arith::BitcastOp>(loc, dst, x);
    };
    Value bits = bitcast(v, i32);
    Value hi = b.create<arith::ShRUIOp>(loc, bits, constant(16));
    Value odd = b.create<arith::AndIOp>(loc, hi, constant(1));
    Value bias = b.create<arith::AddIOp>(loc, odd, constant(0x7fff));
    Value sum = b.create<arith::AddIOp>(loc, bits, bias);
    Value rounded = b.create<arith::AndIOp>(loc, sum, constant(-65536));
    Value abs = b.create<arith::AndIOp>(loc, bits, constant(0x7fffffff));
    Value nan = b.create<arith::CmpIOp>(loc, arith::CmpIPredicate::ugt, abs,
                                        constant(0x7f800000));
    Value result = bitcast(
        b.create<arith::SelectOp>(loc, nan, constant(0x7fc00000), rounded),
        v.getType());
    v.replaceAllUsesExcept(result, bits.getDefiningOp());
  }

  bool isPromotedLowPrec(Type t) const {
    Type e = getElementTypeOrSelf(t);
    return (xpuArch == 2 && mlir::isa<mlir::Float16Type>(e)) ||
           (xpuArch == 3 && mlir::isa<mlir::BFloat16Type>(e));
  }

  // True when operand `i` is a loop-carried ENTRY value, whose type must track
  // a region block arg this pass keeps low-precision. scf.for puts them after
  // lb/ub/step; scf.while has no control operands, so every operand qualifies.
  static bool isLoopCarriedInit(Operation *op, unsigned i) {
    if (auto forOp = dyn_cast<scf::ForOp>(op))
      return i >= forOp.getNumControlOperands();
    return isa<scf::WhileOp>(op);
  }

  // Ops whose results follow a region signature this pass leaves low-precision,
  // so the results must not be retyped either.
  static bool hasPinnedResultTypes(Operation *op) {
    return isa<scf::IfOp, scf::ForOp, scf::WhileOp>(op);
  }

  // Operand positions that keep their low precision: a loop's carried entry,
  // and terminator operands bound to a region signature (a terminator has no
  // result type to give this away). A reduce/scan is pinned per src -- src i
  // tracks result i, each src carrying its own precision (argmax pairs bf16
  // with i32) -- so ask the result the deferred pass already settled.
  bool isPinnedLowPrecOperand(Operation *op, unsigned i) const {
    if (isLoopCarriedInit(op, i) || isa<scf::YieldOp, scf::ConditionOp>(op))
      return true;
    if (isa<triton::ReduceOp, triton::ScanOp>(op) && i < op->getNumResults())
      return isPromotedLowPrec(op->getResult(i).getType());
    return false;
  }

  // A store's value is f32 with a low-precision pointer -- the
  // XPUStoreOpConversion contract. bf16 doubles the store vector width
  // (LoadStoreOpToLLVM.cpp:2286); f16 writes the full f32 width to LM and
  // narrows in place (:2294, :2418), fitting because XPUAllocaOpConversion
  // doubles the LM reservation for XPU2 && f16 (:2464). A store has no results.
  static bool needsF32Operands(Operation *op) {
    return isa<triton::xpu::StoreOp>(op);
  }

  // tt.reduce and tt.scan are structurally identical for this fixup: variadic
  // $srcs plus a single-block $combineOp whose block arguments are all-lhs
  // followed by all-rhs, so argument i pairs with srcs[i % n].
  template <typename OpTy> void fixCombineRegion(OpTy op) const {
    Region &region = op.getCombineOp();
    if (region.empty())
      return;
    Block &body = region.front();
    auto srcs = op.getSrcs();
    unsigned n = srcs.size();
    if (n == 0)
      return;
    // The i % n pairing needs exactly 2 * n arguments; short of that it stays
    // in bounds and silently pairs arguments with the wrong src. Bail rather
    // than assert (NDEBUG drops asserts). verifyReduceScan (Ops.cpp:621) holds
    // triton ops at 2 * n; triton_xpu takes 2 * (n - 1) (XPU/IR/Ops.cpp:141).
    if (body.getNumArguments() != 2 * n)
      return;
    bool changed = false;
    for (auto [i, arg] : llvm::enumerate(body.getArguments())) {
      Type want = getElementTypeOrSelf(srcs[i % n].getType());
      if (arg.getType() != want) {
        arg.setType(want);
        changed = true;
      }
    }
    if (!changed)
      return; // srcs were not promoted -> region already consistent
    Type f32 = Float32Type::get(op->getContext());
    // Lanes carry independent precisions (argmax pairs bf16 with i32), so the
    // deferred stage can pin lane 0 while widening lane 1. A body op reading
    // TWO lanes then holds one narrow and one f32 operand, so this walk casts
    // the operand -- a welford combine does (FlagGems var_mean.py:30 mean*cnt).
    Operation *term = body.getTerminator();
    body.walk([&](Operation *inner) {
      if (inner == term)
        return; // the terminator narrows per lane below, not per operand
      if (!llvm::any_of(inner->getOperandTypes(),
                        [](Type t) { return getElementTypeOrSelf(t).isF32(); }))
        return; // nothing f32 reaches this op -> it stays on the narrow side
      OpBuilder b(inner);
      for (auto [i, operand] : llvm::enumerate(inner->getOperands())) {
        if (!isPromotedLowPrec(operand.getType()))
          continue;
        Type wideTy = f32;
        if (auto tensorTy = dyn_cast<RankedTensorType>(operand.getType()))
          wideTy = RankedTensorType::get(tensorTy.getShape(), f32,
                                         tensorTy.getEncoding());
        auto extf = b.create<arith::ExtFOp>(inner->getLoc(), wideTy, operand);
        inner->setOperand(i, extf.getResult());
      }
      for (auto res : inner->getResults()) {
        if (!isPromotedLowPrec(res.getType()))
          continue;
        if (auto tensorTy = dyn_cast<RankedTensorType>(res.getType()))
          res.setType(RankedTensorType::get(tensorTy.getShape(), f32,
                                            tensorTy.getEncoding()));
        else
          res.setType(f32);
      }
    });
    // The combine terminator is this region's scf.yield: every item leaving it
    // has to match its own lane, so a lane the walk above widened past its src
    // type gets truncated back here. Same per-lane rule verifyReduceScan
    // applies to the return values (Ops.cpp:649-656).
    OpBuilder tb(term);
    for (auto [i, operand] : llvm::enumerate(term->getOperands())) {
      if (i >= n)
        break;
      Type want = getElementTypeOrSelf(srcs[i].getType());
      if (want == getElementTypeOrSelf(operand.getType()) ||
          !getElementTypeOrSelf(operand.getType()).isF32())
        continue;
      Type narrowTy = want;
      if (auto tensorTy = dyn_cast<RankedTensorType>(operand.getType()))
        narrowTy = RankedTensorType::get(tensorTy.getShape(), want,
                                         tensorTy.getEncoding());
      auto truncf =
          tb.create<arith::TruncFOp>(term->getLoc(), narrowTy, operand);
      term->setOperand(i, truncf.getResult());
    }
  }

  // A tree is refused wholesale when it holds an op whose type is tied to
  // something outside the tree. Promotion retypes results and relies on every
  // operand's producer being retyped too, so such a tie-point gives invalid IR.
  bool hasUnpromotableOp(const llvm::SetVector<Operation *> &opTree) const {
    auto isPromoted = [&](Type t) { return isPromotedLowPrec(t); };
    auto isLowPrecBitcast = [&](Operation *op) {
      if (!isa<arith::BitcastOp, triton::BitcastOp>(op))
        return false;
      return llvm::any_of(op->getOperandTypes(), isPromoted) ||
             llvm::any_of(op->getResultTypes(), isPromoted);
    };
    // The callee signature sits in another tt.func, outside the tree, and one
    // tt.func private serves several call sites, so retyping it for this one
    // breaks the rest. Reached via @triton.jit(noinline=True) with a SCALAR
    // arg; a tensor arg stops at the frontend ("called with non-scalar arg").
    auto isLowPrecCall = [&](Operation *op) {
      if (!isa<triton::CallOp>(op))
        return false;
      return llvm::any_of(op->getOperandTypes(), isPromoted) ||
             llvm::any_of(op->getResultTypes(), isPromoted);
    };
    // fixCombineRegion reaches only the combine's own block args and body
    // results, so an op carrying a region keeps two tie-points narrow under a
    // widened body: nested block args (scf.for iter_arg vs widened init) and a
    // nested terminator vs the op's results (scf.if yields vs its result).
    // Keyed on the region touching the promoted type, so a nested loop over
    // index values goes through (controls in combine-nested-region-bf16.mlir).
    auto isLowPrecRegionOp = [&](Operation *op) {
      if (op->getNumRegions() == 0)
        return false;
      bool touches = llvm::any_of(op->getResultTypes(), isPromoted);
      op->walk([&](Operation *nested) {
        if (llvm::any_of(nested->getOperandTypes(), isPromoted) ||
            llvm::any_of(nested->getResultTypes(), isPromoted))
          touches = true;
      });
      for (Region &region : op->getRegions())
        for (Block &block : region)
          if (llvm::any_of(block.getArgumentTypes(), isPromoted))
            touches = true;
      return touches;
    };
    return llvm::any_of(opTree, [&](Operation *op) {
      if (isLowPrecBitcast(op) || isLowPrecCall(op))
        return true;
      if (!isa<triton::ReduceOp, triton::ScanOp>(op))
        return false;
      bool blocked = false;
      op->walk([&](Operation *inner) {
        // Skip the reduce/scan itself: its own region is the combine, whose
        // block arguments are exactly what fixCombineRegion does handle.
        if (inner == op)
          return;
        if (isLowPrecBitcast(inner) || isLowPrecCall(inner) ||
            isLowPrecRegionOp(inner) ||
            (isa<arith::ConstantOp>(inner) &&
             llvm::any_of(inner->getResultTypes(), isPromoted)))
          blocked = true;
      });
      return blocked;
    });
  }

  bool fp16Fast = mlir::triton::tools::getBoolEnvXPU("TRITONXPU_FP16_FAST");
};

} // namespace xpu
} // namespace triton
} // namespace mlir
