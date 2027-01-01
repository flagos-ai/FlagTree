#include "CombineEmit.h"
#include "PatternTritonXPUOpToLLVM.h"
#include "Utility.h"
#include "triton/Conversion/TritonGPUToLLVM/Utility.h"
#include "triton/Conversion/TritonXPUToLLVM/LegacyLLVMHelpers.h" // LLVM22 dragon-style macros for XPU only
#include "triton/Dialect/TritonXPU/IR/Dialect.h"
#include "triton/Target/LLVMIR/IntrinsicAttrTable.h"

using ::mlir::triton::gpu::getTotalElemsPerThread;

inline SmallVector<Value>
inlineCombineBlock(ConversionPatternRewriter &rewriter, Block &combineBlock,
                   Block *insertionBlock, Block::iterator insertionPoint,
                   ValueRange combineArgs) {
  auto returnOp = combineBlock.getTerminator();
  rewriter.inlineBlockBefore(&combineBlock, insertionBlock, insertionPoint,
                             combineArgs);

  auto results = SmallVector<Value>(returnOp->getOperands());

  // Delete the terminator, which is no longer used
  rewriter.eraseOp(returnOp);
  return results;
}

inline SmallVector<Value> applyCombineOp(Location loc,
                                         ConversionPatternRewriter &rewriter,
                                         Region &combineOp, ValueRange acc,
                                         ValueRange cur, Value pred = {}) {
  // Allows for passing an uninitialized acc and use cur as the neutral element
  if (acc.size() == 0) {
    return cur;
  }
  assert(cur.size() == acc.size());

  // Create a new copy of the combine block, and try to speculatively inline it
  Block *currentBlock = rewriter.getBlock();
  Region &parent = *currentBlock->getParent();

  rewriter.cloneRegionBefore(combineOp, parent,
                             std::next(currentBlock->getIterator()));
  Block &newCombine = *currentBlock->getNextNode();

  llvm::SmallVector<Value> combineArgs(2 * acc.size());
  for (unsigned i = 0; i < acc.size(); ++i) {
    combineArgs[i] = acc[i];
    combineArgs[acc.size() + i] = cur[i];
  }

  auto isRegionSpeculatable =
      std::all_of(newCombine.begin(), newCombine.end(),
                  [](auto &op) { return isSpeculatable(&op); });

  if (!pred || isRegionSpeculatable) {
    // Fast path, region has no side effects so we can unconditionally execute
    return inlineCombineBlock(rewriter, newCombine, currentBlock,
                              rewriter.getInsertionPoint(), combineArgs);
  }

  // Slow case, create an if to only execute region when pred is true
  // #currentBlock
  // if (pred) {
  //   #newCombine
  //   results = combineOp(cur, acc)
  //   yield results
  // } else {
  //    yield undef
  // }
  // #thenBlock
  Block *thenBlock =
      rewriter.splitBlock(currentBlock, rewriter.getInsertionPoint());

  auto returnOp = newCombine.getTerminator();
  auto results = SmallVector<Value>(returnOp->getOperands());

  rewriter.setInsertionPointToEnd(currentBlock);
  SmallVector<Value> thenBlockArgs;
  thenBlockArgs.reserve(results.size());
  for (auto result : results) {
    auto ty = result.getType();
    auto undef = rewriter.create<LLVM::UndefOp>(loc, ty);
    thenBlockArgs.push_back(undef);
    thenBlock->addArgument(ty, loc);
  }
  rewriter.create<cf::CondBranchOp>(loc, pred, &newCombine, combineArgs,
                                    thenBlock, thenBlockArgs);

  // Split a block after the call.
  rewriter.setInsertionPointToEnd(&newCombine);
  rewriter.replaceOpWithNewOp<cf::BranchOp>(returnOp, thenBlock, results);
  rewriter.setInsertionPointToStart(thenBlock);
  return SmallVector<Value>(thenBlock->getArguments());
}

// apply combine region to acc and cur and accumulate it into acc
static SmallVector<Value> accumulate(ScanLoweringHelper &helper,
                                     ConversionPatternRewriter &rewriter,
                                     ValueRange acc, ValueRange cur,
                                     Value pred = {}) {
  auto loc = helper.getXPULoc();
  auto &combineOp = helper.getXPUCombineOp();
  // An uninitialized acc means "use cur as the neutral element" (upstream
  // scan semantics, applyCombineOp's first branch): the cross-core prefix's
  // base case relies on it, so keep it ahead of the vectorized dispatch.
  if (acc.size() == 0)
    return SmallVector<Value>(cur.begin(), cur.end());
  if (helper.isVectorized()) {
    // A vectorized scan runs some combine steps on scalars (the SM cross-core
    // partials) and some on vectors (the per-chunk carry add-back), while the
    // retyped region's ops all carry vector result types. Inlining would
    // clone ops whose operand and result types disagree; emit through the
    // interpreter, which stamps each op with its actual operand types (same
    // reason ReduceOpToLLVM avoids the inline path once vectorized).
    assert(mlir::triton::xpu::canInterpretCombine(combineOp) &&
           "scanCombineIsVectorizable admitted a region the emitter cannot "
           "interpret");
    SmallVector<Value> accV(acc.begin(), acc.end());
    SmallVector<Value> curV(cur.begin(), cur.end());
    mlir::triton::xpu::interpretCombine(rewriter, loc, combineOp, accV, curV);
    return accV;
  }
  return applyCombineOp(loc, rewriter, combineOp, acc, cur, pred);
}

// Select on vector values needs the condition broadcast to the vector width:
// llc cannot select a scalar-i1-conditioned vector select on this target, it
// wants a vselect-shaped <N x i1> condition (the shape VectorizedOpToLLVM's
// VSelectOp lowers). f16 goes one step further -- llc has no v<32xf16> vselect
// pattern at all -- so route it through the vvor_hf_mh masked-or (cond ? (0 |
// ifTrue) : ifFalse), the same form the per-thread network's mask uses.
static Value selectLike(ConversionPatternRewriter &rewriter, Location loc,
                        Value cond, Value ifTrue, Value ifFalse) {
  if (auto vecTy = dyn_cast<VectorType>(ifTrue.getType())) {
    cond = mlir::triton::xpu::splatToWidth(rewriter, loc, cond,
                                           vecTy.getNumElements());
    if (vecTy.getElementType().isF16()) {
      auto zEltTy = IntegerType::get(rewriter.getContext(), 16);
      auto zIntTy = VectorType::get(vecTy.getNumElements(), zEltTy);
      Value zeros =
          bitcast(rewriter.create<LLVM::ConstantOp>(
                      loc, zIntTy,
                      SplatElementsAttr::get(
                          zIntTy, rewriter.getIntegerAttr(zEltTy, 0))),
                  vecTy);
      return rewriter.create<mlir::LLVM::XPU::VVOR_HF_MHOp>(
          loc, vecTy, cond, zeros, ifTrue, ifFalse);
    }
  }
  return select(cond, ifTrue, ifFalse);
}

// Scan a contiguous elements within a thread and update `srcValues` in place.
static void
scanThreadContiguousElements(SmallVector<SmallVector<Value>> &srcValues,
                             ConversionPatternRewriter &rewriter,
                             ScanLoweringHelper &helper) {
  // Depending on layout contiguous elements along axis dim may not be
  // contiguous in srcValues. Keep track of what elements belong to the same
  // chunk of contiguous elements.
  SmallVector<SmallVector<Value>> accs(srcValues.size());
  for (unsigned srcIndex = 0; srcIndex < srcValues.size(); srcIndex++) {
    // Change this into emitOffsetForLayout?
    unsigned accIndex = srcIndex;

    if (srcIndex == 0) {
      accs[srcIndex] =
          accumulate(helper, rewriter, accs[srcIndex], srcValues[srcIndex]);
    } else {
      accs[srcIndex] =
          accumulate(helper, rewriter, accs[srcIndex - 1], srcValues[srcIndex]);
    }
    srcValues[srcIndex] = accs[accIndex];
  }
}

// Scan the contiguous vector chunks within a thread, updating `srcValues` in
// place. A chunk's lanes run along the scan axis, so each chunk first needs a
// prefix across its own lanes; the chunk total then folds into every lane of
// the next chunk. The lane prefix runs as a 4-step Hillis-Steele shift-add
// network (vsll.p + vector add) when the combine is a plain n-ary addf -- the
// shape XDNN's hand cumsum uses; anything else keeps the extract/insert
// serial replay, which is also what the general fallback documents: no
// cross-lane permute on this target (the reverted shuffle tree in
// ReduceOpToLLVM, same reason).
// There is no identity constant on purpose -- the first chunk simply skips
// the carry fold, mirroring the isFirst select the cross-core part uses.
static void
scanThreadContiguousVectorElements(SmallVector<SmallVector<Value>> &srcValues,
                                   ConversionPatternRewriter &rewriter,
                                   ScanLoweringHelper &helper) {
  // `loc` must be in scope: the LegacyLLVMHelpers macros reference it.
  Location loc = helper.getXPULoc();
  (void)loc;
  if (srcValues.empty())
    return;
  unsigned numData = srcValues[0].size();
  auto vecTy = cast<VectorType>(srcValues[0][0].getType());
  unsigned lanes = vecTy.getNumElements();

  // Network path: any combine the interpreter (CombineEmit) accepts, folded
  // step-by-step over the whole region via interpretCombine -- not a per-op
  // special case. Restricted to f32 / f16, the element types with a
  // matching-width lane-shift + masked select:
  //  * f32 -> svsllp_f + vvor_f_mh (16 lanes of a 512-bit register); f16 ->
  //    svsllp_hf + vvor_hf_mh (32 lanes). bf16/int/i64/f64, or a value+index
  //    pair combine (f32 value + i64 index) spanning two widths, take the
  //    serial replay -- feeding svsllp the wrong-width vector aborts llc.
  //  * one register width -- every block arg rides the chunk element type.
  //  * the keep-lane<k mask is the vvor masked select; a masked (non-plain-add)
  //    combine keeps lane<k, plain add stays maskless (0 is its identity).
  Region &combine = helper.getXPUCombineOp();
  Type chunkElemTy = vecTy.getElementType();
  Type elemTy = chunkElemTy;
  Operation *singleOp = nullptr; // non-null iff the body is exactly one op
  bool networkEligible = combine.getBlocks().size() == 1 &&
                         (chunkElemTy.isF32() || chunkElemTy.isF16()) &&
                         mlir::triton::xpu::canInterpretCombine(combine);
  if (networkEligible) {
    Block &body = combine.front();
    // Single register width: every operand rides the chunk element type.
    for (BlockArgument arg : body.getArguments())
      if (getElementTypeOrSelf(arg.getType()) != chunkElemTy)
        networkEligible = false;
    if (std::distance(body.without_terminator().begin(),
                      body.without_terminator().end()) == 1)
      singleOp = &body.front();
  }
  // A plain add's identity is the shift's zero-fill, so it skips the per-step
  // mask; every other combine keeps lane<k through the float-only vvor_f/hf_mh.
  bool plainAdd = singleOp && isa<arith::AddFOp, arith::AddIOp>(singleOp);
  bool needsMask = networkEligible && !plainAdd;
  if (needsMask && !isa<FloatType>(chunkElemTy))
    networkEligible = false;

  if (networkEligible) {
    // Same-width lane data: the add/shift run at the combine's element type.
    auto netTy = VectorType::get(lanes, elemTy);
    // The combine's element type can be wider than the chunk operand (f16
    // chunk promoted to f32 scan): bitcast the lane data to the combine
    // width so the adds and the shift stay one width throughout.
    auto materialize = [&](Value v) -> Value {
      auto vVecTy = cast<VectorType>(v.getType());
      if (vVecTy == netTy)
        return v;
      return bitcast(v, netTy);
    };
    SmallVector<Value> carryV(numData);
    // Carry fold fast path: a single associative op folds the previous chunk
    // total (one scalar per operand) into every lane with a single SV
    // (scalar-first) intrinsic -- svadd/svmax/svmin, validated by mini .ll
    // against llc. Any other admitted combine folds the splatted carry through
    // interpretCombine instead (svName stays null).
    const char *svName = nullptr;
    if (singleOp) {
      bool hf = elemTy.isF16();
      if (isa<arith::MaxNumFOp>(singleOp))
        svName = hf ? "llvm.xpu.svmax_hf_mr1_rn" : "llvm.xpu.svmax_f_mr1_rn";
      else if (isa<arith::MinNumFOp>(singleOp))
        svName = hf ? "llvm.xpu.svmin_hf_mr1_rn" : "llvm.xpu.svmin_f_mr1_rn";
      else if (isa<arith::AddFOp>(singleOp))
        svName = hf ? "llvm.xpu.svadd_hf_mr1_rn" : "llvm.xpu.svadd_f_mr1_rn";
    }
    auto svFold = [&](Value scalar, Value vec) -> Value {
      auto mod = vec.getParentRegion()->getParentOfType<mlir::ModuleOp>();
      LLVM::LLVMFuncOp callee = mod.lookupSymbol<LLVM::LLVMFuncOp>(svName);
      if (!callee) {
        OpBuilder builder(mod.getContext());
        builder.setInsertionPointToStart(mod.getBody());
        callee = mlir::intrinsic_attr_table::getOrCreateDeclaration(
            builder, mod, loc, svName,
            LLVM::LLVMFunctionType::get(netTy,
                                        {netTy.getElementType(), netTy}));
      }
      return rewriter.create<LLVM::CallOp>(loc, callee, ValueRange{scalar, vec})
          .getResult();
    };
    for (unsigned c = 0; c < srcValues.size(); ++c) {
      SmallVector<Value> out(numData);
      for (unsigned j = 0; j < numData; ++j)
        out[j] = materialize(srcValues[c][j]);
      // Masked Hillis-Steele lane-prefix, shared with the reduce collapse:
      // out[j][i] <- combine(out[j][0..i]); a non-plain-add combine keeps
      // lane<k via the vvor mask so the shift's zero fill can't pollute it.
      mlir::triton::xpu::emitMaskedLanePrefix(rewriter, loc, combine, out,
                                              needsMask);
      // Carry chain in vector form: after the network, every lane l holds
      // prefix(<=l) of this chunk; the LAST lane is the chunk total (plus any
      // earlier carry). Fold the previous chunk's total vector into every
      // lane -- a splat of one lane -- by keeping the carry as a vector whose
      // every lane equals that total: adding it lane-wise is the fold. The
      // chunk's own network already includes it, so just add the previous
      // total vector (uniform across its lanes).
      // A single associative op folds the scalar carry with one SV intrinsic;
      // any other combine splats the carry to a vector and folds through
      // interpretCombine (combine(carry, chunk), same order the SV form uses).
      if (c > 0) {
        if (svName) {
          for (unsigned j = 0; j < numData; ++j)
            out[j] = svFold(carryV[j], out[j]);
        } else {
          SmallVector<Value> carryVec(numData);
          for (unsigned j = 0; j < numData; ++j)
            carryVec[j] = mlir::triton::xpu::splatToWidth(rewriter, loc,
                                                          carryV[j], lanes);
          mlir::triton::xpu::interpretCombine(rewriter, loc, combine, carryVec,
                                              out);
          out = carryVec;
        }
      }
      // next carry vector: out's last lane broadcast to every lane. The SV
      // add form does scalar+vector lane-wise, so the splat is one vadd away
      // -- but we only need the VALUE; keep it as extract + per-lane svadd
      // against the next chunk, mirroring the bench's validated shape.
      // Simplest: broadcast with the SV add itself next round (carryV holds
      // the scalar and the fold becomes one SV add).
      for (unsigned j = 0; j < numData; ++j)
        carryV[j] =
            extract_element(netTy.getElementType(), out[j], i32_val(lanes - 1));
      for (unsigned j = 0; j < numData; ++j) {
        // back to the chunk's own element width for the store
        auto chunkTy = cast<VectorType>(srcValues[c][j].getType());
        srcValues[c][j] =
            out[j].getType() == chunkTy ? out[j] : bitcast(out[j], chunkTy);
      }
    }
    return;
  }
  (void)numData;

  SmallVector<Value> carry(numData);
  for (unsigned c = 0; c < srcValues.size(); ++c) {
    SmallVector<Value> out(numData);
    SmallVector<Value> acc(numData);
    for (unsigned lane = 0; lane < lanes; ++lane) {
      if (lane == 0) {
        for (unsigned j = 0; j < numData; ++j) {
          auto vecTy = cast<VectorType>(srcValues[c][j].getType());
          acc[j] = extract_element(vecTy.getElementType(), srcValues[c][j],
                                   i32_val(0));
          out[j] = undef(vecTy);
        }
      } else {
        SmallVector<Value> cur(numData);
        for (unsigned j = 0; j < numData; ++j) {
          auto vecTy = cast<VectorType>(srcValues[c][j].getType());
          cur[j] = extract_element(vecTy.getElementType(), srcValues[c][j],
                                   i32_val(lane));
        }
        acc = accumulate(helper, rewriter, acc, cur);
      }
      // Fold the running total of the previous chunks into this lane, jointly
      // across operands (the combine region is n-ary).
      SmallVector<Value> laneVal = acc;
      if (c > 0) {
        SmallVector<Value> carried = carry;
        carried = accumulate(helper, rewriter, carried, laneVal);
        laneVal = carried;
      }
      // The chunk's outgoing carry is the folded value at its last lane
      // (incoming carry + local total) -- not the local `acc`, which drops
      // the incoming carry and would lose it again on every chunk.
      if (lane == lanes - 1)
        carry = laneVal;
      for (unsigned j = 0; j < numData; ++j) {
        auto vecTy = cast<VectorType>(srcValues[c][j].getType());
        out[j] = insert_element(vecTy, out[j], laneVal[j], i32_val(lane));
      }
    }
    srcValues[c] = out;
  }
}

// Read the partial reductions from shared memory from each chunk of contiguous
// elements for each warp and parallel scan. Then combine the partial reduction
// with the right elements. Within a given contiguous element chunk we update
// all the elements by accumulating the value from the last element of the
// reduced value from the previous lane.
static void applyLastElemScanOnSM(
    SmallVector<SmallVector<Value>> &srcValues,
    ConversionPatternRewriter &rewriter, const TargetInfoBase &targetInfo,
    ScanLoweringHelper &helper, SmallVector<Value> smemBases,
    SmallVector<Value> accSmemBases, SmallVector<Type> smemTypes, Value groupId,
    Value laneId, triton::xpu::ScanOp op, ArrayRef<Value> carryIn = {},
    ArrayRef<Value> carryBases = {}, Value isFirst = {}) {
  Location loc = helper.getXPULoc();

  // Scan SM Last Elem Per Thread
  Value threadId = mlir::LLVM::XPU::getThreadId(rewriter, loc);
  Value zero = i32_val(0);
  Value coreIdInGroupZero = icmp_eq(threadId, zero);
  // Shared memory has one slot per physical core. The scan, like the
  // following reduction, must restart at each logical group. A short row
  // can have several replicas in the same 64-core cluster.
  constexpr unsigned groupSizeInt = 64;
  unsigned groupWidth = helper.getIntraGroupSizeWithUniqueData();

  auto thenBlock = rewriter.splitBlock(rewriter.getInsertionBlock(),
                                       rewriter.getInsertionPoint());
  auto mergeBlock = rewriter.splitBlock(thenBlock, thenBlock->begin());
  rewriter.setInsertionPointToEnd(rewriter.getInsertionBlock());
  rewriter.create<LLVM::CondBrOp>(loc, coreIdInGroupZero, thenBlock,
                                  mergeBlock);

  rewriter.setInsertionPointToStart(thenBlock);

  SmallVector<SmallVector<Value>> readValues(groupSizeInt);
  // readValues[i][j]: the j-th operand's core_i lastScanElem
  for (unsigned readOffset = 0; readOffset < groupSizeInt; ++readOffset) {
    for (unsigned operandIdx = 0; operandIdx < (helper.getXPUNumOperands() - 1);
         ++operandIdx) { // skip loopIndex
      auto elemTy = smemTypes[operandIdx];
      Value readPtr = gep(ptr_ty(rewriter.getContext(), 2), elemTy,
                          smemBases[operandIdx], i32_val(readOffset));
      auto readVal = load_sm(elemTy, readPtr);
      readValues[readOffset].push_back(readVal);
    }
  }

  // auto dump2DSmallVector = [](const SmallVector<SmallVector<Value>>
  // &srcValues,
  //                             std::string str) {
  //   assert(srcValues.size() > 0 && srcValues[0].size() > 0);
  //   llvm::errs() << "shape: " << srcValues.size() << "x" <<
  //   srcValues[0].size()
  //                << "\n";
  //   for (auto [i, srcValue] : llvm::enumerate(srcValues)) {
  //     llvm::errs() << str << "[" << i << "]: ";

  //     for (auto [j, srcVal] : llvm::enumerate(srcValue)) {
  //       llvm::errs() << srcVal << ", ";
  //     }
  //     llvm::errs() << "\n ";
  //   }
  // };

  //   llvm::errs() << "\n [After readValues] Dump readValues:\n";
  //   dump2DSmallVector(readValues, "readValues");

  SmallVector<SmallVector<Value>> accs(groupSizeInt);

  std::string calFunc = "_ZN3xpu10printFloatEfi";

  for (unsigned srcIdx = 0; srcIdx < groupSizeInt; ++srcIdx) {
    unsigned lane = srcIdx % groupWidth;
    if (lane == 0) {
      // Base (no carry) exclusive prefix for this iteration.
      accs[srcIdx] =
          accumulate(helper, rewriter, accs[srcIdx], readValues[srcIdx]);
      // When carrying across grid-stride iterations, fold the incoming carry
      // into core0's prefix on every iteration except the first. Selecting on
      // the *result* (rather than seeding with a hardcoded identity) keeps the
      // first iteration exact for any combine op (min/max/prod/...).
      if (!carryIn.empty()) {
        SmallVector<Value> carry(carryIn.begin(), carryIn.end());
        auto withCarry =
            accumulate(helper, rewriter, carry, readValues[srcIdx]);
        for (unsigned k = 0; k < accs[srcIdx].size(); ++k)
          accs[srcIdx][k] =
              selectLike(rewriter, loc, isFirst, accs[srcIdx][k], withCarry[k]);
      }

      //   ValueRange operandValueRange({accs[srcIdx][0], i32_val(srcIdx)});
      //   mlir::LLVM::XPU::createDeviceCall(calFunc, rewriter, op,
      //                                     operandValueRange, loc);

    } else if (lane == 1) {
      accs[srcIdx] = accs[srcIdx - 1];
      //   accs[srcIdx] = readValues[srcIdx - 1];

      //   ValueRange operandValueRange({accs[srcIdx][0], i32_val(srcIdx)});
      //   mlir::LLVM::XPU::createDeviceCall(calFunc, rewriter, op,
      //                                     operandValueRange, loc);
    } else {
      accs[srcIdx] = accumulate(helper, rewriter, accs[srcIdx - 1],
                                readValues[srcIdx - 1]);

      //   ValueRange operandValueRange(
      //       {accs[srcIdx - 1][0], i32_val(100 + srcIdx)});
      //   mlir::LLVM::XPU::createDeviceCall(calFunc, rewriter, op,
      //                                     operandValueRange, loc);

      //   ValueRange operandValueRange_1(
      //       {readValues[srcIdx][0], i32_val(200 + srcIdx)});
      //   mlir::LLVM::XPU::createDeviceCall(calFunc, rewriter, op,
      //                                     operandValueRange_1, loc);

      //   ValueRange operandValueRange_2({accs[srcIdx][0], i32_val(300 +
      //   srcIdx)}); mlir::LLVM::XPU::createDeviceCall(calFunc, rewriter, op,
      //                                     operandValueRange_1, loc);
    }
  }

  // Persist this iteration's grand total (carryIn + sum of all core partials)
  // to the carry slot so the next grid-stride iteration continues from it.
  // carryOut = accumulate(accs[last], readValues[last]).
  if (!carryBases.empty()) {
    auto carryOut = accumulate(helper, rewriter, accs[groupSizeInt - 1],
                               readValues[groupSizeInt - 1]);
    for (unsigned k = 0; k < carryBases.size(); ++k)
      store_sm(carryOut[k], carryBases[k]);
  }

  // [dump] dump accs result
  if (/*dump_Out_SMValue*/ false) {
    auto operandIdx = 1; // first operand
    for (int core_id_offset = 0; core_id_offset < 64; ++core_id_offset) {
      auto elemTy = accs[core_id_offset][operandIdx].getType();

      std::string calFunc;
      if (elemTy.isF32()) {
        calFunc = "_ZN3xpu15printFloat_specEfiii";
      } else if (elemTy.isInteger(32)) {
        calFunc = "_ZN3xpu13printInt_specEiiii";
      } else if (elemTy.isInteger(64)) {
        calFunc = "_ZN3xpu15printInt64_specEliii";
      }

      ValueRange operandValueRange(
          {accs[core_id_offset][operandIdx], /*cluster_id*/ i32_val(0),
           /*core_id*/ i32_val(0),
           /*custom_id*/ i32_val(200 + core_id_offset)});
      mlir::LLVM::XPU::createDeviceCall(calFunc, rewriter, op,
                                        operandValueRange, loc);
    }
  }

  //   llvm::errs() << "\n [After accumulate readValues] Dump accs:\n";
  //   dump2DSmallVector(accs, "accs");

  for (unsigned writeOffset = 0; writeOffset < groupSizeInt; ++writeOffset) {
    for (unsigned operandIdx = 0; operandIdx < (helper.getXPUNumOperands() - 1);
         ++operandIdx) { // skip loopIndex
      auto elemTy = smemTypes[operandIdx];
      Value writePtrs = gep(ptr_ty(rewriter.getContext(), 2), elemTy,
                            accSmemBases[operandIdx],
                            /*writeOffset*/ i32_val(writeOffset));
      //   llvm::errs() << "[writePtrs-" << writeOffset << "]" << writePtrs <<
      //   "\n";
      store_sm(accs[writeOffset][operandIdx], writePtrs);
    }
  }

  // [dump][sm] operand-0: sm_acc[0]-sm_acc[63]   or  operand-1
  // sm_acc[64]-sm_acc[127] sm_acc = sm[128]
  if (/*dump_Out_SMValue*/ false) {
    auto operandIdx = 1; // first operand

    for (int core_id_offset = 0; core_id_offset < 64; ++core_id_offset) {
      auto elemTy = smemTypes[operandIdx];
      Value loadPtr = gep(ptr_ty(rewriter.getContext(), 2), elemTy,
                          accSmemBases[operandIdx], i32_val(core_id_offset));
      Value loadVal = load_sm(elemTy, loadPtr);

      std::string calFunc;
      if (elemTy.isF32()) {
        calFunc = "_ZN3xpu15printFloat_specEfiii";
      } else if (elemTy.isInteger(32)) {
        calFunc = "_ZN3xpu13printInt_specEiiii";
      } else if (elemTy.isInteger(64)) {
        calFunc = "_ZN3xpu15printInt64_specEliii";
      }

      ValueRange operandValueRange(
          {loadVal, /*cluster_id*/ i32_val(0), /*core_id*/ i32_val(0),
           /*custom_id*/ i32_val(600 + core_id_offset)});
      mlir::LLVM::XPU::createDeviceCall(calFunc, rewriter, op,
                                        operandValueRange, loc);
    }
  }

  rewriter.create<LLVM::BrOp>(loc, mergeBlock);
  rewriter.setInsertionPointToStart(mergeBlock);
}

// \param slotId the SM slot holding this core's incoming prefix: the core id
// for a forward scan, the mirrored id for a reverse one (see
// storeGroupAccumulator).
static void applyCoreElemScanWithSMAcc(
    SmallVector<SmallVector<Value>> &srcValues,
    ConversionPatternRewriter &rewriter, const TargetInfoBase &targetInfo,
    ScanLoweringHelper &helper, SmallVector<Value> smemBases,
    SmallVector<Value> accSmemBases, SmallVector<Type> smemTypes, Value groupId,
    Value laneId, Value slotId, Value ownsFirstPosition, triton::xpu::ScanOp op,
    ArrayRef<Value> carryIn = {}, Value isFirst = {}) {
  Location loc = helper.getXPULoc();
  Value threadId = mlir::LLVM::XPU::getThreadId(rewriter, loc);

  // The core at the start of the axis has nothing before it, so it keeps its
  // own prefix: its SM slot holds the unused accs[0] entry. Which core that is
  // depends on the direction, hence the caller decides (see ownsFirstPosition).
  Value coreIdInGroupZero = ownsFirstPosition;

  //   auto thenBlock = rewriter.splitBlock(rewriter.getInsertionBlock(),
  //                                        rewriter.getInsertionPoint());
  //   auto mergeBlock = rewriter.splitBlock(thenBlock, thenBlock->begin());
  //   rewriter.setInsertionPointToEnd(rewriter.getInsertionBlock());
  //   rewriter.create<LLVM::CondBrOp>(loc, coreIdInGroupZero, thenBlock,
  //                                   mergeBlock);

  //   rewriter.setInsertionPointToStart(thenBlock);

  // Load the SM Val Per CoreTile
  SmallVector<Value> cur_core_acc_val(helper.getXPUNumOperands() - 1);
  for (unsigned operandIdx = 0; operandIdx < (helper.getXPUNumOperands() - 1);
       ++operandIdx) { // skip loopIndex
    auto elemTy = smemTypes[operandIdx];
    Value readCurCoreAccValOnSMPtrs =
        gep(ptr_ty(rewriter.getContext(), 2), elemTy, accSmemBases[operandIdx],
            /*readOffset*/ slotId);
    // llvm::errs() << "[readCurCoreAccValOnSMPtrs-" << operandIdx << "]"
    //              << readCurCoreAccValOnSMPtrs << "\n";
    cur_core_acc_val[operandIdx] = load_sm(elemTy, readCurCoreAccValOnSMPtrs);
  }

  // [dump][lm] core load sm[coreId] data to lm
  if (/*dump_Out_SMValue*/ false) {
    auto operandIdx = 1;
    auto elemTy = cur_core_acc_val[operandIdx].getType();

    std::string calFunc;
    if (elemTy.isF32()) {
      calFunc = "_ZN3xpu10printFloatEfi";
    } else if (elemTy.isInteger(32)) {
      calFunc = "_ZN3xpu8printIntEii";
    } else if (elemTy.isInteger(64)) {
      calFunc = "_ZN3xpu10printInt64Eli";
    }

    ValueRange operandValueRange({cur_core_acc_val[operandIdx],
                                  /*custom_id*/ i32_val(300)});
    mlir::LLVM::XPU::createDeviceCall(calFunc, rewriter, op, operandValueRange,
                                      loc);
  }

  // auto dump1DSmallVector = [](const SmallVector<Value> &results,
  //                             std::string str) {
  //   assert(results.size() > 0);
  //   llvm::errs() << "shape: " << results.size() << "\n";
  //   llvm::errs() << str << ": ";
  //   for (auto [i, srcValue] : llvm::enumerate(results)) {
  //     llvm::errs() << srcValue << ", ";
  //   }
  //   llvm::errs() << "\n ";
  // };

  //   llvm::errs()
  //       << "\n [After readCurCoreAccValOnSMPtrs] Dump cur_core_acc_val:\n";
  //   dump1DSmallVector(cur_core_acc_val, "cur_core_acc_val");

  //  Add the SM Acc Val Per CoreTile
  // final accumulate(cur_core_acc_val & srcValue)

  //   for (unsigned srcIndex = 0; srcIndex < srcValues.size(); srcIndex++) {
  //     srcValues[srcIndex] =
  //         accumulate(helper, rewriter, cur_core_acc_val,
  //         srcValues[srcIndex]);
  //   }

  SmallVector<SmallVector<Value>> newSrcValues(srcValues.size());
  for (unsigned srcIndex = 0; srcIndex < srcValues.size(); srcIndex++) {
    newSrcValues[srcIndex] =
        accumulate(helper, rewriter, cur_core_acc_val, srcValues[srcIndex]);
  }

  // [dump][lm] final srcValues
  if (/*dump_Out_SMValue*/ false) {
    auto coreElemIdx = 0;
    auto operandIdx = 0;
    auto elemTy = newSrcValues[coreElemIdx][operandIdx].getType();

    std::string calFunc;
    if (elemTy.isF32()) {
      calFunc = "_ZN3xpu10printFloatEfi";
    } else if (elemTy.isInteger(32)) {
      calFunc = "_ZN3xpu8printIntEii";
    } else if (elemTy.isInteger(64)) {
      calFunc = "_ZN3xpu10printInt64Eli";
    }

    ValueRange operandValueRange({newSrcValues[coreElemIdx][operandIdx],
                                  /*custom_id*/ i32_val(3000)});
    mlir::LLVM::XPU::createDeviceCall(calFunc, rewriter, op, operandValueRange,
                                      loc);
  }

  for (unsigned srcIndex = 0; srcIndex < srcValues.size(); srcIndex++) {
    // core0 keeps its local prefix; when carrying across grid-stride
    // iterations it must add the incoming carry (except on the first
    // iteration). The combine region consumes all operands at once, so fold
    // the carry over the full operand vector in a single accumulate rather
    // than per operand (per-operand folding passes the wrong number of block
    // arguments to the combine region and asserts for multi-operand scans).
    SmallVector<Value> core0Vals = srcValues[srcIndex];
    if (!carryIn.empty()) {
      SmallVector<Value> carry(carryIn.begin(), carryIn.end());
      auto withCarry = accumulate(helper, rewriter, carry, srcValues[srcIndex]);
      for (unsigned k = 0; k < core0Vals.size(); ++k)
        core0Vals[k] =
            selectLike(rewriter, loc, isFirst, core0Vals[k], withCarry[k]);
    }
    for (unsigned operandIdx = 0; operandIdx < (helper.getXPUNumOperands() - 1);
         ++operandIdx) { // skip loopIndex
      srcValues[srcIndex][operandIdx] =
          selectLike(rewriter, loc, coreIdInGroupZero, core0Vals[operandIdx],
                     newSrcValues[srcIndex][operandIdx]);
    }
  }

  //   rewriter.create<LLVM::BrOp>(loc, mergeBlock);
  //   rewriter.setInsertionPointToStart(mergeBlock);
}

namespace {

struct XPUScanOpConversion
    : public ConvertOpToLLVMPattern<triton::xpu::ScanOp> {

  XPUScanOpConversion(LLVMTypeConverter &converter,
                      const xpu::TargetInfo &targetInfo, PatternBenefit benefit)
      : ConvertOpToLLVMPattern<triton::xpu::ScanOp>(converter, benefit),
        targetInfo(targetInfo) {}

  // Return the pointee type of the shared memory pointer for operand i.
  Type getElementType(triton::xpu::ScanOp op, int i) const {
    auto ty = getElementTypeOrSelf(op.getInputTypes()[i].getElementType());
    // Vectorized operands: the SM partials stay scalar (one per core), so
    // unwrap the vector element type for the scratch pointers.
    ty = getElementTypeOrSelf(ty);
    return getTypeConverter()->convertType(ty);
  }

  // Carry across grid-stride loop iterations is only meaningful when the loop
  // tiles the scan axis itself (e.g. a 1-D scan split into tiles, as in the
  // unique kernel's global cumsum). It must NOT fire when the loop iterates
  // over independent scans (e.g. the per-row scan of a 2-D tensor along the
  // last axis, where each row is a self-contained scan). Mirror
  // ReduceOp::isNeedLoopCacheResult so scan and reduce agree.
  /// Whether a grid-stride carry really runs for this scan.
  ///
  /// Why: isNeedLoopCarry() answers from the op's shape alone, but the carry
  /// only changes a result when the loop index can be non-zero -- the lowering
  /// selects the carry away on index 0 (isFirst). A scan the slicing loop never
  /// multiplied keeps a constant 0 there.
  bool hasRunningLoopCarry(triton::xpu::ScanOp op) const {
    if (!isNeedLoopCarry(op))
      return false;
    mlir::APInt loopIdx;
    if (mlir::matchPattern(op.getLoopIndex(), mlir::m_ConstantInt(&loopIdx)))
      return !loopIdx.isZero();
    return true;
  }

  /// Whether this scan's reverse form can be lowered.
  ///
  /// Why: a reverse scan is the forward scan of the reversed axis, reversed
  /// back. Two things carry the axis order: the elements one core owns (flipped
  /// in matchAndRewrite) and the core order across a group (flipped by the
  /// mirrored SM slot, see storeGroupAccumulator). On the vectorized path the
  /// lanes inside a chunk carry it as well and neither flip reaches them, and a
  /// running grid-stride carry would have to come from the NEXT iteration
  /// instead of the previous one.
  ///
  /// TODO(@claude): the vectorized path needs the lanes of each chunk reversed
  /// (scanThreadContiguousVectorElements), and a reverse scan with a running
  /// carry needs the carry to flow backwards through the slicing loop.
  bool canReverseScan(ScanLoweringHelper &helper,
                      triton::xpu::ScanOp op) const {
    return !helper.isVectorized() && !hasRunningLoopCarry(op);
  }

  bool isNeedLoopCarry(triton::xpu::ScanOp op) const {
    if (!op.getLoopIndex())
      return false;
    if (op.getAxis() == 1)
      return false;
    if (auto resultTy = dyn_cast<RankedTensorType>(op.getResult()[0].getType()))
      return resultTy.getShape().size() == 1;
    return true;
  }

  // Helper to compute the smem bases in both reductions and scans
  std::pair<SmallVector<Value>, SmallVector<Value>>
  getSmemBases(triton::xpu::ScanOp op, unsigned elems,
               ConversionPatternRewriter &rewriter,
               SmallVector<Value> *carryBases = nullptr) const {
    ScanLoweringHelper helper(op);
    SmallVector<int64_t> offsets;

    // Same contract as the reduce twin: getSMOffsets() returns null when the
    // predecessor id never recorded offsets (its scan was core-synchronous and
    // so never reached this function), and setSMOffsets() already treats that
    // as a zero offset.  [TODO]: find reduceOp and replace the last endOffset
    unsigned prevSMOffset = 0;
    if (helper.getScanId() != 0)
      if (const auto *prev = helper.getSMOffsets(helper.getScanId() - 1))
        prevSMOffset = prev->endOffset;

    auto loc = op.getLoc();
    // indices will store the index of the op operands in descending order
    // of their bitwidths
    // std::vector<unsigned> indices(op.getNumOperands() - 1); // skip loopIndex
    // std::iota(indices.begin(), indices.end(), 0);

    // std::sort(indices.begin(), indices.end(), [&](unsigned i, unsigned j) {
    //   if (i == op.getNumOperands() - 1 ||
    //       j == op.getNumOperands() - 1) { // skip loopIndex
    //     return false;
    //   }
    //   return op.getElementTypes()[i].getIntOrFloatBitWidth() >
    //          op.getElementTypes()[j].getIntOrFloatBitWidth();
    // });

    // Assign base index to each operand in their order in indices
    std::map<unsigned, Value> indexToBase;
    indexToBase[0] =
        LLVM::getSharedMemoryBase(loc, rewriter, targetInfo, op.getOperation());
    // add prev reduceOp used sm bytes offset
    indexToBase[0] =
        gep(ptr_ty(rewriter.getContext(), 2), getElementType(op, 0),
            indexToBase[0], i32_val(prevSMOffset));

    offsets.push_back((getElementType(op, 0).getIntOrFloatBitWidth() * elems) /
                      8);
    for (unsigned i = 1; i < (op.getNumOperands() - 1); ++i) { // skip loopIndex
      indexToBase[i] =
          gep(ptr_ty(rewriter.getContext(), 2), getElementType(op, i),
              indexToBase[i - 1], i32_val(elems));
      offsets.push_back(
          (getElementType(op, i).getIntOrFloatBitWidth() * elems) / 8);
    }

    // smemBases[k] is the base pointer for the k-th operand
    SmallVector<Value> smemBases(op.getNumOperands() - 1);     // skip loopIndex
    for (unsigned i = 0; i < (op.getNumOperands() - 1); ++i) { // skip loopIndex
      smemBases[i] = indexToBase[i];
    }

    // accCacheSmemBases[k] is the base pointer for the k-th operand which
    // is the prev accmulate result
    SmallVector<Value> accCacheSmemBases(op.getNumOperands() -
                                         1); // skip loopIndex
    std::map<unsigned, Value> indexToBaseForAccCache;
    indexToBaseForAccCache[0] = gep(ptr_ty(rewriter.getContext(), 2),
                                    getElementType(op, op.getNumOperands() - 2),
                                    smemBases.back(), i32_val(elems));
    offsets.push_back((getElementType(op, 0).getIntOrFloatBitWidth() * elems) /
                      8);
    for (unsigned i = 1; i < (op.getNumOperands() - 1); ++i) { // skip loopIndex
      indexToBaseForAccCache[i] =
          gep(ptr_ty(rewriter.getContext(), 2), getElementType(op, i),
              indexToBaseForAccCache[i - 1], i32_val(elems));
      offsets.push_back(
          (getElementType(op, i).getIntOrFloatBitWidth() * elems) / 8);
    }

    for (unsigned i = 0; i < (op.getNumOperands() - 1); ++i) { // skip loopIndex
      accCacheSmemBases[i] = indexToBaseForAccCache[i];
    }

    // Persistent carry region (1 slot per operand) used to accumulate a scan
    // across grid-stride loop iterations. It lives just past the accCache
    // region and is recorded in `offsets` so later scans/reduces don't reuse
    // it. Only populated when the caller asks (scan inside a loop).
    if (carryBases) {
      carryBases->resize(op.getNumOperands() - 1);
      std::map<unsigned, Value> indexToBaseForCarry;
      indexToBaseForCarry[0] = gep(ptr_ty(rewriter.getContext(), 2),
                                   getElementType(op, op.getNumOperands() - 2),
                                   accCacheSmemBases.back(), i32_val(elems));
      offsets.push_back((getElementType(op, 0).getIntOrFloatBitWidth()) / 8);
      for (unsigned i = 1; i < (op.getNumOperands() - 1); ++i) {
        indexToBaseForCarry[i] =
            gep(ptr_ty(rewriter.getContext(), 2), getElementType(op, i),
                indexToBaseForCarry[i - 1], i32_val(1));
        offsets.push_back((getElementType(op, i).getIntOrFloatBitWidth()) / 8);
      }
      for (unsigned i = 0; i < (op.getNumOperands() - 1); ++i)
        (*carryBases)[i] = indexToBaseForCarry[i];
    }

    helper.setSMOffsets(helper.getScanId(), offsets);
    return {smemBases, accCacheSmemBases};
  }

  // For each set of contiguous elements within a thread we store the partial
  // reduction into shared memory. Each parallel scan and each group will
  // store its own partial reductions. The shared memory is organized as
  // follow:
  /// \param slotId the SM slot this core's partial belongs to. It is the core
  /// id for a forward scan; a reverse scan passes the mirrored id, which is
  /// what makes the prefix below run from the other end of the group.
  static void storeGroupAccumulator(SmallVector<SmallVector<Value>> &srcValues,
                                    ConversionPatternRewriter &rewriter,
                                    ScanLoweringHelper &helper, Value laneId,
                                    Value groupId, Value slotId,
                                    SmallVector<Value> smemBases,
                                    SmallVector<Type> smemTypes) {
    Location loc = helper.getXPULoc();
    Value threadId = mlir::LLVM::XPU::getThreadId(rewriter, loc);

    for (unsigned srcIndex = 0; srcIndex < srcValues.size(); srcIndex++) {
      // Only consider the last element of each contiguous chunk of elements.
      if (srcIndex != srcValues.size() - 1)
        continue;

      auto lastElement = srcValues[srcIndex];

      for (unsigned i = 0; i < lastElement.size();
           ++i) { // lastElement.size() == operand size
        // Vectorized: the exchanged partial is the chunk's last lane, i.e.
        // this core's running total. The SM partials stay scalar.
        Value partial = lastElement[i];
        if (auto vecTy = dyn_cast<VectorType>(partial.getType()))
          partial = extract_element(vecTy.getElementType(), partial,
                                    i32_val(vecTy.getNumElements() - 1));
        Value writePtr =
            gep(ptr_ty(rewriter.getContext(), 2), smemTypes[i], smemBases[i],
                /*writeOffset*/ slotId);
        store_sm(partial, writePtr);
      }
    }
  }

  LogicalResult
  matchAndRewrite(triton::xpu::ScanOp op, OpAdaptor adaptor,
                  ConversionPatternRewriter &rewriter) const override {
    ScanLoweringHelper helper(op);
    auto loc = helper.getXPULoc();

    Value threadId = mlir::LLVM::XPU::getThreadId(rewriter, loc);
    unsigned groupSizeInt = helper.getIntraGroupSizeWithUniqueData();
    Value groupSize = i32_val(groupSizeInt);
    Value groupId = udiv(threadId, groupSize);
    Value laneId = urem(threadId, groupSize);

    // dim-0: coreElems
    // dim-1: operandNums
    auto srcValues =
        unpackInputs(loc, op, adaptor, rewriter, *getTypeConverter());

    auto dump2DSmallVector =
        [](const SmallVector<SmallVector<Value>> &srcValues, std::string str) {
          assert(srcValues.size() > 0 && srcValues[0].size() > 0);
          llvm::errs() << "shape: " << srcValues.size() << "x"
                       << srcValues[0].size() << "\n";
          for (auto [i, srcValue] : llvm::enumerate(srcValues)) {
            llvm::errs() << str << "[" << i << "]: ";

            for (auto [j, srcVal] : llvm::enumerate(srcValue)) {
              llvm::errs() << srcVal << ", ";
            }
            llvm::errs() << "\n ";
          }
        };

    // llvm::errs() << "\n [After unpackInputs] Dump srcValues:\n";
    // dump2DSmallVector(srcValues, "srcValues");

    // [dump][lm] operand-0: src[:][0]   or  operand-1 src[:][1]
    if (/*dump_srcValue*/ false) {
      auto operandIdx = 1;
      std::string calFunc;
      auto elemTy = srcValues[0][operandIdx].getType();

      for (size_t cnt = 0; cnt < srcValues.size(); ++cnt) {
        if (elemTy.isF32()) {
          calFunc = "_ZN3xpu10printFloatEfi";
        } else if (elemTy.isInteger(32)) {
          calFunc = "_ZN3xpu8printIntEii";
        } else if (elemTy.isInteger(64)) {
          calFunc = "_ZN3xpu10printInt64Eli";
        }
        ValueRange operandValueRange(
            {srcValues[cnt][operandIdx], i32_val(cnt + 400)});
        mlir::LLVM::XPU::createDeviceCall(calFunc, rewriter, op,
                                          operandValueRange, loc);
      }
    }

    // A reverse scan runs as the forward scan of the reversed axis, reversed
    // back below. Only the order of the elements this core owns is flipped, so
    // the axis has to stay inside the core -- see canReverseInRegisters().
    bool isReverse = op.getReverse();
    if (isReverse && !canReverseScan(helper, op))
      return op.emitError("reverse scan is not lowered for a vectorized scan "
                          "or one that carries a running total across loop "
                          "iterations");
    if (isReverse)
      std::reverse(srcValues.begin(), srcValues.end());
    // The second half of the flip: a core's partial goes to the mirrored slot
    // of its group, so the SM prefix below hands each core the total of the
    // cores AFTER it instead of before it.
    Value scanSlotId = threadId;
    // Preserve the single-group path without an extra lane mask.
    Value ownsFirstPosition =
        icmp_eq(groupSizeInt == 64 ? threadId : laneId, i32_val(0));
    if (isReverse) {
      Value lastLane = sub(groupSize, i32_val(1));
      scanSlotId = add(mul(groupId, groupSize), sub(lastLane, laneId));
      // Reversed, the core that has nothing before it is the LAST one.
      ownsFirstPosition = icmp_eq(laneId, lastLane);
    }

    // Scan contiguous elements in a thread and update `srcValues`.
    if (helper.isVectorized())
      scanThreadContiguousVectorElements(srcValues, rewriter, helper);
    else
      scanThreadContiguousElements(srcValues, rewriter, helper);
    // llvm::errs() << "\n After scanThreadContiguousElements:"
    //              << op->getParentOfType<ModuleOp>() << "\n";
    // llvm::errs() << "\n [After scanThreadContiguousElements] Dump
    // srcValues:\n"; dump2DSmallVector(srcValues, "srcValues");

    if (!helper.isCoreSynchronous()) {
      // llvm::errs() << "\n [Before getSmemBases]:\n"
      //              << op->getParentOfType<ModuleOp>() << "\n";
      // helper.dumpSMOffsets();

      auto elems = helper.getScratchSizeInElemsXPU();
      // A scan whose axis is tiled across a grid-stride loop carries a running
      // total across iterations via a persistent SM slot. Only allocate/use
      // the carry machinery in that case (see isNeedLoopCarry); a per-row scan
      // of a 2-D tensor must not carry between rows.
      bool hasCarry = isNeedLoopCarry(op);
      SmallVector<Value> carryBases;
      auto [smemBases, accSmemBases] =
          getSmemBases(op, elems, rewriter, hasCarry ? &carryBases : nullptr);

      // llvm::errs() << "\n [After getSmemBases]:\n"
      //              << op->getParentOfType<ModuleOp>() << "\n";
      // helper.dumpSMOffsets();

      SmallVector<Type> smemTypes(op.getNumOperands() -
                                  1); // skip skip loopIndex
      for (unsigned i = 0; i < (op.getNumOperands() - 1);
           ++i) { // skip skip loopIndex
        smemTypes[i] = getElementType(op, i);
      }

      xpu_barrier(); // Deal with Cumcum(Reduce+Scan) Case

      storeGroupAccumulator(srcValues, rewriter, helper, laneId, groupId,
                            scanSlotId, smemBases, smemTypes);

      // Read the carry produced by the previous grid-stride iteration. It is
      // combined into core0's prefix by applyLastElemScanOnSM /
      // applyCoreElemScanWithSMAcc, which select it away on the first
      // iteration (isFirst) instead of relying on a hardcoded identity. Read
      // it BEFORE applyLastElemScanOnSM overwrites the carry slot with this
      // iteration's total.
      SmallVector<Value> carryIn;
      Value isFirst;
      if (hasCarry) {
        Value loopIdx = adaptor.getLoopIndex();
        Value zeroIdx = rewriter.create<LLVM::ConstantOp>(
            loc, loopIdx.getType(),
            rewriter.getIntegerAttr(loopIdx.getType(), 0));
        isFirst = icmp_eq(loopIdx, zeroIdx);
        for (unsigned k = 0; k < (op.getNumOperands() - 1); ++k) {
          Type ety = smemTypes[k];
          carryIn.push_back(load_sm(ety, carryBases[k]));
        }
      }

      // [dump][sm] operand-0: sm[0]-sm[63]   or  operand-1 sm[64]-sm[127]
      if (/*dump_In_SMValue*/ false) {
        auto operandIdx = 1; // first operand

        for (int core_id_offset = 0; core_id_offset < 64; ++core_id_offset) {
          auto elemTy = smemTypes[operandIdx];
          Value loadPtr = gep(ptr_ty(rewriter.getContext(), 2), elemTy,
                              smemBases[operandIdx], i32_val(core_id_offset));
          Value loadVal = load_sm(elemTy, loadPtr);

          std::string calFunc;
          if (elemTy.isF32()) {
            calFunc = "_ZN3xpu15printFloat_specEfiii";
          } else if (elemTy.isInteger(32)) {
            calFunc = "_ZN3xpu13printInt_specEiiii";
          } else if (elemTy.isInteger(64)) {
            calFunc = "_ZN3xpu15printInt64_specEliii";
          }

          ValueRange operandValueRange(
              {loadVal, /*cluster_id*/ i32_val(0), /*core_id*/ i32_val(0),
               /*custom_id*/ i32_val(500 + core_id_offset)});
          mlir::LLVM::XPU::createDeviceCall(calFunc, rewriter, op,
                                            operandValueRange, loc);
        }
      }

      // llvm::errs() << "\n After storeGroupAccumulator:\n"
      //              << op->getParentOfType<ModuleOp>() << "\n";
      //   llvm::errs() << "\n [After storeGroupAccumulator] Dump srcValues:\n";
      //   dump2DSmallVector(srcValues, "srcValues");

      xpu_barrier();

      // Read back the partial reduction of each warp and accumulate them
      // based on warpId.
      applyLastElemScanOnSM(srcValues, rewriter, targetInfo, helper, smemBases,
                            accSmemBases, smemTypes, groupId, laneId, op,
                            carryIn, carryBases, isFirst);
      // llvm::errs() << "\n After applyLastElemScanOnSM:\n"
      //              << op->getParentOfType<ModuleOp>() << "\n";

      xpu_barrier();

      // [dump][sm] operand-0: sm_acc[0]-sm_acc[63]   or  operand-1
      // sm_acc[64]-sm_acc[127] sm_acc = sm[128]
      if (/*dump_Out_SMValue*/ false) {
        auto operandIdx = 1; // first operand

        for (int core_id_offset = 0; core_id_offset < 64; ++core_id_offset) {
          auto elemTy = smemTypes[operandIdx];
          Value loadPtr =
              gep(ptr_ty(rewriter.getContext(), 2), elemTy,
                  accSmemBases[operandIdx], i32_val(core_id_offset));
          Value loadVal = load_sm(elemTy, loadPtr);

          std::string calFunc;
          if (elemTy.isF32()) {
            calFunc = "_ZN3xpu15printFloat_specEfiii";
          } else if (elemTy.isInteger(32)) {
            calFunc = "_ZN3xpu13printInt_specEiiii";
          } else if (elemTy.isInteger(64)) {
            calFunc = "_ZN3xpu15printInt64_specEliii";
          }

          ValueRange operandValueRange(
              {loadVal, /*cluster_id*/ i32_val(0), /*core_id*/ i32_val(0),
               /*custom_id*/ i32_val(600 + core_id_offset)});
          mlir::LLVM::XPU::createDeviceCall(calFunc, rewriter, op,
                                            operandValueRange, loc);
        }
      }
      xpu_barrier();

      // llvm::errs() << "\n Before applyCoreElemScanWithSMAcc:\n"
      //              << op->getParentOfType<ModuleOp>() << "\n";
      // Then update each chunk of contiguous elements by
      // adding the accumulated value from the previous lane.
      applyCoreElemScanWithSMAcc(srcValues, rewriter, targetInfo, helper,
                                 smemBases, accSmemBases, smemTypes, groupId,
                                 laneId, scanSlotId, ownsFirstPosition, op,
                                 carryIn, isFirst);
      // llvm::errs() << "\n After applyCoreElemScanWithSMAcc:\n"
      //              << op->getParentOfType<ModuleOp>() << "\n";

      // dump operand-0: sm_acc[0]-sm_acc[63]   or  operand-1
      // sm_acc[64]-sm_acc[127] sm_acc = sm[128]
      if (/*dump_Out_SMValue*/ false) {
        auto operandIdx = 0; // first operand

        for (int core_id_offset = 0; core_id_offset < 64; ++core_id_offset) {
          auto elemTy = smemTypes[operandIdx];
          Value loadPtr =
              gep(ptr_ty(rewriter.getContext(), 2), elemTy,
                  accSmemBases[operandIdx], i32_val(core_id_offset));
          Value loadVal = load_sm(elemTy, loadPtr);

          std::string calFunc;
          if (elemTy.isF32()) {
            calFunc = "_ZN3xpu15printFloat_specEfiii";
          } else if (elemTy.isInteger(32)) {
            calFunc = "_ZN3xpu13printInt_specEiiii";
          } else if (elemTy.isInteger(64)) {
            calFunc = "_ZN3xpu15printInt64_specEliii";
          }

          ValueRange operandValueRange(
              {loadVal, /*cluster_id*/ i32_val(0), /*core_id*/ i32_val(0),
               /*custom_id*/ i32_val(700 + core_id_offset)});
          mlir::LLVM::XPU::createDeviceCall(calFunc, rewriter, op,
                                            operandValueRange, loc);
        }
      }

      //   llvm::errs() << "\n [After applyCoreElemScanWithSMAcc] Dump
      //   srcValues:\n"; dump2DSmallVector(srcValues, "srcValues");

      xpu_barrier();
    }

    auto transpose = [](const SmallVector<SmallVector<Value>> &v) {
      assert(v.size() > 0 && v[0].size() > 0);
      auto ret = SmallVector<SmallVector<Value>>(v[0].size(),
                                                 SmallVector<Value>(v.size()));
      for (int i = 0; i < v.size(); ++i) {
        for (int j = 0; j < v[0].size(); ++j) {
          ret[j][i] = v[i][j];
        }
      }
      return ret;
    };

    auto valuesTransposed = transpose(srcValues);
    // llvm::errs() << "\n After transpose:" << op->getParentOfType<ModuleOp>()
    //              << "\n";
    // llvm::errs() << "\n [After transpose] Dump valuesTransposed:\n";
    // dump2DSmallVector(valuesTransposed, "valuesTransposed");

    SmallVector<Value> results(op.getNumOperands() - 1); // skip loopIndex
    // Undo the input flip, so element i carries the scan of i..n-1.
    if (isReverse)
      for (SmallVector<Value> &values : valuesTransposed)
        std::reverse(values.begin(), values.end());

    for (unsigned i = 0; i < (op.getNumOperands() - 1); ++i) { // skip loopIndex
      auto resultTy = dyn_cast<RankedTensorType>(op.getResult()[i].getType());
      results[i] = packLLElements(loc, getTypeConverter(), valuesTransposed[i],
                                  rewriter, resultTy);
    }

    auto dump1DSmallVector = [](const SmallVector<Value> &results,
                                std::string str) {
      assert(results.size() > 0);
      llvm::errs() << "shape: " << results.size() << "\n";
      llvm::errs() << str << ": ";
      for (auto [i, srcValue] : llvm::enumerate(results)) {
        llvm::errs() << srcValue << ", ";
      }
      llvm::errs() << "\n ";
    };

    // llvm::errs() << "\n Before replaceOp:" << op->getParentOfType<ModuleOp>()
    //              << "\n";
    // llvm::errs() << "\n [Before replaceOp] Dump results:\n";
    // dump1DSmallVector(results, "results");

    rewriter.replaceOp(op, results);

    // llvm::errs() << "\n After replaceOp:" << op->getParentOfType<ModuleOp>()
    //              << "\n";
    return success();
  }

private:
  const TargetInfoBase &targetInfo;

  SmallVector<SmallVector<Value>>
  unpackInputs(Location loc, triton::xpu::ScanOp op,
               triton::xpu::ScanOpAdaptor adaptor,
               ConversionPatternRewriter &rewriter,
               const LLVMTypeConverter &converter) const {
    auto types = op.getInputTypes();
    auto operands = adaptor.getOperands();
    unsigned srcElems = getTotalElemsPerThread(types[0]);
    SmallVector<SmallVector<Value>> srcValues(srcElems);
    for (unsigned i = 0; i < (op.getNumOperands() - 1); ++i) { // skip loopIndex
      auto values = unpackLLElements(loc, operands[i], rewriter);

      assert(values.size() == srcValues.size());
      for (unsigned j = 0; j < srcValues.size(); ++j) {
        srcValues[j].push_back(values[j]);
      }
    }
    return srcValues;
  }
};

} // namespace

void mlir::triton::xpu::populateScanOpToLLVMPatterns(
    LLVMTypeConverter &typeConverter, RewritePatternSet &patterns,
    const TargetInfo &targetInfo, PatternBenefit benefit) {
  patterns.add<XPUScanOpConversion>(typeConverter, targetInfo, benefit);
}
