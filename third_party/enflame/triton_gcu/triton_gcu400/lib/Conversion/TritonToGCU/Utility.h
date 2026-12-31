/**
 * Copyright 2024-2026 Enflame. All Rights Reserved.
 *
 * Licensed under the Apache License, Version 2.0 (the "License");
 * you may not use this file except in compliance with the License.
 * You may obtain a copy of the License at
 *
 *  http://www.apache.org/licenses/LICENSE-2.0
 *
 * Unless required by applicable law or agreed to in writing, software
 * distributed under the License is distributed on an "AS IS" BASIS,
 * WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
 * See the License for the specific language governing permissions and
 * limitations under the License.
 */

#ifndef KURAMA_TRITONGPU_TO_GCU_UTILITY_H
#define KURAMA_TRITONGPU_TO_GCU_UTILITY_H

#include <map>
#include <string>
#include <utility>
#include <vector>

#include "Constants.h"
#include "Dialect/TritonGCU/IR/TritonGCUDialect.h"
#include "mlir/Dialect/Affine/IR/AffineOps.h"
#include "mlir/Dialect/Arith/IR/Arith.h"
#include "mlir/Dialect/Func/IR/FuncOps.h"
#include "mlir/Dialect/GPU/IR/GPUDialect.h"
#include "mlir/Dialect/MemRef/IR/MemRef.h"
#include "mlir/Dialect/SCF/IR/SCF.h"
#include "mlir/Dialect/Vector/IR/VectorOps.h"
#include "mlir/IR/AffineMap.h"
#include "mlir/IR/Builders.h"
#include "mlir/IR/BuiltinAttributeInterfaces.h"
#include "mlir/IR/BuiltinAttributes.h"
#include "mlir/IR/BuiltinTypeInterfaces.h"
#include "mlir/IR/BuiltinTypes.h"
#include "mlir/IR/Dominance.h"
#include "mlir/IR/IRMapping.h"
#include "mlir/IR/MLIRContext.h"
#include "mlir/IR/Value.h"
#include "mlir/IR/ValueRange.h"
#include "mlir/IR/Visitors.h"
#include "mlir/Pass/Pass.h"
#include "mlir/Support/LLVM.h"
#include "mlir/Support/LogicalResult.h"
#include "mlir/Transforms/DialectConversion.h"
#include "llvm/ADT/DenseMap.h"
#include "llvm/ADT/DenseSet.h"
#include "llvm/ADT/STLFunctionalExtras.h"
#include "llvm/ADT/SmallPtrSet.h"
#include "llvm/ADT/SmallVector.h"

namespace mlir {

namespace triton {
namespace gcu {

/// Resolves a value to the one the IR will hold once the in-flight dialect
/// conversion commits. Inside a conversion (rollback mode) a replacement can be
/// registered before it actually reaches the IR.
using ValueRemapFn = llvm::function_ref<Value(Value)>;

class FirstLastUserAnalysis;

struct TagInfo {
  mlir::Value tag;
  mlir::Value idx;
  bool isShared;

  /// True when this tag's DTE transfer notifies the pipeline on completion (a
  /// pipelined copy whose pipe is cluster-scoped / Workgroup) instead of being
  /// waited on. A cluster-scoped pipe slot is filled by a DTE copy into a peer
  /// CTA's buffer, and that copy's completion advances the pipe barrier itself,
  /// so no explicit completion wait may be created for it -- the consumer's
  /// pipeline wait is what orders the data.
  ///
  /// Carried on the tag rather than as a local bool at the one lowering that
  /// happens to know the pipe, so that every wait site (WaitGcuLoadStore and
  /// anything reachable from a tag handed to a helper) can suppress its wait
  /// without re-deriving it from the op.
  bool notifyPipeline = false;

  TagInfo() = default;
  TagInfo(mlir::Value tag, mlir::Value idx, bool isShared,
          bool notifyPipeline = false)
      : tag(tag), idx(idx), isShared(isShared), notifyPipeline(notifyPipeline) {
  }
  TagInfo(const TagInfo &other) = default;
  TagInfo(TagInfo &&other) = default;

  TagInfo &operator=(const TagInfo &other) = default;
  TagInfo &operator=(TagInfo &&other) = default;

  bool isSharedTag() const { return isShared; }

  /// Whether a completion wait must be suppressed for this tag.
  bool notifiesPipeline() const { return notifyPipeline; }
  void setNotifyPipeline(bool value) { notifyPipeline = value; }

  bool isAsync() const {
    auto op = idx.getDefiningOp();
    if (!llvm::isa<arith::ConstantIndexOp>(op)) {
      llvm::report_fatal_error("idx is not a ConstantIndexOp op");
    }
    auto constIndxOp = llvm::cast<arith::ConstantIndexOp>(op);
    return constIndxOp.value() != 0;
  }

  mlir::Value getTag() const { return tag; }

  mlir::Value getIdx() const { return idx; }
  int32_t getIdxInt() const {
    auto op = idx.getDefiningOp();
    if (!llvm::isa<arith::ConstantIndexOp>(op)) {
      llvm::report_fatal_error("idx is not a ConstantIndexOp op");
    }
    auto constIndxOp = llvm::cast<arith::ConstantIndexOp>(op);
    return constIndxOp.value();
  }
};

// DTE synchronization tag budget for a SIP (gcu400/410). A SIP is split into
// `kernelSlotPerSip` kernel slots, a slot hosts at most `maxWarpPerSlot` warps,
// and the SIP owns `dteTagSizePerSip` tags in total.
constexpr static int32_t maxWarpPerSlot = 4;
constexpr static int32_t dteTagSizePerSip = 11;
constexpr static int32_t kernelSlotPerSip = 2;

class DTETagPool {
public:
  DTETagPool(mlir::Operation *entryFunc, int32_t numWarps,
             bool useAsyncSharedTag, bool useAllTags = false);

  ~DTETagPool() { updateUsedSize(); }

  TagInfo getPrivateSyncTagInfo(mlir::Operation *op);
  TagInfo tryGetPrivateAsyncTagInfo(mlir::Operation *op);
  TagInfo getSharedSyncTagInfo(mlir::Operation *op);
  TagInfo tryGetSharedAsyncTagInfo(mlir::Operation *op);

  /// reserveSharedTagRun keyed by the copy's unique id: the replicas of one
  /// logical copy_global_to_local (split per producer_commit by
  /// TritonGCUInsertProducerFences) share a single run. -1 if no run fits.
  int32_t reserveSharedTagRunForId(int32_t id, int32_t count);

  /// Mark the shared-tag run [base, base+count) as notify-pipeline DTEs (their
  /// completion advances a pipe barrier). Baked into the shared-tag alloc's
  /// kNotifyPipelineTags attribute by updateUsedSize.
  void markNotifyTagRun(int32_t base, int32_t count);

  void setMap(Operation *op, TagInfo tagInfo);
  bool isExistInMap(Operation *op) const;
  void releaseMap(Operation *op);

  Type getPrivateTagsType();
  Type getSharedTagsType();

  /// Tag memref for DMA sync; must be a value visible in `op`'s region (e.g.
  /// partition block arg for isolated `warp_specialize` partition regions).
  Value getPrivateTagsValue(Operation *op);
  Value getSharedTagsValue(Operation *op);

  void updateUsedSize();

  void setPrivateFuncNameMap(Operation *op, int argNum);
  void setSharedFuncNameMap(Operation *op, int argNum);

private:
  int32_t reserveSharedTagRun(int32_t count);

private:
  /// tt.load.async attribute is true, use async shared tag.
  /// at the same time, we don't use async private tag.
  bool useAsyncSharedTag;

  /// if sync shared tag is not used, we don't need to allocate shared tag.
  bool usedSyncSharedTag;

  int32_t sTagsSize;
  int32_t pTagsSize;

  int32_t sTagsPeakSize;
  int32_t pTagsPeakSize;

  /// To recognize unused tag in all tags 'tagsAllocOp'
  std::vector<bool> pTagsBitset;
  std::vector<bool> sTagsBitset;

  ///  All tags
  mlir::Operation *sTagsAllocOp;
  mlir::Operation *pTagsAllocOp;

  /// before the operation, we can release corresponding tag.
  llvm::DenseMap<Operation *, std::vector<TagInfo>> op2TagInfoMap;

  /// copy id -> base of the shared-tag run reserved for its replicas.
  llvm::DenseMap<int32_t, int32_t> copyIdToTagBase;

  /// shared-tag indices whose DTE notifies its pipeline (kNotifyPipelineTags).
  std::vector<int32_t> notifyTagIndices;

  /// All tags locate at callee func's argument.
  llvm::DenseMap<llvm::StringRef, int32_t> pTagsArgPosMap;
  llvm::DenseMap<llvm::StringRef, int32_t> sTagsArgPosMap;
};

bool isExpensiveView(triton::ExpandDimsOp op);

bool isExpensiveView(triton::ReshapeOp op);

bool isZeroCopy(triton::gpu::ConvertLayoutOp op);

bool isZeroCopyOp(Operation *op);

} // namespace gcu
} // namespace triton

int32_t getMasterThreadId(Operation *op, int32_t defaultWarpId = 0);
int32_t getMasterThreadId(Region *region, int32_t defaultWarpId = 0);
int32_t getNumWarpsForRegion(Region *region, int32_t kernelNumWarps);
void captureValuesToWarpSpecializeOp(Operation *entryFunc, Value capture);
Value getShareDTETag(OpBuilder &builder, Operation *op);
DenseSet<unsigned> getSlicedAxies(Type type);
SmallVector<Value, 4> getWarpIds(OpBuilder &builder, Location loc, Type type);
SmallVector<Value, 4> getElemsPerThread(OpBuilder &builder, Location loc,
                                        Type type);
bool isOnlyHighestDimSplit(ArrayRef<unsigned> warpsPerCTA);
/// Returns true when the layout does not distribute the tensor across
/// threads/warps: each thread's chunk covers the whole logical shape, so the
/// lowered private buffer is one contiguous alias of the tensor regardless of
/// the layout kind (blocked, slice, ...).
bool isUndistributed(RankedTensorType type);
bool isMustAliasOp(OpOperand &use);

mlir::Operation *
promoteLastUser(std::pair<Operation *, int> &lastUser,
                triton::gcu::FirstLastUserAnalysis &userAnalysis,
                std::map<Operation *, Operation *> &replaced2Origin);

void addDeallocAfterLastUser(OpBuilder &builder,
                             std::pair<Operation *, int> lastUser, Value alloc);
Value syncAllocOp(OpBuilder &builder, Location &loc,
                  std::pair<Operation *, int> lastUser,
                  triton::gcu::FirstLastUserAnalysis &userAnalysis,
                  std::map<Operation *, Operation *> &replaced2Origin,
                  MemRefType type, int64_t memoryAlignment = INVALID_ALIGNMENT);

void createPrintfOp(OpBuilder &rewriter, Location loc,
                    ::llvm::StringRef printOpPrefix, bool hex, Value value);

void enterTritionOp(ConversionPatternRewriter &rewriter, Operation *ttParent);

void leaveTritionOp(ConversionPatternRewriter &rewriter, Operation *ttParent);

void doMemFence(OpBuilder &rewriter, Operation *op);

void doMemsetConfig(OpBuilder &rewriter, Location loc, Value output, Value v,
                    triton::gcu::TagInfo tag, Value pipeline = Value());

void doMemset(OpBuilder &rewriter, triton::gcu::TagInfo tag, Operation *op,
              Value output, Value v, int totalNumElems);

bool canUseSubView(Type srcType, Type dstType);

Value loadFromSharedMem(OpBuilder &builder, triton::gcu::TagInfo tag, Type type,
                        Value buffer, bool onlyThread0,
                        std::pair<Operation *, int> lastTTUser,
                        std::pair<Operation *, int> firstTTUser,
                        triton::gcu::FirstLastUserAnalysis &userAnalysis,
                        std::map<Operation *, Operation *> &replaced2Origin);
Value CopyFromSharedMem(OpBuilder &builder, triton::gcu::TagInfo tag, Type type,
                        Value buffer, bool onlyThread0,
                        std::pair<Operation *, int> lastTTUser,
                        std::pair<Operation *, int> firstTTUser,
                        triton::gcu::FirstLastUserAnalysis &userAnalysis,
                        std::map<Operation *, Operation *> &replaced2Origin);

void storeToSharedMem(OpBuilder &builder, triton::gcu::TagInfo tag,
                      TensorType type, Value sharedBuffer, Value buffer,
                      bool onlyThread0);
Value storeToSharedMem(OpBuilder &builder, triton::gcu::TagInfo tag,
                       TensorType type, Value buffer, bool onlyThread0,
                       std::pair<Operation *, int> lastTTUser,
                       triton::gcu::FirstLastUserAnalysis &userAnalysis,
                       std::map<Operation *, Operation *> &replaced2Origin);

// Vector-load/store a per-thread block (dims `elemsPerThread` of the full
// tensor `tensorShape`) between a private buffer (flattened to the block size)
// and a flat shared staging buffer. Arbitrary rank: the last dim is the vector
// width, leading dims are moved per-point (strided when the warp split is not
// only on dim 0). Handles the GCU400 512-byte minimum granularity (masked
// vector load/store with a partial mask when a run is < 512 bytes).
void storeToSharedMemVector(OpBuilder &builder, Location loc, Value srcBuf,
                            RankedTensorType srcType, Value sharedBuf);
Value storeToSharedMemVector(
    OpBuilder &builder, Value srcBuf, RankedTensorType srcType,
    std::pair<Operation *, int> lastUser,
    triton::gcu::FirstLastUserAnalysis &userAnalysis,
    std::map<Operation *, Operation *> &replaced2Origin);
Value loadFromSharedMemVector(
    OpBuilder &builder, Value sharedBuf, RankedTensorType dstType,
    MemRefType dstResTy, std::pair<Operation *, int> lastUser,
    triton::gcu::FirstLastUserAnalysis &userAnalysis,
    std::map<Operation *, Operation *> &replaced2Origin);

MemRefType getMemRefTypeFromSharedMem(RankedTensorType tType, Type elemType);
// Heuristic: prefer the Sip vector load/store engine for a tensor whose
// per-thread footprint is small and whose outer dims span few rows/chunks.
bool bestUseSipLoadStore(RankedTensorType tensorTy);

// Build a per-warp view of `baseMemRef` (shared or distributed) typed as the
// per-thread memref of `dstTensorTy`: fold the per-warp offset into the base
// address and wrap it into a memref::ViewOp.
Value createPerWarpView(OpBuilder &rewriter, Location loc, Value baseMemRef,
                        RankedTensorType dstTensorTy);

// Cast a shared buffer (addr 2) to a generic (addr 0) per-thread memref view
// of the distributed `dstType` without data movement: reinterpret the buffer
// at the per-thread shape within the shared space, then memory-space cast.
Value castFromSharedMem(OpBuilder &rewriter, Location loc, Value sharedSrc,
                        RankedTensorType dstType);

// Return a per-warp subview of `sharedBuffer` typed for the distributed
// `type` (used for dot operands loaded from shared memory).
Value loadFromSharedMemForDotOperand(OpBuilder builder, Type type,
                                     Value sharedBuffer);
// ---------------------------------------------------------------------------
// TLE memory-space hint helpers (tle.gpu.memory_space).
// See Constants.h for the marker attributes.
// ---------------------------------------------------------------------------

// Create a per-warp view into an existing shared-memory tile.
//
// The returned memref has exactly the type of the private per-thread buffer of
// a tensor of type `type` (identity layout, default address space), but points
// at the warp's own chunk of the shared tile. It lets a producer write its
// result straight into shared memory with the regular store path instead of
// writing a private buffer and then deslicing it into the tile. This mirrors
// the alias branch of loadFromSharedMem (memref.view over the smem base
// address with the warp offset folded in), which is used for the read side.
//
// Returns a null Value when the per-warp chunk is not contiguous in the tile
// (canUseSubView() is false), in which case the caller must fall back to a
// private buffer.
Value getSharedTileWarpView(OpBuilder &builder, Type type, Value sharedTile);

// Build the memref type of the shared tile that holds `tensorType`: logical
// shape, identity layout, address space 2. This is the type the type converter
// gives a !ttg.memdesc, so local_alloc/local_load lower consistently.
MemRefType getSharedTileType(RankedTensorType tensorType);

// Constant element offset of a shared-memory descriptor view into its L1
// allocation, i.e. the number of elements the view skips:
//   ttg.local_alloc                  -> 0
//   ttg.memdesc_index %src[const i]  -> offset(%src) + i * inner elems
//   ttg.memdesc_reinterpret %src     -> offset(%src)
// Returns nullopt for a dynamic index or an unrecognized producer, which is
// exactly the set of destinations a direct store cannot address statically.
std::optional<int64_t> getConstantMemDescOffset(Value v);

// Prove that `v` is one specific integer constant. The defining op is asked to
// fold itself first, which covers the arithmetic over constants which uses for
// ping-pong slot (`arith.subi %c1, %c1`); index-typed expressions the folding
// hook does not look through are handed to the value-bounds analysis.
// Returns nullopt when the value is not provably constant.
std::optional<int64_t> getConstantIndexValue(Value v);

// Can a producer whose per-thread result is `resultType` write that result
// straight into `dst` through the per-warp view built by
// getSharedTileWarpView().
// Requirements, all of which the store loop depends on:
//   * `dst` is a shared-memory descriptor of the same rank as the result;
//   * each warp's chunk is a contiguous subview of the tile (canUseSubView);
//   * the warps tile every dim exactly (elemsPerThread[i] * warpsPerCTA[i] ==
//     shape[i]), otherwise warps alias each other's view;
//   * the view's constant offset keeps `vectorLength`-element stores aligned.
bool canWriteResultInto(Value dst, Type resultType, unsigned vectorLength);

// The `ttg.local_store` that publishes result `resultIdx` of `producer` into an
// L1 smem tile, when the producer can write the result straight into that tile
// instead of staging it:
//   * the result has exactly one use, a store of the result itself;
//   * the store is in the producer's block and after it, with no side effect in
//     between (the write happens where the producer is lowered);
//   * the destination is a tile the producer can address with per-warp views
//     (canWriteResultInto), which excludes i1 results and dynamic slots;
//   * the descriptors leading to the destination precede the producer, so the
//     conversion can resolve them while it lowers it (gcu-normalize-local-store
//     arranges that; the frontend shape, where the slot view follows the
//     producer, is staged instead).
// `vectorLength` is the width the producer's store loop will use; 0 means "any
// width the result allows", for callers that only need to know whether some
// width works. `requireReadyDst=false` drops the last condition: it is the pair
// search gcu-normalize-local-store needs, because that pass is what puts the
// destination in front of the producer.
std::optional<triton::gpu::LocalStoreOp>
getDirectStoreTarget(Operation *producer, unsigned resultIdx,
                     unsigned vectorLength, bool requireReadyDst = true);

// Last user of the local_load that consumes the ttg.local_alloc created for a
// shared_memory hint on `producer`:
//   producer -> ttg.local_alloc -> ttg.local_load -> users
// The smem tile must stay alive until the last reader, so the tile dealloc is
// placed after this user. Returns {nullptr, 0} when the pair is not found or
// the local_load has no user (then no dealloc is emitted).
std::pair<Operation *, int>
getSharedTileLastUser(Value producer,
                      triton::gcu::FirstLastUserAnalysis &userAnalysis);

// Result indices recorded in the DenseI64ArrayAttr `attrName` on `op`, sorted
// and duplicate-free. Empty when the attribute is absent.
SmallVector<unsigned> getHintedResultIndices(Operation *op, StringRef attrName);

/// Allocate a full OACC-line (512B) private stack buffer that holds at least
/// `minElems` elements of `elemType`.  The buffer is a plain `memref.alloca`
/// with no ``memref.dealloc``, so the buffer is invisible to MemAllocAnalysis
/// and its lifetime is the enclosing block.  Sizing the backing buffer to a
/// whole line keeps both sides off the pool and lets a line-wide consumer (the
/// histogram's count drain) pair with the scalar reads on the other side, which
/// SROA's vector promotion turns into plain SSA.
Value allocOaccLine(OpBuilder &builder, Location loc, Type elemType,
                    int64_t minElems);

/// View the head of an OACC-line buffer as `type`.  Folded away by the memref
/// lowering, so the view shares the backing buffer's address.
Value oaccLineView(OpBuilder &builder, Location loc, Value backing,
                   MemRefType type);

void AnalysisYieldOperendUseStage(
    Operation *module, triton::gcu::FirstLastUserAnalysis &userAnalysis,
    std::map<Operation *, std::map<uint64_t, bool>>
        &TTYeiledOPerandHasMultiUseStage);

void GetOrderValueByStride(
    OpBuilder &rewriter, Location loc, SmallVector<unsigned> nInitStrideDims,
    SmallVector<Value, 4> &initStride, SmallVector<Value, 4> &initShape,
    SmallVector<Value, 4> &initOffset, SmallVector<Value, 4> &orderStride,
    SmallVector<Value, 4> &orderShape, SmallVector<Value, 4> &orderOffset,
    SmallVector<Value, 4> &vOrder);

/// True when `op` is a `triton_gcu.load` or `triton_gcu.copy_global_to_local`
/// that carries the `offsets_are_dst` attribute, i.e. its `offsets` operand
/// holds destination tile offsets instead of source offsets.
bool hasOffsetsAreDst(Operation *op);

Value ConfigGcuLoad(OpBuilder &rewriter, Location loc, Value srcOut,
                    mlir::Operation *op, MemRefType resultType, Value loadPtr,
                    mlir::ValueRange configStrides,
                    mlir::ValueRange configShapes, Value defaultValue,
                    triton::gcu::TagInfo tag, bool IsShareOutput = false,
                    mlir::ValueRange configOffsets = {},
                    triton::gcu::DTETagPool *pTagPool = nullptr,
                    Value pipeline = Value());

memref::AllocaOp getAllocaOp(Value val, triton::gcu::ValueRemapFn remap);

Value ConfigGcuStore(OpBuilder &rewriter, Location loc, Value storeValue,
                     mlir::Operation *op, MemRefType storeValueType,
                     Value storePtr, mlir::ValueRange configStrides,
                     mlir::ValueRange configShapes,
                     mlir::ValueRange configOffsets, triton::gcu::TagInfo tag);

void WaitGcuLoadStore(OpBuilder &rewriter, Location loc,
                      triton::gcu::TagInfo tag, Value totalSize);

void forEachAccDotOrMatmul(Value loadResult,
                           llvm::function_ref<void(Operation *)> callback);

StringRef getMatrixLoadMode(triton::gcu::LoadOp loadOp);

void ConfigMatrixLoad(OpBuilder &rewriter, Location loc,
                      triton::gcu::LoadOp loadOp, Value value, Value ptr,
                      ValueRange srcShapes, ValueRange srcStrides,
                      ValueRange srcOffsets, bool loadFromLocalMem);

bool useMatrixStore(triton::gcu::StoreOp storeOp, Value adaptedValue,
                    triton::gcu::ValueRemapFn remap);
bool useMatrixStore(triton::gcu::StoreOp storeOp, Value adaptedValue);

void ConfigMatrixStore(OpBuilder &rewriter, Location loc,
                       triton::gcu::StoreOp storeOp, Value value, Value ptr,
                       ValueRange dstShapes, ValueRange dstStrides,
                       ValueRange dstOffsets, bool storeToLocalMem);

Operation *ConfigMatrixStoreLocal(OpBuilder &rewriter, Location loc,
                                  MemRefType resultType, Value out,
                                  Value adaptedResult);

// Returns true when `v` is a splat-zero constant, looking through
// single-region wrapper ops that yield it (e.g. elementwise_fusion_region).
bool isSplatZeroConstant(Value v);

// Returns true when a zero-fill chain was found and erased.
bool removeRedundantZeroFill(ConversionPatternRewriter &rewriter,
                             memref::AllocOp allocOp);

// Emit a zero fill of `buffer`, one OACC-sized vector per step: a
// gcu.tar_store chain when `useTarStore`, else vector.store covering the
// physical OACC alloca behind `buffer`'s view.
void emitZeroFill(OpBuilder &builder, Location loc, Value buffer,
                  bool useTarStore);

void moveDeallocOp(ConversionPatternRewriter &rewriter, Value v, Operation *pos,
                   size_t depth);

void mergeContinuousDims(OpBuilder &subBuilder, Location loc,
                         Value &sharedMemref, Value &warpMemref,
                         SmallVector<Value, 4> &offsets,
                         SmallVector<Value, 4> &mergedOffsets,
                         MemRefType &sharedMemType, MemRefType &warpMemType,
                         Value &sharedBuffer, Value &warpOutput);

/// Strip a single UnrealizedConversionCastOp wrapper from a value.
///
/// When a MemDesc view op (subslice, trans) is lowered to a memref with a
/// StridedLayoutAttr result type, the TypeConverter (which maps MemDescType
/// to an identity-layout MemRefType) inserts an UnrealizedConversionCastOp to
/// bridge the type mismatch. Consumers should call this to look through the
/// cast and consume the underlying strided memref directly (its offset and
/// strides are the semantically correct ones).
Value stripUnrealizedConversionCastOp(Value v);

/// Returns true when `ty` has a zero offset and row-major contiguous static
/// strides (i.e. the layout matches a freshly allocated buffer of the same
/// shape). Only such views may be handed to DTE lowering, which assumes a
/// contiguous source.
bool isContiguousRowMajor(MemRefType ty);

/// Whether a shared-memory memdesc view can be a DTE destination.
///
/// `copy_global_to_local` lowers to a DTE whose destination address is derived
/// from the view's base pointer only: `unwrapContiguousMemRef` in
/// TTSmemLowerToGCU.cpp folds the view *offset* into `bufferPtr()` but never
/// hands the view *strides* to the engine. A non-contiguous view - e.g.
/// `buf.subslice(0, S, dim=1)` of an (M, N) buffer with S < N, or a
/// `memdesc_trans` - is therefore not expressible as a linear destination.
///
/// Everything the TLE-Struct view API produces is classified conservatively:
/// an unknown view op counts as non-contiguous. A memdesc block argument (e.g.
/// a buffer forwarded into a warp-specialize partition) has its producer in
/// another region, so it keeps the historical "assume contiguous" answer and
/// never changes the fusion decision of outlined code.
bool isContiguousMemDescView(Value memdesc);

/// Returns a gcu pointer to element (0, ..., 0) of the memref view `v`.
///
/// Identity layout: emits gcu.memref2ptr (existing lowering).
/// Strided layout (MemDesc view lowering result): folds the view offset into
/// the root allocation's aligned pointer
///   base = aligned_ptr(v) + get_memref_offset(v) * elemBytes
/// so the returned pointer addresses the first element of the view. Handles
/// both static and dynamic offsets; static offsets fold to a constant.
Value getMemRefBasePtr(OpBuilder &rewriter, Value v);

namespace triton {
namespace gcu {
bool get_bool_env(const char *name);

Value createConstantZero(OpBuilder &builder, Location loc, Type elemType);

SmallVector<unsigned> getWarpsPerCTA(Attribute layout);

/// Returns true if an extract_tile/insert_tile op needs SMEM relay because
/// at least one cut dimension (tileShape[i] < srcShape[i]) has warpsPerCTA > 1,
/// meaning cross-warp communication is required.
bool needsSmemRelay(RankedTensorType srcTy, ArrayRef<int64_t> tileShape);

SmallVector<unsigned> getElemsPerThread(Type type);
unsigned getTotalElemsPerThread(Type type);
unsigned getBpe(Type type);

// For each flat warp index [0, totalWarps), returns true if the warp holds
// unique data for the given tensor layout, false if it is a redundant copy of
// another warp's data.  Used to guard operations like atomics where only
// non-redundant warps should participate.
SmallVector<bool> getFreeWarpMask(Type type);

inline int64_t ceilDiv(int64_t lhs, int64_t rhs) {
  assert(rhs >= 1);
  // C/C++'s integer division rounds towards 0.
  return lhs % rhs > 0 ? lhs / rhs + 1 : lhs / rhs;
}

inline unsigned pow2Floor(unsigned value) {
  unsigned result = 1;
  while (result * 2 <= value)
    result *= 2;
  return result;
}

int getNumWarps(ModuleOp mod);
int getNumWarps(Operation *op);
int getTotalNumWarps(mlir::gpu::GPUModuleOp mod);

/// Architectural number of OACC registers a program may address.  A
/// single-warp program can reach both banks, so the maximum doubles.
int64_t getOaccMaxNum(Operation *op);

/// Per-region unroll decision for an elementwise fusion region, shared by the
/// fusion lowering and by AnnotateDotFusion's OACC admission check.
struct FusionUnrollPlan {
  unsigned loopCnt = 1;
  /// Per-warp OACC budget after getOaccMaxNum's single-warp fold.
  unsigned oaccBudget = 0;
  /// Tensor values live across the region without being part of it (defined
  /// before it, used after it, in the same block). Charged in the admission
  /// and pack demand, deliberately not subtracted from the unroll fit.
  unsigned externalLiveOacc = 0;
  unsigned oaccPerValue = 1;
  /// OACC slots this region's own accumulators occupy.
  unsigned reservedOacc = 0;
  /// OACC slots accumulators of *other* dots hold while this region runs;
  /// they are already allocated, so they do not shrink the unroll, but they do
  /// leave less room for broadcast chunks.
  unsigned enclosingOacc = 0;
  /// OACC slices the chosen unroll is estimated to occupy, from the same cost
  /// model that picked `loopCnt`. Callers that need the region's footprint
  /// (dot admission) must use this instead of re-deriving it.
  unsigned unrolledOacc = 0;
  /// Lowering-aware copy cost with no cross-copy sharing: every value
  /// materialised at its own width, block arguments born at entry.
  unsigned oneCopy = 0;
  /// Per-copy liveness peak the unroll adds, with dying-operand register reuse
  /// credited where the lowering allows it.
  unsigned perCopy = 0;
  /// Copy count past which the allocator shares slices across copies:
  /// kLoopUnrollTimes/2 copies (measured plateau on d_hidden / d_weight).
  unsigned pressureCap = 0;
};

/// OACC slices `copies` unrolled copies are estimated to occupy under the same
/// model computeFusionUnrollPlan used to pick the unroll.
unsigned computeFusionUnrollOacc(const FusionUnrollPlan &plan, unsigned copies);

/// Element types (min/max bpe) the fusion analysis uses to pick the vector
/// length. `needCvtVboolDataLayout` reports whether an i1 input requests the
/// vbool data-layout conversion. Shared by the admission plan and the lowering
/// so the two agree.
void collectFusionElementTypes(ElementwiseFusionRegionOp op, unsigned &minBpe,
                               unsigned &maxBpe,
                               bool *needCvtVboolDataLayout = nullptr);

/// Mirrors ElementwiseFusionAnalysis::analyzeOutputs: will the fusion region
/// store result `resultIdx` into a memref.alloca? Only an alloca buffer can be
/// mapped to OACC; a syncAllocOp buffer or a shared tile stays in DSM.
bool fusionOutputUsesAlloca(ElementwiseFusionRegionOp op, unsigned resultIdx,
                            ValueRemapFn remap);

FusionUnrollPlan computeFusionUnrollPlan(
    triton::gcu::ElementwiseFusionRegionOp op, unsigned vectorLength,
    unsigned maxBpe, unsigned tripCount,
    // When set, this value is modelled as a published accumulator even before
    // its dot is annotated `acc_store=none` (used by AnnotateDotFusion).
    Value forcedPublishedValue = {},
    // Mid-conversion a published accumulator's value may already be replaced;
    // the lowering passes the rewriter's remap hook so it is resolved by
    // identity instead of by shape matching.
    llvm::function_ref<Value(Value)> remap = {},
    // Admission keeps the accumulator it is about to publish inside the live
    // count as a deliberate safety margin.
    bool excludePublishedFromLive = true);

/// Returns true when `v` is backed by a `memref.alloca`. `remap` is used to
/// resolve values whose replacement is only registered so far.
bool isAllocaInputValue(Value v, ValueRemapFn remap);
bool isAllocaInputValue(Value v);

// Handoff of the local memory buffer published for an OACC accumulator by
// TTDotOpLowering (Triton 3.5, where the dialect conversion mapping cannot
// propagate the publish to consumers legalized later). `buffers` maps the
// original (pre-conversion) loop-carried accumulator result to the L1 buffer
// gcu.matrix_store writes it to; `expected` records the results that must
// receive a publish.
// One published OACC accumulator: `raw` is the raw accumulator value (the
// converted loop result), `buffer` the local buffer gcu.matrix_store copies it
// into, and `store` the publishing gcu.matrix_store itself.
struct PublishedAccumulator {
  Value raw;
  Value buffer;
  Operation *store;
};

struct AccPublishContext {
  llvm::DenseSet<Value> expected;
  llvm::DenseMap<Value, Value> buffers;
  // Published accumulators, recorded so the pass can verify at the end that no
  // consumer reads the raw (OACC) accumulator instead of the published buffer,
  // and fix up in place the ones that were missed.
  llvm::SmallVector<PublishedAccumulator> publishedAccumulators;
  // The published local buffers themselves (both versions); live identity
  // casts of them are folded back at the end of the pass.
  llvm::DenseSet<Value> publishedBuffers;
};

// Resolve a consumer's view of a loop-carried OACC accumulator: substitute
// `operand` with the published local buffer for `originalValue` when one
// exists. Every pattern that consumes such a result MUST call this before
// using the remapped operand; on Triton 3.6+ the conversion mapping delivers
// the buffer on its own and this is a no-op lookup. Intentionally fails (no
// silent fallback) when a publish is expected but not yet available, i.e. the
// consumer is legalized before TTDotOpLowering; the pass reports that.
LogicalResult resolveAccumulatorOperand(Value originalValue, Value &operand,
                                        const AccPublishContext &ctx);

class TritonGCUBuilder {
public:
  TritonGCUBuilder(Location loc, OpBuilder &builder)
      : loc(loc), builder(&builder) {}
  Type getTarType();
  Value tarAddr(Value memref);
  Value tarValue(int64_t v);
  Value tarValue(Value v);
  Value tarStride(VectorType type, int64_t stride);
  Value tarLoad(VectorType type, Value &tarAddr, const Value &tarStride);
  void tarStore(Value v, Value &tarAddr, const Value &tarStride);
  Value tarGather(VectorType type, Value &tarAddr, Value num, Value other,
                  Value mask);
  void tarScatter(Value &tarAddr, Value v, Value num, Value mask);
  void tarJump(Value &tarAddr, const Value &tarValue);

private:
  Location loc;
  OpBuilder *builder;
  static constexpr unsigned oaccSizeInBytes = 512;
};

bool isMixedPrecisionSymbol(StringRef symbol);

std::string toVectorizedExternSymbol(StringRef symbol);

enum class LoadKind {
  Load,
  StridedLoad,
  TarLoad,
  MaskedLoad,
  GatherLoad,
};

enum class StoreKind {
  Store,
  StridedStore,
  TarStore,
  MaskedStore,
  ScatterStore,
};

class ReduceGenerator {
public:
  using PrologueArgListType = Block::BlockArgListType;
  using PrologueOpIteratorRange = llvm::iterator_range<Block::iterator>;
  explicit ReduceGenerator(
      triton::ReduceOp op, PrologueArgListType prologueArgList = {},
      PrologueOpIteratorRange prologueOps = llvm::make_range(nullptr, nullptr));
  SmallVector<Value> normalizeInputs(OpBuilder &builder, Location loc,
                                     ValueRange inputs);
  SmallVector<Value> normalizeOutputs(OpBuilder &builder, Location loc,
                                      ValueRange outputs);
  bool hasVectorizeImpl() const;
  void applyReduce(OpBuilder &builder, Location loc, ArrayRef<Value> outputs,
                   ArrayRef<Value> inputs);

private:
  int64_t reduceAxis = 2;
  std::array<int64_t, 3> reduceInputDims = {1, 1, 1};
  std::array<int64_t, 3> reduceOutputDims = {1, 1, 1};
  triton::ReduceOp op;
  PrologueOpIteratorRange prologueOps;
  PrologueArgListType prologueArgList;
  bool partialReduce = false;
  int64_t vectorizeAxis = 3;
  unsigned vectorLength;
  static constexpr unsigned oaccSizeInBytes = 512;
  constexpr static unsigned loopUnrollTime = 16;

private:
  void collectVectorizeInfo();
  void processPrologue(OpBuilder &builder, Location loc, IRMapping &mapper);
  template <unsigned reduceAxis, unsigned vectorizeAxis>
  void applyVectorizeImpl(OpBuilder &builder, Location loc,
                          ArrayRef<Value> outputs, ArrayRef<Value> inputs);
};
} // namespace gcu
} // namespace triton
} // namespace mlir
#endif
