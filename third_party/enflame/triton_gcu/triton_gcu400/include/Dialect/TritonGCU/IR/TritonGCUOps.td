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
#ifndef TRITONGCU_OPS
#define TRITONGCU_OPS

include "triton/Dialect/Triton/IR/TritonTypes.td"
include "triton/Dialect/Triton/IR/TritonOpInterfaces.td"
include "triton/Dialect/TritonGPU/IR/TritonGPUTypes.td"
include "triton/Dialect/TritonGPU/IR/TritonGPUTypeInterfaces.td"
include "Dialect/TritonGCU/IR/TritonGCUDialect.td"
include "Dialect/TritonGCU/IR/TritonGCUAttrDefs.td"
include "Dialect/TritonGCU/IR/TritonGCUInterfaces.td"
include "Dialect/TritonGCU/IR/TritonGCUTypes.td"
include "mlir/IR/OpBase.td"
include "mlir/IR/SymbolInterfaces.td" // SymbolUserOpInterface
include "mlir/IR/OpAsmInterface.td" // OpAsmOpInterface
include "mlir/Interfaces/ControlFlowInterfaces.td" // BranchOpInterface
include "mlir/Interfaces/SideEffectInterfaces.td" // Pure
include "mlir/Interfaces/InferTypeOpInterface.td" // SameOperandsAndResultType
include "mlir/IR/BuiltinTypeInterfaces.td"

//
// Interfaces
//
def SharedMemory : Resource<"::mlir::triton::gpu::SharedMemory">;

// Constraint-only reference to InputPrecision from triton core.
// Avoids including TritonAttrDefs.td which would regenerate conflicting enum definitions.
def TT_InputPrecisionAttr : Attr<
    CPred<"::llvm::isa<::mlir::IntegerAttr>($_self)">,
    "input precision"> {
  let storageType = "::mlir::IntegerAttr";
  let returnType = "::mlir::triton::InputPrecision";
  let convertFromStorage = "static_cast<::mlir::triton::InputPrecision>($_self.getValue().getZExtValue())";
  let constBuilderCall = "$_builder.getIntegerAttr($_builder.getIntegerType(32), static_cast<int32_t>($0))";
}

//
// Op Base
//
class TTGCU_Op<string mnemonic, list<Trait> traits = []> :
    Op<TritonGCU_Dialect, mnemonic,
       !listconcat(traits, [])> {
}

//
// Load Op
//
def TTGCU_LoadOp : TTGCU_Op<"load",
                              [MemoryEffects<[MemRead]>, AttrSizedOperandSegments]> {
  let summary = "Load";
  let description = [{
    `offsets` are offsets into the *source* region. When `offsets_are_dst` is
    set, PtrAnalysis has folded a `>=`-style mask start into `ptr` and put that
    start into `offsets` instead, so the operand is the within-tile column at
    which the valid block has to be written. The two meanings cannot be told
    apart from the values alone, hence the explicit marker. It changes what the
    very same operands compute, so it is an inherent attribute: a marked and an
    unmarked load must not be considered equivalent.
  }];
  let arguments = (ins TTGCU_PtrType:$ptr,
                       Variadic<Index>:$shape,
                       Variadic<Index>:$strides,
                       Variadic<Index>:$offsets,
                       Optional<AnyType>:$default_value,
                       DefaultValuedAttr<DenseI32ArrayAttr, "::llvm::ArrayRef<int32_t>{}">:$order_hint,
                       DefaultValuedAttr<DenseI32ArrayAttr, "::llvm::ArrayRef<int32_t>{}">:$broadcast_dims,
                       UnitAttr:$offsets_are_dst);
  let results = (outs AnyStaticShapeTensor:$result);
  let assemblyFormat = [{$ptr `,` `[` $shape `]` `,`
                        `[` $strides `]` `,` `[` $offsets `]`
                        (`,` $default_value^)? `,` `[` $order_hint `]`
                        attr-dict `:` type($ptr)
                        (`,` type($default_value)^)? `->` type($result)}];
  let hasVerifier = 1;
}

//
// Store Op
//
def TTGCU_StoreOp : TTGCU_Op<"store",
                              [MemoryEffects<[MemWrite]>, AttrSizedOperandSegments]> {
  let summary = "store";
  let description = [{
    `offsets` are the per-dimension within-tile offsets of the valid region
    (the mask start): for a `>=`-style mask the valid data lives at the END of
    the tile, so `offsets` carries the mask start (e.g. half). The store
    lowering (ConfigGcuStore) combines `offsets` with each warp's partition
    to compute the per-warp source slice offset and destination offset.
  }];
  let arguments = (ins AnyStaticShapeTensor:$value,
                       TTGCU_PtrType:$ptr,
                       Variadic<Index>:$shape,
                       Variadic<Index>:$strides,
                       Variadic<Index>:$offsets,
                       DefaultValuedAttr<DenseI32ArrayAttr, "::llvm::ArrayRef<int32_t>{}">:$order_hint);
  let assemblyFormat = [{$value `,` $ptr `,` `[` $shape `]` `,` `[` $strides `]`
                        `,` `[` $offsets `]` `,` `[` $order_hint `]`
                        attr-dict `:` type($value) `,` type($ptr)}];
  let hasVerifier = 1;
}

//
// Yield Op
//
def TTGCU_YieldOp : TTGCU_Op<"yield", [
     ParentOneOf<["ElementwiseFusionRegionOp", "HistogramOp"]>,
     Pure,
     ReturnLike,
     Terminator]>
{
  let summary = "yield value";

  let description = [{
  }];
  let arguments = (ins Variadic<AnyType>:$operands);
  let assemblyFormat = [{ ($operands^ `:` type($operands))? attr-dict }];
}

//
// PtrToInt Op
//
def GCU_PtrToIntOp : TTGCU_Op<"ptr2int", [Elementwise, Pure]>
{
  let summary = "Convert a pointer to integer";

  let description = [{
  }];
  let arguments = (ins TTGCU_PtrType:$ptr);
  let results = (outs I64:$result);
  let assemblyFormat = [{ $ptr attr-dict `:` type($ptr) }];
}

//
// IntToPtr Op
//
def TritonGCU_IntToPtrOp : TTGCU_Op<"int2ptr", [Elementwise, Pure]>
{
  let summary = "Convert an integer to pointer";

  let description = [{
  }];
  let arguments = (ins I64:$value);
  let results = (outs TTGCU_PtrType:$ptr);
  let assemblyFormat = [{ $value attr-dict `:` type($ptr) }];
}

//
// ElementwiseFusionRegionOp
//
def ElementwiseFusionRegionOp : TTGCU_Op<"elementwise_fusion_region", [
    IsolatedFromAbove,
    RecursiveMemoryEffects,
    SingleBlockImplicitTerminator<"YieldOp">]> {
  let summary = "Elementwise fusion region";
  let description = [{
  }];
  let arguments = (ins Variadic<AnyTypeOf<[TT_Tensor, AnyInteger, Index, AnyFloat, TT_Ptr]>>:$operands);
  let results = (outs Variadic<AnyTypeOf<[TT_Tensor, AnyInteger, AnyFloat]>>);
  let regions = (region SizedRegion<1>:$region);
}

//
// Assert Op
//
def TritonGCU_AssertOp : TTGCU_Op<"assert", []>
{
  let summary = "device assert";
  let description = [{
    gcu device assert.
  }];
  let arguments = (ins I1:$condition, StrAttr:$message, StrAttr:$file, StrAttr:$func, I32Attr:$line);
  let assemblyFormat = [{
    $condition attr-dict `:` type($condition)
  }];
}

//
// MemDescToPtr Op
//
def TritonGCU_MemDescToPtrOp : TTGCU_Op<"memdesc_to_ptr", [Pure]>
{
  let summary = "Convert a MemDesc to a Triton pointer";
  let description = [{
    Extract the base pointer from a shared-memory MemDesc and produce
    a `!tt.ptr<elemTy, addrSpace>` that can be consumed by standard
    Triton pointer arithmetic (tt.splat, tt.addptr, tt.load, tt.store).
    The address space is set to 3 (shared memory).
  }];
  let arguments = (ins TTG_MemDescType:$src);
  let results = (outs TT_Ptr:$result);
  let assemblyFormat = [{ $src attr-dict `:` type($src) `->` type($result) }];
}

//
// RemoteMemDesc Op
//
def TritonGCU_RemoteMemDescOp : TTGCU_Op<"remote_memdesc", [Pure]>
{
  let summary = "Produce a memdesc that refers to a remote CTA's shared memory";
  let description = [{
    Given a local shared-memory memdesc and a scalar shard_id (the target CTA
    index within the cluster), return a memdesc of the same type that
    semantically points to the corresponding buffer in the remote CTA's
    shared memory.

    On GCU 400/410, all CTAs in a cluster share the same DSM address space,
    so the remote memdesc carries the shard_id for offset computation in
    later lowering passes (KernelMemAllocPass).

    Example:
    ```mlir
    %local = ttg.local_alloc : () -> !ttg.memdesc<64x64xf32, #shared, #smem, mutable>
    %remote = triton_gcu.remote_memdesc %local, %shard_id
        : !ttg.memdesc<64x64xf32, #shared, #smem, mutable>, i32
        -> !ttg.memdesc<64x64xf32, #shared, #smem, mutable>
    %val = ttg.local_load %remote : ... -> tensor<64x64xf32>
    ```
  }];
  let arguments = (ins TTG_MemDescType:$src, I32:$shard_id);
  let results = (outs TTG_MemDescType:$result);
  let assemblyFormat = [{
    $src `,` $shard_id attr-dict `:` type($src) `,` type($shard_id) `->` type($result)
  }];
}

//
// sync-load-global-to-share
//
def TritonGCU_CopyGlobalToLocalOp : TTGCU_Op<"copy_global_to_local", [MemoryEffects<[MemRead, MemWrite]>, AttrSizedOperandSegments]> {
  let summary = "DTE copy: global -> local (shared) memory";
  let description = [{
    Synchronously copy a contiguous tensor from global memory into local (shared) memory using DTE.
    The global source is described by a scalar base pointer plus shape / strides / offsets.

    Unlike async_load_from_global, this op blocks until the transfer completes
    and does not return a sync token.

    `offset_` and `offsets_are_dst` follow the same convention as `triton_gcu.load`.

    If there is a pipeline parameter, this operation will notify the pipeline
    by itself once it is completed. The `stage` operand is the pipeline stage
    (ring slot) this copy fills; it selects which DTE tag slot the completion
    notification is sent to.
  }];
  let arguments = (ins TTGCU_PtrType:$ptr,
                       Variadic<Index>:$shape,
                       Variadic<Index>:$strides,
                       Variadic<Index>:$offsets,
                       TTG_MemDescType:$dstMem,
                       Optional<AnyType>:$default_value,
                       Optional<AnyType>:$pipeline,
                       Optional<Index>:$stage,
                       DefaultValuedAttr<DenseI32ArrayAttr, "::llvm::ArrayRef<int32_t>{}">:$order_hint,
                       DefaultValuedAttr<DenseI32ArrayAttr, "::llvm::ArrayRef<int32_t>{}">:$broadcast_dims,
                       UnitAttr:$offsets_are_dst);
  let results = (outs);
  let assemblyFormat = [{$ptr `,` `shape_` `[` $shape `]` `,`
                      `stride_` `[` $strides `]` `,` `offset_` `[` $offsets `]` `,`$dstMem
                      (`,` $default_value^)?
                      `,` `[` $order_hint `]`
                      (`,` `pipeline_` `=` $pipeline^ `:` type($pipeline)
                        (`,` `stage_` `=` $stage^ `:` type($stage))?)?
                      attr-dict `:` type($ptr)`,`type($dstMem)
                      (`,` type($default_value)^)?}];
  let builders = [
    // Legacy signatures without the optional `pipeline` / `stage` operands
    // (both order_hint spellings the call sites use): the pipe is attached
    // later, by TritonGCUInsertProducerFences, once it is known.
    OpBuilder<(ins "::mlir::Value":$ptr, "::mlir::ValueRange":$shape,
                   "::mlir::ValueRange":$strides, "::mlir::ValueRange":$offsets,
                   "::mlir::Value":$dstMem, "::mlir::Value":$defaultValue,
                   "::llvm::ArrayRef<int32_t>":$orderHint), [{
      build($_builder, $_state, ptr, shape, strides, offsets, dstMem,
            /*default_value=*/defaultValue, /*pipeline=*/::mlir::Value(),
            /*stage=*/::mlir::Value(), orderHint);
    }]>,
    OpBuilder<(ins "::mlir::Value":$ptr, "::mlir::ValueRange":$shape,
                   "::mlir::ValueRange":$strides, "::mlir::ValueRange":$offsets,
                   "::mlir::Value":$dstMem, "::mlir::Value":$defaultValue,
                   "::mlir::DenseI32ArrayAttr":$orderHint), [{
      build($_builder, $_state, ptr, shape, strides, offsets, dstMem,
            /*default_value=*/defaultValue, /*pipeline=*/::mlir::Value(),
            /*stage=*/::mlir::Value(), orderHint);
    }]>
  ];
}

// gather-global-to-share: scatter-gather load from global ptr tensor into shared memory
def TritonGCU_GatherGlobalToLocalOp : TTGCU_Op<"gather_global_to_local", [
  AttrSizedOperandSegments,
  MemoryEffects<[MemRead, MemWrite]>,
  OptionalTypesMatchWith<"infer mask type from src type",
                 "src", "mask", "getI1SameShape($_self)">,
  OptionalTypesMatchWith<"infer other type from src type",
                 "src", "other", "getPointeeType($_self)">
]> {
  let summary = "Gather: global pointer tensor -> local (shared) memory";
  let description = [{
    Synchronously gather data from global memory (via a pointer tensor) into
    local (shared) memory. Each element of the src pointer tensor addresses a
    potentially non-contiguous global location. The gathered result is written
    into dstMem. Mask and other (padding) are optional, following the same
    convention as tt.load / async_copy_global_to_local.
  }];

  let arguments = (ins
    TT_PtrTensor:$src,
    TTG_MemDescType:$dstMem,
    Optional<I1Tensor>:$mask,
    Optional<TT_Type>:$other
  );

  let results = (outs);

  let assemblyFormat = [{
    $src `,` $dstMem
    (`,` `mask` `=` $mask^)?
    (`,` `other` `=` $other^)?
    attr-dict `:` type($src) `,` qualified(type($dstMem))
    (`,` type($mask)^)?
    (`,` type($other)^)?
  }];
}

def TritonGCU_SliceFromLocalOp : TTGCU_Op<"slice_from_local", [
    DeclareOpInterfaceMethods<MemoryEffectsOpInterface>]> {
  let summary = "Extract a sub-tile from shared memory into a distributed tensor";
  let description = [{
    Created by `triton-gcu-local-mem-optimize` when fusing a global load +
    `tle.extract_tile` into an SMEM relay path. The source is always a
    `TTG_MemDescType` (shared memory descriptor) populated by
    `copy_global_to_local` or `gather_global_to_local`.

    Partitions the SMEM buffer into a logical tile grid where
    `grid[d] = src_shape[d] / tile_shape[d]`, then reads the tile at the
    given linear index using DTE `SliceStartOp` with warp-aware offsets.

    Example IR:
    ```mlir
    %smem = ttg.local_alloc : () -> !ttg.memdesc<64x64xf16, #shared, #smem>
    triton_gcu.copy_global_to_local %ptr, ..., %smem ...
    %tile = triton_gcu.slice_from_local %smem[%idx]
        {tile_shape = array<i64: 32, 64>}
        : !ttg.memdesc<64x64xf16, #shared, #smem>, i32
        -> tensor<32x64xf16, #blocked>
    ```
  }];
  let arguments = (ins
    TTG_MemDescType:$src,
    AnyTypeOf<[TT_IntLike, Index]>:$index,
    DenseI64ArrayAttr:$tile_shape,
    OptionalAttr<DenseI64ArrayAttr>:$tile_strides
  );
  let results = (outs TT_Tensor:$result);
  let assemblyFormat = [{
    $src `[` $index `]` attr-dict `:`
    type($src) `,` type($index) `->` type($result)
  }];
}

def TritonGCU_DesliceToLocalOp : TTGCU_Op<"deslice_to_local", [
    DeclareOpInterfaceMethods<MemoryEffectsOpInterface>]> {
  let summary = "Insert a sub-tile into shared memory and load the full result";
  let description = [{
    Created by `triton-gcu-local-mem-optimize` when fusing a global load +
    `tle.insert_tile` into an SMEM relay path. The source is always a
    `TTG_MemDescType` (shared memory descriptor) populated by
    `copy_global_to_local` or `gather_global_to_local`.

    Writes the tile data into the SMEM buffer at the computed warp-aware
    offset using DTE `DesliceStartOp`, synchronizes via barrier, then
    loads the full result from SMEM.

    Example IR:
    ```mlir
    %smem = ttg.local_alloc : () -> !ttg.memdesc<64x64xf32, #shared, #smem>
    triton_gcu.copy_global_to_local %ptr, ..., %smem ...
    %out = triton_gcu.deslice_to_local %smem[%idx] = %tile
        {tile_shape = array<i64: 32, 32>}
        : !ttg.memdesc<64x64xf32, #shared, #smem>,
          tensor<32x32xf32, #blocked>, i32
        -> tensor<64x64xf32, #blocked>
    ```
  }];
  let arguments = (ins
    TTG_MemDescType:$src,
    TT_Tensor:$tile,
    AnyTypeOf<[TT_IntLike, Index]>:$index,
    DenseI64ArrayAttr:$tile_shape,
    OptionalAttr<DenseI64ArrayAttr>:$tile_strides
  );
  let results = (outs TT_Tensor:$result);
  let assemblyFormat = [{
    $src `[` $index `]` `=` $tile attr-dict `:`
    type($src) `,` type($tile) `,` type($index) `->` type($result)
  }];
}

def TritonGCU_MatmulOp : TTGCU_Op<"matmul", [Pure]> {
    let summary = "matmul";

    let description = [{
        $d = matrix_multiply($a, $b)$inputPrecision describes how to exercise the TC
        when the inputs are f32. It can be one of: tf32, tf32x3, ieee.
        tf32: use TC with tf32 ops.
        tf32x3: implement the 3xTF32 trick. For more info see the pass in F32DotTC.cpp
        ieee: don't use TC, implement dot in software.
        If the GPU does not have Tensor cores or the inputs are not f32, this flag is ignored.
    }];

    let arguments = (
      ins
      TT_FpIntTensor:$a,
      TT_FpIntTensor:$b
    );

    let results = (outs TT_FpIntTensor:$d);

    // attr-dict prints enums as integers.  To get inputPrecision printed as a
    // string, we need to specify it explicitly.
    let assemblyFormat = [{
      $a`,` $b attr-dict `:`
      type($a) `*` type($b) `->` type($d)
    }];
}

def TritonGCU_MaskedLoadOp : TTGCU_Op<"maskedload", [
  MemoryEffects<[MemRead]>,
  AttrSizedOperandSegments,
  InferTypeOpInterface,
  PredOpTrait<
    "requires the same shape and encoding for ranked tensor operands",
    CPred<[{
      [&](){
        auto resultType = cast<RankedTensorType>(getResult().getType());
        auto encoding = resultType.getEncoding();
        auto shape = resultType.getShape();
        return llvm::all_of(llvm::drop_begin(getOperandTypes(), 1), [&](auto type){
          auto operandType = dyn_cast<RankedTensorType>(type);
          return !operandType || (encoding == operandType.getEncoding() && shape == operandType.getShape());
        });
      }()
    }]>
  >,
  PredOpTrait<
    "value type matches ptr element type",
    CPred<"!getOther() || getPtr().getType().getPointeeType() == getElementTypeOrSelf(getOther())">
  >
]> {
    let summary = "Load from a tensor of pointers";

    let arguments = (ins
      TT_Ptr:$ptr,
      TT_IntTensor:$offset,
      Optional<TT_BoolTensor>:$mask,
      Optional<TT_Type>:$other
    );

    let results = (outs TT_Tensor:$result);

    let assemblyFormat = [{
      $ptr `,` $offset (`,` $mask^)? (`,` $other^)?
      attr-dict `:` type($ptr) `,` type($offset) (`,` type($mask)^)? (`,` type($other)^)? `->` type($result)
    }];

    let extraClassDeclaration = [{
      // Triton 3.8 配套的 MLIR 把 OpaqueProperties 改名为 PropertyRef（见
      // mlir/IR/OperationSupport.h）。这里用别名隔离，保持 3.5~3.7 构建不变。
      #if TRITON_VERSION >= 38
      using KuramaOpaqueProperties = ::mlir::PropertyRef;
      #else
      using KuramaOpaqueProperties = ::mlir::OpaqueProperties;
      #endif
      static ::llvm::LogicalResult inferReturnTypes(
          ::mlir::MLIRContext * context, ::std::optional<::mlir::Location> location,
          ::mlir::ValueRange operands, ::mlir::DictionaryAttr attributes,
          KuramaOpaqueProperties properties, ::mlir::RegionRange regions,
          ::llvm::SmallVectorImpl<::mlir::Type> & inferredReturnTypes) {
        inferredReturnTypes.resize(1);
        auto elementTy = cast<::mlir::triton::PointerType>(operands[0].getType())
                            .getPointeeType();
        auto rankTensorType = cast<::mlir::RankedTensorType>(operands[1].getType());
        auto rank = rankTensorType.getShape();
        auto encoding = rankTensorType.getEncoding();
        inferredReturnTypes[0] = RankedTensorType::get(rank, elementTy, encoding);
        return ::mlir::success();
      }
    }];

    let hasCanonicalizeMethod = 1;
}

def TritonGCU_MaskedStoreOp : TTGCU_Op<"maskedstore", [
  MemoryEffects<[MemWrite]>,
  PredOpTrait<
    "requires the same shape and encoding for ranked tensor operands",
    CPred<[{
      [&](){
        auto rankTensorType = cast<RankedTensorType>(getOffset().getType());
        auto encoding = rankTensorType.getEncoding();
        auto shape = rankTensorType.getShape();
        return llvm::all_of(llvm::drop_begin(getOperandTypes(), 2), [&](auto type){
          auto operandType = cast<RankedTensorType>(type);
          return encoding == operandType.getEncoding() && shape == operandType.getShape();
        });
      }()
    }]>
  >,
  PredOpTrait<
    "value type matches ptr type",
    CPred<"getPtr().getType().getPointeeType() == getElementTypeOrSelf(getValue())">
  >,
  OptionalTypesMatchWith<"mask type matches offset type", "offset", "mask",
                 "getI1SameShape($_self)">
]> {
    let summary = "Store by a tensor of pointers";

    let arguments = (ins
      TT_Ptr:$ptr,
      TT_IntTensor:$offset,
      TT_Tensor:$value,
      Optional<TT_BoolTensor>:$mask
    );

    let assemblyFormat = [{
      $ptr `,` $offset `,` $value (`,` $mask^)?
      attr-dict `:` type($ptr) `,` type($offset) `,` type($value) (`,` type($mask)^)?
    }];

    let hasCanonicalizeMethod = 1;
}

//
// WarpGroupDot Op
//
def TTGCU_WarpGroupDotOp : TTGCU_Op<"warp_group_dot", [
  DeclareOpInterfaceMethods<InferTypeOpInterface>,
  DeclareOpInterfaceMethods<MemoryEffectsOpInterface>,
  DeclareOpInterfaceMethods<DotOpInterface, ["verifyDims", "verifyOutputDims"]>,
  TypesMatchWith<"result's type matches accumulator's type", "d", "c", "$_self">
]> {
  let summary = "warp group dot";

  let description = [{
    $d = matrix_multiply($a, $b) + $c. For docs on InputPrecisionAttr, see TT_DotOp
  }];

  let arguments = (ins
    TTG_TensorOrMemDesc:$a,
    TTG_TensorOrMemDesc:$b,
    TT_FpIntTensor:$c,
    Optional<I1>:$useC,
    DefaultValuedAttr<TT_InputPrecisionAttr, "::mlir::triton::InputPrecision::IEEE">:$inputPrecision,
    DefaultValuedAttr<I32Attr, "0">:$maxNumImpreciseAcc,
    DefaultValuedAttr<BoolAttr, "false">:$isAsync
  );

  let results = (outs TT_FpIntTensor:$d);

  let assemblyFormat = [{
    $a`,` $b`,` $c (`,` $useC^)? attr-dict
    `:` type($a) `*` qualified(type($b)) `->` type($d)
  }];

  let extraClassDeclaration = [{
    bool needsPartialAccumulator();
  }];

  let hasVerifier = 1;
}

//
// Digit histogram with a fused elementwise input region
//
// Native `tl.histogram(region(src), bins, mask)` semantics: the region maps
// one source element (a scalar block argument) to the i32 value that is
// counted, and the optional `mask` excludes the elements whose entry is false.
// Keeping the elementwise chain in a region instead of materialising it as a
// digit tensor lets the backend rebuild the digit slice inside the MRADIX
// count loop.  A prefix-range mask (`lane < N`) is folded into the count
// length; any other mask is staged as a byte buffer and fed to the masked
// MRADIX count.  `num_bins` is the logical bin count (1..32).  The result
// currently has exactly that width; keeping it as an explicit operand lets a
// later padded-result lowering keep the logical bins independent of the
// physical buffer width.
//
// The region is scalar on purpose: it captures loop-carried scalars (the
// per-pass `shift`) and contains only arith ops, so the TritonGPU to GCU
// conversion never has to legalise `tt.*` ops nested inside it.
def TTGCU_HistogramOp : TTGCU_Op<"histogram", [
    MemoryEffects<[MemRead, MemWrite]>,
    SingleBlockImplicitTerminator<"YieldOp">]> {
  let summary = "Histogram with a fused elementwise input region";
  let description = [{
    Counts the values produced by `region` for every element of `src` whose
    `mask` entry is true.  `src` is either a memdesc that already holds the
    key stream or a tensor that the lowering stages in shared memory.
    `num_bins` is the number of logical bins and the result width today; it
    is explicit so a padded physical result can be introduced later without
    changing the op signature.  `size_in` is the number of leading `src`
    elements that are counted: a prefix-range mask (`lane < N`) is folded into
    it by the fusion pass, so the mask never reaches the backend.  The optional
    `mask` is a per-lane i8 tensor (or memdesc) of the same length as `src`;
    it is staged in L1 and masks individual lanes in the MRADIX count loop.
  }];
  let arguments = (ins
    AnyType:$src,
    I32:$num_bins,
    I32:$size_in,
    Optional<AnyType>:$mask
  );
  let results = (outs TT_Tensor:$result);
  let regions = (region SizedRegion<1>:$region);
  let hasVerifier = 1;
}

#endif // TRITONGCU_OPS
