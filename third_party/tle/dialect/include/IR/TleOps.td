/*
 * Copyright 2025-     FlagOS Contributors
 *
 * Permission is hereby granted, free of charge, to any person obtaining
 * a copy of this software and associated documentation files
 * (the "Software"), to deal in the Software without restriction,
 * including without limitation the rights to use, copy, modify, merge,
 * publish, distribute, sublicense, and/or sell copies of the Software,
 * and to permit persons to whom the Software is furnished to do so,
 * subject to the following conditions:
 *
 * The above copyright notice and this permission notice shall be
 * included in all copies or substantial portions of the Software.
 *
 * THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND,
 * EXPRESS OR IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF
 * MERCHANTABILITY, FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT.
 * IN NO EVENT SHALL THE AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY
 * CLAIM, DAMAGES OR OTHER LIABILITY, WHETHER IN AN ACTION OF CONTRACT,
 * TORT OR OTHERWISE, ARISING FROM, OUT OF OR IN CONNECTION WITH THE
 * SOFTWARE OR THE USE OR OTHER DEALINGS IN THE SOFTWARE.
 */

#ifndef TLE_RAW_OPS
#define TLE_RAW_OPS

include "mlir/Dialect/LLVMIR/LLVMTypes.td"
include "mlir/Interfaces/ControlFlowInterfaces.td"
include "mlir/Interfaces/SideEffectInterfaces.td"
include "mlir/IR/CommonTypeConstraints.td"
include "tle/dialect/include/IR/TleDialect.td"
include "tle/dialect/include/IR/TleAttrDefs.td"
include "triton/Dialect/Triton/IR/TritonAttrDefs.td"
include "triton/Dialect/Triton/IR/TritonInterfaces.td"
include "triton/Dialect/Triton/IR/TritonTypes.td"
include "triton/Dialect/TritonGPU/IR/TritonGPUAttrDefs.td"
include "triton/Dialect/TritonGPU/IR/TritonGPUTypes.td"

class Tle_Op<string mnemonic, list<Trait> traits = []>
    : Op<Tle_Dialect, mnemonic,
         !listconcat(traits, [VerifyTensorLayoutsTrait])> {}

// Begin TLE-Lite
def Tle_ExtractTileOp : Tle_Op<"extract_tile", [Pure]> {
  let summary = "Extract a tile from a tensor with static offsets";

  let description = [{
    Extract a contiguous tile from a tensor based on static offsets.
    This is a zero-cost operation at runtime - it only reorganizes
    register values within each thread, with no inter-thread communication.

    Requirements:
      1. Offsets must be multiples of CTA tile sizes
      2. Tile shape must be multiples of CTA tile sizes
      3. Source and destination layouts must match at CTA tile level
  }];

  let arguments = (ins TT_Tensor:$src, TT_IntLike:$index);

  let results = (outs TT_Tensor:$result);
  let builders = [OpBuilder<(ins "Value":$src, "Value":$index,
      "ArrayRef<int64_t>":$tileShape)>];
  let assemblyFormat = [{
    $src `[` $index `]` attr-dict `:` qualified(type($src)) `,` qualified(type($index)) `->` qualified(type($result))
  }];

  let hasVerifier = 1;
}

def Tle_ExtractTileStoreOp
    : Tle_Op<"extract_tile_store", [MemoryEffects<[MemWrite]>]> {
  let summary = "extract a tensor tile directly into shared memory";

  let description = [{
    Materializes one logical tile of a distributed register tensor directly in
    an existing shared-memory descriptor.  Unlike `tle.extract_tile`, this op
    has no register-tensor result: source ownership is mapped straight to the
    destination shared layout.  It is introduced after layout selection by a
    fusion pass that folds `convert_layout + extract_tile + local_store`.

    The `index` is the row-major linear tile index, with the same interpretation
    as `tle.extract_tile`, and `tile_shape` must match the destination memdesc
    shape.
  }];

  let arguments = (ins TT_Tensor:$src, TTG_MemDescType:$dst,
                       TT_IntLike:$index, DenseI64ArrayAttr:$tile_shape);
  let assemblyFormat = [{
    $src `[` $index `]` `into` $dst attr-dict `:` qualified(type($src)) `,`
    qualified(type($index)) `,` qualified(type($dst))
  }];
  let hasVerifier = 1;
}

def Tle_InsertTileOp
    : Tle_Op<"insert_tile", [Pure,
                             DeclareOpInterfaceMethods<InferTypeOpInterface>,
]> {
  let arguments = (ins TT_Tensor:$src, TT_Tensor:$tile, TT_IntLike:$index);
  let results = (outs TT_Tensor:$result);
  let assemblyFormat = [{
    $src `[` $index `]` `=` $tile attr-dict `:` qualified(type($src)) `,` qualified(type($index)) `,` qualified(type($tile)) `->` qualified(type($result))
  }];
  let hasVerifier = 1;
}

def Tle_SetLayoutOp : Tle_Op<"gpu.set_layout", [
    Pure,
    SameOperandsAndResultShape,
    SameOperandsAndResultElementType
]> {
  let summary = "Attach a requested distributed encoding to a tensor value";
  let description = [{
    Carries a user-requested TritonGPU distributed encoding through the TLE
    frontend. The op is lowered during Triton-to-TritonGPU conversion, after
    encoding propagation has selected legal layouts for dependent values.
  }];
  let arguments = (ins TT_Tensor:$src, AnyAttr:$target_encoding);
  let results = (outs TT_Tensor:$result);
  let assemblyFormat = "$src attr-dict `:` qualified(type($src)) `->` qualified(type($result))";
}

// End TLE-Lite

// Begin TLE-Raw

def Tle_TensorType : AnyTypeOf<[TT_Type, TTG_MemDescType]>;
def Tle_ArgType : AnyTypeOf<[Tle_TensorType, LLVMPointerType, LLVMStructType]>;
def Tle_LocalPointerResultType : AnyTypeOf<[TT_Tensor, TT_Ptr, TT_Int]>;
def Tle_LocalPointerIndexType : AnyTypeOf<[TT_Tensor, TT_Int]>;
def Tle_WGMMAAType : AnyTypeOf<[TT_FpIntTensor, TTG_MemDescType]>;

// Tensor indices and the pointer result share a register encoding. The source
// MemDesc has an independent storage encoding (ignored by this tensor trait).
def Tle_LocalPointersOp : Tle_Op<"local_pointers", [Pure, SameOperandsAndResultEncoding]> {
  let arguments = (ins TTG_MemDescType:$src,
      Variadic<Tle_LocalPointerIndexType>:$indices);
  let results = (outs Tle_LocalPointerResultType:$result);
  let hasVerifier = 1;
}

def Tle_MemDescWGMMAViewOp : Tle_Op<"memdesc_wgmma_view", [Pure,
                                                           MemDescViewTrait,
                                                           SameOperandsAndResultElementType]> {
  let summary = "create a WGMMA descriptor view of a shared memory descriptor";

  let description = [{
    This operation returns a descriptor-only view of an existing shared memory
    allocation for WGMMA consumers. It does not allocate or move shared memory.

    The result type carries the logical matrix shape and WGMMA shared encoding
    required by the consumer. The source descriptor provides the underlying
    storage. The order attribute describes how logical offsets are mapped from
    the source view to the result view.
  }];

  let arguments = (
    ins TTG_MemDescType:$src,
    DenseI32ArrayAttr:$order
  );

  let results = (outs TTG_MemDescType:$result);

  let assemblyFormat = "$src attr-dict `:` qualified(type($src)) `->` qualified(type($result))";

  let hasVerifier = 1;
}

def Tle_MemDescAliasOp : Tle_Op<"memdesc_alias", [Pure, MemDescViewTrait]> {
  let summary = "create a typed view that aliases an existing shared memory descriptor";

  let description = [{
    This operation returns a descriptor-only view into an existing shared memory
    descriptor. It does not allocate or move shared memory.

    The result type carries the logical shape, element type, and encoding used
    by consumers. The source descriptor provides the backing storage. The
    offset_bytes attribute is a static byte offset from the source descriptor's
    current view base.
  }];

  let arguments = (
    ins TTG_MemDescType:$src,
    I64Attr:$offset_bytes
  );

  let results = (outs TTG_MemDescType:$result);

  let assemblyFormat = "$src attr-dict `:` qualified(type($src)) `->` qualified(type($result))";

  let hasVerifier = 1;
}

def Tle_PipeCreateOp : Tle_Op<"pipe.create"> {
  let summary = "create a typed TLE GPU pipe";
  let arguments = (ins
    Variadic<TTG_MemDescType>:$fields,
    I32Attr:$capacity,
    StrAttr:$scope,
    OptionalAttr<StrAttr>:$pipe_name,
    ArrayAttr:$field_names,
    OptionalAttr<ArrayAttr>:$readers,
    OptionalAttr<BoolAttr>:$one_shot
  );
  let results = (outs I32:$identity);
  let assemblyFormat = "($fields^)? attr-dict (`:` type($fields)^)?";
  let hasVerifier = 1;
}

def Tle_PipeWriterAcquireOp : Tle_Op<"pipe.writer_acquire"> {
  let arguments = (ins
    I32:$identity,
    Variadic<TTG_MemDescType>:$fields,
    I32:$stage,
    I1:$phase,
    I32Attr:$capacity,
    StrAttr:$scope,
    OptionalAttr<StrAttr>:$pipe_name,
    ArrayAttr:$field_names
  );
  let assemblyFormat = "$identity `,` $fields `[` $stage `,` $phase `]` attr-dict (`:` type($fields)^)?";
  let hasVerifier = 1;
}

def Tle_PipeWriterCommitOp : Tle_Op<"pipe.writer_commit"> {
  let arguments = (ins
    I32:$identity,
    Variadic<TTG_MemDescType>:$fields,
    I32:$stage,
    I32Attr:$capacity,
    StrAttr:$scope,
    OptionalAttr<StrAttr>:$pipe_name,
    ArrayAttr:$field_names
  );
  let assemblyFormat = "$identity `,` $fields `[` $stage `]` attr-dict (`:` type($fields)^)?";
  let hasVerifier = 1;
}

def Tle_PipeWriterCloseOp : Tle_Op<"pipe.writer_close"> {
  let arguments = (ins
    I32:$identity,
    Variadic<TTG_MemDescType>:$fields,
    I32:$stage,
    I1:$phase,
    I32Attr:$capacity,
    StrAttr:$scope,
    OptionalAttr<StrAttr>:$pipe_name,
    ArrayAttr:$field_names
  );
  let assemblyFormat = "$identity `,` $fields `[` $stage `,` $phase `]` attr-dict (`:` type($fields)^)?";
  let hasVerifier = 1;
}

def Tle_PipeReaderWaitOp : Tle_Op<"pipe.reader_wait"> {
  let arguments = (ins
    I32:$identity,
    Variadic<TTG_MemDescType>:$fields,
    I32:$stage,
    I1:$phase,
    I32Attr:$capacity,
    StrAttr:$scope,
    OptionalAttr<StrAttr>:$pipe_name,
    ArrayAttr:$field_names,
    OptionalAttr<StrAttr>:$reader_name
  );
  let results = (outs I1:$is_closed);
  let assemblyFormat = "$identity `,` $fields `[` $stage `,` $phase `]` attr-dict (`:` type($fields)^)?";
  let hasVerifier = 1;
}

def Tle_PipeReaderReleaseOp : Tle_Op<"pipe.reader_release", [
  DeclareOpInterfaceMethods<MemoryEffectsOpInterface>
]> {
  let arguments = (ins
    I32:$identity,
    Variadic<TTG_MemDescType>:$fields,
    I32:$stage,
    I32Attr:$capacity,
    StrAttr:$scope,
    OptionalAttr<StrAttr>:$pipe_name,
    ArrayAttr:$field_names,
    OptionalAttr<StrAttr>:$reader_name
  );
  let assemblyFormat = "$identity `,` $fields `[` $stage `]` attr-dict (`:` type($fields)^)?";
  let hasVerifier = 1;
}

def Tle_PipeDrainOp : Tle_Op<"pipe.drain", [
  DeclareOpInterfaceMethods<MemoryEffectsOpInterface>
]> {
  let summary = "rendezvous all pipe participants before whole-storage reuse";
  let description = [{
    `tle.pipe.drain` marks a one-shot lifecycle boundary for a whole pipe. The
    op is emitted by the writer task after `pipe.writer_close` and by every
    reader task after its final `pipe.reader_release`. Lowering verifies that
    all required participants reach the drain exactly once, outside conditional
    and loop regions of the task. It emits a dedicated mbarrier before the pipe
    backing storage may be reused through aliases.
  }];
  let arguments = (ins
    I32:$identity,
    Variadic<TTG_MemDescType>:$fields,
    I32Attr:$capacity,
    StrAttr:$scope,
    OptionalAttr<StrAttr>:$pipe_name,
    ArrayAttr:$field_names
  );
  let assemblyFormat = "$identity `,` $fields attr-dict (`:` type($fields)^)?";
  let hasVerifier = 1;
}

def Tle_PipeCallBeginOp : Tle_Op<"pipe.call_begin"> {
  let summary = "mark the beginning of a temporarily inlined pipe helper call";
  let arguments = (ins
    Variadic<AnyType>:$arguments,
    StrAttr:$callee,
    I64Attr:$call_id
  );
  let results = (outs Variadic<AnyType>:$aliases);
  let assemblyFormat = "$arguments attr-dict `:` functional-type($arguments, $aliases)";
  let hasVerifier = 1;
}

def Tle_PipeCallEndOp : Tle_Op<"pipe.call_end"> {
  let summary = "mark the end of a temporarily inlined pipe helper call";
  let arguments = (ins StrAttr:$callee, I64Attr:$call_id);
  let assemblyFormat = "attr-dict";
}

def Tle_PipeCallReturnOp : Tle_Op<"pipe.call_return"> {
  let summary = "preserve the result ABI of a temporarily inlined pipe call";
  let arguments = (ins Variadic<AnyType>:$values, I64Attr:$call_id);
  let results = (outs Variadic<AnyType>:$aliases);
  let assemblyFormat = "$values attr-dict `:` functional-type($values, $aliases)";
  let hasVerifier = 1;
}

def Tle_ExclusiveCumsumOp : Tle_Op<"exclusive_cumsum", [Pure, SameOperandsAndResultEncoding]> {
  let arguments = (ins TT_Tensor:$src, I32Attr:$axis, BoolAttr:$reverse);
  let results = (outs TT_Tensor:$exclusive, TT_Type:$total);
  let assemblyFormat = "$src attr-dict `:` type($src) `->` type($exclusive) `,` type($total)";
  let hasVerifier = 1;
}

def Tle_WGMMASharedOperandFenceOp : Tle_Op<"wgmma_shared_operand_fence"> {
  let arguments = (ins
    Variadic<TTG_MemDescType>:$deps,
    BoolAttr:$bCluster
  );

  let summary = "fence shared-memory operands before WGMMA async-proxy reads";

  let description = [{
    Orders prior generic-proxy shared-memory writes to the listed WGMMA shared
    operands before a following WGMMA reads them through the async proxy.
  }];

  let assemblyFormat = "$deps attr-dict `:` type($deps)";
  let hasVerifier = 1;
}

def Tle_WGMMAOp : Tle_Op<"wgmma", [
    TypesMatchWith<"result's type matches accumulator's type", "d", "c", "$_self">
]> {
  let summary = "TLE dialect-level Hopper WGMMA";

  let description = [{
    Represents a user-level asynchronous Hopper WGMMA before TritonGPU layout
    selection for the accumulator is materialized. The `a` operand may be a
    shared-memory descriptor or an in-register tensor, `b` is a shared-memory
    descriptor, and the accumulator/result are ordinary tensor values in the
    surrounding IR layout. `triton-tle-lower-wgmma` rewrites this op to
    `ttg.convert_layout` plus `ttng.warp_group_dot`.

    Logical-domain planning infers `active_n` and `active_k` from allocation
    shapes and tensor dataflow. These internal attributes record static logical
    extents inside the physical carrier. They do not change tensor or memdesc
    types. `active_n` defines only result columns `[0, active_n)`; the remaining
    physical carrier columns are unspecified. `active_k` reduces only over K
    `[0, active_k)`.
  }];

  let arguments = (ins
    Tle_WGMMAAType:$a,
    TTG_MemDescType:$b,
    TT_FpIntTensor:$c,
    DefaultValuedAttr<TT_InputPrecisionAttr, "::mlir::triton::InputPrecision::IEEE">:$inputPrecision,
    DefaultValuedAttr<I32Attr, "0">:$maxNumImpreciseAcc,
    DefaultValuedAttr<BoolAttr, "true">:$isAsync,
    OptionalAttr<I32Attr>:$active_n,
    OptionalAttr<I32Attr>:$active_k
  );

  let results = (outs TT_FpIntTensor:$d);

  // Preserve the pre-active-extent C++ builder API. The generated full builder
  // additionally accepts active_n/active_k attributes.
  let builders = [
    OpBuilder<(ins
      "::mlir::Type":$d,
      "::mlir::Value":$a,
      "::mlir::Value":$b,
      "::mlir::Value":$c,
      CArg<"::mlir::triton::InputPrecision",
           "::mlir::triton::InputPrecision::IEEE">:$inputPrecision,
      CArg<"uint32_t", "0">:$maxNumImpreciseAcc,
      CArg<"bool", "true">:$isAsync
    ), [{
      build($_builder, $_state, d, a, b, c, inputPrecision,
            maxNumImpreciseAcc, isAsync, /*active_n=*/IntegerAttr(),
            /*active_k=*/IntegerAttr());
    }]>
  ];

  let assemblyFormat = [{
    $a`,` $b`,` $c attr-dict `:` type($a) `*`
    qualified(type($b)) `,` type($c) `->` type($d)
  }];

  let hasVerifier = 1;
}

def Tle_WGMMAWaitOp : Tle_Op<"wgmma_wait", [
    SameOperandsAndResultEncoding,
    TypesMatchWith<"result's type matches input's type", "output", "input", "$_self">
]> {
  let summary = "wait for TLE dialect-level asynchronous Hopper WGMMA";

  let arguments = (ins
    TT_FpIntTensor:$input,
    I32Attr:$pendings
  );

  let results = (outs TT_FpIntTensor:$output);

  let assemblyFormat = "$input attr-dict `:` type($input) `->` type($output)";

  let hasVerifier = 1;
}

def Tle_BarrierAllocOp : Tle_Op<"barrier.alloc"> {
  let summary = "create a typed TLE GPU barrier array";
  let description = [{
    The allocation owns its mbarrier objects for the defining structured region.
    The lowering publishes initialization and invalidates owned objects before
    leaving that region. The descriptor must not escape the region; allocate in
    an enclosing region or caller when later users need a longer lifetime.
    A barrier passed to another function is borrowed by that function.
  }];
  let arguments = (ins
    I32Attr:$num_barriers,
    I32Attr:$arrive_count,
    I32Attr:$init_polarity,
    OptionalAttr<I32Attr>:$expect_bytes
  );
  let results = (outs TTG_MemDescType:$result);
  let assemblyFormat = "attr-dict `:` qualified(type($result))";
  let hasVerifier = 1;
}

def Tle_BarrierWaitOp : Tle_Op<"barrier.wait"> {
  let summary = "wait on a TLE GPU barrier slot";
  let arguments = (ins
    TTG_MemDescType:$barrier,
    Optional<I32>:$phase,
    StrAttr:$backend,
    I32Attr:$named_id,
    I32Attr:$named_num_threads
  );
  let assemblyFormat = "$barrier (`,` $phase^)? attr-dict `:` qualified(type($barrier))";
  let hasVerifier = 1;
}

def Tle_BarrierArriveOp : Tle_Op<"barrier.arrive"> {
  let summary = "arrive on a TLE GPU barrier slot";
  let arguments = (ins
    TTG_MemDescType:$barrier,
    Optional<I32>:$phase,
    StrAttr:$backend,
    I32Attr:$arrive_count,
    I32Attr:$named_id,
    I32Attr:$named_num_threads
  );
  let assemblyFormat = "$barrier (`,` $phase^)? attr-dict `:` qualified(type($barrier))";
  let hasVerifier = 1;
}

def Tle_TMAStoreCommitGroupOp
    : Tle_Op<"tma_store.commit_group", [MemoryEffects<[MemRead, MemWrite]>]> {
  let summary = "commit the current TMA store bulk group";

  let description = [{
    Commits outstanding shared-to-global TMA store messages issued by this
    agent into the current bulk group.  This op makes TMA store group
    boundaries explicit in TLE IR so scheduling passes can group adjacent
    stores and place waits at the latest safe point.
  }];

  let assemblyFormat = "attr-dict";
}

def Tle_DistributedBarrierOp : Tle_Op<"distributed_barrier",
                                      [MemoryEffects<[MemRead, MemWrite]>]> {
  let arguments = (ins
    Optional<AnyType>:$src,
    OptionalAttr<StrAttr>:$space,
    OptionalAttr<StrAttr>:$barrier_type,
    OptionalAttr<Tle_MemoryOrderAttr>:$order,
    OptionalAttr<StrAttr>:$group_kind,
    OptionalAttr<I32Attr>:$barrier_index,
    OptionalAttr<I32Attr>:$context_id,
    OptionalAttr<Tle_SyncScopeAttr>:$memory_scope,
    OptionalAttr<I32Attr>:$group_rank,
    OptionalAttr<DenseI32ArrayAttr>:$group_shape,
    OptionalAttr<DenseI32ArrayAttr>:$group_axes,
    OptionalAttr<DenseI32ArrayAttr>:$group_mask,
    OptionalAttr<DenseI32ArrayAttr>:$group_domain_shape
  );
  let hasVerifier = 1;
}

def Tle_RemotePointersOp : Tle_Op<"remote_pointers", [
    Pure,
    AttrSizedOperandSegments
]> {
  let arguments = (ins
    Optional<Tle_LocalPointerResultType>:$src,
    Optional<I64>:$comm,
    TT_Int:$shard_id,
    StrAttr:$space,
    Optional<TT_IntLike>:$offset,
    Optional<I32>:$signal_slot,
    Optional<I64>:$local_mem,
    OptionalAttr<I32Attr>:$context_id,
    OptionalAttr<Tle_FlagCXCoopKindAttr>:$coop_kind,
    UnitAttr:$transfer,
    OptionalAttr<Tle_MemoryOrderAttr>:$order
  );

  let results = (outs Tle_LocalPointerResultType:$result);
  let hasVerifier = 1;
  let extraClassDeclaration = [{
    bool isTransferMarker() { return getSpace() == "node" || getTransfer(); }
  }];
}

def Tle_GetNumPesOp : Tle_Op<"get_num_pes"> {
  let summary = "Get the number of intra-node PEs";
  let arguments = (ins
    Optional<Tle_LocalPointerResultType>:$src
  );
  let results = (outs I32:$result);
  let hasVerifier = 1;
}

class Tle_RemoteTransferOp<string mnemonic, dag extraArgs = (ins)> : Tle_Op<mnemonic, [
    MemoryEffects<[MemRead, MemWrite]>
]> {
  let summary = "execute a fused FlagCX memory transfer";
  let description = [{
    Represents a transfer after a tle.remote_pointers marker and its
    load/store users have been fused. team_kind selects the rank domain.
    INTRA interprets peer as a node-local rank. WORLD interprets peer as
    a global rank and is the default.
    Offsets and nelems are expressed in elements; elem_bytes is applied during
    lowering to form byte offsets and the byte count passed to FlagCX. Nelems
    must be greater than zero. context_id must be an i32 attribute in
    [0, INT32_MAX] selecting a context when FlagCX uses the network path.
    order selects the FlagCX memory order and defaults to relaxed.
  }];

  let arguments = !con((ins
    I64:$src,
    I64:$dst_mem,
    I64:$comm,
    I32:$peer,
    I64:$src_offset,
    I64:$dst_offset,
    I64:$nelems,
    I32Attr:$context_id,
    I64Attr:$elem_bytes,
    Tle_FlagCXCoopKindAttr:$coop_kind,
    DefaultValuedAttr<Tle_FlagCXTeamKindAttr, "::mlir::triton::tle::FlagCXTeamKind::WORLD">:$team_kind,
    DefaultValuedAttr<Tle_MemoryOrderAttr, "::mlir::triton::tle::MemoryOrder::RELAXED">:$order
  ), extraArgs);

  let hasVerifier = 1;
}

def Tle_RemotePutOp : Tle_RemoteTransferOp<"remote_put", (ins Optional<I32>:$signal_slot)> {
  let summary = "put data from local registered memory to a peer";
  let description = [{
    A signal_slot selects a network PUT with one receiver-side increment after
    payload delivery. This form requires a WORLD peer, a network context and
    the default order. The receiver owns the matching acquire wait.
  }];
}

def Tle_RemoteGetOp : Tle_RemoteTransferOp<"remote_get"> {
  let summary = "get data from a peer into local registered memory";
}

def Tle_GetDeviceIdOp : Tle_Op<"get_device_id"> {
  let summary = "Get local PE id";
  let arguments = (ins
     Optional<AnyType>:$input
  );
  let results = (outs I32:$result);
  let hasVerifier = 1;
}

def Tle_GetWorldRankOp : Tle_Op<"get_world_rank"> {
  let summary = "Get global PE rank";
  let arguments = (ins
     Tle_LocalPointerResultType:$input
  );
  let results = (outs I32:$result);
  let hasVerifier = 1;
}


def Tle_DSLRegionOp : Tle_Op<"dsl_region", [IsolatedFromAbove, MemDescViewTrait,
                                            DeclareOpInterfaceMethods<MemoryEffectsOpInterface>]> {
  let arguments = (ins
    Variadic<Tle_ArgType>:$inputs,
    StrAttr:$region_dialect,
    StrAttr:$arg_dialect,
    DenseI32ArrayAttr:$output_operand_indices,
    OptionalAttr<StrAttr>:$hint
  );
  let results = (outs Variadic<Tle_ArgType>:$outputs);
  let regions = (region AnyRegion:$body);
  let hasVerifier = 1;
}

def Tle_YieldOp : Tle_Op<"yield", [Pure, Terminator, ReturnLike,
                                   HasParent<"DSLRegionOp">]> {
  let arguments = (ins Variadic<Tle_ArgType>:$inputs);
  let assemblyFormat = "attr-dict ($inputs^ `:` type($inputs))?";
}

def Tle_ExtractAllocatedPtrOp
    : Tle_Op<"extract_allocated_ptr", [Pure]> {
  let arguments = (ins Tle_ArgType:$input);
  let results = (outs LLVMPointerType:$ptr);
  let assemblyFormat = "$input attr-dict `:` type($input) `to` type($ptr)";
}

def Tle_ExtractAlignedPtrOp
    : Tle_Op<"extract_aligned_ptr", [Pure]> {
  let arguments = (ins Tle_ArgType:$input);
  let results = (outs LLVMPointerType:$ptr);
  let assemblyFormat = "$input attr-dict `:` type($input) `to` type($ptr)";
}

def Tle_ExtractOffsetOp
    : Tle_Op<"extract_offset", [Pure]> {
  let arguments = (ins Tle_TensorType:$input);
  let results = (outs I64:$ptr);
  let assemblyFormat = "$input attr-dict `:` type($input) `to` type($ptr)";
}

def Tle_ExtractSizesOp
    : Tle_Op<"extract_sizes", [Pure]> {
  let arguments = (ins Tle_TensorType:$input);
  let results = (outs Variadic<I64>:$sizes);
  let assemblyFormat = "$input attr-dict `:` type($input) `to` type($sizes)";
  let builders = [OpBuilder<(ins "size_t":$num, "Value":$input)>];
}

def Tle_ExtractStridesOp
    : Tle_Op<"extract_strides", [Pure]> {
  let arguments = (ins Tle_TensorType:$input);
  let results = (outs Variadic<I64>:$strides);
  let assemblyFormat = "$input attr-dict `:` type($input) `to` type($strides)";
  let builders = [OpBuilder<(ins "size_t":$num, "Value":$input)>];
}

def Tle_ExtractPtrOp : Tle_Op<"extract_ptr", [Pure]> {
  let arguments = (ins TT_Ptr:$input);
  let results = (outs LLVMPointerType:$ptr);
  let assemblyFormat = "$input attr-dict `:` type($input) `to` type($ptr)";
}

def Tle_PackOp
    : Tle_Op<"pack", [MemDescViewTrait, Pure]> {
  let arguments = (ins LLVMStructType:$input);
  let results = (outs Tle_TensorType:$output);
  let assemblyFormat = "$input attr-dict `:` type($input) `to` type($output)";
  let hasVerifier = 1;
}

def Tle_SignalOp : Tle_Op<"signal", [MemoryEffects<[MemRead, MemWrite]>]> {
  let summary = "Atomically update a remote signal slot";
  let description = [{
    Obtains a pre-allocated network context from `comm`, then either
    increments the selected remote signal slot by one or adds `value` to it.
    This operation only sends a signal; it does not transfer user data or wait
    for the remote signal to reach a value.
  }];

  let arguments = (ins
    Tle_LocalPointerResultType:$comm,
    I32:$peer,
    I32:$slot_id,
    Optional<I64>:$value,
    Tle_SignalOpKindAttr:$signal_op,
    Tle_FlagCXTeamKindAttr:$team_kind,
    Tle_FlagCXCoopKindAttr:$coop_kind,
    I32Attr:$context_id,
    Tle_SyncScopeAttr:$scope
  );

  let results = (outs);

  let assemblyFormat = [{
    `(` $signal_op `,` $team_kind `,` $coop_kind `,` $scope `)` $comm `,` $peer `,` $slot_id (`,` $value^)?  attr-dict `:`
    functional-type(operands, results)
  }];

  let hasVerifier = true;
}

def Tle_SignalWaitOp : Tle_Op<"signal_wait"> {
  let summary = "Wait for a remote signal slot to become the target value";
  let description = [{
    Obtains a pre-allocated network context from `comm`, then spin-waits the selected
    signal slot to reach the target value (actual value >= target),
    or waits the signal to reach its shadow value.
  }];

  let arguments = (ins
    Tle_LocalPointerResultType:$comm,
    I32:$slot_id,
    Tle_SignalWaitKindAttr:$wait_kind,
    Optional<I64>:$target,
    Tle_FlagCXCoopKindAttr:$coop_kind,
    I32Attr:$context_id,
    Tle_MemoryOrderAttr:$order
  );

  let results = (outs);

  let assemblyFormat = [{
    `(` $wait_kind `,` $coop_kind `,` $order `)` $comm `,` $slot_id (`,` $target^)?  attr-dict `:`
    functional-type(operands, results)
  }];

  let hasVerifier = true;
}

#endif
