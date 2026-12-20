// Copyright 2025-     FlagOS Contributors
// SPDX-License-Identifier: MIT
//===- KernelOps.td - minimal EVAS Kernel schemas -------*- tablegen -*-===//
//
// Destination-style SDK-specific operations in the Kernel dialect. Only
// construction and verification structure is declared here; execution
// interfaces stay in EvoFC.
//

#ifndef EVAS_DIALECT_KERNEL_IR_KERNELOPS
#define EVAS_DIALECT_KERNEL_IR_KERNELOPS

include "evas/Dialect/Kernel/IR/KernelBase.td"
include "evas/Dialect/Kernel/IR/KernelEnums.td"
include "mlir/Interfaces/DestinationStyleOpInterface.td"

// All SDK-specific operations in this file are destination-style. Their
// tiling, effects, bufferization, folding and canonicalization interfaces are
// intentionally not declared in this compatibility layer.
class Kernel_DpsOp<string mnemonic, list<Trait> traits = []> :
    Op<Kernel_Dialect, mnemonic,
       !listconcat([DestinationStyleOpInterface], traits)>;

def Kernel_TakeOp : Kernel_DpsOp<"take">{
  let summary = "Take operator";
  let description = [{
    Takes elements on the dim axis
    for example
        input [21128,768]  indices [1024]
        dimension =0 indices_dim =1  => output [1024,768]
  }];
  let arguments = (ins KernelTensorOrMemref:$input,
                       KernelTensorOrMemref:$indices,
                       KernelTensorOrMemref:$output,
                       Optional<KernelTensorOrMemref>:$tmp_buffer,
                       DefaultValuedAttr<I64Attr, "0">:$dimension,
                       DefaultValuedAttr<I64Attr, "1">:$indices_dim,
                       DefaultValuedAttr<Kernel_EvaMindReduceModeAttr,
                                        "::mlir::kernel::EvaMindReduceMode::NO_REDUCE">:$reduce_mode
  );
  let assemblyFormat =[{
      `ins` `(` $input `,` $indices (`,` $tmp_buffer^)? `:` type($input) `,` type($indices)  (`,` type($tmp_buffer)^)? `)`
      `outs` `(` $output `:` type($output) `)`
      `{`
          `dimension` `:` $dimension
          (`,` `indices_dim` `:` $indices_dim^)?
          (`,` `reduce_mode` `:` $reduce_mode^)?
      `}` attr-dict
       (`->` type($result)^)?
  }];
  let results = (outs Variadic<AnyRankedTensor>:$result);
  let hasVerifier = 1;
  let extraClassDeclaration = [{
    ShapedType getInputOperandType() {
      return cast<ShapedType>(getInput().getType());
    }
    ShapedType getIndicesOperandType() {
      return cast<ShapedType>(getIndices().getType());
    }
    ShapedType getOutputOperandType() {
      return cast<ShapedType>(getOutput().getType());
    }
    int64_t getInputOperandRank() {
      return getInputOperandType().getRank();
    }
    int64_t getIndicesOperandRank() {
      return getIndicesOperandType().getRank();
    }
    int64_t getOutputOperandRank() {
      return getOutputOperandType().getRank();
    }
    MutableOperandRange getDpsInitsMutable() { return getOutputMutable(); }
  }];
}


def Kernel_EvScatterOp :  Kernel_DpsOp<"ev_scatter", [AttrSizedOperandSegments]>{
  let summary = "Scatter operator";
  let description = [{
    Apply updates along `dimension` to the read/write DPS output. Indices are
    rank-one; the optional ui8 mask is per index and requires a free_mm buffer.
    For output [21128,768], indices [1024], update [1024,768], dim=0, the
    result retains the output shape [21128,768]. The frontend expands masked
    multi-element updates into element scatters for SDKs requiring W == 1.
  }];
  let hasVerifier = 1;
  let arguments = (ins KernelTensorOrMemref:$indices,
                       KernelTensorOrMemref:$update,
                       KernelTensorOrMemref:$output,
                       Optional<KernelTensorOrMemref>:$mask,
                       Optional<KernelTensorOrMemref>:$tmp_buffer,
                       Optional<KernelTensorOrMemref>:$free_mm,
                       DefaultValuedAttr<I64Attr, "0">:$dimension,
                       DefaultValuedAttr<Kernel_EvaMindReduceModeAttr,
                                        "::mlir::kernel::EvaMindReduceMode::NO_REDUCE">:$reduce_mode
  );
  let builders = [
      OpBuilder<(ins "TypeRange":$resultType, "Value":$indices,
                    "Value":$update, "Value":$output, "Value":$tmp_buffer,
                    CArg<"int64_t", "0">:$dimension,
                    CArg<"::mlir::kernel::EvaMindReduceMode",
                          "::mlir::kernel::EvaMindReduceMode::NO_REDUCE">:$reduce_mode),
      [{ build($_builder, $_state, resultType, indices, update, output, Value{}, tmp_buffer, Value{}, dimension, reduce_mode); }]>
  ];

  let results = (outs Variadic<AnyRankedTensor>:$result);
  let extraClassDeclaration = [{
    // Scatter has a single read/write DPS destination. Keep this accessor for
    // scheduling code that reasons about the logical input shape.
    Value getInput() { return getOutput(); }
    ShapedType getInputOperandType() {
      return cast<ShapedType>(getOutput().getType());
    }
    ShapedType getIndicesOperandType() {
      return cast<ShapedType>(getIndices().getType());
    }
    ShapedType getOutputOperandType() {
      return cast<ShapedType>(getOutput().getType());
    }
    int64_t getInputOperandRank() {
      return getInputOperandType().getRank();
    }
    int64_t getIndicesOperandRank() {
      return getIndicesOperandType().getRank();
    }
    int64_t getOutputOperandRank() {
      return getOutputOperandType().getRank();
    }
    MutableOperandRange getDpsInitsMutable() { return getOutputMutable(); }
  }];
}


def Kernel_CastOp : Kernel_DpsOp<"cast",
  []
  >{
  let summary = "Cast operator";
  let description = [{
    "Cast operator"
  }];
  let arguments = (ins KernelTensorOrMemref:$input,
                       KernelTensorOrMemref:$output,
                       DefaultValuedAttr<Kernel_EvaMindCastRndModeAttr, "::mlir::kernel::EvaMindCastRndMode::RMM">: $rounding_mode);

  let results = (outs Variadic<AnyRankedTensor>:$result);
  let assemblyFormat =[{
      `ins` `(` $input `:` type($input) `)`
      `outs` `(` $output `:` type($output) `)`
      `{` `rounding_mode` `:` $rounding_mode `}`
       attr-dict
       (`->` type($result)^)?
  }];
  let hasVerifier = 1;
  let extraClassDeclaration = [{
    ::mlir::Operation::operand_range getInputs() { return getODSOperands(0); }
    ::mlir::Operation::operand_range getOutputs() { return getODSOperands(1); }
    static void build(::mlir::OpBuilder &odsBuilder, ::mlir::OperationState &odsState, ValueRange inputs, ValueRange outputs, ArrayRef<NamedAttribute> attributes = {}){
        assert(inputs.size() + outputs.size() == 2u && "mismatched number of parameters");
        odsState.addOperands(inputs[0]);
        odsState.addOperands(outputs[0]);
        odsState.addAttributes(attributes);
    }
    static void build(::mlir::OpBuilder &odsBuilder, ::mlir::OperationState &odsState, TypeRange resultTensorTypes, ValueRange inputs, ValueRange outputs, ArrayRef<NamedAttribute> attributes = {}){
        assert(inputs.size() + outputs.size() == 2u && "mismatched number of parameters");
        odsState.addOperands(inputs);
        odsState.addOperands(outputs);
        odsState.addAttributes(attributes);
        odsState.addTypes(resultTensorTypes);
    }
    ShapedType getInputOperandType() {
      return cast<ShapedType>(getInput().getType());
    }
    ShapedType getOutputOperandType() {
      return cast<ShapedType>(getOutput().getType());
    }
    int64_t getInputOperandRank() {
      return getInputOperandType().getRank();
    }
    int64_t getOutputOperandRank() {
      return getOutputOperandType().getRank();
    }
    MutableOperandRange getDpsInitsMutable() { return getOutputMutable(); }
  }];
}


def Kernel_ArgmaxOp : Kernel_DpsOp<"argmax",
  []>{
  let hasVerifier = 1;
  let arguments  = (ins KernelTensorOrMemref:$input,
                        KernelTensorOrMemref:$output,
                        DenseI64ArrayAttr:$dimensions
                   );
  let results = (outs Variadic<AnyRankedTensor>:$result);
  let assemblyFormat =[{
      attr-dict
      `ins` `(` $input `:` type($input) `)`
      `outs` `(` $output `:` type($output) `)`
      `{`
           `dimensions` `:` $dimensions
      `}`
      (`->` type($result)^)?
  }];
  let extraClassDeclaration = [{
    ::mlir::Operation::operand_range getInputs() { return getODSOperands(0); }
    ::mlir::Operation::operand_range getOutputs() {
    return getODSOperands(1);
    }
    ::mlir::Operation::operand_range getInits() { return getODSOperands(1); }
    ShapedType getInputOperandType() {
      return cast<ShapedType>(getInput().getType());
    }
    ShapedType getOutputOperandType() {
      return cast<ShapedType>(getOutput().getType());
    }
    int64_t getInputOperandRank() {
      return getInputOperandType().getRank();
    }
    int64_t getOutputOperandRank() {
      return getOutputOperandType().getRank();
    }
    MutableOperandRange getDpsInitsMutable() {
      return getOutputMutable();
    }
  }];
}


def Kernel_TopkOp : Kernel_DpsOp<"topk",
  []>{
  let hasVerifier = 1;
  let arguments  = (ins KernelTensorOrMemref:$input,
                        KernelTensorOrMemref:$output_val,
                        Optional<KernelTensorOrMemref>:$output_index,
                        DefaultValuedAttr<I64Attr, "0">:$k,
                        DefaultValuedAttr<I64Attr, "0">:$dimension,
                        DefaultValuedAttr<BoolAttr, "1">:$largest
                   );
  let results = (outs Variadic<AnyRankedTensor>:$result);
  let assemblyFormat =[{
      attr-dict
      `ins` `(` $input `:` type($input) `)`
      `outs` `(` $output_val (`,` $output_index^)? `:` type($output_val) (`,` type($output_index)^)? `)`
      `{` `k` `:` $k `,`
           `dimension` `:` $dimension `,`
          `largest` `:` $largest
      `}`
      (`->` type($result)^)?
  }];
  let extraClassDeclaration = [{
    ::mlir::Operation::operand_range getInputs() { return getODSOperands(0); }
    ::mlir::Operation::operand_range getOutputs() {
    auto range = getODSOperandIndexAndLength(1);
    return ::mlir::MutableOperandRange(getOperation(), range.first, getNumOperands() -1 );
    }
    ShapedType getInputOperandType() {
      return cast<ShapedType>(getInput().getType());
    }
    ShapedType getOutputValOperandType() {
      return cast<ShapedType>(getOutputVal().getType());
    }
    int64_t getInputOperandRank() {
      return getInputOperandType().getRank();
    }
    int64_t getOutputValOperandRank() {
      return getOutputValOperandType().getRank();
    }
    MutableOperandRange getDpsInitsMutable() {
      auto range = getODSOperandIndexAndLength(1);
      return ::mlir::MutableOperandRange(getOperation(), range.first, getNumOperands() - 1);
    }
  }];
}


def Kernel_ArgminOp
    : Kernel_DpsOp<"argmin", []> {
  let hasVerifier = 1;
  let arguments = (ins KernelTensorOrMemref:$input, KernelTensorOrMemref:$output,
      DenseI64ArrayAttr:$dimensions);
  let results = (outs Variadic<AnyRankedTensor>:$result);
  let assemblyFormat = [{
      attr-dict
      `ins` `(` $input `:` type($input) `)`
      `outs` `(` $output `:` type($output) `)`
      `{`
           `dimensions` `:` $dimensions
      `}`
      (`->` type($result)^)?
  }];
  let extraClassDeclaration = [{
    ::mlir::Operation::operand_range getInputs() { return getODSOperands(0); }
    ::mlir::Operation::operand_range getOutputs() {
    return getODSOperands(1);
    }
    ::mlir::Operation::operand_range getInits() { return getODSOperands(1); }
    ShapedType getInputOperandType() {
      return cast<ShapedType>(getInput().getType());
    }
    ShapedType getOutputOperandType() {
      return cast<ShapedType>(getOutput().getType());
    }
    int64_t getInputOperandRank() {
      return getInputOperandType().getRank();
    }
    int64_t getOutputOperandRank() {
      return getOutputOperandType().getRank();
    }
    MutableOperandRange getDpsInitsMutable() {
      return getOutputMutable();
    }
  }];
}


def Kernel_CumsumOp : Kernel_DpsOp<"cumsum",
    []> {
  let summary = [{Do cumulative sum operation along the specified dimension.}];
  let description = [{Do cumulative sum operation along the specified dimension.}];

  let arguments = (ins KernelTensorOrMemref:$input,
                       KernelTensorOrMemref:$output,
                       DefaultValuedAttr<I64Attr, "0">:$dimension);
  let results = (outs Variadic<AnyRankedTensor>:$result);
  let assemblyFormat = [{ attr-dict `dimension` `(` $dimension `)`
    `ins` `(` $input `:` type($input) `)` `outs` `(` $output `:` type($output) `)` (`->` type($result)^)? }];

  let extraClassDeclaration = [{
    ::mlir::Operation::operand_range getInputs() { return getODSOperands(0); }
    ::mlir::Operation::operand_range getOutputs() { return getODSOperands(1); }
    MutableOperandRange getDpsInitsMutable() { return getOutputMutable(); }
    ShapedType getInputOperandType() {return cast<ShapedType>(getInput().getType());}
    int64_t getInputOperandRank() {return getInputOperandType().getRank();}
    ShapedType getOutputOperandType() {return cast<ShapedType>(getOutput().getType());}
    int64_t getOutputOperandRank() {return getOutputOperandType().getRank();}
  }];
  let hasVerifier = 1;
}


#endif // EVAS_DIALECT_KERNEL_IR_KERNELOPS
