// Copyright 2025-     FlagOS Contributors
// SPDX-License-Identifier: MIT
//===- KernelElementwiseOps.td - minimal Kernel elementwise -*- tablegen -*-===//
//
// This file contains the structured elementwise operations that
// are emitted by the EVAS frontend. Their scalar regions preserve computation
// when generic Linalg transformations are applied.
//

#ifndef EVAS_DIALECT_KERNEL_IR_KERNELELEMENTWISEOPS
#define EVAS_DIALECT_KERNEL_IR_KERNELELEMENTWISEOPS

include "evas/Dialect/Kernel/IR/KernelBase.td"
include "evas/Dialect/Kernel/IR/KernelEnums.td"
include "mlir/Dialect/Linalg/IR/LinalgInterfaces.td"
include "mlir/Interfaces/DestinationStyleOpInterface.td"
include "mlir/Interfaces/SideEffectInterfaces.td"

// Elementwise ops expose executable scalar regions. Validate structural
// invariants before the Linalg interface inspects operand ranks or DPS inits.
class Kernel_ElementwiseOp<string mnemonic, list<Trait> props = []> :
    Op<Kernel_Dialect, mnemonic, !listconcat([
           NativeOpTrait<"KernelElementwise">,
           SingleBlockImplicitTerminator<"linalg::YieldOp">,
           DestinationStyleOpInterface,
           LinalgStructuredInterface,
           RecursiveMemoryEffects,
           DeclareOpInterfaceMethods<MemoryEffectsOpInterface>,
           AttrSizedOperandSegments], props)> {
  let arguments = (ins Variadic<AnyType>:$inputs,
                       Variadic<AnyShaped>:$outputs);
  let results = (outs Variadic<AnyTensor>:$result_tensors);
  let regions = (region AnyRegion:$region);
  let skipDefaultBuilders = 1;
  let builders = [
    OpBuilder<(ins "ValueRange":$inputs, "ValueRange":$outputs,
                   CArg<"ArrayRef<NamedAttribute>", "{}">:$attributes), [{
      buildElementwiseOp($_builder, $_state, std::nullopt, inputs, outputs,
                        attributes, getRegionBuilder());
    }]>,
    OpBuilder<(ins "TypeRange":$resultTensorTypes, "ValueRange":$inputs,
                   "ValueRange":$outputs,
                   CArg<"ArrayRef<NamedAttribute>", "{}">:$attributes), [{
      buildElementwiseOp($_builder, $_state, resultTensorTypes, inputs, outputs,
                        attributes, getRegionBuilder());
    }]>,
    OpBuilder<(ins "TypeRange":$resultTensorTypes, "ValueRange":$operands,
                   CArg<"ArrayRef<NamedAttribute>", "{}">:$attributes), [{
      unsigned inputs = getNumRegionArgs() - 1;
      assert(operands.size() == inputs + 1 && "incorrect elementwise arity");
      buildElementwiseOp($_builder, $_state, resultTensorTypes,
                        operands.take_front(inputs), operands.drop_front(inputs),
                        attributes, getRegionBuilder());
    }]>
  ];

  code elementwiseInterfaceDecls = [{
    bool hasIndexSemantics() { return getOperationName() == "kernel.range"; }
    SmallVector<utils::IteratorType> getIteratorTypesArray();
    ArrayAttr getIndexingMaps();
    static void regionBuilder(
        ImplicitLocOpBuilder &builder, Block &block,
        ArrayRef<NamedAttribute> attributes,
        function_ref<InFlightDiagnostic()> emitError);
    static std::function<void(
        ImplicitLocOpBuilder &, Block &, ArrayRef<NamedAttribute>,
        function_ref<InFlightDiagnostic()>)> getRegionBuilder() {
      return regionBuilder;
    }
    MutableOperandRange getDpsInitsMutable() { return getOutputsMutable(); }
    std::string getLibraryCallName() {
      return "op_has_no_registered_library_name";
    }
  }];
}

class Kernel_TernaryOp<string mnemonic, list<Trait> traits = []> :
    Kernel_ElementwiseOp<mnemonic, traits> {
  let extraClassDeclaration = elementwiseInterfaceDecls # [{
    static unsigned getNumRegionArgs() { return 4; }
  }];
}

class Kernel_BinaryOp<string mnemonic, list<Trait> traits = []> :
    Kernel_ElementwiseOp<mnemonic, traits> {
  let extraClassDeclaration = elementwiseInterfaceDecls # [{
    static unsigned getNumRegionArgs() { return 3; }
  }];
}

class Kernel_UnaryOp<string mnemonic, list<Trait> traits = []> :
    Kernel_ElementwiseOp<mnemonic, traits> {
  let extraClassDeclaration = elementwiseInterfaceDecls # [{
    static unsigned getNumRegionArgs() { return 2; }
  }];
}

// SDK operand order is accumulator, multiplicand, multiplier.
def Kernel_MaccOp : Kernel_TernaryOp<"macc"> {}

def Kernel_WhereOp : Kernel_TernaryOp<"where"> {}

def Kernel_Exp2Op : Kernel_UnaryOp<"exp2"> {}

def Kernel_BitwiseAndOp : Kernel_BinaryOp<"bitwise_and"> {}

def Kernel_BitwiseXorOp : Kernel_BinaryOp<"bitwise_xor"> {}

def Kernel_BitwiseOrOp : Kernel_BinaryOp<"bitwise_or"> {}

def Kernel_LogicalOrOp : Kernel_BinaryOp<"logical_or"> {}

def Kernel_ModOp : Kernel_BinaryOp<"mod"> {}


def Kernel_RangeOp : Kernel_ElementwiseOp<"range"> {
    let extraClassDeclaration = elementwiseInterfaceDecls # [{
        static unsigned getNumRegionArgs() {
          return 3;
        }
    }];
}


def Kernel_EqualOp : Kernel_BinaryOp<"equal"> {}


def Kernel_LessOp : Kernel_BinaryOp<"less"> {}


def Kernel_LessEqualOp : Kernel_BinaryOp<"less_equal"> {}


def Kernel_NotEqualOp : Kernel_BinaryOp<"not_equal"> {}


def Kernel_SigmoidOp : Kernel_UnaryOp<"sigmoid"> {}

def Kernel_GeluOp : Kernel_UnaryOp<"gelu"> {
  let arguments = (ins
      Variadic<AnyShaped>:$inputs,
      Variadic<AnyShaped>:$outputs,
      DefaultValuedAttr<Kernel_GeluApproxAlgoAttr, "::mlir::kernel::GeluApproxAlgo::TANH">: $approx_algo
    );
}


def Kernel_TruncdivOp : Kernel_BinaryOp<"truncdiv"> {}

// Same-shape, equal-width bit reinterpretation. Execution preserves every bit.

def Kernel_BitcastOp : Kernel_UnaryOp<"bitcast"> {
  let hasVerifier = 1;
}


def Kernel_ShiftLeftOp : Kernel_BinaryOp<"shift_left"> {}


def Kernel_ShiftRightLogicalOp : Kernel_BinaryOp<"shift_right_logical"> {}


def Kernel_ShiftRightArithmeticOp : Kernel_BinaryOp<"shift_right_arithmetic"> {}


def Kernel_TanOp : Kernel_UnaryOp<"tan"> {}


def Kernel_Log2Op : Kernel_UnaryOp<"log2"> {
  let arguments = (ins
      Variadic<AnyShaped>:$inputs,
      Variadic<AnyShaped>:$outputs,
      DefaultValuedAttr<Kernel_EvaMindPrecisionConfigAttr, "::mlir::kernel::EvaMindPrecisionConfig::DEFAULT">: $precision_config
    );
}


def Kernel_Log10Op : Kernel_UnaryOp<"log10"> {
  let arguments = (ins
      Variadic<AnyShaped>:$inputs,
      Variadic<AnyShaped>:$outputs,
      DefaultValuedAttr<Kernel_EvaMindPrecisionConfigAttr, "::mlir::kernel::EvaMindPrecisionConfig::DEFAULT">: $precision_config
    );
}


def Kernel_SinOp : Kernel_UnaryOp<"sin"> {
  let arguments = (ins
      Variadic<AnyShaped>:$inputs,
      Variadic<AnyShaped>:$outputs,
      DefaultValuedAttr<Kernel_EvaMindPrecisionConfigAttr, "::mlir::kernel::EvaMindPrecisionConfig::DEFAULT">: $precision_config
    );
}


def Kernel_CosOp : Kernel_UnaryOp<"cos"> {
  let arguments = (ins
      Variadic<AnyShaped>:$inputs,
      Variadic<AnyShaped>:$outputs,
      DefaultValuedAttr<Kernel_EvaMindPrecisionConfigAttr, "::mlir::kernel::EvaMindPrecisionConfig::DEFAULT">:$precision_config
    );
}


def Kernel_ArcSinOp : Kernel_UnaryOp<"arc_sin"> {}


#endif // EVAS_DIALECT_KERNEL_IR_KERNELELEMENTWISEOPS
