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
#ifndef GCU_ATTR_DEFS
#define GCU_ATTR_DEFS

include "mlir/Dialect/GPU/IR/CompilationAttrInterfaces.td"
include "mlir/IR/EnumAttr.td"
include "Dialect/GCU/IR/GCUDialect.td"

class GCU_Attr<string attrName, string attrMnemonic, list<Trait> traits = []>
    : AttrDef<GCU_Dialect, attrName, traits> {
  let mnemonic = attrMnemonic;
}

//===----------------------------------------------------------------------===//
// GCU address space attribute.
//===----------------------------------------------------------------------===//

class GCU_I32Enum<string name, string description, list<I32EnumAttrCase> cases>
    : I32EnumAttr<name, description, cases> {
  let genSpecializedAttr = 0;
  let cppNamespace = "::mlir::gcu";
}
class GCU_I32EnumAttr<string mnemonic, GCU_I32Enum enumInfo> :
    EnumAttr<GCU_Dialect, enumInfo, mnemonic> {
  let assemblyFormat = "`<` $value `>`";
}

def GCU_AddressSpaceGlobal : I32EnumAttrCase<"Global", 1, "global">;
def GCU_AddressSpaceWorkgroup : I32EnumAttrCase<"Workgroup", 2, "workgroup">;
def GCU_AddressSpacePrivate : I32EnumAttrCase<"Private", 3, "private">;
def GCU_AddressSpaceLocal : I32EnumAttrCase<"Local", 4, "local">;
def GCU_AddressSpaceEnum : GCU_I32Enum<
  "AddressSpace", "GCU address space", [
    GCU_AddressSpaceGlobal,
    GCU_AddressSpaceWorkgroup,
    GCU_AddressSpacePrivate,
    GCU_AddressSpaceLocal
  ]>;

def GCU_AddressSpaceAttr :
  GCU_I32EnumAttr<"address_space", GCU_AddressSpaceEnum> {
}

def GCU_MemoryFenceEnum : GCU_I32Enum<
  "MFenceType", "GCU memory fence type", [
    I32EnumAttrCase<"Memory", 0, "memory">,
    I32EnumAttrCase<"Local", 1, "local">,
    I32EnumAttrCase<"Share", 2, "shared">,
    I32EnumAttrCase<"Device", 3, "device">
  ]>;

def GCU_MemoryFenceAttr :
  GCU_I32EnumAttr<"mfence_type", GCU_MemoryFenceEnum> {
}



//===----------------------------------------------------------------------===//
// GCU architecture attribute.
//===----------------------------------------------------------------------===//

def GCU_Architecture300 : I32EnumAttrCase<"GCU300", 1, "gcu300">;
def GCU_Architecture400 : I32EnumAttrCase<"GCU400", 2, "gcu400">;
def GCU_Architecture410 : I32EnumAttrCase<"GCU410", 3, "gcu410">;
def GCU_ArchitectureEnum : GCU_I32Enum<
  "Architecture", "GCU Architecture", [
    GCU_Architecture300,
    GCU_Architecture400,
    GCU_Architecture410,
  ]>;

def GCU_ArchAttr : GCU_I32EnumAttr<"gcu_architecture", GCU_ArchitectureEnum> {
}


//===----------------------------------------------------------------------===//
// GCU target attribute.
//===----------------------------------------------------------------------===//

def GCU_TargettAttr :
    GCU_Attr<"GCUTarget", "target"> {
  let description = [{
    GCU target attribute for controlling compilation of GCU targets. All
    parameters decay into default values if not present.

    Examples:

    1. Target with default values.
    ```
      gpu.module @mymodule [#gcu.target] attributes {...} {
        ...
      }
    ```

    2. Target with `gcu300` chip and fast math.
    ```
      gpu.module @mymodule [#gcu.target<arch = "gcu300", flags = {}>] {
        ...
      }
    ```
  }];
  let parameters = (ins
    DefaultValuedParameter<"int", "3", "Optimization level to apply.">:$O,
    StringRefParameter<"Target triple.", "\"amdgcn-amd-amdhsa\"">:$triple,
    StringRefParameter<"Target chip.", "\"gfx900\"">:$chip,
    StringRefParameter<"Target arch.", "\"gcu300\"">:$arch,
    StringRefParameter<"Target chip features.", "\"\"">:$features,
    StringRefParameter<"ABI version.", "\"1\"">:$abi,
    OptionalParameter<"DictionaryAttr", "Target specific flags.">:$flags,
    OptionalParameter<"ArrayAttr", "Files to link to the LLVM module.">:$link
  );
  let assemblyFormat = [{
    (`<` struct($O, $triple, $chip, $arch, $features, $abi, $flags, $link)^ `>`)?
  }];
  let builders = [
    AttrBuilder<(ins CArg<"int", "3">:$optLevel,
                     CArg<"StringRef", "\"amdgcn-amd-amdhsa\"">:$triple,
                     CArg<"StringRef", "\"gfx900\"">:$chip,
                     CArg<"StringRef", "\"gcu300\"">:$arch,
                     CArg<"StringRef", "\"\"">:$features,
                     CArg<"StringRef", "\"1\"">:$abiVersion,
                     CArg<"DictionaryAttr", "nullptr">:$targetFlags,
                     CArg<"ArrayAttr", "nullptr">:$linkFiles), [{
      return Base::get($_ctxt, optLevel, triple, chip, arch, features, abiVersion,
                       targetFlags, linkFiles);
    }]>
  ];
  let skipDefaultBuilders = 1;
  let genVerifyDecl = 1;
  let extraClassDeclaration = [{
    bool hasFlag(StringRef flag) const;
  }];
  let extraClassDefinition = [{
    bool $cppClass::hasFlag(StringRef flag) const {
      if (DictionaryAttr flags = getFlags())
        return flags.get(flag) != nullptr;
      return false;
    }
  }];
}

def GCU_ReduceOperationAttr : I64EnumAttr<
    "ReduceOperation", "",
    [
      I64EnumAttrCase<"SUM", 0, "sum">,
      I64EnumAttrCase<"MAXSI", 1, "maxsi">,
      I64EnumAttrCase<"MAXUI", 2, "maxui">,
      I64EnumAttrCase<"MAXF", 3, "maxf">,
      I64EnumAttrCase<"MINSI", 4, "minsi">,
      I64EnumAttrCase<"MINUI", 5, "minui">,
      I64EnumAttrCase<"MINF", 6, "minf">,
      I64EnumAttrCase<"MEAN", 7, "mean">,
      I64EnumAttrCase<"ARGMAXF", 8, "argmaxf">,
      I64EnumAttrCase<"ARGMINF", 9, "argminf">,
    ]> {
  let cppNamespace = "::mlir::gcu";
}

def GCU_VectorMovSftModeAttr : I64EnumAttr<
    "VectorMovSftMode", "",
    [
      I64EnumAttrCase<"SHFLB", 0, "shift_left_with_byte">,
      I64EnumAttrCase<"SHFRB", 1, "shift_right_with_byte">,
      I64EnumAttrCase<"SHFLQW", 2, "shift_left_with_qw">,
      I64EnumAttrCase<"SHFRQW", 3, "shift_right_with_qw">
    ]> {
  let cppNamespace = "::mlir::gcu";
}

def GCU_VectorShiftDirectionAttr : I64EnumAttr<
    "VectorShiftDirection", "the direction of vector shift",
    [
      I64EnumAttrCase<"RIGHT", 0, "right">,
      I64EnumAttrCase<"LEFT", 1, "left">
    ]> {
  let cppNamespace = "::mlir::gcu";
}

// InputPrecision
def GCU_InputPrecisionAttr : I32EnumAttr<
    "InputPrecision", "",
    [
      I32EnumAttrCase<"TF32", 0, "tf32">,
      I32EnumAttrCase<"TF32x3", 1, "tf32x3">,
      I32EnumAttrCase<"IEEE", 2, "ieee">
    ]>{
  let cppNamespace = "::mlir::gcu";
}

// atomic
def GCU_AtomicRMWAttr : I32EnumAttr<
    "RMWOp", "",
    [
        I32EnumAttrCase<"AND", 1, "and">,
        I32EnumAttrCase<"OR", 2, "or">,
        I32EnumAttrCase<"XOR", 3, "xor">,
        I32EnumAttrCase<"ADD", 4, "add">,
        I32EnumAttrCase<"MAX", 5, "max">,
        I32EnumAttrCase<"MIN", 6, "min">,
        I32EnumAttrCase<"UMAX", 7, "umax">,
        I32EnumAttrCase<"UMIN", 8, "umin">,
        I32EnumAttrCase<"XCHG", 9, "exch">
    ]> {
    let cppNamespace = "::mlir::gcu";
}

def GCU_MemSemanticAttr : I32EnumAttr<
    "MemSemantic", "",
    [
      I32EnumAttrCase<"RELAXED", 1, "relaxed">,
      I32EnumAttrCase<"ACQUIRE", 2, "acquire">,
      I32EnumAttrCase<"RELEASE", 3, "release">,
      I32EnumAttrCase<"ACQUIRE_RELEASE", 4, "acq_rel">,
    ]> {
    let cppNamespace = "::mlir::gcu";
}

def GCU_MemSyncScopeAttr : I32EnumAttr<
    "MemSyncScope", "",
    [
      I32EnumAttrCase<"GCU", 1, "gcu">,
      I32EnumAttrCase<"CTA", 2, "cta">,
      I32EnumAttrCase<"SYSTEM", 3, "sys">,
    ]> {
    let cppNamespace = "::mlir::gcu";
}

def GCU_ESLAtomicOpTypeAttr : I32EnumAttr<
    "ESLAtomicOpType", "",
    [
      I32EnumAttrCase<"NON_ATOMIC_OPERATION", 0, "non">,
      I32EnumAttrCase<"ATOMIC_VECTOR_STORE_ADD", 1, "vec_add">,
      I32EnumAttrCase<"ATOMIC_VECTOR_STORE_MAXIMUM", 2, "vec_max">,
      I32EnumAttrCase<"ATOMIC_SCALAR_COMPARE_AND_SWAP", 3, "cas">,
      I32EnumAttrCase<"ATOMIC_SCALAR_SWAP", 4, "swap">,
      I32EnumAttrCase<"ATOMIC_SCALAR_STORE_ADD", 5, "store_add">,
      I32EnumAttrCase<"ATOMIC_SCALAR_LOAD_ADD", 6, "load_add">,
      I32EnumAttrCase<"ATOMIC_SCALAR_STORE_EXCLUSIVE_OR", 7, "store_xor">,
      I32EnumAttrCase<"ATOMIC_SCALAR_LOAD_EXCLUSIVE_OR", 8, "load_xor">,
      I32EnumAttrCase<"ATOMIC_SCALAR_STORE_BIT_OR", 9, "store_or">,
      I32EnumAttrCase<"ATOMIC_SCALAR_LOAD_BIT_OR", 10, "load_or">,
      I32EnumAttrCase<"ATOMIC_SCALAR_STORE_MAXIMUM", 11, "store_max">,
      I32EnumAttrCase<"ATOMIC_SCALAR_LOAD_MAXIMUM", 12, "load_max">,
      I32EnumAttrCase<"ATOMIC_SCALAR_STORE_MINIMUM", 13, "store_min">,
      I32EnumAttrCase<"ATOMIC_SCALAR_LOAD_MINIMUM", 14, "load_min">,
      I32EnumAttrCase<"ATOMIC_SCALAR_STORE_INCREMENT", 15, "store_inc">,
      I32EnumAttrCase<"ATOMIC_SCALAR_LOAD_INCREMENT", 16, "load_inc">,
      I32EnumAttrCase<"ATOMIC_SCALAR_STORE_DECREMENT", 17, "store_dec">,
      I32EnumAttrCase<"ATOMIC_SCALAR_LOAD_DECREMENT", 18, "load_dec">,
      I32EnumAttrCase<"ATOMIC_SCALAR_STORE_BIT_AND", 19, "store_and">,
      I32EnumAttrCase<"ATOMIC_SCALAR_LOAD_BIT_AND", 20, "load_and">,
    ]> {
    let cppNamespace = "::mlir::gcu";
}

//===----------------------------------------------------------------------===//
// GCU300 MatMul epilogue.
//
// A GCU300 `gcu.matmul` may carry an ORDERED epilogue that the convgen
// operator generator folds into the SAME device kernel (one instruction
// stream, no extra kernel launch, no round-trip through memory):
//
//   Y = elemws1...( Activation( elemws0...( A*B [+ legacy bias] ) ) )
//
// Each entry of the ordered list is one of
//   * an elementwise Add/Mul with a shape mode
//       Element -> operand has exactly the output shape
//       Channel -> operand has exactly N elements (output's last dim)
//       Tensor  -> operand is a single element read at run time
//       Cube    -> compile-time scalar, carried in `scalar`, NO operand
//   * the single Activation, which must use mode `None`.
//
// `scalar` is meaningful for `Cube` and for the parameterised activations
// LeakyRelu / PRelu (FP32 alpha).
//===----------------------------------------------------------------------===//

def GCU_MatmulEpilogueCode : I32EnumAttr<
    "MatmulEpilogueCode",
    "opcode of one entry in a GCU300 MatMul epilogue",
    [
      I32EnumAttrCase<"Add", 0, "add">,
      I32EnumAttrCase<"Mul", 1, "mul">,
      I32EnumAttrCase<"Relu", 2, "relu">,
      I32EnumAttrCase<"Relu6", 3, "relu6">,
      I32EnumAttrCase<"LeakyRelu", 4, "leaky_relu">,
      I32EnumAttrCase<"PRelu", 5, "prelu">,
      I32EnumAttrCase<"Softplus", 6, "softplus">,
      I32EnumAttrCase<"Sigmoid", 7, "sigmoid">,
      I32EnumAttrCase<"Gelu", 8, "gelu">,
      I32EnumAttrCase<"Tanh", 9, "tanh">,
      I32EnumAttrCase<"Swish", 10, "swish">,
      I32EnumAttrCase<"Exp", 11, "exp">,
      I32EnumAttrCase<"Lnx", 12, "lnx">,
      I32EnumAttrCase<"Rec", 13, "rec">,
      I32EnumAttrCase<"Rsqrt", 14, "rsqrt">,
      I32EnumAttrCase<"Sinx", 15, "sinx">
    ]> {
  let cppNamespace = "::mlir::gcu";
}

def GCU_MatmulEpilogueMode : I32EnumAttr<
    "MatmulEpilogueMode",
    "shape mode of one entry in a GCU300 MatMul epilogue",
    [
      I32EnumAttrCase<"None", 0, "none">,
      I32EnumAttrCase<"Element", 1, "element">,
      I32EnumAttrCase<"Channel", 2, "channel">,
      I32EnumAttrCase<"Tensor", 3, "tensor">,
      I32EnumAttrCase<"Cube", 4, "cube">
    ]> {
  let cppNamespace = "::mlir::gcu";
}

def GCU_MatmulEpilogueAttr : GCU_Attr<"MatmulEpilogue", "matmul_epilogue"> {
  let summary = "One ordered entry of a GCU300 MatMul epilogue";
  let description = [{
    `code`  : Add / Mul / an Activation.
    `mode`  : how the operand shape is derived (None for an Activation).
    `scalar`: FP32 value for Cube; FP32 alpha for LeakyRelu / PRelu.

    Dynamic operands are NOT addressed here: they are consumed in order from
    `gcu.matmul`'s `epilogueOperands`, one per entry whose mode is Element,
    Channel or Tensor (see `epilogueOperandSegments`).
  }];
  let parameters = (ins
    EnumParameter<GCU_MatmulEpilogueCode>:$code,
    EnumParameter<GCU_MatmulEpilogueMode>:$mode,
    OptionalParameter<"::mlir::FloatAttr">:$scalar
  );
  // Hand-written parser/printer (implemented in Dialect.cpp) instead of
  // `struct(params)`: the generated parse() leaves its `FailureOr` locals for
  // the required enum parameters looking uninitialised to GCC, which trips
  // -Werror=maybe-uninitialized on the generated file.  The textual form is
  // unchanged: <code = add, mode = element[, scalar = 5.0e-01 : f32]>.
  let hasCustomAssemblyFormat = 1;
}

#endif // GCU_ATTR_DEFS
