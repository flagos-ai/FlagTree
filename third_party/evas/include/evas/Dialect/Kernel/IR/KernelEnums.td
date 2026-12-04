// Copyright 2025-     FlagOS Contributors
// SPDX-License-Identifier: MIT
//===- KernelEnums.td - Kernel hardware enum definitions ------*- tablegen -*-===//
//
// Kernel-owned hardware modes that are carried by kernel ops. Keep their
// spellings and numeric encodings stable because they cross the Kernel-to-VISA
// lowering boundary and may be serialized in Kernel IR.
//
//===----------------------------------------------------------------------===//

#ifndef EVAS_DIALECT_KERNEL_IR_KERNELENUMS
#define EVAS_DIALECT_KERNEL_IR_KERNELENUMS

include "mlir/IR/EnumAttr.td"

def Kernel_EvaMindReduceModeAttr : I64EnumAttr<
    "EvaMindReduceMode", "",
    [
      I64EnumAttrCase<"NO_REDUCE",  0>,
      I64EnumAttrCase<"REDUCE_ACC", 1>,
      I64EnumAttrCase<"REDUCE_MAX", 2>,
      I64EnumAttrCase<"REDUCE_MIN", 3>,
    ]> {
  let cppNamespace = "::mlir::kernel";
}

def Kernel_EvaMindMEDequantModeAttr : I64EnumAttr<
    "EvaMindMEDequantMode", "",
    [
      I64EnumAttrCase<"DEQUANT_DISABLE",              0>,
      I64EnumAttrCase<"DEQUANT_SCALAR",               1>,
      I64EnumAttrCase<"DEQUANT_VECTOR_DIMH",          2>,
      I64EnumAttrCase<"DEQUANT_VECTOR_DIMW",          3>,
      I64EnumAttrCase<"DEQUANT_SCALAR_PREACC",        5>,
      I64EnumAttrCase<"DEQUANT_VECTOR_DIMH_PREACC",   6>,
      I64EnumAttrCase<"DEQUANT_VECTOR_DIMW_PREACC",   7>,
    ]> {
  let cppNamespace = "::mlir::kernel";
}

def Kernel_CoordinateTransformationModeAttr : I64EnumAttr<
    "CoordinateTransformationMode", "",
    [
      I64EnumAttrCase<"asymmetric", 0>,
    ]> {
  let cppNamespace = "::mlir::kernel";
}

def Kernel_RoundingMethodAttr : I64EnumAttr<
    "RoundingMethod", "",
    [
      I64EnumAttrCase<"floor", 0>,
    ]> {
  let cppNamespace = "::mlir::kernel";
}

def Kernel_Resize2DMethodAttr : I64EnumAttr<
    "Resize2DMethod", "",
    [
      I64EnumAttrCase<"nearest_neighbor", 0>,
    ]> {
  let cppNamespace = "::mlir::kernel";
}

// These modes are kept numerically aligned with their VISA counterparts.
// Some Kernel-to-VISA lowerings forward the underlying IntegerAttr unchanged.
def Kernel_EvaMindStorageUnitAttr : I64EnumAttr<
    "EvaMindStorageUnitMode", "",
    [
      I64EnumAttrCase<"BIT", 0>,
      I64EnumAttrCase<"BYTE", 1>,
    ]> {
  let cppNamespace = "::mlir::kernel";
}

def Kernel_GeluApproxAlgoAttr : I64EnumAttr<
    "GeluApproxAlgo", "",
    [
      I64EnumAttrCase<"NONE", 0>,
      I64EnumAttrCase<"TANH", 1>,
      I64EnumAttrCase<"QUICK", 2>,
    ]> {
  let cppNamespace = "::mlir::kernel";
}

// Kernel-owned wrapper in FlagTree for the i64 precision_config attribute.
// Keeping the wrapper in the kernel C++ namespace avoids duplicate declarations
// against EvoFC LLVM builds that define an equivalent enum in Linalg.
def Kernel_EvaMindPrecisionConfigAttr : I64EnumAttr<
    "EvaMindPrecisionConfig", "",
    [
      I64EnumAttrCase<"LOW", 0>,
      I64EnumAttrCase<"DEFAULT", 1>,
      I64EnumAttrCase<"HIGH", 2>,
      I64EnumAttrCase<"HIGHEST", 3>,
    ]> {
  let cppNamespace = "::mlir::kernel";
}

def Kernel_EvaMindCastRndModeAttr : I64EnumAttr<
    "EvaMindCastRndMode", "",
    [
      I64EnumAttrCase<"RNE", 0>,
      I64EnumAttrCase<"RTZ", 1>,
      I64EnumAttrCase<"RDN", 2>,
      I64EnumAttrCase<"RUP", 3>,
      I64EnumAttrCase<"RMM", 4>,
    ]> {
  let cppNamespace = "::mlir::kernel";
}

def Kernel_EvaMindRandAlgoAttr : I64EnumAttr<
    "EvaMindRandAlgo", "",
    [
      I64EnumAttrCase<"MG_xorwow", 0>,
      I64EnumAttrCase<"MG_philox", 1>,
    ]> {
  let cppNamespace = "::mlir::kernel";
}

def Kernel_EvaMindInterpolateAlgoAttr : I64EnumAttr<
    "EvaMindInterpolateAlgo", "",
    [
      I64EnumAttrCase<"NEAREST", 0>,
      I64EnumAttrCase<"LINEAR", 1>,
      I64EnumAttrCase<"BILINEAR", 2>,
      I64EnumAttrCase<"BICUBIC", 3>,
      I64EnumAttrCase<"TRILINEAR", 4>,
      I64EnumAttrCase<"AREA", 5>,
      I64EnumAttrCase<"NEAREST_EXACT", 6>,
      I64EnumAttrCase<"ANTIALIAS_BILINEAR", 7>,
      I64EnumAttrCase<"ANTIALIAS_BICUBIC", 8>,
    ]> {
  let cppNamespace = "::mlir::kernel";
}

#endif // EVAS_DIALECT_KERNEL_IR_KERNELENUMS
