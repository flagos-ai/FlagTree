// Copyright 2025-     FlagOS Contributors
// SPDX-License-Identifier: MIT
// RUN: triton-opt --ev-prepare-sdk-input -split-input-file %s | FileCheck %s

// A masked strided load and store retain their active length and row pitch.
// CHECK-LABEL: func.func @masked_strided
// CHECK: memref.reinterpret_cast {{.*}} sizes: [128, 1], strides: [%arg1, 1]
// CHECK: memref.subview {{.*}}[0, 0] [%arg2, 1] [1, 1]
// CHECK: memref.copy {{.*}} : memref<?x1xf32, strided<[?, 1]{{.*}}> to memref<?x1xf32, strided<[1, 1]>>
// CHECK: tensor.expand_shape {{.*}} into tensor<128x1xf32>
// CHECK: tensor.extract_slice {{.*}}[0, 0] [%arg2, 1] [1, 1]
// CHECK: bufferization.materialize_in_destination {{.*}} : (tensor<?x1xf32>, memref<?x1xf32, strided<[?, 1]{{.*}}>) -> ()
module {
  func.func @masked_strided(%base: memref<*xf32>, %stride: index, %active: index, %values: tensor<128xf32>) {
    %view = memref.reinterpret_cast %base to offset: [0], sizes: [128], strides: [%stride] : memref<*xf32> to memref<128xf32, strided<[?]>>
    %tile = memref.alloc() : memref<128xf32>
    %source = memref.subview %view[0] [%active] [1] : memref<128xf32, strided<[?]>> to memref<?xf32, strided<[?]>>
    %target = memref.subview %tile[0] [%active] [1] : memref<128xf32> to memref<?xf32, strided<[1]>>
    memref.copy %source, %target : memref<?xf32, strided<[?]>> to memref<?xf32, strided<[1]>>
    %slice = tensor.extract_slice %values[0] [%active] [1] : tensor<128xf32> to tensor<?xf32>
    bufferization.materialize_in_destination %slice in writable %source : (tensor<?xf32>, memref<?xf32, strided<[?]>>) -> ()
    return
  }
}

// -----

// The chosen float is reconstructed from its bits, preserving NaNs and -0.
// CHECK-LABEL: func.func @select_bits
// CHECK: arith.extui {{.*}} : i1 to i32
// CHECK: arith.subi
// CHECK: arith.xori
// CHECK: arith.bitcast {{.*}} : f32 to i32
// CHECK: arith.bitcast {{.*}} : f32 to i32
// CHECK: arith.andi
// CHECK: arith.andi
// CHECK: arith.ori
// CHECK: arith.bitcast {{.*}} : i32 to f32
// CHECK-NOT: arith.select
module {
  func.func @select_bits(%mask: tensor<4xi1>, %yes: tensor<4xf32>, %no: tensor<4xf32>) -> tensor<4xf32> {
    %init = tensor.empty() : tensor<4xf32>
    %result = "kernel.where"(%mask, %yes, %no, %init) <{operandSegmentSizes = array<i32: 3, 1>}> ({
    ^bb0(%m: i1, %y: f32, %n: f32, %out: f32):
      %chosen = arith.select %m, %y, %n : f32
      linalg.yield %chosen : f32
    }) : (tensor<4xi1>, tensor<4xf32>, tensor<4xf32>, tensor<4xf32>) -> tensor<4xf32>
    return %result : tensor<4xf32>
  }
}

// -----

// Neither branch returns a tensor/MM buffer after SDK bufferization.
// CHECK-LABEL: func.func @tensor_branch
// CHECK: %[[DEST:.*]] = memref.alloc() : memref<4xf32>
// CHECK: scf.if %arg0 {
// CHECK: bufferization.materialize_in_destination %arg1 in writable %[[DEST]]
// CHECK: } else {
// CHECK: bufferization.materialize_in_destination %arg2 in writable %[[DEST]]
// CHECK: bufferization.to_tensor %[[DEST]] restrict writable
module {
  func.func @tensor_branch(%condition: i1, %yes: tensor<4xf32>, %no: tensor<4xf32>) -> tensor<4xf32> {
    %result = scf.if %condition -> tensor<4xf32> {
      scf.yield %yes : tensor<4xf32>
    } else {
      scf.yield %no : tensor<4xf32>
    }
    return %result : tensor<4xf32>
  }
}

// -----

// Ordinary contiguous copies retain their existing representation.
// CHECK-LABEL: func.func @contiguous
// CHECK-NEXT: memref.copy %arg0, %arg1 : memref<8xf32> to memref<8xf32>
// CHECK-NEXT: return
module {
  func.func @contiguous(%source: memref<8xf32>, %target: memref<8xf32>) {
    memref.copy %source, %target : memref<8xf32> to memref<8xf32>
    return
  }
}

// -----

// Boolean arithmetic uses the same byte representation as comparison masks.
// CHECK-LABEL: func.func @boolean_and
// CHECK: builtin.unrealized_conversion_cast %arg0 : tensor<4xi1> to tensor<4xi8>
// CHECK: builtin.unrealized_conversion_cast %arg1 : tensor<4xi1> to tensor<4xi8>
// CHECK: "kernel.bitwise_and"
// CHECK: ^bb0({{.*}}: i8, {{.*}}: i8, {{.*}}: i8):
// CHECK: arith.andi {{.*}} : i8
// CHECK: linalg.yield {{.*}} : i8
// CHECK: builtin.unrealized_conversion_cast {{.*}} : tensor<4xi8> to tensor<4xi1>
module {
  func.func @boolean_and(%left: tensor<4xi1>, %right: tensor<4xi1>) -> tensor<4xi1> {
    %init = tensor.empty() : tensor<4xi1>
    %r = "kernel.bitwise_and"(%left, %right, %init) <{operandSegmentSizes = array<i32: 2, 1>}> ({
    ^bb0(%a: i1, %b: i1, %out: i1):
      %v = arith.andi %a, %b : i1
      linalg.yield %v : i1
    }) : (tensor<4xi1>, tensor<4xi1>, tensor<4xi1>) -> tensor<4xi1>
    return %r : tensor<4xi1>
  }
}

// -----

// Unsigned value bits cross signless arith operations and retain their type.
// CHECK-LABEL: func.func @unsigned_select
// CHECK: builtin.unrealized_conversion_cast {{.*}} : ui32 to i32
// CHECK: builtin.unrealized_conversion_cast {{.*}} : ui32 to i32
// CHECK: arith.andi {{.*}} : i32
// CHECK: arith.ori {{.*}} : i32
// CHECK: builtin.unrealized_conversion_cast {{.*}} : i32 to ui32
// CHECK: linalg.yield {{.*}} : ui32
module {
  func.func @unsigned_select(%mask: tensor<4xi1>, %yes: tensor<4xui32>, %no: tensor<4xui32>) -> tensor<4xui32> {
    %init = tensor.empty() : tensor<4xui32>
    %r = "kernel.where"(%mask, %yes, %no, %init) <{operandSegmentSizes = array<i32: 3, 1>}> ({
    ^bb0(%m: i1, %a: ui32, %b: ui32, %out: ui32):
      %v = arith.select %m, %a, %b : ui32
      linalg.yield %v : ui32
    }) : (tensor<4xi1>, tensor<4xui32>, tensor<4xui32>, tensor<4xui32>) -> tensor<4xui32>
    return %r : tensor<4xui32>
  }
}

// -----

// Mixed tensor and scalar scf.if results materialize the static tensor outside
// the branch while keeping the scalar yielded directly by scf.if.
// CHECK-LABEL: func.func @mixed_tensor_and_scalar_branch
// CHECK: %[[DEST:.*]] = memref.alloc() : memref<4xf32>
// CHECK: %[[SCALAR:.*]] = scf.if %arg0 -> (i32) {
// CHECK: bufferization.materialize_in_destination %arg1 in writable %[[DEST]]
// CHECK: scf.yield %arg3 : i32
// CHECK: } else {
// CHECK: bufferization.materialize_in_destination %arg2 in writable %[[DEST]]
// CHECK: scf.yield %arg4 : i32
// CHECK: %[[TENSOR:.*]] = bufferization.to_tensor %[[DEST]] restrict writable
// CHECK: return %[[TENSOR]], %[[SCALAR]] : tensor<4xf32>, i32
module {
  func.func @mixed_tensor_and_scalar_branch(%cond: i1, %yes: tensor<4xf32>, %no: tensor<4xf32>, %a: i32, %b: i32) -> (tensor<4xf32>, i32) {
    %t, %s = scf.if %cond -> (tensor<4xf32>, i32) {
      scf.yield %yes, %a : tensor<4xf32>, i32
    } else {
      scf.yield %no, %b : tensor<4xf32>, i32
    }
    return %t, %s : tensor<4xf32>, i32
  }
}

// -----

// Multiple interleaved scalar and static tensor results preserve exact ordering.
// CHECK-LABEL: func.func @mixed_interleaved_results
// CHECK: %[[D0:.*]] = memref.alloc() : memref<4xf32>
// CHECK: %[[D1:.*]] = memref.alloc() : memref<2x4xi32>
// CHECK: %[[SCALARS:.*]]:2 = scf.if %arg0 -> (i32, f32) {
// CHECK: bufferization.materialize_in_destination %arg3 in writable %[[D0]]
// CHECK: bufferization.materialize_in_destination %arg7 in writable %[[D1]]
// CHECK: scf.yield %arg1, %arg5 : i32, f32
// CHECK: } else {
// CHECK: bufferization.materialize_in_destination %arg4 in writable %[[D0]]
// CHECK: bufferization.materialize_in_destination %arg8 in writable %[[D1]]
// CHECK: scf.yield %arg2, %arg6 : i32, f32
// CHECK: %[[T0:.*]] = bufferization.to_tensor %[[D0]] restrict writable
// CHECK: %[[T1:.*]] = bufferization.to_tensor %[[D1]] restrict writable
// CHECK: return %[[SCALARS]]#0, %[[T0]], %[[SCALARS]]#1, %[[T1]] : i32, tensor<4xf32>, f32, tensor<2x4xi32>
module {
  func.func @mixed_interleaved_results(%cond: i1, %i0: i32, %i1: i32, %t0a: tensor<4xf32>, %t0b: tensor<4xf32>, %f0: f32, %f1: f32, %t1a: tensor<2x4xi32>, %t1b: tensor<2x4xi32>) -> (i32, tensor<4xf32>, f32, tensor<2x4xi32>) {
    %ri, %rt0, %rf, %rt1 = scf.if %cond -> (i32, tensor<4xf32>, f32, tensor<2x4xi32>) {
      scf.yield %i0, %t0a, %f0, %t1a : i32, tensor<4xf32>, f32, tensor<2x4xi32>
    } else {
      scf.yield %i1, %t0b, %f1, %t1b : i32, tensor<4xf32>, f32, tensor<2x4xi32>
    }
    return %ri, %rt0, %rf, %rt1 : i32, tensor<4xf32>, f32, tensor<2x4xi32>
  }
}

// -----

// 64-bit integer kernel.where ops are bridged through i8/i32 at the SDK
// boundary so ev-rewrite-data-type never leaves a mismatched arith.select
// inside the kernel.where region.
// CHECK-LABEL: func.func @select_i64_bridge
// CHECK: %[[COND:.*]] = builtin.unrealized_conversion_cast %arg0 : tensor<4xi1> to tensor<4xi8>
// CHECK: %[[YES:.*]] = builtin.unrealized_conversion_cast %arg1 : tensor<4xi64> to tensor<4xi32>
// CHECK: %[[NO:.*]] = builtin.unrealized_conversion_cast %arg2 : tensor<4xi64> to tensor<4xi32>
// CHECK: %[[W:.*]] = "kernel.where"(%[[COND]], %[[YES]], %[[NO]],
// CHECK: ^bb0({{.*}}: i8, {{.*}}: i32, {{.*}}: i32, {{.*}}: i32):
// CHECK: arith.cmpi ne,
// CHECK-NOT: arith.select
// CHECK: linalg.yield {{.*}} : i32
// CHECK: -> tensor<4xi32>
// CHECK: %[[OUT:.*]] = builtin.unrealized_conversion_cast %[[W]] : tensor<4xi32> to tensor<4xi64>
// CHECK: return %[[OUT]] : tensor<4xi64>
module {
  func.func @select_i64_bridge(%mask: tensor<4xi1>, %yes: tensor<4xi64>, %no: tensor<4xi64>) -> tensor<4xi64> {
    %init = bufferization.alloc_tensor() : tensor<4xi64>
    %r = "kernel.where"(%mask, %yes, %no, %init) <{operandSegmentSizes = array<i32: 3, 1>}> ({
    ^bb0(%m: i1, %a: i64, %b: i64, %out: i64):
      %v = arith.select %m, %a, %b : i64
      linalg.yield %v : i64
    }) : (tensor<4xi1>, tensor<4xi64>, tensor<4xi64>, tensor<4xi64>) -> tensor<4xi64>
    return %r : tensor<4xi64>
  }
}

// -----

// 64-bit integer kernel.where with an i8 condition (from tl.where on i64) is
// also bridged through i32 so ev-rewrite-data-type leaves its region valid.
// CHECK-LABEL: func.func @select_i64_i8_cond_bridge
// CHECK: %[[YES:.*]] = builtin.unrealized_conversion_cast %arg1 : tensor<4xi64> to tensor<4xi32>
// CHECK: %[[NO:.*]] = builtin.unrealized_conversion_cast %arg2 : tensor<4xi64> to tensor<4xi32>
// CHECK: %[[W:.*]] = "kernel.where"(%arg0, %[[YES]], %[[NO]],
// CHECK-NOT: arith.select
// CHECK: -> tensor<4xi32>
// CHECK: %[[OUT:.*]] = builtin.unrealized_conversion_cast %[[W]] : tensor<4xi32> to tensor<4xi64>
// CHECK: return %[[OUT]] : tensor<4xi64>
module {
  func.func @select_i64_i8_cond_bridge(%mask: tensor<4xi8>, %yes: tensor<4xi64>, %no: tensor<4xi64>) -> tensor<4xi64> {
    %init = bufferization.alloc_tensor() : tensor<4xi64>
    %r = "kernel.where"(%mask, %yes, %no, %init) <{operandSegmentSizes = array<i32: 3, 1>}> ({
    ^bb0(%m: i8, %a: i64, %b: i64, %out: i64):
      %c0 = arith.constant 0 : i8
      %b0 = arith.cmpi ne, %m, %c0 : i8
      %v = arith.select %b0, %a, %b : i64
      linalg.yield %v : i64
    }) : (tensor<4xi8>, tensor<4xi64>, tensor<4xi64>, tensor<4xi64>) -> tensor<4xi64>
    return %r : tensor<4xi64>
  }
}

// -----

// Wide float kernel.where with an i1 condition widens the condition to i8 so
// ev-rewrite-data-type does not mismatch arith.select's condition type.
// CHECK-LABEL: func.func @select_f64_i1_cond
// CHECK: %[[COND:.*]] = builtin.unrealized_conversion_cast %arg0 : tensor<4xi1> to tensor<4xi8>
// CHECK: "kernel.where"(%[[COND]], %arg1, %arg2,
// CHECK: ^bb0({{.*}}: i8, {{.*}}: f64, {{.*}}: f64, {{.*}}: f64):
// CHECK: %[[B:.*]] = arith.cmpi ne,
// CHECK: arith.select %[[B]], {{.*}} : f64
// CHECK: -> tensor<4xf64>
module {
  func.func @select_f64_i1_cond(%mask: tensor<4xi1>, %yes: tensor<4xf64>, %no: tensor<4xf64>) -> tensor<4xf64> {
    %init = bufferization.alloc_tensor() : tensor<4xf64>
    %r = "kernel.where"(%mask, %yes, %no, %init) <{operandSegmentSizes = array<i32: 3, 1>}> ({
    ^bb0(%m: i1, %a: f64, %b: f64, %out: f64):
      %v = arith.select %m, %a, %b : f64
      linalg.yield %v : f64
    }) : (tensor<4xi1>, tensor<4xf64>, tensor<4xf64>, tensor<4xf64>) -> tensor<4xf64>
    return %r : tensor<4xf64>
  }
}

// -----

// 64-bit integer kernel elementwise ops and kernel.range are bridged through
// i32 at the SDK boundary so ev-rewrite-data-type leaves their regions valid.
// CHECK-LABEL: func.func @wide_integer_kernel_ops
// CHECK: "kernel.bitwise_and"({{.*}}) <{operandSegmentSizes = array<i32: 2, 1>}> ({
// CHECK: ^bb0({{.*}}: i32, {{.*}}: i32, {{.*}}: i32):
// CHECK: -> tensor<4xi32>
// CHECK: "kernel.shift_left"({{.*}}) <{operandSegmentSizes = array<i32: 2, 1>}> ({
// CHECK: -> tensor<4xi32>
// CHECK: "kernel.truncdiv"({{.*}}) <{operandSegmentSizes = array<i32: 2, 1>}> ({
// CHECK: -> tensor<4xi32>
// CHECK: "kernel.mod"({{.*}}) <{operandSegmentSizes = array<i32: 2, 1>}> ({
// CHECK: -> tensor<4xi32>
// CHECK: "kernel.range"({{.*}}) <{operandSegmentSizes = array<i32: 2, 1>}> ({
// CHECK: -> tensor<4xi32>
module {
  func.func @wide_integer_kernel_ops(%a: tensor<4xi64>, %b: tensor<4xi64>, %start: i64, %step: i64) -> (tensor<4xi64>, tensor<4xi64>) {
    %i0 = bufferization.alloc_tensor() : tensor<4xi64>
    %and = "kernel.bitwise_and"(%a, %b, %i0) <{operandSegmentSizes = array<i32: 2, 1>}> ({
    ^bb0(%x: i64, %y: i64, %out: i64):
      %v = arith.andi %x, %y : i64
      linalg.yield %v : i64
    }) : (tensor<4xi64>, tensor<4xi64>, tensor<4xi64>) -> tensor<4xi64>
    %i1 = bufferization.alloc_tensor() : tensor<4xi64>
    %shl = "kernel.shift_left"(%and, %b, %i1) <{operandSegmentSizes = array<i32: 2, 1>}> ({
    ^bb0(%x: i64, %y: i64, %out: i64):
      %v = arith.shli %x, %y : i64
      linalg.yield %v : i64
    }) : (tensor<4xi64>, tensor<4xi64>, tensor<4xi64>) -> tensor<4xi64>
    %i2 = bufferization.alloc_tensor() : tensor<4xi64>
    %div = "kernel.truncdiv"(%shl, %b, %i2) <{operandSegmentSizes = array<i32: 2, 1>}> ({
    ^bb0(%x: i64, %y: i64, %out: i64):
      %v = arith.divsi %x, %y : i64
      linalg.yield %v : i64
    }) : (tensor<4xi64>, tensor<4xi64>, tensor<4xi64>) -> tensor<4xi64>
    %i3 = bufferization.alloc_tensor() : tensor<4xi64>
    %mod = "kernel.mod"(%div, %b, %i3) <{operandSegmentSizes = array<i32: 2, 1>}> ({
    ^bb0(%x: i64, %y: i64, %out: i64):
      %v = arith.remsi %x, %y : i64
      linalg.yield %v : i64
    }) : (tensor<4xi64>, tensor<4xi64>, tensor<4xi64>) -> tensor<4xi64>
    %i4 = bufferization.alloc_tensor() : tensor<4xi64>
    %rng = "kernel.range"(%start, %step, %i4) <{operandSegmentSizes = array<i32: 2, 1>}> ({
    ^bb0(%s: i64, %st: i64, %out: i64):
      %idx = linalg.index 0 : index
      %idx64 = arith.index_cast %idx : index to i64
      %mul = arith.muli %idx64, %st : i64
      %add = arith.addi %s, %mul : i64
      linalg.yield %add : i64
    }) : (i64, i64, tensor<4xi64>) -> tensor<4xi64>
    return %mod, %rng : tensor<4xi64>, tensor<4xi64>
  }
}

// -----

// Static tensor loop-carried values in scf.while are staged in a memref.alloc
// outside the loop so scf.condition carries only scalar operands.
// CHECK-LABEL: func.func @while_tensor_accumulator
// CHECK: %[[BUF:.*]] = memref.alloc() : memref<1xf32>
// CHECK: bufferization.materialize_in_destination %arg0 in writable %[[BUF]]
// CHECK: scf.while (%[[I:.*]] = %arg1) : (i32) -> i32
// CHECK: scf.condition({{.*}}) %[[I]] : i32
// CHECK: bufferization.to_tensor %[[BUF]] restrict : memref<1xf32> to tensor<1xf32>
// CHECK: bufferization.materialize_in_destination {{.*}} in writable %[[BUF]]
// CHECK: scf.yield {{.*}} : i32
// CHECK: %[[OUT:.*]] = bufferization.to_tensor %[[BUF]] restrict writable : memref<1xf32> to tensor<1xf32>
// CHECK: return %[[OUT]] : tensor<1xf32>
module {
  func.func @while_tensor_accumulator(%init: tensor<1xf32>, %start: i32, %limit: i32, %delta: tensor<1xf32>) -> tensor<1xf32> {
    %c1 = arith.constant 1 : i32
    %res:2 = scf.while (%acc = %init, %i = %start) : (tensor<1xf32>, i32) -> (tensor<1xf32>, i32) {
      %cond = arith.cmpi slt, %i, %limit : i32
      scf.condition(%cond) %acc, %i : tensor<1xf32>, i32
    } do {
    ^bb0(%acc: tensor<1xf32>, %i: i32):
      %empty = bufferization.alloc_tensor() : tensor<1xf32>
      %next = linalg.add ins(%acc, %delta : tensor<1xf32>, tensor<1xf32>) outs(%empty : tensor<1xf32>) -> tensor<1xf32>
      %next_i = arith.addi %i, %c1 : i32
      scf.yield %next, %next_i : tensor<1xf32>, i32
    }
    return %res#0 : tensor<1xf32>
  }
}
