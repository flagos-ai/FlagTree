// SPDX-License-Identifier: MIT
// RUN: triton-opt %s -ascend-legalize-strided-dot-stores | FileCheck %s

// CHECK-LABEL: func.func @unit(
// CHECK-NOT: memref.alloc
// CHECK: bufferization.materialize_in_destination
// CHECK-NOT: hivm.hir.store
// CHECK: return
func.func @unit(%a: tensor<16x64xi8>, %b: tensor<64x32xi8>, %init: tensor<16x32xi32>, %dst: memref<16x32xi32, strided<[64, 1]>>) {
  %dot = linalg.matmul ins(%a, %b : tensor<16x64xi8>, tensor<64x32xi8>) outs(%init : tensor<16x32xi32>) -> tensor<16x32xi32>
  bufferization.materialize_in_destination %dot in writable %dst : (tensor<16x32xi32>, memref<16x32xi32, strided<[64, 1]>>) -> ()
  return
}

// CHECK-LABEL: func.func @strided(
// CHECK: scope.scope
// CHECK: hivm.hir.store
// CHECK: #hivm.tcore_type<VECTOR>
// CHECK: return
func.func @strided(%a: tensor<16x64xi8>, %b: tensor<64x32xi8>, %init: tensor<16x32xi32>, %dst: memref<16x32xi32, strided<[64, 2]>>) {
  %dot = linalg.matmul ins(%a, %b : tensor<16x64xi8>, tensor<64x32xi8>) outs(%init : tensor<16x32xi32>) -> tensor<16x32xi32>
  bufferization.materialize_in_destination %dot in writable %dst : (tensor<16x32xi32>, memref<16x32xi32, strided<[64, 2]>>) -> ()
  return
}

// CHECK-LABEL: func.func @dynamic(
// CHECK: arith.cmpi eq
// CHECK: scf.if
// CHECK: memref.reinterpret_cast {{.*}}strides: [64, 1]
// CHECK: bufferization.materialize_in_destination
// CHECK: } else {
// CHECK: scope.scope
// CHECK: hivm.hir.store
// CHECK: #hivm.tcore_type<VECTOR>
// CHECK: return
func.func @dynamic(%a: tensor<16x64xi8>, %b: tensor<64x32xi8>, %init: tensor<16x32xi32>, %base: memref<*xi32>, %stride: index) {
  %dot = linalg.matmul ins(%a, %b : tensor<16x64xi8>, tensor<64x32xi8>) outs(%init : tensor<16x32xi32>) -> tensor<16x32xi32>
  %dst = memref.reinterpret_cast %base to offset: [0], sizes: [16,32], strides: [64,%stride] : memref<*xi32> to memref<16x32xi32, strided<[64, ?]>>
  bufferization.materialize_in_destination %dot in writable %dst : (tensor<16x32xi32>, memref<16x32xi32, strided<[64, ?]>>) -> ()
  return
}

// CHECK-LABEL: func.func @cube(
// CHECK-NOT: memref.alloc
// CHECK: bufferization.materialize_in_destination
// CHECK-NOT: hivm.hir.store
// CHECK: #hivm.tcore_type<CUBE>
// CHECK: return
func.func @cube(%a: tensor<16x64xi8>, %b: tensor<64x32xi8>, %init: tensor<16x32xi32>, %dst: memref<16x32xi32, strided<[64, 2]>>) {
  %dot = linalg.matmul ins(%a, %b : tensor<16x64xi8>, tensor<64x32xi8>) outs(%init : tensor<16x32xi32>) -> tensor<16x32xi32>
  scope.scope : () -> () {
    bufferization.materialize_in_destination %dot in writable %dst : (tensor<16x32xi32>, memref<16x32xi32, strided<[64, 2]>>) -> ()
    scope.return
  } {hivm.tcore_type = #hivm.tcore_type<CUBE>}
  return
}

// CHECK-LABEL: func.func @clipped(
// CHECK: %[[DOT:.*]] = linalg.matmul
// CHECK: arith.cmpi eq
// CHECK: arith.andi
// CHECK: scf.if
// CHECK: %[[UNIT:.*]] = memref.reinterpret_cast {{.*}}strides: [64, 1]
// CHECK: bufferization.materialize_in_destination %[[DOT]] in writable %[[UNIT]] : (tensor<16x32xi32>
// CHECK: } else {
// CHECK: hivm.hir.store
func.func @clipped(%a: tensor<16x64xi8>, %b: tensor<64x32xi8>, %init: tensor<16x32xi32>, %base: memref<*xi32>, %stride: index, %rows: index, %cols: index) {
  %dot = linalg.matmul ins(%a, %b : tensor<16x64xi8>, tensor<64x32xi8>) outs(%init : tensor<16x32xi32>) -> tensor<16x32xi32>
  %full = memref.reinterpret_cast %base to offset: [0], sizes: [16, 32], strides: [64, %stride] : memref<*xi32> to memref<16x32xi32, strided<[64, ?]>>
  %src = tensor.extract_slice %dot[0, 0][%rows, %cols][1, 1] : tensor<16x32xi32> to tensor<?x?xi32>
  %dst = memref.subview %full[0, 0][%rows, %cols][1, 1] : memref<16x32xi32, strided<[64, ?]>> to memref<?x?xi32, strided<[64, ?]>>
  bufferization.materialize_in_destination %src in writable %dst : (tensor<?x?xi32>, memref<?x?xi32, strided<[64, ?]>>) -> ()
  return
}

// CHECK-LABEL: func.func @dynamic_dest_shape(
// CHECK-NOT: scf.if
// CHECK: scope.scope
// CHECK: hivm.hir.store
func.func @dynamic_dest_shape(%a: tensor<16x64xi8>, %b: tensor<64x32xi8>, %init: tensor<16x32xi32>, %base: memref<*xi32>, %cols: index, %stride: index) {
  %dot = linalg.matmul ins(%a, %b : tensor<16x64xi8>, tensor<64x32xi8>) outs(%init : tensor<16x32xi32>) -> tensor<16x32xi32>
  %dst = memref.reinterpret_cast %base to offset: [0], sizes: [16, %cols], strides: [64, %stride] : memref<*xi32> to memref<16x?xi32, strided<[64, ?]>>
  bufferization.materialize_in_destination %dot in writable %dst : (tensor<16x32xi32>, memref<16x?xi32, strided<[64, ?]>>) -> ()
  return
}

// CHECK-LABEL: func.func @strided_3d(
// CHECK: scope.scope
// CHECK: hivm.hir.store
// CHECK: #hivm.tcore_type<VECTOR>
// CHECK: return
func.func @strided_3d(%a: tensor<2x16x64xi8>, %b: tensor<2x64x32xi8>, %init: tensor<2x16x32xi32>, %dst: memref<2x16x32xi32, strided<[2048, 64, 2]>>) {
  %dot = linalg.batch_matmul ins(%a, %b : tensor<2x16x64xi8>, tensor<2x64x32xi8>) outs(%init : tensor<2x16x32xi32>) -> tensor<2x16x32xi32>
  bufferization.materialize_in_destination %dot in writable %dst : (tensor<2x16x32xi32>, memref<2x16x32xi32, strided<[2048, 64, 2]>>) -> ()
  return
}

// CHECK-LABEL: func.func @fp8_storage_args(
// CHECK-SAME: %arg0: memref<?xi8> {tt.tensor_kind = 0 : i32}
// CHECK-SAME: %arg1: memref<?xi64>
// CHECK-SAME: %arg2: memref<?xf16>
// CHECK-NOT: unrealized_conversion_cast
// CHECK: memref.reinterpret_cast %arg0 {{.*}} : memref<?xi8> to memref<16xi8, strided<[1]>>
// CHECK: memref.reinterpret_cast %arg1 {{.*}} : memref<?xi64> to memref<16xi64, strided<[1]>>
func.func @fp8_storage_args(%a: memref<?xf8E4M3FN> {tt.tensor_kind = 0 : i32}, %b: memref<?xf64>, %c: memref<?xf16>) {
  %a_i8 = builtin.unrealized_conversion_cast %a : memref<?xf8E4M3FN> to memref<?xi8>
  %b_i64 = builtin.unrealized_conversion_cast %b : memref<?xf64> to memref<?xi64>
  %va = memref.reinterpret_cast %a_i8 to offset: [0], sizes: [16], strides: [1] : memref<?xi8> to memref<16xi8, strided<[1]>>
  %vb = memref.reinterpret_cast %b_i64 to offset: [0], sizes: [16], strides: [1] : memref<?xi64> to memref<16xi64, strided<[1]>>
  %vc = memref.reinterpret_cast %c to offset: [0], sizes: [16], strides: [1] : memref<?xf16> to memref<16xf16, strided<[1]>>
  return
}

// CHECK-LABEL: func.func @ordinary_bitcast(
// CHECK-SAME: %arg0: memref<?xf32>
// CHECK: arith.bitcast %arg0 : memref<?xf32> to memref<?xi32>
// CHECK-NOT: unrealized_conversion_cast
// CHECK: return
func.func @ordinary_bitcast(%a: memref<?xf32>) -> memref<?xi32> {
  %raw = arith.bitcast %a : memref<?xf32> to memref<?xi32>
  return %raw : memref<?xi32>
}

// CHECK-LABEL: func.func @helper(
// CHECK-SAME: %arg0: memref<?xf64>
// CHECK: builtin.unrealized_conversion_cast %arg0 : memref<?xf64> to memref<?xi64>
func.func @helper(%a: memref<?xf64>) {
  %raw = builtin.unrealized_conversion_cast %a : memref<?xf64> to memref<?xi64>
  return
}

// CHECK-LABEL: func.func private @private_helper(
// CHECK-SAME: %arg0: memref<?xf64>
// CHECK: builtin.unrealized_conversion_cast %arg0 : memref<?xf64> to memref<?xi64>
func.func private @private_helper(%a: memref<?xf64>) attributes {global_kernel = "local"} {
  %raw = builtin.unrealized_conversion_cast %a : memref<?xf64> to memref<?xi64>
  return
}

// CHECK-LABEL: func.func @global_entry(
// CHECK-SAME: %arg0: memref<?xi64>
// CHECK-NOT: bitcast
// CHECK-NOT: unrealized_conversion_cast
// CHECK: return
func.func @global_entry(%a: memref<?xf64>) attributes {global_kernel = "local"} {
  %raw = arith.bitcast %a : memref<?xf64> to memref<?xi64>
  return
}
