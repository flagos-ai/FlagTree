// Copyright 2025-     FlagOS Contributors
// SPDX-License-Identifier: MIT
// RUN: triton-opt --ev-lower-byte-buffer-views --canonicalize -split-input-file %s | FileCheck %s --implicit-check-not=tts.gather --implicit-check-not=tt.ptr_to_int --implicit-check-not=tt.int_to_ptr

// The gather mask proves which select arm supplies the active addresses.
// Unbounded inactive addresses do not contribute to the access envelope.
// CHECK-LABEL: func.func @masked_select
// CHECK-DAG: %[[SELECT_BYTES:.*]] = arith.constant 64 : index
// CHECK: memref.reinterpret_cast {{.*}} sizes: [%[[SELECT_BYTES]]]
// CHECK: kernel.take
module {
  func.func @masked_select(%base: !tt.ptr<i8> {tt.divisibility = 16 : i32}, %ids: tensor<4xi32>, %inactive: tensor<4xi32>) -> tensor<4xbf16> {
    %limit = arith.constant dense<32> : tensor<4xi32>
    %zero = arith.constant dense<0> : tensor<4xi32>
    %upper = arith.cmpi slt, %ids, %limit : tensor<4xi32>
    %lower = arith.cmpi sge, %ids, %zero : tensor<4xi32>
    %mask = arith.andi %upper, %lower : tensor<4xi1>
    %selected = arith.select %mask, %ids, %inactive : tensor<4xi1>, tensor<4xi32>
    %offsets = arith.extsi %selected : tensor<4xi32> to tensor<4xi64>
    %address = tt.ptr_to_int %base : !tt.ptr<i8> -> i64
    %typed = tt.int_to_ptr %address : i64 -> !tt.ptr<bf16>
    %other = arith.constant 0.0 : bf16
    %v = tts.gather %typed[%offsets] mask = %mask default = %other : (<bf16>, tensor<4xi64>) -> tensor<4xbf16>
    return %v : tensor<4xbf16>
  }
}

// -----

// An unrelated select condition requires the union of both arms' bounds.
// CHECK-LABEL: func.func @select_bounded_arms
// CHECK-DAG: %[[UNION_BYTES:.*]] = arith.constant 128 : index
// CHECK: memref.reinterpret_cast {{.*}} sizes: [%[[UNION_BYTES]]]
// CHECK: kernel.take
module {
  func.func @select_bounded_arms(%base: !tt.ptr<i8> {tt.divisibility = 16 : i32}, %condition: tensor<4xi1>) -> tensor<4xbf16> {
    %a = arith.constant dense<[0, 1, 3, 7]> : tensor<4xi64>
    %b = arith.constant dense<[8, 15, 31, 63]> : tensor<4xi64>
    %offsets = arith.select %condition, %a, %b : tensor<4xi1>, tensor<4xi64>
    %address = tt.ptr_to_int %base : !tt.ptr<i8> -> i64
    %typed = tt.int_to_ptr %address : i64 -> !tt.ptr<bf16>
    %v = tts.gather %typed[%offsets] : (<bf16>, tensor<4xi64>) -> tensor<4xbf16>
    return %v : tensor<4xbf16>
  }
}

// -----

// Each alias gets its own inferred envelope. Only fresh outputs become tensors.
// CHECK-LABEL: func.func @byte_and_bf16
// CHECK-DAG: %[[BYTE_LENGTH:.*]] = arith.constant 8 : index
// CHECK-DAG: %[[BF_LENGTH:.*]] = arith.constant 16 : index
// CHECK: memref.reinterpret_cast {{.*}} sizes: [%[[BYTE_LENGTH]]]
// CHECK: %[[SAFE:.*]] = "kernel.where"
// CHECK: %[[INDICES:.*]] = bufferization.to_buffer %[[SAFE]]
// CHECK: kernel.take ins({{.*}}, %[[INDICES]], {{.*}} : memref<?xi8>, memref<4xi64>
// CHECK: bufferization.to_tensor {{.*}} restrict writable
// CHECK: memref.reinterpret_cast {{.*}} sizes: [%[[BF_LENGTH]]]
// CHECK: memref.view {{.*}} to memref<8xbf16>
// CHECK: kernel.take
// CHECK: bufferization.to_tensor {{.*}} restrict writable
module {
  func.func @byte_and_bf16(%base: !tt.ptr<i8> {tt.divisibility = 16 : i32}, %mask: tensor<4xi1>) -> (tensor<4xi8>, tensor<4xbf16>) {
    %offsets = arith.constant dense<[0, 1, 3, 7]> : tensor<4xi64>
    %zero = arith.constant 0 : i8
    %a = tts.gather %base[%offsets] mask = %mask default = %zero : (<i8>, tensor<4xi64>) -> tensor<4xi8>
    %addr = tt.ptr_to_int %base : !tt.ptr<i8> -> i64
    %bf = tt.int_to_ptr %addr : i64 -> !tt.ptr<bf16>
    %b = tts.gather %bf[%offsets] : (<bf16>, tensor<4xi64>) -> tensor<4xbf16>
    return %a, %b : tensor<4xi8>, tensor<4xbf16>
  }
}

// -----

// The mask bounds runtime indices; the byte shift is added to the envelope.
// CHECK-LABEL: func.func @shift_and_broadcast
// CHECK-DAG: %[[BYTES:.*]] = arith.constant 136 : index
// CHECK-DAG: %[[SHIFT:.*]] = arith.constant 8 : index
// CHECK: memref.reinterpret_cast {{.*}} sizes: [%[[BYTES]]]
// CHECK: memref.view {{.*}}[%[[SHIFT]]][] {{.*}} to memref<32xf32>
// CHECK: tensor.collapse_shape
// CHECK: kernel.where
// CHECK: kernel.take
// CHECK: tensor.expand_shape
module {
  func.func @shift_and_broadcast(%base: !tt.ptr<i8> {tt.divisibility = 16 : i32}, %offsets: tensor<2x4xi64>) -> tensor<2x4xf32> {
    %limit = arith.constant 32 : i64
    %zero = arith.constant 0 : i64
    %empty = tensor.empty() : tensor<2x4xi64>
    %limits = linalg.fill ins(%limit : i64) outs(%empty : tensor<2x4xi64>) -> tensor<2x4xi64>
    %zeros = linalg.fill ins(%zero : i64) outs(%empty : tensor<2x4xi64>) -> tensor<2x4xi64>
    %mask_init = tensor.empty() : tensor<2x4xi1>
    %upper = "kernel.less"(%offsets, %limits, %mask_init) ({
      ^bb0(%lhs: i64, %rhs: i64, %init: i1):
        %cmp = arith.cmpi slt, %lhs, %rhs : i64
        linalg.yield %cmp : i1
    }) {operandSegmentSizes = array<i32: 2, 1>} : (tensor<2x4xi64>, tensor<2x4xi64>, tensor<2x4xi1>) -> tensor<2x4xi1>
    %lower = "kernel.less_equal"(%zeros, %offsets, %mask_init) ({
      ^bb0(%lhs: i64, %rhs: i64, %init: i1):
        %cmp = arith.cmpi sle, %lhs, %rhs : i64
        linalg.yield %cmp : i1
    }) {operandSegmentSizes = array<i32: 2, 1>} : (tensor<2x4xi64>, tensor<2x4xi64>, tensor<2x4xi1>) -> tensor<2x4xi1>
    %mask = arith.andi %upper, %lower : tensor<2x4xi1>
    %addr = tt.ptr_to_int %base : !tt.ptr<i8> -> i64
    %shift = arith.constant 8 : i64
    %addr2 = arith.addi %addr, %shift : i64
    %fp = tt.int_to_ptr %addr2 : i64 -> !tt.ptr<f32>
    %a = tts.gather %fp[%offsets] mask = %mask : (<f32>, tensor<2x4xi64>) -> tensor<2x4xf32>
    return %a : tensor<2x4xf32>
  }
}

// -----

// Multiple masked byte-buffer gathers sharing one mask deduplicate argmax and
// predicate read, and keep kernel.where inside the guarded branch.
// CHECK-LABEL: func.func @shared_mask_two_byte_gathers
// CHECK: kernel.argmax
// CHECK: %[[COND:.*]] = emitc.call_opaque "__evas_read_mask_predicate"
// CHECK-NOT: kernel.argmax
// CHECK-NOT: __evas_read_mask_predicate
// CHECK: scf.if %[[COND]] {
// CHECK: kernel.take
// CHECK: kernel.where
// CHECK: bufferization.materialize_in_destination
// CHECK: } else {
// CHECK: linalg.fill
// CHECK: }
// CHECK: scf.if %[[COND]] {
// CHECK: kernel.take
// CHECK: kernel.where
// CHECK: bufferization.materialize_in_destination
// CHECK: } else {
// CHECK: linalg.fill
// CHECK: }
// CHECK: return
module {
  func.func @shared_mask_two_byte_gathers(%base: !tt.ptr<i8> {tt.divisibility = 16 : i32}, %mask: tensor<4xi1>) -> (tensor<4xi8>, tensor<4xbf16>) {
    %offsets = arith.constant dense<[0, 1, 3, 7]> : tensor<4xi64>
    %z8 = arith.constant 0 : i8
    %z16 = arith.constant 0.0 : bf16
    %a = tts.gather %base[%offsets] mask = %mask default = %z8 : (<i8>, tensor<4xi64>) -> tensor<4xi8>
    %addr = tt.ptr_to_int %base : !tt.ptr<i8> -> i64
    %bf = tt.int_to_ptr %addr : i64 -> !tt.ptr<bf16>
    %b = tts.gather %bf[%offsets] mask = %mask default = %z16 : (<bf16>, tensor<4xi64>) -> tensor<4xbf16>
    return %a, %b : tensor<4xi8>, tensor<4xbf16>
  }
}

// -----

// Zero-element masked byte-buffer gather exits early with linalg.fill without
// emitting argmax, predicate read, or kernel.take.
// CHECK-LABEL: func.func @zero_element_byte_gather
// CHECK-NOT: kernel.argmax
// CHECK-NOT: __evas_read_mask_predicate
// CHECK-NOT: kernel.take
// CHECK: linalg.fill {{.*}} -> tensor<0xbf16>
module {
  func.func @zero_element_byte_gather(%base: !tt.ptr<i8> {tt.divisibility = 16 : i32}, %offsets: tensor<0xi32>) -> tensor<0xbf16> {
    %limit = arith.constant dense<8> : tensor<0xi32>
    %mask = arith.cmpi slt, %offsets, %limit : tensor<0xi32>
    %addr = tt.ptr_to_int %base : !tt.ptr<i8> -> i64
    %bf = tt.int_to_ptr %addr : i64 -> !tt.ptr<bf16>
    %z16 = arith.constant 0.0 : bf16
    %r = tts.gather %bf[%offsets] mask = %mask default = %z16 : (<bf16>, tensor<0xi32>) -> tensor<0xbf16>
    return %r : tensor<0xbf16>
  }
}
