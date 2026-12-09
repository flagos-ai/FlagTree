// Copyright 2025-     FlagOS Contributors
// SPDX-License-Identifier: MIT
// RUN: triton-opt --ev-fix-bitcast-ptr-analysis -split-input-file %s | FileCheck %s

// Paged KV-cache random token offsets followed by a broadcast BF16 load.
// The original byte pointer remains available for other users.
// CHECK-LABEL: tt.func public @paged_rope(
// CHECK: arith.divsi {{.*}} : tensor<4xi64>
// CHECK: tt.ptr_to_int
// CHECK: tt.int_to_ptr {{.*}} : i64 -> !tt.ptr<bf16>
// CHECK: tt.addptr {{.*}} : tensor<4x!tt.ptr<bf16>>, tensor<4xi64>
// CHECK: tt.expand_dims {{.*}} {axis = 0 : i32}
// CHECK: tt.load {{.*}} : tensor<2x4x!tt.ptr<bf16>>
module {
  tt.func public @paged_rope(%cache: !tt.ptr<i8>, %ids: !tt.ptr<i32>,
                             %stride: i64 {tt.divisibility = 16 : i32}) {
    %r = tt.make_range {start = 0 : i32, end = 4 : i32} : tensor<4xi32>
    %ip = tt.splat %ids : !tt.ptr<i32> -> tensor<4x!tt.ptr<i32>>
    %ipp = tt.addptr %ip, %r : tensor<4x!tt.ptr<i32>>, tensor<4xi32>
    %idx = tt.load %ipp : tensor<4x!tt.ptr<i32>>
    %idx64 = arith.extsi %idx : tensor<4xi32> to tensor<4xi64>
    %strides = tt.splat %stride : i64 -> tensor<4xi64>
    %pageoff = arith.muli %idx64, %strides : tensor<4xi64>
    %bytes = arith.constant dense<576> : tensor<4xi32>
    %ropeoff = arith.constant dense<448> : tensor<4xi32>
    %tokenoff = arith.muli %idx, %bytes : tensor<4xi32>
    %base = tt.splat %cache : !tt.ptr<i8> -> tensor<4x!tt.ptr<i8>>
    %page = tt.addptr %base, %pageoff : tensor<4x!tt.ptr<i8>>, tensor<4xi64>
    %token = tt.addptr %page, %tokenoff : tensor<4x!tt.ptr<i8>>, tensor<4xi32>
    %rope = tt.addptr %token, %ropeoff : tensor<4x!tt.ptr<i8>>, tensor<4xi32>
    %cast = tt.bitcast %rope : tensor<4x!tt.ptr<i8>> -> tensor<4x!tt.ptr<bf16>>
    %row = tt.make_range {start = 0 : i32, end = 2 : i32} : tensor<2xi32>
    %rr = tt.expand_dims %row {axis = 1 : i32} : tensor<2xi32> -> tensor<2x1xi32>
    %rb = tt.broadcast %rr : tensor<2x1xi32> -> tensor<2x4xi32>
    %ex = tt.expand_dims %cast {axis = 0 : i32} : tensor<4x!tt.ptr<bf16>> -> tensor<1x4x!tt.ptr<bf16>>
    %bc = tt.broadcast %ex : tensor<1x4x!tt.ptr<bf16>> -> tensor<2x4x!tt.ptr<bf16>>
    %ptr = tt.addptr %bc, %rb : tensor<2x4x!tt.ptr<bf16>>, tensor<2x4xi32>
    %v = tt.load %ptr : tensor<2x4x!tt.ptr<bf16>>
    tt.return
  }
}

// -----
// CHECK-LABEL: tt.func public @sum_before_divide_f16(
// CHECK: arith.addi {{.*}} : tensor<4xi64>
// CHECK: arith.constant dense<2> : tensor<4xi64>
// CHECK: arith.divsi
// CHECK: tt.int_to_ptr {{.*}} : i64 -> !tt.ptr<f16>
module {
  tt.func public @sum_before_divide_f16(%base: !tt.ptr<i8>) {
    %a = arith.constant dense<1> : tensor<4xi32>
    %b = arith.constant dense<1> : tensor<4xi32>
    %p = tt.splat %base : !tt.ptr<i8> -> tensor<4x!tt.ptr<i8>>
    %pa = tt.addptr %p, %a : tensor<4x!tt.ptr<i8>>, tensor<4xi32>
    %pb = tt.addptr %pa, %b : tensor<4x!tt.ptr<i8>>, tensor<4xi32>
    %cast = tt.bitcast %pb : tensor<4x!tt.ptr<i8>> -> tensor<4x!tt.ptr<f16>>
    %v = tt.load %cast : tensor<4x!tt.ptr<f16>>
    tt.return
  }
}

// -----
// CHECK-LABEL: tt.func public @sum_before_divide_bf16(
// CHECK: arith.addi {{.*}} : tensor<4xi64>
// CHECK: arith.constant dense<2> : tensor<4xi64>
// CHECK: arith.divsi
// CHECK: tt.int_to_ptr {{.*}} : i64 -> !tt.ptr<bf16>
module {
  tt.func public @sum_before_divide_bf16(%base: !tt.ptr<i8>) {
    %a = arith.constant dense<1> : tensor<4xi32>
    %b = arith.constant dense<1> : tensor<4xi32>
    %p = tt.splat %base : !tt.ptr<i8> -> tensor<4x!tt.ptr<i8>>
    %pa = tt.addptr %p, %a : tensor<4x!tt.ptr<i8>>, tensor<4xi32>
    %pb = tt.addptr %pa, %b : tensor<4x!tt.ptr<i8>>, tensor<4xi32>
    %cast = tt.bitcast %pb : tensor<4x!tt.ptr<i8>> -> tensor<4x!tt.ptr<bf16>>
    %v = tt.load %cast : tensor<4x!tt.ptr<bf16>>
    tt.return
  }
}

// -----
// CHECK-LABEL: tt.func public @sum_before_divide_f32(
// CHECK: arith.addi {{.*}} : tensor<4xi64>
// CHECK: arith.constant dense<4> : tensor<4xi64>
// CHECK: arith.divsi
// CHECK: tt.int_to_ptr {{.*}} : i64 -> !tt.ptr<f32>
module {
  tt.func public @sum_before_divide_f32(%base: !tt.ptr<i8>) {
    %a = arith.constant dense<1> : tensor<4xi32>
    %b = arith.constant dense<3> : tensor<4xi32>
    %p = tt.splat %base : !tt.ptr<i8> -> tensor<4x!tt.ptr<i8>>
    %pa = tt.addptr %p, %a : tensor<4x!tt.ptr<i8>>, tensor<4xi32>
    %pb = tt.addptr %pa, %b : tensor<4x!tt.ptr<i8>>, tensor<4xi32>
    %cast = tt.bitcast %pb : tensor<4x!tt.ptr<i8>> -> tensor<4x!tt.ptr<f32>>
    %v = tt.load %cast : tensor<4x!tt.ptr<f32>>
    tt.return
  }
}

// -----
// CHECK-LABEL: tt.func public @sum_before_divide_i32(
// CHECK: arith.addi {{.*}} : tensor<4xi64>
// CHECK: arith.constant dense<4> : tensor<4xi64>
// CHECK: arith.divsi
// CHECK: tt.int_to_ptr {{.*}} : i64 -> !tt.ptr<i32>
module {
  tt.func public @sum_before_divide_i32(%base: !tt.ptr<i8>) {
    %a = arith.constant dense<1> : tensor<4xi32>
    %b = arith.constant dense<3> : tensor<4xi32>
    %p = tt.splat %base : !tt.ptr<i8> -> tensor<4x!tt.ptr<i8>>
    %pa = tt.addptr %p, %a : tensor<4x!tt.ptr<i8>>, tensor<4xi32>
    %pb = tt.addptr %pa, %b : tensor<4x!tt.ptr<i8>>, tensor<4xi32>
    %cast = tt.bitcast %pb : tensor<4x!tt.ptr<i8>> -> tensor<4x!tt.ptr<i32>>
    %v = tt.load %cast : tensor<4x!tt.ptr<i32>>
    tt.return
  }
}

// -----
// Scalar byte addresses retain every byte: do not divide scalar offsets.
// CHECK-LABEL: tt.func public @scalar_address(
// CHECK: tt.ptr_to_int
// CHECK: arith.extsi
// CHECK: arith.addi
// CHECK: tt.int_to_ptr {{.*}} : i64 -> !tt.ptr<bf16>
// CHECK-NOT: arith.divsi
// CHECK: tt.store
module {
  tt.func public @scalar_address(%base: !tt.ptr<i8>, %offset: i32, %value: bf16) {
    %p = tt.addptr %base, %offset : !tt.ptr<i8>, i32
    %cast = tt.bitcast %p : !tt.ptr<i8> -> !tt.ptr<bf16>
    tt.store %cast, %value : !tt.ptr<bf16>
    tt.return
  }
}

// -----
// CHECK-LABEL: tt.func public @unknown(
// CHECK-NOT: arith.divsi
// CHECK-NOT: tt.ptr_to_int
// CHECK: tt.bitcast {{.*}} : tensor<4x!tt.ptr<i8>> -> tensor<4x!tt.ptr<bf16>>
module {
  tt.func public @unknown(%base: !tt.ptr<i8>, %unknown: tensor<4xi32>) {
    %one = arith.constant dense<1> : tensor<4xi32>
    %two = arith.constant dense<2> : tensor<4xi32>
    %p = tt.splat %base : !tt.ptr<i8> -> tensor<4x!tt.ptr<i8>>
    %pa = tt.addptr %p, %unknown : tensor<4x!tt.ptr<i8>>, tensor<4xi32>
    %cast = tt.bitcast %pa : tensor<4x!tt.ptr<i8>> -> tensor<4x!tt.ptr<bf16>>
    %v = tt.load %cast : tensor<4x!tt.ptr<bf16>>
    tt.return
  }
}

// -----
// CHECK-LABEL: tt.func public @unaligned(
// CHECK-NOT: arith.divsi
// CHECK-NOT: tt.ptr_to_int
// CHECK: tt.bitcast {{.*}} : tensor<4x!tt.ptr<i8>> -> tensor<4x!tt.ptr<bf16>>
module {
  tt.func public @unaligned(%base: !tt.ptr<i8>, %unknown: tensor<4xi32>) {
    %one = arith.constant dense<1> : tensor<4xi32>
    %two = arith.constant dense<2> : tensor<4xi32>
    %p = tt.splat %base : !tt.ptr<i8> -> tensor<4x!tt.ptr<i8>>
    %pa = tt.addptr %p, %one : tensor<4x!tt.ptr<i8>>, tensor<4xi32>
    %cast = tt.bitcast %pa : tensor<4x!tt.ptr<i8>> -> tensor<4x!tt.ptr<bf16>>
    %v = tt.load %cast : tensor<4x!tt.ptr<bf16>>
    tt.return
  }
}
