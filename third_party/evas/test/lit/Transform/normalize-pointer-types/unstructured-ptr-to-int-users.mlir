// Copyright 2025-     FlagOS Contributors
// SPDX-License-Identifier: MIT
// RUN: triton-opt --evas-isolate-ptr-to-int --triton-to-unstructured -split-input-file %s | FileCheck %s --implicit-check-not=tt.load --implicit-check-not=tt.addptr

// A scalar ptr_to_int and a tensor load share the same base. Rewriting the
// ptr_to_int operand must not skip the other base users. Check both use orders;
// both the original byte view and the new BF16 view must become gathers.

// CHECK-LABEL: tt.func @cast_last
// CHECK-DAG: %[[BYTE:.*]] = tts.gather {{.*}} : (<i8>, tensor<4xi32>) -> tensor<4xi8>
// CHECK-DAG: %[[BF16:.*]] = tts.gather {{.*}} : (<bf16>, tensor<4xi32>) -> tensor<4xbf16>
// CHECK: tt.return %[[BYTE]], %[[BF16]] : tensor<4xi8>, tensor<4xbf16>
module {
  tt.func @cast_last(%base: !tt.ptr<i8>, %offsets: tensor<4xi32>) -> (tensor<4xi8>, tensor<4xbf16>) {
    %p = tt.splat %base : !tt.ptr<i8> -> tensor<4x!tt.ptr<i8>>
    %pp = tt.addptr %p, %offsets : tensor<4x!tt.ptr<i8>>, tensor<4xi32>
    %a = tt.load %pp : tensor<4x!tt.ptr<i8>>
    %addr = tt.ptr_to_int %base : !tt.ptr<i8> -> i64
    %bf = tt.int_to_ptr %addr : i64 -> !tt.ptr<bf16>
    %bp = tt.splat %bf : !tt.ptr<bf16> -> tensor<4x!tt.ptr<bf16>>
    %bpp = tt.addptr %bp, %offsets : tensor<4x!tt.ptr<bf16>>, tensor<4xi32>
    %b = tt.load %bpp : tensor<4x!tt.ptr<bf16>>
    tt.return %a, %b : tensor<4xi8>, tensor<4xbf16>
  }
}

// -----

// CHECK-LABEL: tt.func @cast_first
// CHECK-DAG: %[[BYTE:.*]] = tts.gather {{.*}} : (<i8>, tensor<4xi32>) -> tensor<4xi8>
// CHECK-DAG: %[[BF16:.*]] = tts.gather {{.*}} : (<bf16>, tensor<4xi32>) -> tensor<4xbf16>
// CHECK: tt.return %[[BYTE]], %[[BF16]] : tensor<4xi8>, tensor<4xbf16>
module {
  tt.func @cast_first(%base: !tt.ptr<i8>, %offsets: tensor<4xi32>) -> (tensor<4xi8>, tensor<4xbf16>) {
    %addr = tt.ptr_to_int %base : !tt.ptr<i8> -> i64
    %bf = tt.int_to_ptr %addr : i64 -> !tt.ptr<bf16>
    %bp = tt.splat %bf : !tt.ptr<bf16> -> tensor<4x!tt.ptr<bf16>>
    %bpp = tt.addptr %bp, %offsets : tensor<4x!tt.ptr<bf16>>, tensor<4xi32>
    %b = tt.load %bpp : tensor<4x!tt.ptr<bf16>>
    %p = tt.splat %base : !tt.ptr<i8> -> tensor<4x!tt.ptr<i8>>
    %pp = tt.addptr %p, %offsets : tensor<4x!tt.ptr<i8>>, tensor<4xi32>
    %a = tt.load %pp : tensor<4x!tt.ptr<i8>>
    tt.return %a, %b : tensor<4xi8>, tensor<4xbf16>
  }
}
