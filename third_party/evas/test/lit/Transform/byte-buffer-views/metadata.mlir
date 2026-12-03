// Copyright 2025-     FlagOS Contributors
// SPDX-License-Identifier: MIT
// RUN: triton-opt --ev-lower-byte-buffer-views --canonicalize %s | FileCheck %s --implicit-check-not=ev.byte_extent --implicit-check-not=tts.gather

// Infer an extent above 4 GiB without capacity metadata or extra ABI arguments.
// Two result elements must not be mistaken for the source extent.
// CHECK-LABEL: func.func @large_access_extent(
// CHECK-SAME: %{{.*}}: !tt.ptr<i8> {tt.divisibility = 16 : i32}) -> tensor<2xbf16>
// CHECK-DAG: %[[BYTES:.*]] = arith.constant 6442450960 : index
// CHECK: memref.reinterpret_cast {{.*}} sizes: [%[[BYTES]]]
// CHECK: memref.view {{.*}} to memref<3221225480xbf16>
// CHECK: kernel.take
module {
  func.func @large_access_extent(%base: !tt.ptr<i8> {tt.divisibility = 16 : i32}) -> tensor<2xbf16> {
    %offsets = arith.constant dense<[0, 3221225479]> : tensor<2xi64>
    %addr = tt.ptr_to_int %base : !tt.ptr<i8> -> i64
    %bf = tt.int_to_ptr %addr : i64 -> !tt.ptr<bf16>
    %a = tts.gather %bf[%offsets] : (<bf16>, tensor<2xi64>) -> tensor<2xbf16>
    return %a : tensor<2xbf16>
  }
}
