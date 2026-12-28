// Copyright 2025-     FlagOS Contributors
// SPDX-License-Identifier: MIT
// RUN: triton-opt --ev-lower-byte-buffer-views --verify-diagnostics -split-input-file %s

module {
  func.func @select_unproven_arm(%base: !tt.ptr<i8> {tt.divisibility = 16 : i32}, %ids: tensor<4xi64>, %unknown: tensor<4xi64>, %condition: tensor<4xi1>) -> tensor<4xbf16> {
    %limit = arith.constant dense<32> : tensor<4xi64>
    %mask = arith.cmpi slt, %ids, %limit : tensor<4xi64>
    %offsets = arith.select %condition, %ids, %unknown : tensor<4xi1>, tensor<4xi64>
    %address = tt.ptr_to_int %base : !tt.ptr<i8> -> i64
    %typed = tt.int_to_ptr %address : i64 -> !tt.ptr<bf16>
    // expected-error @+1 {{cannot infer byte-buffer access extent from existing offsets and mask; no implicit length argument is added}}
    %v = tts.gather %typed[%offsets] mask = %mask : (<bf16>, tensor<4xi64>) -> tensor<4xbf16>
    return %v : tensor<4xbf16>
  }
}

// -----

module {
  func.func @unknown_offsets(%base: !tt.ptr<i8> {tt.divisibility = 16 : i32}, %offsets: tensor<4xi64>) -> tensor<4xbf16> {
    %addr = tt.ptr_to_int %base : !tt.ptr<i8> -> i64
    %bf = tt.int_to_ptr %addr : i64 -> !tt.ptr<bf16>
    // expected-error @+1 {{cannot infer byte-buffer access extent from existing offsets and mask; no implicit length argument is added}}
    %a = tts.gather %bf[%offsets] : (<bf16>, tensor<4xi64>) -> tensor<4xbf16>
    return %a : tensor<4xbf16>
  }
}

// -----

module {
  func.func @unaligned_shift(%base: !tt.ptr<i8> {tt.divisibility = 16 : i32}, %offsets: tensor<4xi64>) -> tensor<4xbf16> {
    %addr = tt.ptr_to_int %base : !tt.ptr<i8> -> i64
    %one = arith.constant 1 : i64
    %next = arith.addi %addr, %one : i64
    %bf = tt.int_to_ptr %next : i64 -> !tt.ptr<bf16>
    // expected-error @+1 {{byte-buffer view requires a supported element type and aligned nonnegative byte shift}}
    %a = tts.gather %bf[%offsets] : (<bf16>, tensor<4xi64>) -> tensor<4xbf16>
    return %a : tensor<4xbf16>
  }
}

// -----

module {
  // expected-error @+1 {{byte-buffer views require only read-only gather uses}}
  func.func @write_alias(%base: !tt.ptr<i8> {tt.divisibility = 16 : i32}, %offsets: tensor<4xi64>) -> tensor<4xbf16> {
    %zero = arith.constant 0 : i8
    %offset = arith.constant 0 : i32
    tts.scatter %zero into %base[%offset] : i8 into (<i8>, i32)
    %addr = tt.ptr_to_int %base : !tt.ptr<i8> -> i64
    %bf = tt.int_to_ptr %addr : i64 -> !tt.ptr<bf16>
    %a = tts.gather %bf[%offsets] : (<bf16>, tensor<4xi64>) -> tensor<4xbf16>
    return %a : tensor<4xbf16>
  }
}
