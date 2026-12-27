// Copyright 2025-     FlagOS Contributors
// SPDX-License-Identifier: MIT
// RUN: triton-opt --ev-prepare-sdk-input --verify-diagnostics -split-input-file %s

// An unexpandable rank-1 strided copy must fail explicitly rather than silently
// dropping its stride during SDK DMA lowering.
module {
  func.func @unexpandable_strided_copy(%source: memref<16xf32, strided<[2]>>, %target: memref<16xf32>) {
    // expected-error@+1 {{cannot preserve rank-1 non-unit stride for SDK DMA transfer}}
    memref.copy %source, %target : memref<16xf32, strided<[2]>> to memref<16xf32>
    return
  }
}

// -----

// An unexpandable rank-1 strided materialize_in_destination must also fail closed.
module {
  func.func @unexpandable_strided_store(%values: tensor<16xf32>, %target: memref<16xf32, strided<[2]>>) {
    // expected-error@+1 {{cannot preserve rank-1 non-unit stride for SDK store transfer}}
    bufferization.materialize_in_destination %values in writable %target : (tensor<16xf32>, memref<16xf32, strided<[2]>>) -> ()
    return
  }
}

// -----

// 64-bit integer <-> f64 bitcast must fail closed before ev-rewrite-data-type
// narrows i64 to i32 and breaks bitcast equal-width verification.
module {
  func.func @unsupported_f64_i64_bitcast(%x: tensor<4xf64>) -> tensor<4xi64> {
    %init = bufferization.alloc_tensor() : tensor<4xi64>
    // expected-error@+1 {{EVAS SDK cannot lower 64-bit integer bitcast to/from a non-integer 64-bit type}}
    %r = "kernel.bitcast"(%x, %init) <{operandSegmentSizes = array<i32: 1, 1>}> ({
    ^bb0(%in: f64, %out: i64):
      %v = arith.bitcast %in : f64 to i64
      linalg.yield %v : i64
    }) : (tensor<4xf64>, tensor<4xi64>) -> tensor<4xi64>
    return %r : tensor<4xi64>
  }
}
