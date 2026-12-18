// Copyright 2025-     FlagOS Contributors
// SPDX-License-Identifier: MIT
// RUN: triton-opt --ev-verify-pointer-boundary --split-input-file --verify-diagnostics %s -o /dev/null

module {
  // expected-error @+1 {{residual pointer types cannot be passed to EvoFC}}
  func.func @pointer_argument(%base: !tt.ptr<i8>) {
    return
  }
}

// -----
module {
  // expected-error @+1 {{residual pointer types cannot be passed to EvoFC}}
  func.func private @pointer_result() -> tensor<4x!tt.ptr<f32>>
}

// -----
module {
  func.func @residual_op() -> i32 {
    // expected-error @+1 {{residual Triton/FLIR operations cannot be passed to EvoFC}}
    %pid = tt.get_program_id x : i32
    return %pid : i32
  }
}

// -----
module {
  func.func @legal_memref(%base: memref<?xf32>) {
    return
  }
}
