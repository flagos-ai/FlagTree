// Copyright 2025-     FlagOS Contributors
// SPDX-License-Identifier: MIT
// RUN: triton-opt --triton-to-evas --split-input-file %s | FileCheck %s

// CHECK-LABEL: func.func @entry(
// CHECK-SAME: i32, {{.*}}i32
// CHECK: func.func private @external(tensor<16xf32>) -> tensor<16xf32>
module {
  tt.func public @entry() { tt.return }
  tt.func private @external(tensor<16xf32>) -> tensor<16xf32>
}

// -----

// External-only modules must never access body.front().
// CHECK: func.func private @external_only(f32) -> f32
module {
  tt.func private @external_only(f32) -> f32
}

// -----

// CHECK-LABEL: func.func @entry_call(
// CHECK: call @helper(%arg0, %arg1, %arg2, %arg3, %arg4, %arg5, %arg6)
// CHECK-LABEL: func.func private @helper(
// CHECK: return %arg4 : i32
module {
  tt.func @entry_call(%value: i32) -> i32 {
    %r = tt.call @helper(%value) : (i32) -> i32
    tt.return %r : i32
  }
  tt.func private @helper(%value: i32) -> i32 {
    %pid = tt.get_program_id x : i32
    tt.return %pid : i32
  }
}

// -----

// Pointer declarations are also legal with no body to extend.
// CHECK: func.func private @pointer_external(memref<*xf32>)
module {
  tt.func private @pointer_external(!tt.ptr<f32>)
}

// -----

// An external call keeps its declared ABI, with no appended launch arguments.
// CHECK-LABEL: func.func @external_call(
// CHECK: call @scalar_external(%arg0) : (i32) -> i32
// CHECK: func.func private @scalar_external(i32) -> i32
module {
  tt.func @external_call(%value: i32) -> i32 {
    %r = tt.call @scalar_external(%value) : (i32) -> i32
    tt.return %r : i32
  }
  tt.func private @scalar_external(i32) -> i32
}
