// RUN: triton-opt --triton-to-commonir %s | FileCheck %s

// The pass is off unless enable is set, so the 87 production kernels are
// untouched until somebody opts in.

// CHECK-LABEL: tt.func @disabled_is_noop
// CHECK: tt.load
// CHECK-NOT: tile.
tt.func @disabled_is_noop(%base: !tt.ptr<f32>) -> tensor<1024xf32> {
  %offs = tt.make_range {end = 1024 : i32, start = 0 : i32} : tensor<1024xi32>
  %ptrs = tt.splat %base : !tt.ptr<f32> -> tensor<1024x!tt.ptr<f32>>
  %gep = tt.addptr %ptrs, %offs : tensor<1024x!tt.ptr<f32>>, tensor<1024xi32>
  %v = tt.load %gep : tensor<1024x!tt.ptr<f32>>
  tt.return %v : tensor<1024xf32>
}
