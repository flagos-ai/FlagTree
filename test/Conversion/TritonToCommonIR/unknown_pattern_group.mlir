// RUN: not triton-opt --triton-to-commonir='enable=true patterns=gather' %s 2>&1 | FileCheck %s

// A typo in the whitelist is an error, not a silent no-op.

// CHECK: unknown pattern group 'gather', expected load or store
tt.func @unknown_pattern_group(%base: !tt.ptr<f32>) -> tensor<1024xf32> {
  %offs = tt.make_range {end = 1024 : i32, start = 0 : i32} : tensor<1024xi32>
  %ptrs = tt.splat %base : !tt.ptr<f32> -> tensor<1024x!tt.ptr<f32>>
  %gep = tt.addptr %ptrs, %offs : tensor<1024x!tt.ptr<f32>>, tensor<1024xi32>
  %v = tt.load %gep : tensor<1024x!tt.ptr<f32>>
  tt.return %v : tensor<1024xf32>
}
