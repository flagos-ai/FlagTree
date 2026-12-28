// RUN: triton-opt %s --triton-to-commonir="enable=true patterns=load" | FileCheck %s

// patterns names which groups run, so the raising can be brought up one group
// at a time. With load only, the store stays a tt.store.
module {
  // CHECK-LABEL: tt.func public @load_only
  // CHECK: tile.alloc
  // CHECK: tile.copy
  // CHECK: tile.to_tensor
  // CHECK: tt.store
  // CHECK-NOT: tile.store_tensor
  tt.func public @load_only(%arg0: !tt.ptr<f32>, %arg1: !tt.ptr<f32>) {
    %offs = tt.make_range {end = 1024 : i32, start = 0 : i32} : tensor<1024xi32>
    %in = tt.splat %arg0 : !tt.ptr<f32> -> tensor<1024x!tt.ptr<f32>>
    %in_ptrs = tt.addptr %in, %offs : tensor<1024x!tt.ptr<f32>>, tensor<1024xi32>
    %v = tt.load %in_ptrs : tensor<1024x!tt.ptr<f32>>
    %out = tt.splat %arg1 : !tt.ptr<f32> -> tensor<1024x!tt.ptr<f32>>
    %out_ptrs = tt.addptr %out, %offs : tensor<1024x!tt.ptr<f32>>, tensor<1024xi32>
    tt.store %out_ptrs, %v : tensor<1024x!tt.ptr<f32>>
    tt.return
  }
}
