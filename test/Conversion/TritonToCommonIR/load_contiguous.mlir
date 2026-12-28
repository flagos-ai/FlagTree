// RUN: triton-opt %s --triton-to-commonir="enable=true patterns=load" | FileCheck %s

// An unmasked load over a tensor of pointers raises into the alloc / copy /
// to_tensor staging form the TLE DSA frontend emits. The buffer is allocated
// in the generic local space (8), not an Ascend space.
module {
  // CHECK-LABEL: tt.func public @load_contiguous
  // CHECK: %[[BUF:.*]] = tile.alloc {space = 8 : i64} : <[1024], f32, local>
  // CHECK: tile.copy %{{.*}} -> %[[BUF]] : tensor<1024x!tt.ptr<f32>>, !tile.buf<[1024], f32, local>
  // CHECK: %[[T:.*]] = tile.to_tensor %[[BUF]] : <[1024], f32, local> -> tensor<1024xf32>
  // CHECK: tt.return %[[T]]
  // CHECK-NOT: tt.load
  tt.func public @load_contiguous(%arg0: !tt.ptr<f32>) -> tensor<1024xf32> {
    %offs = tt.make_range {end = 1024 : i32, start = 0 : i32} : tensor<1024xi32>
    %base = tt.splat %arg0 : !tt.ptr<f32> -> tensor<1024x!tt.ptr<f32>>
    %ptrs = tt.addptr %base, %offs : tensor<1024x!tt.ptr<f32>>, tensor<1024xi32>
    %v = tt.load %ptrs : tensor<1024x!tt.ptr<f32>>
    tt.return %v : tensor<1024xf32>
  }
}
