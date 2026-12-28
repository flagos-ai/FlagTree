// RUN: triton-opt %s --triton-to-commonir="enable=true patterns=store" | FileCheck %s

// An unmasked store raises into alloc / store_tensor / copy, the inverse of
// the load form.
module {
  // CHECK-LABEL: tt.func public @store_contiguous
  // CHECK: %[[BUF:.*]] = tile.alloc {space = 8 : i64} : <[1024], f32, local>
  // CHECK: tile.store_tensor %{{.*}} -> %[[BUF]] : tensor<1024xf32>, <[1024], f32, local>
  // CHECK: tile.copy %[[BUF]] -> %{{.*}} : !tile.buf<[1024], f32, local>, tensor<1024x!tt.ptr<f32>>
  // CHECK-NOT: tt.store
  tt.func public @store_contiguous(%arg0: !tt.ptr<f32>, %v: tensor<1024xf32>) {
    %offs = tt.make_range {end = 1024 : i32, start = 0 : i32} : tensor<1024xi32>
    %base = tt.splat %arg0 : !tt.ptr<f32> -> tensor<1024x!tt.ptr<f32>>
    %ptrs = tt.addptr %base, %offs : tensor<1024x!tt.ptr<f32>>, tensor<1024xi32>
    tt.store %ptrs, %v : tensor<1024x!tt.ptr<f32>>
    tt.return
  }
}
