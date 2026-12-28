// RUN: triton-opt %s --triton-to-commonir="enable=true" --tile-resolve-memory-space="target=ascend" | FileCheck %s

// The two passes as the pipeline runs them: raising stays target-neutral and
// emits local, resolution turns it into ub. This is the pair inserted between
// the second triton-to-structure and triton-to-linalg.
module {
  // CHECK-LABEL: tt.func public @raise_then_resolve
  // CHECK: %[[BUF:.*]] = tile.alloc {space = 5 : i64} : <[1024], f32, ub>
  // CHECK: tile.copy %{{.*}} -> %[[BUF]] : tensor<1024x!tt.ptr<f32>>, !tile.buf<[1024], f32, ub>
  // CHECK: tile.to_tensor %[[BUF]] : <[1024], f32, ub> -> tensor<1024xf32>
  // CHECK-NOT: local
  tt.func public @raise_then_resolve(%arg0: !tt.ptr<f32>) -> tensor<1024xf32> {
    %offs = tt.make_range {end = 1024 : i32, start = 0 : i32} : tensor<1024xi32>
    %base = tt.splat %arg0 : !tt.ptr<f32> -> tensor<1024x!tt.ptr<f32>>
    %ptrs = tt.addptr %base, %offs : tensor<1024x!tt.ptr<f32>>, tensor<1024xi32>
    %v = tt.load %ptrs : tensor<1024x!tt.ptr<f32>>
    tt.return %v : tensor<1024xf32>
  }
}
