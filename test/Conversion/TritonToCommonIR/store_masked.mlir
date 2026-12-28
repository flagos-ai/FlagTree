// RUN: triton-opt %s --triton-to-commonir="enable=true patterns=store" | FileCheck %s

// A masked write carries only the mask: there is no fill value on a store,
// which CopyOp::verify also requires.
module {
  // CHECK-LABEL: tt.func public @store_masked
  // CHECK: %[[MASK:.*]] = arith.cmpi slt
  // CHECK: %[[BUF:.*]] = tile.alloc {space = 8 : i64} : <[1024], f32, local>
  // CHECK: tile.store_tensor %{{.*}} -> %[[BUF]]
  // CHECK: tile.copy %[[BUF]] -> %{{.*}} mask %[[MASK]] : tensor<1024xi1> :
  // CHECK-NOT: other
  // CHECK-NOT: tt.store
  tt.func public @store_masked(%arg0: !tt.ptr<f32>, %v: tensor<1024xf32>, %n: i32) {
    %offs = tt.make_range {end = 1024 : i32, start = 0 : i32} : tensor<1024xi32>
    %lim = tt.splat %n : i32 -> tensor<1024xi32>
    %mask = arith.cmpi slt, %offs, %lim : tensor<1024xi32>
    %base = tt.splat %arg0 : !tt.ptr<f32> -> tensor<1024x!tt.ptr<f32>>
    %ptrs = tt.addptr %base, %offs : tensor<1024x!tt.ptr<f32>>, tensor<1024xi32>
    tt.store %ptrs, %v, %mask : tensor<1024x!tt.ptr<f32>>
    tt.return
  }
}
