// RUN: triton-opt %s --triton-to-commonir="enable=true patterns=load" | FileCheck %s

// A mask and its fill value become tile.copy's predication operands.
module {
  // CHECK-LABEL: tt.func public @load_masked
  // CHECK: %[[MASK:.*]] = arith.cmpi slt
  // CHECK: %[[BUF:.*]] = tile.alloc {space = 8 : i64} : <[1024], f32, local>
  // CHECK: tile.copy %{{.*}} -> %[[BUF]] mask %[[MASK]] : tensor<1024xi1> other %{{.*}} : tensor<1024xf32>
  // CHECK: tile.to_tensor %[[BUF]]
  // CHECK-NOT: tt.load
  tt.func public @load_masked(%arg0: !tt.ptr<f32>, %n: i32) -> tensor<1024xf32> {
    %cst = arith.constant dense<0.000000e+00> : tensor<1024xf32>
    %offs = tt.make_range {end = 1024 : i32, start = 0 : i32} : tensor<1024xi32>
    %lim = tt.splat %n : i32 -> tensor<1024xi32>
    %mask = arith.cmpi slt, %offs, %lim : tensor<1024xi32>
    %base = tt.splat %arg0 : !tt.ptr<f32> -> tensor<1024x!tt.ptr<f32>>
    %ptrs = tt.addptr %base, %offs : tensor<1024x!tt.ptr<f32>>, tensor<1024xi32>
    %v = tt.load %ptrs, %mask, %cst : tensor<1024x!tt.ptr<f32>>
    tt.return %v : tensor<1024xf32>
  }
}
