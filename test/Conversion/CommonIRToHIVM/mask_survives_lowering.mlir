// RUN: triton-opt %s --triton-to-commonir="enable=true" --tile-resolve-memory-space="target=ascend" --commonir-to-hivm | FileCheck %s

// The whole chain for a masked gather: raise into tile.copy's predication,
// resolve the space, then lower. The mask has to reach the tt.load that
// lowerScatteredLoad builds; it used to be dropped there, which silently
// turned a masked gather into an out-of-bounds read.
module {
  // CHECK-LABEL: tt.func public @masked_gather
  // CHECK: %[[MASK:.*]] = arith.cmpi slt
  // CHECK: tt.load %{{.*}}, %[[MASK]], %{{.*}}
  // CHECK-NOT: tile.
  tt.func public @masked_gather(%arg0: !tt.ptr<f32>, %n: i32) -> tensor<1024xf32> {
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
