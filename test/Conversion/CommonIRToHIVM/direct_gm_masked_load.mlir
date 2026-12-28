// RUN: triton-opt %s --triton-to-commonir="enable=true" --tile-resolve-memory-space="target=ascend" --commonir-to-hivm="direct-gm-access=true" | FileCheck %s

// Predication without a tt.load: the mask's in-bounds prefix clips both sides
// of the DMA, and the excluded lanes get `other` from a broadcast fill first.
// This is the same structural predication the tensor-view path already uses for
// a boundary tile, rather than a per-lane masked triton op.
module {
  // The valid length has to come from the comparison bound. The mask analysis
  // keeps the compared range's extent in `shape` and the bound in `rhs`, so
  // reading `shape` as the length would clip to the full 1024 and read out of
  // bounds for every n < 1024.
  // CHECK-LABEL: tt.func public @direct_masked_load
  // CHECK: %[[N:.*]] = arith.index_cast %arg1
  // CHECK: %[[MIN:.*]] = arith.minsi %[[N]], %c1024
  // CHECK: %[[LEN:.*]] = arith.maxsi %[[MIN]], %c0
  // CHECK: hivm.hir.vbrc
  // CHECK: %[[GMSUB:.*]] = memref.subview %{{.*}}[0] [%[[LEN]]] [1]
  // CHECK: %[[UBSUB:.*]] = memref.subview %{{.*}}[0] [%[[LEN]]] [1]
  // CHECK: memref.copy %[[GMSUB]], %[[UBSUB]]
  // CHECK-NOT: tt.load
  // CHECK-NOT: tile.
  tt.func public @direct_masked_load(%arg0: memref<?xf32, #hivm.address_space<gm>>, %n: i32) -> tensor<1024xf32> {
    %cst = arith.constant dense<0.000000e+00> : tensor<1024xf32>
    %ptr = builtin.unrealized_conversion_cast %arg0 : memref<?xf32, #hivm.address_space<gm>> to !tt.ptr<f32>
    %offs = tt.make_range {end = 1024 : i32, start = 0 : i32} : tensor<1024xi32>
    %lim = tt.splat %n : i32 -> tensor<1024xi32>
    %mask = arith.cmpi slt, %offs, %lim : tensor<1024xi32>
    %base = tt.splat %ptr : !tt.ptr<f32> -> tensor<1024x!tt.ptr<f32>>
    %ptrs = tt.addptr %base, %offs : tensor<1024x!tt.ptr<f32>>, tensor<1024xi32>
    %v = tt.load %ptrs, %mask, %cst : tensor<1024x!tt.ptr<f32>>
    tt.return %v : tensor<1024xf32>
  }
}
