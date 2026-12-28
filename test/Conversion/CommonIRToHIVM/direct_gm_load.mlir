// RUN: triton-opt %s --triton-to-commonir="enable=true" --tile-resolve-memory-space="target=ascend" --commonir-to-hivm="direct-gm-access=true" | FileCheck %s

// A contiguous load raised into tile.copy and lowered straight to hardware IR.
// The address expression is turned into a reinterpret_cast on the GM base here,
// in the lowering, instead of being handed back to TritonToLinalg as a tt.load.
module {
  // CHECK-LABEL: tt.func public @direct_load
  // CHECK: %[[UB:.*]] = memref.alloc() : memref<1024xf32, #hivm.address_space<ub>>
  // CHECK: %[[GM:.*]] = memref.reinterpret_cast %arg0
  // CHECK: memref.copy %[[GM]], %[[UB]]
  // CHECK-NOT: tt.load
  // CHECK-NOT: tile.
  tt.func public @direct_load(%arg0: memref<?xf32, #hivm.address_space<gm>>) -> tensor<1024xf32> {
    %ptr = builtin.unrealized_conversion_cast %arg0 : memref<?xf32, #hivm.address_space<gm>> to !tt.ptr<f32>
    %offs = tt.make_range {end = 1024 : i32, start = 0 : i32} : tensor<1024xi32>
    %base = tt.splat %ptr : !tt.ptr<f32> -> tensor<1024x!tt.ptr<f32>>
    %ptrs = tt.addptr %base, %offs : tensor<1024x!tt.ptr<f32>>, tensor<1024xi32>
    %v = tt.load %ptrs : tensor<1024x!tt.ptr<f32>>
    tt.return %v : tensor<1024xf32>
  }
}
