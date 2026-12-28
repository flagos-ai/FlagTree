// RUN: triton-opt %s --triton-to-commonir="enable=true" --tile-resolve-memory-space="target=ascend" --commonir-to-hivm="direct-gm-access=true" | FileCheck %s

// The store direction of the same thing: the buffer is the source and the GM
// view the destination, and no tt.store is created to carry the addressing.
module {
  // CHECK-LABEL: tt.func public @direct_store
  // CHECK: %[[GM:.*]] = memref.reinterpret_cast %arg0
  // CHECK: memref.copy %{{.*}}, %[[GM]]
  // CHECK-NOT: tt.store
  // CHECK-NOT: tile.
  tt.func public @direct_store(%arg0: memref<?xf32, #hivm.address_space<gm>>, %v: tensor<1024xf32>) {
    %ptr = builtin.unrealized_conversion_cast %arg0 : memref<?xf32, #hivm.address_space<gm>> to !tt.ptr<f32>
    %offs = tt.make_range {end = 1024 : i32, start = 0 : i32} : tensor<1024xi32>
    %base = tt.splat %ptr : !tt.ptr<f32> -> tensor<1024x!tt.ptr<f32>>
    %ptrs = tt.addptr %base, %offs : tensor<1024x!tt.ptr<f32>>, tensor<1024xi32>
    tt.store %ptrs, %v : tensor<1024x!tt.ptr<f32>>
    tt.return
  }
}
