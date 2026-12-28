// RUN: triton-opt %s --triton-to-commonir="enable=true" --tile-resolve-memory-space="target=ascend" --commonir-tv-ptr-legalize="raised-accesses=true" --commonir-to-hivm="direct-gm-access=true" | FileCheck %s

// The same base, reshaped as a pointer tensor rather than through its offsets:
// the rank is raised by tt.expand_dims on the pointers themselves. That op also
// only reshapes, so it keeps the base copy-only, and PtrAnalysis reads it.
module {
  // CHECK-LABEL: tt.func public @ptr_tensor_expand_dims
  // CHECK-SAME: %[[BASE:[^:]*]]: memref<?xf32, #hivm.address_space<gm>>
  // CHECK: %[[GM:.*]] = memref.reinterpret_cast
  // CHECK: memref.copy %[[GM]]
  // CHECK-NOT: tt.load
  // CHECK-NOT: tile.
  tt.func public @ptr_tensor_expand_dims(%arg0: !tt.ptr<f32>) -> tensor<64x1xf32> {
    %offs = tt.make_range {end = 64 : i32, start = 0 : i32} : tensor<64xi32>
    %base = tt.splat %arg0 : !tt.ptr<f32> -> tensor<64x!tt.ptr<f32>>
    %row_ptr = tt.addptr %base, %offs : tensor<64x!tt.ptr<f32>>, tensor<64xi32>
    %ptrs = tt.expand_dims %row_ptr {axis = 1 : i32} : tensor<64x!tt.ptr<f32>> -> tensor<64x1x!tt.ptr<f32>>
    %v = tt.load %ptrs : tensor<64x1x!tt.ptr<f32>>
    tt.return %v : tensor<64x1xf32>
  }
}
