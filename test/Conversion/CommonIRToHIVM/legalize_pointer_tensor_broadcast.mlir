// RUN: triton-opt %s --triton-to-commonir="enable=true" --tile-resolve-memory-space="target=ascend" --commonir-tv-ptr-legalize="raised-accesses=true" --commonir-to-hivm="direct-gm-access=true" | FileCheck %s

// The pointer-tensor idiom every hand-written 2D access is spelled in: splat
// the scalar base, addptr the row offsets, broadcast to the tile width, addptr
// the column offsets. This is the Q load of fa_triton_arch_v7, reduced.
//
// The base reaches the copy only through ops that replicate or reshape the
// pointer tensor, so it is a copy-only base and gets retyped to a GM memref.
// Before tt.broadcast was read as one of those ops this argument stayed a bare
// pointer and the direct lowering refused the copy.
module {
  // CHECK-LABEL: tt.func public @ptr_tensor_broadcast
  // CHECK-SAME: %[[BASE:[^:]*]]: memref<?xf16, #hivm.address_space<gm>>
  // CHECK: %[[UB:.*]] = memref.alloc() : memref<128x64xf16, #hivm.address_space<ub>>
  // CHECK: %[[GM:.*]] = memref.reinterpret_cast
  // CHECK: memref.copy %[[GM]], %[[UB]]
  // CHECK-NOT: tt.load
  // CHECK-NOT: tile.
  tt.func public @ptr_tensor_broadcast(%arg0: !tt.ptr<f16>, %stride: i32) -> tensor<128x64xf16> {
    %rows = tt.make_range {end = 128 : i32, start = 0 : i32} : tensor<128xi32>
    %cols = tt.make_range {end = 64 : i32, start = 0 : i32} : tensor<64xi32>
    %rows2d = tt.expand_dims %rows {axis = 1 : i32} : tensor<128xi32> -> tensor<128x1xi32>
    %strides = tt.splat %stride : i32 -> tensor<128x1xi32>
    %row_off = arith.muli %rows2d, %strides : tensor<128x1xi32>
    %base = tt.splat %arg0 : !tt.ptr<f16> -> tensor<128x1x!tt.ptr<f16>>
    %row_ptr = tt.addptr %base, %row_off : tensor<128x1x!tt.ptr<f16>>, tensor<128x1xi32>
    %tile_ptr = tt.broadcast %row_ptr : tensor<128x1x!tt.ptr<f16>> -> tensor<128x64x!tt.ptr<f16>>
    %cols2d = tt.expand_dims %cols {axis = 0 : i32} : tensor<64xi32> -> tensor<1x64xi32>
    %col_off = tt.broadcast %cols2d : tensor<1x64xi32> -> tensor<128x64xi32>
    %ptrs = tt.addptr %tile_ptr, %col_off : tensor<128x64x!tt.ptr<f16>>, tensor<128x64xi32>
    %v = tt.load %ptrs : tensor<128x64x!tt.ptr<f16>>
    tt.return %v : tensor<128x64xf16>
  }
}
