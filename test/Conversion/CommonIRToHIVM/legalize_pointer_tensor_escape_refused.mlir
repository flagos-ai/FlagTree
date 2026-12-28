// RUN: triton-opt %s --commonir-tv-ptr-legalize="raised-accesses=true" | FileCheck %s

// Reading tt.broadcast and tt.expand_dims widens which bases are copy-only; it
// must not widen it to a base that reaches anything else. Here the broadcast
// pointer tensor is also read back as an integer, so the base is not retyped
// and keeps its pointer type.
module {
  // CHECK-LABEL: tt.func public @ptr_tensor_escapes
  // CHECK-SAME: !tt.ptr<f16>
  // CHECK-NOT: memref<?xf16
  tt.func public @ptr_tensor_escapes(%arg0: !tt.ptr<f16>) -> tensor<128x64xi64> {
    %rows = tt.make_range {end = 128 : i32, start = 0 : i32} : tensor<128xi32>
    %rows2d = tt.expand_dims %rows {axis = 1 : i32} : tensor<128xi32> -> tensor<128x1xi32>
    %base = tt.splat %arg0 : !tt.ptr<f16> -> tensor<128x1x!tt.ptr<f16>>
    %row_ptr = tt.addptr %base, %rows2d : tensor<128x1x!tt.ptr<f16>>, tensor<128x1xi32>
    %tile_ptr = tt.broadcast %row_ptr : tensor<128x1x!tt.ptr<f16>> -> tensor<128x64x!tt.ptr<f16>>
    %as_int = tt.ptr_to_int %tile_ptr : tensor<128x64x!tt.ptr<f16>> -> tensor<128x64xi64>
    tt.return %as_int : tensor<128x64xi64>
  }
}
