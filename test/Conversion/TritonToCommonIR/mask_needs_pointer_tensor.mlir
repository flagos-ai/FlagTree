// RUN: triton-opt %s --triton-to-commonir="enable=true" | FileCheck %s

// A mask on a block pointer is refused: CopyOp::verify requires a pointer
// tensor opposite the buffer, so the gather shape is the only one that can
// carry one. Raising it anyway would produce IR that fails to verify.
module {
  // CHECK-LABEL: tt.func public @masked_block_pointer
  // CHECK: tt.load
  // CHECK-NOT: tile.
  tt.func public @masked_block_pointer(%arg0: !tt.ptr<f16>, %dim: i64,
                                       %mask: tensor<128x128xi1>) -> tensor<128x128xf16> {
    %c1_i64 = arith.constant 1 : i64
    %c0_i32 = arith.constant 0 : i32
    %bp = tt.make_tensor_ptr %arg0, [%dim, %dim], [%dim, %c1_i64], [%c0_i32, %c0_i32] {order = array<i32: 1, 0>} : <tensor<128x128xf16>>
    %v = tt.load %bp, %mask : !tt.ptr<tensor<128x128xf16>>
    tt.return %v : tensor<128x128xf16>
  }
}
