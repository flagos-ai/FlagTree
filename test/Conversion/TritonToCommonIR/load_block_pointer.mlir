// RUN: triton-opt --triton-to-commonir='enable=true' %s | FileCheck %s

// A block pointer is the second shape tile.copy has an Ascend lowering for
// (dense DMA rather than a gather), so it raises through the same three ops.

// CHECK-LABEL: tt.func @load_block_pointer
// CHECK: %[[BP:.*]] = tt.make_tensor_ptr
// CHECK: %[[BUF:.*]] = tile.alloc {space = 8 : i64} : <[128, 128], f16, local>
// CHECK: tile.copy %[[BP]] -> %[[BUF]] : !tt.ptr<tensor<128x128xf16>>, !tile.buf<[128, 128], f16, local>
// CHECK: tile.to_tensor %[[BUF]] : <[128, 128], f16, local> -> tensor<128x128xf16>
// CHECK-NOT: tt.load
tt.func @load_block_pointer(%base: !tt.ptr<f16>, %dim: i64) -> tensor<128x128xf16> {
  %c1_i64 = arith.constant 1 : i64
  %c0_i32 = arith.constant 0 : i32
  %bp = tt.make_tensor_ptr %base, [%dim, %dim], [%dim, %c1_i64], [%c0_i32, %c0_i32] {order = array<i32: 1, 0>} : <tensor<128x128xf16>>
  %v = tt.load %bp : !tt.ptr<tensor<128x128xf16>>
  tt.return %v : tensor<128x128xf16>
}
