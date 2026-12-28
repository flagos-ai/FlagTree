// RUN: triton-opt %s --commonir-to-hivm="direct-gm-access=true" | FileCheck %s

// tt.make_tensor_ptr built on a base the kernel already shifted, which is how
// every batched kernel addresses its slice: `Q + off_z * stride_qb` first, then
// the block pointer on top.
//
// The pointer analysis records that shifted operand as the state's source
// rather than splitting the shift out, so the memref is one tt.addptr further
// back and the shift has to be folded into the tile's own offset. Reading the
// source as the base directly would silently address batch 0.
module {
  tt.func public @shifted(%arg0: memref<?xf16, #hivm.address_space<gm>>, %shift: i32) {
    %c0_i32 = arith.constant 0 : i32
    %c1_i64 = arith.constant 1 : i64
    %c1024_i64 = arith.constant 1024 : i64
    %buf = tile.alloc {space = 1 : i64} : <[128, 128], f16, l1>
    %ptr = builtin.unrealized_conversion_cast %arg0 : memref<?xf16, #hivm.address_space<gm>> to !tt.ptr<f16>
    %shifted = tt.addptr %ptr, %shift : !tt.ptr<f16>, i32
    %bp = tt.make_tensor_ptr %shifted, [%c1024_i64, %c1024_i64], [%c1024_i64, %c1_i64], [%c0_i32, %c0_i32] {order = array<i32: 1, 0>} : <tensor<128x128xf16>>
    tile.copy %bp -> %buf : !tt.ptr<tensor<128x128xf16>>, !tile.buf<[128, 128], f16, l1>
    tt.return
  }
}

// CHECK-LABEL: @shifted
// CHECK: %[[OFF:.*]] = arith.index_cast %arg1 : i32 to index
// CHECK: memref.reinterpret_cast %arg0 to offset: [%[[OFF]]], sizes: [128, 128], strides: [1024, 1]
// CHECK: memref.copy
// CHECK-NOT: tile.copy
