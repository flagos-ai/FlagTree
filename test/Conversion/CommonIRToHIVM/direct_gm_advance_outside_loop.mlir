// RUN: triton-opt %s --triton-to-commonir="enable=true" --tile-resolve-memory-space="target=ascend" --commonir-to-hivm="direct-gm-access=true" | FileCheck %s

// tt.advance with no loop around it: one fixed step off its source. The same
// decomposition the loop case is built on, with no induction variable, so the
// whole offset folds to a constant here: 128 elements along the unit-stride
// dimension plus one row of %n.
module {
  // CHECK-LABEL: tt.func public @advanced_block_ptr
  // CHECK: %[[STRIDE:.*]] = arith.index_cast %arg2
  // CHECK: memref.reinterpret_cast %arg0 to offset: [%{{.*}}], sizes: [128, 128], strides: [%[[STRIDE]], 1]
  // CHECK-NOT: tt.load
  // CHECK-NOT: tt.advance
  // CHECK-NOT: tile.
  tt.func public @advanced_block_ptr(%arg0: memref<?xf16, #hivm.address_space<gm>>, %m: i64, %n: i64) -> tensor<128x128xf16> {
    %c0_i32 = arith.constant 0 : i32
    %c1_i64 = arith.constant 1 : i64
    %c1_i32 = arith.constant 1 : i32
    %c128_i32 = arith.constant 128 : i32
    %ptr = builtin.unrealized_conversion_cast %arg0 : memref<?xf16, #hivm.address_space<gm>> to !tt.ptr<f16>
    %bp = tt.make_tensor_ptr %ptr, [%m, %n], [%n, %c1_i64], [%c0_i32, %c0_i32] {order = array<i32: 1, 0>} : <tensor<128x128xf16>>
    %moved = tt.advance %bp, [%c1_i32, %c128_i32] : <tensor<128x128xf16>>
    %v = tt.load %moved : !tt.ptr<tensor<128x128xf16>>
    tt.return %v : tensor<128x128xf16>
  }
}
