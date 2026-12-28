// RUN: triton-opt %s --triton-to-commonir="enable=true" --tile-resolve-memory-space="target=ascend" --commonir-to-hivm="direct-gm-access=true" | FileCheck %s

// A block pointer carries its own shape, strides and offsets, so the geometry
// is read off tt.make_tensor_ptr directly. This is the TLE frontend's access
// form, and the site that used to realize it by emitting a tt.load on the
// tensor-pointer overload and bufferizing the result.

// CHECK-LABEL: tt.func public @block_ptr
// CHECK: %[[UB:.*]] = memref.alloc() : memref<128x128xf16, #hivm.address_space<ub>>
// CHECK: %[[STRIDE:.*]] = arith.index_cast %arg2
// CHECK: %[[GM:.*]] = memref.reinterpret_cast %arg0 to offset: [0], sizes: [128, 128], strides: [%[[STRIDE]], 1]
// CHECK: memref.copy %[[GM]], %[[UB]]
// CHECK-NOT: tt.load
// CHECK-NOT: tile.
module {
  tt.func public @block_ptr(%arg0: memref<?xf16, #hivm.address_space<gm>>, %m: i64, %n: i64) -> tensor<128x128xf16> {
    %c0 = arith.constant 0 : i32
    %c1 = arith.constant 1 : i64
    %ptr = builtin.unrealized_conversion_cast %arg0 : memref<?xf16, #hivm.address_space<gm>> to !tt.ptr<f16>
    %bp = tt.make_tensor_ptr %ptr, [%m, %n], [%n, %c1], [%c0, %c0] {order = array<i32: 1, 0>} : <tensor<128x128xf16>>
    %v = tt.load %bp : !tt.ptr<tensor<128x128xf16>>
    tt.return %v : tensor<128x128xf16>
  }
}
