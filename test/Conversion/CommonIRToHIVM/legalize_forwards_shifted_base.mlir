// RUN: triton-opt %s --commonir-tv-ptr-legalize="raised-accesses=true" | FileCheck %s

// The caller shifts the base before passing it: `K + off_z * stride_kb`, with
// the helper doing `tl.make_block_ptr(K, ...)` on the result. The shift has to
// travel through the call, so the parameter takes the strided memref form and
// carries it in the layout's offset field.
//
// The forwarded memref is built from the base buffer out of
// extract_strided_metadata rather than from the caller's memref directly:
// memref.reinterpret_cast overwrites the offset field instead of composing with
// it, so feeding it a memref that already has an offset would drop that offset
// without a word.
module {
  // CHECK-LABEL: tt.func private @helper
  // CHECK-SAME: memref<?xf16, strided<[1], offset: ?>, #hivm.address_space<gm>>
  tt.func private @helper(%base: !tt.ptr<f16>, %m: i64, %n: i64) attributes {noinline = true} {
    %c0_i32 = arith.constant 0 : i32
    %c1_i64 = arith.constant 1 : i64
    %buf = tile.alloc {space = 1 : i64} : <[128, 128], f16, l1>
    %bp = tt.make_tensor_ptr %base, [%m, %n], [%n, %c1_i64], [%c0_i32, %c0_i32] {order = array<i32: 1, 0>} : <tensor<128x128xf16>>
    tile.copy %bp -> %buf : !tt.ptr<tensor<128x128xf16>>, !tile.buf<[128, 128], f16, l1>
    tt.return
  }

  // CHECK-LABEL: tt.func public @caller
  // CHECK-SAME: %[[BASE:[^:]*]]: memref<?xf16, #hivm.address_space<gm>>
  tt.func public @caller(%base: !tt.ptr<f16>, %m: i64, %n: i64, %shift: i32) {
    %p = tt.addptr %base, %shift : !tt.ptr<f16>, i32
    tt.call @helper(%p, %m, %n) : (!tt.ptr<f16>, i64, i64) -> ()
    tt.return
  }
  // CHECK: %[[BUF:.*]], %[[OFF:.*]], %{{.*}}, %{{.*}} = memref.extract_strided_metadata %[[BASE]]
  // CHECK: %[[SHIFT:.*]] = arith.index_cast %arg3
  // CHECK: %[[TOTAL:.*]] = arith.addi %[[OFF]], %[[SHIFT]]
  // CHECK: %[[FWD:.*]] = memref.reinterpret_cast %[[BUF]] to offset: [%[[TOTAL]]]
  // CHECK: tt.call @helper(%[[FWD]],
}
