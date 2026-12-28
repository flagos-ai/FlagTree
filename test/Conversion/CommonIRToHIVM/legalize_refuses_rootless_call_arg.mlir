// RUN: triton-opt %s --commonir-tv-ptr-legalize="raised-accesses=true" | FileCheck %s

// Where forwarding a base into a helper stops. The call site passes a pointer
// that is not rooted at an argument at all, so there is no memref anywhere
// behind it to hand over, and manufacturing one by casting the pointer is the
// direction nothing downstream resolves.
//
// Both signatures are left alone. Nothing is reported here: the lowering
// refuses the copy and says why, and with direct-gm-access off the kernel
// compiles exactly as it did.
module {
  // CHECK-LABEL: tt.func private @helper
  // CHECK-SAME: !tt.ptr<f16>
  // CHECK-NOT: memref
  tt.func private @helper(%base: !tt.ptr<f16>, %m: i64, %n: i64) attributes {noinline = true} {
    %c0_i32 = arith.constant 0 : i32
    %c1_i64 = arith.constant 1 : i64
    %buf = tile.alloc {space = 1 : i64} : <[128, 128], f16, l1>
    %bp = tt.make_tensor_ptr %base, [%m, %n], [%n, %c1_i64], [%c0_i32, %c0_i32] {order = array<i32: 1, 0>} : <tensor<128x128xf16>>
    tile.copy %bp -> %buf : !tt.ptr<tensor<128x128xf16>>, !tile.buf<[128, 128], f16, l1>
    tt.return
  }

  // CHECK-LABEL: tt.func public @caller
  tt.func public @caller(%raw: i64, %m: i64, %n: i64) {
    %p = tt.int_to_ptr %raw : i64 -> !tt.ptr<f16>
    tt.call @helper(%p, %m, %n) : (!tt.ptr<f16>, i64, i64) -> ()
    tt.return
  }
}
