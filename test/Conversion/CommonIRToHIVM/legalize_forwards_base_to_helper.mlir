// RUN: triton-opt %s --commonir-tv-ptr-legalize="raised-accesses=true" | FileCheck %s

// A tile.copy base inside a called helper, forwarded from the caller.
//
// The signature can be retyped after all. What made it look impossible was
// assuming the call site would be stuck holding a pointer: casting a caller's
// pointer to a memref is the direction nothing downstream resolves. But when
// the caller's own argument is being retyped too, the call site has a real
// memref to hand over and no cast is needed in that direction at all.
//
// So the two are decided together, and TLE's noinline cube/vector scopes --
// which exist precisely so the call does not go away -- stop being a dead end.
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

  // The kernel has no caller, so it keeps the plain form.
  // CHECK-LABEL: tt.func public @caller
  // CHECK-SAME: %[[BASE:[^:]*]]: memref<?xf16, #hivm.address_space<gm>>
  tt.func public @caller(%base: !tt.ptr<f16>, %m: i64, %n: i64) {
    tt.call @helper(%base, %m, %n) : (!tt.ptr<f16>, i64, i64) -> ()
    tt.return
  }
  // The call hands over the memref itself, not the pointer the entry block
  // bridged back for the rest of the body.
  // CHECK: %[[BUF:.*]], %[[OFF:.*]], %[[SIZES:.*]], %{{.*}} = memref.extract_strided_metadata %[[BASE]]
  // CHECK: %[[FWD:.*]] = memref.reinterpret_cast %[[BUF]] to offset: [%[[OFF]]], sizes: [%[[SIZES]]], strides: [1]
  // CHECK: tt.call @helper(%[[FWD]],
}
