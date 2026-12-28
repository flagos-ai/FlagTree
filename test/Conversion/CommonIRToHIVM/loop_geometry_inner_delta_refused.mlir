// RUN: triton-opt %s --commonir-to-hivm="direct-gm-access=true" --verify-diagnostics

// Where carrying offsets stops working. The conditional step is computed inside
// the branch that uses it, out of a value only defined there.
//
// Both branch offsets are rebuilt in front of the scf.if, so that the result is
// one select rather than a second copy of the if. That is only sound while the
// deltas are in scope there, and this one is not: it would have to be hoisted
// out of the region to be read, which this rewrite does not do. The access is
// refused with its own diagnostic rather than lowered from a step read at the
// wrong point.
module {
  tt.func public @inner_delta(%arg0: memref<?xf16, #hivm.address_space<gm>>, %flag: i1) {
    %c0_i32 = arith.constant 0 : i32
    %c1_i64 = arith.constant 1 : i64
    %c128_i32 = arith.constant 128 : i32
    %c1024_i64 = arith.constant 1024 : i64
    %lb = arith.constant 0 : i32
    %ub = arith.constant 4 : i32
    %st = arith.constant 1 : i32
    %buf = tile.alloc {space = 1 : i64} : <[128, 128], f16, l1>
    %ptr = builtin.unrealized_conversion_cast %arg0 : memref<?xf16, #hivm.address_space<gm>> to !tt.ptr<f16>
    %bp = tt.make_tensor_ptr %ptr, [%c1024_i64, %c1024_i64], [%c1024_i64, %c1_i64], [%c0_i32, %c0_i32] {order = array<i32: 1, 0>} : <tensor<128x128xf16>>
    %r = scf.for %i = %lb to %ub step %st iter_args(%p = %bp) -> (!tt.ptr<tensor<128x128xf16>>) : i32 {
      // expected-error @below {{address expression is not an affine tile over a GM memref}}
      tile.copy %p -> %buf : !tt.ptr<tensor<128x128xf16>>, !tile.buf<[128, 128], f16, l1>
      %maybe = scf.if %flag -> (!tt.ptr<tensor<128x128xf16>>) {
        // Only defined in this region, so the offset after the if cannot be
        // written as a select in front of it.
        %delta = arith.muli %i, %c128_i32 : i32
        %again = tt.advance %p, [%c0_i32, %delta] : <tensor<128x128xf16>>
        scf.yield %again : !tt.ptr<tensor<128x128xf16>>
      } else {
        scf.yield %p : !tt.ptr<tensor<128x128xf16>>
      }
      scf.yield %maybe : !tt.ptr<tensor<128x128xf16>>
    }
    tt.return
  }
}
