// RUN: triton-opt %s --commonir-to-hivm="direct-gm-access=true" --verify-diagnostics

// A raised access stages its tile through a buffer, and the raise picks that
// buffer's space before any engine is known -- tile-resolve-memory-space then
// makes it UB, which is the vector engine's memory. Inside a cube scope that
// buffer is unreachable: the cube engine produces into L0C and has no port that
// writes UB.
//
// Left to the backend this reads either as a copy it cannot do ("Unsupported
// copy from cbuf to ub") or, when the buffer is written into rather than copied
// from, as nothing at all -- the kernel runs and computes on whatever the
// buffer held. So the space and the enclosing scope are checked together here.
module {
  tt.func public @cube_scope_staging(%arg0: memref<?xf16, #hivm.address_space<gm>>, %m: i64, %n: i64) {
    %c0_i32 = arith.constant 0 : i32
    %c1_i64 = arith.constant 1 : i64
    %ptr = builtin.unrealized_conversion_cast %arg0 : memref<?xf16, #hivm.address_space<gm>> to !tt.ptr<f16>
    scope.scope : () -> () {
      %bp = tt.make_tensor_ptr %ptr, [%m, %n], [%n, %c1_i64], [%c0_i32, %c0_i32] {order = array<i32: 1, 0>} : <tensor<128x64xf16>>
      // expected-error @below {{this buffer is in UB, which only the vector engine can write, but it is allocated inside a CUBE scope}}
      %buf = tile.alloc {space = 6 : i64} : <[128, 64], f16, ub>
      tile.copy %bp -> %buf : !tt.ptr<tensor<128x64xf16>>, !tile.buf<[128, 64], f16, ub>
      scope.return
    } {hivm.tcore_type = #hivm.tcore_type<CUBE>, noinline}
    tt.return
  }
}
