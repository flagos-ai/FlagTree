// RUN: triton-opt %s --commonir-to-hivm --verify-diagnostics

// This is the headline property stated as a refusal. An f16 -> f32 reduce is
// exactly the widen that this whole lowering exists to avoid, and hivm.vreduce
// could not represent it anyway: its verifier requires src and dst to share an
// element type. Refusing here keeps the promise checkable rather than relying
// on the HIVM verifier to catch it later with a worse message.
module {
  tt.func public @dtype_change(%arg0: memref<64x256xf16, #hivm.address_space<ub>>) -> tensor<64x1xf32> {
    %s = builtin.unrealized_conversion_cast %arg0 : memref<64x256xf16, #hivm.address_space<ub>> to !tile.tensor<[64,256], f16, ub>
    // expected-error @below {{share an element type}}
    %r = tile.reduce %s {axis = 1 : i64, op = @arith.maxnumf, scope = 1 : i64} : !tile.tensor<[64,256], f16, ub> -> !tile.tensor<[64,1], f32, ub>
    %o = builtin.unrealized_conversion_cast %r : !tile.tensor<[64,1], f32, ub> to tensor<64x1xf32>
    tt.return %o : tensor<64x1xf32>
  }
}
