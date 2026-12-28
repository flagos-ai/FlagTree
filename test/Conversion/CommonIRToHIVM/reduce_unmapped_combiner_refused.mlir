// RUN: triton-opt %s --commonir-to-hivm --verify-diagnostics

// The combiner table is bounded on purpose. @arith.remf has no hivm.vreduce
// kind, and picking the nearest one would silently compute something else, so
// the pass refuses and fails instead of letting the tile.reduce travel on to
// passes that do not know tile.* at all.
module {
  tt.func public @unmapped_combiner(%arg0: memref<64x256xf16, #hivm.address_space<ub>>) -> tensor<64x1xf16> {
    %s = builtin.unrealized_conversion_cast %arg0 : memref<64x256xf16, #hivm.address_space<ub>> to !tile.tensor<[64,256], f16, ub>
    // expected-error @below {{combiner 'arith.remf' has no hivm.vreduce equivalent}}
    %r = tile.reduce %s {axis = 1 : i64, op = @arith.remf, scope = 1 : i64} : !tile.tensor<[64,256], f16, ub> -> !tile.tensor<[64,1], f16, ub>
    %o = builtin.unrealized_conversion_cast %r : !tile.tensor<[64,1], f16, ub> to tensor<64x1xf16>
    tt.return %o : tensor<64x1xf16>
  }
}
