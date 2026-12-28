// RUN: triton-opt %s --commonir-to-hivm --verify-diagnostics

// scope = 0 is the cube engine, which has no reduction instruction. The guard
// has to read the raw integer: CommonIR_Engine is an I64EnumAttr, so `scope`
// round-trips as a plain IntegerAttr and the generated getScope() accessor
// reports nullopt for it. Reading it through that accessor alone would make a
// cube-scoped reduce look unspecified and lower onto a vector instruction.
module {
  tt.func public @cube_scope(%arg0: memref<64x256xf16, #hivm.address_space<ub>>) -> tensor<64x1xf16> {
    %s = builtin.unrealized_conversion_cast %arg0 : memref<64x256xf16, #hivm.address_space<ub>> to !tile.tensor<[64,256], f16, ub>
    // expected-error @below {{scope must be the vector engine}}
    %r = tile.reduce %s {axis = 1 : i64, op = @arith.maxnumf, scope = 0 : i64} : !tile.tensor<[64,256], f16, ub> -> !tile.tensor<[64,1], f16, ub>
    %o = builtin.unrealized_conversion_cast %r : !tile.tensor<[64,1], f16, ub> to tensor<64x1xf16>
    tt.return %o : tensor<64x1xf16>
  }
}
