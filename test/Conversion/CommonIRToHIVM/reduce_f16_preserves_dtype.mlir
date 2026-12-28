// RUN: triton-opt %s --commonir-to-hivm | FileCheck %s
// RUN: triton-opt %s --commonir-to-hivm | FileCheck %s --check-prefix=NOCVT

// tile.reduce states dtype preservation in its own types: f16 in, f16 out.
// hivm.vreduce requires the same of its src and dst, so the lowering builds no
// widen/narrow pair. The ABSENCE of arith.extf / arith.truncf is the property
// under test, and it needs IR to show: a device-level numeric check passes
// either way, because the reduced values come out equal whether or not the
// reduction ran in f32 internally.
//
// The NOCVT prefix carries only CHECK-NOT directives, so FileCheck asserts
// those strings appear nowhere in the output rather than only between two
// neighbouring positive matches.

// NOCVT-NOT: arith.extf
// NOCVT-NOT: arith.truncf
// NOCVT-NOT: tile.reduce

module {
  // CHECK-LABEL: tt.func public @reduce_f16_max
  // CHECK: %[[DST:.*]] = memref.alloc() : memref<64x1xf16, #hivm.address_space<ub>>
  // CHECK: hivm.hir.vreduce <max> ins(%arg0 : memref<64x256xf16, #hivm.address_space<ub>>) outs(%[[DST]] : memref<64x1xf16, #hivm.address_space<ub>>) reduce_dims = [1]
  tt.func public @reduce_f16_max(%arg0: memref<64x256xf16, #hivm.address_space<ub>>) -> tensor<64x1xf16> {
    %s = builtin.unrealized_conversion_cast %arg0 : memref<64x256xf16, #hivm.address_space<ub>> to !tile.tensor<[64,256], f16, ub>
    %r = tile.reduce %s {axis = 1 : i64, op = @arith.maxnumf, scope = 1 : i64} : !tile.tensor<[64,256], f16, ub> -> !tile.tensor<[64,1], f16, ub>
    %o = builtin.unrealized_conversion_cast %r : !tile.tensor<[64,1], f16, ub> to tensor<64x1xf16>
    tt.return %o : tensor<64x1xf16>
  }
}
