// RUN: triton-opt %s --commonir-to-hivm | FileCheck %s

// The combiner table is not f16-only and not max-only: @arith.addf on f32 maps
// to the sum kind. Reducing axis 0 also checks that the axis attribute reaches
// reduce_dims rather than being assumed to be the last one.
module {
  // CHECK-LABEL: tt.func public @reduce_f32_sum_axis0
  // CHECK: hivm.hir.vreduce <sum> ins(%arg0 : memref<32x8xf32, #hivm.address_space<ub>>) outs(%{{.*}} : memref<1x8xf32, #hivm.address_space<ub>>) reduce_dims = [0]
  // CHECK-NOT: tile.reduce
  tt.func public @reduce_f32_sum_axis0(%arg0: memref<32x8xf32, #hivm.address_space<ub>>) -> tensor<1x8xf32> {
    %s = builtin.unrealized_conversion_cast %arg0 : memref<32x8xf32, #hivm.address_space<ub>> to !tile.tensor<[32,8], f32, ub>
    %r = tile.reduce %s {axis = 0 : i64, op = @arith.addf, scope = 1 : i64} : !tile.tensor<[32,8], f32, ub> -> !tile.tensor<[1,8], f32, ub>
    %o = builtin.unrealized_conversion_cast %r : !tile.tensor<[1,8], f32, ub> to tensor<1x8xf32>
    tt.return %o : tensor<1x8xf32>
  }
}
