// Copyright 2025-     FlagOS Contributors
// SPDX-License-Identifier: MIT
// RUN: triton-opt --evas-triton-arith-to-linalg -split-input-file %s | FileCheck %s

// Bounded i32 values inside [-2^24, 2^24] lower to a single comparison op.
// CHECK-LABEL: @bounded_i32_cmp_slt
// CHECK: kernel.less
// CHECK-NOT: kernel.bitwise_xor
// CHECK-NOT: kernel.shift_right_logical
// CHECK-NOT: kernel.bitwise_or
module {
  tt.func @bounded_i32_cmp_slt() -> tensor<16xi1> {
    %r = tt.make_range {start = 0 : i32, end = 16 : i32} : tensor<16xi32>
    %lim = arith.constant dense<8> : tensor<16xi32>
    %cmp = arith.cmpi slt, %r, %lim : tensor<16xi32>
    tt.return %cmp : tensor<16xi1>
  }
}

// -----

// Signed i32 comparison against 0 uses the 2-op exact sign-bit test across the
// full 32-bit range.
// CHECK-LABEL: @sign_bit_slt_zero
// CHECK: kernel.shift_right_logical
// CHECK: kernel.not_equal
// CHECK-NOT: kernel.less
// CHECK-NOT: kernel.bitwise_or
module {
  tt.func @sign_bit_slt_zero(%x: tensor<16xi32>) -> tensor<16xi1> {
    %z = arith.constant dense<0> : tensor<16xi32>
    %cmp = arith.cmpi slt, %x, %z : tensor<16xi32>
    tt.return %cmp : tensor<16xi1>
  }
}

// -----

// CHECK-LABEL: @sign_bit_sge_zero
// CHECK: kernel.shift_right_logical
// CHECK: kernel.equal
// CHECK-NOT: kernel.less
// CHECK-NOT: kernel.bitwise_or
module {
  tt.func @sign_bit_sge_zero(%x: tensor<16xi32>) -> tensor<16xi1> {
    %z = arith.constant dense<0> : tensor<16xi32>
    %cmp = arith.cmpi sge, %x, %z : tensor<16xi32>
    tt.return %cmp : tensor<16xi1>
  }
}

// -----

// Bounded 0/1 mask cumsum fits exactly in fp32 and emits a single kernel.cumsum.
// CHECK-LABEL: @bounded_i32_cumsum
// CHECK: kernel.cumsum
// CHECK-NOT: kernel.cumsum
module {
  tt.func @bounded_i32_cumsum(%mask: tensor<16xi1>) -> tensor<16xi32> {
    %bits = arith.extui %mask : tensor<16xi1> to tensor<16xi32>
    %init = tensor.empty() : tensor<16xi32>
    %scan = ttx.cumsum {axis = 0 : ui32} ins(%bits : tensor<16xi32>) outs(%init : tensor<16xi32>) -> tensor<16xi32>
    tt.return %scan : tensor<16xi32>
  }
}

// -----

// Nonnegative signed i32 power-of-2 division and remainder strength-reduce to
// logical shift and bitwise AND.
// CHECK-LABEL: @pow2_div_rem_nonneg_signed
// CHECK: kernel.shift_right_logical
// CHECK: kernel.bitwise_and
// CHECK-NOT: kernel.truncdiv
// CHECK-NOT: kernel.mod
module {
  tt.func @pow2_div_rem_nonneg_signed() -> (tensor<16xi32>, tensor<16xi32>) {
    %r = tt.make_range {start = 0 : i32, end = 16 : i32} : tensor<16xi32>
    %c4 = arith.constant dense<4> : tensor<16xi32>
    %q = arith.divsi %r, %c4 : tensor<16xi32>
    %m = arith.remsi %r, %c4 : tensor<16xi32>
    tt.return %q, %m : tensor<16xi32>, tensor<16xi32>
  }
}

// -----

// Unsigned i32 power-of-2 division and remainder strength-reduce for all inputs.
// CHECK-LABEL: @pow2_div_rem_unsigned
// CHECK: kernel.shift_right_logical
// CHECK: kernel.bitwise_and
// CHECK-NOT: kernel.truncdiv
// CHECK-NOT: kernel.mod
module {
  tt.func @pow2_div_rem_unsigned(%x: tensor<16xi32>) -> (tensor<16xi32>, tensor<16xi32>) {
    %c8 = arith.constant dense<8> : tensor<16xi32>
    %q = arith.divui %x, %c8 : tensor<16xi32>
    %m = arith.remui %x, %c8 : tensor<16xi32>
    tt.return %q, %m : tensor<16xi32>, tensor<16xi32>
  }
}

// -----

// Signed power-of-2 div/rem on unconstrained inputs must keep truncating ops.
// CHECK-LABEL: @pow2_div_rem_unknown_signed_fallback
// CHECK: kernel.truncdiv
// CHECK: kernel.mod
module {
  tt.func @pow2_div_rem_unknown_signed_fallback(%x: tensor<16xi32>) -> (tensor<16xi32>, tensor<16xi32>) {
    %c4 = arith.constant dense<4> : tensor<16xi32>
    %q = arith.divsi %x, %c4 : tensor<16xi32>
    %m = arith.remsi %x, %c4 : tensor<16xi32>
    tt.return %q, %m : tensor<16xi32>, tensor<16xi32>
  }
}

// -----

// maximumf(x, +0.0) omits the redundant rhs NaN check and signed-zero bitcast.
// CHECK-LABEL: @float_max_pos_zero
// CHECK-NOT: kernel.bitcast
// CHECK-NOT: kernel.bitwise_and
// CHECK: kernel.less
// CHECK: kernel.where
// CHECK: kernel.equal
// CHECK: kernel.where
// CHECK-NOT: kernel.where
module {
  tt.func @float_max_pos_zero(%x: tensor<16xf32>) -> tensor<16xf32> {
    %z = arith.constant dense<0.0> : tensor<16xf32>
    %r = arith.maximumf %x, %z : tensor<16xf32>
    tt.return %r : tensor<16xf32>
  }
}

// -----

// Scalar arith.bitcast inside linalg.generic must stay legal (not MCU helper).
// CHECK-LABEL: @scalar_bitcast_in_linalg_generic
// CHECK: linalg.generic
// CHECK: arith.bitcast {{.*}} : f32 to i32
// CHECK-NOT: __evas_bitcast_f32_i32
#map = affine_map<(d0) -> (d0)>
module {
  tt.func @scalar_bitcast_in_linalg_generic(%x: tensor<16xf32>) -> tensor<16xi32> {
    %init = tensor.empty() : tensor<16xi32>
    %r = linalg.generic {indexing_maps = [#map, #map], iterator_types = ["parallel"]}
         ins(%x : tensor<16xf32>) outs(%init : tensor<16xi32>) {
    ^bb0(%in: f32, %out: i32):
      %bits = arith.bitcast %in : f32 to i32
      linalg.yield %bits : i32
    } -> tensor<16xi32>
    tt.return %r : tensor<16xi32>
  }
}

// -----

// Values just above 2^24 (16777217) cannot use the single fp32-backed compare
// and must fall back to the exact 16-bit split sequence.
// CHECK-LABEL: @bounded_i32_cmp_above_fp32_limit
// CHECK: kernel.bitwise_xor
// CHECK-COUNT-2: kernel.shift_right_logical
// CHECK: kernel.bitwise_or
module {
  tt.func @bounded_i32_cmp_above_fp32_limit() -> tensor<16xi1> {
    %r = tt.make_range {start = 0 : i32, end = 16 : i32} : tensor<16xi32>
    %lim = arith.constant dense<16777217> : tensor<16xi32>
    %cmp = arith.cmpi slt, %r, %lim : tensor<16xi32>
    tt.return %cmp : tensor<16xi1>
  }
}

// -----

// Unsigned comparisons on values proven in [0, 2^24] use the single-op path.
// CHECK-LABEL: @bounded_u32_cmp_ult
// CHECK: kernel.less
// CHECK-NOT: kernel.shift_right_logical
// CHECK-NOT: kernel.bitwise_or
module {
  tt.func @bounded_u32_cmp_ult() -> tensor<16xi1> {
    %r = tt.make_range {start = 0 : i32, end = 16 : i32} : tensor<16xi32>
    %lim = arith.constant dense<8> : tensor<16xi32>
    %cmp = arith.cmpi ult, %r, %lim : tensor<16xi32>
    tt.return %cmp : tensor<16xi1>
  }
}

// -----

// Unsigned comparison against -1 (0xFFFFFFFF > 2^24) must keep the 16-bit split.
// CHECK-LABEL: @unsigned_cmp_neg_one_fallback
// CHECK-COUNT-2: kernel.shift_right_logical
// CHECK: kernel.bitwise_or
module {
  tt.func @unsigned_cmp_neg_one_fallback() -> tensor<16xi1> {
    %r = tt.make_range {start = 0 : i32, end = 16 : i32} : tensor<16xi32>
    %neg = arith.constant dense<-1> : tensor<16xi32>
    %cmp = arith.cmpi ult, %r, %neg : tensor<16xi32>
    tt.return %cmp : tensor<16xi1>
  }
}

// -----

// Reversed-operand signed comparisons with 0 or -1 also use the 2-op sign test.
// CHECK-LABEL: @sign_bit_const_on_lhs
// CHECK: kernel.shift_right_logical
// CHECK: kernel.not_equal
// CHECK: kernel.shift_right_logical
// CHECK: kernel.equal
// CHECK-NOT: kernel.less
module {
  tt.func @sign_bit_const_on_lhs(%x: tensor<16xi32>) -> (tensor<16xi1>, tensor<16xi1>) {
    %z = arith.constant dense<0> : tensor<16xi32>
    %neg = arith.constant dense<-1> : tensor<16xi32>
    %is_neg = arith.cmpi sgt, %z, %x : tensor<16xi32>
    %is_nonneg = arith.cmpi slt, %neg, %x : tensor<16xi32>
    tt.return %is_neg, %is_nonneg : tensor<16xi1>, tensor<16xi1>
  }
}

// -----

// Bounded signed small-integer cumsum ([-1, 1] x 16) fits in [-2^24, 2^24] and
// uses a single kernel.cumsum.
// CHECK-LABEL: @bounded_signed_small_cumsum
// CHECK: kernel.cumsum
// CHECK-NOT: kernel.cumsum
module {
  tt.func @bounded_signed_small_cumsum(%mask: tensor<16xi1>) -> tensor<16xi32> {
    %pos = arith.constant dense<1> : tensor<16xi32>
    %neg = arith.constant dense<-1> : tensor<16xi32>
    %vals = arith.select %mask, %pos, %neg : tensor<16xi1>, tensor<16xi32>
    %init = tensor.empty() : tensor<16xi32>
    %scan = ttx.cumsum {axis = 0 : ui32} ins(%vals : tensor<16xi32>) outs(%init : tensor<16xi32>) -> tensor<16xi32>
    tt.return %scan : tensor<16xi32>
  }
}

// -----

// Unbounded i32 cumsum must keep the exact 4-byte split.
// CHECK-LABEL: @unbounded_i32_cumsum_fallback
// CHECK-COUNT-4: kernel.cumsum
module {
  tt.func @unbounded_i32_cumsum_fallback(%x: tensor<16xi32>) -> tensor<16xi32> {
    %init = tensor.empty() : tensor<16xi32>
    %scan = ttx.cumsum {axis = 0 : ui32} ins(%x : tensor<16xi32>) outs(%init : tensor<16xi32>) -> tensor<16xi32>
    tt.return %scan : tensor<16xi32>
  }
}

// -----

// Non-power-of-2 constant divisors must keep truncdiv and mod.
// CHECK-LABEL: @non_pow2_div_rem_fallback
// CHECK: kernel.truncdiv
// CHECK: kernel.mod
// CHECK: kernel.truncdiv
// CHECK: kernel.mod
module {
  tt.func @non_pow2_div_rem_fallback(%x: tensor<16xi32>) -> (tensor<16xi32>, tensor<16xi32>, tensor<16xi32>, tensor<16xi32>) {
    %r = tt.make_range {start = 0 : i32, end = 16 : i32} : tensor<16xi32>
    %c3 = arith.constant dense<3> : tensor<16xi32>
    %c6 = arith.constant dense<6> : tensor<16xi32>
    %qs = arith.divsi %r, %c3 : tensor<16xi32>
    %ms = arith.remsi %r, %c3 : tensor<16xi32>
    %qu = arith.divui %x, %c6 : tensor<16xi32>
    %mu = arith.remui %x, %c6 : tensor<16xi32>
    tt.return %qs, %ms, %qu, %mu : tensor<16xi32>, tensor<16xi32>, tensor<16xi32>, tensor<16xi32>
  }
}

// -----

// maximumf(x, -0.0) must keep the bitwise tie fix so maximumf(+0.0, -0.0) is
// +0.0, while still omitting the redundant rhs NaN guard (3 wheres, not 4):
// order select before tie bitcast, then tie select + single lhs NaN select.
// CHECK-LABEL: @float_max_neg_zero_keeps_tie_fix
// CHECK: kernel.where
// CHECK: kernel.bitcast
// CHECK: kernel.bitwise_and
// CHECK-COUNT-2: kernel.where
// CHECK-NOT: kernel.where
module {
  tt.func @float_max_neg_zero_keeps_tie_fix(%x: tensor<16xf32>) -> tensor<16xf32> {
    %nz = arith.constant dense<-0.0> : tensor<16xf32>
    %r = arith.maximumf %x, %nz : tensor<16xf32>
    tt.return %r : tensor<16xf32>
  }
}

// -----

// maximumf(x, -1.0), minimumf(x, -0.0), and maximumf(+0.0, x) all omit
// bitcasts and emit only two wheres each (order + single NaN check = 6 total).
// CHECK-LABEL: @float_minmax_fast_constants
// CHECK-NOT: kernel.bitcast
// CHECK-COUNT-6: kernel.where
// CHECK-NOT: kernel.where
module {
  tt.func @float_minmax_fast_constants(%x: tensor<16xf32>) -> (tensor<16xf32>, tensor<16xf32>, tensor<16xf32>) {
    %neg1 = arith.constant dense<-1.0> : tensor<16xf32>
    %nz = arith.constant dense<-0.0> : tensor<16xf32>
    %pz = arith.constant dense<0.0> : tensor<16xf32>
    %a = arith.maximumf %x, %neg1 : tensor<16xf32>
    %b = arith.minimumf %x, %nz : tensor<16xf32>
    %c = arith.maximumf %pz, %x : tensor<16xf32>
    tt.return %a, %b, %c : tensor<16xf32>, tensor<16xf32>, tensor<16xf32>
  }
}

// -----

// Top-level scalar arith.bitcast lowers to the MCU helper, whereas scalar
// bitcasts nested inside kernel regions remain untouched.
// CHECK-LABEL: @scalar_bitcast_top_level_vs_kernel
// CHECK: emitc.call_opaque "__evas_bitcast_f32_i32"
// CHECK: kernel.where
// CHECK: arith.bitcast {{.*}} : f32 to i32
// CHECK-NOT: __evas_bitcast_f32_i32
module {
  tt.func @scalar_bitcast_top_level_vs_kernel(%s: f32, %m: tensor<4xi1>, %x: tensor<4xf32>, %y: tensor<4xf32>) -> (i32, tensor<4xf32>) {
    %top = arith.bitcast %s : f32 to i32
    %init = tensor.empty() : tensor<4xf32>
    %r = "kernel.where"(%m, %x, %y, %init) <{operandSegmentSizes = array<i32: 3, 1>}> ({
    ^bb0(%c: i1, %a: f32, %b: f32, %out: f32):
      %ab = arith.bitcast %a : f32 to i32
      %af = arith.bitcast %ab : i32 to f32
      %sel = arith.select %c, %af, %b : f32
      linalg.yield %sel : f32
    }) : (tensor<4xi1>, tensor<4xf32>, tensor<4xf32>, tensor<4xf32>) -> tensor<4xf32>
    tt.return %top, %r : i32, tensor<4xf32>
  }
}
