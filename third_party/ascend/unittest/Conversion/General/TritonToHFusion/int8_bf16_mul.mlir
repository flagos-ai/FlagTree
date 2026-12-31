// SPDX-License-Identifier: MIT
// RUN: triton-opt %s -triton-to-hfusion | FileCheck %s
// RUN: sed 's/Ascend910B4/Ascend910_9391/' %s | triton-opt -triton-to-hfusion | FileCheck %s
// RUN: sed 's/Ascend910B4/Ascend910_9599/' %s | triton-opt -triton-to-hfusion | FileCheck %s --check-prefix=OTHER

module attributes {hacc.target = #hacc.target<"Ascend910B4">} {
  // CHECK-LABEL: tt.func @signed_byte_broadcast_scale
  // CHECK-NOT: arith.sitofp {{.*}} to tensor<128x128xbf16>
  // CHECK-DAG: %[[Q:.*]] = arith.sitofp %arg0 : tensor<128x128xi8> to tensor<128x128xf32>
  // CHECK-DAG: %[[S:.*]] = arith.extf %arg1 : tensor<128x1xbf16> to tensor<128x1xf32>
  // CHECK: %[[SB:.*]] = tt.broadcast %[[S]] : tensor<128x1xf32> -> tensor<128x128xf32>
  // CHECK: %[[P:.*]] = arith.mulf %[[Q]], %[[SB]] : tensor<128x128xf32>
  // CHECK: %[[OUT:.*]] = arith.truncf %[[P]] : tensor<128x128xf32> to tensor<128x128xbf16>
  // CHECK-NOT: arith.extf
  // CHECK: tt.return %[[OUT]]
  // OTHER-LABEL: tt.func @signed_byte_broadcast_scale
  // OTHER: arith.sitofp %arg0 : tensor<128x128xi8> to tensor<128x128xbf16>
  // OTHER: tt.broadcast %arg1 : tensor<128x1xbf16> -> tensor<128x128xbf16>
  // OTHER: arith.mulf {{.*}} : tensor<128x128xbf16>
  // OTHER-NOT: arith.truncf
  // OTHER: tt.return
  tt.func @signed_byte_broadcast_scale(%q: tensor<128x128xi8>, %s: tensor<128x1xbf16>) -> tensor<128x128xbf16> {
    %qf = arith.sitofp %q : tensor<128x128xi8> to tensor<128x128xbf16>
    %sb = tt.broadcast %s : tensor<128x1xbf16> -> tensor<128x128xbf16>
    %out = arith.mulf %qf, %sb : tensor<128x128xbf16>
    tt.return %out : tensor<128x128xbf16>
  }

  // CHECK-LABEL: tt.func @commuted_scale_expand_broadcast
  // CHECK-DAG: %[[Q:.*]] = arith.sitofp %arg0 : tensor<128x128xi8> to tensor<128x128xf32>
  // CHECK-DAG: %[[S:.*]] = arith.extf %arg1 : tensor<128xbf16> to tensor<128xf32>
  // CHECK: %[[SE:.*]] = tt.expand_dims %[[S]] {axis = 1 : i32} : tensor<128xf32> -> tensor<128x1xf32>
  // CHECK: %[[SB:.*]] = tt.broadcast %[[SE]] : tensor<128x1xf32> -> tensor<128x128xf32>
  // CHECK: %[[P:.*]] = arith.mulf %[[SB]], %[[Q]] : tensor<128x128xf32>
  // CHECK: %[[OUT:.*]] = arith.truncf %[[P]] : tensor<128x128xf32> to tensor<128x128xbf16>
  // CHECK: tt.return %[[OUT]]
  tt.func @commuted_scale_expand_broadcast(%q: tensor<128x128xi8>, %s: tensor<128xbf16>) -> tensor<128x128xbf16> {
    %qf = arith.sitofp %q : tensor<128x128xi8> to tensor<128x128xbf16>
    %se = tt.expand_dims %s {axis = 1 : i32} : tensor<128xbf16> -> tensor<128x1xbf16>
    %sb = tt.broadcast %se : tensor<128x1xbf16> -> tensor<128x128xbf16>
    %out = arith.mulf %sb, %qf : tensor<128x128xbf16>
    tt.return %out : tensor<128x128xbf16>
  }

  // CHECK-LABEL: tt.func @unsigned_byte_reshaped
  // CHECK-NOT: arith.uitofp {{.*}} to tensor<256xbf16>
  // CHECK-DAG: %[[Q:.*]] = arith.uitofp %arg0 : tensor<256xi8> to tensor<256xf32>
  // CHECK-DAG: %[[QR:.*]] = tt.reshape %[[Q]] : tensor<256xf32> -> tensor<16x16xf32>
  // CHECK-DAG: %[[S:.*]] = arith.extf %arg1 : tensor<16x1xbf16> to tensor<16x1xf32>
  // CHECK: %[[SB:.*]] = tt.broadcast %[[S]] : tensor<16x1xf32> -> tensor<16x16xf32>
  // CHECK: %[[P:.*]] = arith.mulf %[[QR]], %[[SB]] : tensor<16x16xf32>
  // CHECK: %[[OUT:.*]] = arith.truncf %[[P]] : tensor<16x16xf32> to tensor<16x16xbf16>
  // CHECK: tt.return %[[OUT]]
  tt.func @unsigned_byte_reshaped(%q: tensor<256xi8>, %s: tensor<16x1xbf16>) -> tensor<16x16xbf16> {
    %qf = arith.uitofp %q : tensor<256xi8> to tensor<256xbf16>
    %qr = tt.reshape %qf : tensor<256xbf16> -> tensor<16x16xbf16>
    %sb = tt.broadcast %s : tensor<16x1xbf16> -> tensor<16x16xbf16>
    %out = arith.mulf %qr, %sb : tensor<16x16xbf16>
    tt.return %out : tensor<16x16xbf16>
  }

  // CHECK-LABEL: tt.func @splat_scalar_byte_and_scale
  // CHECK-DAG: %[[Q:.*]] = arith.sitofp %arg0 : i8 to f32
  // CHECK-DAG: %[[QS:.*]] = tt.splat %[[Q]] : f32 -> tensor<64xf32>
  // CHECK-DAG: %[[S:.*]] = arith.extf %arg1 : bf16 to f32
  // CHECK-DAG: %[[SS:.*]] = tt.splat %[[S]] : f32 -> tensor<64xf32>
  // CHECK: %[[P:.*]] = arith.mulf %[[QS]], %[[SS]] : tensor<64xf32>
  // CHECK: %[[OUT:.*]] = arith.truncf %[[P]] : tensor<64xf32> to tensor<64xbf16>
  // CHECK: tt.return %[[OUT]]
  tt.func @splat_scalar_byte_and_scale(%q: i8, %s: bf16) -> tensor<64xbf16> {
    %qf = arith.sitofp %q : i8 to bf16
    %qs = tt.splat %qf : bf16 -> tensor<64xbf16>
    %ss = tt.splat %s : bf16 -> tensor<64xbf16>
    %out = arith.mulf %qs, %ss : tensor<64xbf16>
    tt.return %out : tensor<64xbf16>
  }

  // CHECK-LABEL: tt.func @self_and_multi_use
  // CHECK: %[[Q:.*]] = arith.sitofp %arg0 : tensor<64xi8> to tensor<64xf32>
  // CHECK: %[[QBF:.*]] = arith.truncf %[[Q]] : tensor<64xf32> to tensor<64xbf16>
  // CHECK-NOT: arith.sitofp
  // CHECK: %[[SQ:.*]] = arith.mulf %[[Q]], %[[Q]] : tensor<64xf32>
  // CHECK: %[[SQBF:.*]] = arith.truncf %[[SQ]] : tensor<64xf32> to tensor<64xbf16>
  // CHECK: %[[S:.*]] = arith.extf %arg1 : tensor<64xbf16> to tensor<64xf32>
  // CHECK: %[[SC:.*]] = arith.mulf %[[Q]], %[[S]] : tensor<64xf32>
  // CHECK: %[[SCBF:.*]] = arith.truncf %[[SC]] : tensor<64xf32> to tensor<64xbf16>
  // CHECK: tt.return %[[QBF]], %[[SQBF]], %[[SCBF]]
  tt.func @self_and_multi_use(%q: tensor<64xi8>, %s: tensor<64xbf16>) -> (tensor<64xbf16>, tensor<64xbf16>, tensor<64xbf16>) {
    %qf = arith.sitofp %q : tensor<64xi8> to tensor<64xbf16>
    %sq = arith.mulf %qf, %qf : tensor<64xbf16>
    %sc = arith.mulf %qf, %s : tensor<64xbf16>
    tt.return %qf, %sq, %sc : tensor<64xbf16>, tensor<64xbf16>, tensor<64xbf16>
  }

  // Preserve BF16 rounding on both a truncated scale operand and the final product.
  // CHECK-LABEL: tt.func @preserves_scale_and_product_rounding
  // CHECK: %[[Q:.*]] = arith.sitofp %arg0 : tensor<64xi8> to tensor<64xf32>
  // CHECK: %[[SBF:.*]] = arith.truncf %arg1 : tensor<64xf32> to tensor<64xbf16>
  // CHECK: %[[SF32:.*]] = arith.extf %[[SBF]] : tensor<64xbf16> to tensor<64xf32>
  // CHECK: %[[P:.*]] = arith.mulf %[[Q]], %[[SF32]] : tensor<64xf32>
  // CHECK: %[[PBF:.*]] = arith.truncf %[[P]] : tensor<64xf32> to tensor<64xbf16>
  // CHECK: %[[OUT:.*]] = arith.extf %[[PBF]] : tensor<64xbf16> to tensor<64xf32>
  // CHECK: tt.return %[[OUT]]
  tt.func @preserves_scale_and_product_rounding(%q: tensor<64xi8>, %s_f32: tensor<64xf32>) -> tensor<64xf32> {
    %qf = arith.sitofp %q : tensor<64xi8> to tensor<64xbf16>
    %sbf = arith.truncf %s_f32 : tensor<64xf32> to tensor<64xbf16>
    %p = arith.mulf %qf, %sbf : tensor<64xbf16>
    %out = arith.extf %p : tensor<64xbf16> to tensor<64xf32>
    tt.return %out : tensor<64xf32>
  }

  // Negative: 16-bit integers are not exact in BF16 (e.g., 257 rounds to 256).
  // CHECK-LABEL: tt.func @i16_not_promoted
  // CHECK: %[[Q:.*]] = arith.sitofp %arg0 : tensor<64xi16> to tensor<64xbf16>
  // CHECK: %[[OUT:.*]] = arith.mulf %[[Q]], %arg1 : tensor<64xbf16>
  // CHECK-NOT: arith.truncf
  // CHECK: tt.return %[[OUT]]
  tt.func @i16_not_promoted(%q: tensor<64xi16>, %s: tensor<64xbf16>) -> tensor<64xbf16> {
    %qf = arith.sitofp %q : tensor<64xi16> to tensor<64xbf16>
    %out = arith.mulf %qf, %s : tensor<64xbf16>
    tt.return %out : tensor<64xbf16>
  }

  // Negative: plain BF16 multiply without a byte cast is left untouched.
  // CHECK-LABEL: tt.func @plain_bf16_untouched
  // CHECK: %[[OUT:.*]] = arith.mulf %arg0, %arg1 : tensor<64xbf16>
  // CHECK-NOT: arith.truncf
  // CHECK: tt.return %[[OUT]]
  tt.func @plain_bf16_untouched(%a: tensor<64xbf16>, %b: tensor<64xbf16>) -> tensor<64xbf16> {
    %out = arith.mulf %a, %b : tensor<64xbf16>
    tt.return %out : tensor<64xbf16>
  }
}
