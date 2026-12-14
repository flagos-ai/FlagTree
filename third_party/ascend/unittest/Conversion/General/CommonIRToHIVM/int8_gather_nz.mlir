// SPDX-License-Identifier: MIT
// RUN: triton-opt %s --commonir-to-hivm -verify-diagnostics

tt.func @invalid_gather_reshape(%src: !tt.ptr<tensor<32x64xi8>>, %indices: !tt.ptr<tensor<32x1xi32>>,
                                %init: tensor<32x64xi8>, %acc: tensor<2x2x16x16xi32>) -> tensor<2x2x16x16xi32> {
  %m = arith.constant 32 : index
  %k = arith.constant 64 : index
  %rows = arith.constant 32 : i64
  %cols = arith.constant 64 : i64
  %clear = arith.constant true
  %a = hivm.hir.custom {hivm.pipe = #hivm.pipe<PIPE_MTE2>, hivm.tcore_type = #hivm.tcore_type<CUBE>,
                       hivm.vf_mode = #hivm.vf_mode<SIMD>, symbol = "custom_gather_gm_to_l1_i8"}
        "gather_gm_to_l1" ins(%src, %indices, %rows, %cols : !tt.ptr<tensor<32x64xi8>>, !tt.ptr<tensor<32x1xi32>>, i64, i64)
        outs(%init : tensor<32x64xi8>) -> tensor<32x64xi8>
  %nz = tt.reshape %a : tensor<32x64xi8> -> tensor<2x2x16x32xi8>
  // expected-error@+1 {{pass a packed 4D L1 buffer to gather_gm_to_l1}}
  %c = hivm.hir.mmadL1 {b_transpose} ins(%nz, %nz, %clear, %m, %k, %m : tensor<2x2x16x32xi8>, tensor<2x2x16x32xi8>, i1, index, index, index)
       outs(%acc : tensor<2x2x16x16xi32>) -> tensor<2x2x16x16xi32>
  tt.return %c : tensor<2x2x16x16xi32>
}
