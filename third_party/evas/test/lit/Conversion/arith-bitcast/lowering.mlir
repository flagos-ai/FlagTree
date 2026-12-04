// Copyright 2025-     FlagOS Contributors
// SPDX-License-Identifier: MIT
// RUN: triton-opt --evas-triton-arith-to-linalg -split-input-file %s | FileCheck %s --implicit-check-not=linalg.generic

// CHECK-LABEL: @scale_decode
// CHECK: kernel.cast
// CHECK: kernel.shift_left
// CHECK: kernel.bitcast
// CHECK-NOT: kernel.cast
module {
  tt.func public @scale_decode(%x: tensor<16xi8>) -> tensor<16xf32> {
    %shift = arith.constant dense<23> : tensor<16xi32>
    %wide = arith.extui %x : tensor<16xi8> to tensor<16xi32>
    %bits = arith.shli %wide, %shift : tensor<16xi32>
    %scale = tt.bitcast %bits : tensor<16xi32> -> tensor<16xf32>
    tt.return %scale : tensor<16xf32>
  }
}

// -----

// CHECK-LABEL: @fp8_bits
// CHECK-COUNT-2: kernel.bitcast
module {
  tt.func public @fp8_bits(%x: tensor<2x16xi8>) -> (tensor<2x16xf8E4M3FN>, tensor<2x16xf8E5M2>) {
    %e4 = tt.bitcast %x : tensor<2x16xi8> -> tensor<2x16xf8E4M3FN>
    %e5 = tt.bitcast %x : tensor<2x16xi8> -> tensor<2x16xf8E5M2>
    tt.return %e4, %e5 : tensor<2x16xf8E4M3FN>, tensor<2x16xf8E5M2>
  }
}

// -----

// CHECK-LABEL: @arith_bits
// CHECK-COUNT-2: kernel.bitcast
// CHECK: emitc.call_opaque "__evas_bitcast_i32_f32"
module {
  tt.func public @arith_bits(%x: tensor<16xf32>, %y: tensor<16xi16>, %scalar: i32) -> (tensor<16xi32>, tensor<16xbf16>, f32) {
    %i = arith.bitcast %x : tensor<16xf32> to tensor<16xi32>
    %b = arith.bitcast %y : tensor<16xi16> to tensor<16xbf16>
    %f = arith.bitcast %scalar : i32 to f32
    tt.return %i, %b, %f : tensor<16xi32>, tensor<16xbf16>, f32
  }
}

// -----

// CHECK-LABEL: @pointer_bits
// CHECK-NOT: kernel.bitcast
// CHECK: tt.bitcast {{.*}} : !tt.ptr<i8> -> !tt.ptr<bf16>
module {
  tt.func public @pointer_bits(%ptr: !tt.ptr<i8>) -> !tt.ptr<bf16> {
    %cast = tt.bitcast %ptr : !tt.ptr<i8> -> !tt.ptr<bf16>
    tt.return %cast : !tt.ptr<bf16>
  }
}

// -----

// CHECK-LABEL: @dynamic_bits
// CHECK: tensor.dim
// CHECK: tensor.empty(%{{.*}}) : tensor<?xf32>
// CHECK: kernel.bitcast
module {
  tt.func public @dynamic_bits(%x: tensor<?xi32>) -> tensor<?xf32> {
    %f = arith.bitcast %x : tensor<?xi32> to tensor<?xf32>
    tt.return %f : tensor<?xf32>
  }
}
