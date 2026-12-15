// Copyright 2025-     FlagOS Contributors
// SPDX-License-Identifier: MIT
// RUN: triton-opt --ev-fix-bitcast-ptr-analysis -split-input-file %s | FileCheck %s

// Non-i8 bitcasts of !tt.ptr<i1> arguments must NOT be erased as redundant.
// CHECK-LABEL: tt.func public @preserve_non_i8_bitcast(%arg0: !tt.ptr<i8>)
// CHECK: %[[CAST:.*]] = builtin.unrealized_conversion_cast %arg0 : !tt.ptr<i8> to !tt.ptr<i1>
// CHECK: %[[FP:.*]] = tt.bitcast %[[CAST]] : !tt.ptr<i1> -> !tt.ptr<f32>
// CHECK: tt.load %[[FP]] : !tt.ptr<f32>
module {
  tt.func public @preserve_non_i8_bitcast(%p: !tt.ptr<i1>) -> f32 {
    %fp = tt.bitcast %p : !tt.ptr<i1> -> !tt.ptr<f32>
    %v = tt.load %fp : !tt.ptr<f32>
    tt.return %v : f32
  }
}

// -----

// Redundant !tt.ptr<i1> -> !tt.ptr<i8> bitcasts through expand_dims are folded.
// CHECK-LABEL: tt.func public @fold_i8_bitcast_through_expand(%arg0: !tt.ptr<i8>)
// CHECK: tt.splat %arg0 : !tt.ptr<i8> -> tensor<4x!tt.ptr<i8>>
// CHECK: tt.expand_dims {{.*}} : tensor<4x!tt.ptr<i8>> -> tensor<1x4x!tt.ptr<i8>>
// CHECK-NOT: tt.bitcast
// CHECK: tt.load {{.*}} : tensor<1x4x!tt.ptr<i8>>
module {
  tt.func public @fold_i8_bitcast_through_expand(%p: !tt.ptr<i1>) -> tensor<1x4xi8> {
    %s = tt.splat %p : !tt.ptr<i1> -> tensor<4x!tt.ptr<i1>>
    %e = tt.expand_dims %s {axis = 0 : i32} : tensor<4x!tt.ptr<i1>> -> tensor<1x4x!tt.ptr<i1>>
    %b = tt.bitcast %e : tensor<1x4x!tt.ptr<i1>> -> tensor<1x4x!tt.ptr<i8>>
    %v = tt.load %b : tensor<1x4x!tt.ptr<i8>>
    tt.return %v : tensor<1x4xi8>
  }
}

// -----

// Private/internally-called helpers keep their !tt.ptr<i1> ABI intact.
// CHECK-LABEL: tt.func private @helper(%arg0: !tt.ptr<i1>)
// CHECK-LABEL: tt.func public @caller(%arg0: !tt.ptr<i8>)
// CHECK: builtin.unrealized_conversion_cast %arg0 : !tt.ptr<i8> to !tt.ptr<i1>
// CHECK: tt.call @helper
module {
  tt.func private @helper(%p: !tt.ptr<i1>) {
    tt.return
  }
  tt.func public @caller(%p: !tt.ptr<i1>) {
    tt.call @helper(%p) : (!tt.ptr<i1>) -> ()
    tt.return
  }
}

// -----

// Boolean pointer rewriting propagates through tt.trans and tt.reshape before
// folding a redundant i8 bitcast.
// CHECK-LABEL: tt.func public @fold_through_trans_and_reshape(%arg0: !tt.ptr<i8>)
// CHECK: tt.trans {{.*}} : tensor<2x4x!tt.ptr<i8>> -> tensor<4x2x!tt.ptr<i8>>
// CHECK: tt.reshape {{.*}} : tensor<4x2x!tt.ptr<i8>> -> tensor<8x!tt.ptr<i8>>
// CHECK-NOT: tt.bitcast
// CHECK: tt.load {{.*}} : tensor<8x!tt.ptr<i8>>
module {
  tt.func public @fold_through_trans_and_reshape(%p: !tt.ptr<i1>) -> tensor<8xi8> {
    %s = tt.splat %p : !tt.ptr<i1> -> tensor<2x4x!tt.ptr<i1>>
    %t = tt.trans %s {order = array<i32: 1, 0>} : tensor<2x4x!tt.ptr<i1>> -> tensor<4x2x!tt.ptr<i1>>
    %r = tt.reshape %t : tensor<4x2x!tt.ptr<i1>> -> tensor<8x!tt.ptr<i1>>
    %b = tt.bitcast %r : tensor<8x!tt.ptr<i1>> -> tensor<8x!tt.ptr<i8>>
    %v = tt.load %b : tensor<8x!tt.ptr<i8>>
    tt.return %v : tensor<8xi8>
  }
}

// -----

// External declarations and internally-called public functions retain !tt.ptr<i1>.
// CHECK-LABEL: tt.func private @ext(!tt.ptr<i1>)
// CHECK-LABEL: tt.func public @called_public(%arg0: !tt.ptr<i1>)
// CHECK-LABEL: tt.func public @top_entry(%arg0: !tt.ptr<i8>)
// CHECK: builtin.unrealized_conversion_cast %arg0 : !tt.ptr<i8> to !tt.ptr<i1>
// CHECK: tt.call @called_public
module {
  tt.func private @ext(!tt.ptr<i1>)
  tt.func public @called_public(%p: !tt.ptr<i1>) {
    tt.call @ext(%p) : (!tt.ptr<i1>) -> ()
    tt.return
  }
  tt.func public @top_entry(%p: !tt.ptr<i1>) {
    tt.call @called_public(%p) : (!tt.ptr<i1>) -> ()
    tt.return
  }
}
