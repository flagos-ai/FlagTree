// Copyright 2025-     FlagOS Contributors
// SPDX-License-Identifier: MIT
// RUN: triton-opt --ev-fix-bitcast-ptr-analysis -split-input-file %s | FileCheck %s

// Swapping tt.broadcast and tt.addptr must preserve tt.load's mask, other, and
// MLIR Properties (cache, evict, isVolatile).
// CHECK-LABEL: tt.func public @broadcast_addptr_masked_load
// CHECK: %[[BCPTR:.*]] = tt.broadcast %[[PTR:.*]] : tensor<1x4x!tt.ptr<f32>> -> tensor<2x4x!tt.ptr<f32>>
// CHECK: %[[BCOFF:.*]] = tt.broadcast %[[OFF:.*]] : tensor<1x4xi32> -> tensor<2x4xi32>
// CHECK: %[[NEWPTR:.*]] = tt.addptr %[[BCPTR]], %[[BCOFF]] : tensor<2x4x!tt.ptr<f32>>, tensor<2x4xi32>
// CHECK: tt.load %[[NEWPTR]], %arg1, %arg2 cacheModifier = ca evictionPolicy = evict_first : tensor<2x4x!tt.ptr<f32>>
module {
  tt.func public @broadcast_addptr_masked_load(%base: !tt.ptr<f32>, %mask: tensor<2x4xi1>, %other: tensor<2x4xf32>) -> tensor<2x4xf32> {
    %splat = tt.splat %base : !tt.ptr<f32> -> tensor<1x4x!tt.ptr<f32>>
    %range = tt.make_range {start = 0 : i32, end = 4 : i32} : tensor<4xi32>
    %off = tt.expand_dims %range {axis = 0 : i32} : tensor<4xi32> -> tensor<1x4xi32>
    %add = tt.addptr %splat, %off : tensor<1x4x!tt.ptr<f32>>, tensor<1x4xi32>
    %bc = tt.broadcast %add : tensor<1x4x!tt.ptr<f32>> -> tensor<2x4x!tt.ptr<f32>>
    %val = tt.load %bc, %mask, %other cacheModifier = ca evictionPolicy = evict_first : tensor<2x4x!tt.ptr<f32>>
    tt.return %val : tensor<2x4xf32>
  }
}

// -----

// Unmasked volatile loads also retain isVolatile without synthesizing mask/other.
// CHECK-LABEL: tt.func public @broadcast_addptr_volatile_unmasked
// CHECK: %[[NEWPTR:.*]] = tt.addptr
// CHECK: tt.load %[[NEWPTR]] {isVolatile = true} : tensor<2x4x!tt.ptr<f32>>
module {
  tt.func public @broadcast_addptr_volatile_unmasked(%base: !tt.ptr<f32>) -> tensor<2x4xf32> {
    %splat = tt.splat %base : !tt.ptr<f32> -> tensor<1x4x!tt.ptr<f32>>
    %range = tt.make_range {start = 0 : i32, end = 4 : i32} : tensor<4xi32>
    %off = tt.expand_dims %range {axis = 0 : i32} : tensor<4xi32> -> tensor<1x4xi32>
    %add = tt.addptr %splat, %off : tensor<1x4x!tt.ptr<f32>>, tensor<1x4xi32>
    %bc = tt.broadcast %add : tensor<1x4x!tt.ptr<f32>> -> tensor<2x4x!tt.ptr<f32>>
    %val = tt.load %bc {isVolatile = true} : tensor<2x4x!tt.ptr<f32>>
    tt.return %val : tensor<2x4xf32>
  }
}
