// Copyright 2025-     FlagOS Contributors
// SPDX-License-Identifier: MIT
// RUN: triton-opt --ev-normalize-triton-patterns -split-input-file %s | FileCheck %s --check-prefix=NORM --implicit-check-not=scf.if

// Test the standalone --ev-normalize-triton-patterns pass on conditional
// gather loops.

// Each die loads its own runtime length and processes ceil(length / 4) tiles.
// Length loads, masked gathers, computation and output stores stay conditional;
// no numerical results cross from one die branch to the other.
// NORM-LABEL: tt.func @conditional_gather(
// NORM-SAME: %[[COND:[a-zA-Z0-9_]+]]: i1, %[[BASE0:[a-zA-Z0-9_]+]]: !tt.ptr<f32>, %[[BASE1:[a-zA-Z0-9_]+]]: !tt.ptr<f32>, %[[LEN0:[a-zA-Z0-9_]+]]: !tt.ptr<i32>, %[[LEN1:[a-zA-Z0-9_]+]]: !tt.ptr<i32>, %{{.*}}: !tt.ptr<i32>, %[[OUT0:[a-zA-Z0-9_]+]]: !tt.ptr<f32>, %[[OUT1:[a-zA-Z0-9_]+]]: !tt.ptr<f32>
// NORM-DAG: %[[ZERO:.*]] = arith.constant 0 : index
// NORM-DAG: %[[ONE:.*]] = arith.constant 1 : index
// NORM: %[[THEN_UPPER:.*]] = arith.select %[[COND]], %[[ONE]], %[[ZERO]] : index
// NORM: scf.for {{.*}} = %[[ZERO]] to %[[THEN_UPPER]] step %[[ONE]] {
// NORM: %[[LENGTH0:.*]] = tt.load %[[LEN0]]
// NORM: %[[ROUND0:.*]] = arith.addi %[[LENGTH0]], {{.*}} : i32
// NORM: %[[COUNT0:.*]] = arith.divsi %[[ROUND0]], {{.*}} : i32
// NORM: scf.for {{.*}} to %[[COUNT0]] {{.*}} {
// NORM: %[[SPLAT0:.*]] = tt.splat %[[BASE0]]
// NORM: %[[PTR0:.*]] = tt.addptr %[[SPLAT0]], %[[OFFSETS0:.*]] :
// NORM: %[[MASK0:.*]] = arith.cmpi slt, %[[OFFSETS0]],
// NORM: %[[VALUE0:.*]] = tt.load %[[PTR0]], %[[MASK0]],
// NORM: %[[SCALED0:.*]] = arith.mulf %[[VALUE0]],
// NORM: %[[OUT_BASE0:.*]] = tt.splat %[[OUT0]]
// NORM: %[[OUT_PTR0:.*]] = tt.addptr %[[OUT_BASE0]],
// NORM: %[[STORE_MASK0:.*]] = arith.cmpi slt,
// NORM: tt.store %[[OUT_PTR0]], %[[SCALED0]], %[[STORE_MASK0]]
// NORM-NEXT: }
// NORM-NEXT: }
// NORM: %[[ELSE_UPPER:.*]] = arith.select %[[COND]], %[[ZERO]], %[[ONE]] : index
// NORM: scf.for {{.*}} = %[[ZERO]] to %[[ELSE_UPPER]] step %[[ONE]] {
// NORM: %[[LENGTH1:.*]] = tt.load %[[LEN1]]
// NORM: %[[ROUND1:.*]] = arith.addi %[[LENGTH1]], {{.*}} : i32
// NORM: %[[COUNT1:.*]] = arith.divsi %[[ROUND1]], {{.*}} : i32
// NORM: scf.for {{.*}} to %[[COUNT1]] {{.*}} {
// NORM: %[[SPLAT1:.*]] = tt.splat %[[BASE1]]
// NORM: %[[PTR1:.*]] = tt.addptr %[[SPLAT1]], %[[OFFSETS1:.*]] :
// NORM: %[[MASK1:.*]] = arith.cmpi slt, %[[OFFSETS1]],
// NORM: %[[VALUE1:.*]] = tt.load %[[PTR1]], %[[MASK1]],
// NORM: %[[SCALED1:.*]] = arith.mulf %[[VALUE1]],
// NORM: %[[OUT_BASE1:.*]] = tt.splat %[[OUT1]]
// NORM: %[[OUT_PTR1:.*]] = tt.addptr %[[OUT_BASE1]],
// NORM: %[[STORE_MASK1:.*]] = arith.cmpi slt,
// NORM: tt.store %[[OUT_PTR1]], %[[SCALED1]], %[[STORE_MASK1]]
// NORM-NEXT: }
// NORM-NEXT: }
module {
  tt.func @conditional_gather(%condition: i1, %base0: !tt.ptr<f32>,
                              %base1: !tt.ptr<f32>, %length0: !tt.ptr<i32>,
                              %length1: !tt.ptr<i32>, %ids: !tt.ptr<i32>,
                              %out0: !tt.ptr<f32>, %out1: !tt.ptr<f32>) {
    %range = tt.make_range {start = 0 : i32, end = 4 : i32} : tensor<4xi32>
    %ids_base = tt.splat %ids : !tt.ptr<i32> -> tensor<4x!tt.ptr<i32>>
    %ids_ptr = tt.addptr %ids_base, %range : tensor<4x!tt.ptr<i32>>, tensor<4xi32>
    %offsets = tt.load %ids_ptr : tensor<4x!tt.ptr<i32>>
    %zero = arith.constant 0 : i32
    %one = arith.constant 1 : i32
    %three = arith.constant 3 : i32
    %four = arith.constant 4 : i32
    %other = arith.constant dense<0.0> : tensor<4xf32>
    %scale = arith.constant dense<2.0> : tensor<4xf32>
    scf.if %condition {
      %length = tt.load %length0 : !tt.ptr<i32>
      %rounded = arith.addi %length, %three : i32
      %count = arith.divsi %rounded, %four : i32
      %limit = tt.splat %length : i32 -> tensor<4xi32>
      scf.for %tile = %zero to %count step %one : i32 {
        %start = arith.muli %tile, %four : i32
        %starts = tt.splat %start : i32 -> tensor<4xi32>
        %indices = arith.addi %offsets, %starts : tensor<4xi32>
        %base = tt.splat %base0 : !tt.ptr<f32> -> tensor<4x!tt.ptr<f32>>
        %ptr = tt.addptr %base, %indices : tensor<4x!tt.ptr<f32>>, tensor<4xi32>
        %mask = arith.cmpi slt, %indices, %limit : tensor<4xi32>
        %value = tt.load %ptr, %mask, %other : tensor<4x!tt.ptr<f32>>
        %scaled = arith.mulf %value, %scale : tensor<4xf32>
        %positions = arith.addi %range, %starts : tensor<4xi32>
        %out_base = tt.splat %out0 : !tt.ptr<f32> -> tensor<4x!tt.ptr<f32>>
        %out_ptr = tt.addptr %out_base, %positions : tensor<4x!tt.ptr<f32>>, tensor<4xi32>
        %store_mask = arith.cmpi slt, %positions, %limit : tensor<4xi32>
        tt.store %out_ptr, %scaled, %store_mask : tensor<4x!tt.ptr<f32>>
      }
    } else {
      %length = tt.load %length1 : !tt.ptr<i32>
      %rounded = arith.addi %length, %three : i32
      %count = arith.divsi %rounded, %four : i32
      %limit = tt.splat %length : i32 -> tensor<4xi32>
      scf.for %tile = %zero to %count step %one : i32 {
        %start = arith.muli %tile, %four : i32
        %starts = tt.splat %start : i32 -> tensor<4xi32>
        %indices = arith.addi %offsets, %starts : tensor<4xi32>
        %base = tt.splat %base1 : !tt.ptr<f32> -> tensor<4x!tt.ptr<f32>>
        %ptr = tt.addptr %base, %indices : tensor<4x!tt.ptr<f32>>, tensor<4xi32>
        %mask = arith.cmpi slt, %indices, %limit : tensor<4xi32>
        %value = tt.load %ptr, %mask, %other : tensor<4x!tt.ptr<f32>>
        %scaled = arith.mulf %value, %scale : tensor<4xf32>
        %positions = arith.addi %range, %starts : tensor<4xi32>
        %out_base = tt.splat %out1 : !tt.ptr<f32> -> tensor<4x!tt.ptr<f32>>
        %out_ptr = tt.addptr %out_base, %positions : tensor<4x!tt.ptr<f32>>, tensor<4xi32>
        %store_mask = arith.cmpi slt, %positions, %limit : tensor<4xi32>
        tt.store %out_ptr, %scaled, %store_mask : tensor<4x!tt.ptr<f32>>
      }
    }
    tt.return
  }
}

// -----

// Nested void branches retain their gathers and stores inside the outer branch.
// NORM-LABEL: tt.func @nested_gather
// NORM: scf.for
// NORM: scf.for
// NORM: tt.load
// NORM: tt.store
// NORM-NEXT: }
// NORM: scf.for
// NORM: tt.load
// NORM: tt.store
// NORM-NEXT: }
// NORM-NEXT: }
// NORM: scf.for
// NORM: tt.load
// NORM: tt.store
// NORM-NEXT: }
module {
  tt.func @nested_gather(%outer: i1, %inner: i1, %base0: !tt.ptr<f32>,
                         %base1: !tt.ptr<f32>, %base2: !tt.ptr<f32>,
                         %ids: !tt.ptr<i32>, %out: !tt.ptr<f32>) {
    %range = tt.make_range {start = 0 : i32, end = 4 : i32} : tensor<4xi32>
    %ids_base = tt.splat %ids : !tt.ptr<i32> -> tensor<4x!tt.ptr<i32>>
    %ids_ptr = tt.addptr %ids_base, %range : tensor<4x!tt.ptr<i32>>, tensor<4xi32>
    %offsets = tt.load %ids_ptr : tensor<4x!tt.ptr<i32>>
    %one = arith.constant dense<1.0> : tensor<4xf32>
    %out_base = tt.splat %out : !tt.ptr<f32> -> tensor<4x!tt.ptr<f32>>
    %out_ptr = tt.addptr %out_base, %range : tensor<4x!tt.ptr<f32>>, tensor<4xi32>
    scf.if %outer {
      scf.if %inner {
        %base = tt.splat %base0 : !tt.ptr<f32> -> tensor<4x!tt.ptr<f32>>
        %ptr = tt.addptr %base, %offsets : tensor<4x!tt.ptr<f32>>, tensor<4xi32>
        %value = tt.load %ptr : tensor<4x!tt.ptr<f32>>
        %next = arith.addf %value, %one : tensor<4xf32>
        tt.store %out_ptr, %next : tensor<4x!tt.ptr<f32>>
      } else {
        %base = tt.splat %base1 : !tt.ptr<f32> -> tensor<4x!tt.ptr<f32>>
        %ptr = tt.addptr %base, %offsets : tensor<4x!tt.ptr<f32>>, tensor<4xi32>
        %value = tt.load %ptr : tensor<4x!tt.ptr<f32>>
        %next = arith.addf %value, %one : tensor<4xf32>
        tt.store %out_ptr, %next : tensor<4x!tt.ptr<f32>>
      }
    } else {
      %base = tt.splat %base2 : !tt.ptr<f32> -> tensor<4x!tt.ptr<f32>>
      %ptr = tt.addptr %base, %offsets : tensor<4x!tt.ptr<f32>>, tensor<4xi32>
      %value = tt.load %ptr : tensor<4x!tt.ptr<f32>>
      %next = arith.addf %value, %one : tensor<4xf32>
      tt.store %out_ptr, %next : tensor<4x!tt.ptr<f32>>
    }
    tt.return
  }
}

// -----

// Standalone normalization also rewrites structured pointer branches into loops.
// NORM-LABEL: tt.func @structured_if
// NORM: scf.for
// NORM: tt.load
// NORM: tt.store
// NORM: scf.for
// NORM: tt.load
// NORM: tt.store
module {
  tt.func @structured_if(%condition: i1, %input0: !tt.ptr<f32>,
                         %input1: !tt.ptr<f32>, %out0: !tt.ptr<f32>,
                         %out1: !tt.ptr<f32>) {
    %range = tt.make_range {start = 0 : i32, end = 4 : i32} : tensor<4xi32>
    scf.if %condition {
      %base = tt.splat %input0 : !tt.ptr<f32> -> tensor<4x!tt.ptr<f32>>
      %ptr = tt.addptr %base, %range : tensor<4x!tt.ptr<f32>>, tensor<4xi32>
      %value = tt.load %ptr : tensor<4x!tt.ptr<f32>>
      %out = tt.splat %out0 : !tt.ptr<f32> -> tensor<4x!tt.ptr<f32>>
      %dst = tt.addptr %out, %range : tensor<4x!tt.ptr<f32>>, tensor<4xi32>
      tt.store %dst, %value : tensor<4x!tt.ptr<f32>>
    } else {
      %base = tt.splat %input1 : !tt.ptr<f32> -> tensor<4x!tt.ptr<f32>>
      %ptr = tt.addptr %base, %range : tensor<4x!tt.ptr<f32>>, tensor<4xi32>
      %value = tt.load %ptr : tensor<4x!tt.ptr<f32>>
      %out = tt.splat %out1 : !tt.ptr<f32> -> tensor<4x!tt.ptr<f32>>
      %dst = tt.addptr %out, %range : tensor<4x!tt.ptr<f32>>, tensor<4xi32>
      tt.store %dst, %value : tensor<4x!tt.ptr<f32>>
    }
    tt.return
  }
}
