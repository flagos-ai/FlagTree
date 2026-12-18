// Copyright 2025-     FlagOS Contributors
// SPDX-License-Identifier: MIT
// RUN: triton-opt --expand-tt-ops -split-input-file %s | FileCheck %s

// CHECK-LABEL: tt.func @reduce_scalar
// CHECK: tensor.expand_shape
// CHECK: "tt.reduce"
// CHECK: }) : (tensor<128x1xf32>) -> tensor<1xf32>
// CHECK: arith.addf
// CHECK-SAME: tensor<1xf32>
// CHECK: tt.broadcast
// CHECK-SAME: tensor<1xf32> -> tensor<128xf32>
// CHECK: tt.store
// CHECK-SAME: tensor<128x!tt.ptr<f32>>
module {
  tt.func @reduce_scalar(%arg0: tensor<128xf32>, %arg1: !tt.ptr<f32>) {
    %cst = arith.constant 1.0 : f32
    %0 = "tt.reduce"(%arg0) ({
    ^bb0(%arg2: f32, %arg3: f32):
      %1 = arith.addf %arg2, %arg3 : f32
      tt.reduce.return %1 : f32
    }) {axis = 0 : i32} : (tensor<128xf32>) -> f32
    %2 = arith.addf %0, %cst : f32
    %3 = tt.splat %2 : f32 -> tensor<128xf32>
    %4 = tt.splat %arg1 : !tt.ptr<f32> -> tensor<128x!tt.ptr<f32>>
    tt.store %4, %3 : tensor<128x!tt.ptr<f32>>
    tt.return
  }
}

// -----

// CHECK-LABEL: tt.func @reduce_extract
// CHECK: tensor.expand_shape
// CHECK: "tt.reduce"
// CHECK: }) : (tensor<128x1xf32>) -> tensor<1xf32>
// CHECK-NOT: tensor.extract
// CHECK: tt.broadcast
// CHECK-SAME: tensor<1xf32> -> tensor<128xf32>
// CHECK: tt.store
module {
  tt.func @reduce_extract(%arg0: tensor<128xf32>, %arg1: !tt.ptr<f32>) {
    %c0 = arith.constant 0 : index
    %0 = "tt.reduce"(%arg0) ({
    ^bb0(%arg2: f32, %arg3: f32):
      %1 = arith.addf %arg2, %arg3 : f32
      tt.reduce.return %1 : f32
    }) {axis = 0 : i32} : (tensor<128xf32>) -> f32
    %2 = tt.splat %0 : f32 -> tensor<1xf32>
    %3 = tensor.extract %2[%c0] : tensor<1xf32>
    %4 = tt.splat %3 : f32 -> tensor<128xf32>
    %5 = tt.splat %arg1 : !tt.ptr<f32> -> tensor<128x!tt.ptr<f32>>
    tt.store %5, %4 : tensor<128x!tt.ptr<f32>>
    tt.return
  }
}

// -----

// CHECK-LABEL: tt.func @reduce_cast
// CHECK: tensor.expand_shape
// CHECK: "tt.reduce"
// CHECK: }) : (tensor<128x1xf32>) -> tensor<1xf32>
// CHECK: arith.fptosi
// CHECK-SAME: tensor<1xf32> to tensor<1xi32>
// CHECK: tt.broadcast
// CHECK-SAME: tensor<1xi32> -> tensor<128xi32>
// CHECK: tt.store
module {
  tt.func @reduce_cast(%arg0: tensor<128xf32>, %arg1: !tt.ptr<i32>) {
    %0 = "tt.reduce"(%arg0) ({
    ^bb0(%arg2: f32, %arg3: f32):
      %1 = arith.addf %arg2, %arg3 : f32
      tt.reduce.return %1 : f32
    }) {axis = 0 : i32} : (tensor<128xf32>) -> f32
    %2 = arith.fptosi %0 : f32 to i32
    %3 = tt.splat %2 : i32 -> tensor<128xi32>
    %4 = tt.splat %arg1 : !tt.ptr<i32> -> tensor<128x!tt.ptr<i32>>
    tt.store %4, %3 : tensor<128x!tt.ptr<i32>>
    tt.return
  }
}

// -----

// CHECK-LABEL: tt.func @reduce_math
// CHECK: tensor.expand_shape
// CHECK: "tt.reduce"
// CHECK: }) : (tensor<128x1xf32>) -> tensor<1xf32>
// CHECK: math.rsqrt
// CHECK-SAME: tensor<1xf32>
// CHECK: tt.splat
// CHECK-SAME: !tt.ptr<f32> -> tensor<1x!tt.ptr<f32>>
// CHECK: tt.store
// CHECK-SAME: tensor<1x!tt.ptr<f32>>
module {
  tt.func @reduce_math(%arg0: tensor<128xf32>, %ptr: !tt.ptr<f32>) {
    %0 = "tt.reduce"(%arg0) ({
    ^bb0(%arg2: f32, %arg3: f32):
      %1 = arith.addf %arg2, %arg3 : f32
      tt.reduce.return %1 : f32
    }) {axis = 0 : i32} : (tensor<128xf32>) -> f32
    %2 = math.rsqrt %0 : f32
    tt.store %ptr, %2 : !tt.ptr<f32>
    tt.return
  }
}

// -----

// CHECK-LABEL: tt.func @reduce_tt_add
// CHECK: tensor.expand_shape
// CHECK: "tt.reduce"
// CHECK: }) : (tensor<128x1xf32>) -> tensor<1xf32>
// CHECK: "tt.reduce"
// CHECK: }) : (tensor<128x1xf32>) -> tensor<1xf32>
// CHECK: arith.addf
// CHECK-SAME: tensor<1xf32>
// CHECK: tt.splat
// CHECK-SAME: !tt.ptr<f32> -> tensor<1x!tt.ptr<f32>>
// CHECK: tt.store
// CHECK-SAME: tensor<1x!tt.ptr<f32>>
module {
  tt.func @reduce_tt_add(%arg0: tensor<128xf32>, %arg1: tensor<128xf32>, %ptr: !tt.ptr<f32>) {
    %0 = "tt.reduce"(%arg0) ({
    ^bb0(%arg2: f32, %arg3: f32):
      %1 = arith.addf %arg2, %arg3 : f32
      tt.reduce.return %1 : f32
    }) {axis = 0 : i32} : (tensor<128xf32>) -> f32
    %2 = "tt.reduce"(%arg1) ({
    ^bb0(%arg4: f32, %arg5: f32):
      %3 = arith.addf %arg4, %arg5 : f32
      tt.reduce.return %3 : f32
    }) {axis = 0 : i32} : (tensor<128xf32>) -> f32
    %4 = arith.addf %0, %2 : f32
    tt.store %ptr, %4 : !tt.ptr<f32>
    tt.return
  }
}

// -----

// CHECK-LABEL: tt.func @scalar_load
// CHECK: tt.splat
// CHECK-SAME: !tt.ptr<f32> -> tensor<1x!tt.ptr<f32>>
// CHECK: tt.splat
// CHECK-SAME: i32 -> tensor<1xi32>
// CHECK: tt.addptr
// CHECK-SAME: tensor<1x!tt.ptr<f32>>, tensor<1xi32>
// CHECK: tt.load
// CHECK-SAME: tensor<1x!tt.ptr<f32>>
// CHECK: tt.splat
// CHECK-SAME: !tt.ptr<f32> -> tensor<1x!tt.ptr<f32>>
// CHECK: tt.store
// CHECK-SAME: tensor<1x!tt.ptr<f32>>
module {
  tt.func @scalar_load(%base: !tt.ptr<f32>, %idx: i32, %out: !tt.ptr<f32>) {
    %0 = tt.addptr %base, %idx : !tt.ptr<f32>, i32
    %1 = tt.load %0 : !tt.ptr<f32>
    tt.store %out, %1 : !tt.ptr<f32>
    tt.return
  }
}

// -----

// CHECK-LABEL: tt.func @scalar_store
// CHECK: tt.splat
// CHECK-SAME: !tt.ptr<f32> -> tensor<1x!tt.ptr<f32>>
// CHECK: tt.splat
// CHECK-SAME: i32 -> tensor<1xi32>
// CHECK: tt.addptr
// CHECK-SAME: tensor<1x!tt.ptr<f32>>, tensor<1xi32>
// CHECK: tt.splat
// CHECK-SAME: f32 -> tensor<1xf32>
// CHECK: tt.store
// CHECK-SAME: tensor<1x!tt.ptr<f32>>
module {
  tt.func @scalar_store(%base: !tt.ptr<f32>, %idx: i32, %val: f32) {
    %0 = tt.addptr %base, %idx : !tt.ptr<f32>, i32
    tt.store %0, %val : !tt.ptr<f32>
    tt.return
  }
}

// -----

// CHECK-LABEL: tt.func @reduce_store
// CHECK: tensor.expand_shape
// CHECK: "tt.reduce"
// CHECK: }) : (tensor<128x1xf32>) -> tensor<1xf32>
// CHECK: tt.splat
// CHECK-SAME: !tt.ptr<f32> -> tensor<1x!tt.ptr<f32>>
// CHECK: tt.store
// CHECK-SAME: tensor<1x!tt.ptr<f32>>
module {
  tt.func @reduce_store(%arg0: tensor<128xf32>, %arg1: !tt.ptr<f32>) {
    %0 = "tt.reduce"(%arg0) ({
    ^bb0(%arg2: f32, %arg3: f32):
      %1 = arith.addf %arg2, %arg3 : f32
      tt.reduce.return %1 : f32
    }) {axis = 0 : i32} : (tensor<128xf32>) -> f32
    tt.store %arg1, %0 : !tt.ptr<f32>
    tt.return
  }
}

// -----

// CHECK-LABEL: tt.func @reduce_addptr
// CHECK: tensor.expand_shape
// CHECK: "tt.reduce"
// CHECK: }) : (tensor<128x1xi32>) -> tensor<1xi32>
// CHECK: tt.splat
// CHECK-SAME: !tt.ptr<f32> -> tensor<1x!tt.ptr<f32>>
// CHECK: tt.addptr
// CHECK-SAME: tensor<1x!tt.ptr<f32>>, tensor<1xi32>
// CHECK: tt.broadcast
// CHECK-SAME: tensor<1x!tt.ptr<f32>> -> tensor<128x!tt.ptr<f32>>
// CHECK: tt.store
module {
  tt.func @reduce_addptr(%arg0: tensor<128xi32>, %arg1: !tt.ptr<f32>, %arg2: tensor<128xf32>) {
    %0 = "tt.reduce"(%arg0) ({
    ^bb0(%arg3: i32, %arg4: i32):
      %1 = arith.addi %arg3, %arg4 : i32
      tt.reduce.return %1 : i32
    }) {axis = 0 : i32} : (tensor<128xi32>) -> i32
    %2 = tt.addptr %arg1, %0 : !tt.ptr<f32>, i32
    %3 = tt.splat %2 : !tt.ptr<f32> -> tensor<128x!tt.ptr<f32>>
    tt.store %3, %arg2 : tensor<128x!tt.ptr<f32>>
    tt.return
  }
}

// -----

// CHECK-LABEL: tt.func @addptr_splat
// CHECK: tt.splat
// CHECK-SAME: !tt.ptr<f32> -> tensor<1x!tt.ptr<f32>>
// CHECK: tt.addptr
// CHECK-SAME: tensor<1x!tt.ptr<f32>>, tensor<1xi32>
// CHECK: tt.load
// CHECK-SAME: tensor<1x!tt.ptr<f32>>
// CHECK: arith.divf
// CHECK-SAME: tensor<1xf32>
// CHECK: tensor.expand_shape
// CHECK-SAME: tensor<1xf32> into tensor<1x1xf32>
// CHECK: tt.broadcast
// CHECK-SAME: tensor<1x1xf32> -> tensor<1x128xf32>
// CHECK: tt.store
module {
  tt.func @addptr_splat(%arg0: !tt.ptr<f32>, %arg1: !tt.ptr<f32>) {
    %offset0 = arith.constant 1 : i32
    %offset1 = arith.constant dense<128> : tensor<1x128xi32>
    %cst_7 = arith.constant 0.0883883461 : f32

    %alibi_slope = tt.addptr %arg0, %offset0 : !tt.ptr<f32>, i32
    %alibi_slope_15 = tt.load %alibi_slope : !tt.ptr<f32>
    %alibi_slope_16 = arith.divf %alibi_slope_15, %cst_7 : f32
    %bias_55 = tt.splat %alibi_slope_16 : f32 -> tensor<1x128xf32>
    %splat_arg1 = tt.splat %arg1 : !tt.ptr<f32> -> tensor<1x128x!tt.ptr<f32>>
    %output_ptr = tt.addptr %splat_arg1, %offset1 : tensor<1x128x!tt.ptr<f32>>, tensor<1x128xi32>
    tt.store %output_ptr, %bias_55 : tensor<1x128x!tt.ptr<f32>>
    tt.return
  }
}

// -----

// CHECK-LABEL: tt.func @reduce_for
// CHECK: tensor.expand_shape
// CHECK: "tt.reduce"
// CHECK: }) : (tensor<128x1xf32>) -> tensor<1xf32>
// CHECK: scf.for
// CHECK-SAME: -> (tensor<1xf32>)
// CHECK: arith.addf
// CHECK-SAME: tensor<1xf32>
// CHECK: tt.broadcast
// CHECK-SAME: tensor<1xf32> -> tensor<128xf32>
// CHECK: tt.store
module {
  tt.func @reduce_for(%arg0: tensor<128xf32>, %arg1: !tt.ptr<f32>, %lb: index, %ub: index, %step: index) {
    %cst = arith.constant 0.0 : f32
    %0 = "tt.reduce"(%arg0) ({
    ^bb0(%arg2: f32, %arg3: f32):
      %1 = arith.addf %arg2, %arg3 : f32
      tt.reduce.return %1 : f32
    }) {axis = 0 : i32} : (tensor<128xf32>) -> f32
    %2 = scf.for %i = %lb to %ub step %step iter_args(%acc = %cst) -> (f32) {
      %3 = arith.addf %acc, %0 : f32
      scf.yield %3 : f32
    }
    %4 = tt.splat %2 : f32 -> tensor<128xf32>
    %5 = tt.splat %arg1 : !tt.ptr<f32> -> tensor<128x!tt.ptr<f32>>
    tt.store %5, %4 : tensor<128x!tt.ptr<f32>>
    tt.return
  }
}

// -----

// CHECK-LABEL: tt.func @for_load_bounds
// CHECK: %[[LB:.*]] = tt.load
// CHECK-SAME: !tt.ptr<i32>
// CHECK: scf.for %{{.*}} = %[[LB]] to %{{.*}} step %{{.*}} : i32
// CHECK-NOT: tensor.extract
module {
  tt.func @for_load_bounds(%base: !tt.ptr<i32>, %off: i32, %ub: i32, %step: i32, %dst: !tt.ptr<i32>) {
    %p = tt.addptr %base, %off : !tt.ptr<i32>, i32
    %lb = tt.load %p : !tt.ptr<i32>
    scf.for %i = %lb to %ub step %step : i32 {
      %q = tt.addptr %dst, %i : !tt.ptr<i32>, i32
      tt.store %q, %i : !tt.ptr<i32>
    }
    tt.return
  }
}

// -----

// CHECK-LABEL: tt.func @lift_bitcast
// CHECK: tt.load
// CHECK-SAME: tensor<1x!tt.ptr<i8>>
// CHECK: tt.bitcast
// CHECK-SAME: tensor<1xi8> -> tensor<1xf8E4M3FN>
// CHECK: tt.store
// CHECK-SAME: tensor<1x!tt.ptr<f8E4M3FN>>
module {
  tt.func @lift_bitcast(%base: !tt.ptr<i8>, %idx: i32, %out: !tt.ptr<f8E4M3FN>) {
    %ptr = tt.addptr %base, %idx : !tt.ptr<i8>, i32
    %value = tt.load %ptr : !tt.ptr<i8>
    %cast = tt.bitcast %value : i8 -> f8E4M3FN
    tt.store %out, %cast : !tt.ptr<f8E4M3FN>
    tt.return
  }
}
