// RUN: triton-opt --split-input-file %s -triton-loop-vectorize | FileCheck %s --implicit-check-not=tt.loop_vectorize_factor

// Independent stores have no loop-carried results. Widen the memory accesses
// in the main loop, then retain scalar accesses for the remaining iterations.
// CHECK-LABEL: @store_values
tt.func @store_values(%X: !tt.ptr<f32>, %Y: !tt.ptr<f32>, %N: i32) {
  %c0 = arith.constant 0 : i32
  %c1 = arith.constant 1 : i32
  // CHECK: scf.for
  // CHECK: tt.make_range {{.*}} : tensor<4xi32>
  // CHECK: %[[VALUES:.*]] = tt.load {{.*}} : tensor<4x!tt.ptr<f32>>
  // CHECK: tt.store {{.*}}, %[[VALUES]] : tensor<4x!tt.ptr<f32>>
  // CHECK: scf.for
  // CHECK: %[[VALUE:.*]] = tt.load {{.*}} : !tt.ptr<f32>
  // CHECK: tt.store {{.*}}, %[[VALUE]] : !tt.ptr<f32>
  scf.for %i = %c0 to %N step %c1 : i32 {
    %src = tt.addptr %X, %i : !tt.ptr<f32>, i32
    %value = tt.load %src : !tt.ptr<f32>
    %dst = tt.addptr %Y, %i : !tt.ptr<f32>, i32
    tt.store %dst, %value : !tt.ptr<f32>
  } {tt.loop_vectorize_factor = 4 : i32}
  tt.return
}

// -----

// Hoist a loop-local invariant condition while keeping the condition scalar.
// The side-effecting branch remains an scf.if in both main and tail loops.
// CHECK-LABEL: @conditional_copy
tt.func @conditional_copy(%X: !tt.ptr<f32>, %Y: !tt.ptr<f32>, %N: i32, %MODE: i32) {
  %c0 = arith.constant 0 : i32
  %c1 = arith.constant 1 : i32
  // CHECK: %[[ENABLED:.*]] = arith.cmpi sgt, %arg3, %c0_i32 : i32
  // CHECK: scf.for
  // CHECK-NOT: arith.cmpi sgt
  // CHECK: scf.if %[[ENABLED]] {
  // CHECK: %[[VALUES:.*]] = tt.load {{.*}} : tensor<4x!tt.ptr<f32>>
  // CHECK: tt.store {{.*}}, %[[VALUES]] : tensor<4x!tt.ptr<f32>>
  // CHECK: scf.for
  // CHECK: %[[TAIL_ENABLED:.*]] = arith.cmpi sgt, %arg3, %c0_i32 : i32
  // CHECK: scf.if %[[TAIL_ENABLED]] {
  // CHECK: %[[VALUE:.*]] = tt.load {{.*}} : !tt.ptr<f32>
  // CHECK: tt.store {{.*}}, %[[VALUE]] : !tt.ptr<f32>
  scf.for %i = %c0 to %N step %c1 : i32 {
    %enabled = arith.cmpi sgt, %MODE, %c0 : i32
    scf.if %enabled {
      %src = tt.addptr %X, %i : !tt.ptr<f32>, i32
      %value = tt.load %src : !tt.ptr<f32>
      %dst = tt.addptr %Y, %i : !tt.ptr<f32>, i32
      tt.store %dst, %value : !tt.ptr<f32>
    }
  } {tt.loop_vectorize_factor = 4 : i32}
  tt.return
}

// -----

// Extract the final lane once after the vector loop, and pass it to the scalar
// tail. If no full group executes, the tail must receive INITIAL unchanged.
// CHECK-LABEL: @last_value
tt.func @last_value(%X: !tt.ptr<f32>, %Y: !tt.ptr<f32>, %N: i32, %INITIAL: f32) {
  %c0 = arith.constant 0 : i32
  %c1 = arith.constant 1 : i32
  // CHECK: %[[INITIAL:.*]] = tt.splat %arg3 : f32 -> tensor<4xf32>
  // CHECK: scf.for {{.*}} iter_args({{.*}} = %[[INITIAL]]) -> (tensor<4xf32>)
  // CHECK: %[[VALUES:.*]] = tt.load {{.*}} : tensor<4x!tt.ptr<f32>>
  // CHECK: scf.yield %[[VALUES]] : tensor<4xf32>
  // CHECK: %[[MAIN_RESULT:.*]] = scf.if {{.*}} -> (f32)
  // CHECK: arith.constant dense<3> : tensor<1xi32>
  // CHECK: %[[LAST:.*]] = tt.gather {{.*}} {axis = 0 : i32}
  // CHECK: %[[SCALAR:.*]] = tt.unsplat %[[LAST]] : tensor<1xf32>
  // CHECK: scf.yield %[[SCALAR]] : f32
  // CHECK: } else {
  // CHECK: scf.yield %arg3 : f32
  // CHECK: %[[TAIL:.*]] = scf.for {{.*}} iter_args({{.*}} = %[[MAIN_RESULT]]) -> (f32)
  // CHECK: %[[VALUE:.*]] = tt.load {{.*}} : !tt.ptr<f32>
  // CHECK: scf.yield %[[VALUE]] : f32
  // CHECK: tt.store %arg1, %[[TAIL]] : !tt.ptr<f32>
  %result = scf.for %i = %c0 to %N step %c1 iter_args(%last = %INITIAL) -> (f32) : i32 {
    %src = tt.addptr %X, %i : !tt.ptr<f32>, i32
    %value = tt.load %src : !tt.ptr<f32>
    scf.yield %value : f32
  } {tt.loop_vectorize_factor = 4 : i32}
  tt.store %Y, %result : !tt.ptr<f32>
  tt.return
}

// -----

// Keep the scan within each iteration's tile: shift axis 1 to axis 2 and
// preserve the reverse flag and scalar combiner. The tail keeps axis 1.
// CHECK-LABEL: @scan_values
tt.func @scan_values(%X: tensor<2x4xf32>, %Y: tensor<2x4x!tt.ptr<f32>>, %N: i32) {
  %c0 = arith.constant 0 : i32
  %c1 = arith.constant 1 : i32
  %c8 = arith.constant 8 : i32
  // CHECK: scf.for
  // CHECK: %[[SCAN:.*]] = "tt.scan"({{.*}}) <{axis = 2 : i32, reverse = true}>
  // CHECK: %[[SUM:.*]] = arith.addf {{.*}} : f32
  // CHECK: tt.scan.return %[[SUM]] : f32
  // CHECK: }) : (tensor<4x2x4xf32>) -> tensor<4x2x4xf32>
  // CHECK: tt.store {{.*}}, %[[SCAN]] : tensor<4x2x4x!tt.ptr<f32>>
  // CHECK: scf.for
  // CHECK: "tt.scan"({{.*}}) <{axis = 1 : i32, reverse = true}>
  // CHECK: }) : (tensor<2x4xf32>) -> tensor<2x4xf32>
  scf.for %i = %c0 to %N step %c1 : i32 {
    %offset = arith.muli %i, %c8 : i32
    %offsets = tt.splat %offset : i32 -> tensor<2x4xi32>
    %dst = tt.addptr %Y, %offsets : tensor<2x4x!tt.ptr<f32>>, tensor<2x4xi32>
    %scan = "tt.scan"(%X) <{axis = 1 : i32, reverse = true}> ({
    ^bb0(%lhs: f32, %rhs: f32):
      %sum = arith.addf %lhs, %rhs : f32
      tt.scan.return %sum : f32
    }) : (tensor<2x4xf32>) -> tensor<2x4xf32>
    tt.store %dst, %scan : tensor<2x4x!tt.ptr<f32>>
  } {tt.loop_vectorize_factor = 4 : i32}
  tt.return
}

// -----

// Gather along the original tile axis, not the new iteration dimension.
// Both the source and indices acquire the same leading VF dimension.
// CHECK-LABEL: @gather_values
tt.func @gather_values(%X: tensor<8xf32>, %INDICES: tensor<4xi32>, %Y: tensor<4x!tt.ptr<f32>>, %N: i32) {
  %c0 = arith.constant 0 : i32
  %c1 = arith.constant 1 : i32
  %c4 = arith.constant 4 : i32
  // CHECK: scf.for
  // CHECK: %[[GATHER:.*]] = tt.gather {{.*}} {axis = 1 : i32} : (tensor<4x8xf32>, tensor<4x4xi32>) -> tensor<4x4xf32>
  // CHECK: tt.store {{.*}}, %[[GATHER]] : tensor<4x4x!tt.ptr<f32>>
  // CHECK: scf.for
  // CHECK: tt.gather {{.*}} {axis = 0 : i32} : (tensor<8xf32>, tensor<4xi32>) -> tensor<4xf32>
  scf.for %i = %c0 to %N step %c1 : i32 {
    %offset = arith.muli %i, %c4 : i32
    %offsets = tt.splat %offset : i32 -> tensor<4xi32>
    %dst = tt.addptr %Y, %offsets : tensor<4x!tt.ptr<f32>>, tensor<4xi32>
    %gather = tt.gather %X[%INDICES] {axis = 0 : i32} : (tensor<8xf32>, tensor<4xi32>) -> tensor<4xf32>
    tt.store %dst, %gather : tensor<4x!tt.ptr<f32>>
  } {tt.loop_vectorize_factor = 4 : i32}
  tt.return
}

// -----

// Transpose tile dimensions while keeping the iteration dimension first.
// CHECK-LABEL: @transpose_values
tt.func @transpose_values(%X: tensor<2x8xf32>, %Y: tensor<8x2x!tt.ptr<f32>>, %N: i32) {
  %c0 = arith.constant 0 : i32
  %c1 = arith.constant 1 : i32
  %c16 = arith.constant 16 : i32
  // CHECK: scf.for
  // CHECK: %[[TRANSPOSE:.*]] = tt.trans {{.*}} {order = array<i32: 0, 2, 1>} : tensor<4x2x8xf32> -> tensor<4x8x2xf32>
  // CHECK: tt.store {{.*}}, %[[TRANSPOSE]] : tensor<4x8x2x!tt.ptr<f32>>
  // CHECK: scf.for
  // CHECK: tt.trans {{.*}} {order = array<i32: 1, 0>} : tensor<2x8xf32> -> tensor<8x2xf32>
  scf.for %i = %c0 to %N step %c1 : i32 {
    %offset = arith.muli %i, %c16 : i32
    %offsets = tt.splat %offset : i32 -> tensor<8x2xi32>
    %dst = tt.addptr %Y, %offsets : tensor<8x2x!tt.ptr<f32>>, tensor<8x2xi32>
    %transposed = tt.trans %X {order = array<i32: 1, 0>} : tensor<2x8xf32> -> tensor<8x2xf32>
    tt.store %dst, %transposed : tensor<8x2x!tt.ptr<f32>>
  } {tt.loop_vectorize_factor = 4 : i32}
  tt.return
}

// -----

// Join and split the last dimension, preserving the leading VF dimension
// and the distinct split results used by the two stores.
// CHECK-LABEL: @join_split_values
tt.func @join_split_values(%X: tensor<8xf32>, %Z: tensor<8xf32>, %Y: tensor<8x!tt.ptr<f32>>, %W: tensor<8x!tt.ptr<f32>>, %N: i32) {
  %c0 = arith.constant 0 : i32
  %c1 = arith.constant 1 : i32
  %c8 = arith.constant 8 : i32
  // CHECK: scf.for
  // CHECK: %[[JOIN:.*]] = tt.join {{.*}} : tensor<4x8xf32> -> tensor<4x8x2xf32>
  // CHECK: %[[LHS:.*]], %[[RHS:.*]] = tt.split %[[JOIN]] : tensor<4x8x2xf32> -> tensor<4x8xf32>
  // CHECK: tt.store {{.*}}, %[[LHS]] : tensor<4x8x!tt.ptr<f32>>
  // CHECK: tt.store {{.*}}, %[[RHS]] : tensor<4x8x!tt.ptr<f32>>
  // CHECK: scf.for
  // CHECK: %[[TAIL_JOIN:.*]] = tt.join {{.*}} : tensor<8xf32> -> tensor<8x2xf32>
  // CHECK: %[[TAIL_LHS:.*]], %[[TAIL_RHS:.*]] = tt.split %[[TAIL_JOIN]] : tensor<8x2xf32> -> tensor<8xf32>
  // CHECK: tt.store {{.*}}, %[[TAIL_LHS]] : tensor<8x!tt.ptr<f32>>
  // CHECK: tt.store {{.*}}, %[[TAIL_RHS]] : tensor<8x!tt.ptr<f32>>
  scf.for %i = %c0 to %N step %c1 : i32 {
    %offset = arith.muli %i, %c8 : i32
    %offsets = tt.splat %offset : i32 -> tensor<8xi32>
    %dst_y = tt.addptr %Y, %offsets : tensor<8x!tt.ptr<f32>>, tensor<8xi32>
    %dst_w = tt.addptr %W, %offsets : tensor<8x!tt.ptr<f32>>, tensor<8xi32>
    %joined = tt.join %X, %Z : tensor<8xf32> -> tensor<8x2xf32>
    %lhs, %rhs = tt.split %joined : tensor<8x2xf32> -> tensor<8xf32>
    tt.store %dst_y, %lhs : tensor<8x!tt.ptr<f32>>
    tt.store %dst_w, %rhs : tensor<8x!tt.ptr<f32>>
  } {tt.loop_vectorize_factor = 4 : i32}
  tt.return
}

// -----

// An invariant scalar condition stays scalar while both branches, their
// yielded values, and the scf.if result acquire the iteration dimension.
// CHECK-LABEL: @conditional_result
tt.func @conditional_result(%COND: i1, %X: tensor<8xf32>, %Y: tensor<8x!tt.ptr<f32>>, %N: i32) {
  %c0 = arith.constant 0 : i32
  %c1 = arith.constant 1 : i32
  %c8 = arith.constant 8 : i32
  // CHECK: scf.for
  // CHECK: %[[IF_RESULT:.*]] = scf.if %arg0 -> (tensor<4x8xf32>) {
  // CHECK: %[[THEN:.*]] = arith.addf {{.*}} : tensor<4x8xf32>
  // CHECK: scf.yield %[[THEN]] : tensor<4x8xf32>
  // CHECK: } else {
  // CHECK: %[[ELSE:.*]] = arith.mulf {{.*}} : tensor<4x8xf32>
  // CHECK: scf.yield %[[ELSE]] : tensor<4x8xf32>
  // CHECK: tt.store {{.*}}, %[[IF_RESULT]] : tensor<4x8x!tt.ptr<f32>>
  // CHECK: scf.for
  // CHECK: %[[TAIL_RESULT:.*]] = scf.if %arg0 -> (tensor<8xf32>) {
  // CHECK: arith.addf {{.*}} : tensor<8xf32>
  // CHECK: } else {
  // CHECK: arith.mulf {{.*}} : tensor<8xf32>
  // CHECK: tt.store {{.*}}, %[[TAIL_RESULT]] : tensor<8x!tt.ptr<f32>>
  scf.for %i = %c0 to %N step %c1 : i32 {
    %offset = arith.muli %i, %c8 : i32
    %offsets = tt.splat %offset : i32 -> tensor<8xi32>
    %dst = tt.addptr %Y, %offsets : tensor<8x!tt.ptr<f32>>, tensor<8xi32>
    %result = scf.if %COND -> (tensor<8xf32>) {
      %then = arith.addf %X, %X : tensor<8xf32>
      scf.yield %then : tensor<8xf32>
    } else {
      %else = arith.mulf %X, %X : tensor<8xf32>
      scf.yield %else : tensor<8xf32>
    }
    tt.store %dst, %result : tensor<8x!tt.ptr<f32>>
  } {tt.loop_vectorize_factor = 4 : i32}
  tt.return
}

// -----

// Include INITIAL in only one lane, combine the partial sums once, and use
// that sum to initialize the scalar tail. Empty loops preserve INITIAL.
// CHECK-LABEL: @sum_values
tt.func @sum_values(%X: !tt.ptr<f32>, %Y: !tt.ptr<f32>, %N: i32, %INITIAL: f32) {
  %c0 = arith.constant 0 : i32
  %c1 = arith.constant 1 : i32
  // CHECK: arith.constant dense<-0.000000e+00> : tensor<4xf32>
  // CHECK: %[[INITIAL:.*]] = arith.select {{.*}} : tensor<4xi1>, tensor<4xf32>
  // CHECK: scf.for {{.*}} iter_args(%[[ACC:.*]] = %[[INITIAL]]) -> (tensor<4xf32>)
  // CHECK: %[[VALUES:.*]] = tt.load {{.*}} : tensor<4x!tt.ptr<f32>>
  // CHECK: %[[SUM:.*]] = arith.addf %[[ACC]], %[[VALUES]] : tensor<4xf32>
  // CHECK: scf.yield %[[SUM]] : tensor<4xf32>
  // CHECK: %[[MAIN_RESULT:.*]] = scf.if {{.*}} -> (f32)
  // CHECK: %[[REDUCED:.*]] = "tt.reduce"({{.*}}) <{axis = 0 : i32}>
  // CHECK: tt.reduce.return
  // CHECK: scf.yield %[[REDUCED]] : f32
  // CHECK: } else {
  // CHECK: scf.yield %arg3 : f32
  // CHECK: %[[TAIL:.*]] = scf.for {{.*}} iter_args(%[[SCALAR_ACC:.*]] = %[[MAIN_RESULT]]) -> (f32)
  // CHECK: %[[VALUE:.*]] = tt.load {{.*}} : !tt.ptr<f32>
  // CHECK: %[[SCALAR_SUM:.*]] = arith.addf %[[SCALAR_ACC]], %[[VALUE]] : f32
  // CHECK: scf.yield %[[SCALAR_SUM]] : f32
  // CHECK: tt.store %arg1, %[[TAIL]] : !tt.ptr<f32>
  %result = scf.for %i = %c0 to %N step %c1 iter_args(%acc = %INITIAL) -> (f32) : i32 {
    %src = tt.addptr %X, %i : !tt.ptr<f32>, i32
    %value = tt.load %src : !tt.ptr<f32>
    %sum = arith.addf %acc, %value : f32
    scf.yield %sum : f32
  } {tt.loop_vectorize_factor = 4 : i32}
  tt.store %Y, %result : !tt.ptr<f32>
  tt.return
}
