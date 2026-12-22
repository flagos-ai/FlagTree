// RUN: triton-opt %s -split-input-file --convert-triton-to-tritongpu="target=hip:gfx938 num-warps=4 threads-per-warp=64" | FileCheck %s
// RUN: triton-opt %s -split-input-file --convert-triton-to-tritongpu="target=hip:gfx936 num-warps=4 threads-per-warp=64" | FileCheck %s

#layout_a = #ttg.blocked<{sizePerThread = [1], threadsPerWarp = [64], warpsPerCTA = [4], order = [0]}>
#layout_b = #ttg.blocked<{sizePerThread = [2], threadsPerWarp = [64], warpsPerCTA = [4], order = [0]}>

module {
  // Shared make_range and dense constant must be rematerialized across
  // conflicting explicit layout domains rather than failing hint propagation.
  // CHECK-LABEL: tt.func public @remat_shared_range_and_const
  // CHECK-NOT: tle.gpu.set_layout
  // CHECK: tt.store
  // CHECK: tt.store
  tt.func public @remat_shared_range_and_const(%out_a: !tt.ptr<i32>, %out_b: !tt.ptr<i32>) {
    %common = tt.make_range {end = 256 : i32, start = 0 : i32} : tensor<256xi32>
    %c1 = arith.constant dense<1> : tensor<256xi32>
    %a = "tle.gpu.set_layout"(%common) {target_encoding = #layout_a} : (tensor<256xi32>) -> tensor<256xi32>
    %b = "tle.gpu.set_layout"(%common) {target_encoding = #layout_b} : (tensor<256xi32>) -> tensor<256xi32>
    %va = arith.addi %a, %c1 : tensor<256xi32>
    %vb = arith.addi %b, %c1 : tensor<256xi32>
    %pa = tt.splat %out_a : !tt.ptr<i32> -> tensor<256x!tt.ptr<i32>>
    %pb = tt.splat %out_b : !tt.ptr<i32> -> tensor<256x!tt.ptr<i32>>
    %ptra = tt.addptr %pa, %a : tensor<256x!tt.ptr<i32>>, tensor<256xi32>
    %ptrb = tt.addptr %pb, %b : tensor<256x!tt.ptr<i32>>, tensor<256xi32>
    tt.store %ptra, %va : tensor<256x!tt.ptr<i32>>
    tt.store %ptrb, %vb : tensor<256x!tt.ptr<i32>>
    tt.return
  }
}

// -----

#layout_a = #ttg.blocked<{sizePerThread = [1], threadsPerWarp = [64], warpsPerCTA = [4], order = [0]}>
#layout_b = #ttg.blocked<{sizePerThread = [2], threadsPerWarp = [64], warpsPerCTA = [4], order = [0]}>

module {
  // LoadOp and StoreOp must terminate propagation so shared index/mask do not
  // collide between distinct explicit load/store layout domains.
  // CHECK-LABEL: tt.func public @load_store_boundary_isolation
  // CHECK-NOT: tle.gpu.set_layout
  // CHECK: tt.load
  // CHECK: tt.store
  tt.func public @load_store_boundary_isolation(%in: !tt.ptr<i32>, %out: !tt.ptr<i32>, %n: i32) {
    %idx = tt.make_range {end = 256 : i32, start = 0 : i32} : tensor<256xi32>
    %n_splat = tt.splat %n : i32 -> tensor<256xi32>
    %mask = arith.cmpi slt, %idx, %n_splat : tensor<256xi32>
    %pin = tt.splat %in : !tt.ptr<i32> -> tensor<256x!tt.ptr<i32>>
    %pout = tt.splat %out : !tt.ptr<i32> -> tensor<256x!tt.ptr<i32>>
    %load_ptr = tt.addptr %pin, %idx : tensor<256x!tt.ptr<i32>>, tensor<256xi32>
    %store_ptr = tt.addptr %pout, %idx : tensor<256x!tt.ptr<i32>>, tensor<256xi32>
    %zero = arith.constant dense<0> : tensor<256xi32>
    %raw = tt.load %load_ptr, %mask, %zero : tensor<256x!tt.ptr<i32>>
    %a = "tle.gpu.set_layout"(%raw) {target_encoding = #layout_a} : (tensor<256xi32>) -> tensor<256xi32>
    %one = arith.constant dense<1> : tensor<256xi32>
    %inc = arith.addi %a, %one : tensor<256xi32>
    %b = "tle.gpu.set_layout"(%inc) {target_encoding = #layout_b} : (tensor<256xi32>) -> tensor<256xi32>
    tt.store %store_ptr, %b, %mask : tensor<256x!tt.ptr<i32>>
    tt.return
  }
}

// -----

#matrix = #ttg.blocked<{sizePerThread = [1, 4], threadsPerWarp = [4, 16], warpsPerCTA = [4, 1], order = [1, 0]}>
#slice0 = #ttg.slice<{dim = 0, parent = #matrix}>
#flat = #ttg.blocked<{sizePerThread = [1], threadsPerWarp = [64], warpsPerCTA = [4], order = [0]}>

module {
  // Rank-1 scalar reduction carries no tensor layout and must not fail
  // forward hint propagation.
  // CHECK-LABEL: tt.func public @scalar_reduction_terminates_propagation
  // CHECK-NOT: tle.gpu.set_layout
  // CHECK: "tt.reduce"
  // CHECK: tt.store
  tt.func public @scalar_reduction_terminates_propagation(%src: !tt.ptr<f32>, %out: !tt.ptr<f32>) {
    %idx = tt.make_range {end = 64 : i32, start = 0 : i32} : tensor<64xi32>
    %psrc = tt.splat %src : !tt.ptr<f32> -> tensor<64x!tt.ptr<f32>>
    %vals = tt.load %psrc : tensor<64x!tt.ptr<f32>>
    %hinted = "tle.gpu.set_layout"(%vals) {target_encoding = #slice0} : (tensor<64xf32>) -> tensor<64xf32>
    %sum = "tt.reduce"(%hinted) <{axis = 0 : i32}> ({
    ^bb0(%lhs: f32, %rhs: f32):
      %add = arith.addf %lhs, %rhs : f32
      tt.reduce.return %add : f32
    }) : (tensor<64xf32>) -> f32
    %splat = tt.splat %sum : f32 -> tensor<64xf32>
    %res = "tle.gpu.set_layout"(%splat) {target_encoding = #flat} : (tensor<64xf32>) -> tensor<64xf32>
    %pout = tt.splat %out : !tt.ptr<f32> -> tensor<64x!tt.ptr<f32>>
    %out_ptr = tt.addptr %pout, %idx : tensor<64x!tt.ptr<f32>>, tensor<64xi32>
    tt.store %out_ptr, %res : tensor<64x!tt.ptr<f32>>
    tt.return
  }
}

// -----

#matrix = #ttg.blocked<{sizePerThread = [1, 1], threadsPerWarp = [4, 16], warpsPerCTA = [1, 4], order = [1, 0]}>
#slice1 = #ttg.slice<{dim = 1, parent = #matrix}>

module {
  // Expanding a slice-encoded 1D tensor along a different axis must not
  // conflict during forward/backward propagation.
  // CHECK-LABEL: tt.func public @expand_dims_mismatched_slice_axis
  // CHECK-NOT: tle.gpu.set_layout
  // CHECK: tt.expand_dims
  // CHECK: tt.store
  tt.func public @expand_dims_mismatched_slice_axis(%out: !tt.ptr<i32>) {
    %idx = tt.make_range {end = 4 : i32, start = 0 : i32} : tensor<4xi32>
    %row = "tle.gpu.set_layout"(%idx) {target_encoding = #slice1} : (tensor<4xi32>) -> tensor<4xi32>
    %exp = tt.expand_dims %row {axis = 0 : i32} : tensor<4xi32> -> tensor<1x4xi32>
    %mat = "tle.gpu.set_layout"(%exp) {target_encoding = #matrix} : (tensor<1x4xi32>) -> tensor<1x4xi32>
    %pout = tt.splat %out : !tt.ptr<i32> -> tensor<1x4x!tt.ptr<i32>>
    %ptr = tt.addptr %pout, %mat : tensor<1x4x!tt.ptr<i32>>, tensor<1x4xi32>
    tt.store %ptr, %mat : tensor<1x4x!tt.ptr<i32>>
    tt.return
  }
}

// -----

#matrix = #ttg.blocked<{sizePerThread = [1, 1], threadsPerWarp = [4, 16], warpsPerCTA = [1, 4], order = [1, 0]}>

module {
  // Tensor reduction feeding an explicit consumer layout must keep the
  // reduction result in its slice encoding and materialize a convert_layout.
  // CHECK-LABEL: tt.func public @tensor_reduce_to_explicit_layout
  // CHECK-NOT: tle.gpu.set_layout
  // CHECK: "tt.reduce"
  // CHECK: ttg.convert_layout
  // CHECK: tt.store
  tt.func public @tensor_reduce_to_explicit_layout(%src: !tt.ptr<f32>, %out: !tt.ptr<f32>) {
    %psrc = tt.splat %src : !tt.ptr<f32> -> tensor<4x4x64x!tt.ptr<f32>>
    %vals = tt.load %psrc : tensor<4x4x64x!tt.ptr<f32>>
    %sum = "tt.reduce"(%vals) <{axis = 2 : i32}> ({
    ^bb0(%lhs: f32, %rhs: f32):
      %add = arith.addf %lhs, %rhs : f32
      tt.reduce.return %add : f32
    }) : (tensor<4x4x64xf32>) -> tensor<4x4xf32>
    %mat = "tle.gpu.set_layout"(%sum) {target_encoding = #matrix} : (tensor<4x4xf32>) -> tensor<4x4xf32>
    %pout = tt.splat %out : !tt.ptr<f32> -> tensor<4x4x!tt.ptr<f32>>
    tt.store %pout, %mat : tensor<4x4x!tt.ptr<f32>>
    tt.return
  }
}

// -----

#src_mat = #ttg.blocked<{sizePerThread = [1, 4], threadsPerWarp = [4, 16], warpsPerCTA = [4, 1], order = [1, 0]}>
#dst_mat = #ttg.blocked<{sizePerThread = [1, 2], threadsPerWarp = [8, 8], warpsPerCTA = [4, 1], order = [1, 0]}>

module {
  // Transpose feeding a different explicit consumer layout must remain a pure
  // view followed by convert_layout.
  // CHECK-LABEL: tt.func public @trans_to_explicit_layout
  // CHECK-NOT: tle.gpu.set_layout
  // CHECK: tt.trans
  // CHECK: ttg.convert_layout
  // CHECK: tt.store
  tt.func public @trans_to_explicit_layout(%src: !tt.ptr<i32>, %out: !tt.ptr<i32>) {
    %psrc = tt.splat %src : !tt.ptr<i32> -> tensor<16x16x!tt.ptr<i32>>
    %raw = tt.load %psrc : tensor<16x16x!tt.ptr<i32>>
    %in = "tle.gpu.set_layout"(%raw) {target_encoding = #src_mat} : (tensor<16x16xi32>) -> tensor<16x16xi32>
    %tr = tt.trans %in {order = array<i32: 1, 0>} : tensor<16x16xi32> -> tensor<16x16xi32>
    %res = "tle.gpu.set_layout"(%tr) {target_encoding = #dst_mat} : (tensor<16x16xi32>) -> tensor<16x16xi32>
    %pout = tt.splat %out : !tt.ptr<i32> -> tensor<16x16x!tt.ptr<i32>>
    tt.store %pout, %res : tensor<16x16x!tt.ptr<i32>>
    tt.return
  }
}

// -----

#src_1d = #ttg.blocked<{sizePerThread = [1], threadsPerWarp = [64], warpsPerCTA = [4], order = [0]}>
#dst_2d = #ttg.blocked<{sizePerThread = [1, 2], threadsPerWarp = [8, 8], warpsPerCTA = [4, 1], order = [1, 0]}>

module {
  // Pure-view reshape (allow_reorder=false) feeding a different explicit
  // consumer layout must preserve its view encoding and emit convert_layout.
  // CHECK-LABEL: tt.func public @reshape_to_explicit_layout
  // CHECK-NOT: tle.gpu.set_layout
  // CHECK: tt.reshape
  // CHECK: ttg.convert_layout
  // CHECK: tt.store
  tt.func public @reshape_to_explicit_layout(%src: !tt.ptr<i32>, %out: !tt.ptr<i32>) {
    %psrc = tt.splat %src : !tt.ptr<i32> -> tensor<256x!tt.ptr<i32>>
    %raw = tt.load %psrc : tensor<256x!tt.ptr<i32>>
    %in = "tle.gpu.set_layout"(%raw) {target_encoding = #src_1d} : (tensor<256xi32>) -> tensor<256xi32>
    %rs = tt.reshape %in : tensor<256xi32> -> tensor<16x16xi32>
    %res = "tle.gpu.set_layout"(%rs) {target_encoding = #dst_2d} : (tensor<16x16xi32>) -> tensor<16x16xi32>
    %pout = tt.splat %out : !tt.ptr<i32> -> tensor<16x16x!tt.ptr<i32>>
    tt.store %pout, %res : tensor<16x16x!tt.ptr<i32>>
    tt.return
  }
}
