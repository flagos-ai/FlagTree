// RUN: triton-opt %s -split-input-file --convert-triton-to-tritongpu="target=hip:gfx938 num-warps=4 threads-per-warp=64" -verify-each | FileCheck --enable-var-scope %s
// RUN: triton-opt %s -split-input-file --convert-triton-to-tritongpu="target=hip:gfx936 num-warps=4 threads-per-warp=64" -verify-each | FileCheck --enable-var-scope %s

// The cuda:90 tests in third_party/tle/test/GPU/ use 32-lane warps.
// Exercise the HCU conversion pass with wave64 encodings on both targets.
// These RUN lines mirror test_tle_set_layout_isolation_mlir in
// third_party/hcu/python/test/unit/tle/test_tle_set_layout.py, which is the
// entry HCU CI executes; keep the two in sync when changing the target.

#layout_a = #ttg.blocked<{sizePerThread = [1], threadsPerWarp = [64], warpsPerCTA = [4], order = [0]}>
#layout_b = #ttg.blocked<{sizePerThread = [2], threadsPerWarp = [64], warpsPerCTA = [4], order = [0]}>

module {
  // Shared make_range and dense constant must be rematerialized across
  // conflicting explicit layout domains rather than failing hint propagation.
  // CHECK-LABEL: tt.func public @remat_shared_range_and_const
  // CHECK-NOT: tle.gpu.set_layout
  // CHECK: tt.store
  // CHECK-NOT: tle.gpu.set_layout
  // CHECK: tt.store
  // CHECK-NOT: tle.gpu.set_layout
  // CHECK: tt.return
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
  // CHECK-NOT: tle.gpu.set_layout
  // CHECK: ttg.convert_layout
  // CHECK-NOT: tle.gpu.set_layout
  // CHECK: tt.store
  // CHECK-NOT: tle.gpu.set_layout
  // CHECK: tt.return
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
  // CHECK-NOT: tle.gpu.set_layout
  // CHECK: tt.store
  // CHECK-NOT: tle.gpu.set_layout
  // CHECK: tt.return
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
  // CHECK: ttg.convert_layout
  // CHECK-NOT: tle.gpu.set_layout
  // CHECK: tt.expand_dims
  // CHECK-NOT: tle.gpu.set_layout
  // CHECK: tt.store
  // CHECK-NOT: tle.gpu.set_layout
  // CHECK: tt.return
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
  // CHECK-NOT: tle.gpu.set_layout
  // CHECK: ttg.convert_layout
  // CHECK-NOT: tle.gpu.set_layout
  // CHECK: tt.store
  // CHECK-NOT: tle.gpu.set_layout
  // CHECK: tt.return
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
  // CHECK-NOT: tle.gpu.set_layout
  // CHECK: ttg.convert_layout
  // CHECK-NOT: tle.gpu.set_layout
  // CHECK: tt.store
  // CHECK-NOT: tle.gpu.set_layout
  // CHECK: tt.return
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
  // CHECK-NOT: tle.gpu.set_layout
  // CHECK: ttg.convert_layout
  // CHECK-NOT: tle.gpu.set_layout
  // CHECK: tt.store
  // CHECK-NOT: tle.gpu.set_layout
  // CHECK: tt.return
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

// -----

#loop = #ttg.blocked<{sizePerThread = [2], threadsPerWarp = [64], warpsPerCTA = [4], order = [0]}>

// CHECK: #[[$LOOP:.*]] = #ttg.blocked<{sizePerThread = [2], threadsPerWarp = [64], warpsPerCTA = [4], order = [0]}>
module {
  // The tensor is before argument 1 but after argument 0. Forwarding it
  // through the condition ties both signatures to a single explicit layout.
  // CHECK-LABEL: tt.func public @while_explicit_layout
  // CHECK-NOT: tle.gpu.set_layout
  // CHECK: scf.while {{.*}} : (i1, tensor<256xi32, #[[$LOOP]]>) -> tensor<256xi32, #[[$LOOP]]>
  // CHECK-NOT: tle.gpu.set_layout
  // CHECK: scf.condition({{%.*}}) {{.*}} : tensor<256xi32, #[[$LOOP]]>
  // CHECK-NOT: tle.gpu.set_layout
  // CHECK: ^bb0({{%.*}}: tensor<256xi32, #[[$LOOP]]>)
  // CHECK-NOT: tle.gpu.set_layout
  // CHECK: scf.yield {{.*}} : i1, tensor<256xi32, #[[$LOOP]]>
  // CHECK-NOT: tle.gpu.set_layout
  // CHECK: tt.store {{.*}} : tensor<256x!tt.ptr<i32>, #[[$LOOP]]>
  // CHECK-NOT: tle.gpu.set_layout
  // CHECK: tt.return
  tt.func public @while_explicit_layout(%out: !tt.ptr<i32>, %run: i1) {
    %false = arith.constant false
    %idx = tt.make_range {end = 256 : i32, start = 0 : i32} : tensor<256xi32>
    %initial = tle.gpu.set_layout %idx {target_encoding = #loop} : tensor<256xi32> -> tensor<256xi32>
    %result = scf.while (%again = %run, %carried = %initial) : (i1, tensor<256xi32>) -> tensor<256xi32> {
      scf.condition(%again) %carried : tensor<256xi32>
    } do {
    ^bb0(%value: tensor<256xi32>):
      %one = arith.constant dense<1> : tensor<256xi32>
      %next = arith.addi %value, %one : tensor<256xi32>
      scf.yield %false, %next : i1, tensor<256xi32>
    }
    %base = tt.splat %out : !tt.ptr<i32> -> tensor<256x!tt.ptr<i32>>
    %ptr = tt.addptr %base, %idx : tensor<256x!tt.ptr<i32>>, tensor<256xi32>
    tt.store %ptr, %result : tensor<256x!tt.ptr<i32>>
    tt.return
  }
}

// -----

#dot_cd = #ttg.blocked<{sizePerThread = [1, 4], threadsPerWarp = [16, 4], warpsPerCTA = [4, 1], order = [0, 1]}>
// CHECK: #[[$DOT_CD:.*]] = #ttg.blocked<{sizePerThread = [1, 4], threadsPerWarp = [16, 4], warpsPerCTA = [4, 1], order = [0, 1]}>

module {
  // Dot conversion must preserve a propagated non-default C/D encoding instead
  // of replacing it with the default blocked layout.
  // CHECK-LABEL: tt.func public @dot_explicit_cd_layout
  // CHECK-NOT: tle.gpu.set_layout
  // CHECK: %[[DOT:.*]] = tt.dot {{.*}} -> tensor<64x16xf32, #[[$DOT_CD]]>
  // CHECK-NOT: unrealized_conversion_cast
  // CHECK: tt.store {{.*}}, %[[DOT]]
  // CHECK: tt.return
  tt.func public @dot_explicit_cd_layout(%a: !tt.ptr<f16>, %b: !tt.ptr<f16>, %out: !tt.ptr<f32>) {
    %ap = tt.splat %a : !tt.ptr<f16> -> tensor<64x64x!tt.ptr<f16>>
    %av = tt.load %ap : tensor<64x64x!tt.ptr<f16>>
    %bp = tt.splat %b : !tt.ptr<f16> -> tensor<64x16x!tt.ptr<f16>>
    %bv = tt.load %bp : tensor<64x16x!tt.ptr<f16>>
    %zero = arith.constant dense<0.0> : tensor<64x16xf32>
    %dot = tt.dot %av, %bv, %zero : tensor<64x64xf16> * tensor<64x16xf16> -> tensor<64x16xf32>
    %res = tle.gpu.set_layout %dot {target_encoding = #dot_cd} : tensor<64x16xf32> -> tensor<64x16xf32>
    %op = tt.splat %out : !tt.ptr<f32> -> tensor<64x16x!tt.ptr<f32>>
    tt.store %op, %res : tensor<64x16x!tt.ptr<f32>>
    tt.return
  }
}

// -----

#scan_src = #ttg.blocked<{sizePerThread = [1, 4], threadsPerWarp = [16, 4], warpsPerCTA = [4, 1], order = [1, 0]}>
#scan_dst = #ttg.blocked<{sizePerThread = [1, 2], threadsPerWarp = [8, 8], warpsPerCTA = [4, 1], order = [0, 1]}>
// CHECK: #[[$SCAN_SRC:.*]] = #ttg.blocked<{sizePerThread = [1, 4], threadsPerWarp = [16, 4], warpsPerCTA = [4, 1], order = [1, 0]}>
// CHECK: #[[$SCAN_DST:.*]] = #ttg.blocked<{sizePerThread = [1, 2], threadsPerWarp = [8, 8], warpsPerCTA = [4, 1], order = [0, 1]}>

module {
  // Variadic scan with distinct explicit input/output layouts must preserve
  // its input layout and convert each explicitly constrained result independently.
  // CHECK-LABEL: tt.func public @variadic_scan_to_explicit_layout
  // CHECK-NOT: tle.gpu.set_layout
  // CHECK: %[[PAIR:.*]]:2 = "tt.scan"({{.*}})
  // CHECK: }) {{.*}} -> (tensor<64x16xf32, #[[$SCAN_SRC]]>, tensor<64x16xi32, #[[$SCAN_SRC]]>)
  // CHECK: %[[C0:.*]] = ttg.convert_layout %[[PAIR]]#0 {{.*}} -> tensor<64x16xf32, #[[$SCAN_DST]]>
  // CHECK: %[[C1:.*]] = ttg.convert_layout %[[PAIR]]#1 {{.*}} -> tensor<64x16xi32, #[[$SCAN_DST]]>
  // CHECK-NOT: unrealized_conversion_cast
  // CHECK: tt.store {{.*}}, %[[C0]]
  // CHECK: tt.store {{.*}}, %[[C1]]
  // CHECK: tt.return
  tt.func public @variadic_scan_to_explicit_layout(%in_f: !tt.ptr<f32>, %in_i: !tt.ptr<i32>, %out_f: !tt.ptr<f32>, %out_i: !tt.ptr<i32>) {
    %fp = tt.splat %in_f : !tt.ptr<f32> -> tensor<64x16x!tt.ptr<f32>>
    %fv_raw = tt.load %fp : tensor<64x16x!tt.ptr<f32>>
    %fv = tle.gpu.set_layout %fv_raw {target_encoding = #scan_src} : tensor<64x16xf32> -> tensor<64x16xf32>
    %ip = tt.splat %in_i : !tt.ptr<i32> -> tensor<64x16x!tt.ptr<i32>>
    %iv_raw = tt.load %ip : tensor<64x16x!tt.ptr<i32>>
    %iv = tle.gpu.set_layout %iv_raw {target_encoding = #scan_src} : tensor<64x16xi32> -> tensor<64x16xi32>
    %pair:2 = "tt.scan"(%fv, %iv) ({
    ^bb0(%lf: f32, %li: i32, %rf: f32, %ri: i32):
      %mf = arith.addf %lf, %rf : f32
      %mi = arith.addi %li, %ri : i32
      "tt.scan.return"(%mf, %mi) : (f32, i32) -> ()
    }) {axis = 0 : i32, reverse = false} : (tensor<64x16xf32>, tensor<64x16xi32>) -> (tensor<64x16xf32>, tensor<64x16xi32>)
    %ef = tle.gpu.set_layout %pair#0 {target_encoding = #scan_dst} : tensor<64x16xf32> -> tensor<64x16xf32>
    %ei = tle.gpu.set_layout %pair#1 {target_encoding = #scan_dst} : tensor<64x16xi32> -> tensor<64x16xi32>
    %ofp = tt.splat %out_f : !tt.ptr<f32> -> tensor<64x16x!tt.ptr<f32>>
    %oip = tt.splat %out_i : !tt.ptr<i32> -> tensor<64x16x!tt.ptr<i32>>
    tt.store %ofp, %ef : tensor<64x16x!tt.ptr<f32>>
    tt.store %oip, %ei : tensor<64x16x!tt.ptr<i32>>
    tt.return
  }
}
