// REQUIRES: flagtree-common-ir, metax
// RUN: triton-opt %s --convert-triton-to-tritongpu='target=cuda:86 num-warps=4 threads-per-warp=64' | FileCheck %s --implicit-check-not=tile.set_layout

#requested = #ttg.blocked<{sizePerThread = [2], threadsPerWarp = [64], warpsPerCTA = [4], order = [0]}>

// CHECK: #[[$REQUESTED:[a-zA-Z0-9_]+]] = #ttg.blocked<{sizePerThread = [2], threadsPerWarp = [64], warpsPerCTA = [4], order = [0]}>
// CHECK-LABEL: tt.func public @set_layout_after_load(
// CHECK: tt.store {{.*}} : tensor<1024x!tt.ptr<f16>, #[[$REQUESTED]]>
tt.func public @set_layout_after_load(%src: !tt.ptr<f16>, %out: !tt.ptr<f16>) {
  %idx = tt.make_range {start = 0 : i32, end = 1024 : i32} : tensor<1024xi32>
  %src_base = tt.splat %src : !tt.ptr<f16> -> tensor<1024x!tt.ptr<f16>>
  %src_ptrs = tt.addptr %src_base, %idx : tensor<1024x!tt.ptr<f16>>, tensor<1024xi32>
  %x = tt.load %src_ptrs : tensor<1024x!tt.ptr<f16>>
  %fixed = tile.set_layout %x {layout = #requested} : tensor<1024xf16> -> tensor<1024xf16>
  %out_base = tt.splat %out : !tt.ptr<f16> -> tensor<1024x!tt.ptr<f16>>
  %out_ptrs = tt.addptr %out_base, %idx : tensor<1024x!tt.ptr<f16>>, tensor<1024xi32>
  tt.store %out_ptrs, %fixed : tensor<1024x!tt.ptr<f16>>
  tt.return
}

// CHECK-LABEL: tt.func public @set_layout_after_if(
// CHECK: scf.if {{.*}} -> (tensor<1024xf16, #[[JOIN:[a-zA-Z0-9_]+]]>)
// CHECK: scf.yield {{.*}} : tensor<1024xf16, #[[JOIN]]>
// CHECK: } else {
// CHECK: scf.yield {{.*}} : tensor<1024xf16, #[[JOIN]]>
// CHECK: tt.store {{.*}} : tensor<1024x!tt.ptr<f16>, #[[$REQUESTED]]>
tt.func public @set_layout_after_if(%cond: i1, %a: !tt.ptr<f16>, %b: !tt.ptr<f16>, %out: !tt.ptr<f16>) {
  %idx = tt.make_range {start = 0 : i32, end = 1024 : i32} : tensor<1024xi32>
  %result = scf.if %cond -> (tensor<1024xf16>) {
    %base = tt.splat %a : !tt.ptr<f16> -> tensor<1024x!tt.ptr<f16>>
    %ptrs = tt.addptr %base, %idx : tensor<1024x!tt.ptr<f16>>, tensor<1024xi32>
    %x = tt.load %ptrs : tensor<1024x!tt.ptr<f16>>
    scf.yield %x : tensor<1024xf16>
  } else {
    %base = tt.splat %b : !tt.ptr<f16> -> tensor<1024x!tt.ptr<f16>>
    %ptrs = tt.addptr %base, %idx : tensor<1024x!tt.ptr<f16>>, tensor<1024xi32>
    %y = tt.load %ptrs : tensor<1024x!tt.ptr<f16>>
    scf.yield %y : tensor<1024xf16>
  }
  %fixed = tile.set_layout %result {layout = #requested} : tensor<1024xf16> -> tensor<1024xf16>
  %out_base = tt.splat %out : !tt.ptr<f16> -> tensor<1024x!tt.ptr<f16>>
  %out_ptrs = tt.addptr %out_base, %idx : tensor<1024x!tt.ptr<f16>>, tensor<1024xi32>
  tt.store %out_ptrs, %fixed : tensor<1024x!tt.ptr<f16>>
  tt.return
}
