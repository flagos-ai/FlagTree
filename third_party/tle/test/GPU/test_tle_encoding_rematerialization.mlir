// Copyright 2025-     FlagOS Contributors
//
// Permission is hereby granted, free of charge, to any person obtaining
// a copy of this software and associated documentation files
// (the "Software"), to deal in the Software without restriction,
// including without limitation the rights to use, copy, modify, merge,
// publish, distribute, sublicense, and/or sell copies of the Software,
// and to permit persons to whom the Software is furnished to do so,
// subject to the following conditions:
//
// The above copyright notice and this permission notice shall be
// included in all copies or substantial portions of the Software.
//
// THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND,
// EXPRESS OR IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF
// MERCHANTABILITY, FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT.
// IN NO EVENT SHALL THE AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY
// CLAIM, DAMAGES OR OTHER LIABILITY, WHETHER IN AN ACTION OF CONTRACT,
// TORT OR OTHERWISE, ARISING FROM, OUT OF OR IN CONNECTION WITH THE
// SOFTWARE OR THE USE OR OTHER DEALINGS IN THE SOFTWARE.

// RUN: triton-opt %s -split-input-file -tritongpu-remove-layout-conversions | FileCheck %s

#blocked = #ttg.blocked<{sizePerThread = [1, 1], threadsPerWarp = [1, 32], warpsPerCTA = [4, 1], order = [1, 0]}>
#mma = #ttg.nvidia_mma<{versionMajor = 3, versionMinor = 0, warpsPerCTA = [4, 1], instrShape = [16, 64, 16]}>

module attributes {tle.enable_encoding_rematerialization, "ttg.num-ctas" = 1 : i32, "ttg.num-warps" = 4 : i32, ttg.target = "cuda:90", "ttg.threads-per-warp" = 32 : i32} {
  // CHECK-LABEL: tt.func @store_mma_state_without_layout_staging
  // CHECK: tt.make_range {{.*}} : tensor<128xi32, #ttg.slice<{dim = 1, parent = #mma}>>
  // CHECK: tt.make_range {{.*}} : tensor<32xi32, #ttg.slice<{dim = 0, parent = #mma}>>
  // CHECK-NOT: ttg.convert_layout
  // CHECK: tt.store %{{.*}}, %{{.*}}, %{{.*}} : tensor<128x32x!tt.ptr<f32>, #mma>
  tt.func @store_mma_state_without_layout_staging(%base: !tt.ptr<f32>, %state: tensor<128x32xf32, #mma>, %block_v: i32, %dv: i32) {
    %row_stride = arith.constant dense<32> : tensor<128x1xi32, #blocked>
    %row = tt.make_range {end = 128 : i32, start = 0 : i32} : tensor<128xi32, #ttg.slice<{dim = 1, parent = #blocked}>>
    %row2d = tt.expand_dims %row {axis = 1 : i32} : tensor<128xi32, #ttg.slice<{dim = 1, parent = #blocked}>> -> tensor<128x1xi32, #blocked>
    %row_offset = arith.muli %row2d, %row_stride : tensor<128x1xi32, #blocked>
    %base2d = tt.splat %base : !tt.ptr<f32> -> tensor<128x1x!tt.ptr<f32>, #blocked>
    %row_ptr = tt.addptr %base2d, %row_offset : tensor<128x1x!tt.ptr<f32>, #blocked>, tensor<128x1xi32, #blocked>
    %row_ptr_b = tt.broadcast %row_ptr : tensor<128x1x!tt.ptr<f32>, #blocked> -> tensor<128x32x!tt.ptr<f32>, #blocked>

    %block = tt.splat %block_v : i32 -> tensor<32xi32, #ttg.slice<{dim = 0, parent = #blocked}>>
    %col_local = tt.make_range {end = 32 : i32, start = 0 : i32} : tensor<32xi32, #ttg.slice<{dim = 0, parent = #blocked}>>
    %col = arith.addi %col_local, %block : tensor<32xi32, #ttg.slice<{dim = 0, parent = #blocked}>>
    %col2d = tt.expand_dims %col {axis = 0 : i32} : tensor<32xi32, #ttg.slice<{dim = 0, parent = #blocked}>> -> tensor<1x32xi32, #blocked>
    %col_b = tt.broadcast %col2d : tensor<1x32xi32, #blocked> -> tensor<128x32xi32, #blocked>
    %ptr = tt.addptr %row_ptr_b, %col_b : tensor<128x32x!tt.ptr<f32>, #blocked>, tensor<128x32xi32, #blocked>

    %dv_s = tt.splat %dv : i32 -> tensor<32xi32, #ttg.slice<{dim = 0, parent = #blocked}>>
    %mask1 = arith.cmpi slt, %col, %dv_s : tensor<32xi32, #ttg.slice<{dim = 0, parent = #blocked}>>
    %mask2d = tt.expand_dims %mask1 {axis = 0 : i32} : tensor<32xi1, #ttg.slice<{dim = 0, parent = #blocked}>> -> tensor<1x32xi1, #blocked>
    %mask = tt.broadcast %mask2d : tensor<1x32xi1, #blocked> -> tensor<128x32xi1, #blocked>

    %state_blocked = ttg.convert_layout %state : tensor<128x32xf32, #mma> -> tensor<128x32xf32, #blocked>
    tt.store %ptr, %state_blocked, %mask : tensor<128x32x!tt.ptr<f32>, #blocked>
    tt.return
  }
}

// -----

#blocked = #ttg.blocked<{sizePerThread = [1, 1], threadsPerWarp = [1, 32], warpsPerCTA = [4, 1], order = [1, 0]}>
#mma = #ttg.nvidia_mma<{versionMajor = 3, versionMinor = 0, warpsPerCTA = [4, 1], instrShape = [16, 64, 16]}>
#shared = #ttg.swizzled_shared<{vec = 1, perPhase = 1, maxPhase = 1, order = [1, 0]}>
#smem = #ttg.shared_memory

module attributes {tle.enable_encoding_rematerialization, "ttg.num-ctas" = 1 : i32, "ttg.num-warps" = 4 : i32, ttg.target = "cuda:90", "ttg.threads-per-warp" = 32 : i32} {
  // CHECK-LABEL: tt.func @local_store_source_keeps_blocked_across_aliasing_write
  // CHECK: ttg.local_store %{{.*}}, %{{.*}} : tensor<64x64xf32, #mma>
  // CHECK: ttg.local_store %{{.*}}, %{{.*}} : tensor<64x64xbf16, #blocked>
  // CHECK-NOT: ttg.local_store %{{.*}}, %{{.*}} : tensor<64x64xbf16, #mma>
  tt.func @local_store_source_keeps_blocked_across_aliasing_write(
      %src: !ttg.memdesc<64x64xf32, #shared, #smem, mutable>,
      %dst: !ttg.memdesc<64x64xbf16, #shared, #smem, mutable>) {
    %blocked_load = ttg.local_load %src : !ttg.memdesc<64x64xf32, #shared, #smem, mutable> -> tensor<64x64xf32, #blocked>
    %one_blocked = arith.constant dense<1.000000e+00> : tensor<64x64xf32, #blocked>
    %blocked_scaled = arith.mulf %blocked_load, %one_blocked : tensor<64x64xf32, #blocked>

    %mma_load = ttg.local_load %src : !ttg.memdesc<64x64xf32, #shared, #smem, mutable> -> tensor<64x64xf32, #mma>
    %one_mma = arith.constant dense<1.000000e+00> : tensor<64x64xf32, #mma>
    %mma_scaled = arith.mulf %mma_load, %one_mma : tensor<64x64xf32, #mma>
    ttg.local_store %mma_scaled, %src : tensor<64x64xf32, #mma> -> !ttg.memdesc<64x64xf32, #shared, #smem, mutable>

    %blocked_exp = math.exp2 %blocked_scaled : tensor<64x64xf32, #blocked>
    %blocked_sum = arith.addf %blocked_exp, %one_blocked : tensor<64x64xf32, #blocked>
    %blocked_store_value = arith.truncf %blocked_sum : tensor<64x64xf32, #blocked> to tensor<64x64xbf16, #blocked>
    ttg.local_store %blocked_store_value, %dst : tensor<64x64xbf16, #blocked> -> !ttg.memdesc<64x64xbf16, #shared, #smem, mutable>
    tt.return
  }
}

// -----

#blocked = #ttg.blocked<{sizePerThread = [1, 1], threadsPerWarp = [1, 32], warpsPerCTA = [4, 1], order = [1, 0]}>
#mma = #ttg.nvidia_mma<{versionMajor = 3, versionMinor = 0, warpsPerCTA = [4, 1], instrShape = [16, 64, 16]}>
#shared = #ttg.swizzled_shared<{vec = 1, perPhase = 1, maxPhase = 1, order = [1, 0]}>
#smem = #ttg.shared_memory

module attributes {tle.enable_encoding_rematerialization, "ttg.num-ctas" = 1 : i32, "ttg.num-warps" = 4 : i32, ttg.target = "cuda:90", "ttg.threads-per-warp" = 32 : i32} {
  // CHECK-LABEL: tt.func @local_store_source_reuses_available_mma_subtree
  // CHECK: math.exp2 {{.*}} : tensor<64x64xf32, #mma>
  // CHECK: arith.addf {{.*}} : tensor<64x64xf32, #mma>
  // CHECK: arith.truncf {{.*}} : tensor<64x64xf32, #mma> to tensor<64x64xbf16, #mma>
  // CHECK: ttg.local_store %{{.*}}, %{{.*}} : tensor<64x64xbf16, #mma>
  // CHECK-NOT: ttg.local_store %{{.*}}, %{{.*}} : tensor<64x64xbf16, #blocked>
  tt.func @local_store_source_reuses_available_mma_subtree(
      %src: !ttg.memdesc<64x64xf32, #shared, #smem, mutable>,
      %dst: !ttg.memdesc<64x64xbf16, #shared, #smem, mutable>,
      %sink: !ttg.memdesc<64x64xf32, #shared, #smem, mutable>) {
    %blocked_load = ttg.local_load %src : !ttg.memdesc<64x64xf32, #shared, #smem, mutable> -> tensor<64x64xf32, #blocked>
    %one_blocked = arith.constant dense<1.000000e+00> : tensor<64x64xf32, #blocked>
    %blocked_scaled = arith.mulf %blocked_load, %one_blocked : tensor<64x64xf32, #blocked>

    %mma_load = ttg.local_load %src : !ttg.memdesc<64x64xf32, #shared, #smem, mutable> -> tensor<64x64xf32, #mma>
    %one_mma = arith.constant dense<1.000000e+00> : tensor<64x64xf32, #mma>
    %mma_scaled = arith.mulf %mma_load, %one_mma : tensor<64x64xf32, #mma>

    %blocked_exp = math.exp2 %blocked_scaled : tensor<64x64xf32, #blocked>
    %blocked_sum = arith.addf %blocked_exp, %one_blocked : tensor<64x64xf32, #blocked>
    %blocked_store_value = arith.truncf %blocked_sum : tensor<64x64xf32, #blocked> to tensor<64x64xbf16, #blocked>
    ttg.local_store %blocked_store_value, %dst : tensor<64x64xbf16, #blocked> -> !ttg.memdesc<64x64xbf16, #shared, #smem, mutable>
    ttg.local_store %mma_scaled, %sink : tensor<64x64xf32, #mma> -> !ttg.memdesc<64x64xf32, #shared, #smem, mutable>
    tt.return
  }
}

// -----

#blocked = #ttg.blocked<{sizePerThread = [1, 1], threadsPerWarp = [32, 1], warpsPerCTA = [2, 2], order = [0, 1]}>
#mma = #ttg.nvidia_mma<{versionMajor = 3, versionMinor = 0, warpsPerCTA = [4, 1], instrShape = [16, 64, 16]}>
#shared = #ttg.nvmma_shared<{swizzlingByteWidth = 128, transposed = false, elementBitWidth = 16}>
#smem = #ttg.shared_memory

module attributes {tle.enable_encoding_rematerialization, "ttg.num-ctas" = 1 : i32, "ttg.num-warps" = 4 : i32, ttg.target = "cuda:90", "ttg.threads-per-warp" = 32 : i32} {
  // CHECK-LABEL: tt.func @local_store_rollback_erases_remat_chain_in_reverse
  // CHECK-NOT: tt.splat {{.*}} #mma
  // CHECK: ttg.local_store %{{.*}}, %{{.*}} : tensor<64x64xf32, #blocked>
  // CHECK: tt.return %{{.*}} : tensor<64x64xf32, #mma>
  tt.func @local_store_rollback_erases_remat_chain_in_reverse(
      %base: i64,
      %unremat: tensor<64x64xf32, #blocked>,
      %dst: !ttg.memdesc<64x64xf32, #shared, #smem, mutable>) -> tensor<64x64xf32, #mma> {
    %cst_mma = arith.constant dense<0.000000e+00> : tensor<64x64xf32, #mma>
    %cst_blk = arith.constant dense<0.000000e+00> : tensor<64x64xf32, #blocked>
    %range = tt.make_range {end = 64 : i32, start = 0 : i32} : tensor<64xi32, #ttg.slice<{dim = 1, parent = #blocked}>>
    %ext = arith.extsi %range : tensor<64xi32, #ttg.slice<{dim = 1, parent = #blocked}>> to tensor<64xi64, #ttg.slice<{dim = 1, parent = #blocked}>>
    %splat = tt.splat %base : i64 -> tensor<64xi64, #ttg.slice<{dim = 1, parent = #blocked}>>
    %idx = arith.addi %splat, %ext : tensor<64xi64, #ttg.slice<{dim = 1, parent = #blocked}>>
    %c0 = arith.constant dense<0> : tensor<64xi64, #ttg.slice<{dim = 1, parent = #blocked}>>
    %cmp = arith.cmpi slt, %idx, %c0 : tensor<64xi64, #ttg.slice<{dim = 1, parent = #blocked}>>
    %exp = tt.expand_dims %cmp {axis = 1 : i32} : tensor<64xi1, #ttg.slice<{dim = 1, parent = #blocked}>> -> tensor<64x1xi1, #blocked>
    %cond = tt.broadcast %exp : tensor<64x1xi1, #blocked> -> tensor<64x64xi1, #blocked>
    %sel = arith.select %cond, %unremat, %cst_blk : tensor<64x64xi1, #blocked>, tensor<64x64xf32, #blocked>
    ttg.local_store %sel, %dst : tensor<64x64xf32, #blocked> -> !ttg.memdesc<64x64xf32, #shared, #smem, mutable>
    tt.return %cst_mma : tensor<64x64xf32, #mma>
  }
}

// -----

#blocked = #ttg.blocked<{sizePerThread = [1, 8], threadsPerWarp = [2, 16], warpsPerCTA = [4, 1], order = [1, 0]}>
#mma = #ttg.nvidia_mma<{versionMajor = 3, versionMinor = 0, warpsPerCTA = [4, 1], instrShape = [16, 128, 16]}>

module attributes {tle.enable_encoding_rematerialization, "ttg.num-ctas" = 1 : i32, "ttg.num-warps" = 4 : i32, ttg.target = "cuda:90", "ttg.threads-per-warp" = 32 : i32} {
  // CHECK-LABEL: tt.func @store_mask_failure_rollback_erases_ptr_chain_in_reverse
  // CHECK-NOT: tt.addptr {{.*}} #mma
  // CHECK: ttg.convert_layout %{{.*}} : tensor<64x128xbf16, #mma> -> tensor<64x128xbf16, #blocked>
  // CHECK: tt.store %{{.*}}, %{{.*}}, %{{.*}} : tensor<64x128x!tt.ptr<bf16>, #blocked>
  tt.func @store_mask_failure_rollback_erases_ptr_chain_in_reverse(
      %ptr_base: !tt.ptr<bf16>,
      %val_mma: tensor<64x128xbf16, #mma>,
      %mask_unremat: tensor<64x128xi1, #blocked>) {
    %range = tt.make_range {end = 128 : i32, start = 0 : i32} : tensor<128xi32, #ttg.slice<{dim = 0, parent = #blocked}>>
    %exp = tt.expand_dims %range {axis = 0 : i32} : tensor<128xi32, #ttg.slice<{dim = 0, parent = #blocked}>> -> tensor<1x128xi32, #blocked>
    %off = tt.broadcast %exp : tensor<1x128xi32, #blocked> -> tensor<64x128xi32, #blocked>
    %ptr_splat = tt.splat %ptr_base : !tt.ptr<bf16> -> tensor<64x128x!tt.ptr<bf16>, #blocked>
    %ptr = tt.addptr %ptr_splat, %off : tensor<64x128x!tt.ptr<bf16>, #blocked>, tensor<64x128xi32, #blocked>
    %val_blk = ttg.convert_layout %val_mma : tensor<64x128xbf16, #mma> -> tensor<64x128xbf16, #blocked>
    tt.store %ptr, %val_blk, %mask_unremat : tensor<64x128x!tt.ptr<bf16>, #blocked>
    tt.return
  }
}
