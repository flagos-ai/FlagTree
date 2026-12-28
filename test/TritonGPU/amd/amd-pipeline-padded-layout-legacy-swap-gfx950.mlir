// RUN: triton-opt %s -split-input-file -tritonamdgpu-pipeline="use_async_copy=1" | FileCheck %s
// FlagTree-original, not upstream.
//
// Regression test for the hpc-ops bf16 attention prefill K tile (BM=128, BN=64, D=128,
// bf16, kWidth=8, mfma32, K-dim contiguous): a 64x128 f16 dot operand whose K dimension
// (128 elements = 256 bytes) sits exactly at the `kDim < 256/elemByteWidth` boundary that
// `composePaddedLayoutForAsyncCopyCDNA4`'s "Fixup for KContig and mfma32" block gates on,
// and whose dynamic `wrap` already equals `bestWrap` (16) without the `useBestWrap` override
// firing.
//
// Before upstream #9074, this fixup's row-16/row-32 base swap ran unconditionally whenever
// isKContig && mfmaNonKDim == 32. #9074 added both the `useBestWrap` and `kDim < 256/
// elemByteWidth` gates; for this shape both evaluate false (useBestWrap is only set when the
// override actually changes `wrap`, and kDim == 256/elemByteWidth fails `<`), so the swap
// upstream always did for this tile silently stopped happening -- reordering two padding
// bases of the LDS layout and measurably regressing this hpc-ops kernel at S=2048 (see the
// commit message this test is attached to). The fix restores the swap whenever the tensor
// already qualified for a padded layout under the pre-#9074 thresholds (16-bit element,
// >= 16KB load, >= 16 rows on both dimensions), which this tile does.
//
// CHECK: #ttg.padded_shared
// CHECK-SAME: [32, 0], [16, 0]
// CHECK-LABEL: hpcops_k_tile_boundary

#blocked = #ttg.blocked<{sizePerThread = [1, 8], threadsPerWarp = [1, 64], warpsPerCTA = [1, 1], order = [1, 0]}>
#blocked1 = #ttg.blocked<{sizePerThread = [8, 1], threadsPerWarp = [32, 2], warpsPerCTA = [1, 1], order = [1, 0]}>
#mma = #ttg.amd_mfma<{version = 4, warpsPerCTA = [1, 1], instrShape = [32, 32, 16], isTransposed = true}>
module attributes {"ttg.num-ctas" = 1 : i32, "ttg.num-warps" = 1 : i32, ttg.target = "hip:gfx950", "ttg.threads-per-warp" = 64 : i32} {
  tt.func @hpcops_k_tile_boundary(%arg0: !tt.ptr<f16> {tt.divisibility = 16 : i32}, %arg1: !tt.ptr<f16> {tt.divisibility = 16 : i32}) {
    %cst = arith.constant dense<0.000000e+00> : tensor<64x16xf32, #mma>
    %c0_i32 = arith.constant 0 : i32
    %c1_i32 = arith.constant 1 : i32
    %c4_i32 = arith.constant 4 : i32
    %0 = tt.make_range {end = 128 : i32, start = 0 : i32} : tensor<128xi32, #ttg.slice<{dim = 0, parent = #blocked}>>
    %1 = tt.expand_dims %0 {axis = 0 : i32} : tensor<128xi32, #ttg.slice<{dim = 0, parent = #blocked}>> -> tensor<1x128xi32, #blocked>
    %2 = tt.broadcast %1 : tensor<1x128xi32, #blocked> -> tensor<64x128xi32, #blocked>
    %3 = tt.splat %arg0 : !tt.ptr<f16> -> tensor<64x128x!tt.ptr<f16>, #blocked>
    %4 = tt.addptr %3, %2 : tensor<64x128x!tt.ptr<f16>, #blocked>, tensor<64x128xi32, #blocked>
    %5 = tt.make_range {end = 16 : i32, start = 0 : i32} : tensor<16xi32, #ttg.slice<{dim = 0, parent = #blocked1}>>
    %6 = tt.expand_dims %5 {axis = 0 : i32} : tensor<16xi32, #ttg.slice<{dim = 0, parent = #blocked1}>> -> tensor<1x16xi32, #blocked1>
    %7 = tt.broadcast %6 : tensor<1x16xi32, #blocked1> -> tensor<128x16xi32, #blocked1>
    %8 = tt.splat %arg1 : !tt.ptr<f16> -> tensor<128x16x!tt.ptr<f16>, #blocked1>
    %9 = tt.addptr %8, %7 : tensor<128x16x!tt.ptr<f16>, #blocked1>, tensor<128x16xi32, #blocked1>

    %10 = scf.for %arg2 = %c0_i32 to %c4_i32 step %c1_i32 iter_args(%arg3 = %cst) -> (tensor<64x16xf32, #mma>)  : i32 {
      %11 = tt.load %4 {loop.cluster = 0 : i32, loop.stage = 0 : i32} : tensor<64x128x!tt.ptr<f16>, #blocked>
      %12 = tt.load %9 {loop.cluster = 0 : i32, loop.stage = 0 : i32} : tensor<128x16x!tt.ptr<f16>, #blocked1>
      %13 = ttg.convert_layout %11 : tensor<64x128xf16, #blocked> -> tensor<64x128xf16, #ttg.dot_op<{opIdx = 0, parent = #mma, kWidth = 8}>>
      %14 = ttg.convert_layout %12 : tensor<128x16xf16, #blocked1> -> tensor<128x16xf16, #ttg.dot_op<{opIdx = 1, parent = #mma, kWidth = 8}>>
      %15 = tt.dot %13, %14, %arg3 {loop.cluster = 1 : i32, loop.stage = 1 : i32} : tensor<64x128xf16, #ttg.dot_op<{opIdx = 0, parent = #mma, kWidth = 8}>> * tensor<128x16xf16, #ttg.dot_op<{opIdx = 1, parent = #mma, kWidth = 8}>> -> tensor<64x16xf32, #mma>
      scf.yield %15 : tensor<64x16xf32, #mma>
    } {tt.scheduled_max_stage = 1 : i32}

    tt.return
  }
}
