// RUN: triton-opt %s -split-input-file --tritoniluvatargpu-update-async-wait-count | FileCheck %s
// RUN: triton-opt %s -split-input-file --tritoniluvatargpu-update-async-wait-count --tritoniluvatargpu-update-async-wait-count | FileCheck %s

// fp16 64x64, smeWarpsPerCTA=[2,2] → each SME async_copy emits K=2 loads/warp.

#blocked = #ttg.blocked<{sizePerThread = [1, 8], threadsPerWarp = [16, 4], warpsPerCTA = [2, 2], order = [1, 0], smeMask = false, smeWarpsPerCTA = [2, 2], loadType = 1}>
#shared = #ttg.swizzled_shared<{vec = 32, perPhase = 1, maxPhase = 1, order = [1, 0], useTcu = true}>
#smem = #ttg.shared_memory
module attributes {"ttg.num-ctas" = 1 : i32, "ttg.num-warps" = 4 : i32, ttg.target = "cuda:71", "ttg.threads-per-warp" = 64 : i32} {

  // CHECK-LABEL: @simple_sme_waitcnt
  tt.func public @simple_sme_waitcnt(
        %mem0: !ttg.memdesc<64x64xf16, #shared, #smem, mutable>,
        %ptr0: tensor<64x64x!tt.ptr<f16>, #blocked>,
        %mem1: !ttg.memdesc<64x64xf16, #shared, #smem, mutable>,
        %ptr1: tensor<64x64x!tt.ptr<f16>, #blocked>,
        %stride: i32) {
    ttg.async_copy_global_to_local %ptr0, %mem0 inputStride %stride : i32 : tensor<64x64x!tt.ptr<f16>, #blocked> -> <64x64xf16, #shared, #smem, mutable>
    ttg.async_commit_group
    ttg.async_copy_global_to_local %ptr1, %mem1 inputStride %stride : i32 : tensor<64x64x!tt.ptr<f16>, #blocked> -> <64x64xf16, #shared, #smem, mutable>
    ttg.async_commit_group

    // wait_group(0) → G2S_CNT = 0
    // CHECK: ttg.async_wait {{{.*}}num = 0 : i32{{.*}}ttg.iluvatar.g2sWaitCnt
    ttg.async_wait {num = 0 : i32}
    // wait_group(1) leaves the newest group (K=2)
    // CHECK: ttg.async_wait {{{.*}}num = 2 : i32{{.*}}ttg.iluvatar.g2sWaitCnt
    ttg.async_wait {num = 1 : i32}
    // wait_group(2) leaves both groups (K+K=4)
    // CHECK: ttg.async_wait {{{.*}}num = 4 : i32{{.*}}ttg.iluvatar.g2sWaitCnt
    ttg.async_wait {num = 2 : i32}

    tt.return
  }

  // Token dependencies override the original group count. Waiting for both
  // groups must cover the newer token as well, leaving no outstanding loads.
  // CHECK-LABEL: @token_dependencies
  tt.func public @token_dependencies(
      %ptr: tensor<64x64x!tt.ptr<f16>, #blocked>,
      %mem0: !ttg.memdesc<64x64xf16, #shared, #smem, mutable>,
      %mem1: !ttg.memdesc<64x64xf16, #shared, #smem, mutable>, %stride: i32) {
    %copy0 = ttg.async_copy_global_to_local %ptr, %mem0 inputStride %stride : i32 : tensor<64x64x!tt.ptr<f16>, #blocked> -> <64x64xf16, #shared, #smem, mutable>
    %old = ttg.async_commit_group tokens %copy0
    %copy1 = ttg.async_copy_global_to_local %ptr, %mem1 inputStride %stride : i32 : tensor<64x64x!tt.ptr<f16>, #blocked> -> <64x64xf16, #shared, #smem, mutable>
    %new = ttg.async_commit_group tokens %copy1
    // CHECK: ttg.async_wait {{.*}}num = 2 : i32, ttg.iluvatar.g2sWaitCnt
    ttg.async_wait %old {num = 1 : i32}
    // CHECK: ttg.async_wait {{.*}}num = 0 : i32, ttg.iluvatar.g2sWaitCnt
    ttg.async_wait %old, %new {num = 1 : i32}
    tt.return
  }

  // BlockPingpong creates native queue waits and merges token inputs after
  // count resolution. A later invocation must not reinterpret those counts.
  // CHECK-LABEL: @preserve_native_counts
  // CHECK: ttg.async_wait {{.*}}num = 2 : i32, ttg.iluvatar.g2sWaitCnt
  // CHECK-NEXT: {{.*}}ttg.async_wait {num = 0 : i32, ttg.iluvatar.g2sWaitCnt}
  // CHECK-NEXT: tt.return
  tt.func public @preserve_native_counts(%token: !ttg.async.token) {
    ttg.async_wait %token {num = 2 : i32, ttg.iluvatar.g2sWaitCnt}
    ttg.async_wait {num = 0 : i32, ttg.iluvatar.g2sWaitCnt}
    tt.return
  }
}

// -----

// Test scf.if without else region in def chain (upstream #9034).

#blocked = #ttg.blocked<{sizePerThread = [1, 8], threadsPerWarp = [16, 4], warpsPerCTA = [2, 2], order = [1, 0], smeMask = false, smeWarpsPerCTA = [2, 2], loadType = 1}>
#shared = #ttg.swizzled_shared<{vec = 32, perPhase = 1, maxPhase = 1, order = [1, 0], useTcu = true}>
#smem = #ttg.shared_memory
module attributes {"ttg.num-ctas" = 1 : i32, "ttg.num-warps" = 4 : i32, ttg.target = "cuda:71", "ttg.threads-per-warp" = 64 : i32} {
  // CHECK-LABEL: @scf_if_without_else
  tt.func public @scf_if_without_else(
        %mem0: !ttg.memdesc<64x64xf16, #shared, #smem, mutable>,
        %ptr0: tensor<64x64x!tt.ptr<f16>, #blocked>,
        %stride: i32, %cond: i1) {
    // Emits K=2 SME loads
    %0 = ttg.async_copy_global_to_local %ptr0, %mem0 inputStride %stride : i32 : tensor<64x64x!tt.ptr<f16>, #blocked> -> <64x64xf16, #shared, #smem, mutable>
    %1 = ttg.async_commit_group tokens %0

    // For scf.if without else region, the else path contributes 0 instructions;
    // so the minimum across both paths is 0.
    scf.if %cond {
      // Emits K=2 SME loads inside the if
      %inner = ttg.async_copy_global_to_local %ptr0, %mem0 inputStride %stride : i32 : tensor<64x64x!tt.ptr<f16>, #blocked> -> <64x64xf16, #shared, #smem, mutable>
      %inner_commit = ttg.async_commit_group tokens %inner
    }

    %10 = ttg.async_wait %1 {num = 0 : i32}
    tt.return
  }
}
