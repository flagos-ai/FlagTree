// RUN: triton-opt %s --tritoniluvatargpu-sme-load="compute-capability=71" | FileCheck %s
// MR's 16-bit useTcu layout serves both dot and ordinary readers directly.
// Unsupported widths must still decline before changing the allocation.
#blocked = #ttg.blocked<{sizePerThread = [1, 4], threadsPerWarp = [16, 4], warpsPerCTA = [1, 4], order = [1, 0]}>
#mma = #ttg.iluvatar_mma<{versionMajor = 1, versionMinor = 0, warpsPerCTA = [2, 2], instrShape = [16, 16, 16]}>
#a = #ttg.dot_op<{opIdx = 0, parent = #mma, kWidth = 2, useSme = 64}>
#shared = #ttg.swizzled_shared<{vec = 32, perPhase = 1, maxPhase = 1, order = [1, 0], useTcu = true}>
#a32 = #ttg.dot_op<{opIdx = 0, parent = #mma, kWidth = 1, useSme = 64}>
#shared32 = #ttg.swizzled_shared<{vec = 16, perPhase = 1, maxPhase = 1, order = [1, 0], useTcu = true}>
#smem = #ttg.shared_memory
module attributes {"ttg.num-warps" = 4 : i32, "ttg.num-ctas" = 1 : i32, "ttg.threads-per-warp" = 64 : i32, ttg.target = "cuda:71"} {
  // CHECK-LABEL: @mr_mixed_allocation
  tt.func @mr_mixed_allocation(%ptr: tensor<64x64x!tt.ptr<bf16>, #blocked>) -> (tensor<64x64xbf16, #a>, tensor<64x64xbf16, #blocked>) {
    // CHECK: %[[X:.*]] = tt.load
    // CHECK-NOT: tt.load
    // CHECK: %[[BUF:.*]] = ttg.local_alloc %[[X]]
    // CHECK-NOT: ttg.memdesc_reinterpret
    // CHECK: %[[PLAIN:.*]] = ttg.local_load %[[BUF]] {{.*}} -> tensor<64x64xbf16, #blocked{{[0-9]*}}>
    // CHECK: ttg.local_load %[[BUF]]
    // CHECK: arith.addf %[[PLAIN]], %[[PLAIN]]
    // CHECK-NOT: tt.load
    %x = tt.load %ptr : tensor<64x64x!tt.ptr<bf16>, #blocked>
    %buf = ttg.local_alloc %x : (tensor<64x64xbf16, #blocked>) -> !ttg.memdesc<64x64xbf16, #shared, #smem>
    %a = ttg.local_load %buf : !ttg.memdesc<64x64xbf16, #shared, #smem> -> tensor<64x64xbf16, #a>
    %ordinary = arith.addf %x, %x : tensor<64x64xbf16, #blocked>
    tt.return %a, %ordinary : tensor<64x64xbf16, #a>, tensor<64x64xbf16, #blocked>
  }

  // CHECK-LABEL: @mr_mixed_allocation_unsupported_width
  tt.func @mr_mixed_allocation_unsupported_width(%ptr: tensor<64x64x!tt.ptr<f32>, #blocked>) -> (tensor<64x64xf32, #a32>, tensor<64x64xf32, #blocked>) {
    // CHECK: %[[X:.*]] = tt.load
    // CHECK-NOT: tt.load
    // CHECK: ttg.local_alloc %[[X]]
    // CHECK: ttg.local_load
    // CHECK: arith.addf %[[X]], %[[X]]
    // CHECK-NOT: tt.load
    %x = tt.load %ptr : tensor<64x64x!tt.ptr<f32>, #blocked>
    %buf = ttg.local_alloc %x : (tensor<64x64xf32, #blocked>) -> !ttg.memdesc<64x64xf32, #shared32, #smem>
    %a = ttg.local_load %buf : !ttg.memdesc<64x64xf32, #shared32, #smem> -> tensor<64x64xf32, #a32>
    %ordinary = arith.addf %x, %x : tensor<64x64xf32, #blocked>
    tt.return %a, %ordinary : tensor<64x64xf32, #a32>, tensor<64x64xf32, #blocked>
  }
  // Ordinary uses may precede the allocation selected for the SME reader.
  // CHECK-LABEL: @mr_ordinary_reader_first
  tt.func @mr_ordinary_reader_first(%ptr: tensor<64x64x!tt.ptr<bf16>, #blocked>) -> (tensor<64x64xbf16, #a>, tensor<64x64xbf16, #blocked>) {
    // CHECK: %[[X:.*]] = tt.load
    // CHECK: %[[BUF:.*]] = ttg.local_alloc %[[X]]
    // CHECK: %[[PLAIN:.*]] = ttg.local_load %[[BUF]] {{.*}} -> tensor<64x64xbf16, #blocked{{[0-9]*}}>
    // CHECK: arith.addf %[[PLAIN]], %[[PLAIN]]
    // CHECK: ttg.local_load %[[BUF]]
    %x = tt.load %ptr : tensor<64x64x!tt.ptr<bf16>, #blocked>
    %ordinary = arith.addf %x, %x : tensor<64x64xbf16, #blocked>
    %buf = ttg.local_alloc %x : (tensor<64x64xbf16, #blocked>) -> !ttg.memdesc<64x64xbf16, #shared, #smem>
    %a = ttg.local_load %buf : !ttg.memdesc<64x64xbf16, #shared, #smem> -> tensor<64x64xbf16, #a>
    tt.return %a, %ordinary : tensor<64x64xbf16, #a>, tensor<64x64xbf16, #blocked>
  }

  // Existing non-SME local readers have a separate physical-layout contract.
  // Decline before replacing or moving their allocation.
  // CHECK-LABEL: @mr_existing_ordinary_local_reader
  tt.func @mr_existing_ordinary_local_reader(%ptr: tensor<64x64x!tt.ptr<bf16>, #blocked>) -> (tensor<64x64xbf16, #a>, tensor<64x64xbf16, #blocked>) {
    // CHECK: %[[X:.*]] = tt.load
    // CHECK: %[[ORDINARY:.*]] = arith.addf %[[X]], %[[X]]
    // CHECK: %[[BUF:.*]] = ttg.local_alloc %[[X]]
    // CHECK: ttg.local_load %[[BUF]]
    // CHECK: ttg.local_load %[[BUF]]
    // CHECK-NOT: ttg.memdesc_reinterpret
    %x = tt.load %ptr : tensor<64x64x!tt.ptr<bf16>, #blocked>
    %ordinary = arith.addf %x, %x : tensor<64x64xbf16, #blocked>
    %buf = ttg.local_alloc %x : (tensor<64x64xbf16, #blocked>) -> !ttg.memdesc<64x64xbf16, #shared, #smem>
    %a = ttg.local_load %buf : !ttg.memdesc<64x64xbf16, #shared, #smem> -> tensor<64x64xbf16, #a>
    %raw = ttg.local_load %buf : !ttg.memdesc<64x64xbf16, #shared, #smem> -> tensor<64x64xbf16, #blocked>
    %result = arith.addf %ordinary, %raw : tensor<64x64xbf16, #blocked>
    tt.return %a, %result : tensor<64x64xbf16, #a>, tensor<64x64xbf16, #blocked>
  }

}
