// RUN: triton-opt %s -tritongpu-fold-identity-layout-conversions | FileCheck %s

// Explicit identity conversions anchor layout propagation. After layout
// selection, they can disappear while a conversion between layouts remains.
#src = #ttg.blocked<{sizePerThread = [1], threadsPerWarp = [32], warpsPerCTA = [4], order = [0]}>
#dst = #ttg.blocked<{sizePerThread = [2], threadsPerWarp = [32], warpsPerCTA = [4], order = [0]}>
module attributes {"ttg.target" = "cuda:90", "ttg.num-ctas" = 1 : i32, "ttg.num-warps" = 4 : i32, "ttg.threads-per-warp" = 32 : i32} {
  // CHECK-LABEL: tt.func public @finalize
  // CHECK-SAME: %[[INPUT:[a-z0-9]+]]:
  // CHECK-NEXT: %[[RESULT:.*]] = ttg.convert_layout %[[INPUT]]
  // CHECK-NEXT: tt.return %[[RESULT]]
  tt.func public @finalize(%arg0: tensor<256xi32, #src>) -> tensor<256xi32, #dst> {
    %same = ttg.convert_layout %arg0 {tle.explicit_encoding.0 = #src} : tensor<256xi32, #src> -> tensor<256xi32, #src>
    %different = ttg.convert_layout %same {tle.explicit_encoding.0 = #dst} : tensor<256xi32, #src> -> tensor<256xi32, #dst>
    tt.return %different : tensor<256xi32, #dst>
  }
}
