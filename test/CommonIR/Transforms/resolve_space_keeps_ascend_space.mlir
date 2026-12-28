// RUN: triton-opt %s --tile-resolve-memory-space="target=ascend" | FileCheck %s

// An Ascend space is already resolved, so the pass is a no-op on IR from the
// TLE DSA frontend.
module {
  // CHECK-LABEL: tt.func public @already_resolved
  // CHECK: tile.alloc {space = 1 : i64} : <[128, 128], f16, l1>
  // CHECK: tile.alloc {space = 4 : i64} : <[128, 128], f32, l0c>
  tt.func public @already_resolved() {
    %a = tile.alloc {space = 1 : i64} : <[128, 128], f16, l1>
    %c = tile.alloc {space = 4 : i64} : <[128, 128], f32, l0c>
    tt.return
  }
}
