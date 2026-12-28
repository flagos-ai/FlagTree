// RUN: triton-opt %s --tile-resolve-memory-space="target=ascend" | FileCheck %s

// The generic spaces a target-neutral producer emits become the spaces the
// chip actually has: local -> ub (5), global -> gm (0). The space is a type
// parameter as well as an attribute, so both move.
module {
  // CHECK-LABEL: tt.func public @resolve
  // CHECK: tile.alloc {space = 5 : i64} : <[1024], f32, ub>
  // CHECK: tile.alloc {space = 0 : i64} : <[1024], f32, gm>
  // CHECK-NOT: local
  // CHECK-NOT: global
  tt.func public @resolve() {
    %local = tile.alloc {space = 8 : i64} : <[1024], f32, local>
    %global = tile.alloc {space = 6 : i64} : <[1024], f32, global>
    tt.return
  }
}
