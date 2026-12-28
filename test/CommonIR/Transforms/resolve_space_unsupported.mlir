// RUN: not triton-opt %s --tile-resolve-memory-space="target=ascend" 2>&1 | FileCheck %s

// shared has no Ascend equivalent. Reporting it beats mapping it to a guess.

// CHECK: memory space has no ascend equivalent
module {
  tt.func public @shared_space() {
    %s = tile.alloc {space = 7 : i64} : <[1024], f32, shared>
    tt.return
  }
}
