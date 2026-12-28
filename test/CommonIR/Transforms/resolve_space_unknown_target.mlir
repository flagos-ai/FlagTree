// RUN: not triton-opt %s --tile-resolve-memory-space="target=cuda" 2>&1 | FileCheck %s

// Only ascend is implemented. A target nobody wrote a mapping for is an
// error, not a silent pass-through that would reach mapMemSpaceToHIVM's
// llvm_unreachable.

// CHECK: unknown target 'cuda', expected ascend
module {
  tt.func public @unknown_target() {
    %l = tile.alloc {space = 8 : i64} : <[1024], f32, local>
    tt.return
  }
}
