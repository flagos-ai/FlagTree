// RUN: triton-opt --triton-to-commonir='enable=true' %s | FileCheck %s

// A scalar pointer load has no tile.copy lowering, so it passes through
// untouched instead of failing the pass.

// CHECK-LABEL: tt.func @unraisable_pointer_passthrough
// CHECK: tt.load
// CHECK-NOT: tile.
tt.func @unraisable_pointer_passthrough(%base: !tt.ptr<f32>) -> f32 {
  %v = tt.load %base : !tt.ptr<f32>
  tt.return %v : f32
}
