// RUN: triton-opt %s --triton-to-commonir="enable=true" --tile-resolve-memory-space="target=ascend" --commonir-to-hivm="direct-gm-access=true" --verify-diagnostics

// The direct path needs a base pointer that already stands on a memref, which
// is what commonir-tv-ptr-legalize puts there. Materializing tt.ptr -> memref
// at the point of use instead is the direction nothing downstream resolves, so
// a bare pointer argument is refused rather than bridged.
module {
  tt.func public @plain_pointer_arg(%arg0: !tt.ptr<f32>) -> tensor<1024xf32> {
    %offs = tt.make_range {end = 1024 : i32, start = 0 : i32} : tensor<1024xi32>
    %base = tt.splat %arg0 : !tt.ptr<f32> -> tensor<1024x!tt.ptr<f32>>
    %ptrs = tt.addptr %base, %offs : tensor<1024x!tt.ptr<f32>>, tensor<1024xi32>
    // expected-error @below {{address expression is not an affine tile over a GM memref}}
    %v = tt.load %ptrs : tensor<1024x!tt.ptr<f32>>
    tt.return %v : tensor<1024xf32>
  }
}
