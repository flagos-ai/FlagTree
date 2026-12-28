// RUN: triton-opt %s --triton-to-commonir="enable=true" --tile-resolve-memory-space="target=ascend" --commonir-to-hivm="direct-gm-access=true" --verify-diagnostics

// Predication on this path is a subview clipped at the tile origin, so it can
// express an upper bound and nothing else. `i >= n` keeps a suffix, which is a
// different shape of access; it is refused rather than approximated by a
// prefix of the same length, which would move the wrong lanes.
module {
  tt.func public @suffix_mask(%arg0: memref<?xf32, #hivm.address_space<gm>>, %n: i32) -> tensor<1024xf32> {
    %cst = arith.constant dense<0.000000e+00> : tensor<1024xf32>
    %ptr = builtin.unrealized_conversion_cast %arg0 : memref<?xf32, #hivm.address_space<gm>> to !tt.ptr<f32>
    %offs = tt.make_range {end = 1024 : i32, start = 0 : i32} : tensor<1024xi32>
    %lim = tt.splat %n : i32 -> tensor<1024xi32>
    %mask = arith.cmpi sge, %offs, %lim : tensor<1024xi32>
    %base = tt.splat %ptr : !tt.ptr<f32> -> tensor<1024x!tt.ptr<f32>>
    %ptrs = tt.addptr %base, %offs : tensor<1024x!tt.ptr<f32>>, tensor<1024xi32>
    // The second diagnostic is the cascade: the tile.alloc on the other side of
    // this copy has already become a memref by the time the copy is refused, and
    // CopyOp::verify wants a !tile.buf there. It is what stops the pipeline, so
    // a refusal cannot be mistaken for a compiling kernel.
    // expected-error @below {{only an upper bound on each dimension works}}
    // expected-error @below {{masked copy requires exactly one buffer}}
    %v = tt.load %ptrs, %mask, %cst : tensor<1024x!tt.ptr<f32>>
    tt.return %v : tensor<1024xf32>
  }
}
