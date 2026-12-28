// RUN: triton-opt --triton-to-unstructured %s | FileCheck %s

// A for-loop yield inside an if is not an if result. Its loop-carried
// pointers have a known base and must still lower to integer offsets.
// CHECK-LABEL: tt.func @loop_in_if
// CHECK: scf.if
// CHECK: scf.for {{.*}} -> (tensor<4xi32>)
// CHECK: tts.gather
// CHECK: tts.scatter
// CHECK: scf.yield {{.*}} : tensor<4xi32>
module {
  tt.func @loop_in_if(%base: !tt.ptr<f32>, %out: !tt.ptr<f32>,
                     %offsets: tensor<4xi32>, %condition: i1) {
    %c0 = arith.constant 0 : i32
    %c1 = arith.constant 1 : i32
    %c2 = arith.constant 2 : i32
    %step = arith.constant dense<4> : tensor<4xi32>
    scf.if %condition {
      %p = tt.splat %base : !tt.ptr<f32> -> tensor<4x!tt.ptr<f32>>
      %initial = tt.addptr %p, %offsets : tensor<4x!tt.ptr<f32>>, tensor<4xi32>
      %o = tt.splat %out : !tt.ptr<f32> -> tensor<4x!tt.ptr<f32>>
      %dst = tt.addptr %o, %offsets : tensor<4x!tt.ptr<f32>>, tensor<4xi32>
      %result = scf.for %i = %c0 to %c2 step %c1 iter_args(%ptr = %initial)
          -> (tensor<4x!tt.ptr<f32>>) : i32 {
        %value = tt.load %ptr : tensor<4x!tt.ptr<f32>>
        tt.store %dst, %value : tensor<4x!tt.ptr<f32>>
        %next = tt.addptr %ptr, %step : tensor<4x!tt.ptr<f32>>, tensor<4xi32>
        scf.yield %next : tensor<4x!tt.ptr<f32>>
      }
    }
    tt.return
  }
}
