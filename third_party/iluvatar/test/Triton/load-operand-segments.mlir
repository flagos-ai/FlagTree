// RUN: triton-opt %s | triton-opt | FileCheck %s

// tt.load has three optional operands, so the printed operand list alone does
// not say which ones are present. The printer spells operandSegmentSizes out
// exactly for the combinations the parser could not otherwise recover, namely a
// stride without an other; every combination has to survive a round trip.

module {
  // CHECK-LABEL: @load_operand_segments
  tt.func @load_operand_segments(%ptr: tensor<16x32x!tt.ptr<f16>>,
                                 %mask: tensor<16x32xi1>,
                                 %other: tensor<16x32xf16>,
                                 %stride: i32) {
    // CHECK: tt.load %{{.*}} : tensor<16x32x!tt.ptr<f16>>
    %a = tt.load %ptr : tensor<16x32x!tt.ptr<f16>>

    // CHECK: tt.load %{{.*}}, %{{.*}} : tensor<16x32x!tt.ptr<f16>>
    %b = tt.load %ptr, %mask : tensor<16x32x!tt.ptr<f16>>

    // CHECK: tt.load %{{.*}}, %{{.*}}, %{{.*}} : tensor<16x32x!tt.ptr<f16>>
    %c = tt.load %ptr, %mask, %other : tensor<16x32x!tt.ptr<f16>>

    // A stride with no other: two operands, same as ptr+mask, so the segment
    // sizes have to be printed.
    // CHECK: tt.load %{{.*}}, %{{.*}} {{{.*}}operandSegmentSizes = array<i32: 1, 0, 0, 1>
    %d = tt.load %ptr, %stride {operandSegmentSizes = array<i32: 1, 0, 0, 1>} : tensor<16x32x!tt.ptr<f16>>

    // Likewise three operands that are not ptr+mask+other.
    // CHECK: tt.load %{{.*}}, %{{.*}}, %{{.*}} {{{.*}}operandSegmentSizes = array<i32: 1, 1, 0, 1>
    %e = tt.load %ptr, %mask, %stride {operandSegmentSizes = array<i32: 1, 1, 0, 1>} : tensor<16x32x!tt.ptr<f16>>

    // All four present is unambiguous by count, so the sizes stay elided.
    // CHECK: tt.load %{{.*}}, %{{.*}}, %{{.*}}, %{{.*}} : tensor<16x32x!tt.ptr<f16>>
    %f = tt.load %ptr, %mask, %other, %stride : tensor<16x32x!tt.ptr<f16>>

    tt.return
  }
}
