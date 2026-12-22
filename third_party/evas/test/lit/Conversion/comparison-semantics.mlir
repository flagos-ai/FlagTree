// Copyright 2025-     FlagOS Contributors
// SPDX-License-Identifier: MIT
// RUN: triton-opt --evas-triton-arith-to-linalg -split-input-file %s | FileCheck %s

// CHECK-LABEL: @cmp_eq
// CHECK: kernel.bitwise_xor
// CHECK: kernel.equal
module {
  tt.func @cmp_eq(%a: tensor<16xi32>, %b: tensor<16xi32>) -> tensor<16xi1> {
    %r = arith.cmpi eq, %a, %b : tensor<16xi32>
    tt.return %r : tensor<16xi1>
  }
}
// -----

// CHECK-LABEL: @cmp_ne
// CHECK: kernel.bitwise_xor
// CHECK: kernel.not_equal
module {
  tt.func @cmp_ne(%a: tensor<16xi32>, %b: tensor<16xi32>) -> tensor<16xi1> {
    %r = arith.cmpi ne, %a, %b : tensor<16xi32>
    tt.return %r : tensor<16xi1>
  }
}
// -----

// CHECK-LABEL: @cmp_slt
// CHECK: kernel.bitwise_xor
// CHECK-COUNT-2: kernel.shift_right_logical
// CHECK-COUNT-2: kernel.bitwise_and
// CHECK: kernel.less
// CHECK: kernel.equal
// CHECK: kernel.less
// CHECK: kernel.bitwise_and
// CHECK: kernel.bitwise_or
module {
  tt.func @cmp_slt(%a: tensor<16xi32>, %b: tensor<16xi32>) -> tensor<16xi1> {
    %r = arith.cmpi slt, %a, %b : tensor<16xi32>
    tt.return %r : tensor<16xi1>
  }
}
// -----

// CHECK-LABEL: @cmp_sle
// CHECK: kernel.bitwise_xor
// CHECK-COUNT-2: kernel.shift_right_logical
// CHECK-COUNT-2: kernel.bitwise_and
// CHECK: kernel.less
// CHECK: kernel.equal
// CHECK: kernel.less
// CHECK: kernel.bitwise_and
// CHECK: kernel.bitwise_or
module {
  tt.func @cmp_sle(%a: tensor<16xi32>, %b: tensor<16xi32>) -> tensor<16xi1> {
    %r = arith.cmpi sle, %a, %b : tensor<16xi32>
    tt.return %r : tensor<16xi1>
  }
}
// -----

// CHECK-LABEL: @cmp_sgt
// CHECK: kernel.bitwise_xor
// CHECK-COUNT-2: kernel.shift_right_logical
// CHECK-COUNT-2: kernel.bitwise_and
// CHECK: kernel.less
// CHECK: kernel.equal
// CHECK: kernel.less
// CHECK: kernel.bitwise_and
// CHECK: kernel.bitwise_or
module {
  tt.func @cmp_sgt(%a: tensor<16xi32>, %b: tensor<16xi32>) -> tensor<16xi1> {
    %r = arith.cmpi sgt, %a, %b : tensor<16xi32>
    tt.return %r : tensor<16xi1>
  }
}
// -----

// CHECK-LABEL: @cmp_sge
// CHECK: kernel.bitwise_xor
// CHECK-COUNT-2: kernel.shift_right_logical
// CHECK-COUNT-2: kernel.bitwise_and
// CHECK: kernel.less
// CHECK: kernel.equal
// CHECK: kernel.less
// CHECK: kernel.bitwise_and
// CHECK: kernel.bitwise_or
module {
  tt.func @cmp_sge(%a: tensor<16xi32>, %b: tensor<16xi32>) -> tensor<16xi1> {
    %r = arith.cmpi sge, %a, %b : tensor<16xi32>
    tt.return %r : tensor<16xi1>
  }
}
// -----

// CHECK-LABEL: @cmp_ult
// CHECK-NOT: kernel.bitwise_xor
// CHECK-COUNT-2: kernel.shift_right_logical
// CHECK-COUNT-2: kernel.bitwise_and
// CHECK: kernel.less
// CHECK: kernel.equal
// CHECK: kernel.less
// CHECK: kernel.bitwise_and
// CHECK: kernel.bitwise_or
module {
  tt.func @cmp_ult(%a: tensor<16xi32>, %b: tensor<16xi32>) -> tensor<16xi1> {
    %r = arith.cmpi ult, %a, %b : tensor<16xi32>
    tt.return %r : tensor<16xi1>
  }
}
// -----

// CHECK-LABEL: @cmp_ule
// CHECK-NOT: kernel.bitwise_xor
// CHECK-COUNT-2: kernel.shift_right_logical
// CHECK-COUNT-2: kernel.bitwise_and
// CHECK: kernel.less
// CHECK: kernel.equal
// CHECK: kernel.less
// CHECK: kernel.bitwise_and
// CHECK: kernel.bitwise_or
module {
  tt.func @cmp_ule(%a: tensor<16xi32>, %b: tensor<16xi32>) -> tensor<16xi1> {
    %r = arith.cmpi ule, %a, %b : tensor<16xi32>
    tt.return %r : tensor<16xi1>
  }
}
// -----

// CHECK-LABEL: @cmp_ugt
// CHECK-NOT: kernel.bitwise_xor
// CHECK-COUNT-2: kernel.shift_right_logical
// CHECK-COUNT-2: kernel.bitwise_and
// CHECK: kernel.less
// CHECK: kernel.equal
// CHECK: kernel.less
// CHECK: kernel.bitwise_and
// CHECK: kernel.bitwise_or
module {
  tt.func @cmp_ugt(%a: tensor<16xi32>, %b: tensor<16xi32>) -> tensor<16xi1> {
    %r = arith.cmpi ugt, %a, %b : tensor<16xi32>
    tt.return %r : tensor<16xi1>
  }
}
// -----

// CHECK-LABEL: @cmp_uge
// CHECK-NOT: kernel.bitwise_xor
// CHECK-COUNT-2: kernel.shift_right_logical
// CHECK-COUNT-2: kernel.bitwise_and
// CHECK: kernel.less
// CHECK: kernel.equal
// CHECK: kernel.less
// CHECK: kernel.bitwise_and
// CHECK: kernel.bitwise_or
module {
  tt.func @cmp_uge(%a: tensor<16xi32>, %b: tensor<16xi32>) -> tensor<16xi1> {
    %r = arith.cmpi uge, %a, %b : tensor<16xi32>
    tt.return %r : tensor<16xi1>
  }
}
// -----

// CHECK-LABEL: @cmp_oeq
// CHECK: kernel.
module {
  tt.func @cmp_oeq(%a: tensor<16xf32>, %b: tensor<16xf32>) -> tensor<16xi1> {
    %r = arith.cmpf oeq, %a, %b : tensor<16xf32>
    tt.return %r : tensor<16xi1>
  }
}
// -----

// CHECK-LABEL: @cmp_one
// CHECK: kernel.equal
// CHECK: kernel.equal
// CHECK: kernel.bitwise_and
module {
  tt.func @cmp_one(%a: tensor<16xf32>, %b: tensor<16xf32>) -> tensor<16xi1> {
    %r = arith.cmpf one, %a, %b : tensor<16xf32>
    tt.return %r : tensor<16xi1>
  }
}
// -----

// CHECK-LABEL: @cmp_olt
// CHECK: kernel.
module {
  tt.func @cmp_olt(%a: tensor<16xf32>, %b: tensor<16xf32>) -> tensor<16xi1> {
    %r = arith.cmpf olt, %a, %b : tensor<16xf32>
    tt.return %r : tensor<16xi1>
  }
}
// -----

// CHECK-LABEL: @cmp_ole
// CHECK: kernel.
module {
  tt.func @cmp_ole(%a: tensor<16xf32>, %b: tensor<16xf32>) -> tensor<16xi1> {
    %r = arith.cmpf ole, %a, %b : tensor<16xf32>
    tt.return %r : tensor<16xi1>
  }
}
// -----

// CHECK-LABEL: @cmp_ogt
// CHECK: kernel.
module {
  tt.func @cmp_ogt(%a: tensor<16xf32>, %b: tensor<16xf32>) -> tensor<16xi1> {
    %r = arith.cmpf ogt, %a, %b : tensor<16xf32>
    tt.return %r : tensor<16xi1>
  }
}
// -----

// CHECK-LABEL: @cmp_oge
// CHECK: kernel.
module {
  tt.func @cmp_oge(%a: tensor<16xf32>, %b: tensor<16xf32>) -> tensor<16xi1> {
    %r = arith.cmpf oge, %a, %b : tensor<16xf32>
    tt.return %r : tensor<16xi1>
  }
}
// -----

// CHECK-LABEL: @cmp_ord
// CHECK: kernel.equal
// CHECK: kernel.equal
// CHECK: kernel.bitwise_and
module {
  tt.func @cmp_ord(%a: tensor<16xf32>, %b: tensor<16xf32>) -> tensor<16xi1> {
    %r = arith.cmpf ord, %a, %b : tensor<16xf32>
    tt.return %r : tensor<16xi1>
  }
}
// -----

// CHECK-LABEL: @cmp_ueq
// CHECK: kernel.equal
// CHECK: kernel.equal
// CHECK: kernel.bitwise_and
// CHECK: kernel.bitwise_xor
// CHECK: kernel.bitwise_or
module {
  tt.func @cmp_ueq(%a: tensor<16xf32>, %b: tensor<16xf32>) -> tensor<16xi1> {
    %r = arith.cmpf ueq, %a, %b : tensor<16xf32>
    tt.return %r : tensor<16xi1>
  }
}
// -----

// CHECK-LABEL: @cmp_une
// CHECK: kernel.
module {
  tt.func @cmp_une(%a: tensor<16xf32>, %b: tensor<16xf32>) -> tensor<16xi1> {
    %r = arith.cmpf une, %a, %b : tensor<16xf32>
    tt.return %r : tensor<16xi1>
  }
}
// -----

// CHECK-LABEL: @cmp_ult
// CHECK: kernel.equal
// CHECK: kernel.equal
// CHECK: kernel.bitwise_and
// CHECK: kernel.bitwise_xor
// CHECK: kernel.bitwise_or
module {
  tt.func @cmp_ult(%a: tensor<16xf32>, %b: tensor<16xf32>) -> tensor<16xi1> {
    %r = arith.cmpf ult, %a, %b : tensor<16xf32>
    tt.return %r : tensor<16xi1>
  }
}
// -----

// CHECK-LABEL: @cmp_ule
// CHECK: kernel.equal
// CHECK: kernel.equal
// CHECK: kernel.bitwise_and
// CHECK: kernel.bitwise_xor
// CHECK: kernel.bitwise_or
module {
  tt.func @cmp_ule(%a: tensor<16xf32>, %b: tensor<16xf32>) -> tensor<16xi1> {
    %r = arith.cmpf ule, %a, %b : tensor<16xf32>
    tt.return %r : tensor<16xi1>
  }
}
// -----

// CHECK-LABEL: @cmp_ugt
// CHECK: kernel.equal
// CHECK: kernel.equal
// CHECK: kernel.bitwise_and
// CHECK: kernel.bitwise_xor
// CHECK: kernel.bitwise_or
module {
  tt.func @cmp_ugt(%a: tensor<16xf32>, %b: tensor<16xf32>) -> tensor<16xi1> {
    %r = arith.cmpf ugt, %a, %b : tensor<16xf32>
    tt.return %r : tensor<16xi1>
  }
}
// -----

// CHECK-LABEL: @cmp_uge
// CHECK: kernel.equal
// CHECK: kernel.equal
// CHECK: kernel.bitwise_and
// CHECK: kernel.bitwise_xor
// CHECK: kernel.bitwise_or
module {
  tt.func @cmp_uge(%a: tensor<16xf32>, %b: tensor<16xf32>) -> tensor<16xi1> {
    %r = arith.cmpf uge, %a, %b : tensor<16xf32>
    tt.return %r : tensor<16xi1>
  }
}
// -----

// CHECK-LABEL: @cmp_uno
// CHECK: kernel.equal
// CHECK: kernel.equal
// CHECK: kernel.bitwise_and
// CHECK: kernel.bitwise_xor
module {
  tt.func @cmp_uno(%a: tensor<16xf32>, %b: tensor<16xf32>) -> tensor<16xi1> {
    %r = arith.cmpf uno, %a, %b : tensor<16xf32>
    tt.return %r : tensor<16xi1>
  }
}
