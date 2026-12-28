/*
 * Copyright 2018-2020 Philippe Tillet
 * Copyright 2020-2022 OpenAI
 * Copyright 2025-     FlagOS Contributors
 *
 * Permission is hereby granted, free of charge, to any person obtaining
 * a copy of this software and associated documentation files
 * (the "Software"), to deal in the Software without restriction,
 * including without limitation the rights to use, copy, modify, merge,
 * publish, distribute, sublicense, and/or sell copies of the Software,
 * and to permit persons to whom the Software is furnished to do so,
 * subject to the following conditions:
 *
 * The above copyright notice and this permission notice shall be
 * included in all copies or substantial portions of the Software.
 *
 * THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND,
 * EXPRESS OR IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF
 * MERCHANTABILITY, FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT.
 * IN NO EVENT SHALL THE AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY
 * CLAIM, DAMAGES OR OTHER LIABILITY, WHETHER IN AN ACTION OF CONTRACT,
 * TORT OR OTHERWISE, ARISING FROM, OUT OF OR IN CONNECTION WITH THE
 * SOFTWARE OR THE USE OR OTHER DEALINGS IN THE SOFTWARE.
 */

#ifndef TRITON_ADAPTER_TILE_IR_TO_HIVM_CONVERSION_PASSES_H
#define TRITON_ADAPTER_TILE_IR_TO_HIVM_CONVERSION_PASSES_H

#include "mlir/Pass/Pass.h"

namespace mlir {
// Forward declarations.
class ModuleOp;

namespace triton {

/// Creates a pass to convert CommonIR dialect to HIVM dialect.
std::unique_ptr<OperationPass<ModuleOp>> createCommonIRToHIVMPass();
std::unique_ptr<OperationPass<ModuleOp>>
createCommonIRToHIVMPass(bool directGmAccess);

/// Creates a pass to reduce sum strength for profitable add reductions.
std::unique_ptr<OperationPass<ModuleOp>> createReduceSumStrengthPass();
/// Creates a pass that legalizes view base pointer kernel arguments to
/// memref<?xT, GM>.
std::unique_ptr<OperationPass<ModuleOp>> createCommonIRTvPtrLegalizePass();
std::unique_ptr<OperationPass<ModuleOp>>
createCommonIRTvPtrLegalizePass(bool raisedAccesses);

#define GEN_PASS_REGISTRATION
#include "ascend/include/CommonIRToHIVM/Passes.h.inc"

} // namespace triton
} // namespace mlir

#endif // TRITON_ADAPTER_TILE_IR_TO_HIVM_CONVERSION_PASSES_H
