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

#ifndef TRITON_TOOLS_LLVMFUNCTIONTYPES_H
#define TRITON_TOOLS_LLVMFUNCTIONTYPES_H

#include "llvm/IR/LLVMContext.h"
#include "llvm/IR/Module.h"
#include "llvm/IRReader/IRReader.h"
#include "llvm/Support/SourceMgr.h"
#include "llvm/Support/raw_ostream.h"
#include <stdexcept>
#include <string>
#include <unordered_map>

namespace mlir::triton::tools {
// Inspect the same IR dialect as the linker, without a separate llvm-dis.
inline std::unordered_map<std::string, std::string>
getDefinedFunctionTypes(const std::string &path) {
  llvm::LLVMContext ctx;
  llvm::SMDiagnostic err;
  auto module = llvm::parseIRFile(path, err, ctx);
  if (!module)
    throw std::invalid_argument("Failed to parse " + path + ": " +
                                err.getMessage().str());
  std::unordered_map<std::string, std::string> types;
  for (const auto &fn : module->functions()) {
    if (fn.isDeclarationForLinker() || fn.hasLocalLinkage())
      continue;
    llvm::raw_string_ostream os(types[fn.getName().str()]);
    fn.getFunctionType()->print(os);
  }
  return types;
}
} // namespace mlir::triton::tools

#endif
