/*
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

#include "ir.h"

#include "IR/Dialect.h"
#include "mlir/Dialect/LLVMIR/LLVMDialect.h"
#include "mlir/IR/AsmState.h"
#include "mlir/IR/Diagnostics.h"
#include "tle/dialect/include/IR/Dialect.h"
#include "tle/utils/include/AnalyzeReturnType.h"
#include "tle/utils/include/TleRawMaterialize.h"
#include "llvm/ADT/STLExtras.h"
#include "llvm/ADT/StringExtras.h"
#include "llvm/Support/SHA256.h"
#include "llvm/Support/raw_ostream.h"
#include <map>
#include <optional>
#include <stdexcept>
#include <vector>

using namespace mlir;
namespace tle = triton::tle;

namespace {
StringAttr getOptionalStringAttr(OpBuilder &builder, std::string_view value) {
  if (value.empty())
    return StringAttr();
  return builder.getStringAttr(value);
}

std::optional<llvm::StringRef> getOptionalFuncName(std::string_view value) {
  if (value.empty())
    return std::nullopt;
  return llvm::StringRef(value.data(), value.size());
}

LLVM::LLVMFuncOp resolveRawFunction(TritonOpBuilder &self,
                                    std::string_view text,
                                    std::string_view funcName,
                                    OwningOpRef<ModuleOp> &module) {
  module = tle::raw::parseLLVMModule(self.getContext(), text);
  if (!module)
    throw std::runtime_error("Failed to parse raw LLVM IR");
  LLVM::LLVMFuncOp func = tle::raw::findExternalLLVMFunc(
      module.get(), getOptionalFuncName(funcName));
  if (!func || func.isExternal())
    throw std::runtime_error("Cannot resolve raw LLVM function definition");
  return func;
}

void setDeferredMetadataAttrs(tle::DSLRegionOp op, OpBuilder &builder,
                              std::string_view sourceId,
                              std::string_view dsl_file_name,
                              std::string_view extern_func_name) {
  if (!sourceId.empty())
    op->setAttr("tle_raw.source_id", builder.getStringAttr(sourceId));
  if (!dsl_file_name.empty())
    op->setAttr("tle_raw.dsl_file_name", builder.getStringAttr(dsl_file_name));
  if (!extern_func_name.empty())
    op->setAttr("tle_raw.extern_func_name",
                builder.getStringAttr(extern_func_name));
}

tle::DSLRegionOp createDSLRegionOp(
    TritonOpBuilder &self, ArrayRef<Type> outputTys, ArrayRef<Value> operands,
    std::string_view regionDialect, std::string_view argDialect,
    ArrayRef<int64_t> aliasOperandIndices, std::string_view hint) {
  OpBuilder &builder = self.getBuilder();
  SmallVector<int32_t> outputIndices(aliasOperandIndices.begin(),
                                     aliasOperandIndices.end());
  return self.create<tle::DSLRegionOp>(outputTys, operands, regionDialect,
                                       argDialect, outputIndices,
                                       getOptionalStringAttr(builder, hint));
}
} // namespace

std::vector<int64_t> computeAliasOperandIndices(TritonOpBuilder &self,
                                                std::string_view text,
                                                const std::vector<Value> &args,
                                                std::string_view funcName) {
  OwningOpRef<ModuleOp> module;
  auto func = resolveRawFunction(self, text, funcName, module);

  SmallVector<int64_t> funcArgToDslArg =
      tle::data_analyze::computeFuncArgToDslArg(args);

  auto funcType = func.getFunctionType();
  Type retTy = funcType.getReturnType();
  if (isa<LLVM::LLVMVoidType>(retTy))
    return {};

  auto aliasesOrFailure =
      tle::data_analyze::analyzeFuncReturnAliases(func, funcArgToDslArg);
  if (failed(aliasesOrFailure))
    throw std::runtime_error("Cannot infer raw return aliases");
  SmallVector<int64_t> result = *aliasesOrFailure;
  return std::vector<int64_t>(result.begin(), result.end());
}

tle::DSLRegionOp
createTLERawRegionByLLVMFunc(TritonOpBuilder &self, std::string_view text,
                             std::string_view regionDialect,
                             std::string_view argDialect,
                             const std::vector<Value> &args,
                             const std::vector<int64_t> &aliasOperandIndices,
                             std::string_view hint, std::string_view funcName) {
  OwningOpRef<ModuleOp> module;
  auto func = resolveRawFunction(self, text, funcName, module);

  for (int64_t idx : aliasOperandIndices)
    if (idx < 0 || static_cast<size_t>(idx) >= args.size())
      throw std::runtime_error("Raw output operand index out of range");

  llvm::SHA256 hasher;
  hasher.update(text);
  hasher.update(regionDialect);
  std::string module_id = llvm::toHex(hasher.final());

  std::string fn_prefix = "__tle_raw_func_" + module_id + "_";
  auto name_mapping =
      tle::raw::renameLLVMSymbols(module.get(), [&](Operation *symbol) {
        StringRef name = SymbolTable::getSymbolName(symbol).getValue();
        if (auto function = dyn_cast<LLVM::LLVMFuncOp>(symbol)) {
          if (!function.isExternal()) {
            return StringAttr::get(module->getContext(), fn_prefix + name);
          }
        }
        return StringAttr::get(module->getContext(), name);
      });
  if (failed(name_mapping))
    throw std::runtime_error("Cannot rename raw LLVM symbols");

  OpBuilder &builder = self.getBuilder();
  Operation *curOp = builder.getInsertionBlock()->getParentOp();
  while (curOp && curOp->getParentOp() && !isa<ModuleOp>(curOp)) {
    curOp = curOp->getParentOp();
  }
  ModuleOp curModule = cast<ModuleOp>(curOp);

  // Use the raw.call site as a fallback for missing source locations throughout
  // the imported module. Once a caller has a DISubprogram, LLVM may require a
  // debug location on calls, including those inside imported helpers.
  Location callLoc = self.getLastLoc();
  module->walk([callLoc](Operation *op) {
    if (isa<UnknownLoc>(op->getLoc()))
      op->setLoc(callLoc);
    auto fn = dyn_cast<LLVM::LLVMFuncOp>(op);
    if (!fn || fn.isExternal())
      return;
    fn.setLinkage(LLVM::Linkage::Internal);
    fn.setVisibility_(LLVM::Visibility::Default);
    SymbolTable::setSymbolVisibility(fn, SymbolTable::Visibility::Private);
  });

  auto funcOpOrErr = tle::raw::cloneLLVMSymbolsAndLookupFunc(
      curModule, module.get(), getOptionalFuncName(func.getSymName()));
  if (failed(funcOpOrErr))
    throw std::runtime_error("Cannot import raw LLVM function");
  LLVM::LLVMFuncOp funcOp = *funcOpOrErr;

  Type retTy = funcOp.getFunctionType().getReturnType();
  SmallVector<Type> outputTys =
      isa<LLVM::LLVMVoidType>(retTy)
          ? SmallVector<Type>{}
          : llvm::map_to_vector(aliasOperandIndices, [&](int64_t idx) -> Type {
              return args[idx].getType();
            });

  SmallVector<Value> operands(args.begin(), args.end());
  tle::DSLRegionOp dslRegionOp =
      createDSLRegionOp(self, outputTys, operands, regionDialect, argDialect,
                        aliasOperandIndices, hint);

  // Forward the MLIR diagnostic to the Python caller even in release builds.
  std::string diagnostic;
  ScopedDiagnosticHandler handler(self.getContext(), [&](Diagnostic &diag) {
    if (diag.getSeverity() != DiagnosticSeverity::Error)
      return failure();
    diagnostic = diag.str();
    return success();
  });
  if (failed(tle::raw::buildDSLRegionBodyFromLLVMFunc(self, dslRegionOp,
                                                      funcOp))) {
    dslRegionOp.erase();
    throw std::runtime_error(diagnostic);
  }
  return dslRegionOp;
}

tle::DSLRegionOp createTLERawRegionDeferred(
    TritonOpBuilder &self, std::string_view regionDialect,
    std::string_view argDialect, const std::vector<Value> &args,
    const std::vector<int64_t> &aliasOperandIndices, std::string_view hint,
    std::string_view dsl_file_name, std::string_view extern_func_name,
    std::optional<std::map<std::string, std::string>> compile_options,
    std::optional<std::vector<std::string>> arg_info_list) {

  OpBuilder &builder = self.getBuilder();
  SmallVector<Type> outputTys =
      llvm::map_to_vector(aliasOperandIndices, [&](int64_t idx) -> Type {
        return args[idx].getType();
      });
  SmallVector<Value> operands(args.begin(), args.end());

  tle::DSLRegionOp dslRegionOp =
      createDSLRegionOp(self, outputTys, operands, regionDialect, argDialect,
                        aliasOperandIndices, hint);

  SmallVector<NamedAttribute> options;
  if (compile_options.has_value()) {
    for (const auto &[key, value] : *compile_options)
      options.emplace_back(builder.getStringAttr(key),
                           builder.getStringAttr(value));
    dslRegionOp->setAttr("tle_raw.compile_options",
                         builder.getDictionaryAttr(options));
  }

  auto source = builder.getArrayAttr({dslRegionOp.getRegionDialectAttr(),
                                      builder.getStringAttr(dsl_file_name),
                                      builder.getStringAttr(extern_func_name),
                                      builder.getDictionaryAttr(options)});
  std::string serialized;
  llvm::raw_string_ostream stream(serialized);
  source.print(stream);
  llvm::SHA256 hasher;
  hasher.update(serialized);
  hasher.update(compile_options.has_value() ? "1" : "0");

  setDeferredMetadataAttrs(dslRegionOp, builder, llvm::toHex(hasher.final()),
                           dsl_file_name, extern_func_name);

  if (arg_info_list.has_value()) {
    SmallVector<StringRef> argInfos;
    argInfos.reserve(arg_info_list.value().size());
    for (const std::string &info : arg_info_list.value())
      argInfos.push_back(info);
    dslRegionOp->setAttr("tle_raw.arg_info_list",
                         builder.getStrArrayAttr(argInfos));
  }
  return dslRegionOp;
}
