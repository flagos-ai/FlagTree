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

#include "tle/utils/include/TleRawMaterialize.h"
#include "ir.h"
#include "mlir/IR/IRMapping.h"
#include "mlir/IR/SymbolTable.h"
#include "mlir/Parser/Parser.h"
#include "tle/utils/include/Protocol.h"
#include "llvm/ADT/STLExtras.h"
#include "llvm/ADT/SmallVectorExtras.h"
#include "llvm/ADT/StringSet.h"

using namespace mlir;
namespace tle = mlir::triton::tle;

namespace {
SmallVector<Value> flatten(TritonOpBuilder &builder,
                           const TypedValue<LLVM::LLVMStructType> &val) {
  LLVM::LLVMStructType llvmStructTy = val.getType();
  const size_t rank = llvmStructTy.getBody().size();
  return llvm::map_to_vector(
      llvm::seq(rank), [&builder, &val](int64_t idx) -> Value {
        return builder.create<LLVM::ExtractValueOp>(val, SmallVector{idx});
      });
}
} // namespace

namespace mlir::triton::tle::raw {

OwningOpRef<ModuleOp> parseLLVMModule(MLIRContext *context,
                                      llvm::StringRef text) {
  ParserConfig config(context);
  return parseSourceString<ModuleOp>(text, config);
}

LLVM::LLVMFuncOp findExternalLLVMFunc(ModuleOp module,
                                      std::optional<llvm::StringRef> name) {
  if (name) {
    if (auto func = module.lookupSymbol<LLVM::LLVMFuncOp>(*name))
      return func;
    for (auto op : module.getOps<LLVM::LLVMFuncOp>()) {
      if (op.getSymName().contains(*name))
        return op;
    }
    return nullptr;
  }
  LLVM::LLVMFuncOp func = nullptr;
  for (auto op : module.getOps<LLVM::LLVMFuncOp>()) {
    if (!op.empty() && op.getLinkage() != LLVM::Linkage::Internal) {
      if (func)
        return nullptr;
      func = op;
    }
  }
  return func;
}

FailureOr<llvm::StringMap<Operation *>> renameLLVMSymbols(
    ModuleOp module,
    llvm::function_ref<StringAttr(Operation *)> targetNameGenerator) {

  llvm::StringMap<Operation *> originals;
  llvm::StringSet<> occupied, finalNames;
  SmallVector<std::pair<Operation *, StringAttr>> changes;

  for (Operation &op : module.getBody()->getOperations()) {
    auto name = op.getAttrOfType<StringAttr>(SymbolTable::getSymbolAttrName());
    if (name)
      occupied.insert(name.getValue());
    if (!isa<LLVM::LLVMFuncOp, LLVM::GlobalOp>(op))
      continue;

    auto finalName = targetNameGenerator(&op);
    if (!finalName || finalName.getValue().empty() ||
        !finalNames.insert(finalName.getValue()).second) {
      return failure();
    }
    if (Operation *other = module.lookupSymbol(finalName.getValue())) {
      if (!isa<LLVM::LLVMFuncOp, LLVM::GlobalOp>(other)) {
        return failure();
      }
    }
    occupied.insert(finalName);
    originals[name.getValue()] = &op;
    if (name != finalName)
      changes.emplace_back(&op, finalName);
  }

  unsigned temporaryIndex = 0;
  for (auto [op, finalName] : changes) {
    std::string temporary;
    do {
      temporary = "__tle_raw_rename_tmp_" + std::to_string(temporaryIndex++);
    } while (!occupied.insert(temporary).second);
    auto temporaryName = StringAttr::get(module.getContext(), temporary);
    if (failed(SymbolTable::replaceAllSymbolUses(op, temporaryName, module))) {
      op->emitError("cannot update raw symbol references");
      return failure();
    }
    SymbolTable::setSymbolName(op, temporaryName);
  }

  for (auto [op, finalName] : changes) {
    if (failed(SymbolTable::replaceAllSymbolUses(op, finalName, module))) {
      op->emitError("cannot update raw symbol references");
      return failure();
    }
    SymbolTable::setSymbolName(op, finalName);
  }
  return originals;
}

FailureOr<IRMapping> cloneLLVMSymbols(ModuleOp dstModule, ModuleOp srcModule) {
  // Check existing users' type and address space before changing the module.
  for (auto global : srcModule.getOps<LLVM::GlobalOp>()) {
    auto target = dstModule.lookupSymbol<LLVM::GlobalOp>(global.getSymName());
    if (target && (target.getGlobalType() != global.getGlobalType() ||
                   target.getAddrSpace() != global.getAddrSpace()))
      return global.emitOpError(
                 "incompatible type or address space for global @")
             << global.getSymName();
  }
  OpBuilder builder(dstModule.getContext());
  OpBuilder::InsertionGuard guard(builder);
  builder.setInsertionPointToStart(dstModule.getBody());
  IRMapping mapper;

  for (auto func : srcModule.getOps<LLVM::LLVMFuncOp>()) {
    if (auto target =
            dstModule.lookupSymbol<LLVM::LLVMFuncOp>(func.getSymName())) {
      mapper.map(func.getOperation(), target.getOperation());
    } else {
      auto imported = cast<LLVM::LLVMFuncOp>(builder.clone(*func, mapper));
      // The source module's COMDAT selector is outside the imported function.
      imported.removeComdatAttr();
    }
  }

  for (auto global : srcModule.getOps<LLVM::GlobalOp>()) {
    auto target = dstModule.lookupSymbol<LLVM::GlobalOp>(global.getSymName());
    if (!target) {
      builder.clone(*global, mapper);
      continue;
    }
    mapper.map(global.getOperation(), target.getOperation());
    auto hasInitializer = [](LLVM::GlobalOp op) {
      return op.getValueOrNull() || !op.getInitializerRegion().empty();
    };
    if (!hasInitializer(target) && hasInitializer(global)) {
      // Earlier imports may still hold the declaration's Operation *.
      target->setAttrs(global->getAttrDictionary());
      target->setLoc(global.getLoc());
      Region &initializer = global.getInitializerRegion();
      if (!initializer.empty())
        initializer.cloneInto(&target.getInitializerRegion(), mapper);
    }
  }
  return mapper;
}

FailureOr<LLVM::LLVMFuncOp>
cloneLLVMSymbolsAndLookupFunc(ModuleOp curModule, ModuleOp parsedModule,
                              std::optional<llvm::StringRef> funcName) {
  LLVM::LLVMFuncOp parsedFunc = findExternalLLVMFunc(parsedModule, funcName);
  if (!parsedFunc)
    return failure();
  if (failed(cloneLLVMSymbols(curModule, parsedModule)))
    return failure();
  LLVM::LLVMFuncOp funcOp =
      curModule.lookupSymbol<LLVM::LLVMFuncOp>(parsedFunc.getSymName());
  if (!funcOp)
    return failure();
  return funcOp;
}

LogicalResult buildDSLRegionBodyFromLLVMFunc(TritonOpBuilder &builder,
                                             tle::DSLRegionOp dslRegionOp,
                                             LLVM::LLVMFuncOp funcOp) {
  OpBuilder &mlirBuilder = builder.getBuilder();
  OpBuilder::InsertionGuard guard(mlirBuilder);
  Location loc = dslRegionOp.getLoc();
  builder.setLastLoc(loc);

  Region &body = dslRegionOp.getBody();
  while (!body.empty())
    body.front().erase();

  SmallVector<Type> operandTys;
  operandTys.reserve(dslRegionOp.getNumOperands());
  for (Value operand : dslRegionOp.getOperands())
    operandTys.push_back(operand.getType());

  Block *entryBlock = mlirBuilder.createBlock(
      &body, {}, operandTys, SmallVector<Location>(operandTys.size(), loc));
  builder.setInsertionPointToStart(*entryBlock);

  auto entry =
      dslRegionOp->getAttrOfType<StringAttr>("tle_raw.extern_func_name");
  StringRef name = entry && !entry.getValue().empty() ? entry.getValue()
                                                      : funcOp.getSymName();
  auto mismatch = [&]() {
    auto diag = dslRegionOp.emitError();
    diag << "At raw call to '" << name << "': ";
    return diag;
  };

  TypeRange tgts = funcOp.getArgumentTypes();
  SmallVector<Value> callOperands;
  for (auto [index, src] : llvm::enumerate(entryBlock->getArguments())) {
    auto fields = protocol::SignatureProtocols::apply(builder, tgts, src);
    if (failed(fields)) {
      if (tgts.empty())
        return mismatch() << "unexpected call argument #" << index
                          << " of type " << src.getType();
      return mismatch() << "cannot match call argument #" << index
                        << " of type " << src.getType()
                        << " with LLVM parameters starting at #"
                        << callOperands.size();
    }
    llvm::append_range(callOperands, *fields);
  }
  if (!tgts.empty())
    return mismatch() << tgts.size()
                      << " LLVM parameters remain unmatched after processing "
                         "all call arguments, starting at #"
                      << callOperands.size() << " of type " << tgts.front();

  builder.setInsertionPointToEnd(*entryBlock);
  LLVM::CallOp callOp = builder.create<LLVM::CallOp>(funcOp, callOperands);
  callOp.setAlwaysInline(true);

  Type retTy = funcOp.getFunctionType().getReturnType();
  SmallVector<Value> yields;
  if (isa<LLVM::LLVMVoidType>(retTy)) {
    if (dslRegionOp.getNumResults() == 0) {
      yields = {};
    } else {
      for (int32_t idx : dslRegionOp.getOutputOperandIndices())
        yields.push_back(entryBlock->getArgument(idx));
    }
  } else {
    SmallVector<Value> operands;
    if (dslRegionOp.getNumResults() == 0) {
      operands = {};
    } else if (dslRegionOp.getNumResults() == 1) {
      operands = callOp.getResults();
    } else {
      auto result =
          dyn_cast<TypedValue<LLVM::LLVMStructType>>(callOp.getResult());
      if (!result || result.getType().isOpaque() ||
          result.getType().getBody().size() != dslRegionOp.getNumResults())
        return mismatch() << "expected an LLVM struct with "
                          << dslRegionOp.getNumResults()
                          << " fields for the requested outputs, got " << retTy;
      operands = flatten(builder, result);
    }
    TypeRange outTys = dslRegionOp.getOutputs().getTypes();
    for (auto [index, operand] : llvm::enumerate(operands)) {
      auto values = protocol::ReturnProtocols::apply(builder, outTys, operand);
      if (failed(values)) {
        auto diag = mismatch();
        diag << "result #" << index << " has LLVM type " << operand.getType();
        if (outTys.empty())
          diag << ", but no more outputs were requested";
        else
          diag << ", which cannot be converted to " << outTys.front();
        return diag;
      }
      llvm::append_range(yields, *values);
    }
    if (!outTys.empty())
      return mismatch() << "no matching result for output #" << yields.size()
                        << " of type " << outTys.front();
  }

  builder.setLastLoc(loc);
  builder.create<tle::YieldOp>(yields);
  return success();
}

LogicalResult materializeDeferredDSLRegion(ModuleOp module, tle::DSLRegionOp op,
                                           llvm::StringRef llvmIr,
                                           llvm::StringRef externFuncName) {
  OwningOpRef<ModuleOp> parsedModule =
      parseLLVMModule(module.getContext(), llvmIr);
  if (!parsedModule)
    return failure();

  auto funcOpOrErr =
      cloneLLVMSymbolsAndLookupFunc(module, parsedModule.get(), externFuncName);
  if (failed(funcOpOrErr))
    return failure();

  TritonOpBuilder builder(module.getContext());
  builder.setLastLoc(op.getLoc());
  return buildDSLRegionBodyFromLLVMFunc(builder, op, *funcOpOrErr);
}

} // namespace mlir::triton::tle::raw
