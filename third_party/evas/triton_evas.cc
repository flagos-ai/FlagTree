// Copyright 2025-     FlagOS Contributors
// SPDX-License-Identifier: MIT
/// Native compiler and IR interfaces exposed as triton._C.libtriton.evas.
///
/// bindCompiler connects compiler.py to dialect registration, the shared
/// TTIR-to-EVAS pipeline, local-access export and SDK-boundary IR utilities.
/// bindOperations exposes TopK construction; RoPE uses ordinary Triton math in
/// operator code.
/// init_triton_evas is the common backend initialization symbol, independent of
/// this source file's name/location. CMake links it into libtriton.so.
///
/// Parsing transfers the operation tree into a capsule-backed owner together
/// with a strong context reference. The returned common ir.module exposes its
/// context for pass-manager construction, without cloning the parsed tree.
/// Child operations/values and builder results remain borrowed handles: callers
/// retain the owning module and context while using them. Operand values and
/// types must belong to the builder's context.
///
/// Builders check assertion-prone preconditions before construction, then
/// verify the inserted operation. Failed verification erases that operation and
/// raises ValueError. Entry renaming uses MLIR symbol tables to preserve
/// references. Dump instrumentation is explicitly configured on the caller's
/// pass manager.
///
/// These interfaces build/analyze IR. External EvoFC/evcc invocation belongs to
/// backend/compiler.py; data preparation and generated SDK launch code belong
/// to the buffer/eager/launcher modules.
#include <pybind11/pybind11.h>
#include <pybind11/stl.h>

#include "evas/Conversion/TritonToEvas/TritonToEvasPipeline.h"
#include "evas/Dialect/Evas/IR/Evas.h"
#include "evas/Tools/RegisterEvasDialects.h"
#include "evas/Transform/Triton/Passes.h"
#include "ir.h"
#include "mlir/Dialect/Func/IR/FuncOps.h"
#include "mlir/IR/DialectRegistry.h"
#include "mlir/IR/MLIRContext.h"
#include "mlir/IR/OwningOpRef.h"
#include "mlir/IR/SymbolTable.h"
#include "mlir/IR/Verifier.h"
#include "mlir/Parser/Parser.h"
#include <memory>
#include <stdexcept>
#include <string>
#include <utility>

namespace py = pybind11;
namespace {
using namespace mlir;
namespace evas = mlir::triton::evas;

// Destroy the operation tree before releasing its context. The common ModuleOp
// Python wrapper owns only its C++ handle, not the underlying MLIR operation.
struct ParsedModule {
  py::object context;
  OwningOpRef<ModuleOp> module;
};

/// Parse in an already initialized context and return an owned common
/// ir.module. The capsule keeps IR and context alive even if module.context is
/// removed; its member destruction order releases the operation tree before the
/// context.
py::object parseModule(const std::string &source, MLIRContext &context) {
  auto owner = std::make_unique<ParsedModule>(
      ParsedModule{py::cast(&context, py::return_value_policy::reference),
                   parseSourceString<ModuleOp>(source, &context)});
  if (!owner->module)
    throw std::runtime_error("Parse EVAS MLIR source failed");
  auto result = py::cast(owner->module.get(), py::return_value_policy::copy);
  result.attr("context") = owner->context;
  py::capsule lifetime(owner.get(), [](void *pointer) {
    delete static_cast<ParsedModule *>(pointer);
  });
  owner.release();
  result.attr("_evas_owner") = lifetime;
  return result;
}

std::string moduleToString(ModuleOp &module) {
  // Match the CLI printer at the SDK boundary, without Python debug locations.
  std::string source;
  llvm::raw_string_ostream stream(source);
  module.print(stream);
  return source;
}

/// Rename one defined func.func to the SDK's kernel symbol, updating all uses.
/// Invalid selections/conflicts fail before mutation; an existing kernel
/// definition is accepted unchanged. This does not rename TTIR tt.func entries.
void renameKernelEntry(ModuleOp &module, const std::string &name) {
  SymbolTable symbols(module);
  auto entry = dyn_cast_or_null<func::FuncOp>(symbols.lookup(name));
  if (!entry)
    throw std::invalid_argument("EVAS entry function not found: " + name);
  if (entry.isExternal())
    throw std::invalid_argument("EVAS entry requires a function definition: " +
                                name);
  if (name == "kernel")
    return;
  if (symbols.lookup("kernel"))
    throw std::invalid_argument("EVAS SDK entry symbol kernel already exists");
  if (failed(symbols.rename(entry, "kernel")))
    throw std::runtime_error("Cannot update EVAS entry symbol references");
}

/// Instrument before/after passes even when IR is unchanged. Module-scope
/// printing requires context multithreading to stay disabled. Python supplies
/// the directory; this binding does not interpret dump environment variables.
void enableIrDump(PassManager &pm, const std::string &directory) {
  if (directory.empty())
    throw std::invalid_argument("EVAS IR dump requires a non-empty directory");
  pm.getContext()->disableMultithreading();
  pm.enableIRPrintingToFileTree([](Pass *, Operation *) { return true; },
                                [](Pass *, Operation *) { return true; },
                                /*printModuleScope=*/true,
                                /*printAfterOnlyOnChange=*/false,
                                /*printAfterOnlyOnFailure=*/false, directory);
}

/// Register compilation helpers; adding a pipeline does not execute its passes.
void bindCompiler(py::module &m) {
  m.def("load_dialects", [](MLIRContext &context) {
    DialectRegistry registry;
    evas::registerEvasDialects(registry);
    context.appendDialectRegistry(registry);
    context.loadAllAvailableDialects();
  });
  m.def("add_triton_to_evas_pipeline",
        [](PassManager &pm) { evas::buildTritonToEvasPipeline(pm); });
  m.def("export_local_access", &evas::exportLocalAccessGraph);
  m.def("parse_module", &parseModule, py::arg("source"), py::arg("context"),
        "Parse owned IR and retain its context; borrowed IR handles need the "
        "module.");
  m.def("module_to_string", &moduleToString);
  m.def("rename_kernel_entry", &renameKernelEntry);
  m.def("enable_ir_dump", &enableIrDump);
}

/// Validate a newly inserted operation and return a borrowed handle. Callers
/// guard custom-builder assertions first: verification runs after construction.
/// Erasing rejected operations preserves the caller's existing module contents.
template <typename Op, typename... Args>
Operation *createChecked(TritonOpBuilder &builder, Args &&...args) {
  if (!builder.getBuilder().getInsertionBlock())
    throw std::invalid_argument("EVAS operation requires an insertion block");
  auto op = builder.create<Op>(std::forward<Args>(args)...);
  if (failed(verify(op.getOperation()))) {
    op.erase();
    throw std::invalid_argument("Invalid " + Op::getOperationName().str() +
                                " operation");
  }
  return op.getOperation();
}

Operation *createTopk(TritonOpBuilder &builder, Value input, int64_t k,
                      int64_t dimension, bool largest, Type indexType) {
  auto type = dyn_cast<RankedTensorType>(input.getType());
  // Guard the custom builder's casts/assertions before invoking MLIR verifiers.
  if (!type || dimension < 0 || dimension >= type.getRank() || k <= 0 ||
      k > type.getDimSize(dimension))
    throw std::invalid_argument(
        "EVAS topk requires a ranked tensor, valid dimension and k");
  if (!indexType.isSignlessInteger(32))
    throw std::invalid_argument("EVAS topk indices require i32");
  return createChecked<evas::TopkOp>(builder, input, k, dimension, largest,
                                     indexType);
}

void bindOperations(py::module &m) {
  // Op builders. These take the shared TritonOpBuilder as an explicit argument
  // instead of being grafted onto it, so the `evas` dialect stays out of every
  // other backend's builder surface.
  m.def("create_topk", &createTopk, py::return_value_policy::reference,
        "Create an evas.topk operation (values + indices)");
}

} // namespace

/// Entry point used by libtriton's common backend initializer. The availability
/// probe reports compiled bindings only; no SDK or device is initialized here.
void init_triton_evas(py::module &&m) {
  m.doc() =
      "EVAS compiler and IR bindings; SDK execution is managed by the backend";
  m.def(
      "is_evas_available", []() { return true; },
      "Whether EVAS bindings are compiled in; does not inspect SDK or "
      "hardware.");
  bindCompiler(m);
  bindOperations(m);
}
