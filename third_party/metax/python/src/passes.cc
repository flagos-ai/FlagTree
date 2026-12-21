#include "mlir/Transforms/Passes.h"
#include "mlir/Conversion/Passes.h"
#include "mlir/Pass/Pass.h"
#include "mlir/Pass/PassManager.h"
#include "passes.h"
#include "triton/Analysis/Allocation.h"
#include "triton/Analysis/Membar.h"
#include "triton/Conversion/TritonGPUToLLVM/Passes.h"
#include "triton/Conversion/TritonToTritonGPU/Passes.h"
#ifdef __FLAGTREE_COMMON_IR__
#include "mlir-ext/Dialect/CommonIR/IR/CommonIRDialect.h"
#include "mlir-ext/Dialect/CommonIR/Transforms/Passes.h"
#include "triton/Conversion/CommonIRToTTGIR/Passes.h"
#endif
#include "triton/Dialect/Gluon/Transforms/Passes.h"
#include "triton/Dialect/Triton/Transforms/Passes.h"
#include "triton/Dialect/TritonGPU/Transforms/Passes.h"
#include "triton/Dialect/TritonInstrument/Transforms/Passes.h"
#include "triton/Target/LLVMIR/Passes.h"
#include <pybind11/pybind11.h>
#include <pybind11/stl.h>

namespace py = pybind11;

#ifdef _WIN32
#define PLUGIN_EXPORT __declspec(dllexport)
#else
#define PLUGIN_EXPORT __attribute__((visibility("default")))
#endif

void init_triton_analysis(py::module &&m) {
  py::class_<mlir::ModuleAllocation>(m, "allocation", py::module_local())
      .def(py::init<mlir::ModuleOp>());
  py::class_<mlir::ModuleMembarAnalysis>(m, "membar", py::module_local())
      .def(py::init<mlir::ModuleAllocation *>())
      .def("run", &mlir::ModuleMembarAnalysis::run);
}

void init_triton_passes_common(py::module &&m) {
  using namespace mlir;
  ADD_PASS_WRAPPER_0("add_sccp", createSCCPPass);
  ADD_PASS_WRAPPER_0("add_symbol_dce", createSymbolDCEPass);
  ADD_PASS_WRAPPER_0("add_inliner", createInlinerPass);
  ADD_PASS_WRAPPER_0("add_canonicalizer", createCanonicalizerPass);
  ADD_PASS_WRAPPER_0("add_cse", createCSEPass);
  ADD_PASS_WRAPPER_0("add_licm", createLoopInvariantCodeMotionPass);
  ADD_PASS_WRAPPER_0("print_ir", createPrintIRPass);
}

void init_triton_passes_ttir(py::module &&m) {
  using namespace mlir::triton;
  ADD_PASS_WRAPPER_0("add_combine", createTritonCombineOps);
  ADD_PASS_WRAPPER_0("add_reorder_broadcast", createTritonReorderBroadcast);
  ADD_PASS_WRAPPER_0("add_rewrite_tensor_pointer",
                     createTritonRewriteTensorPointer);
  ADD_PASS_WRAPPER_0("add_rewrite_tensor_descriptor_to_pointer",
                     createTritonRewriteTensorDescriptorToPointer);
  ADD_PASS_WRAPPER_0("add_loop_vectorize", createTritonLoopVectorize);
  ADD_PASS_WRAPPER_0("add_loop_unroll", createTritonLoopUnroll);
  ADD_PASS_WRAPPER_0("add_triton_licm", createTritonLoopInvariantCodeMotion);
  ADD_PASS_WRAPPER_0("add_loop_aware_cse", createTritonLoopAwareCSE);
  ADD_PASS_OPTION_WRAPPER_4("add_convert_to_ttgpuir",
                            createConvertTritonToTritonGPU, const std::string &,
                            int, int, int);
}

void init_triton_passes_ttgpuir(py::module &&m) {
  using namespace mlir;
  using namespace mlir::triton::gpu;
  using namespace mlir::triton::instrument;
  ADD_PASS_WRAPPER_0("add_coalesce", createTritonGPUCoalesce);
  ADD_PASS_WRAPPER_0("add_optimize_thread_locality",
                     createTritonGPUOptimizeThreadLocality);
  ADD_PASS_OPTION_WRAPPER_1("add_hoist_tmem_alloc",
                            createTritonGPUHoistTMEMAlloc, bool);
#ifdef __FLAGTREE_PIPELINE_ENHANCE__
  m.def(
      "add_assign_latencies",
      [](PassManager &pm, int numStages, bool prefetchIndexLoads) {
        TritonGPUAssignLatenciesOptions options;
        options.numStages = numStages;
        options.prefetchIndexLoads = prefetchIndexLoads;
        pm.addPass(createTritonGPUAssignLatencies(options));
      },
      py::arg("pm"), py::arg("num_stages"),
      py::arg("prefetch_index_loads") = true);
  m.def(
      "add_merge_duplicate_loads",
      [](PassManager &pm, const std::string &mode) {
        TritonGPUMergeDuplicateLoadsOptions options;
        options.mode = mode;
        pm.addPass(createTritonGPUMergeDuplicateLoads(options));
      },
      py::arg("pm"), py::arg("mode") = "all");
#else  // __FLAGTREE_PIPELINE_ENHANCE__
  ADD_PASS_OPTION_WRAPPER_1("add_assign_latencies",
                            createTritonGPUAssignLatencies, int);
#endif // __FLAGTREE_PIPELINE_ENHANCE__
  ADD_PASS_WRAPPER_0("add_schedule_loops", createTritonGPUScheduleLoops);
  m.def(
      "add_pipeline",
      [](PassManager &pm, int numStages, bool dumpEnabled,
         bool registerPrefetch) {
        TritonGPUPipelineOptions options;
        options.numStages = numStages;
        options.dumpIntermediateSteps = dumpEnabled;
        options.registerPrefetch = registerPrefetch;
        pm.addPass(createTritonGPUPipeline(options));
      },
      py::arg("pm"), py::arg("num_stages"), py::arg("dump_enabled"),
      py::arg("register_prefetch") = false);
  ADD_PASS_OPTION_WRAPPER_1("add_warp_specialize",
                            createTritonGPUAutomaticWarpSpecialization, int);
  ADD_PASS_WRAPPER_0("add_prefetch", createTritonGPUPrefetch);
  ADD_PASS_WRAPPER_0("add_accelerate_matmul", createTritonGPUAccelerateMatmul);
  ADD_PASS_WRAPPER_0("add_reorder_instructions",
                     createTritonGPUReorderInstructions);
#ifdef __FLAGTREE_KEEP_SMEM_READ_ORDER__
  m.def("add_reorder_instructions_keep_smem_read_order",
        [](mlir::PassManager &pm) {
          TritonGPUReorderInstructionsOptions options;
          options.keepSmemReadOrder = true;
          pm.addPass(createTritonGPUReorderInstructions(options));
        });
#endif // __FLAGTREE_KEEP_SMEM_READ_ORDER__
  ADD_PASS_OPTION_WRAPPER_1("add_f32_dot_tc", createTritonGPUF32DotTC, bool);
  ADD_PASS_OPTION_WRAPPER_1("add_optimize_dot_operands",
                            createTritonGPUOptimizeDotOperands, bool);
  ADD_PASS_WRAPPER_0("add_remove_layout_conversions",
                     createTritonGPURemoveLayoutConversions);
  ADD_PASS_WRAPPER_0("add_reduce_data_duplication",
                     createTritonGPUReduceDataDuplication);
  ADD_PASS_WRAPPER_0("add_allocate_warp_groups",
                     createTritonGPUAllocateWarpGroups);
  ADD_PASS_WRAPPER_0("add_allocate_shared_memory", createAllocateSharedMemory);
  ADD_PASS_WRAPPER_0("add_allocate_global_scratch_memory",
                     createTritonGPUGlobalScratchAllocationPass);
  ADD_PASS_WRAPPER_0("add_combine_tensor_select_and_if",
                     createTritonGPUCombineTensorSelectAndIf);
  ADD_PASS_WRAPPER_0("add_optimize_accumulator_init",
                     createTritonGPUOptimizeAccumulatorInit);
  ADD_PASS_WRAPPER_0("add_fuse_nested_loops", createTritonGPUFuseNestedLoops);
  ADD_PASS_WRAPPER_0("add_coalesce_async_copy",
                     createTritonGPUCoalesceAsyncCopy);
  ADD_PASS_WRAPPER_0("add_concurrency_sanitizer",
                     createTritonInstrumentConcurrencySanitizer);
  ADD_PASS_WRAPPER_0("add_optimize_partition_warps",
                     createTritonGPUOptimizePartitionWarps);
}

void init_triton_passes_convert(py::module &&m) {
  using namespace mlir;
  ADD_PASS_WRAPPER_0("add_scf_to_cf", createSCFToControlFlowPass);
  ADD_PASS_WRAPPER_0("add_cf_to_llvmir", createConvertControlFlowToLLVMPass);
  ADD_PASS_WRAPPER_0("add_index_to_llvmir", createConvertIndexToLLVMPass);
  ADD_PASS_WRAPPER_0("add_arith_to_llvmir", createArithToLLVMConversionPass);
  ADD_PASS_WRAPPER_0("add_nvvm_to_llvm", createConvertNVVMToLLVMPass);
}

void init_triton_passes_llvmir(py::module &&m) {
  using namespace mlir;
  ADD_PASS_WRAPPER_0("add_di_scope", mlir::createLLVMDIScope);
  ADD_PASS_WRAPPER_0("add_di_local_variable", mlir::createLLVMDILocalVariable);
}

#ifdef __FLAGTREE_COMMON_IR__
void init_triton_passes_commonir(py::module &&m) {
  m.def("has_layout_hints", [](mlir::ModuleOp module) {
    bool hasHints = false, needsMctleSelector = false;
    module.walk([&](mlir::Operation *op) {
      hasHints |= mlir::isa<mlir::triton::tile::SetLayoutOp>(op);
      needsMctleSelector |= op->getName().getDialectNamespace() == "mctle";
    });
    if (hasHints && needsMctleSelector)
      throw std::invalid_argument(
          "CommonIR set_layout cannot yet be combined with MCTLE operations "
          "that require native encoding selection");
    return hasHints;
  });
  ADD_PASS_WRAPPER_0("add_clear_layout_hints",
                     mlir::triton::tile::createCommonIRClearLayoutHints);
  ADD_PASS_WRAPPER_0("add_lower_async_groups",
                     mlir::triton::metax::createCommonIRLowerAsyncGroups);
  ADD_PASS_WRAPPER_0("add_coalesce_async_copy",
                     mlir::triton::metax::createCommonIRCoalesceAsyncCopy);
  ADD_PASS_WRAPPER_0("add_optimize_shared_layouts",
                     mlir::triton::metax::createCommonIROptimizeSharedLayouts);
}
#endif

void init_gluon_passes(py::module &&m) {
  using namespace mlir;
  namespace gluon = mlir::triton::gluon;
  ADD_PASS_WRAPPER_0("add_resolve_auto_encodings",
                     gluon::createGluonResolveAutoEncodingsPass);
  ADD_PASS_WRAPPER_0("add_canonicalizer", gluon::createGluonCanonicalize);
  ADD_PASS_WRAPPER_0("add_inliner", gluon::createGluonInline);
  ADD_PASS_WRAPPER_0("add_infer_coalesced_encodings",
                     gluon::createGluonInferCoalescedEncodingsPass);
}

PLUGIN_EXPORT void init_triton_passes(py::module &&m) {
  init_triton_analysis(m.def_submodule("analysis"));
  init_triton_passes_common(m.def_submodule("common"));
  init_triton_passes_convert(m.def_submodule("convert"));
  init_triton_passes_ttir(m.def_submodule("ttir"));
  init_triton_passes_ttgpuir(m.def_submodule("ttgpuir"));
  init_triton_passes_llvmir(m.def_submodule("llvmir"));
  init_gluon_passes(m.def_submodule("gluon"));
#ifdef __FLAGTREE_COMMON_IR__
  init_triton_passes_commonir(m.def_submodule("commonir"));
#endif
}
