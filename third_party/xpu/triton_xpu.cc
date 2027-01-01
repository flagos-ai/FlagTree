#include <cmath>
#include <map>
#include <optional>
#include <pybind11/pybind11.h>
#include <pybind11/stl.h>
#include <pybind11/stl_bind.h>

// clang-format off
#include "mlir/Dialect/Linalg/Passes.h"             // mlir::createLinalgElementwiseOpFusionPass()
#include "mlir/Dialect/LLVMIR/LLVMDialect.h"        // LLVM::LLVMFuncOp
#include "mlir/Dialect/MemRef/Transforms/Passes.h"  // mlir::memref::createExpandStridedMetadataPass
#include "mlir/IR/BuiltinOps.h"                     // mlir::ModuleOp
#include "mlir/Pass/PassManager.h"
#include "mlir/Pass/PassRegistry.h"
#include "mlir/Support/TypeID.h"

#include "llvm/ADT/SmallVector.h" // llvm::SmallVector
#include "llvm/IR/CallingConv.h"
#include "llvm/IR/Constants.h"    // llvm::ConstantInt
#include "llvm/IR/LLVMContext.h"  // llvm::LLVMContext

#include "passes.h"

#include "triton/Tools/Sys/GetEnv.hpp"
#include "triton/Conversion/TritonToTritonXPU/Passes.h"    // mlir::triton::createConvertTritonToTritonXPUPass
#include "triton/Conversion/TritonXPUToLLVM/Passes.h"      // mlir::triton::createConvertTritonXPUToLLVMPass
#include "triton/Dialect/TritonXPU/IR/Dialect.h"           // mlir::triton::xpu::TritonXPUDialect
#include "triton/Dialect/TritonXPU/Transforms/Passes.h"    // mlir::createTritonXPUGM2LMPass()
#include "triton/Dialect/LLVMXPU/Transforms/Passes.h"

#include "triton/Target/LLVMXPU/LLVMXPUToLLVMIRTranslation.h"  // registerLLVMXPUDialectTranslation
// clang-format on

namespace mlir::triton {
class GeluOp;
}

// The prebuilt TritonShared archive references this legacy op, which is not
// declared by the current FlagTree Triton dialect.
MLIR_DECLARE_EXPLICIT_TYPE_ID(mlir::triton::GeluOp)
MLIR_DEFINE_EXPLICIT_TYPE_ID(mlir::triton::GeluOp)

// TrionCallConvXPUKernel is the XTDK-22 private calling-convention number.
// NOTE (2026-09-06, measured): the XTDK *19* backend's real XPU_KERNEL is
// 112, not 124.  Triton uses 124 because XTDK22 moved its private cc numbers
// from 112/113 to 124/125 (freeing 112-121 for the RISC-V VLS family); in
// public LLVM 22 the number 124 instead names AMDGPU_Gfx_WholeWave, which
// llvm prints as `amdgpu_gfx_whole_wave`.  The text bridge
// (llvm_ir_downgrade.CALLING_CONV_BRIDGE) rewrites that spelling back to
// `xpu_kernel`, and the downstream XTDK19 llc recognizes cc 112 by that name.
// The constant 124 therefore works end-to-end only through that text bridge,
// guarded by the make_elf XPU_KERNEL_PARAM_SIZE assertion (see
// STATUS-SUMMARY §4 / COLLISION-AUDIT).
inline constexpr unsigned TrionCallConvXPUKernel = 124;

namespace py = pybind11;

std::string translateLLVMIRToASM(llvm::Module &module,
                                 const std::string &triple,
                                 const std::string &proc,
                                 const std::string &features,
                                 const std::vector<std::string> &flags,
                                 bool enable_fp_fusion, bool isObject);

void init_triton_xpu_passes_conversion(py::module &&m) {
  m.def(
      "add_convert_triton_to_tritonxpu_pass",
      [](mlir::PassManager &self, uint32_t xpu_arch, uint32_t buffer_size,
         uint32_t core_num, bool isTLE) {
        self.addPass(mlir::triton::createConvertTritonToTritonXPUPass(
            xpu_arch, buffer_size, core_num, isTLE));
      },
      py::arg("self"), py::arg("xpu_arch"), py::arg("buffer_size"),
      py::arg("core_num"), py::arg("isTLE") = false);

  m.def(
      "add_convert_tritonxpu_to_llvm_pass",
      [](mlir::PassManager &self, uint32_t xpu_arch, uint32_t buffer_size,
         bool isUseMaskZero, bool assertBarrier) {
        self.addPass(mlir::triton::createConvertTritonXPUToLLVMPass(
            xpu_arch, buffer_size, isUseMaskZero, assertBarrier));
      },
      py::arg("pm"), py::arg("xpu_arch"), py::arg("buffer_size"),
      py::arg("is_use_mask_zero"), py::arg("assert_barrier") = false);

  m.def("add_allocate_xpu_shared_memory", [](mlir::PassManager &self) {
    self.addPass(mlir::triton::createAllocateXPUSharedMemoryPass());
  });
}

void init_llvm_xpu_passes_transform(py::module &&m) {
  m.def("insert_mfence_check", [](mlir::PassManager &self) {
    self.addNestedPass<mlir::LLVM::LLVMFuncOp>(
        mlir::LLVM::XPU::createLLVMXPUMfenceCheck());
  });
}

void init_triton_xpu_passes_transform(py::module &&m) {
  m.def("add_params_for_distribution", [](mlir::PassManager &self) {
    self.addPass(mlir::triton::xpu::createTritonXPUAddDistributedParams());
  });
  // Function Pass
  m.def("add_tritonxpu_gm2lm_pass",
        [](mlir::PassManager &self, uint32_t xpu_arch, bool atomicSim,
           bool oneCoreActOnly, bool isUseMaskZero) {
          self.addPass(mlir::triton::xpu::createTritonXPUCreateGM2LM(
              {xpu_arch, atomicSim, oneCoreActOnly, isUseMaskZero}));
        });

  m.def("add_tritonxpu_legalize_pass",
        [](mlir::PassManager &self, uint32_t buffer_size, uint32_t core_num,
           uint32_t groups_per_cluster, bool isUseMaskZero) {
          self.addPass(mlir::triton::xpu::createTritonXPULegalize(
              {buffer_size, core_num, groups_per_cluster, isUseMaskZero}));
        });

  m.def("add_tritonxpu_tle_legalize_pass", [](mlir::PassManager &self) {
    self.addPass(mlir::triton::xpu::createTritonXPUTLELegalize());
  });

  m.def("add_tritonxpu_tle_core_tiling_pass",
        [](mlir::PassManager &self, bool dump_flag, uint32_t buffer_size,
           uint32_t core_num) {
          self.addPass(mlir::triton::xpu::createTritonXPUTLECoreTiling(
              {dump_flag, buffer_size, core_num}));
        });

  m.def("add_tritonxpu_tle_pipeline_pass",
        [](mlir::PassManager &self, bool enable, uint32_t num_stages,
           uint32_t wait_mask, uint32_t lm_bytes_limit) {
          self.addPass(mlir::triton::xpu::createTritonXPUTLEPipeline(
              {enable, num_stages, wait_mask, lm_bytes_limit}));
        });

  m.def("add_tritonxpu_tle_sm_alloc_pass", [](mlir::PassManager &self) {
    self.addPass(mlir::triton::xpu::createTritonXPUTLESharedMemAlloc());
  });

  m.def("add_tritonxpu_tle_dtype_convert_pass", [](mlir::PassManager &self) {
    self.addPass(mlir::triton::xpu::createTritonXPUTLEDtypeConvert());
  });

  m.def("add_tritonxpu_mask_pass",
        [](mlir::PassManager &self, bool oneCoreActOnly, bool isUseMaskZero) {
          self.addPass(mlir::triton::xpu::createTritonXPUMask(
              {oneCoreActOnly, isUseMaskZero}));
        });

  m.def("add_tritonxpu_alloca_pass",
        [](mlir::PassManager &self, uint32_t buffer_size, uint32_t core_num) {
          self.addPass(mlir::triton::xpu::createTritonXPUAlloca(
              {buffer_size, core_num}));
        });

  m.def("add_tritonxpu_dtype_convert_pass", [](mlir::PassManager &self,
                                               uint32_t xpu_arch) {
    self.addPass(mlir::triton::xpu::createTritonXPUDtypeConvert({xpu_arch}));
  });

  m.def("add_tritonxpu_loop_grid_pass", [](mlir::PassManager &self) {
    self.addPass(mlir::triton::xpu::createTritonXPULoopGrid());
  });

  m.def("add_tritonxpu_insert_device_init_pass", [](mlir::PassManager &self) {
    self.addPass(mlir::triton::xpu::createTritonXPUInsertDeviceInit());
  });

  m.def(
      "add_tritonxpu_loop_invariant_staging_pass",
      [](mlir::PassManager &self, bool enable_div_staging,
         bool enable_smallc_licm, uint32_t lm_budget, bool force_sm) {
        self.addPass(mlir::triton::xpu::createTritonXPULoopInvariantStaging(
            {enable_div_staging, enable_smallc_licm, lm_budget, force_sm}));
      },
      py::arg("pm"), py::arg("enable_div_staging") = true,
      py::arg("enable_smallc_licm") = false, py::arg("lm_budget") = 7200,
      py::arg("force_sm") = false);

  m.def("add_tritonxpu_print_pass", [](mlir::PassManager &self) {
    self.addPass(mlir::triton::xpu::createTritonXPUPrint());
  });

  m.def("add_tritonxpu_unroll_control_pass",
        [](mlir::PassManager &self, uint32_t buffer_size, uint32_t core_num,
           bool isUseMaskZero, uint32_t unroll_num, uint32_t vrf_budget,
           bool budget_tiling, int32_t pin_unroll_num,
           bool open_decision_entry) {
          self.addPass(mlir::triton::xpu::createTritonXPUUnrollControl(
              {buffer_size, core_num, isUseMaskZero, unroll_num, vrf_budget,
               budget_tiling, pin_unroll_num, open_decision_entry}));
        });

  m.def("add_tritonxpu_other_sim_pass",
        [](mlir::PassManager &self, uint32_t buffer_size, uint32_t core_num) {
          self.addPass(mlir::triton::xpu::createTritonXPUOtherSim(
              {buffer_size, core_num}));
        });

  // Optimization Pass
  m.def("add_tritonxpu_scalar_analysis_pass",
        [](mlir::PassManager &self, bool aggressive) {
          self.addPass(
              mlir::triton::xpu::createTritonXPUScalarAnalysis({aggressive}));
        });

  m.def("add_tritonxpu_offset_state_pass",
        [](mlir::PassManager &self, bool dump_flag, uint32_t buffer_size,
           bool isUseMaskZero) {
          self.addPass(mlir::triton::xpu::createTritonXPUOffsetAnalysis(
              {dump_flag, buffer_size, isUseMaskZero}));
        });

  m.def("add_tritonxpu_core_tiling_pass",
        [](mlir::PassManager &self, bool dump_flag, uint32_t buffer_size,
           uint32_t core_num, uint32_t groups_per_cluster,
           bool triton_auto_core_tiling) {
          self.addPass(mlir::triton::xpu::createTritonXPUCoreTiling(
              {dump_flag, buffer_size, core_num, groups_per_cluster,
               triton_auto_core_tiling}));
        });

  m.def("add_tritonxpu_normalize_pass",
        [](mlir::PassManager &self, bool dump_flag, bool compare_fusion) {
          self.addPass(mlir::triton::xpu::createTritonXPUNormalize(
              {dump_flag, compare_fusion}));
        });

  m.def("add_tritonxpu_vectorize_pass", [](mlir::PassManager &self,
                                           bool dump_flag, bool compare_fusion,
                                           bool per_op_decision,
                                           bool tle_smem_vec, bool tle_vec) {
    self.addPass(mlir::triton::xpu::createTritonXPUVectorize(
        {dump_flag, compare_fusion, per_op_decision, tle_smem_vec, tle_vec}));
  });

  m.def("add_tritonxpu_tile_analysis_pass", [](mlir::PassManager &self,
                                               uint32_t vrf_budget) {
    self.addPass(mlir::triton::xpu::createTritonXPUTileAnalysis({vrf_budget}));
  });

  m.def("add_tritonxpu_vectorizability_analysis_pass",
        [](mlir::PassManager &self, bool reduce_vec, bool tle_smem_vec,
           bool tle_vec, bool pre_tiling) {
          self.addPass(
              mlir::triton::xpu::createTritonXPUVectorizabilityAnalysis(
                  {reduce_vec, tle_smem_vec, tle_vec, pre_tiling}));
        });

  // The decision half of M2/M3, taken ahead of CoreTiling. Writes only the
  // `triton_xpu.tile_decision` carrier, and only under TRITONXPU_TILE_DECIDE=1,
  // so the same byte-equivalence argument holds for it.
  m.def("add_tritonxpu_tile_decide_pass", [](mlir::PassManager &self,
                                             bool reduce_vec) {
    self.addPass(mlir::triton::xpu::createTritonXPUTileDecide({reduce_vec}));
  });

  m.def("add_tritonxpu_memory_async_pass", [](mlir::PassManager &self,
                                              bool dump_flag) {
    self.addPass(mlir::triton::xpu::createTritonXPUMemoryAsync({dump_flag}));
  });

  m.def("add_tritonxpu_async_load_schedule_pass",
        [](mlir::PassManager &self, bool dump_flag) {
          self.addPass(
              mlir::triton::xpu::createTritonXPUAsyncLoadSchedule({dump_flag}));
        });

  m.def("add_tritonxpu_interleave_pass", [](mlir::PassManager &self) {
    self.addPass(mlir::triton::xpu::createTritonXPUInterleave());
  });

  m.def("add_tritonxpu_store_control_pass", [](mlir::PassManager &self) {
    self.addPass(mlir::triton::xpu::createTritonXPUStoreControl());
  });

  m.def("add_tritonxpu_memory_cache_pass",
        [](mlir::PassManager &self, uint32_t buffer_size, uint32_t core_num) {
          self.addPass(mlir::triton::xpu::createTritonXPUMemoryCache(
              {buffer_size, core_num}));
        });

  m.def("add_tritonxpu_memory_inplace_pass",
        [](mlir::PassManager &self, uint32_t buffer_size, uint32_t core_num) {
          self.addPass(mlir::triton::xpu::createTritonXPUMemoryInplace(
              {buffer_size, core_num}));
        });

  m.def("add_tritonxpu_func_convert_pass", [](mlir::PassManager &self,
                                              bool to_mlir) {
    self.addPass(mlir::triton::xpu::createTritonXPUFuncConvert({to_mlir}));
  });

  m.def("add_tritonxpu_cf_to_scf_pass", [](mlir::PassManager &self) {
    self.addPass(mlir::triton::xpu::createTritonXPUCFToSCF());
  });

  m.def("add_tritonxpu_legalize_extern_ew_pass", [](mlir::PassManager &self) {
    self.addPass(mlir::triton::xpu::createTritonXPULegalizeExternEW());
  });
}

void init_triton_sdnn_passes_conversion(py::module &&m);
void init_triton_sdnn_passes_transform(py::module &&m);

namespace mlir::triton::xpu {

template <typename T> static bool hasUserOfType(Operation *op) {
  if (isa<T>(op))
    return true;

  for (auto user : op->getUsers()) {
    if (hasUserOfType<T>(user))
      return true;
  }

  return false;
}

// Describes XPU Metadata. It is used to record the XPU related meta
// information from mlir module.
struct XPUMetadata {
  int maxntidx{-1};
  bool isKernel{};
  // Free to extend with other information.
};

static void
extractXPUMetadata(mlir::ModuleOp module,
                   llvm::DenseMap<llvm::StringRef, XPUMetadata> *dic) {
  for (auto op : module.getOps<LLVM::LLVMFuncOp>()) {
    XPUMetadata meta;

    bool hasMetadata{};

    // maxntid
    if (op->hasAttr("xpu.maxntid")) {
      auto attr = op->getAttr("xpu.maxntid");
      meta.maxntidx = mlir::dyn_cast<IntegerAttr>(attr).getInt();
      hasMetadata = true;
    }

    // kernel
    if (op->hasAttr("xpu.kernel")) {
      meta.isKernel = true;
      hasMetadata = true;
    }

    if (hasMetadata)
      dic->try_emplace(op.getNameAttr().strref(), std::move(meta));
  }
}

// Add the xpu related metadata to LLVM IR.
static void amendLLVMFunc(llvm::Function *func, const XPUMetadata &metadata,
                          int xpu_arch) {
  auto *module = func->getParent();
  auto &ctx = func->getContext();
  auto targetArch = std::string("xpu") + std::to_string(xpu_arch);

  if (metadata.maxntidx > 0) {
    auto warps = llvm::ConstantInt::get(llvm::IntegerType::get(ctx, 32),
                                        llvm::APInt(32, metadata.maxntidx));

    llvm::Metadata *md_args[] = {llvm::ValueAsMetadata::get(func),
                                 llvm::MDString::get(ctx, "maxntidx"),
                                 llvm::ValueAsMetadata::get(warps)};

    module->getOrInsertNamedMetadata("xpu.annotations")
        ->addOperand(llvm::MDNode::get(ctx, md_args));
  }

  if (metadata.isKernel) {
    // Set the kernel calling convention and DSOLocal only on definitions;
    // declarations retain the standard C calling convention.
    //   the convention survives on the declares as well: cc 124 collides with
    //   AMDGPU_Gfx_WholeWave and shows up in the .llir as
    //   `declare amdgpu_gfx_whole_wave void @llvm.xpu.dsmadd(...)`.  That (a)
    //   confuses get_kernel_name into picking an intrinsic name, and (b) makes
    //   the downstream llc treat the intrinsic declares as kernel entries, so
    //   XPURT profiling reports llvm.xpu.dsmadd etc. instead of the triton
    //   kernel.  Only a defined function can be a kernel entry: stamp the
    //   calling convention (and DSOLocal) on the body only; declares keep the
    //   plain C convention, matching the t36 (XTDK LLVM 19) output.  The
    //   "kernel" annotation below stays on every function (as t36 does) -- the
    //   only reader (get_kernel_name) skips declares, so it is harmless.
    if (!func->isDeclaration()) {
      func->setDSOLocal(true);
      func->setCallingConv(TrionCallConvXPUKernel);
    }
    llvm::Metadata *mdArgs[] = {
        llvm::ValueAsMetadata::get(func), llvm::MDString::get(ctx, "kernel"),
        llvm::ValueAsMetadata::get(
            llvm::ConstantInt::get(llvm::Type::getInt32Ty(ctx), 1))};
    module->getOrInsertNamedMetadata("xpu.annotations")
        ->addOperand(llvm::MDNode::get(ctx, mdArgs));
  }

  llvm::AttrBuilder funcAttrs(ctx);
  funcAttrs.addAttribute("correctly-rounded-divide-sqrt-fp-math", "false");
  funcAttrs.addAttribute("disable-tail-calls", "false");
  funcAttrs.addAttribute("frame-pointer", "all");
  funcAttrs.addAttribute("less-precise-fpmad", "false");
  funcAttrs.addAttribute("min-legal-vector-width", "0");
  funcAttrs.addAttribute("no-infs-fp-math", "false");
  funcAttrs.addAttribute("no-jump-tables", "false");
  funcAttrs.addAttribute("no-nans-fp-math", "false");
  funcAttrs.addAttribute("no-signed-zeros-fp-math", "false");
  funcAttrs.addAttribute("no-trapping-math", "false");
  funcAttrs.addAttribute("stack-protector-buffer-size", "8");
  funcAttrs.addAttribute("target-cpu", targetArch);
  funcAttrs.addAttribute("unsafe-fp-math", "false");
  funcAttrs.addAttribute("use-soft-float", "false");
  func->addFnAttrs(funcAttrs);
}

} // namespace mlir::triton::xpu

using ret = py::return_value_policy;

void init_triton_xpu_llvm(py::module &&m) {

  m.def("rename_defined_function", [](llvm::Module &mod,
                                      const std::string &oldName,
                                      const std::string &newName) {
    auto *function = mod.getFunction(oldName);
    if (!function || function->isDeclaration())
      throw py::value_error("XPU entry rename requires a defined function");
    if (newName.empty())
      throw py::value_error("XPU entry name must not be empty");
    if (auto *existing = mod.getNamedValue(newName)) {
      if (existing != function)
        throw py::value_error(
            "XPU entry name collides with an existing symbol");
    }
    // Rename the Value itself so calls and ValueAsMetadata annotations retain
    // their references. Replacing printed IR text would also touch unrelated
    // strings and would not reliably handle quoted names.
    function->setName(newName);
  });

  m.def("get_kernel_name", [](llvm::Module &mod) {
    // Only a defined function can be the kernel entry. SDNN also annotates
    // external intrinsic declarations; public LLVM 22 preserves calling
    // convention 124 on them, so declarations must not win kernel selection.
    for (auto &F : mod) {
      if (F.isDeclaration())
        continue;
      if (F.getCallingConv() == TrionCallConvXPUKernel) {
        std::string name = F.getName().str();
        return py::str(name);
      }
    }

    // Fallback reads the function from metadata operand(0), not operand(1):
    // operand(1) is the annotation tag and never names a function. Filter the
    // `kernel` tag and declarations so an intrinsic cannot become the entry.
    auto MD = mod.getNamedMetadata("xpu.annotations");
    std::string name;
    if (MD) {
      for (auto *Op : MD->operands()) {
        if (Op->getNumOperands() != 3)
          continue;
        auto *Prop = llvm::dyn_cast<llvm::MDString>(Op->getOperand(1));
        if (!Prop || Prop->getString() != "kernel")
          continue;
        auto *VAM = llvm::dyn_cast<llvm::ValueAsMetadata>(Op->getOperand(0));
        auto *Fn = llvm::dyn_cast_or_null<llvm::Function>(VAM ? VAM->getValue()
                                                              : nullptr);
        if (!Fn || Fn->isDeclaration())
          continue;
        name = Fn->getName().str();
      }
    }
    return py::str(name);
  });

  m.def("amend_func", [](llvm::Module *llvm_mod, mlir::ModuleOp mlir_mod,
                         llvm::LLVMContext &ctx, int xpu_arch,
                         bool isSdnnKernel = false) {
    llvm::DenseMap<llvm::StringRef, mlir::triton::xpu::XPUMetadata> XPUMetadata;
    extractXPUMetadata(mlir_mod, &XPUMetadata);

    for (auto &func : llvm_mod->functions()) {
      auto it = XPUMetadata.find(func.getName());
      if (it != XPUMetadata.end())
        mlir::triton::xpu::amendLLVMFunc(&func, it->second, xpu_arch);
      if (isSdnnKernel) {
        auto targetFeat = std::string("+cdnn") + std::to_string(xpu_arch);
        func.addFnAttr("target-features", targetFeat);
      }
    }
  });

  m.def("need_extern_lib", [](mlir::ModuleOp module) {
    llvm::SmallVector<mlir::LLVM::LLVMFuncOp> funcs;
    module.walk([&](mlir::LLVM::LLVMFuncOp func) {
      if (func.isExternal())
        funcs.push_back(func);
    });

    return funcs.empty() ? false : true;
  });

  m.def(
      "translate_to_asm",
      [](llvm::Module &module, std::string triple, std::string proc,
         std::string features, std::vector<std::string> flags,
         bool enable_fp_fusion, bool isObject) -> py::object {
        std::string obj;
        {
          // when allow_threads goes out of scope, gil will be released
          py::gil_scoped_release allow_threads;
          // create LLVM module from C++
          obj = translateLLVMIRToASM(module, triple, proc, features, flags,
                                     enable_fp_fusion, isObject);
        }
        if (isObject)
          return py::bytes(obj);
        else
#if !defined(TRITON_CONCEAL_IR) || (TRITON_CONCEAL_IR == 0)
          return py::str(obj);
#else
          return py::str("");
#endif
      },
      ret::take_ownership);
}

extern void insertTritonSDNNDialect(mlir::DialectRegistry &registry);
extern void defineIsSDNNKernel(py::module &m);
extern void defineGetLutInfo(py::module &m);

// The vendor-private ABI predicate.  Defined in a *prebuilt* object
// (`abi_table.cc.o`, staged from the package): the ledger itself never ships,
// only this predicate does.  `extern "C"` is load-bearing -- without it the
// symbol is name-mangled and the module fails to load with
// `undefined symbol: flagtree_private_abi_is_registered`.
extern "C" bool flagtree_private_abi_is_registered(const char *name);

void init_triton_xpu(py::module &&m) {
  m.doc() = "Python bindings to the XPU Triton backend";

  auto passes = m.def_submodule("passes");
  init_triton_xpu_passes_conversion(passes.def_submodule("ttxpuir"));
  init_triton_xpu_passes_transform(passes.def_submodule("ttxpuir"));
  init_triton_sdnn_passes_conversion(passes.def_submodule("ttsdnnir"));
  init_triton_sdnn_passes_transform(passes.def_submodule("ttsdnnir"));
  init_llvm_xpu_passes_transform(passes.def_submodule("llvmxpuir"));
  init_triton_xpu_llvm(m.def_submodule("llvm"));

  // Only the predicate is exposed -- never an enumerable / serializable table.
  m.def(
      "is_registered", &flagtree_private_abi_is_registered,
      "Whether a private intrinsic name is recorded in the vendor ABI ledger.");

  // load dialects
  m.def("load_dialects", [](mlir::MLIRContext &context) {
    mlir::DialectRegistry registry;
    registry.insert<mlir::triton::xpu::TritonXPUDialect>();
    insertTritonSDNNDialect(registry);
    registerLLVMXPUDialectTranslation(registry);
    context.appendDialectRegistry(registry);
    context.loadAllAvailableDialects();
  });

  // check if it is a sdnn kernel
  defineIsSDNNKernel(m); // is_sdnn_kernel

  m.def("is_tle_kernel", [](mlir::ModuleOp &mod) {
    bool hasTLEOp = false;
    mod.walk([&](mlir::Operation *op) {
      auto name = op->getName().getStringRef();
      if (name == "ttg.local_alloc" || name == "triton_xpu.tle_copy_g2l" ||
          name == "triton_xpu.tle_copy_l2g" ||
          name == "triton_xpu.tle_local_ptr" ||
          name == "triton_xpu.get_device_id" ||
          name == "triton_xpu.get_num_pes" ||
          name == "triton_xpu.distributed_barrier" ||
          name == "triton_xpu.signal" || name == "triton_xpu.signal_wait" ||
          name == "triton_xpu.device_init" ||
          name == "triton_xpu.remote_pointer") {
        hasTLEOp = true;
      }
    });
    return hasTLEOp;
  });

  m.def("get_tensor_args", [](mlir::ModuleOp &mod,
                              std::vector<int64_t> &tensorArgs) {
    mod.walk([&](mlir::triton::FuncOp funcOp) {
      tensorArgs.clear();
      for (auto arg : funcOp.getArguments()) {
        auto ptrTy = mlir::dyn_cast<mlir::triton::PointerType>(arg.getType());
        if (!ptrTy || !ptrTy.getPointeeType().isBF16())
          continue;

        llvm::SmallVector<mlir::Value, 8> worklist = {arg};
        llvm::DenseSet<mlir::Value> visited;

        // RegionBranchOpInterface: map parent op operands to region entry block
        // args.
        //
        // Example (scf.for):
        //   Parent operands: [lb(0), ub(1), step(2), initA(3), initB(4)]
        //   Entry block args: [iv(0), A(1), B(2)]
        //   getEntrySuccessorOperands(region) returns the forwarded slice:
        //   [initA, initB]
        //
        //   Let F = forwarded size = 2; entry arg count = 3 => produced count P
        //   = 3 - 2 = 1 (iv)
        //
        //   Begin index in parent operands BIdx = 3 (start at initA)
        //   If current use index U = 3 => argIdx = P + (U - BIdx) = 1 + (3 - 3)
        //   = 1 (maps to A)
        //
        //   If U = 4 => argIdx = 1 + (4 - 3) = 2 (maps to B)
        auto pushRegionEntryArg = [&](mlir::OpOperand &use,
                                      mlir::RegionBranchOpInterface regionOp) {
          for (mlir::Region &region : regionOp->getRegions()) {
            if (region.empty())
              continue;
#if defined(TRITON_MLIR_REGIONSUCCESSOR_OP_CTOR)
            // Public MLIR: takes RegionSuccessor (wrap the region).
            auto forwarded = regionOp.getEntrySuccessorOperands(
                ::mlir::RegionSuccessor(&region));
#else
            auto forwarded = regionOp.getEntrySuccessorOperands(region);
#endif
            if (forwarded.empty())
              continue;
            mlir::Block &entry = region.front();
            unsigned F = forwarded.size();
            unsigned P = entry.getNumArguments() - F;
            unsigned B = forwarded.getBeginOperandIndex();
            unsigned U = use.getOperandNumber();
            if (U >= B && U < B + F) {
              unsigned argIdx = P + (U - B);
              worklist.push_back(entry.getArgument(argIdx));
            }
          }
        };

        auto pushTerminatorSuccArg = [&](mlir::OpOperand &use,
                                         mlir::BranchOpInterface br) {
          mlir::Operation *term = br.getOperation();
          for (unsigned succIndex = 0; succIndex < term->getNumSuccessors();
               ++succIndex) {
            mlir::Block *succ = term->getSuccessor(succIndex);
            auto succOps = br.getSuccessorOperands(succIndex);
            auto forwarded = succOps.getForwardedOperands();
            if (forwarded.empty())
              continue;
            unsigned P = succOps.getProducedOperandCount();
            unsigned B = forwarded.getBeginOperandIndex();
            unsigned F = forwarded.size();
            unsigned U = use.getOperandNumber();
            if (U >= B && U < B + F) {
              unsigned argIdx = P + (U - B);
              worklist.push_back(succ->getArgument(argIdx));
            }
          }
        };

        while (!worklist.empty()) {
          mlir::Value current = worklist.pop_back_val();
          if (!visited.insert(current).second)
            continue;

          for (auto &use : current.getUses()) {
            llvm::TypeSwitch<mlir::Operation *>(use.getOwner())
                .Case([&](mlir::triton::LoadOp loadOp) {
                  if (mlir::triton::xpu::hasUserOfType<mlir::triton::DotOp>(
                          loadOp))
                    tensorArgs.push_back(arg.getArgNumber());
                })
                .Case([&](mlir::RegionBranchOpInterface regionOp) {
                  pushRegionEntryArg(use, regionOp);
                })
                .Case([&](mlir::BranchOpInterface br) {
                  pushTerminatorSuccArg(use, br);
                })
                .Case([&](mlir::scf::YieldOp yieldOp) {
                  auto res =
                      yieldOp->getParentOp()->getResult(use.getOperandNumber());
                  worklist.push_back(res);
                })
                .Default([&](mlir::Operation *op) {
                  for (auto res : op->getResults())
                    worklist.push_back(res);
                });
          }
        }
      }
    });

    mod.walk([&](mlir::func::FuncOp funcOp) {
      std::vector<int64_t> _tensorArgs;
      for (auto argIdx : tensorArgs) {
        auto arg = funcOp.getArgument(argIdx);
        auto memrefTy = mlir::cast<mlir::UnrankedMemRefType>(arg.getType());
        if (memrefTy.getElementType().isF16()) {
          _tensorArgs.push_back(argIdx);
        }
      }
      tensorArgs = _tensorArgs;
    });

    return tensorArgs;
  });

  defineGetLutInfo(m);

  m.def("get_buffer_len", [](mlir::ModuleOp &mod, unsigned maxBufferSize,
                             int elemBytes) {
    unsigned bufferLen = maxBufferSize;

    auto _get_buffer_len = [&](mlir::Type &ptrTy, unsigned maxBufferSize,
                               unsigned &bufferLen) {
      mlir::Type ptrdataTy;
      if (auto ptrTensorTy = mlir::dyn_cast<mlir::RankedTensorType>(ptrTy)) {
        ptrdataTy =
            mlir::cast<mlir::triton::PointerType>(ptrTensorTy.getElementType())
                .getPointeeType();
      } else {
        ptrdataTy =
            mlir::cast<mlir::triton::PointerType>(ptrTy).getPointeeType();
      }
      if (ptrdataTy.isBF16() || ptrdataTy.isF16() || ptrdataTy.isF32()) {
        unsigned bitWidth = ptrdataTy.getIntOrFloatBitWidth();
        bufferLen = std::min(bufferLen, maxBufferSize / (bitWidth / 8));
      }
    };

    mod.walk([&](mlir::triton::LoadOp loadOp) {
      auto ptrTy = loadOp.getPtr().getType();
      _get_buffer_len(ptrTy, maxBufferSize, bufferLen);
    });
    mod.walk([&](mlir::triton::StoreOp storeOp) {
      auto ptrTy = storeOp.getPtr().getType();
      _get_buffer_len(ptrTy, maxBufferSize, bufferLen);
    });
    bufferLen = elemBytes == 0 ? bufferLen : maxBufferSize / elemBytes;
    return bufferLen;
  });
}
