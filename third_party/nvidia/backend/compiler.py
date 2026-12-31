from triton.backends.compiler import BaseBackend, GPUTarget, Language, ReplaceLowering  # flagtree pipeline enhance
from triton._C.libtriton import ir, passes, llvm, nvidia
from triton._C.libtriton import tle
from triton import knobs
from flagtree import _flagprism
from triton.runtime.errors import PTXASError
from triton.runtime._distributed import DistributedRtContext

from copy import deepcopy
import dataclasses  # flagtree pipeline enhance
from dataclasses import dataclass
import functools
from typing import Any, Dict, Tuple, Optional
from types import ModuleType
import hashlib
import re
import tempfile
import signal
import os
import subprocess
from pathlib import Path
from triton._common_ir import ENABLED as COMMON_IR_ENABLED
from .distributed import Distributed


def min_dot_size(target: GPUTarget):

    def check_dot_compatibility(lhs_type, rhs_type) -> Tuple[int, int, int]:  # [m, n, k]
        lhs_bitwidth = lhs_type.scalar.primitive_bitwidth
        rhs_bitwidth = rhs_type.scalar.primitive_bitwidth
        assert lhs_bitwidth == rhs_bitwidth, "lhs and rhs bitwidth must be the same"
        # For small M/N the input we can still use tensorcores with padding.
        if lhs_bitwidth == 8:
            return (1, 1, 32)
        else:
            return (1, 1, 16)

    return check_dot_compatibility


def get_ptxas(arch: int) -> knobs.NvidiaTool:
    return knobs.nvidia.ptxas_blackwell if arch >= 100 else knobs.nvidia.ptxas


@functools.lru_cache()
def get_ptxas_version(arch: int = 80):
    mock_ver = knobs.nvidia.mock_ptx_version
    if mock_ver is not None:
        return mock_ver  # This is not really a version of ptxas, but it is good enough for testing
    version = subprocess.check_output([get_ptxas(arch).path, "--version"]).decode("utf-8")
    return version


@functools.lru_cache()
def ptx_get_version(cuda_version) -> int:
    '''
    Get the highest PTX version supported by the current CUDA driver.
    '''
    assert isinstance(cuda_version, str)
    major, minor = map(int, cuda_version.split('.'))
    if major == 12:
        if minor < 6:
            return 80 + minor
        else:
            return 80 + minor - 1
    if major == 11:
        return 70 + minor
    if major == 10:
        return 63 + minor

    if major >= 13:
        base_ptx = 90
        return base_ptx + (major - 13) * 10 + minor

    raise RuntimeError("Triton only support CUDA 10.0 or higher, but got CUDA version: " + cuda_version)


def get_ptx_version_from_options(options, arch: int):
    ptx_version = options.ptx_version
    if ptx_version is None:
        cuda_version = get_ptxas(arch).version
        ptx_version = ptx_get_version(cuda_version)
    return ptx_version


@functools.lru_cache()
def get_features(options, arch: int):
    ptx_version = get_ptx_version_from_options(options, arch)

    # PTX 8.6 is the max version supported by llvm c1188642.
    #
    # To check if a newer PTX version is supported, increase this value
    # and run a test.  If it's not supported, LLVM will print a warning
    # like "+ptx8.4 is not a recognized feature for this target".
    llvm_ptx_version = min(86, ptx_version)
    features = f'+ptx{llvm_ptx_version}'
    return features


@functools.lru_cache(None)
def file_hash(path):
    with open(path, "rb") as f:
        return hashlib.sha256(f.read()).hexdigest()


def sm_arch_from_capability(capability: int):
    # TODO: Handle non-"a" sms
    suffix = "a" if capability >= 90 else ""
    return f"sm_{capability}{suffix}"


@dataclass(frozen=True)
class CUDAOptions:
    num_warps: int = 4
    num_ctas: int = 1
    cluster_dims: Tuple[int, int, int] = (1, 1, 1)
    num_stages: int = 3
    warp_size: int = 32
    # maxnreg corresponds to the ptx parameter .maxnreg, which controls the
    # maximum number of 32-bit registers used by one thread.
    maxnreg: Optional[int] = None
    ptx_version: int = None
    ptx_options: Optional[str] = knobs.nvidia.ptxas_options
    ir_override: Optional[str] = None  # filename of a user-defined IR (*.{ttir|ttgir|llir|ptx})
    enable_fp_fusion: bool = True
    enable_reflect_ftz: bool = True  # ftz in libdevice
    launch_cooperative_grid: bool = False
    launch_pdl: bool = False
    supported_fp8_dtypes: Tuple[str] = ("fp8e5", "fp8e4b15")
    deprecated_fp8_dot_operand_dtypes: Tuple[str] = ()
    default_dot_input_precision: str = "tf32"
    allowed_dot_input_precisions: Tuple[str] = ("tf32", "tf32x3", "ieee", 'bf16x3', 'bf16x6')
    max_num_imprecise_acc_default: bool = None
    extern_libs: dict = None
    debug: bool = False
    backend_name: str = 'cuda'
    sanitize_overflow: bool = True
    arch: str = None
    instrumentation_mode: str = ""
    flagcx_load: bool = False
    # flagtree pipeline enhance: per-kernel switches of the pipelining fixes
    # (all subject to FLAGTREE_PIPELINE_ENHANCE); they can be set from a
    # triton.Config like num_stages.
    # Issue the prefetch of the next block before the in-loop wgmma wait it
    # does not depend on (block-scale GEMM, fp8 accumulate, ...).
    pipeline_hoist_copy: bool = True
    # Prefetch the index loads of indirect loads too (the upstream rule). With
    # False the index loads (page table, token ids) stay synchronous and the
    # data loads get the whole prefetch depth num_stages - 1.
    pipeline_index_prefetch: bool = True
    # Merge the loads a loop reads in several layouts: "all" merges a group
    # only when every copy is prefetched, "any" also when some copies are
    # synchronous, "off" disables the merge.
    pipeline_merge_loads: str = "all"
    # Keep the wgmma accumulator of a plain GEMM loop in flight across the
    # iterations instead of waiting for it at the end of each iteration. The
    # backend reverts it when ptxas spills more registers with it.
    pipeline_wgmma_carry: bool = True

    def __post_init__(self):
        # begin flagtree pipeline enhance
        if self.pipeline_merge_loads not in ("off", "all", "any"):
            raise ValueError(f"pipeline_merge_loads must be 'off', 'all' or 'any', "
                             f"got {self.pipeline_merge_loads!r}")
        # end flagtree pipeline enhance
        default_libdir = Path(__file__).parent / 'lib'
        extern_libs = {} if self.extern_libs is None else dict(self.extern_libs)
        if not extern_libs.get('libdevice', None):
            extern_libs['libdevice'] = knobs.nvidia.libdevice_path or str(default_libdir / 'libdevice.10.bc')

        # flagtree tle raw: libnvshmem_device when @dialect(library="nvshmem") enabled in utils.
        try:
            from triton.experimental.tle.raw.nvshmem.utils import (
                is_nvshmem_device_bc_enabled,
                resolve_nvshmem_device_bitcode,
            )
            if is_nvshmem_device_bc_enabled():
                nvshmem_bc = resolve_nvshmem_device_bitcode(arch=self.arch)
                if nvshmem_bc is not None:
                    extern_libs.update({"libnvshmem_device": str(nvshmem_bc)})
        except Exception:
            pass

        # flagtree tle distributed: Add distributed bitcode library(libflagcx_device.bc) if distributed features are enabled.
        extern_libs.update(Distributed().get_extern_libs())
        object.__setattr__(self, 'extern_libs', tuple(extern_libs.items()))
        assert self.num_warps > 0 and (self.num_warps & (self.num_warps - 1)) == 0, \
               "num_warps must be a power of 2"

    def hash(self):
        hash_dict = dict(self.__dict__)
        hash_dict["extern_libs"] = tuple((k, file_hash(v)) for k, v in sorted(hash_dict["extern_libs"]))
        key = "_".join([f"{name}-{val}" for name, val in sorted(hash_dict.items())])
        return hashlib.sha256(key.encode("utf-8")).hexdigest()


class CUDABackend(BaseBackend):
    optimized_llvm_transform_version = 1  # FlagPrism: supports inserting probes into optimized LLVM IR.
    instrumentation = None

    @staticmethod
    def supports_target(target: GPUTarget):
        return target.backend == 'cuda'

    def _parse_arch(self, arch):
        pattern = r"^sm(\d+)$"
        match = re.fullmatch(pattern, arch)
        if not match:
            raise ValueError(f"TRITON_OVERRIDE_ARCH must have the form {pattern}")
        return int(match.group(1))

    def get_target_name(self, options) -> str:
        capability = self._parse_arch(options.arch)
        return f"cuda:{capability}"

    def __init__(self, target: GPUTarget) -> None:
        super().__init__(target)
        self.binary_ext = "cubin"

    def set_env_option_defaults(self, options: dict) -> None:
        if options.get("flagcx_load") is None:
            options["flagcx_load"] = knobs.nvidia.flagcx_load

    def parse_options(self, opts) -> Any:
        # Enable debug mode for ConSan, so device-side assertions are not optimized out
        if "instrumentation_mode" in opts and opts["instrumentation_mode"] == "consan":
            opts["debug"] = True

        args = {'arch': knobs.runtime.override_arch or f"sm{self.target.arch}"}
        args.update({k: opts[k] for k in CUDAOptions.__dataclass_fields__.keys() if k in opts if opts[k] is not None})
        self.set_env_option_defaults(args)
        capability = int(self._parse_arch(args["arch"]))

        # begin flagtree tle
        cluster_dims = args.get("cluster_dims", (1, 1, 1))
        if not isinstance(cluster_dims, (tuple, list)) or len(cluster_dims) != 3:
            raise ValueError(f"cluster_dims must be a tuple/list of 3 ints, got {cluster_dims!r}")
        if not all(isinstance(v, int) and v > 0 for v in cluster_dims):
            raise ValueError(f"cluster_dims values must be positive ints, got {cluster_dims!r}")
        cluster_dims = tuple(cluster_dims)
        args["cluster_dims"] = cluster_dims
        # end flagtree tle

        if args.get("num_ctas", 1) > 1 and capability < 90:
            raise ValueError((f"num_ctas > 1 requires NVIDIA SM90+ (Hopper). "
                              f"Current target is sm_{capability}. This configuration will fail. "
                              f"Please set num_ctas=1 or target an SM90+ GPU."))
        # begin flagtree tle
        if functools.reduce(lambda a, b: a * b, cluster_dims, 1) > 1 and capability < 90:
            raise ValueError((f"cluster_dims={cluster_dims} requires NVIDIA SM90+ (Hopper). "
                              f"Current target is sm_{capability}. This configuration will fail. "
                              f"Please use cluster_dims=(1, 1, 1) or target an SM90+ GPU."))
        # end flagtree tle

        if "supported_fp8_dtypes" not in args:
            supported_fp8_dtypes = set(CUDAOptions.supported_fp8_dtypes)
            if capability >= 89:
                supported_fp8_dtypes.add("fp8e4nv")
            args["supported_fp8_dtypes"] = tuple(sorted(supported_fp8_dtypes))

        if "deprecated_fp8_dot_operand_dtypes" not in args:
            if capability >= 90:
                args["deprecated_fp8_dot_operand_dtypes"] = ("fp8e4b15", )

        if "enable_fp_fusion" not in args:
            args["enable_fp_fusion"] = knobs.language.default_fp_fusion

        args["max_num_imprecise_acc_default"] = 2**30 if capability == 90 else 0

        return CUDAOptions(**args)

    def pack_metadata(self, metadata):
        cluster_dims = getattr(metadata, "cluster_dims", (1, 1, 1))
        if not isinstance(cluster_dims, (tuple, list)) or len(cluster_dims) != 3:
            cluster_dims = (1, 1, 1)
        return (
            metadata.num_warps,
            metadata.num_ctas,
            metadata.shared,
            int(cluster_dims[0]),
            int(cluster_dims[1]),
            int(cluster_dims[2]),
        )

    def get_codegen_implementation(self, options):
        import triton.language.extra.cuda as cuda
        capability = int(self._parse_arch(options.arch))
        codegen_fns = {
            "convert_custom_types":
            cuda.convert_custom_float8_sm80 if capability >= 80 else cuda.convert_custom_float8_sm70, "min_dot_size":
            min_dot_size(self.target)
        }
        return codegen_fns

    def get_module_map(self) -> Dict[str, ModuleType]:
        from triton.language.extra.cuda import libdevice
        return {"triton.language.extra.libdevice": libdevice}

    def load_dialects(self, ctx):
        nvidia.load_dialects(ctx)
        if COMMON_IR_ENABLED:
            tle.load_tile_dialects(ctx)
        if CUDABackend.instrumentation:
            CUDABackend.instrumentation.load_dialects(ctx)

    @staticmethod
    def make_ttir(mod, metadata, opt, capability):
        # flagtree tle raw
        kernel_init_hooks = mod.get_operation().get_str_attr("tle.raw.kernel_init_hooks")
        metadata["kernel_init_hooks"] = kernel_init_hooks.split(",") if kernel_init_hooks else []

        pm = ir.pass_manager(mod.context)
        pm.enable_debug()
        passes.common.add_inliner(pm)
        if COMMON_IR_ENABLED:
            nvidia.passes.commonir.add_to_ttgir(pm, capability >= 80)
        passes.ttir.add_rewrite_tensor_pointer(pm)
        if capability // 10 < 9:
            passes.ttir.add_rewrite_tensor_descriptor_to_pointer(pm)
        passes.common.add_canonicalizer(pm)
        passes.ttir.add_combine(pm)
        passes.ttir.add_reorder_broadcast(pm)
        passes.common.add_cse(pm)
        passes.common.add_symbol_dce(pm)
        passes.ttir.add_loop_vectorize(pm)
        passes.ttir.add_loop_unroll(pm)
        # flagtree: Plan logical roots after TTIR cleanup and before assigning register layouts.
        if hasattr(tle.passes, "add_plan_logical_domains"):
            # Logical copy planning needs the CTA warp count before TTGPU conversion.
            mod.set_attr("ttg.num-warps", ir.builder(mod.context).get_int32_attr(opt.num_warps))
            tle.passes.add_plan_logical_domains(pm)
        pm.run(mod, 'make_ttir')
        return mod

    @staticmethod
    def make_ttgir(mod, metadata, opt, capability):
        # flagtree keep smem read order
        keep_smem_read_order = knobs.compilation.keep_smem_read_order

        # Set maxnreg on all kernels, if it was provided.
        if opt.maxnreg is not None:
            mod.set_attr("ttg.maxnreg", ir.builder(mod.context).get_int32_attr(opt.maxnreg))

        pm = ir.pass_manager(mod.context)
        dump_enabled = pm.enable_debug()
        emuTF32 = (capability // 10 >= 8)
        # Keep the source pointer DAG visible in TTIR, just like the device
        # remote path. Fuse remote transfers only at the TTIR -> TTGIR boundary,
        # while pointer provenance and original argument ordinals are intact.
        tle.passes.add_fuse_remote_transfers(pm)
        # flagtree tle distributed
        if DistributedRtContext().is_lite_mode:
            tle.passes.add_params_for_distribution(pm)
        passes.ttir.add_convert_to_ttgpuir(pm, f"cuda:{capability}", opt.num_warps, 32, opt.num_ctas)
        # flagtree tle: lower tle.extract_tile
        tle.passes.add_lower_extract_tile(pm)
        # flagtree tle: lower tle.insert_tile
        tle.passes.add_lower_insert_tile(pm)
        # Canonicalize static gmem->local_ptr(shared) chunk copies after TTIR
        # has been converted to TTGPU encodings, but before local-pointer
        # lowering obscures the load->store pattern. This rewrites the
        # source-level chunk staging into direct async copies targeting
        # memdesc subviews of the final shared operand buffer.
        tle.passes.add_optimize_local_pointer_async_stores(pm)
        # flagtree pass: fold an ordered join/transpose/reshape K concatenation
        # into a single op before any layout is assigned, so the operand
        # encodings are chosen for one wide operand. Left as a join chain, the
        # operand is staged through shared memory instead of reaching the mma
        # in registers.
        if knobs.nvidia.concat_dot_operand and hasattr(passes.ttgpuir, "add_concat_dot_operand"):
            passes.ttgpuir.add_concat_dot_operand(pm)
        # optimize TTGIR
        passes.ttgpuir.add_coalesce(pm)
        passes.ttgpuir.add_process_shared_memory_hint(pm)  # flagtree hints
        passes.ttgpuir.add_f32_dot_tc(pm, emuTF32)
        # TODO(Qingyi): Move PlanCTAPass to the front of CoalescePass
        nvidia.passes.ttnvgpuir.add_plan_cta(pm)
        # flagtree rlc enhance
        passes.ttgpuir.add_remove_layout_conversions(pm, knobs.nvidia.rlc_enhance)
        passes.ttgpuir.add_optimize_thread_locality(pm)
        tle.passes.add_early_assign_memory_space(pm)
        # begin flagtree tle
        tle.passes.add_select_encodings(pm)
        tle.passes.add_insert_local_pointer_barriers(pm)
        # flagtree keep smem read order
        if keep_smem_read_order:
            tle.passes.add_optimize_local_pointer_loads(pm, keep_smem_read_order)
        else:
            tle.passes.add_optimize_local_pointer_loads(pm)
        tle.passes.add_optimize_local_pointer_stores(pm)
        # end flagtree tle
        passes.ttgpuir.add_accelerate_matmul(pm)
        tle.passes.add_lower_wgmma(pm)
        # flagtree pass: merge segmented dot chains whose operands are proven
        # ordered slices of one wider operand. Runs after accelerate-matmul so
        # the mma layout is known, and before remove-layout-conversions so the
        # per-extract converts it leaves behind get folded into the dots.
        if knobs.nvidia.concat_dot_operand and hasattr(passes.ttgpuir, "add_merge_segmented_dot"):
            passes.ttgpuir.add_merge_segmented_dot(pm)
        # flagtree rlc enhance
        passes.ttgpuir.add_remove_layout_conversions(pm, knobs.nvidia.rlc_enhance)
        passes.ttgpuir.add_optimize_dot_operands(pm, capability >= 80)
        # flagtree pass: layout cleanup can expose a chain the first run could
        # not see, so match once more over the settled register layouts.
        if knobs.nvidia.concat_dot_operand and hasattr(passes.ttgpuir, "add_merge_segmented_dot"):
            passes.ttgpuir.add_merge_segmented_dot(pm)
        tle.passes.add_promote_local_store_staging(pm)
        nvidia.passes.ttnvgpuir.add_optimize_descriptor_encoding(pm)
        passes.ttir.add_loop_aware_cse(pm)
        tle.passes.add_lower_barriers(pm)
        if capability // 10 in [8, 9]:
            passes.ttgpuir.add_fuse_nested_loops(pm)
            passes.common.add_canonicalizer(pm)
            passes.ttir.add_triton_licm(pm)
            passes.common.add_canonicalizer(pm)
            passes.ttgpuir.add_combine_tensor_select_and_if(pm)
            tle.passes.add_lower_pipe_to_nvws(pm)
            if tle is not None:
                tle.passes.add_restore_pipe_function_calls(pm)
            nvidia.passes.hopper.add_hopper_warpspec(pm, opt.num_stages, dump_enabled)
            if tle is not None:
                # Pipe calls also exist in kernels without warp-specialized regions.
                nvidia.passes.hopper.add_lower_ws_tokens(pm)
            tle.passes.add_downgrade_invalid_async_copy(pm)
            CUDABackend._add_assign_latencies(pm, opt)  # flagtree pipeline enhance
            passes.ttgpuir.add_schedule_loops(pm)
            tle.passes.add_tile_style_pipeline_schedule(pm)
            tle.passes.add_materialize_tile_style_pipeline(pm)
            # flagtree pipeline enhance
            CUDABackend._add_pipeline(pm, opt, dump_enabled)
        elif capability // 10 >= 10:
            passes.ttgpuir.add_fuse_nested_loops(pm)
            passes.common.add_canonicalizer(pm)
            passes.ttir.add_triton_licm(pm)
            if tle is not None:
                # Explicit pipes do not need Hopper's automatic warp partitioning.
                tle.passes.add_lower_pipe_to_nvws(pm)
                tle.passes.add_restore_pipe_function_calls(pm)
                nvidia.passes.hopper.add_lower_ws_tokens(pm)
            passes.ttgpuir.add_optimize_accumulator_init(pm)
            passes.ttgpuir.add_hoist_tmem_alloc(pm, False)
            nvidia.passes.ttnvgpuir.add_promote_lhs_to_tmem(pm)
            tle.passes.add_downgrade_invalid_async_copy(pm)
            CUDABackend._add_assign_latencies(pm, opt)  # flagtree pipeline enhance
            passes.ttgpuir.add_schedule_loops(pm)
            passes.ttgpuir.add_warp_specialize(pm, opt.num_stages)
            # flagtree pipeline enhance
            CUDABackend._add_pipeline(pm, opt, dump_enabled)
            passes.ttgpuir.add_optimize_partition_warps(pm)
            passes.ttgpuir.add_combine_tensor_select_and_if(pm)
            # hoist again and allow hoisting out of if statements
            passes.ttgpuir.add_hoist_tmem_alloc(pm, True)
            nvidia.passes.ttnvgpuir.add_remove_tmem_tokens(pm)
        else:
            passes.ttir.add_triton_licm(pm)
        # flagtree tle raw: keep raw tensor dependencies visible through pipeline passes.
        tle.raw_passes.add_tle_convert_arg_to_memdesc(pm)
        tle.raw_passes.add_tle_remove_redundant_copy(pm)
        passes.common.add_canonicalizer(pm)
        passes.ttir.add_loop_aware_cse(pm)
        passes.ttgpuir.add_prefetch(pm)
        passes.ttgpuir.add_optimize_dot_operands(pm, capability >= 80)
        passes.ttgpuir.add_coalesce_async_copy(pm)
        tle.passes.add_downgrade_invalid_async_copy(pm)
        nvidia.passes.ttnvgpuir.add_optimize_tmem_layouts(pm)
        if capability // 10 >= 9:
            # flagtree tle: Apply TLE TMA copy lowering before standard NVIDIA TMA lowering
            tle.passes.add_lower_tma_copy(pm)
            tle.passes.add_schedule_tma_store_sync(pm)
            nvidia.passes.ttnvgpuir.add_tma_lowering(pm)
        # flagtree rlc enhance
        passes.ttgpuir.add_remove_layout_conversions(pm, knobs.nvidia.rlc_enhance)
        nvidia.passes.ttnvgpuir.add_interleave_tmem(pm)
        passes.ttgpuir.add_reduce_data_duplication(pm)
        # flagtree keep smem read order: the option has its own binding, which exists only in a build that
        # defines __FLAGTREE_KEEP_SMEM_READ_ORDER__; any other build runs the original pass
        if keep_smem_read_order and hasattr(passes.ttgpuir, "add_reorder_instructions_keep_smem_read_order"):
            passes.ttgpuir.add_reorder_instructions_keep_smem_read_order(pm)
        else:
            passes.ttgpuir.add_reorder_instructions(pm)
        # flagtree tle: Lowering load with tt.load.async attribute
        tle.passes.add_lower_async_load(pm)
        passes.ttir.add_loop_aware_cse(pm)
        passes.common.add_symbol_dce(pm)
        nvidia.passes.ttnvgpuir.add_fence_insertion(pm, capability)
        nvidia.passes.ttnvgpuir.add_lower_mma(pm)
        # Materialize physical named barrier ids in the user-visible TTGIR
        # after warp-specialization structure is known.
        tle.passes.add_allocate_named_barriers(pm)
        passes.common.add_sccp(pm)
        passes.common.add_cse(pm)
        passes.common.add_canonicalizer(pm)
        # flagtree pass: rebuild the join tree for any concat whose operand did
        # not end up with a layout the register relabel can serve. Runs after
        # everything that can still fold or retag the operand.
        if knobs.nvidia.concat_dot_operand and hasattr(passes.ttgpuir, "add_expand_concat_dot_operand"):
            passes.ttgpuir.add_expand_concat_dot_operand(pm)

        # FlagPrism: mark the regions to profile after the Triton GPU optimization passes.
        if _flagprism.is_recording_hook(CUDABackend.instrumentation):
            CUDABackend.instrumentation.patch("ttgpuir_complete", pm, mod.context)
        pm.run(mod, 'make_ttgir')
        if hasattr(nvidia.passes.ttnvgpuir, "fold_identity_layout_conversions"):
            nvidia.passes.ttnvgpuir.fold_identity_layout_conversions(mod)
        # flagtree pipeline enhance: whether a loop keeps its wgmma accumulator
        # in flight across the iterations (see _make_cubin_with_carry_guard).
        metadata["pipeline_wgmma_carry_applied"] = bool(
            mod.get_operation().get_bool_attr("flagtree.pipeline_wgmma_carry"))
        metadata["tle_remote_buffer_bindings"] = mod.get_operation().get_str_attr("tle.remote_buffer_bindings") or ""
        # begin flagtree tle
        # launch_cooperative_grid may be toggled during frontend semantic lowering
        # (e.g. device_mesh + distributed_barrier grid mode), so refresh it here.
        metadata["launch_cooperative_grid"] = opt.launch_cooperative_grid
        # cluster_dims may also be inferred/updated by frontend mesh semantics.
        metadata["cluster_dims"] = tuple(opt.cluster_dims)
        # end flagtree tle
        metadata["tensordesc_meta"] = mod.get_tensordesc_metadata()
        return mod

    # begin flagtree pipeline enhance
    @staticmethod
    def _add_assign_latencies(pm, opt):
        """assign_latencies, then the merge of the duplicate loads, with the FlagTree switches.

        FLAGTREE_PIPELINE_ENHANCE=0 restores the upstream TTGIR pipelining
        (the extra WGMMA operand slot of #1460, the index prefetch, the load
        merge, the copy hoist and the wgmma carry); otherwise each switch
        follows its CUDAOptions field. The knob does not reach the LLVM
        lowering: the cp.async cache-hint and cache-modifier fixes of #1460
        (LoadStoreOpToLLVM.cpp) are build-time only, because without them the
        op traps in ptxas or fails to compile, so there is no lowering to fall
        back to. A build without __FLAGTREE_PIPELINE_ENHANCE__ only has the
        upstream passes.
        """
        if not hasattr(passes.ttgpuir, "add_merge_duplicate_loads"):
            passes.ttgpuir.add_assign_latencies(pm, opt.num_stages)
            return
        enhance = knobs.nvidia.pipeline_enhance
        passes.ttgpuir.add_assign_latencies(pm, opt.num_stages, (not enhance) or opt.pipeline_index_prefetch)
        if enhance and opt.pipeline_merge_loads != "off":
            passes.ttgpuir.add_merge_duplicate_loads(pm, opt.pipeline_merge_loads)

    @staticmethod
    def _add_pipeline(pm, opt, dump_enabled):
        """The pipeline pass with the FlagTree switches (see _add_assign_latencies)."""
        enhance = knobs.nvidia.pipeline_enhance
        if not hasattr(passes.ttgpuir, "add_merge_duplicate_loads"):
            passes.ttgpuir.add_pipeline(pm, opt.num_stages, dump_enabled, enhance)
            return
        passes.ttgpuir.add_pipeline(pm, opt.num_stages, dump_enabled, enhance, opt.pipeline_hoist_copy,
                                    opt.pipeline_wgmma_carry)

    # end flagtree pipeline enhance

    def gluon_to_ttgir(self, src, metadata, options, capability):
        mod = src
        pm = ir.pass_manager(mod.context)
        pm.enable_debug()

        passes.gluon.add_inliner(pm)
        passes.gluon.add_infer_coalesced_encodings(pm)
        passes.gluon.add_resolve_auto_encodings(pm)
        nvidia.passes.ttnvgpuir.add_tma_lowering(pm)
        passes.gluon.add_canonicalizer(pm)
        passes.common.add_sccp(pm)
        passes.ttir.add_loop_aware_cse(pm)
        passes.gluon.add_canonicalizer(pm)
        passes.ttgpuir.add_combine_tensor_select_and_if(pm)

        # FlagPrism: mark the regions to profile after the Gluon GPU optimization passes.
        if _flagprism.is_recording_hook(CUDABackend.instrumentation):
            CUDABackend.instrumentation.patch("ttgpuir_complete", pm, mod.context)
        pm.run(mod, 'gluon_to_ttgir')
        metadata["tensordesc_meta"] = mod.get_tensordesc_metadata()
        return mod

    def make_llir(self, src, metadata, options, capability):
        ptx_version = get_ptx_version_from_options(options, self.target.arch)

        mod = src
        # TritonGPU -> LLVM-IR (MLIR)
        pm = ir.pass_manager(mod.context)
        pm.enable_debug()

        passes.ttgpuir.add_combine_tensor_select_and_if(pm)
        passes.ttgpuir.add_allocate_warp_groups(pm)
        passes.convert.add_scf_to_cf(pm)
        passes.gluon.add_inliner(pm)
        nvidia.passes.ttgpuir.add_allocate_shared_memory_nv(pm, capability, ptx_version)
        nvidia.passes.ttnvgpuir.add_allocate_tensor_memory(pm)
        nvidia.passes.ttnvgpuir.add_check_matmul_two_cta(pm)
        if knobs.compilation.instrumentation_mode == "consan":
            # Call ConcurrencySanitizerPass here, before allocating global scratch memory but after allocating tensor and shared
            passes.ttgpuir.add_concurrency_sanitizer(pm)
        passes.ttgpuir.add_allocate_global_scratch_memory(pm)
        nvidia.passes.ttnvgpuir.add_proxy_fence_insertion(pm, capability)

        pm.run(mod, 'make_llir.before_tle_passes')
        pm = ir.pass_manager(mod.context)
        pm.enable_debug()
        # flagtree tle raw: Materialize deferred tle_raw sources before inlining DSL regions.
        from .deferred_raw import deferred_raw_materialize
        deferred_raw_materialize(pm, mod)
        # Inline non-deferred TLE DSL regions before TritonGPU->LLVM lowering.
        tle.raw_passes.add_tle_dsl_region_inline(pm)
        # Keep this as an idempotent guard for externally provided TTGIR.
        tle.passes.add_allocate_named_barriers(pm)

        # instrumentation point here so we can override IRs above (e.g., ttir and ttgir)
        if CUDABackend.instrumentation:
            CUDABackend.instrumentation.patch("ttgpuir_to_llvmir", pm, mod.context)
        nvidia.passes.ttgpuir.add_to_llvmir(pm, capability, ptx_version)
        passes.common.add_canonicalizer(pm)
        passes.common.add_cse(pm)
        nvidia.passes.ttnvgpuir.add_nvgpu_to_llvm(pm)
        nvidia.passes.ttnvgpuir.add_warp_specialize_to_llvm(pm)
        if hasattr(tle, "passes"):
            tle.passes.add_shared_offset_function_abi(pm)
        passes.common.add_canonicalizer(pm)
        passes.common.add_cse(pm)
        passes.common.add_symbol_dce(pm)
        passes.convert.add_nvvm_to_llvm(pm)

        if not knobs.compilation.disable_line_info and not knobs.compilation.dump_ir_extract_di_local_variables:
            passes.llvmir.add_di_scope(pm)

        if CUDABackend.instrumentation:
            CUDABackend.instrumentation.patch("llvmir_to_llvm", pm, mod.context)

        pm.run(mod, 'make_llir')

        if knobs.compilation.dump_ir_extract_di_local_variables:
            # comments below on why separate it
            if not knobs.compilation.disable_line_info:
                pm = ir.pass_manager(mod.context)
                pm.enable_debug()
                passes.llvmir.add_di_scope(pm)
                pm.run(mod, 'make_llir.disable_line_info')

            # insert dbg intrinsic with several DI Attribute including source
            # var name and type info note: unknown reason for now, but this
            # pass and add_di_scope has to be run separately, otherwise if we
            # put them into previous pipline, it trigger a segmentfault without
            # any error message; could be due to a bug in mlir or pybind11
            pm = ir.pass_manager(mod.context)
            pm.enable_debug()
            passes.llvmir.add_di_local_variable(pm)
            pm.run(mod, 'make_llir.dump_ir_extract_di_local_variables')

        # LLVM-IR (MLIR) -> LLVM-IR (LLVM)
        llvm.init_targets()
        context = llvm.context()
        if knobs.compilation.enable_asan:
            raise RuntimeError(
                "Address Sanitizer Error: Address sanitizer is currently only supported on the AMD backend")
        llvm_mod = llvm.to_module(mod, context)
        proc = sm_arch_from_capability(capability)
        features = get_features(options, self.target.arch)
        triple = 'nvptx64-nvidia-cuda'
        nvidia.set_short_ptr()
        llvm.attach_datalayout(llvm_mod, triple, proc, features)
        if options.enable_reflect_ftz:
            nvidia.set_nvvm_reflect_ftz(llvm_mod)

        if options.extern_libs and nvidia.has_extern_deps(llvm_mod):
            paths = [path for (name, path) in options.extern_libs]
            llvm.link_extern_libs(llvm_mod, paths)

        llvm.optimize_module(llvm_mod, llvm.OPTIMIZE_O3)

        # Get some metadata
        # warp-specialization mutates num_warps
        total_num_warps = src.get_int_attr("ttg.total-num-warps")
        if total_num_warps is not None:
            metadata["num_warps"] = total_num_warps
        metadata["shared"] = src.get_int_attr("ttg.shared")
        metadata["tmem_size"] = src.get_int_attr("ttg.tensor_memory_size")
        metadata["global_scratch_size"] = src.get_int_attr("ttg.global_scratch_memory_size")
        metadata["global_scratch_align"] = src.get_int_attr("ttg.global_scratch_memory_alignment")
        metadata["profile_scratch_size"] = src.get_int_attr("ttg.profile_scratch_memory_size") or 0
        metadata["profile_scratch_align"] = src.get_int_attr("ttg.profile_scratch_memory_alignment") or 1
        ret = str(llvm_mod)
        # FlagPrism: insert probes into the optimized LLVM IR before generating PTX.
        if _flagprism.is_recording_hook(CUDABackend.instrumentation):
            ret = _flagprism.transform_optimized_llvm(CUDABackend.instrumentation, ret, metadata)
        del llvm_mod
        del context
        return ret

    def make_ptx(self, src, metadata, opt, capability):
        ptx_version = get_ptx_version_from_options(opt, self.target.arch)

        triple = 'nvptx64-nvidia-cuda'
        proc = sm_arch_from_capability(capability)
        features = get_features(opt, self.target.arch)
        flags = ["nvptx-mad-wide-opt"]
        ret = llvm.translate_to_asm(src, triple, proc, features, flags, opt.enable_fp_fusion, False)
        # Find kernel names (there should only be one)
        names = re.findall(r".visible .entry ([a-zA-Z_][a-zA-Z0-9_]*)", ret)
        assert len(names) == 1
        metadata["name"] = names[0]
        # post-process
        ptx_version = f'{ptx_version//10}.{ptx_version%10}'
        ret = re.sub(r'\.version \d+\.\d+', f'.version {ptx_version}', ret, flags=re.MULTILINE)
        ret = re.sub(r'\.target sm_\d+', f'.target sm_{capability}', ret, flags=re.MULTILINE)
        if not knobs.compilation.dump_ir_extract_di_local_variables:
            # Remove the debug flag that prevents ptxas from optimizing the code
            # Note: if this flag is removed, the source var name and type info will be lost when ptx was compiled into cubin
            #           and we may not be able to see them in cuda-gdb
            ret = re.sub(r",\s*debug|debug,\s*", "", ret)
        if knobs.nvidia.dump_nvptx:
            print("// -----// NVPTX Dump //----- //")
            print(ret)
        return ret

    def make_cubin(self, src, metadata, opt, capability):
        ptxas = get_ptxas(self.target.arch).path
        with tempfile.NamedTemporaryFile(delete=False, mode='w', suffix='.ptx') as fsrc, \
            tempfile.NamedTemporaryFile(delete=False, mode='r', suffix='.log') as flog:
            fsrc.write(src)
            fsrc.flush()
            fbin = fsrc.name + '.o'

            debug_info = []
            if knobs.compilation.disable_line_info:
                # This option is ignored if used without -lineinfo
                debug_info += ["-lineinfo", "-suppress-debug-info"]
            elif knobs.nvidia.disable_ptxas_opt:
                # Synthesize complete debug info
                debug_info += ["-g"]
            else:
                # Only emit line info
                debug_info += ["-lineinfo"]

            fmad = [] if opt.enable_fp_fusion else ["--fmad=false"]
            arch = sm_arch_from_capability(capability)

            # Disable ptxas optimizations if requested
            disable_opt = ['--opt-level', '0'] if knobs.nvidia.disable_ptxas_opt else []

            # Accept more ptxas options if provided
            ptx_extra_options = opt.ptx_options.split(" ") if opt.ptx_options else []

            ptxas_cmd = [
                ptxas, *debug_info, *fmad, '-v', *disable_opt, *ptx_extra_options, f'--gpu-name={arch}', fsrc.name,
                '-o', fbin
            ]
            try:
                subprocess.run(ptxas_cmd, check=True, close_fds=False, stderr=flog)
                if hasattr(tle, "passes"):
                    from triton.experimental.tle.compiler_resources import parse_ptxas_resource_usage
                    with open(flog.name) as resource_log:
                        metadata.update(parse_ptxas_resource_usage(resource_log.read()))
                if knobs.nvidia.dump_ptxas_log:
                    with open(flog.name) as log_file:
                        print(log_file.read())

                if os.path.exists(fsrc.name):
                    os.remove(fsrc.name)
                if os.path.exists(flog.name):
                    os.remove(flog.name)
            except subprocess.CalledProcessError as e:
                with open(flog.name) as log_file:
                    log = log_file.read()
                if os.path.exists(flog.name):
                    os.remove(flog.name)

                if e.returncode == 255:
                    error = 'Internal Triton PTX codegen error'
                elif e.returncode == 128 + signal.SIGSEGV:
                    error = '`ptxas` raised SIGSEGV'
                else:
                    error = f'`ptxas` failed with error code {e.returncode}'

                error = (f"{error}\n"
                         f"`ptxas` stderr:\n{log}\n"
                         f'Repro command: {" ".join(ptxas_cmd)}\n')

                print(f"""

================================================================
{error}

{src}
================================================================
please share the reproducer above with Triton project.
""")
                raise PTXASError(error)

            with open(fbin, 'rb') as f:
                cubin = f.read()
            if os.path.exists(fbin):
                os.remove(fbin)
        return cubin

    # begin flagtree pipeline enhance
    @staticmethod
    def _ptxas_spill_bytes(metadata):
        """The spill traffic ptxas -v reports: store and load bytes together.

        parse_ptxas_resource_usage (make_cubin) records both. A spilled value
        is stored once and may be reloaded at several uses, so the loads are
        the part a loop pays for on every iteration; the sum is what the wgmma
        carry guard compares.
        """
        return metadata.get("ptxas_spill_store_bytes", 0) + metadata.get("ptxas_spill_load_bytes", 0)

    def _make_cubin_with_carry_guard(self, src, metadata, options, capability, source_ir):
        """Assemble, and revert the wgmma carry when it adds spills.

        Keeping the accumulator in flight across the iterations can raise the
        register pressure of large tiles; ptxas then spills and the kernel gets
        slower. When the carry was applied and ptxas reports spills (store and
        load bytes, _ptxas_spill_bytes), the kernel is lowered once more
        without the carry; if that spills less, that lowering replaces this
        one (ReplaceLowering), so the kernel is lowered twice in that case and
        never a third time.
        """
        cubin = self.make_cubin(src, metadata, options, self.target.arch)
        spills = self._ptxas_spill_bytes(metadata)
        if not metadata.get("pipeline_wgmma_carry_applied") or spills == 0 or "ttir" not in source_ir:
            return cubin
        # An overridden IR does not come from the TTIR the probe would lower, and
        # a location snapshot needs the stage outputs as modules.
        if options.ir_override or knobs.compilation.override or knobs.compilation.use_ir_loc:
            return cubin
        probe_options = dataclasses.replace(options, pipeline_wgmma_carry=False)
        context = ir.context()
        ir.load_dialects(context)
        self.load_dialects(context)
        if "metadata_before_ttgir" in source_ir:
            # FlagPrism: start the retry with fresh metadata so it generates its own probe locations.
            _flagprism.load_dialects(context)
            probe_metadata = deepcopy(source_ir["metadata_before_ttgir"])
            probe_metadata["pipeline_wgmma_carry"] = probe_options.pipeline_wgmma_carry
        else:
            probe_metadata = dict(metadata)

        def parse_module(text, suffix):
            with tempfile.NamedTemporaryFile(mode="w", suffix=suffix, delete=False) as f:
                f.write(text)
                path = f.name
            try:
                mod = ir.parse_mlir_module(path, context)
                mod.context = context
                return mod
            finally:
                os.remove(path)

        mod = self.make_ttgir(parse_module(source_ir["ttir"], ".ttir"), probe_metadata, probe_options, capability)
        ttgir = str(mod)
        llir = self.make_llir(mod, probe_metadata, probe_options, capability)
        ptx = self.make_ptx(llir, probe_metadata, probe_options, self.target.arch)
        probe_cubin = self.make_cubin(ptx, probe_metadata, probe_options, self.target.arch)
        probe_spills = self._ptxas_spill_bytes(probe_metadata)
        if probe_spills < spills:
            products = {"ttgir": parse_module(ttgir, ".ttgir"), "llir": llir, "ptx": ptx, "cubin": probe_cubin}
            if "metadata_before_ttgir" in source_ir:
                # FlagPrism: the compiler merges retry metadata. Drop fields from the
                # discarded compilation so its probe locations do not survive the merge.
                for key in metadata.keys() - probe_metadata.keys():
                    del metadata[key]
            else:
                probe_metadata.update(probe_options.__dict__)
            raise ReplaceLowering(products, probe_metadata,
                                  f"wgmma carry spills {spills} bytes (stores and loads), {probe_spills} without it")
        return cubin

    # end flagtree pipeline enhance

    def add_stages(self, stages, options, language):
        capability = self._parse_arch(options.arch)
        if language == Language.TRITON:
            stages["ttir"] = lambda src, metadata: self.make_ttir(src, metadata, options, capability)
            stages["ttgir"] = lambda src, metadata: self.make_ttgir(src, metadata, options, capability)
        elif language == Language.GLUON:
            stages["ttgir"] = lambda src, metadata: self.gluon_to_ttgir(src, metadata, options, capability)
        stages["llir"] = lambda src, metadata: self.make_llir(src, metadata, options, capability)
        stages["ptx"] = lambda src, metadata: self.make_ptx(src, metadata, options, self.target.arch)
        stages["cubin"] = lambda src, metadata: self.make_cubin(src, metadata, options, self.target.arch)
        # begin flagtree pipeline enhance: keep the TTIR text so that the wgmma
        # carry guard can lower the kernel once more without the carry
        source_ir = {}
        if language == Language.TRITON:
            make_ttgir = stages["ttgir"]

            def make_ttgir_keeping_ttir(src, metadata):
                if knobs.nvidia.pipeline_enhance and options.pipeline_wgmma_carry:
                    source_ir["ttir"] = str(src)
                    # FlagPrism: save the inputs before the first compilation adds its probe locations.
                    if _flagprism.is_recording_hook(CUDABackend.instrumentation):
                        source_ir["metadata_before_ttgir"] = deepcopy(metadata)
                return make_ttgir(src, metadata)

            stages["ttgir"] = make_ttgir_keeping_ttir
        stages["cubin"] = lambda src, metadata: self._make_cubin_with_carry_guard(src, metadata, options, capability,
                                                                                  source_ir)
        # end flagtree pipeline enhance
        if knobs.runtime.add_stages_inspection_hook is not None:
            knobs.runtime.add_stages_inspection_hook(self, stages, options, language, capability)

    @functools.lru_cache()
    def hash(self):
        version = get_ptxas_version(self.target.arch)
        return f'{version}-{self.target.arch}'
