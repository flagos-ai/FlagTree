from triton.backends.compiler import BaseBackend, DotCap, DotSupport, GPUTarget, Language
from triton._C.libtriton import ir, passes, llvm, metax
try:
    from triton._C.libtriton import tle
    from triton._common_ir import ENABLED as COMMON_IR_ENABLED
except ImportError:
    tle = None
    COMMON_IR_ENABLED = False
try:
    from triton._C.libtriton import distributed
    enable_dist = True
except ImportError:
    enable_dist = False
try:
    from triton._C.libtriton import mctle
    enable_mctle = True
except ImportError:
    enable_mctle = False
from triton import knobs

from dataclasses import dataclass, field
import functools
from typing import Any, Dict, Tuple, Optional
from types import ModuleType
import hashlib
import inspect
import re
import tempfile
import signal
import os
import subprocess
from pathlib import Path

_FP8_DTYPES = ("fp8e4nv", "fp8e5")
_MOVEMENT_DTYPES = _FP8_DTYPES + ("int8", "uint8", "int16", "uint16", "int32", "uint32", "int64", "uint64", "fp16",
                                  "bf16", "fp32", "fp64")
_FP8_DOT_MIN_SIZE = (16, 16, 32)
_INT8_DOT_MIN_SIZE = (1, 1, 32)
_DEFAULT_DOT_MIN_SIZE = (1, 1, 16)
_DOT_RESULT_DTYPES = {
    "int8": "int32",
    "fp16": "fp32",
    "bf16": "fp32",
    "fp32": "fp32",
    "fp64": "fp64",
}
_SCALED_DOT_FORMATS = ("e2m1", "e4m3", "e5m2", "bf16", "fp16")


def _make_resolve_dot(capability: int):
    resolve_fp8_dot = getattr(metax, "resolve_fp8_dot", None)

    def resolve_dot(a_dtype: str, b_dtype: str, acc_dtype: str, M: int, N: int, K: int) -> DotCap:
        is_fp8 = a_dtype in _FP8_DTYPES and b_dtype in _FP8_DTYPES
        if is_fp8:
            if acc_dtype != "fp32":
                return DotCap(DotSupport.UNSUPPORTED, f"MetaX FP8 dot requires out_dtype=float32, got {acc_dtype}")
            min_m, min_n, min_k = _FP8_DOT_MIN_SIZE
        elif a_dtype == b_dtype and acc_dtype == _DOT_RESULT_DTYPES.get(a_dtype):
            min_m, min_n, min_k = _INT8_DOT_MIN_SIZE if a_dtype == "int8" else _DEFAULT_DOT_MIN_SIZE
        else:
            return DotCap(
                DotSupport.UNSUPPORTED,
                f"tl.dot: {a_dtype} x {b_dtype} -> {acc_dtype} is not supported on MetaX target {capability}")
        if M < min_m or N < min_n or K < min_k:
            return DotCap(
                DotSupport.UNSUPPORTED, f"Input shapes should have M >= {min_m}, N >= {min_n} and K >= {min_k}; "
                f"got M={M}, N={N}, K={K}")
        if is_fp8:
            same_format = a_dtype == b_dtype
            # Legacy prebuilt plugins do not export the query.
            is_supported, is_native = (resolve_fp8_dot(capability, same_format) if resolve_fp8_dot is not None else
                                       (80 <= capability < 90, 86 <= capability < 90 and same_format))
            if not is_supported:
                return DotCap(DotSupport.UNSUPPORTED, f"MetaX FP8 dot on target {capability} has no supported MMA path")
            if not is_native:
                return DotCap(
                    DotSupport.NON_NATIVE,
                    f"tl.dot: {a_dtype} x {b_dtype} on MetaX target {capability} uses FP8 decoding to FP16 "
                    "followed by FP16 MMA with FP32 accumulation (native=false)")
        return DotCap(DotSupport.NATIVE)

    return resolve_dot


def _resolve_dot_scaled(lhs_format: str, rhs_format: str) -> DotCap:
    if ("e2m1" not in (lhs_format, rhs_format) or lhs_format not in _SCALED_DOT_FORMATS
            or rhs_format not in _SCALED_DOT_FORMATS):
        return DotCap(
            DotSupport.UNSUPPORTED,
            f"tl.dot_scaled: {lhs_format} x {rhs_format} is not supported on MetaX; at least one operand must be e2m1")
    return DotCap(
        DotSupport.NON_NATIVE, f"tl.dot_scaled: {lhs_format} x {rhs_format} on MetaX uses software decoding/scaling "
        "followed by BF16/FP16 MMA with FP32 accumulation (native=false)")


def min_dot_size(target: GPUTarget):

    def check_dot_compatibility(lhs_type, rhs_type) -> Tuple[int, int, int]:  # [m, n, k]
        lhs_bitwidth = lhs_type.scalar.primitive_bitwidth
        rhs_bitwidth = rhs_type.scalar.primitive_bitwidth
        assert lhs_bitwidth == rhs_bitwidth, "lhs and rhs bitwidth must be the same"
        if lhs_type.scalar.is_fp8():
            if len(lhs_type.shape) != 2:
                raise ValueError("MetaX FP8 dot requires 2D inputs")
            return _FP8_DOT_MIN_SIZE
        # INT8 dot pads small M/N to the minimum MMA output tile.
        if lhs_bitwidth == 8:
            if len(lhs_type.shape) != 2:
                raise ValueError("MetaX INT8 dot requires 2D inputs")
            return _INT8_DOT_MIN_SIZE
        return _DEFAULT_DOT_MIN_SIZE

    return check_dot_compatibility


@functools.lru_cache()
def _path_to_binary(binary: str):
    paths = [
        os.environ.get(f"TRITON_{binary.upper()}_PATH", ""),
        os.path.join(os.path.dirname(__file__), "bin", binary),
    ]

    for bin in paths:
        if os.path.exists(bin) and os.path.isfile(bin):
            result = subprocess.check_output([bin, "--version"], stderr=subprocess.STDOUT)
            if result is not None:
                version = re.search(r".*release (\d+\.\d+).*", result.decode("utf-8"), flags=re.MULTILINE)
                if version is not None:
                    return bin, version.group(1)
    raise RuntimeError(f"Cannot find {binary}")


@functools.lru_cache()
def get_ptxas_version():
    version = subprocess.check_output([_path_to_binary("ptxas")[0], "--version"]).decode("utf-8")
    return version


@functools.lru_cache(None)
def file_hash(path):
    with open(path, "rb") as f:
        return hashlib.sha256(f.read()).hexdigest()


def maca_get_kernel_name(src: str) -> str:
    '''
    Get kernel name from llvm ir.
    This Kernel name is required when launching the kernel.
    '''
    assert src
    import re
    for line in src.split('\n'):
        line = line.strip()
        if line.startswith('define metaxgpu_kernel void @'):
            return re.match(r"define metaxgpu_kernel void @(.+?)\(", line).groups()[0]


def parse_option(string):
    return [item for item in string.split(';') if item]


def get_lld_version():
    maca_path = os.environ.get('MACA_PATH')
    assert maca_path, "Not found MACA_PATH"
    lld_path = maca_path + "/mxgpu_llvm/bin/ld.lld"
    try:
        result = subprocess.run([lld_path, '--version'], capture_output=True, text=True, timeout=10)
        version_output = result.stdout

        version_match = re.search(r'LLD\s+(\d+)\.\d+\.\d+', version_output)
        if not version_match:
            version_match = re.search(r'lld\s+(\d+)\.\d+\.\d+', version_output, re.IGNORECASE)

        if version_match:
            major_version = int(version_match.group(1))
            return major_version
        else:
            return 0

    except FileNotFoundError:
        return 0
    except subprocess.TimeoutExpired:
        return 0
    except Exception:
        return 0


@dataclass(frozen=True)
class MACAOptions:
    num_warps: int = 4
    num_ctas: int = 1
    num_stages: int = 3
    warp_size: int = 64
    # maxnreg corresponds to the ptx parameter .maxnreg, which controls the
    # maximum number of 32-bit registers used by one thread.
    maxnreg: Optional[int] = None
    cluster_dims: tuple = (1, 1, 1)
    ptx_version: int = None
    ir_override: Optional[str] = None  # filename of a user-defined IR (*.{ttir|ttgir|llir|ptx})
    enable_fp_fusion: bool = True
    supported_fp8_dtypes: Tuple[str] = ("fp8e5", "fp8e4b15", "fp8e4nv")
    supported_fp8_cast_dtypes: Tuple[str] = _FP8_DTYPES
    # The FP8 software casts are lowered from tt.fp_to_fp by the plugin.
    custom_cast_fp8_dtypes: Tuple[str] = ()
    async_copy_dtypes: Tuple[str] = _MOVEMENT_DTYPES
    # Tensor descriptors are lowered to synchronous pointer accesses.
    descriptor_dtypes: Tuple[str] = _MOVEMENT_DTYPES
    deprecated_fp8_dot_operand_dtypes: Tuple[str] = ()
    default_dot_input_precision: str = "tf32"
    allowed_dot_input_precisions: Tuple[str] = ("tf32", "tf32x3", "ieee", 'bf16x3', 'bf16x6')
    launch_cooperative_grid: bool = False
    max_num_imprecise_acc_default: bool = None
    extern_libs: dict = None
    debug: bool = False
    backend_name: str = 'maca'
    sanitize_overflow: bool = True
    arch: str = None
    instrumentation_mode: str = ""
    # MACA: new args
    # pipeline="flagtree" selects the FlagTree TTGIR pipeliner; other values
    # keep the MACA pipelines ("basic" by default).
    pipeline: str = "basic"
    scenario: str = ""
    pipeline_load_num: int = -1
    inner_stages: Tuple[int, int] = field(default_factory=lambda: (0, 0))
    # flagtree load pipeline: per-kernel switches of the two pipelining
    # options, settable from a launch keyword or a triton.Config like
    # num_stages. They act on the FlagTree pipeline (pipeline="flagtree").
    # Same fields and defaults as the NVIDIA (CUDAOptions) and PPU
    # (HGGCOptions) backends, so operator-side rules that key off them keep
    # working across backends.
    pipeline_index_prefetch: bool = True
    pipeline_merge_loads: str = "all"

    def __post_init__(self):
        if self.pipeline_merge_loads not in ("off", "all", "any"):
            raise ValueError(f"pipeline_merge_loads must be 'off', 'all' or 'any', "
                             f"got {self.pipeline_merge_loads!r}")
        default_libdir = os.getenv("MACA_PATH") + '/lib'
        ext_default_libdir = Path(__file__).parent / 'lib'
        extern_libs = {} if self.extern_libs is None else dict(self.extern_libs)
        if not extern_libs.get('libdevice', None):
            # ext_maca_mathlib.bc
            env_ext_libdevice_path = os.getenv("TRITON_EXT_LIBDEVICE_PATH", None)
            ext_libdevice_path = env_ext_libdevice_path if env_ext_libdevice_path is not None else str(
                ext_default_libdir) + '/ext_maca_mathlib.bc'
            assert os.path.exists(ext_libdevice_path), "ext_maca_mathlib.bc do not exit, please check!"
            extern_libs['ext_libdevice'] = ext_libdevice_path
            # maca_kernellib.bc
            env_kernel_libdevice_path = os.getenv("TRITON_KERNEL_LIBDEVICE_PATH", None)
            kernel_libdevice_path = env_kernel_libdevice_path if env_kernel_libdevice_path is not None else default_libdir + '/maca_kernellib.bc'
            extern_libs['kernel_libdevice'] = kernel_libdevice_path
            # maca_mathlib.bc
            env_libdevice_path = os.getenv("TRITON_LIBDEVICE_PATH", None)
            libdevice_path = env_libdevice_path if env_libdevice_path is not None else default_libdir + '/maca_mathlib.bc'
            extern_libs['libdevice'] = libdevice_path
        object.__setattr__(self, 'extern_libs', tuple(extern_libs.items()))
        assert self.num_warps > 0 and (self.num_warps & (self.num_warps - 1)) == 0, \
               "num_warps must be a power of 2"

    def hash(self):
        hash_dict = dict(self.__dict__)
        key = "_".join([f"{name}-{val}" for name, val in sorted(hash_dict.items())])
        return hashlib.sha256(key.encode("utf-8")).hexdigest()


class MACABackend(BaseBackend):

    @staticmethod
    def supports_target(target: GPUTarget):
        return target.backend == 'maca'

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
        self.capability = target.arch
        assert isinstance(self.capability, int)
        self.binary_ext = "mcfatbin"

    def parse_options(self, opts) -> Any:
        args = {'arch': knobs.runtime.override_arch or f"sm{self.target.arch}"}
        args.update({k: opts[k] for k in MACAOptions.__dataclass_fields__.keys() if k in opts})
        args["max_num_imprecise_acc_default"] = 2**30 if self.capability == 90 else 0
        return MACAOptions(**args)

    def pack_metadata(self, metadata):
        return (
            metadata.num_warps,
            metadata.num_ctas,
            metadata.shared,
            metadata.cluster_dims[0],
            metadata.cluster_dims[1],
            metadata.cluster_dims[2],
        )

    def get_codegen_implementation(self, options):
        codegen_fns = {"min_dot_size": min_dot_size(self.target)}
        if knobs.language.low_precision_float:
            codegen_fns["resolve_dot"] = _make_resolve_dot(self._parse_arch(options.arch))
            codegen_fns["resolve_dot_scaled"] = _resolve_dot_scaled
        return codegen_fns

    def get_module_map(self) -> Dict[str, ModuleType]:
        from triton.language.extra.cuda import libdevice
        return {"triton.language.extra.libdevice": libdevice}

    def load_dialects(self, ctx):
        metax.load_dialects(ctx)
        if COMMON_IR_ENABLED and tle is not None:
            tle.load_dialects(ctx)
            tle.load_tile_dialects(ctx)
        if enable_mctle:
            mctle.load_dialects(ctx)
        if enable_dist:
            distributed.ir.load_dialects(ctx)

    @staticmethod
    def make_ttir(mod, metadata, opt):
        pm = ir.pass_manager(mod.context)
        pm.enable_debug()
        passes.common.add_inliner(pm)
        if COMMON_IR_ENABLED and tle is not None:
            tle.passes.commonir.add_to_ttgir(pm, False)  # CommonIR(tile.*) -> ttg.local_*
        passes.ttir.add_rewrite_tensor_pointer(pm)
        passes.ttir.add_rewrite_tensor_descriptor_to_pointer(pm)
        passes.common.add_canonicalizer(pm)
        passes.ttir.add_combine(pm)
        passes.common.add_canonicalizer(pm)
        passes.ttir.add_reorder_broadcast(pm)
        passes.common.add_cse(pm)
        passes.common.add_licm(pm)
        passes.common.add_symbol_dce(pm)
        passes.ttir.add_loop_vectorize(pm)
        passes.ttir.add_loop_unroll(pm)
        pm.run(mod, 'make_ttir')
        return mod

    @staticmethod
    def make_ttgir(mod, metadata, opt, capability):
        # flagtree keep smem read order
        keep_smem_read_order = knobs.compilation.keep_smem_read_order

        assert opt.pipeline_load_num >= -1, "invalid pipeline_load_num value!"
        scenarios = parse_option(opt.scenario)
        disable_prefetch = "unprefetch" in scenarios
        fullstage = "fullstage" in scenarios
        store_coalesce = "storeCoalesce" in scenarios
        reduce_smem_usage = "reduceSmemUsage" in scenarios
        inner_stages = opt.inner_stages
        if len(inner_stages) != 2:
            assert False, "len(inner_stages) must be equal to 2, please check config."
        use_flagtree_pipeline = opt.pipeline == "flagtree"
        use_opt_maca_mma = opt.pipeline not in ("", "flagtree") and not os.getenv("TRITON_DISABLE_MACA_OPT_MMA")
        # TTIR -> TTGIR
        pm = ir.pass_manager(mod.context)
        dump_enabled = pm.enable_debug()
        emuTF32 = False

        if enable_dist:
            distributed.passes.ttir.add_convert_to_ttgpuir_ext(pm, f"cuda:{capability}", opt.num_warps, 64,
                                                               opt.num_ctas)
        passes.ttir.add_convert_to_ttgpuir(pm, f"cuda:{capability}", opt.num_warps, 64, opt.num_ctas)
        # optimize TTGIR
        passes.ttgpuir.add_coalesce(pm)
        if COMMON_IR_ENABLED:
            passes.commonir.add_optimize_shared_layouts(pm)
            passes.commonir.add_coalesce_async_copy(pm)
        passes.ttgpuir.add_f32_dot_tc(pm, emuTF32)
        passes.ttgpuir.add_remove_layout_conversions(pm)
        passes.ttgpuir.add_optimize_thread_locality(pm)
        has_layout_hints = COMMON_IR_ENABLED and passes.commonir.has_layout_hints(mod)
        if enable_mctle:
            mctle.passes.add_reject_dot_op(pm)
            mctle.passes.add_early_assign_memory_space(pm)
            # The prebuilt MCTLE selector does not preserve explicit layouts.
            if not has_layout_hints:
                mctle.passes.add_select_encodings(pm)
            mctle.passes.add_insert_local_pointer_barriers(pm)
            mctle.passes.add_optimize_local_pointer_loads(pm)
            mctle.passes.add_optimize_local_pointer_stores(pm)
        if opt.pipeline == "cpasync" or opt.pipeline == "cpasync-mixed":
            disable_prefetch = True
            metax.passes.ttgpuir.add_tritonmetaxgpu_change_layout_for_int8_pass(pm, opt.num_stages, opt.pipeline)
        metax.passes.ttgpuir.add_accelerate_matmul(pm, opt.num_stages, disable_prefetch, store_coalesce, capability)
        passes.ttgpuir.add_remove_layout_conversions(pm)
        if not os.getenv("TRITON_DISABLE_CONSTANCY_LOAD_LAYOUT_OPT"):
            metax.passes.ttgpuir.add_tritonmetaxgpu_change_layout_for_constancy_load_layout(pm)
            passes.ttgpuir.add_remove_layout_conversions(pm)
        if store_coalesce:
            metax.passes.ttgpuir.add_tritonmetaxgpu_change_layout_from_repn_to_elemn_pass(pm)
            metax.passes.ttgpuir.add_tritonmetaxgpu_optimize_cstore_pass(pm, opt.num_stages)
            passes.ttgpuir.add_remove_layout_conversions(pm)
        passes.ttgpuir.add_optimize_dot_operands(pm, capability >= 80)
        passes.common.add_cse(pm)
        passes.ttgpuir.add_fuse_nested_loops(pm)
        passes.common.add_canonicalizer(pm)
        passes.ttir.add_triton_licm(pm)
        passes.common.add_canonicalizer(pm)
        if capability // 10 >= 8:
            passes.ttgpuir.add_combine_tensor_select_and_if(pm)
            if use_flagtree_pipeline:
                # flagtree pipeline enhance
                MACABackend._add_assign_latencies(pm, opt)
                passes.ttgpuir.add_schedule_loops(pm)
                passes.ttgpuir.add_pipeline(pm, opt.num_stages, dump_enabled, register_prefetch=True)
            elif use_opt_maca_mma:
                if opt.pipeline == "basic":
                    metax.passes.ttgpuir.add_pipeline_maca(pm, opt.num_stages, opt.pipeline_load_num, fullstage, False)
                else:
                    mixed = True if 'mixed' in opt.pipeline else False
                    metax.passes.ttgpuir.add_tritonmetaxgpu_addptr_opt_pass(pm, opt.num_stages, fullstage, mixed)
                    passes.ttgpuir.add_remove_layout_conversions(pm)
                    metax.passes.ttgpuir.add_pipeline_async_tn(pm, opt.num_stages, inner_stages[0], inner_stages[1])
                    metax.passes.ttgpuir.add_pipeline_async_tt(pm, opt.num_stages)
                    metax.passes.ttgpuir.add_pipeline_async_base(pm, opt.num_stages, fullstage, mixed)
            else:
                passes.ttgpuir.add_pipeline(pm, opt.num_stages, dump_enabled)
        passes.ttgpuir.add_prefetch(pm)
        passes.ttgpuir.add_optimize_dot_operands(pm, capability >= 80)
        passes.ttgpuir.add_remove_layout_conversions(pm)
        metax.passes.ttgpuir.add_tritonmetaxgpu_optimize_smem_usage(pm, reduce_smem_usage)
        passes.ttgpuir.add_reduce_data_duplication(pm)
        # flagtree keep smem read order: the option has its own binding, which exists only in a build that
        # defines __FLAGTREE_KEEP_SMEM_READ_ORDER__; any other build runs the original pass
        if keep_smem_read_order and hasattr(passes.ttgpuir, "add_reorder_instructions_keep_smem_read_order"):
            passes.ttgpuir.add_reorder_instructions_keep_smem_read_order(pm)
        else:
            passes.ttgpuir.add_reorder_instructions(pm)
        passes.common.add_cse(pm)
        passes.common.add_symbol_dce(pm)
        passes.common.add_canonicalizer(pm)
        if COMMON_IR_ENABLED:
            passes.commonir.add_lower_async_groups(pm)
            passes.commonir.add_clear_layout_hints(pm)
        pm.run(mod, 'make_ttgir')
        return mod

    # begin flagtree pipeline enhance
    @staticmethod
    def _add_assign_latencies(pm, opt):
        """assign_latencies, then the merge of the duplicate loads, with the FlagTree switches.

        FLAGTREE_PIPELINE_ENHANCE=0 keeps the upstream index-prefetch rule and
        skips the load merge whatever a kernel passes; the register prefetch
        of pipeline="flagtree" is not affected. The knob does not reach the
        operator side: the fields stay on MACAOptions, so a launch rule that
        keys off them keeps applying. The two fields keep the defaults of the
        NVIDIA and PPU backends, so the index prefetch stays the upstream one
        unless a kernel asks for False, while the merge runs by default.

        A build without __FLAGTREE_PIPELINE_ENHANCE__ only has the upstream
        passes, so the merge is skipped and the per-kernel fields have no
        effect there. add_pipeline() needs no such branch: it takes the same
        arguments with and without the macro.
        """
        if not hasattr(passes.ttgpuir, "add_merge_duplicate_loads"):
            passes.ttgpuir.add_assign_latencies(pm, opt.num_stages)
            return
        enhance = knobs.metax.pipeline_enhance
        passes.ttgpuir.add_assign_latencies(pm, opt.num_stages, (not enhance) or opt.pipeline_index_prefetch)
        if enhance and opt.pipeline_merge_loads != "off":
            passes.ttgpuir.add_merge_duplicate_loads(pm, opt.pipeline_merge_loads)

    # end flagtree pipeline enhance

    def gluon_to_ttgir(self, src, metadata, options, capability):
        mod = src
        pm = ir.pass_manager(mod.context)
        pm.enable_debug()

        passes.gluon.add_inliner(pm)
        passes.gluon.add_resolve_auto_encodings(pm)
        passes.common.add_sccp(pm)
        passes.ttir.add_loop_aware_cse(pm)
        passes.gluon.add_canonicalizer(pm)
        passes.ttgpuir.add_combine_tensor_select_and_if(pm)

        pm.run(mod, 'gluon_to_ttgir')
        metadata["tensordesc_meta"] = mod.get_tensordesc_metadata()
        return mod

    @staticmethod
    def make_mlir(src, metadata, options, capability):
        # warp-specialization mutates num_warps
        num_warp_groups = src.get_int_attr("triton_gpu.num-warp-groups-per-cta")
        if num_warp_groups is not None:
            metadata["num_warps"] *= num_warp_groups
        mod = src

        # TritonGPU -> LLVM-IR (MLIR)
        pm = ir.pass_manager(mod.context)
        pm.enable_debug()
        # metax.passes.ttgpuir.add_decompose_unsupported_conversions(pm)
        passes.ttgpuir.add_combine_tensor_select_and_if(pm)
        passes.convert.add_scf_to_cf(pm)
        passes.convert.add_index_to_llvmir(pm)
        passes.ttgpuir.add_allocate_shared_memory(pm)
        passes.ttgpuir.add_allocate_global_scratch_memory(pm)
        metax.passes.ttgpuir.add_to_llvmir(pm, capability)
        if enable_dist:
            distributed.passes.ttgpuir.metax.add_distributed_to_llvm(pm, capability)
            metax.passes.ttgpuir.add_builtin_func_to_llvmir(pm)
        passes.convert.add_arith_to_llvmir(pm)
        passes.common.add_canonicalizer(pm)
        passes.common.add_cse(pm)
        passes.common.add_symbol_dce(pm)
        if os.environ.get("TRITON_DISABLE_LINE_INFO", "0") == "0":
            passes.llvmir.add_di_scope(pm)
        pm.run(mod, "make_mlir")

        # Get some metadata
        metadata["shared"] = src.get_int_attr("ttg.shared")
        metadata["global_scratch_size"] = src.get_int_attr("ttg.global_scratch_memory_size")
        metadata["global_scratch_align"] = src.get_int_attr("ttg.global_scratch_memory_alignment")
        metadata["profile_scratch_size"] = src.get_int_attr("ttg.profile_scratch_memory_size") or 0
        metadata["profile_scratch_align"] = src.get_int_attr("ttg.profile_scratch_memory_alignment") or 1

        ret = str(mod)
        return ret

    @staticmethod
    def make_llir(src, metadata, options, capability):
        mlir_opt_path = knobs.metax.mlir_opt_path
        opted_mlir = metax.mlir_opt(src, mlir_opt_path)
        mlir_translate_path = knobs.metax.mlir_translate_path
        llir = metax.translate_mlir_to_llir(opted_mlir, mlir_translate_path)
        if options.extern_libs:
            paths = [path for (name, path) in options.extern_libs]
            maca_path = os.environ.get('MACA_PATH')
            assert maca_path, "Not found MACA_PATH"
            llir = metax.link_extern_libs(llir, paths, maca_path)
        metadata["name"] = maca_get_kernel_name(llir)
        return llir

    @staticmethod
    def make_mcfatbin(src, metadata, opt, capability):
        mxcc_arch = knobs.metax.mxcc_path
        scenarios = parse_option(opt.scenario)
        opt_mxcc = os.environ.get("TRITON_COMPILER_OPT_PATH")
        mxcc_arch = os.environ.get('MACA_PATH') + "/mxgpu_llvm/bin/mxcc"
        if opt_mxcc:
            mxcc_arch = opt_mxcc + "/mxgpu_llvm/bin/mxcc"
        if mxcc_arch is None:
            raise RuntimeError('mxcc_arch is None (not specified)')
        compile_options = ""
        if (opt.pipeline == "basic" or opt.pipeline == "basic-prefetch") and "mla" not in scenarios:
            compile_options = " -mllvm -metaxgpu-sched-regpressure=false "
            if "fullstage" in scenarios:
                compile_options += " -mllvm -metaxgpu-vectorize-slp=true -mllvm -metaxgpu-igroup "
            else:
                compile_options += " -mllvm -metaxgpu-vectorize-slp=true -mllvm -metaxgpu-sched-mma-maxnum=3 "
            if "roll" not in scenarios:
                compile_options += " -mllvm -metaxgpu-mma-unroll-count=" + str(opt.num_stages) + " "
        elif (opt.pipeline == "cpasync" or opt.pipeline == "cpasync-mixed") and "mla" not in scenarios:
            compile_options = " -mllvm -metaxgpu-sched-regpressure=true "
            compile_options += " -mllvm -metaxgpu-sinkload=false -mllvm -metaxgpu-vectorize-slp=true -mllvm -metaxgpu-igroup -mllvm -metaxgpu-aggressive-4g-addr-opt=true \
                                -mllvm -metaxgpu-shl-add-combine=false -mllvm -misched-postra=true -mllvm -enable-post-misched=true "

            disable_int8_opt = ("disable_int8_opt" in scenarios) or (os.getenv("TRITON_DISABLE_MACA_COMPILER_INT8_OPT"))
            if not disable_int8_opt:
                compile_options += " -mllvm -metaxgpu-slp-vectorize-i8=true"

            if "unroll" in scenarios:
                if opt.pipeline == "cpasync-mixed":
                    compile_options += " -mllvm -metaxgpu-mma-unroll-count=" + str(opt.num_stages + 1) + " "
                else:
                    compile_options += " -mllvm -metaxgpu-mma-unroll-count=" + str(opt.num_stages) + " "
            if "outerStage2" in scenarios:
                compile_options += " -mllvm -metaxgpu-sched-select=metaxgpu-minreg "

        if "flashattn-fwd" in scenarios:
            compile_options = " -mllvm -metaxgpu-mma-sched=true -mllvm -metaxgpu-sched-select=metaxgpu-minreg -mllvm -map-use-pk-fma=1 "
        elif "flashattn-bwd" in scenarios:
            compile_options = " -mllvm -metaxgpu-sched-regpressure=true "
            compile_options += " -mllvm -metaxgpu-sinkload=false -mllvm -metaxgpu-vectorize-slp=true "
        if "mla" in scenarios:
            # maybe will change the compile options in mla later
            if opt.num_stages == 2:
                if opt.pipeline == "cpasync":
                    compile_options = " -mllvm -metaxgpu-sched-regpressure=true "
                    compile_options += " -mllvm -metaxgpu-sinkload=false -mllvm -metaxgpu-vectorize-slp=true -mllvm -metaxgpu-igroup -mllvm -metaxgpu-aggressive-4g-addr-opt=true \
                                        -mllvm -metaxgpu-shl-add-combine=false -mllvm -misched-postra=true -mllvm -enable-post-misched=true "

                    if "unroll" in scenarios:
                        compile_options += " -mllvm -metaxgpu-mma-unroll-count=" + str(opt.num_stages) + " "
                elif opt.pipeline == "basic" or opt.pipeline == "mixed":
                    compile_options = " -mllvm -metaxgpu-mma-sched=true -mllvm -map-use-pk-fma=1 -mllvm -metaxgpu-split-regalloc=true -mllvm -metaxgpu-aggressive-fold=true \
                                        -mllvm -metaxgpu-disable-licm=true "

                else:
                    assert False, "Please set pipeline for mla!"
            else:
                compile_options = " -mllvm -metaxgpu-mma-sched=true -mllvm -map-use-pk-fma=1 -mllvm -metaxgpu-split-regalloc=true -mllvm -metaxgpu-aggressive-fold=true "
        llvm_version = get_lld_version()
        if llvm_version == 19:
            compile_options += " -mllvm -metaxgpu-merge-copy-postra=false"
            compile_options += " -mllvm --vectorize-slp=false"
            if "disable-live-range-split" in scenarios:
                compile_options += " -mllvm -metaxgpu-live-range-split=false"
        if ("noaddropt" in scenarios) or (os.getenv("TRITON_DISABLE_MACA_COMPILER_4G_ADDR_OPT")):
            compile_options = compile_options.replace("-mllvm -metaxgpu-aggressive-4g-addr-opt=true ", "")
        return metax.translate_llvmir_to_mcfatbin(src, mxcc_arch, os.environ.get('MACA_PATH'), compile_options)

    def add_stages(self, stages, options, language):
        capability = self._parse_arch(options.arch)
        if language == Language.TRITON:
            stages["ttir"] = lambda src, metadata: self.make_ttir(src, metadata, options)
            stages["ttgir"] = lambda src, metadata: self.make_ttgir(src, metadata, options, capability)
        elif language == Language.GLUON:
            stages["ttgir"] = lambda src, metadata: self.gluon_to_ttgir(src, metadata, options, capability)
        stages["mlir"] = lambda src, metadata: self.make_mlir(src, metadata, options, capability)
        stages["llir"] = lambda src, metadata: self.make_llir(src, metadata, options, capability)
        stages["mcfatbin"] = lambda src, metadata: self.make_mcfatbin(src, metadata, options, capability)

    @functools.lru_cache()
    def hash(self):
        mxcc_arch = knobs.metax.mxcc_path
        if mxcc_arch is None:
            raise RuntimeError('mxcc_arch is None (not specified)')
        version = subprocess.check_output([mxcc_arch, "--version"]).decode("utf-8").split('\n', 1)[0]
        # Hash the actual bound overlays outside the standard package scan.
        from triton.language import core, standard
        from triton.language.semantic import TritonSemantic
        from triton.runtime.driver import DriverConfig
        provider_hashes = "-".join(
            file_hash(inspect.getfile(source)) for source in (core.dot, TritonSemantic.dot, standard, DriverConfig))
        return f'{version}-{self.capability}-{provider_hashes}'
