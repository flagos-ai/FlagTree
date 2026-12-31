from triton.backends.compiler import BaseBackend, DotCap, DotSupport, GPUTarget, Language
from triton._C.libtriton import ir, passes, llvm, hcu, distributed, tle
from triton._common_ir import ENABLED as COMMON_IR_ENABLED
from triton import knobs
from triton.runtime.errors import HSACOError
from triton.runtime._distributed import DistributedRtContext
from dataclasses import dataclass
from typing import Any, Dict, Optional, Tuple
from types import ModuleType
import hashlib
import inspect
import tempfile
import re
import subprocess
import functools
import warnings
import os
from pathlib import Path
from .distributed import Distributed, extern_libs_hash, link_flagcx


def get_min_dot_size(target: GPUTarget):
    # We fallback to use FMA and cast arguments if certain configurations is
    # not supported natively by matrix core units.
    return lambda lhs_type, rhs_type: (1, 1, 1)


_FP8 = ("fp8e4nv", "fp8e5")
_HCU_MMAC_ARCHES = ("gfx928", "gfx936", "gfx938", "gfx92a", "gfx946")
_BYTE_DTYPES = ("int8", "uint8", "int16", "uint16", "int32", "uint32", "fp16", "bf16", "fp32")
_WIDE_DTYPES = ("int64", "uint64", "fp64")


def _make_resolve_dot(arch: str, matrix_instr_nonkdim: int):
    product = arch.split(":")[0]
    # The unscaled HCU MMAC table uses 16x16 output tiles.
    k_width = {"fp32": 8, "fp16": 16, "bf16": 16, "int8": 32, "fp64": 4}

    def resolve_dot(a_dtype: str, b_dtype: str, acc_dtype: str, M: int, N: int, K: int) -> DotCap:
        fp8_pair = a_dtype in _FP8 and b_dtype in _FP8
        if (fp8_pair or a_dtype == b_dtype == "fp16") and acc_dtype not in ("fp16", "fp32"):
            return DotCap(
                DotSupport.UNSUPPORTED, f"tl.dot: {a_dtype} x {b_dtype} on hip/{arch} "
                f"requires out_dtype fp16 or fp32, got {acc_dtype}")
        if not fp8_pair and not (a_dtype == b_dtype and a_dtype in k_width):
            return DotCap(
                DotSupport.UNSUPPORTED, f"tl.dot: {a_dtype} x {b_dtype} is not supported on hip/{arch}; "
                "INT32 is reserved for integer accumulation/output")
        if fp8_pair and product not in ("gfx938", "gfx92a", "gfx946"):
            return DotCap(
                DotSupport.NON_NATIVE, f"tl.dot: {a_dtype} x {b_dtype} on hip/{arch} "
                "uses software FP8 decoding to FP16 (native=false)")
        k_tile = 32 if fp8_pair else k_width[a_dtype]
        # A forced 16x16 instruction can pad a smaller output tile.
        fits_mn = matrix_instr_nonkdim == 16 or (matrix_instr_nonkdim == 0 and M % 16 == 0 and N % 16 == 0)
        if (product in _HCU_MMAC_ARCHES and fits_mn and K % k_tile == 0 and (a_dtype != "fp64" or product == "gfx936")):
            return DotCap(DotSupport.NATIVE)
        return DotCap(
            DotSupport.NON_NATIVE, f"tl.dot: {a_dtype} x {b_dtype} on hip/{arch} with tile "
            f"{M}x{N}x{K} uses a non-matrix dot (native=false)")

    return resolve_dot


def _make_resolve_dot_scaled(arch: str):

    def resolve_dot_scaled(lhs_format: str, rhs_format: str) -> DotCap:
        formats = ("e2m1", "e4m3", "e5m2", "bf16", "fp16")
        if lhs_format in formats and rhs_format in formats:
            return DotCap(
                DotSupport.NON_NATIVE, f"tl.dot_scaled: {lhs_format} x {rhs_format} on hip/{arch} "
                "uses a decomposed dot with FP32 accumulation (native=false)")
        if lhs_format in ("int4", "int8") and rhs_format in ("int4", "int8"):
            return DotCap(
                DotSupport.NON_NATIVE, f"tl.dot_scaled: {lhs_format} x {rhs_format} on hip/{arch} "
                "uses groupwise integer dot or software unpacking for packed INT4 (native=false)")
        return DotCap(DotSupport.UNSUPPORTED,
                      f"tl.dot_scaled: {lhs_format} x {rhs_format} is not supported on hip/{arch}")

    return resolve_dot_scaled


def is_pingpong_schedule_enabled(arch, use_async_copy, option=None):
    if option is not None:
        return option
    return arch == "gfx942" or (arch == "gfx950" and use_async_copy is True)


def is_in_thread_transpose_enabled(arch, in_thread_transpose=False, override=None):
    # gfx938 reads a transposed dot operand out of LDS two bytes at a time
    # otherwise; transposing in registers first keeps both the local stores and
    # the local loads wide (1.17-1.35x on sparse MLA prefill). It is opt-in
    # there rather than on by default, because it also costs up to 9% on
    # kernels whose transposed operand is already read efficiently.
    if override is not None:
        return override
    return arch == "gfx942" or (arch == "gfx938" and in_thread_transpose)


_AMDGCN_TARGET_RE = re.compile(r'\.amdgcn_target\s+"amdgcn-amd-amdhsa-[^-"]*-(gfx[0-9a-z]+(?::[a-z0-9]+[+-])*)"')


def _retarget_clang_args(clang_args, asm_text):
    m = _AMDGCN_TARGET_RE.search(asm_text)
    args = [a for a in clang_args if a != ""]
    if not m:
        return args
    return [f"-mcpu={m.group(1)}" if str(a).startswith("-mcpu=") else a for a in args]


@dataclass(frozen=True)
class HIPOptions:
    num_warps: int = 4
    waves_per_eu: int = 1
    # Emit amdgpu-waves-per-eu as "<min>, <max>" rather than "<min>" alone.
    # With only <min> the allocator still sizes the kernel for maximum
    # occupancy, so waves_per_eu cannot pin a register budget; pinning it helps
    # a kernel that spills but costs occupancy-bound kernels, so it is opt-in.
    waves_per_eu_exact: bool = False
    # Run the in-thread-transpose pass on gfx938, where it is not on by
    # default. See is_in_thread_transpose_enabled.
    in_thread_transpose: bool = False
    num_stages: int = 2
    num_ctas: int = 1
    extern_libs: dict = None
    debug: bool = False
    sanitize_overflow: bool = True
    arch: str = None
    # We have native support for OCP fp8 variants since CDNA4/RDNA4. For earlier generations,
    # we software emulate the support for them.
    # For leagcy HCU, enable software emulation for fp8e4nv conversions.
    supported_fp8_dtypes: Tuple[str] = ("fp8e4nv", "fp8e5")
    supported_fp8_cast_dtypes: Tuple[str, ...] = _FP8
    async_copy_dtypes: Tuple[str, ...] = ()
    descriptor_dtypes: Tuple[str, ...] = ()
    custom_cast_fp8_dtypes: Tuple[str] = ("fp8e4nv", "fp8e5")
    deprecated_fp8_dot_operand_dtypes: Tuple[str] = ()
    default_dot_input_precision: str = "ieee"
    allowed_dot_input_precisions: Tuple[str] = ("ieee", )
    enable_fp_fusion: bool = True
    launch_cooperative_grid: bool = False
    matrix_instr_nonkdim: int = 0
    kpack: int = 1
    allow_flush_denorm: bool = False
    max_num_imprecise_acc_default: int = 0
    backend_name: str = 'hip'
    instrumentation_mode: str = ""
    optimize_epilogue: bool = True
    # See the option's description in Passes.td.
    fold_load_to_dot_operand: bool = False
    # Let DTK select MUBUF immediate offsets for non-scratch buffers.
    # Kernel-wide and opt-in: the resulting register allocation can change.
    fold_buffer_offsets: bool = False
    # Wave-local BF16 stores and direct channel scales for scaled FP8 GEMM.
    fp8_warp_epilogue: bool = False
    # gfx938 cache hint on unmasked, contiguous FP8 register loads.
    fp8_a_cache_swizzle: bool = False
    fp8_b_cache_swizzle: bool = False
    # Read a natural-order LDS tile back as a dot operand without a staging copy:
    # runs the generic dot-operand pass (which retags the buffer for the
    # transposed read) ahead of HCU's own, and lets the read go through
    # ds_read_m32x16 or, for an aligned gfx938 FP8 operand, ds_read_m32x32_b8.
    # Only a kernel that keeps the tile in LDS benefits; for the
    # rest the generic pass is a no-op or a loss.
    lds_dot_operands: bool = False
    # Use the gfx938 scheduling model. Helps a peeled single-block attention
    # body, but loses 27-36% on other launch shapes, so it stays per-kernel.
    gfx938_sched_model_v2: bool = False
    # 0: mfma
    # 1: mmac legacy
    # 2: mmac interleave
    # 3: mmac transpose
    # 4: mmac interleave and transpose
    mmac_layout_force: int = -1

    # Request BlockPingpong for this kernel. None keeps the architecture default.
    use_block_pingpong: Optional[bool] = None
    use_in_thread_transpose: Optional[bool] = None
    use_async_copy: bool = False
    env_options_resolved: bool = False
    async_copy_use_single_buffer: bool = True
    # Unroll only after scheduling (tl.range unroll runs before it).
    fp8_prefetch_unroll: int = 1
    # Ordinary GEMM, independent of the MLS-specific option above.
    # Only single requests contraction, subject to the slot reuse proof.
    gemm_buffer_mode: str = "default"
    # Number of compute waves along M. Zero keeps the automatic MMA layout.
    fp8_warps_m: int = 0

    # The following option provides hints to the HCUGPU backend regarding instruction scheduling
    # for all `tt.dot` operations in a kernel. The "none" variant preserves the default
    # instruction scheduling of the HCUGPU backend which aims at maximizing occupancy.
    # The option is experimental and may change at any time regarding its semantics and/or may
    # be gone entirely anytime.
    #
    # Current experimental scheduling variants:
    #
    # local-prefetch: implements instruction scheduling similar to the one from the ROCm Composable
    #                 Kernel library. Note, this variant requires the use of buffer load/store ops
    #                 and a special software pipelining style - i.e., 1x LDS and 1x register
    #                 prefetch buffers for each GEMM tile.
    #                 On gfx938, two-stage FP8 staging with operand folding
    #                 can prefetch a private K fragment independently of LDS depth.
    # attention: enables a bunch of optimizations for attention kernels, including:
    #            - iglp 2 and sched.barrier around it
    #            - sink-insts-to-avoid-spills flag to avoid register spills
    # memory-bound-attention: enables custom scheduling strategy in llvm backend,
    #            This option targets special FA variant, which is memory bound and
    #            has a lot of elementwise operations from fused operand dequantizations.
    #            Note that this option is highly experimental,
    #            and will be removed as soon as default sceduler algorithm is fixed.
    #
    # Option allows to set multiple variants divided by commas:
    # schedule_hint="attention,memory-bound-attention"
    schedule_hint: str = 'none'

    # Extend options for HCU(legacy), used for old arch like gfx928, gfx936
    # 1. set scheduling latency for mmac and ds:
    #    - none: use default scheduling latency which equal mmac1-ds5
    #    - see get_options_args() to get more options.
    sched_latency: str = 'none'

    # wasp options
    wasp_enabled: bool = False
    wdra_enabled: bool = False
    wasp_num_load_warps: int = None
    wasp_num_mma_warps: int = None
    wdra_num_load_regs: int = None
    wdra_num_mma_regs_main: int = None
    wdra_num_mma_regs_tail: int = None

    def __post_init__(self):
        for name in ("use_block_pingpong", "use_in_thread_transpose"):
            value = getattr(self, name)
            if value is not None and not isinstance(value, bool):
                raise ValueError(f"{name} must be a bool or None")
        for name in ("use_async_copy", "env_options_resolved"):
            if not isinstance(getattr(self, name), bool):
                raise ValueError(f"{name} must be a bool")
        gfx_major = int(self.arch[3:-2])  # Drop "gfx" prefix and minor/patch number
        warp_size = 32 if gfx_major >= 10 else 64
        object.__setattr__(self, 'warp_size', warp_size)
        assert self.num_warps > 0 and (self.num_warps & (self.num_warps - 1)) == 0, \
            "num_warps must be a power of 2"

        if (self.arch == 'gfx950') and (self.kpack != 1):
            warnings.warn(
                f"kpack is deprecated starting from gfx950 and will be removed in later releases. So for now kpack = {self.kpack} will be overwritten to 1 to make transitioning easier."
            )
            object.__setattr__(self, 'kpack', 1)

        # default_libdir = Path(__file__).parent / 'lib'
        # HCU toolchain uses this path.
        default_libdir = Path(HIPBackend.path_to_rocm()) / 'amdgcn/bitcode/'
        extern_libs = {} if self.extern_libs is None else dict(self.extern_libs)
        for lib in ["ocml", "ockl", "hip", "opencl"]:  # Add hip and opencl for HCU toolchain.
            extern_libs[lib] = str(default_libdir / f'{lib}.bc')
        # rocshmem_device_lib = str(default_libdir / 'librocshmem_device.bc')

        if "flagcx" not in extern_libs:
            extern_libs.update(Distributed().get_extern_libs())

        object.__setattr__(self, 'extern_libs', tuple(extern_libs.items()))
        # object.__setattr__(self, 'rocshmem_device_lib', rocshmem_device_lib)

    def hash(self):
        values = dict(self.__dict__)
        # Resolution state does not affect codegen. Preserve the original
        # hash for kernels using the default HCU pipeline settings.
        del values["env_options_resolved"]
        if self.use_block_pingpong is None:
            del values["use_block_pingpong"]
        if self.use_in_thread_transpose is None:
            del values["use_in_thread_transpose"]
        if not self.use_async_copy:
            del values["use_async_copy"]
        values["extern_libs"] = extern_libs_hash(self.extern_libs)
        key = '_'.join([f'{name}-{val}' for name, val in values.items()])
        return hashlib.sha256(key.encode("utf-8")).hexdigest()


class HIPBackend(BaseBackend):

    instrumentation = None
    supports_native_tensor_specialization = False

    @staticmethod
    def supports_target(target: GPUTarget):
        return target.backend == 'hip'

    def __init__(self, target: GPUTarget) -> None:
        super().__init__(target)
        assert isinstance(target.arch, str)
        self.binary_ext = "hsaco"

    def get_target_name(self, options) -> str:
        return f"hip:{options.arch}"

    def set_env_option_defaults(self, options: dict) -> None:
        # JIT keys are built before parse_options. Snapshot the overrides here
        # so a cache miss, async compilation and preload all use the same values.
        for name in ("use_block_pingpong", "use_in_thread_transpose", "use_async_copy"):
            value = options.pop(name, None)
            if value is not None and not isinstance(value, bool):
                raise ValueError(f"{name} must be a bool or None")
            if name == "use_async_copy" and value is not None:
                options[name] = value
            else:
                override = getattr(knobs.hcu, name)
                options[name] = value if override is None else override
        options["env_options_resolved"] = True

    def parse_options(self, opts) -> Any:
        legacy_sched_variant = opts.pop("instruction_sched_variant", None)
        args = {'arch': knobs.runtime.override_arch or self.target.arch}

        if opts.get("num_ctas", 1) > 1 and not hcu.supports_multi_cta_launch(self.target.arch):
            raise ValueError(f"num_ctas > 1 not supported on {self.target.arch}")

        # Enable XF32 (TF32) for CDNA3 GPUs
        if self.target.arch == 'gfx942':
            allowed_dot_input_precisions = set(HIPOptions.allowed_dot_input_precisions)
            allowed_dot_input_precisions.update({'tf32'})
            args["allowed_dot_input_precisions"] = tuple(sorted(allowed_dot_input_precisions))

        if "supported_fp8_dtypes" not in opts:
            args["supported_fp8_dtypes"] = tuple(sorted(HIPOptions.supported_fp8_dtypes))

        fp8_storage = tuple(opts.get("supported_fp8_dtypes", args.get("supported_fp8_dtypes", _FP8)))
        args["supported_fp8_cast_dtypes"] = tuple(dtype for dtype in fp8_storage if dtype in _FP8)
        args["descriptor_dtypes"] = _BYTE_DTYPES + _WIDE_DTYPES + fp8_storage
        arch = (opts.get("arch") or args["arch"]).split(":")[0]
        if arch in _HCU_MMAC_ARCHES:
            # gfx946 also supports 128-bit transfers (two coalesced 64-bit elements).
            args["async_copy_dtypes"] = _BYTE_DTYPES + fp8_storage + (_WIDE_DTYPES if arch == "gfx946" else ())

        if self.target.arch == 'gfx950':
            deprecated_fp8_dot_operand_dtypes = set(HIPOptions.deprecated_fp8_dot_operand_dtypes)
            deprecated_fp8_dot_operand_dtypes.update({"fp8e5b16", "fp8e4b8"})
            args["deprecated_fp8_dot_operand_dtypes"] = tuple(sorted(deprecated_fp8_dot_operand_dtypes))

        if "enable_fp_fusion" not in opts:
            args["enable_fp_fusion"] = knobs.language.default_fp_fusion

        if "optimize_epilogue" not in opts:
            args["optimize_epilogue"] = knobs.hcu.optimize_epilogue

        # dtk triton compatibility: consume legacy compiler.py options and ignore.
        opts.pop("num_ldmatrixes", None)
        opts.pop("enable_mmacfuse", None)
        opts.pop("reorder_instr", None)

        args.update({k: opts[k] for k in HIPOptions.__dataclass_fields__.keys() \
                     if k in opts and opts[k] is not None})

        # Direct triton.compile calls do not go through the JIT hook.
        if args.get("env_options_resolved", False) is False:
            self.set_env_option_defaults(args)

        mode = args.get("gemm_buffer_mode", "default")
        if mode not in ("default", "sync", "double", "single"):
            raise ValueError(f"Invalid gemm_buffer_mode: {mode}")
        unroll = args.get("fp8_prefetch_unroll", 1)
        if type(unroll) is not int or not 1 <= unroll <= 128:
            raise ValueError("fp8_prefetch_unroll must be an integer in [1, 128]")
        wm = args.get("fp8_warps_m", 0)
        if wm and (wm < 1 or wm & (wm - 1) or args.get("num_warps", 4) % wm):
            raise ValueError("fp8_warps_m must be zero or a power-of-two divisor of num_warps")
        # The staging rewrite assumes a uniform, non-specialized gfx938 CTA.
        if (self.target.arch != "gfx938" or args["arch"] != "gfx938" or args.get("wasp_enabled")
                or args.get("num_ctas", 1) != 1):
            args["gemm_buffer_mode"] = "default"
            args["fp8_warps_m"] = 0
            args["fold_buffer_offsets"] = False
            args["fp8_warp_epilogue"] = False
            args["fp8_a_cache_swizzle"] = False
            args["fp8_b_cache_swizzle"] = False
        if args.get("fold_buffer_offsets") and not self._supports_buffer_offsets(self.path_to_rocm_clang()):
            args["fold_buffer_offsets"] = False

        # Consume the legacy `instruction_sched_variant` option and map it to
        # `schedule_hint`. If both are present, keep the explicit schedule_hint.
        if args.get("schedule_hint", "none") == "none" and legacy_sched_variant is not None:
            args["schedule_hint"] = legacy_sched_variant

        if args.get("wasp_enabled"):
            if args.get("wdra_enabled"):
                assert args["wasp_num_load_warps"] == 4
                assert args["wasp_num_mma_warps"] in [4, 8]
            else:
                args.pop("wdra_num_load_regs", None)
                args.pop("wdra_num_mma_regs_main", None)
                args.pop("wdra_num_mma_regs_tail", None)
        else:
            assert not args.get("wdra_enabled"), "wdra_enabled is only supported when wasp_enabled is True"
            args.pop("wasp_num_load_warps", None)
            args.pop("wasp_num_mma_warps", None)
            args.pop("wdra_num_load_regs", None)
            args.pop("wdra_num_mma_regs_main", None)
            args.pop("wdra_num_mma_regs_tail", None)

        return HIPOptions(**args)

    def pack_metadata(self, metadata):
        return (
            metadata.num_warps,
            metadata.num_ctas,
            metadata.shared,
        )

    def get_codegen_implementation(self, options):
        from triton.language.extra.hip import utils

        return {
            "convert_custom_types": utils._convert_fp8,
            "min_dot_size": get_min_dot_size(self.target),
            "resolve_dot": _make_resolve_dot(options.arch, options.matrix_instr_nonkdim),
            "resolve_dot_scaled": _make_resolve_dot_scaled(options.arch),
            "get_dot_scaled_lowering": utils._get_dot_scaled_lowering,
        }

    def get_module_map(self) -> Dict[str, ModuleType]:
        from triton.language.extra.hip import libdevice
        # from triton.language.extra.hip import librocshmem_device
        from triton.language.extra.hip import libnvshmem_device

        return {
            "triton.language.extra.libdevice": libdevice, "triton.language.extra.libshmem_device": libnvshmem_device
        }

    def load_dialects(self, ctx):
        distributed.ir.load_dialects(ctx)
        hcu.load_dialects(ctx)
        tle.load_dialects(ctx)
        if COMMON_IR_ENABLED:
            tle.load_tile_dialects(ctx)
        if HIPBackend.instrumentation:
            HIPBackend.instrumentation.load_dialects(ctx)

    @staticmethod
    def is_within_2gb(arg):
        import torch

        MAX_INT_32 = 2**31 - 1
        if hasattr(arg, "ptr_range"):
            return arg.ptr_range() <= MAX_INT_32
        if isinstance(arg, torch.Tensor) and hasattr(arg, "untyped_storage"):
            return arg.untyped_storage().size() <= MAX_INT_32
        return False

    @staticmethod
    def parse_attr(desc):
        ret = BaseBackend.parse_attr(desc)
        if "S" in desc:
            ret += [["tt.pointer_range", 32]]
        return ret

    @staticmethod
    def get_tensor_specialization(arg, **kwargs):
        ret = BaseBackend.get_tensor_specialization(arg, **kwargs)
        if knobs.hcu.use_buffer_ops and HIPBackend.is_within_2gb(arg):
            ret += "S"
        return ret

    @staticmethod
    def path_to_rocm():
        rocm_path = os.getenv("ROCM_PATH")
        if rocm_path is not None:
            return rocm_path

        candidates = [Path("/opt/rocm"), Path("/opt/dtk")]
        for candidate in candidates:
            if candidate.is_dir():
                return str(candidate)

        return str(candidates[0])

    @staticmethod
    def path_to_rocm_llvm():
        rocm_path = Path(HIPBackend.path_to_rocm())
        llvm_subdir = "aillvm" if rocm_path.name == "dtk" else "llvm"
        return rocm_path / llvm_subdir

    @staticmethod
    def path_to_rocm_lld():
        llvm_path = HIPBackend.path_to_rocm_llvm()
        # Check env path for ld.lld
        lld_env_path = knobs.hcu.lld_path
        if lld_env_path is not None:
            lld = Path(lld_env_path)
            if lld.is_file():
                return lld
        # Check backend for ld.lld (used for pytorch wheels)
        lld = Path(__file__).parent / "llvm/bin/ld.lld"
        if lld.is_file():
            return lld
        lld = llvm_path / "bin/ld.lld"
        if lld.is_file():
            return lld
        lld = Path("/usr/bin/ld.lld")
        if lld.is_file():
            return lld
        raise Exception(f"ROCm linker not found under {llvm_path}/bin/ld.lld. "
                        "Set 'TRITON_HIP_LLD_PATH' to its path.")

    @staticmethod
    def path_to_rocm_clang():
        llvm_path = HIPBackend.path_to_rocm_llvm()
        # Check env path for clang
        clang_env_path = os.getenv("TRITON_HIP_CLANG_PATH",
                                   # By default, use clang-18
                                   str(llvm_path / "bin/clang-18"))
        if clang_env_path is not None:
            clang = Path(clang_env_path)
            if clang.is_file():
                return clang
        clang = llvm_path / "bin/clang"
        if clang.is_file():
            return clang
        clang = Path("/usr/bin/clang")
        if clang.is_file():
            return clang
        raise Exception(f"ROCm compiler not found under {llvm_path}/bin/clang. "
                        "Set 'TRITON_HIP_CLANG_PATH' to its path.")

    @staticmethod
    @functools.lru_cache(None)
    def _supports_buffer_offsets(clang):
        # DTK-specific option. Probe once for the selected toolchain, before
        # hashing HIPOptions, so unsupported compilers use the original key.
        result = subprocess.run([
            clang, "-target", hcu.TARGET_TRIPLE, "-mcpu=gfx938", "-nogpulib",
            "-mllvm=-disable-buffer-with-offset=scratch", "-x", "ir", "-S", "-", "-o", os.devnull
        ], input=b'target triple = "amdgcn-amd-amdhsa"\n', capture_output=True)
        return result.returncode == 0

    @staticmethod
    def _get_clang_args(metadata, options):
        arch_args = {
            "gfx928": [
                "-mllvm=-support-512-vgprs=true",
            ],
            "gfx936": [
                "-mllvm=-support-768-vgprs=true",
            ],
            "gfx938": [
                "-mllvm=-support-768-vgprs=true",
            ],
            "gfx946": [
                "-mllvm=-support-512-vgprs=true",
            ],
            "gfx92a": [
                "-mllvm=-support-512-vgprs=true",
            ],
        }
        if options.arch in arch_args:
            options_args = arch_args[options.arch]
        else:
            raise ValueError(f"Unknown arch: {options.arch}")

        if options.arch == "gfx938" and options.fold_buffer_offsets:
            # Preserve the scratch restriction. LLVM still decides whether a
            # byte displacement fits the instruction and may be folded.
            options_args.append("-mllvm=-disable-buffer-with-offset=scratch")

        version_args = {
            "18": [
                "-mllvm=-enable-hcu-approx-func-fp-math=true",
                "-mllvm=-hcu-update-wait-by-reverse-search=true",
            ],
        }
        clang_out = subprocess.check_output([HIPBackend.path_to_rocm_clang(), "--version"])
        match = re.search(r"version\s*(?P<major>\d+)\.(?P<minor>\d+)([\d.]+)?", clang_out.decode())
        clang_major = match.group("major")
        clang_minor = match.group("minor")
        if clang_major in version_args:
            options_args.extend(version_args[clang_major])

        if options.sched_latency != 'none':
            # "mmac<N>-ds<M>": tell the scheduler an mmac takes N cycles and an
            # LDS access M. The useful values are not a short list - an
            # attention loop whose ds_reads the scheduler leaves adjacent to
            # their consumers wants an M far above the real latency, and the
            # response to M is not monotonic - so the tier is parsed rather
            # than enumerated.
            match = re.fullmatch(r"mmac(\d+)-ds(\d+)", options.sched_latency)
            if match is None:
                raise ValueError(f"Unsupported scheduling latency: {options.sched_latency}")
            options_args.extend([
                "-mllvm=-enable-latency-hack=true",
                f"-mllvm=-mmac-latency={match.group(1)}",
                f"-mllvm=-ds-load-store-latency={match.group(2)}",
            ])

        clang_args = [
            "-target",
            hcu.TARGET_TRIPLE,
            f"-mcpu={options.arch}:xnack-",
            "-mllvm=-check-valu-data-forward-hazards=0",
            "-mllvm=-disable-cluster-lds-memops=true",
            # Note: when register spill after ds_read_matrix, result is wrong for compiler backend. disable current.
            "-mllvm=-hcu-pre-emit-load-store-opt=false",
            "-mllvm=-vgpr-greedy-alloc-mode=local-wave" if options.wdra_enabled else "",
            "-mllvm=-hcu-use-gfx938-sched-model-v2" if
            (options.gfx938_sched_model_v2 and options.arch == "gfx938") else "",
            *options_args,
            "-O3",
        ]

        return clang_args

    @staticmethod
    def make_ttir(mod, metadata, options):
        # flagtree tle raw: dushmemx_cumodule_init runs after the hsaco is loaded.
        kernel_init_hooks = mod.get_operation().get_str_attr("tle.raw.kernel_init_hooks")
        metadata["kernel_init_hooks"] = kernel_init_hooks.split(",") if kernel_init_hooks else []

        pm = ir.pass_manager(mod.context)
        pm.enable_debug()
        passes.common.add_inliner(pm)
        if COMMON_IR_ENABLED:
            tle.passes.commonir.add_to_ttgir(pm, False)
        passes.ttir.add_rewrite_tensor_pointer(pm)
        passes.ttir.add_rewrite_tensor_descriptor_to_pointer(pm)
        passes.common.add_canonicalizer(pm)
        passes.ttir.add_combine(pm)
        passes.ttir.add_reorder_broadcast(pm)
        passes.common.add_cse(pm)
        passes.ttir.add_triton_licm(pm)
        passes.common.add_symbol_dce(pm)
        passes.ttir.add_loop_vectorize(pm)
        passes.ttir.add_loop_unroll(pm)
        pm.run(mod, 'make_ttir')
        return mod

    @staticmethod
    def make_ttgir(mod, metadata, options):
        pm = ir.pass_manager(mod.context)
        pm.enable_debug()
        # Fuse remote transfers before inserting the implicit runtime arguments,
        # while pointer bindings still refer to the original argument indices.
        tle.passes.add_fuse_remote_transfers(pm)
        if DistributedRtContext().is_lite_mode:
            tle.passes.add_params_for_distribution(pm)
        passes.ttir.add_convert_to_ttgpuir(pm, f"hip:{options.arch}", options.num_warps, options.warp_size,
                                           options.num_ctas)
        tle.raw_passes.add_tle_convert_arg_to_memdesc(pm)
        tle.raw_passes.add_tle_remove_redundant_copy(pm)
        # flagtree tle: lower tle.extract_tile
        tle.passes.add_lower_extract_tile(pm)
        # flagtree tle: lower tle.insert_tile
        tle.passes.add_lower_insert_tile(pm)
        # TritonDistributed Extension
        # distributed.passes.ttir.add_convert_to_ttgpuir_ext(pm, f"hip:{options.arch}", options.num_warps,
        #                                                    options.warp_size, options.num_ctas)
        pm.run(mod, 'make_ttgir_early')
        pm = ir.pass_manager(mod.context)
        pm.enable_debug()
        emuTF32 = False
        passes.ttgpuir.add_coalesce(pm)
        passes.ttgpuir.add_process_shared_memory_hint(pm)  # flagtree hints
        passes.ttgpuir.add_f32_dot_tc(pm, emuTF32)
        passes.ttgpuir.add_remove_layout_conversions(pm)
        passes.ttgpuir.add_optimize_thread_locality(pm)
        # begin flagtree tle
        tle.passes.add_select_encodings(pm)
        tle.passes.add_insert_local_pointer_barriers(pm)
        tle.passes.add_optimize_local_pointer_loads(pm)
        tle.passes.add_optimize_local_pointer_stores(pm)
        # Explicit TLE requests are independent of automatic loop pipelining.
        # Validate vector/mask widths before constructing native LDS copies.
        hcu.passes.ttgpuir.add_coalesce_async_copy(pm, options.arch)
        tle.passes.add_lower_async_load(pm)
        hcu.passes.ttgpuir.add_coalesce_async_copy(pm, options.arch)
        # end flagtree tle
        fp8_layouts = (options.arch == "gfx938" and not options.wasp_enabled and options.warp_size == 64
                       and options.num_ctas == 1)
        mode = options.gemm_buffer_mode
        fp8_affine = fp8_layouts and mode in ("double", "single")
        # Persist the read capability across TTGIR serialization for LLVM lowering.
        if fp8_layouts and options.lds_dot_operands:
            mod.set_attr("hcug.fp8_matrix_read", ir.builder(mod.context).get_unit_attr())
        hcu.passes.ttgpuir.add_accelerate_matmul(pm, options.arch, options.matrix_instr_nonkdim, options.kpack,
                                                 options.mmac_layout_force,
                                                 fp8_warps_m=options.fp8_warps_m if fp8_layouts else 0)
        passes.ttgpuir.add_remove_layout_conversions(pm)
        # Match the scaled FP8 store before the generic epilogue changes its layout.
        if fp8_layouts and options.fp8_warp_epilogue:
            hcu.passes.ttgpuir.add_optimize_epilogue(pm, fp8_wave_store=True)
        if options.optimize_epilogue:
            hcu.passes.ttgpuir.add_optimize_epilogue(pm)
        if options.lds_dot_operands:
            passes.ttgpuir.add_optimize_dot_operands(pm, False)
            mod.set_attr("hcu.ds_read_m32x16", ir.builder(mod.context).get_unit_attr())
        hcu.passes.ttgpuir.add_optimize_dot_operands(pm, options.arch, options.fold_load_to_dot_operand,
                                                     fp8_direct=fp8_layouts and options.fold_load_to_dot_operand,
                                                     fp8_affine=fp8_affine)

        hcu.passes.ttgpuir.add_mls_encoding_insertion(pm)
        passes.ttgpuir.add_remove_layout_conversions(pm)

        hcu.passes.ttgpuir.add_hoist_layout_conversions(pm)

        passes.ttgpuir.add_fuse_nested_loops(pm)
        passes.common.add_canonicalizer(pm)
        passes.ttir.add_triton_licm(pm)
        passes.common.add_canonicalizer(pm)

        global_prefetch = getattr(knobs.hcu, "global_prefetch", 0)
        local_prefetch = getattr(knobs.hcu, "local_prefetch", 0)
        use_async_copy = options.use_async_copy if mode == "default" else mode != "sync"

        # The `local-prefetch` scheduling variant requires turning on buffer ops.
        if options.schedule_hint == "local-prefetch":
            global_prefetch = 1
            if (fp8_layouts and knobs.hcu.use_buffer_ops and options.fold_load_to_dot_operand
                    and options.num_stages == 2 and mode in ("single", "double")
                    and not hasattr(hcu.passes.ttgpuir, "add_stream_pipeline")):
                mod.set_attr("hcug.fp8_private_prefetch", ir.builder(mod.context).get_unit_attr())

        async_copy_single_buffer = options.async_copy_use_single_buffer and (options.num_stages == 2
                                                                             and not global_prefetch)
        hcu.passes.ttgpuir.add_mls_stream_pipeline(pm, options.num_stages, global_prefetch, async_copy_single_buffer)

        use_block_pingpong = is_pingpong_schedule_enabled(options.arch, use_async_copy, options.use_block_pingpong)
        hcu.passes.ttgpuir.add_schedule_loops(pm, options.num_stages)

        if not options.wasp_enabled:
            if hasattr(hcu.passes.ttgpuir, "add_stream_pipeline"):
                hcu.passes.ttgpuir.add_stream_pipeline(pm, options.num_stages, global_prefetch, local_prefetch,
                                                       use_async_copy, use_block_pingpong)
            else:
                hcu.passes.ttgpuir.add_pipeline(pm, use_async_copy, use_block_pingpong)
        if use_async_copy:
            hcu.passes.ttgpuir.add_coalesce_async_copy(pm, options.arch)
        passes.common.add_canonicalizer(pm)
        if options.schedule_hint.lower() != "none":
            for hint in options.schedule_hint.split(","):
                hcu.passes.ttgpuir.insert_instruction_sched_hints(pm, hint)
        passes.ttgpuir.add_remove_layout_conversions(pm)

        hcu.passes.ttgpuir.add_mls_lowering_pass(pm)

        passes.ttgpuir.add_reduce_data_duplication(pm)
        if is_in_thread_transpose_enabled(options.arch, options.in_thread_transpose, options.use_in_thread_transpose):
            hcu.passes.ttgpuir.add_in_thread_transpose(pm)
            passes.ttgpuir.add_remove_layout_conversions(pm)
        hcu.passes.ttgpuir.add_reorder_instructions(pm)
        if use_block_pingpong and options.num_stages > 1:
            hcu.passes.ttgpuir.add_block_pingpong(pm, options.num_stages, fp8_single_slot=fp8_layouts
                                                  and mode == "single")

        if options.wasp_enabled:
            passes.ttgpuir.add_warp_specialize_hcu(pm, 2, options.wdra_enabled, options.wasp_num_load_warps,
                                                   options.wasp_num_mma_warps)
            hcu.passes.ttgpuir.add_accelerate_matmul(pm, options.arch, options.matrix_instr_nonkdim, options.kpack,
                                                     options.mmac_layout_force)
            passes.ttgpuir.add_remove_layout_conversions(pm)
            if options.optimize_epilogue:
                hcu.passes.ttgpuir.add_optimize_epilogue(pm)
            passes.ttgpuir.add_optimize_dot_operands(pm, True)
            hcu.passes.ttgpuir.add_hoist_layout_conversions(pm)

        if knobs.hcu.use_buffer_ops:
            hcu.passes.ttgpuir.add_canonicalize_pointers(pm)
            passes.common.add_canonicalizer(pm)
            hcu.passes.ttgpuir.add_convert_to_buffer_ops(
                pm,
                options.arch,
                knobs.hcu.use_buffer_atomics,
                knobs.hcu.buffer_ops_analyze_small_tensor_range,
                fp8_a_cache_swizzle=fp8_layouts and options.fp8_a_cache_swizzle,
                fp8_b_cache_swizzle=fp8_layouts and options.fp8_b_cache_swizzle,
            )

        hcu.passes.ttgpuir.add_fold_true_cmpi(pm)
        passes.common.add_canonicalizer(pm)
        passes.common.add_cse(pm)
        passes.common.add_symbol_dce(pm)
        hcu.passes.ttgpuir.add_update_async_wait_count(pm, options.arch)
        if fp8_layouts:
            hcu.passes.ttgpuir.add_optimize_fp8_staging(pm, options.arch, mode, options.num_stages)
        pm.run(mod, 'make_ttgir')
        if fp8_layouts:
            metadata["fp8_lds_slots"] = mod.get_int_attr("hcug.fp8_lds_slots") or 0
            metadata["fp8_asymmetric_pingpong"] = bool(
                mod.get_operation().get_bool_attr("hcug.fp8_asymmetric_pingpong"))
            metadata["fp8_prefetched"] = bool(mod.get_operation().get_bool_attr("hcug.fp8_prefetched"))
            reasons = []
            if mode == "single" and metadata["fp8_lds_slots"] != 1:
                reasons.append("single:requires_legal_unmasked_slot_reuse")
            if options.schedule_hint == "local-prefetch" and not metadata["fp8_prefetched"]:
                if not knobs.hcu.use_buffer_ops:
                    reasons.append("prefetch:buffer_ops_disabled")
                elif not options.fold_load_to_dot_operand:
                    reasons.append("prefetch:private_layout_disabled")
                elif options.num_stages != 2 or mode not in ("single", "double"):
                    reasons.append("prefetch:requires_two_stage_async_pipeline")
                else:
                    reasons.append("prefetch:no_eligible_private_async_pair")
            if metadata["fp8_prefetched"] and metadata["fp8_lds_slots"] not in (1, 2):
                reasons.append("schedule:unknown_or_mixed_lds_slots")
            if use_block_pingpong and not metadata["fp8_asymmetric_pingpong"]:
                reasons.append("asymmetric_pingpong:prefetch_active"
                               if metadata["fp8_prefetched"] else "asymmetric_pingpong:no_eligible_double_buffer_loop")
            metadata["fp8_pipeline_fallback"] = ",".join(reasons)
        diagnostics = mod.get_operation().get_str_attr("hcug.async_load_diagnostics")
        if diagnostics:
            warnings.warn(diagnostics, UserWarning)
        metadata["tle_remote_buffer_bindings"] = mod.get_operation().get_str_attr("tle.remote_buffer_bindings") or ""
        metadata["tensordesc_meta"] = mod.get_tensordesc_metadata()
        return mod

    @staticmethod
    def gluon_to_ttgir(src, metadata, options):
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
    def make_llir(src, metadata, options):
        mod = src
        # TritonGPU -> LLVM-IR (MLIR)
        pm = ir.pass_manager(mod.context)
        pm.enable_debug()
        hcu.passes.ttgpuir.add_update_async_wait_count(pm, options.arch)
        # custom_lds_size is an experimental parameter that defines amount of LDS available
        # for one thread block. Measured in bytes.
        #
        # If custom_lds_size = 0, pass will consider all LDS is available for one threads block,
        # LDS size is determined by provided arch name.
        custom_lds_size = 0
        hcu.passes.ttgpuir.add_optimize_lds_usage(pm, options.arch, custom_lds_size)
        passes.convert.add_scf_to_cf(pm)
        passes.gluon.add_inliner(pm)
        passes.convert.add_index_to_llvmir(pm)

        hcu.passes.ttgpuir.add_allocate_shared_memory(pm)
        passes.ttgpuir.add_allocate_global_scratch_memory(pm)

        pm.run(mod, 'make_llir.before_tle_passes')
        pm = ir.pass_manager(mod.context)
        pm.enable_debug()

        from .deferred_raw import deferred_raw_materialize
        deferred_raw_materialize(pm, mod)
        # Before inline: remember tle.raw so make_amdgcn can opt into dcc.
        metadata["hcu_tle_raw"] = "tle.dsl_region" in str(mod)
        tle.raw_passes.add_tle_dsl_region_inline(pm)
        kernel_name = mod.get_entry_func_name()
        # instrumentation point here so we can override IRs above (e.g., ttir and ttgir)
        if HIPBackend.instrumentation:
            HIPBackend.instrumentation.patch("ttgpuir_to_llvmir", pm, mod.context)
        ## __HIP_FTZ is used to control the denorm flushing behavior of exp2 op as follows:
        ## 1. If __HIP_FTZ = 1, exp2 flushes denorms in input and output regardless
        ##    of the value of kernel arg `allow_flush_denorm`.
        ## 2. If __HIP_FTZ = 0, whether exp2 flushes denorms in input and output
        ##    depends on the value of kernel arg `allow_flush_denorm`.
        ## 3. __HIP_FTZ is default to 1 and not exposed as a kernel argument.
        ##    For now it is used as a controller for developers only.
        __HIP_FTZ = True
        hcu.passes.ttgpuir.add_to_llvmir(pm, options.arch, __HIP_FTZ)
        hcu.passes.ttgpuir.set_func_inline_attrs(pm, options.arch)
        # TritonDistributed Extension: distributed -> llvm
        distributed.passes.ttgpuir.hcu.add_distributed_to_llvm(pm, options.arch, __HIP_FTZ)
        passes.common.add_canonicalizer(pm)
        passes.common.add_cse(pm)

        passes.convert.add_cf_to_llvmir(pm)
        passes.convert.add_arith_to_llvmir(pm)
        passes.common.add_canonicalizer(pm)
        passes.common.add_cse(pm)
        passes.common.add_symbol_dce(pm)

        if options.wasp_enabled:
            hcu.passes.ttgpuir.add_warp_specialize_to_llvm(pm, options.arch, options.wasp_num_load_warps,
                                                           options.wasp_num_mma_warps, options.wdra_enabled,
                                                           options.wdra_num_load_regs or 0,
                                                           options.wdra_num_mma_regs_main or 0,
                                                           options.wdra_num_mma_regs_tail or 0)
            passes.convert.add_arith_to_llvmir(pm)
            passes.common.add_canonicalizer(pm)
            passes.common.add_cse(pm)
            passes.common.add_symbol_dce(pm)

        if options.schedule_hint.lower() != "none":
            hcu.passes.ttgpuir.lower_instruction_sched_hints(pm, options.arch, options.num_stages)

        # This can not be moved below the di_scope pass
        if HIPBackend.instrumentation:
            HIPBackend.instrumentation.patch("llvmir_to_llvm", pm, mod.context)

        if not knobs.compilation.disable_line_info and not knobs.compilation.dump_ir_extract_di_local_variables:
            passes.llvmir.add_di_scope(pm)

        hcu.passes.ttgpuir.add_builtin_func_to_llvmir(pm, __HIP_FTZ)
        # TritonDistributed Extension: libdevice -> llvm
        distributed.passes.ttgpuir.hcu.add_lib_device_to_llvmir(pm, __HIP_FTZ)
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
        llvm_mod = llvm.to_module(mod, context)
        hcu.attach_target_triple(llvm_mod)
        target_features = ''
        if knobs.compilation.enable_asan:
            target_features = '+xnack'
        llvm.attach_datalayout(llvm_mod, hcu.TARGET_TRIPLE, options.arch, target_features)

        # Set various control constants on the LLVM module so that device
        # libraries can resolve references to them.
        hcu.set_isa_version(llvm_mod, options.arch)
        hcu.set_abi_version(llvm_mod, 500)
        hcu.set_bool_control_constant(llvm_mod, "__oclc_finite_only_opt", False)
        hcu.set_bool_control_constant(llvm_mod, "__oclc_correctly_rounded_sqrt32", True)
        hcu.set_bool_control_constant(llvm_mod, "__oclc_unsafe_math_opt", False)
        hcu.set_bool_control_constant(llvm_mod, "__oclc_wavefrontsize64", options.warp_size == 64)

        # WarpSpecialize Passes would set this attribute
        total_num_warps = src.get_int_attr("ttg.total-num-warps")
        total_num_warps = total_num_warps if total_num_warps is not None else options.num_warps

        # Set kernel attributes first given this may affect later optimizations.
        fns = [fn for fn in llvm_mod.get_functions() if not fn.is_declaration() and fn.name == kernel_name]

        # If wdra is enabled, this attribute is required by the LLVM backend.
        if options.wdra_enabled:
            fns[0].add_fn_attr("hcu-wdra-waves-per-tg", str(total_num_warps))
        # The public kernel should be kernel 0.
        fns[0].set_calling_conv(hcu.CALLING_CONV_AMDGPU_KERNEL)
        fns[0].add_fn_attr("amdgpu-flat-work-group-size", f"1,{options.num_warps*options.warp_size}")
        if "memory-bound-attention" in options.schedule_hint.split(','):
            fns[0].add_fn_attr("amdgpu-sched-strategy", "iterative-ilp")
        fns[0].add_fn_attr("uniform-work-group-size", "true")
        # LLVM HCUGPU backend supports the attribute "hcugpu-waves-per-eu"="<min>[, <max>]".
        # This attribute may be attached to a kernel function definition and is an optimization hint.
        # <min> parameter specifies the requested minimum number of waves per EU, and optional <max> parameter
        # specifies the requested maximum number of waves per EU (must be >= <min> if specified).
        # If <max> is omitted, then there is no restriction on the maximum number of waves per EU other than
        # the one dictated by the hardware for which the kernel is compiled. Passing 0, 0 as <min>, <max>
        # implies the default behavior (no limits).
        # Specifying N, N forces LLVM to focus on a single register count, simplifies some heuristics
        # and may improve scheduling.
        # FIXME: Keep legacy HCU behavior from Triton 3.1.x, need check triton-llvm waves_per_eu {0} or {0, 0} why not eliminate
        if options.waves_per_eu_exact and options.waves_per_eu:
            fns[0].add_fn_attr("amdgpu-waves-per-eu", f"{options.waves_per_eu}, {options.waves_per_eu}")
        else:
            fns[0].add_fn_attr("amdgpu-waves-per-eu", f"{options.waves_per_eu}")
        denormal_mode = "preserve-sign" if options.allow_flush_denorm else "ieee"
        fns[0].add_fn_attr("denormal-fp-math-f32", denormal_mode)
        if knobs.compilation.enable_asan:
            fns[0].add_fn_target_feature("+xnack")
            fns[0].add_fn_asan_attr()

        # Hint the compiler that we'd like the firmware to set the kernel arguments
        # to user SGPRs so that the kernel does not need to s_load its arguments
        # from memory.
        hcu.set_all_fn_arg_inreg(fns[0])
        metadata['use_nvshmem'] = False
        for k in llvm_mod.get_functions():
            if "nvshmem" in k.name and k.is_declaration():
                metadata['use_nvshmem'] = True
                break

        metadata['use_dushmem'] = False
        for k in llvm_mod.get_functions():
            if "dushmem" in k.name and k.is_declaration():
                metadata['use_dushmem'] = True
                break

        link_flagcx(llvm_mod, options.extern_libs, llvm, hcu, options.arch)

        if knobs.compilation.enable_asan:
            default_libdir = Path(__file__).parent / 'lib'
            paths = [
                str(default_libdir / 'asanrtl.bc'),
                str(default_libdir / "ocml.bc"),
                str(default_libdir / "ockl.bc")
            ]
            llvm.link_extern_libs(llvm_mod, paths)
        elif options.extern_libs:
            paths = [
                path for (name, path) in options.extern_libs
                if name != "flagcx" and hcu.need_extern_lib(llvm_mod, name)
            ]
            if len(paths) > 0:
                llvm.link_extern_libs(llvm_mod, paths)

        # if options.rocshmem_device_lib and metadata['use_rocshmem']:
        if metadata['use_nvshmem']:
            default_libdir = Path(__file__).parent / 'lib'
            llvm.link_extern_libs(llvm_mod, [str(default_libdir / "libnvshmem_device.bc")])

        # The handoff protocol must be known before either LLVM transform.
        # A kernel with mixed ring depths has no module-wide schedule.
        slots = metadata.get("fp8_lds_slots", 0)
        prefetch = (options.schedule_hint == "local-prefetch" and metadata.get("fp8_prefetched", False)
                    and slots in (1, 2))
        if prefetch:
            metadata["fp8_protected_loops"] = hcu.add_protect_fp8_prefetch_llvm_pass(fns[0])

        llvm.optimize_module(llvm_mod, llvm.OPTIMIZE_O3, options.arch, '', [], options.enable_fp_fusion)

        # Architectures with architected SGPRs store the workgroup id in ttmp9 (X) and ttmp7 (Y[15:0], Z[31:16]).
        # These attributes are used to determine if Z should be masked out when loading Y. They are inferred during
        # optimize_module from calls to @llvm.amdgcn.workgroup.id.x/y/z(). We cannot rely on this because a
        # dispatch dimensions might be used even if there is no program_id() call for it.
        if hcu.has_architected_sgprs(options.arch):
            fns[0].remove_fn_attr("amdgpu-no-workgroup-id-x")
            fns[0].remove_fn_attr("amdgpu-no-workgroup-id-y")
            fns[0].remove_fn_attr("amdgpu-no-workgroup-id-z")

        if prefetch:
            factor = options.fp8_prefetch_unroll if slots == 2 else 1
            scheduled, unrolled = hcu.add_schedule_fp8_prefetch_llvm_pass(fns[0], factor, slots == 1)
            metadata["fp8_scheduled_loops"] = scheduled
            metadata["fp8_paired_loops"] = unrolled

        # The consumer window has its own LDS wait. It does not require
        # a private operand PHI or a refill in the same basic block.
        if options.arch == "gfx938" and options.warp_size == 64 and (
                options.schedule_hint == "local-prefetch" or src.get_int_attr("ttg.hcu.explicit-ws") is not None):
            metadata["fp8_consumer_loops"] = hcu.add_schedule_fp8_consumer_llvm_pass(fns[0])

        # Keep masked BF16 offsets close to their stores after O3 has
        # exposed the single-use address chains. Preserve the TTGIR layout.
        if (options.fp8_warp_epilogue and options.arch == "gfx938" and options.warp_size == 64 and options.num_ctas == 1
                and not options.wasp_enabled):
            metadata["fp8_store_offsets_sunk"] = hcu.sink_fp8_store_addresses(fns[0])

        if knobs.hcu.scalarize_packed_fops:
            hcu.add_scalarize_packed_fops_llvm_pass(fns[0])

        # Get some metadata
        metadata["shared"] = src.get_int_attr("ttg.shared")
        # Imported IR can reach lowering without the frontend launch options.
        has_grid_barrier = (src.get_operation().get_bool_attr("tle.has_grid_barrier")
                            or src.get_int_attr("tle.grid_barrier_scratch_offset") is not None)
        metadata["launch_cooperative_grid"] = options.launch_cooperative_grid or has_grid_barrier
        metadata["global_scratch_size"] = src.get_int_attr("ttg.global_scratch_memory_size") or 0
        metadata["global_scratch_align"] = src.get_int_attr("ttg.global_scratch_memory_alignment") or 1
        metadata["profile_scratch_size"] = src.get_int_attr("ttg.profile_scratch_memory_size") or 0
        metadata["profile_scratch_align"] = src.get_int_attr("ttg.profile_scratch_memory_alignment") or 1

        hcu.cleanup_bitcode_metadata(llvm_mod)
        # Disable inlining of print related functions,
        # because inlining of these function could slow down compilation significantly
        hcu.disable_print_inline(llvm_mod)
        return str(llvm_mod)

    ## TODO: [HCU] integrate with rocshmem
    @staticmethod
    def make_amdgcn(src, metadata, options):
        # Find kernel names (there should only be one)
        # We get the name at the last possible step to accommodate `triton.compile`
        # on user-provided LLVM
        names = re.findall(r"define amdgpu_kernel void @([a-zA-Z_][a-zA-Z0-9_]*)", src)
        assert len(names) == 1
        metadata["name"] = names[0]
        # llvm -> hsaco
        flags = []
        # The sink-insts-to-avoid-spills flag asks LLVM backend to sink instructions
        # into loops to avoid register spills in the MachineSinking pass, while it
        # can also lead to regression in some cases. But from current observation,
        # the regression is not significant. It would be better to have some heuristics.
        if options.schedule_hint == 'attention':
            # `flags` reaches clang, not llvm.translate_to_asm, so the LLVM flag
            # needs the -mllvm prefix the other entries in _get_clang_args use.
            flags.append('-mllvm=-sink-insts-to-avoid-spills')
        # features = '-real-true16' if 'gfx11' in options.arch else ''
        # amdgcn = llvm.translate_to_asm(src, hcu.TARGET_TRIPLE, options.arch, features, flags, options.enable_fp_fusion,
        #                                False)
        kernel_ir = str(src)
        # DTK's clang-18 does not parse the `errnomem` argument attribute that
        # a newer LLVM emits on memory intrinsics.
        kernel_ir = re.sub(r",\s*errnomem:\s*\w+", "", kernel_ir)
        # Prefer dcc for tle.raw when IR has no buffer.rsrc (dcc rejects that intrinsic).
        # dcc also cannot assemble the HCU-specific intrinsics (`llvm.hcu.*`) a raw
        # region emits, so those go to clang.
        # Path follows FlagTree/DTK layout: {ROCM_PATH|/opt/dtk}/dcc/bin/dcc
        dcc = Path(HIPBackend.path_to_rocm()) / "dcc" / "bin" / "dcc"
        use_dcc = (bool(metadata.get("hcu_tle_raw")) and dcc.is_file()
                   and "llvm.amdgcn.make.buffer.rsrc" not in kernel_ir and "llvm.hcu." not in kernel_ir)
        metadata["hcu_raw_dcc"] = use_dcc
        try:
            with tempfile.NamedTemporaryFile(mode='w', suffix=".ll", delete=False) as f:
                llir_file = f.name
                f.write(kernel_ir)

            asm_file = tempfile.mktemp(suffix=".amdgcn")
            # dcc or aillvm clang: both drive llir -> .s
            asm_compiler = str(dcc) if use_dcc else HIPBackend.path_to_rocm_clang()
            asm_args = (["-target", hcu.TARGET_TRIPLE, f"-mcpu={options.arch}", "-O3"]
                        if use_dcc else HIPBackend._get_clang_args(metadata, options) + flags)
            if metadata.get("hcu_tle_raw"):
                # The cluster-lds pass regroups the LDS reads a raw region
                # places by hand, moving `lgkmcnt` waits onto the critical path.
                asm_args = [a for a in asm_args if "disable-cluster-lds-memops" not in a]

            # Fixme: link it before run llvm.optimize_module()
            if metadata['use_dushmem']:
                from triton.experimental.tle.raw.hcu.dushmem import resolve_dushmem_device_bitcode
                linked_file = tempfile.mktemp(suffix="_linked.bc")
                bitcode = resolve_dushmem_device_bitcode(arch=options.arch)
                llvm_link = str(HIPBackend.path_to_rocm_llvm() / "bin" / "llvm-link")
                link_command = [
                    llvm_link,
                    llir_file,
                    bitcode,
                    "-o",
                    linked_file,
                ]
                subprocess.run(link_command, check=True, capture_output=True, text=True)
                llir_file = linked_file

            # Compile to ASM; if dcc fails, retry with aillvm.
            asm_command = [asm_compiler] + asm_args + [llir_file, "-S", "-o", asm_file]
            result = subprocess.run(asm_command, capture_output=True, text=True)
            if result.returncode != 0 and use_dcc:
                print(f"[hcu_raw_dcc] dcc failed; falling back to aillvm\n{result.stderr}", flush=True)
                metadata["hcu_raw_dcc"] = False
                asm_command = ([HIPBackend.path_to_rocm_clang()] + HIPBackend._get_clang_args(metadata, options) +
                               flags + [llir_file, "-S", "-o", asm_file])
                result = subprocess.run(asm_command, check=True, capture_output=True, text=True)
            elif result.returncode != 0:
                raise subprocess.CalledProcessError(result.returncode, asm_command, result.stdout, result.stderr)
            if options.wdra_enabled:
                print(result.stdout + result.stderr, flush=True)

            with open(asm_file, "r") as fd_out:
                amdgcn = fd_out.read()

        except subprocess.CalledProcessError as e:
            print(f"Compilation failed: {e.stderr}")
            raise HSACOError(f"Compilation failed: {e.stderr}") from e
        except IOError as e:
            print(f"File operation failed: {str(e)}")
            raise HSACOError(f"File operation failed: {str(e)}") from e
        finally:
            # Clean up temporary files
            for file in [llir_file, asm_file]:
                if os.path.exists(file):
                    os.remove(file)
        if "fp8_pipeline_fallback" in metadata:
            metadata.setdefault("fp8_protected_loops", 0)
            metadata.setdefault("fp8_scheduled_loops", 0)
            metadata.setdefault("fp8_paired_loops", 0)
            metadata["fp8_schedule_hints"] = src.count("call void @llvm.amdgcn.sched.group.barrier")
            metadata["fp8_matrix_reads"] = amdgcn.count("ds_read_m32x32_b8")
            for name in ("vgpr_count", "vgpr_spill_count", "sgpr_spill_count"):
                field = re.search(r"\." + name + r":\s+(\d+)", amdgcn)
                metadata["hcu_" + name] = int(field[1]) if field else None
            if options.fp8_prefetch_unroll > 1 and not metadata["fp8_paired_loops"]:
                metadata["fp8_pipeline_fallback"] = ",".join(
                    filter(None, (metadata["fp8_pipeline_fallback"], "unroll:no_eligible_scheduled_loop")))
        if knobs.hcu.dump_amdgcn:
            print("// -----// HCUGCN Dump //----- //")
            print(amdgcn)
        return amdgcn

    @staticmethod
    def make_hsaco(src, metadata, options):
        # target_features = ''
        # if knobs.compilation.enable_asan:
        #     target_features = '+xnack'
        # hsaco = hcu.assemble_amdgcn(src, options.arch, target_features)
        try:
            with tempfile.NamedTemporaryFile(mode='w', suffix=".s", delete=False) as f:
                asm_file = f.name
                f.write(str(src))

            hsaco_file = tempfile.mktemp(suffix=".hsaco")

            clang_path = HIPBackend.path_to_rocm_clang()
            clang_args = HIPBackend._get_clang_args(metadata, options)
            clang_args = _retarget_clang_args(clang_args, str(src))

            # Linked device libraries can make the emitted assembly require
            # explicit target-ID features (for example sramecc+). Assemble with
            # that exact ID, rather than dropping features from the directive.
            target = re.search(r'^\s*\.amdgcn_target\s+"([^"]+)"', src, re.MULTILINE)
            if target is not None:
                prefix = hcu.TARGET_TRIPLE + "--"
                target_id = target.group(1)
                if not target_id.startswith(prefix):
                    raise HSACOError(f"Unexpected assembly target: {target_id}")
                target_id = target_id[len(prefix):]
                if target_id.split(":", 1)[0] != options.arch.split(":", 1)[0]:
                    raise HSACOError(f"Assembly targets {target_id}, but the kernel targets {options.arch}")
                clang_args = [f"-mcpu={target_id}" if arg.startswith("-mcpu=") else arg for arg in clang_args]

            # Compile to HSACO
            hsaco_command = [clang_path] + clang_args + ["-x", "assembler", asm_file, "-o", hsaco_file]
            subprocess.run(hsaco_command, check=True, capture_output=True, text=True)

            with open(hsaco_file, "rb") as fd_out:
                ret = fd_out.read()

        except subprocess.CalledProcessError as e:
            print(f"Compilation failed: {e.stderr}")
            raise HSACOError(f"Compilation failed: {e.stderr}") from e
        except IOError as e:
            print(f"File operation failed: {str(e)}")
            raise HSACOError(f"File operation failed: {str(e)}") from e

        return ret

    def add_stages(self, stages, options, language):
        if language == Language.TRITON:
            stages["ttir"] = lambda src, metadata: self.make_ttir(src, metadata, options)
            stages["ttgir"] = lambda src, metadata: self.make_ttgir(src, metadata, options)
        elif language == Language.GLUON:
            stages["ttgir"] = lambda src, metadata: self.gluon_to_ttgir(src, metadata, options)
        stages["llir"] = lambda src, metadata: self.make_llir(src, metadata, options)
        stages["amdgcn"] = lambda src, metadata: self.make_amdgcn(src, metadata, options)
        stages["hsaco"] = lambda src, metadata: self.make_hsaco(src, metadata, options)
        if knobs.runtime.add_stages_inspection_hook is not None:
            knobs.runtime.add_stages_inspection_hook(self, stages, options, language, None)

    @functools.lru_cache()
    def hash(self):
        version = subprocess.check_output([HIPBackend.path_to_rocm_clang(), "--version"], encoding='utf-8')
        from triton.experimental.tle.language import core as tle_core
        from triton.language import core, standard
        from triton.language.semantic import TritonSemantic
        from triton.runtime.driver import DriverConfig
        from triton.language.extra.hip import utils

        # Include actual bound providers, including spec overlays and runtime
        # driver sources outside the compiler/language package scan.
        providers = (inspect.unwrap(core.dot), TritonSemantic.dot, standard, DriverConfig, utils, tle_core)
        sources = hashlib.sha256()
        for provider in providers:
            sources.update(Path(inspect.getfile(provider)).read_bytes())
        return f'{version}-{self.target}-{sources.hexdigest()}'
