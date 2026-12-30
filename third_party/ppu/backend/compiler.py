# Copyright (c) 2026 T-Head Semiconductor Co., Ltd. All rights reserved.
#
# Permission is hereby granted, free of charge, to any person obtaining
# a copy of this software and associated documentation files
# (the "Software"), to deal in the Software without restriction,
# including without limitation the rights to use, copy, modify, merge,
# publish, distribute, sublicense, and/or sell copies of the Software,
# and to permit persons to whom the Software is furnished to do so,
# subject to the following conditions:
#
# The above copyright notice and this permission notice shall be
# included in all copies or substantial portions of the Software.
#
# THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND,
# EXPRESS OR IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF
# MERCHANTABILITY, FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT.
# IN NO EVENT SHALL THE AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY
# CLAIM, DAMAGES OR OTHER LIABILITY, WHETHER IN AN ACTION OF CONTRACT,
# TORT OR OTHERWISE, ARISING FROM, OUT OF OR IN CONNECTION WITH THE
# SOFTWARE OR THE USE OR OTHER DEALINGS IN THE SOFTWARE.

from triton.backends.compiler import BaseBackend, DotCap, DotSupport, GPUTarget, Language
from triton._C.libtriton import ir, passes, llvm, ppu
from triton._common_ir import ENABLED as COMMON_IR_ENABLED
try:
    from triton._C.libtriton import tle
except ImportError:
    tle = None
from triton import knobs
from .distributed import Distributed

from dataclasses import dataclass
import functools
from typing import Any, Dict, Tuple, Optional
from types import ModuleType
import hashlib
import re
import time
import tempfile
import os
import subprocess
from pathlib import Path

# TLE ops the PPU backend has no lowering for, mapped to the TLE API that emits
# them. Checked on the frontend-emitted TTIR so the error names the API the user
# called instead of surfacing as an opaque MLIR legalization failure much later.
PPU_UNSUPPORTED_TLE_OPS = {}

# Remote pointers are lowered for intra-node device space and, for plain
# GET/PUT only, inter-node node space.  Node transfers use the FlagCX
# proxy/FIFO transport; the BAREX adaptor has no remote atomic, so node-space
# signal/notification stays gated and completion follows the TLE caller-side
# signal/wait or transport synchronization contract.  Cluster and chiplet
# spaces have no PPU semantics.
PPU_SUPPORTED_REMOTE_SPACES = {"device", "node"}
PPU_FLAGCX_COOP_BLOCK = 2

# FlagCX team barriers are supported for device and single-node world spaces;
# grid/grid_axis use the global-scratch barrier.  Cluster and submesh barriers
# stay gated.
PPU_SUPPORTED_BARRIER_SPACES = {"device", "world"}
PPU_GRID_BARRIER_KINDS = {"grid", "grid_axis"}
# Mirrors create_dist_tensor(): 8 intra/inter barriers and 4 network contexts.
PPU_FLAGCX_BARRIER_COUNT = 8
PPU_FLAGCX_CONTEXT_COUNT = 4
# Bump when the TLE capability policy changes.  The gate runs after Triton's
# compile-cache lookup, so this token must participate in HGGCOptions.hash()
# or a kernel cached under an older policy would bypass the new gate.
PPU_TLE_GATE_VERSION = 4


def _runtime_is_multi_node() -> bool:
    try:
        world = int(os.environ.get("WORLD_SIZE", "0") or 0)
        local = int(os.environ.get("LOCAL_WORLD_SIZE", "0") or 0)
    except ValueError:
        return False
    # world <= 1 is compile-only or a single rank: world space is single-node.
    if world <= 1:
        return False
    # A multi-rank runtime that does not publish LOCAL_WORLD_SIZE cannot be
    # proven single-node, so treat world space as multi-node/UNVERIFIED.
    if local <= 0:
        return True
    return world != local


def reject_unsupported_tle(mod, multi_node=None, num_warps=None, num_ctas=1, cooperative_grid=False):
    if multi_node is None:
        multi_node = _runtime_is_multi_node()
    features = set()
    uses_grid_barrier = False

    # mod.walk takes a void callback and cannot be interrupted from Python, so
    # collect during the walk and report every unsupported feature at once.
    def visit(op):
        nonlocal uses_grid_barrier
        name = op.get_name()
        if name == "tle.remote_pointers":
            space = op.get_str_attr("space")
            if space not in PPU_SUPPORTED_REMOTE_SPACES:
                features.add(f"tle.remote(space={space!r})")
                return
            if not Distributed().is_available:
                features.add(f"tle.remote(space={space!r}) (FlagCX disabled)")
                return
            # Node space and device-space copy mode are transfer markers that
            # lower to fused remote_put/remote_get; direct device pointers do
            # not carry context_id/coop_kind.
            context_id = op.get_int_attr("context_id")
            is_transfer = space == "node" or (space == "device" and context_id is not None)
            if is_transfer:
                # BAREX has no remote atomic (iputSignal is NULL), so only
                # plain GET/PUT are available.
                if context_id is None or not 0 <= context_id < PPU_FLAGCX_CONTEXT_COUNT:
                    features.add(f"tle.remote(space={space!r}, context_id={context_id})")
                # The fused copy is one contiguous range per call, which is
                # what the BLOCK-cooperative FlagCX put/get implements.  Thread
                # or warp cooperation would enqueue the same range once per
                # thread/warp and duplicate the transfer.
                coop_kind = op.get_int_attr("coop_kind")
                if coop_kind != PPU_FLAGCX_COOP_BLOCK:
                    features.add(f"tle.remote(space={space!r}, coop_kind={coop_kind}) "
                                 "(only 'block' is supported)")
            return
        if name == "tle.distributed_barrier":
            space = op.get_str_attr("space")
            group_kind = op.get_str_attr("group_kind")
            if group_kind in PPU_GRID_BARRIER_KINDS:
                # Grid barriers use the per-launch global scratch counter.  The
                # mesh-driven frontend sets launch_cooperative_grid while
                # building TTIR; reject a hand-written IR that skips it, since
                # a non-resident grid can deadlock.
                if space is not None:
                    features.add(f"tle.distributed_barrier(space={space!r}, group_kind={group_kind!r})")
                elif num_ctas != 1:
                    features.add(
                        f"tle.distributed_barrier(group_kind={group_kind!r}) requires num_ctas=1, got {num_ctas}")
                elif not cooperative_grid:
                    features.add(f"tle.distributed_barrier(group_kind={group_kind!r}) requires launch_cooperative_grid")
                else:
                    uses_grid_barrier = True
                return
            if not Distributed().is_available:
                features.add("tle.distributed_barrier (FlagCX disabled)")
            elif space not in PPU_SUPPORTED_BARRIER_SPACES:
                features.add(f"tle.distributed_barrier(space={space!r})")
            elif space == "world" and multi_node:
                features.add("tle.distributed_barrier(space='world') on multi-node")
            else:
                if group_kind is not None and group_kind not in ("thread", "warp", "block"):
                    features.add(f"tle.distributed_barrier(group_kind={group_kind!r})")
                # FlagCX barrier indices share one epoch slot per rank, so a
                # thread-group call must be made by exactly one thread and a
                # warp-group call by exactly one warp.  TLE has no thread-id
                # mask in this phase; a one-warp CTA is the only provable warp
                # grouping.  Thread-group runtime use is UNVERIFIED.
                elif group_kind == "thread":
                    features.add("tle.distributed_barrier(group_kind='thread') is UNVERIFIED "
                                 "(one-thread masking is unavailable)")
                elif group_kind == "warp" and num_warps != 1:
                    features.add(f"tle.distributed_barrier(group_kind='warp') requires num_warps=1, got {num_warps}")
                # The world/inter net barrier signals peers with non-idempotent
                # signal increments and a shared shadow counter that is not
                # atomically updated.  Only a block-wide cooperative keeps one
                # waiter per peer and lockstep rounds; warp is UNVERIFIED.
                elif space == "world" and group_kind not in (None, "block"):
                    features.add(f"tle.distributed_barrier(space='world', group_kind={group_kind!r}) is UNVERIFIED")
                index = op.get_int_attr("barrier_index")
                if index is not None and not 0 <= index < PPU_FLAGCX_BARRIER_COUNT:
                    features.add(f"tle.distributed_barrier(index={index})")
                context_id = op.get_int_attr("context_id")
                if context_id is not None and not 0 <= context_id < PPU_FLAGCX_CONTEXT_COUNT:
                    features.add(f"tle.distributed_barrier(context_id={context_id})")
            return
        if name == "tle.signal":
            if not Distributed().is_available:
                features.add("tle.signal (FlagCX disabled)")
            team_kind = op.get_int_attr("team_kind")
            if team_kind == 1:  # FlagCXTeamKind::INTER
                features.add("tle.signal(space='inter')")
            elif team_kind == 2 and multi_node:  # WORLD
                features.add("tle.signal(space='world') on multi-node")
            context_id = op.get_int_attr("context_id")
            if context_id is not None and not 0 <= context_id < PPU_FLAGCX_CONTEXT_COUNT:
                features.add(f"tle.signal(context_id={context_id})")
            return
        if name == "tle.signal_wait":
            if not Distributed().is_available:
                features.add("tle.signal_wait (FlagCX disabled)")
            context_id = op.get_int_attr("context_id")
            if context_id is not None and not 0 <= context_id < PPU_FLAGCX_CONTEXT_COUNT:
                features.add(f"tle.signal_wait(context_id={context_id})")
            return
        feature = PPU_UNSUPPORTED_TLE_OPS.get(name)
        if feature is not None:
            features.add(feature)
        # PPU has hardware named barriers but no mbarrier: barrier_wait/arrive
        # without phaseIdx are supported, the phased forms are not, nor is a
        # descriptor copy that signals an mbarrier on completion. A barrier
        # allocated with init=READY or expect_bytes has only mbarrier forms: the
        # frontend refuses them for a named wait or arrive, and a phased one is
        # reported here.
        if name in ("tle.barrier.wait", "tle.barrier.arrive") and op.get_str_attr("backend") == "mbarrier":
            features.add("tle.gpu.barrier_" + name.split(".")[-1] + "(phaseIdx=...)")
        if name == "ttg.tma_copy":
            # Operands: descriptor, buffer, coordinates and, with a completion
            # barrier, the barrier: a second shared-memory descriptor.
            memdescs = sum(
                str(op.get_operand(i).get_type()).startswith("!ttg.memdesc") for i in range(op.get_num_operands()))
            if memdescs > 1:
                features.add("tle.gpu.copy(barrier=...)")

    mod.walk(visit)
    if features:
        raise NotImplementedError("unsupported TLE feature on the 'ppu' backend: " + ", ".join(sorted(features)))
    return uses_grid_barrier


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


# Whole-byte dtypes the AIU bulk copy moves (1/2/4-byte elements, .b8/.b16/.b32)
_MOVEMENT_DTYPES = ("fp8e4nv", "fp8e5", "fp8e4b15", "int8", "uint8", "int16", "uint16", "int32", "uint32", "fp16",
                    "bf16", "fp32")

# fp8e4b15 is upcast to f16 by the common semantic layer before resolve_dot
# runs (upstream legacy behavior), so it never reaches these rules
_FP8_DOT_DTYPES = ("fp8e4nv", "fp8e5")
_NATIVE_SAME_TYPE_DOT_DTYPES = ("fp16", "bf16", "fp32", "fp64")


def _product_name(capability: int) -> str:
    return "PPU 810E (cap80)" if capability == 80 else f"PPU (cap{capability})"


def _make_resolve_dot(capability: int):
    """resolve_dot rule: INT8xINT8->INT32 is native; FP8 dot is native
    from cap89, and a preserved FP16-promotion path (NON_NATIVE) below;
    every other combination is a compile-time error."""
    product = _product_name(capability)

    def resolve_dot(a_dtype, b_dtype, acc_dtype, M, N, K):
        if a_dtype == "int8" and b_dtype == "int8":
            return DotCap(DotSupport.NATIVE)
        if a_dtype in _FP8_DOT_DTYPES and b_dtype in _FP8_DOT_DTYPES:
            if capability >= 89:
                return DotCap(DotSupport.NATIVE)
            return DotCap(DotSupport.NON_NATIVE, diag=f"FP8 dot on {product} is not native: "
                          "non-native FP16 promotion path (native=false)")
        if a_dtype == b_dtype and a_dtype in _NATIVE_SAME_TYPE_DOT_DTYPES:
            return DotCap(DotSupport.NATIVE)
        return DotCap(
            DotSupport.UNSUPPORTED, diag=f"tl.dot: {a_dtype} x {b_dtype} is not supported on {product}; "
            "native alternatives: int8 / fp16 / bf16 / fp32 / fp64 dot")

    return resolve_dot


def _make_resolve_dot_scaled(capability: int):
    """resolve_dot_scaled rule: cap89 has a native scaled-MMA path for
    mxfp4 x mxfp4 (ScaledBlockedToMMAv2 only matches e2m1 on both sides);
    everything else decomposes to a promoted fp16/bf16 dot and is declared
    NON_NATIVE with a compile-time warning."""
    product = _product_name(capability)

    def resolve_dot_scaled(lhs_format, rhs_format):
        if capability >= 89 and lhs_format == rhs_format == "e2m1":
            return DotCap(DotSupport.NATIVE)
        return DotCap(
            DotSupport.NON_NATIVE, diag=f"tl.dot_scaled ({lhs_format} x {rhs_format}) on {product} is not native: "
            "decomposed to a promoted fp16/bf16 dot (native=false)")

    return resolve_dot_scaled


def get_irformatter():
    binary = "llvm-irformatter"
    paths = [
        os.environ.get("TRITON_IR_FORMATTER_PATH", ""),
        os.path.join(os.path.dirname(__file__), "bin", binary),
        os.path.join(os.environ.get("PPU_SDK"), "bin", binary)
    ]
    for bin in paths:
        if os.path.exists(bin) and os.path.isfile(bin):
            return bin
    raise RuntimeError("Cannot find irformatter")


@functools.lru_cache()
def get_ppu_llc():
    binary = "ppu-llc"
    paths = [
        os.environ.get("TRITON_PPU_LLC_PATH", ""),
        os.path.join(os.path.dirname(__file__), "bin", binary),
        os.path.join(os.environ.get("PPU_SDK"), "bin", binary)
    ]
    for bin in paths:
        if os.path.exists(bin) and os.path.isfile(bin):
            return bin
    raise RuntimeError("Cannot find ppu-llc")


@functools.lru_cache()
def get_ppu_llc_version():
    version = subprocess.run([get_ppu_llc(), "--version"], check=False, capture_output=True, text=True).stdout
    return version


@functools.lru_cache(maxsize=64)
def _file_hash_cached(path, mtime_ns, size, inode):
    with open(path, "rb") as f:
        return hashlib.sha256(f.read()).hexdigest()


def file_hash(path):
    # Key the cache on file identity/stat instead of path alone: rebuilding a
    # FlagCX bitcode in place must change HGGCOptions.hash() and invalidate
    # the Triton compile cache within a long-running process.
    stat = os.stat(path)
    # Filesystems may expose a coarser timestamp than a same-size in-place
    # rewrite.  Do not trust the stat-keyed cache for a file that was just
    # modified; stable installed artifacts (libdevice, FlagCX bitcode) still
    # avoid re-hashing on every compile.
    if stat.st_mtime_ns >= time.time_ns() - 10_000_000_000:
        with open(os.path.realpath(path), "rb") as f:
            return hashlib.sha256(f.read()).hexdigest()
    return _file_hash_cached(os.path.realpath(path), stat.st_mtime_ns, stat.st_size, stat.st_ino)


def sm_arch_from_capability(capability: int):
    return f"sm_{capability}"


def llir_get_kernel_name(llir: str) -> str:
    '''
    Get kernel name from LLIR code.
    This Kernel name is required when launching the kernel.
    '''
    assert llir
    # Prefer functions with an explicit calling-convention kernel marker
    # (e.g. "ptx_kernel") over plain "define void @..." — TLE-Raw DSL
    # regions emit helper functions as plain "define void @edsl(...)" that
    # would otherwise shadow the real kernel entry point.
    for line in llir.split('\n'):
        line = line.strip()
        if re.match(r'define \w+_kernel void @', line):
            return line.split('(')[0].split('@')[1]
    for line in llir.split('\n'):
        line = line.strip()
        if line.startswith('define void @'):
            return line.split('(')[0][13:]


@dataclass(frozen=True)
class HGGCOptions:
    num_warps: int = 4
    num_ctas: int = 1
    num_stages: int = 3
    warp_size: int = 32
    # maxnreg corresponds to the tix parameter .maxnreg, which controls the
    # maximum number of 32-bit registers used by one thread.
    maxnreg: Optional[int] = None
    ppu_llc_options: Optional[str] = knobs.ppu.ppu_llc_options
    ir_override: Optional[str] = None  # filename of a user-defined IR (*.{ttir|ttgir|llir|tix})
    enable_fp_fusion: bool = True
    enable_reflect_ftz: bool = True  # ftz in libdevice
    launch_cooperative_grid: bool = False
    launch_pdl: bool = False
    supported_fp8_dtypes: Tuple[str] = ("fp8e5", "fp8e4b15")
    supported_fp8_cast_dtypes: Tuple[str] = ()
    custom_cast_fp8_dtypes: Tuple[str] = ("fp8e4b15", )
    async_copy_dtypes: Tuple[str] = ()
    descriptor_dtypes: Tuple[str] = ()
    deprecated_fp8_dot_operand_dtypes: Tuple[str] = ()
    default_dot_input_precision: str = "tf32"
    allowed_dot_input_precisions: Tuple[str] = ("tf32", "tf32x3", "ieee", 'bf16x3', 'bf16x6')
    max_num_imprecise_acc_default: bool = None
    extern_libs: dict = None
    debug: bool = False
    backend_name: str = 'ppu'
    sanitize_overflow: bool = True
    arch: str = None
    instrumentation_mode: str = ""
    # Runtime topology participates in the cache key so a world-space kernel
    # compiled on a single node is never reused on a multi-node launch.
    dist_multi_node: bool = False
    tle_gate_version: int = PPU_TLE_GATE_VERSION
    # flagtree pipeline enhance: per-kernel switches of the pipelining fixes
    # (both subject to FLAGTREE_PIPELINE_ENHANCE); they can be set from a
    # triton.Config like num_stages.
    # Prefetch the index loads of indirect loads too (the upstream rule). With
    # False the index loads (page table, token ids) stay synchronous and the
    # data loads get the whole prefetch depth num_stages - 1.
    pipeline_index_prefetch: bool = True
    # Merge the loads a loop reads in several layouts: "all" merges a group
    # only when every copy is prefetched, "any" also when some copies are
    # synchronous, "off" disables the merge.
    pipeline_merge_loads: str = "all"

    def __post_init__(self):
        # begin flagtree pipeline enhance
        if self.pipeline_merge_loads not in ("off", "all", "any"):
            raise ValueError(f"pipeline_merge_loads must be 'off', 'all' or 'any', "
                             f"got {self.pipeline_merge_loads!r}")
        # end flagtree pipeline enhance
        default_libdir = Path(__file__).parent / 'lib'
        extern_libs = {} if self.extern_libs is None else dict(self.extern_libs)
        if not extern_libs.get('libdevice', None):
            extern_libs['libdevice'] = knobs.ppu.libdevice_path or str(default_libdir / 'libdevice.ppu.bc')
        # FlagCX Device IR bitcode, discovered from the PPU backend-local
        # checkout.  Distributed() returns {} when the dependency is disabled
        # or not installed, keeping ordinary kernels free of this library.
        extern_libs.update(Distributed().get_extern_libs())

        object.__setattr__(self, 'extern_libs', tuple(extern_libs.items()))
        object.__setattr__(self, 'dist_multi_node', _runtime_is_multi_node())
        object.__setattr__(self, 'tle_gate_version', PPU_TLE_GATE_VERSION)
        assert self.num_warps > 0 and (self.num_warps & (self.num_warps - 1)) == 0, \
               "num_warps must be a power of 2"

    def hash(self):
        hash_dict = dict(self.__dict__)
        hash_dict["extern_libs"] = tuple((k, file_hash(v)) for k, v in sorted(hash_dict["extern_libs"]))
        key = "_".join([f"{name}-{val}" for name, val in sorted(hash_dict.items())])
        return hashlib.sha256(key.encode("utf-8")).hexdigest()


class PPUBackend(BaseBackend):
    instrumentation = None

    @staticmethod
    def supports_target(target: GPUTarget):
        return target.backend == "cuda"

    # A TLE descriptor copy becomes a bounds-checked pointer copy on PPU (no
    # TMA unit). The cache key records what makes it a vectorized cp.async: a
    # 16-byte aligned base, and the dimensions whose extent is a multiple of
    # 16 elements, whose bounds mask is then constant over every vector. The
    # padding is a kernel argument; a copy to shared memory traps on NaN
    # padding (tritonppu-tle-zero-pad-descriptor-copies), a descriptor load keeps it.
    @staticmethod
    def get_tensor_descriptor_specialization(arg):
        # A fake tensor has no storage to be aligned (TensorDescriptor skips it too).
        fake = type(arg.base).__name__ in ("FakeTensor", "FunctionalTensor")
        bits = int(not fake and arg.base.data_ptr() % 16 == 0)
        for dim, extent in enumerate(arg.shape):
            if extent % 16 == 0:
                bits |= 2 << dim
        return f"ppuD{bits}"

    @staticmethod
    def parse_attr(desc):
        if desc.startswith("ppuD"):
            return [["ppu.tensordesc_divisibility", int(desc[4:])]]
        return BaseBackend.parse_attr(desc)

    def _parse_arch(self, arch):
        pattern = r"^sm(\d+)$"
        match = re.fullmatch(pattern, arch)
        if not match:
            raise ValueError(f"TRITON_OVERRIDE_ARCH must have the form {pattern}")
        return int(match.group(1))

    def get_target_name(self, options) -> str:
        capability = self._parse_arch(options.arch)
        return f"ppu:{capability}"

    def __init__(self, target: GPUTarget) -> None:
        super().__init__(target)
        self.binary_ext = "hgbin"

    def parse_options(self, opts) -> Any:
        # Enable debug mode for ConSan, so device-side assertions are not optimized out
        if "instrumentation_mode" in opts and opts["instrumentation_mode"] == "consan":
            opts["debug"] = True

        args = {'arch': knobs.runtime.override_arch or f"sm{self.target.arch}"}
        args.update({k: opts[k] for k in HGGCOptions.__dataclass_fields__.keys() if k in opts if opts[k] is not None})
        capability = int(self._parse_arch(args["arch"]))

        if args.get("num_ctas", 1) > 1 and capability < 90:
            raise ValueError((f"num_ctas > 1 requires SM90+. "
                              f"Current target is sm_{capability}. This configuration will fail. "
                              f"Please set num_ctas=1 or target an SM90+ GPU."))

        # cap80-88 have no e4m3 cvt instructions, so fp8e4nv is only usable there through
        # the software cast; with FLAGTREE_LOW_PRECISION_FLOAT=0 it stays cap89+ as upstream
        sw_e4nv_cast = knobs.language.low_precision_float and 80 <= capability < 89

        if "supported_fp8_dtypes" not in args:
            supported_fp8_dtypes = set(HGGCOptions.supported_fp8_dtypes)
            if capability >= 89 or sw_e4nv_cast:
                # E4M3FN: cast is native from cap89, software on cap80
                supported_fp8_dtypes.add("fp8e4nv")
            args["supported_fp8_dtypes"] = tuple(sorted(supported_fp8_dtypes))

        if "supported_fp8_cast_dtypes" not in args:
            # every declared fp8 dtype has a hardware or software cast lowering
            args["supported_fp8_cast_dtypes"] = args["supported_fp8_dtypes"]

        if "custom_cast_fp8_dtypes" not in args:
            # fp8e4nv joins fp8e4b15 on the software cast path below cap89
            args["custom_cast_fp8_dtypes"] = ("fp8e4b15", "fp8e4nv") if sw_e4nv_cast else ("fp8e4b15", )

        if "async_copy_dtypes" not in args:
            args["async_copy_dtypes"] = _MOVEMENT_DTYPES
        if "descriptor_dtypes" not in args:
            args["descriptor_dtypes"] = _MOVEMENT_DTYPES

        if "deprecated_fp8_dot_operand_dtypes" not in args:
            if capability >= 90:
                args["deprecated_fp8_dot_operand_dtypes"] = ("fp8e4b15", )

        if "enable_fp_fusion" not in args:
            args["enable_fp_fusion"] = knobs.language.default_fp_fusion

        args["max_num_imprecise_acc_default"] = 2**30 if capability == 90 else 0

        return HGGCOptions(**args)

    def pack_metadata(self, metadata):
        return (
            metadata.num_warps,
            metadata.num_ctas,
            metadata.shared,
            int(getattr(metadata, "tle_zero_global_scratch", False)),
            int(getattr(metadata, "global_scratch_size", 0) or 0),
        )

    def get_codegen_implementation(self, options):
        import triton.language.extra.ppu as ppu
        capability = int(self._parse_arch(options.arch))
        sw_cast = "fp8e4nv" in options.custom_cast_fp8_dtypes
        codegen_fns = {
            "convert_custom_types": ppu.convert_custom_float8_sub89 if sw_cast else ppu.convert_custom_float8,
            "min_dot_size": min_dot_size(self.target),
        }
        # without the resolve_dot contract the semantic layer keeps the upstream dot dtype rules
        if knobs.language.low_precision_float:
            codegen_fns["resolve_dot"] = _make_resolve_dot(capability)
            codegen_fns["resolve_dot_scaled"] = _make_resolve_dot_scaled(capability)
        return codegen_fns

    def get_module_map(self) -> Dict[str, ModuleType]:
        from triton.language.extra.ppu import libdevice
        return {"triton.language.extra.libdevice": libdevice}

    def load_dialects(self, ctx):
        ppu.load_dialects(ctx)
        if COMMON_IR_ENABLED:
            tle.load_tile_dialects(ctx)
        if PPUBackend.instrumentation:
            PPUBackend.instrumentation.load_dialects(ctx)

    @staticmethod
    def make_ttir(mod, metadata, opt, capability):
        uses_grid_barrier = reject_unsupported_tle(mod, opt.dist_multi_node, opt.num_warps, opt.num_ctas,
                                                   opt.launch_cooperative_grid)
        # The TLE frontend sets launch_cooperative_grid while building TTIR,
        # after compile() snapshots options into metadata.  Re-publish it here
        # so the launcher actually uses HG_LAUNCH_ATTRIBUTE_COOPERATIVE.
        metadata["launch_cooperative_grid"] = opt.launch_cooperative_grid
        # The grid barrier's sense-reversing counter requires a zeroed global
        # scratch.  Flag it so the launcher can memset the per-launch buffer.
        metadata["tle_zero_global_scratch"] = uses_grid_barrier
        pm = ir.pass_manager(mod.context)
        pm.enable_debug()
        passes.common.add_inliner(pm)
        if COMMON_IR_ENABLED:
            tle.passes.commonir.add_to_ttgir(pm, capability >= 80)
        ppu.passes.ttppugpuir.add_tle_lower_tma_copy(pm)
        ppu.passes.ttppugpuir.add_tle_promote_async_load_to_aiu(pm)
        passes.ttir.add_rewrite_tensor_pointer(pm)
        # PPU has no TMA unit at any capability: descriptors always become
        # pointers, and the descriptor copies lowered above become zero-padded
        # pointer loads.
        passes.ttir.add_rewrite_tensor_descriptor_to_pointer(pm)
        ppu.passes.ttppugpuir.add_tle_zero_pad_descriptor_copies(pm)
        passes.common.add_canonicalizer(pm)
        passes.ttir.add_combine(pm)
        passes.ttir.add_reorder_broadcast(pm)
        passes.common.add_cse(pm)
        passes.common.add_symbol_dce(pm)
        passes.ttir.add_loop_vectorize(pm)
        passes.ttir.add_loop_unroll(pm)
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
        if tle is not None:
            # Fuse remote transfer copies before conversion so pointer
            # provenance still refers to the original argument ordinals.
            tle.passes.add_fuse_remote_transfers(pm)
        passes.ttir.add_convert_to_ttgpuir(pm, f"ppu:{capability}", opt.num_warps, 32, opt.num_ctas)
        if tle is not None:
            tle.raw_passes.add_tle_convert_arg_to_memdesc(pm)
            tle.raw_passes.add_tle_remove_redundant_copy(pm)
            tle.passes.add_lower_extract_tile(pm)
            tle.passes.add_lower_insert_tile(pm)
            tle.passes.add_optimize_local_pointer_async_stores(pm)
        # optimize TTGIR
        passes.ttgpuir.add_coalesce(pm)
        passes.ttgpuir.add_f32_dot_tc(pm, emuTF32)
        passes.ttgpuir.add_remove_layout_conversions(pm)
        passes.ttgpuir.add_optimize_thread_locality(pm)
        if tle is not None:
            tle.passes.add_early_assign_memory_space(pm)
            tle.passes.add_select_encodings(pm)
            tle.passes.add_insert_local_pointer_barriers(pm)
            # flagtree keep smem read order
            if keep_smem_read_order:
                tle.passes.add_optimize_local_pointer_loads(pm, keep_smem_read_order)
            else:
                tle.passes.add_optimize_local_pointer_loads(pm)
            tle.passes.add_optimize_local_pointer_stores(pm)
        ppu.passes.ttgpuir.add_accelerate_matmul(pm)
        passes.ttgpuir.add_remove_layout_conversions(pm)
        passes.ttgpuir.add_optimize_dot_operands(pm, capability >= 80)
        if tle is not None:
            tle.passes.add_promote_local_store_staging(pm)
        passes.ttir.add_loop_aware_cse(pm)
        if tle is not None:
            # Named barriers (tle.gpu.barrier_wait/arrive without a phase) only:
            # PPU has no mbarrier, which reject_unsupported_tle diagnoses.
            tle.passes.add_lower_barriers(pm)
            ppu.passes.ttppugpuir.add_tle_lower_pipe(pm)
        if capability // 10 in [8, 9]:
            passes.ttgpuir.add_fuse_nested_loops(pm)
            passes.common.add_canonicalizer(pm)
            passes.ttir.add_triton_licm(pm)
            passes.common.add_canonicalizer(pm)
            passes.ttgpuir.add_combine_tensor_select_and_if(pm)
            PPUBackend._add_assign_latencies(pm, opt)  # flagtree pipeline enhance
            passes.ttgpuir.add_schedule_loops(pm)
            # flagtree pipeline enhance
            passes.ttgpuir.add_pipeline(pm, opt.num_stages, dump_enabled, knobs.ppu.pipeline_enhance)
        else:
            passes.ttir.add_triton_licm(pm)
        passes.common.add_canonicalizer(pm)
        passes.ttir.add_loop_aware_cse(pm)
        passes.ttgpuir.add_prefetch(pm)
        passes.ttgpuir.add_optimize_dot_operands(pm, capability >= 80)
        passes.ttgpuir.add_coalesce_async_copy(pm)
        if tle is not None:
            tle.passes.add_downgrade_invalid_async_copy(pm)
        ppu.passes.ttppugpuir.add_aiu_lowering(pm)
        passes.ttgpuir.add_remove_layout_conversions(pm)
        passes.ttgpuir.add_reduce_data_duplication(pm)
        # flagtree keep smem read order: the option has its own binding, which
        # exists only in a build that defines __FLAGTREE_KEEP_SMEM_READ_ORDER__;
        # any other build runs the original pass
        if keep_smem_read_order and hasattr(passes.ttgpuir, "add_reorder_instructions_keep_smem_read_order"):
            passes.ttgpuir.add_reorder_instructions_keep_smem_read_order(pm)
        else:
            passes.ttgpuir.add_reorder_instructions(pm)
        if tle is not None:
            tle.passes.add_lower_async_load(pm)
        passes.ttir.add_loop_aware_cse(pm)
        passes.common.add_symbol_dce(pm)
        if tle is not None:
            # Physical named barrier ids, above the ids that warp
            # specialization reserves.
            tle.passes.add_allocate_named_barriers(pm)
        passes.common.add_sccp(pm)
        passes.common.add_cse(pm)
        passes.common.add_canonicalizer(pm)

        pm.run(mod, 'make_ttgir')
        metadata["tle_remote_buffer_bindings"] = mod.get_operation().get_str_attr("tle.remote_buffer_bindings") or ""
        metadata["tensordesc_meta"] = mod.get_tensordesc_metadata()
        return mod

    # begin flagtree pipeline enhance
    @staticmethod
    def _add_assign_latencies(pm, opt):
        """assign_latencies, then the merge of the duplicate loads, with the FlagTree switches.

        FLAGTREE_PIPELINE_ENHANCE=0 restores the upstream passes of this
        backend (the index prefetch and the load merge); otherwise each switch
        follows its HGGCOptions field. The knob does not reach the operator
        side: the fields stay on HGGCOptions, so a launch rule that keys off
        them (the num_stages rules of FlagGems-vllm) keeps applying. The two
        fields keep the defaults of the NVIDIA backend, so the index prefetch
        stays the upstream one unless a kernel asks for False, while the merge
        runs by default.

        A build without __FLAGTREE_PIPELINE_ENHANCE__ only has the upstream
        passes, so the merge is skipped and the per-kernel fields have no
        effect there. add_pipeline() needs no such branch: it takes the same
        arguments with and without the macro.
        """
        if not hasattr(passes.ttgpuir, "add_merge_duplicate_loads"):
            passes.ttgpuir.add_assign_latencies(pm, opt.num_stages)
            return
        enhance = knobs.ppu.pipeline_enhance
        passes.ttgpuir.add_assign_latencies(pm, opt.num_stages, (not enhance) or opt.pipeline_index_prefetch)
        if enhance and opt.pipeline_merge_loads != "off":
            passes.ttgpuir.add_merge_duplicate_loads(pm, opt.pipeline_merge_loads)

    # end flagtree pipeline enhance

    def gluon_to_ttgir(self, src, metadata, options, capability):
        mod = src
        pm = ir.pass_manager(mod.context)
        pm.enable_debug()

        passes.gluon.add_inliner(pm)
        passes.gluon.add_infer_coalesced_encodings(pm)
        passes.gluon.add_resolve_auto_encodings(pm)
        ppu.passes.ttppugpuir.add_aiu_lowering(pm)
        passes.gluon.add_canonicalizer(pm)
        passes.common.add_sccp(pm)
        passes.ttir.add_loop_aware_cse(pm)
        passes.gluon.add_canonicalizer(pm)
        passes.ttgpuir.add_combine_tensor_select_and_if(pm)

        pm.run(mod, 'gluon_to_ttgir')
        metadata["tensordesc_meta"] = mod.get_tensordesc_metadata()
        return mod

    def make_llir(self, src, metadata, options, capability):
        mod = src
        # TritonGPU -> LLVM-IR (MLIR)
        pm = ir.pass_manager(mod.context)
        pm.enable_debug()

        passes.ttgpuir.add_combine_tensor_select_and_if(pm)
        passes.ttgpuir.add_allocate_warp_groups(pm)
        passes.convert.add_scf_to_cf(pm)
        passes.gluon.add_inliner(pm)
        ppu.passes.ttgpuir.add_allocate_shared_memory_ppu(pm, capability)
        if knobs.compilation.instrumentation_mode == "consan":
            # Call ConcurrencySanitizerPass here, before allocating global scratch memory but after allocating tensor and shared
            passes.ttgpuir.add_concurrency_sanitizer(pm)
        passes.ttgpuir.add_allocate_global_scratch_memory(pm)
        if tle is not None:
            # Inline TLE DSL regions before TritonGPU->LLVM lowering so no
            # tle.dsl_region op survives into the conversion pipeline.
            tle.raw_passes.add_tle_dsl_region_inline(pm)
        # instrumentation point here so we can override IRs above (e.g., ttir and ttgir)
        if PPUBackend.instrumentation:
            PPUBackend.instrumentation.patch("ttgpuir_to_llvmir", pm, mod.context)
        ppu.passes.ttgpuir.add_to_llvmir(pm, capability)
        ppu.passes.ttgpuir.add_convert_libdevice_func_to_ppu(pm)
        passes.common.add_canonicalizer(pm)
        passes.common.add_cse(pm)
        # ppugpu.warp_id is relative to its warp group, which only the partition
        # regions of ttg.warp_specialize tell: convert it before they are lowered.
        ppu.passes.ttppugpuir.add_ppugpu_to_llvm(pm)
        ppu.passes.ttgpuir.add_warp_specialize_to_llvm(pm, capability)
        passes.common.add_canonicalizer(pm)
        passes.common.add_cse(pm)
        passes.common.add_symbol_dce(pm)
        passes.convert.add_nvvm_to_llvm(pm)

        if not knobs.compilation.disable_line_info and not knobs.compilation.dump_ir_extract_di_local_variables:
            passes.llvmir.add_di_scope(pm)

        if PPUBackend.instrumentation:
            PPUBackend.instrumentation.patch("llvmir_to_llvm", pm, mod.context)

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
        ppu.attach_datalayout(llvm_mod)

        if options.enable_reflect_ftz:
            ppu.set_reflect_ftz(llvm_mod)

        shared_size = src.get_int_attr("ttg.shared")
        for k in llvm_mod.get_functions():
            if not k.is_declaration() and k.is_external_linkage():
                ppu.set_reqntid(k)
                ppu.set_smemsize(k, shared_size)

        if options.extern_libs and ppu.has_extern_deps(llvm_mod):
            paths = []
            for name, path in options.extern_libs:
                # The FlagCX bitcode is large; only link it when the kernel
                # actually references a flagcx symbol.  libdevice and any
                # other extern libraries keep their existing behavior.
                if name == "libflagcx" and not ppu.need_extern_lib(llvm_mod, "flagcx"):
                    continue
                paths.append(path)
            if paths:
                llvm.link_extern_libs(llvm_mod, paths)

        llvm.optimize_module(llvm_mod, llvm.OPTIMIZE_O3)

        # Get some metadata
        total_num_warps = src.get_int_attr("ttg.total-num-warps")
        if total_num_warps is not None:
            metadata["num_warps"] = total_num_warps
        metadata["shared"] = src.get_int_attr("ttg.shared")
        metadata["global_scratch_size"] = src.get_int_attr("ttg.global_scratch_memory_size")
        metadata["global_scratch_align"] = src.get_int_attr("ttg.global_scratch_memory_alignment")
        metadata["profile_scratch_size"] = src.get_int_attr("ttg.profile_scratch_memory_size") or 0
        metadata["profile_scratch_align"] = src.get_int_attr("ttg.profile_scratch_memory_alignment") or 1
        ret = str(llvm_mod)
        metadata["name"] = llir_get_kernel_name(ret)
        del llvm_mod
        del context
        return ret

    def make_hgbin(self, src, metadata, opt, capability):
        # Restore PPU target intrinsics that were disguised as ordinary external
        # symbols so the build-time LLVM could round-trip the TLE raw-DSL region
        # (see triton/experimental/tle/raw/cuda/runtime.py)
        src = src.replace("__flagtree_ppu_intrinsic__", "llvm.ppu.")
        with tempfile.NamedTemporaryFile(delete=False, mode="w", suffix=".tix") as fsrc:
            fsrc.write(src)
            fsrc.flush()

            irformatter = get_irformatter()
            fsrcformatted = fsrc.name + ".trans"
            format_cmd = f"{irformatter} {fsrc.name} -S -o {fsrcformatted}"
            try:
                subprocess.run(format_cmd, shell=True, check=True, capture_output=True, text=True)
            except subprocess.CalledProcessError as e:
                error_msg = (f"IR Formatter error: `{e.cmd}` failed with return code {e.returncode}\n"
                             f"IR Formatter stderr:\n{e.stderr or ''}\n"
                             f"IR Formatter reproduce command: {format_cmd}\n")
                print(f"""

================================================================
{error_msg}

{src}
================================================================
please share the reproducer above with Triton project.
""")
                raise RuntimeError(error_msg) from e

            ppullc = get_ppu_llc()

            debug_info = []
            if knobs.compilation.disable_line_info:
                # This option is ignored if used without -lineinfo
                debug_info += ["-lineinfo", "-suppress-debug-info"]
            elif knobs.ppu.disable_ppu_llc_opt:
                # Synthesize complete debug info
                debug_info += ["-g"]
            else:
                # Only emit line info
                debug_info += ["-lineinfo"]

            fmad = [] if opt.enable_fp_fusion else ["--fmad=false"]

            extra_options = [
                "--ppu-backend-options",
                "--ppu-blksync-schedule-boundary=false",
                "--ppu-backend-options",
                "--ppu-enable-rewrite-partial-reg-uses=true",
                "--ppu-backend-options",
                "--ppu-max-vreg-count=256",
                "--ppu-backend-options",
                "--max-analysis-recursion-depth=7",
                "--ppu-backend-options",
                "--enable-threadIdx-x-div32-always-uniform=true",
            ]

            # Disable ppu-llc optimizations if requested
            disable_opt = ["--opt-level", "0"] if knobs.ppu.disable_ppu_llc_opt else []

            # Accept more ppu-llc options if provided
            ppu_llc_extra_options = opt.ppu_llc_options.split(" ") if opt.ppu_llc_options else []

            arch = sm_arch_from_capability(capability)

            fsrc.name = fsrcformatted

            fbin = fsrc.name + ".o"
            log_file = fsrc.name + ".log"

            ppullc_cmd = [
                ppullc,
                *debug_info,
                *fmad,
                *extra_options,
                "-v",
                *disable_opt,
                *ppu_llc_extra_options,
                f"--gpu-name={arch}",
                fsrc.name,
                "-o",
                fbin,
            ]
            ppullc_cmd = " ".join(ppullc_cmd)
            try:
                subprocess.run(ppullc_cmd, shell=True, check=True, capture_output=True, text=True)
                if knobs.ppu.dump_compile_log:
                    with open(log_file, "a") as f:
                        f.write(f"ppu-llc reproduce command: {ppullc_cmd}\n")
            except subprocess.CalledProcessError as e:
                error_msg = (f"ppu-llc error: `{e.cmd}` failed with return code {e.returncode}\n"
                             f"ppu-llc stderr:\n{e.stderr or ''}\n"
                             f"ppu-llc reproduce command: {ppullc_cmd}\n")
                with open(log_file, "a") as f:
                    f.write(error_msg)
                print(f"""

================================================================
{error_msg}

{src}
================================================================
please share the reproducer above with Triton project.
""")
                raise RuntimeError(error_msg) from e

            if os.path.exists(fsrc.name):
                os.remove(fsrc.name)

            with open(fbin, "rb") as f:
                hgbin = f.read()
            if os.path.exists(fbin):
                os.remove(fbin)
        return hgbin

    def add_stages(self, stages, options, language):
        capability = self._parse_arch(options.arch)
        if language == Language.TRITON:
            stages["ttir"] = lambda src, metadata: self.make_ttir(src, metadata, options, capability)
            stages["ttgir"] = lambda src, metadata: self.make_ttgir(src, metadata, options, capability)
        elif language == Language.GLUON:
            stages["ttgir"] = lambda src, metadata: self.gluon_to_ttgir(src, metadata, options, capability)
        stages["llir"] = lambda src, metadata: self.make_llir(src, metadata, options, capability)
        stages["hgbin"] = lambda src, metadata: self.make_hgbin(src, metadata, options, self.target.arch)
        if knobs.runtime.add_stages_inspection_hook is not None:
            knobs.runtime.add_stages_inspection_hook(self, stages, options, language, capability)

    @functools.lru_cache()
    def hash(self):
        version = get_ppu_llc_version()
        if COMMON_IR_ENABLED:
            return f'{version}-{self.target.arch}-common-ir'
        return f'{version}-{self.target.arch}'
