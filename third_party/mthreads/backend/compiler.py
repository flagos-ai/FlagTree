from triton.backends.compiler import BaseBackend, DotCap, DotSupport, GPUTarget, Language, ReplaceLowering  # flagtree pipeline enhance
from triton.backends.mthreads._musa_arch import musa_capability_from_arch, normalize_musa_arch
from triton._C.libtriton import ir, passes, mthreads
try:
    from triton._C.libtriton import tle
    from triton._common_ir import ENABLED as COMMON_IR_ENABLED
except ImportError:
    tle = None
    COMMON_IR_ENABLED = False
from triton import knobs
from triton.runtime._distributed import DistributedRtContext
from triton.runtime.errors import OutOfResources, PTXASError

from dataclasses import dataclass, replace as dataclass_replace
from pathlib import Path
import ast
import functools
from typing import Any, Dict, Tuple, Optional
import hashlib
import os
import re
import shutil
import shlex
import struct
import subprocess
import tempfile

try:
    from .distributed import Distributed, extern_libs_hash, link_flagcx
except ImportError:  # FlagCX wiring optional when the module is absent
    Distributed = None
    extern_libs_hash = None
    link_flagcx = None

_DEFAULT_MUSA_PREFIX = "/usr/local/musa"

# FlagGems uses this feature level to distinguish a backend that turns known
# MTGPU register-allocation failures into recoverable autotuning failures from
# an older backend that aborts the complete tuning run.
MTHREADS_REGISTER_FAILURE_RECOVERY_VERSION = 1


def min_dot_size(target: GPUTarget):

    def check_dot_compatibility(lhs_type, rhs_type) -> Tuple[int, int, int]:
        lhs_bitwidth = lhs_type.scalar.primitive_bitwidth
        rhs_bitwidth = rhs_type.scalar.primitive_bitwidth
        assert lhs_bitwidth == rhs_bitwidth, "lhs and rhs bitwidth must be the same"
        return (1, 1, 1)

    return check_dot_compatibility


# Whole-byte dtypes covered by the inherited async-copy/descriptor movement
# paths; the fp8 portion follows the per-capability storage whitelist. The
# async-copy path additionally gates on a >= 4-byte per-thread copy vector
# (cp.async-style, dtype-agnostic); narrower copies fall back to ordinary
# tt.load.
_MOVEMENT_DTYPES = ("int8", "uint8", "int16", "uint16", "int32", "uint32", "int64", "uint64", "fp16", "bf16", "fp32",
                    "fp64")

# fp8e4b15/fp8e4b8/fp8e5b16 are storage-only dtypes: the dot whitelist keeps
# them out of tl.dot, so resolve_dot only ever sees the two OCP formats
_FP8_DOT_DTYPES = ("fp8e4nv", "fp8e5")
_NATIVE_SAME_TYPE_DOT_DTYPES = ("fp16", "bf16", "fp32", "fp64")

# PH1 8-bit operand instruction tiles (WMMA m/n/k; the SQMMA K values {32, 64,
# 128} are divisibility-implied). A shape that divides no tile cannot use the
# matrix units and falls back to the FMA software path.
_FP8_INSTR_TILES = ((8, 16, 16), (16, 8, 16), (16, 16, 16), (16, 16, 32), (16, 16, 64))


def _product_name(capability: int) -> str:
    return "MThreads S5000 (cap31)" if capability == 31 else f"MThreads (cap{capability})"


def _hits_fp8_instr_tile(M: int, N: int, K: int) -> bool:
    return any(M % m == 0 and N % n == 0 and K % k == 0 for m, n, k in _FP8_INSTR_TILES)


def _make_resolve_dot(capability: int):
    """resolve_dot rule: INT8xINT8->INT32 is native; same-type FP8 dot with an
    fp32 accumulator is native from cap31 when the shape hits an instruction
    tile; mixed fp8 and instruction-shape misses keep the preserved FMA
    fallback (NON_NATIVE); every other combination is a compile-time error."""
    product = _product_name(capability)

    def resolve_dot(a_dtype, b_dtype, acc_dtype, M, N, K):
        if a_dtype == "int8" and b_dtype == "int8":
            return DotCap(DotSupport.NATIVE)
        if a_dtype in _FP8_DOT_DTYPES and b_dtype in _FP8_DOT_DTYPES:
            if capability >= 31 and a_dtype == b_dtype and acc_dtype == "fp32" and _hits_fp8_instr_tile(M, N, K):
                return DotCap(DotSupport.NATIVE)
            if capability < 31:
                reason = "no native fp8 matrix instructions on this capability"
            elif a_dtype != b_dtype:
                reason = "mixed fp8 operand dtypes"
            elif acc_dtype != "fp32":
                reason = f"{acc_dtype} accumulator (accelerated fp8 dot requires fp32)"
            else:
                reason = f"shape {M}x{N}x{K} misses the 8-bit instruction tiles"
            return DotCap(
                DotSupport.NON_NATIVE, diag=f"FP8 dot on {product} is not native ({reason}): "
                "non-native FMA software path (native=false)")
        if a_dtype == b_dtype and a_dtype in _NATIVE_SAME_TYPE_DOT_DTYPES:
            return DotCap(DotSupport.NATIVE)
        return DotCap(
            DotSupport.UNSUPPORTED, diag=f"tl.dot: {a_dtype} x {b_dtype} is not supported on {product}; "
            "native alternatives: int8 / fp16 / bf16 / fp32 / fp64 dot")

    return resolve_dot


def _make_resolve_dot_scaled(capability: int):
    """resolve_dot_scaled rule: no MUSA capability has a native scaled-MMA
    path; every format combination decomposes to a promoted fp16/bf16 dot
    and is declared NON_NATIVE with a compile-time warning."""
    product = _product_name(capability)

    def resolve_dot_scaled(lhs_format, rhs_format):
        return DotCap(
            DotSupport.NON_NATIVE, diag=f"tl.dot_scaled ({lhs_format} x {rhs_format}) on {product} is not native: "
            "decomposed to a promoted fp16/bf16 dot (native=false)")

    return resolve_dot_scaled


def _module_text(mod) -> str:
    try:
        return str(mod)
    except Exception:
        return ""


_SQMMA_OP_NAMES = frozenset({
    "ttmg.squad_dot",
    "ttmg.squad_dot_wait",
    "mtgpu.sqmma",
    "mtgpu.sqmma_wait",
})

_DESCRIPTOR_REDUCE_OP_NAME = "tt.descriptor_reduce"
_DESCRIPTOR_GATHER_OP_NAME = "tt.descriptor_gather"
_DESCRIPTOR_SCATTER_OP_NAME = "tt.descriptor_scatter"

_DESCRIPTOR_POINTER_FALLBACK_OP_NAMES = {
    31: frozenset({
        _DESCRIPTOR_REDUCE_OP_NAME,
        _DESCRIPTOR_GATHER_OP_NAME,
        _DESCRIPTOR_SCATTER_OP_NAME,
    }),
}


def _module_uses_sqmma(mod) -> bool:
    walk = getattr(mod, "walk", None)
    if callable(walk):
        found = False

        def walk_fn(op):
            nonlocal found
            if found:
                return
            try:
                found = op.get_name() in _SQMMA_OP_NAMES
            except (AttributeError, TypeError):
                return

        try:
            walk(walk_fn)
            if found:
                return True
        except (AttributeError, TypeError, RuntimeError):
            pass

    text = _module_text(mod)
    return any(name in text for name in _SQMMA_OP_NAMES)


def _module_has_any_operation(mod, op_names) -> bool:
    """Return whether ``mod`` contains any operation named in ``op_names``."""
    walk = getattr(mod, "walk", None)
    if callable(walk):
        found = False

        def walk_fn(op):
            nonlocal found
            if found:
                return
            try:
                found = op.get_name() in op_names
            except (AttributeError, TypeError):
                return

        try:
            walk(walk_fn)
            if found:
                return True
        except (AttributeError, TypeError, RuntimeError):
            pass

    text = _module_text(mod)
    return any(name in text for name in op_names)


def _module_has_descriptor_reduce(mod) -> bool:
    """Return whether ``mod`` contains a Triton descriptor-reduce op."""
    return _module_has_any_operation(mod, {_DESCRIPTOR_REDUCE_OP_NAME})


def _module_requires_descriptor_pointer_fallback(mod, capability: int) -> bool:
    """Return whether this target must lower all descriptors to pointers."""
    if capability < 31:
        return True
    unsupported_ops = _DESCRIPTOR_POINTER_FALLBACK_OP_NAMES.get(capability)
    return unsupported_ops is not None and _module_has_any_operation(mod, unsupported_ops)


def _llvm_slp_enabled() -> bool:
    """Return the default-on MUSA LLVM-SLP gate."""
    value = os.environ.get("TRITON_MUSA_ENABLE_LLVM_SLP")
    if value is None or not value.strip():
        return True
    return value.strip().lower() not in {"0", "false", "off"}


@functools.lru_cache()
def get_musa_version() -> str:
    if env_ver := os.getenv("TRITON_MUSA_VERSION"):
        return env_ver
    try:
        import torch_musa  # type: ignore
        return getattr(torch_musa, "__version__", "unknown")
    except Exception:
        return "unknown"


def file_hash(path: str) -> str:
    with open(path, "rb") as f:
        return hashlib.sha256(f.read()).hexdigest()


@functools.lru_cache(None)
def _tool_version_signature(path: str) -> str:
    norm = _normalize_path(path)
    if not norm:
        return ""
    tool_path = str(Path(norm).expanduser())
    version_text = ""
    try:
        out = subprocess.check_output([tool_path, "--version"], stderr=subprocess.STDOUT, text=True)
        version_text = out.strip()
    except Exception:
        version_text = ""
    binary_hash = ""
    try:
        if Path(tool_path).exists():
            binary_hash = file_hash(tool_path)
    except Exception:
        binary_hash = ""
    return f"{tool_path}|{version_text}|{binary_hash}"


def _normalize_arch(arch: object) -> str:
    return normalize_musa_arch(arch)


def _capability_from_arch(arch: object) -> int:
    capability = musa_capability_from_arch(arch)
    if capability is None:
        raise ValueError(f"Unsupported MUSA arch: {arch}")
    return capability


def _warp_size_from_capability(capability: int) -> int:
    return 128 if capability < 30 else 32


def _max_static_shared_memory_from_arch(arch: object) -> Optional[int]:
    capability = _capability_from_arch(arch)
    if capability == 31:
        return 196608
    if capability == 22:
        return 73728
    return None


def _check_static_shared_memory(metadata: Dict[str, Any], arch: object) -> None:
    required = metadata.get("shared")
    if required is None:
        return
    limit = _max_static_shared_memory_from_arch(arch)
    if limit is not None and required > limit:
        raise OutOfResources(required, limit, "shared memory")


def _normalize_path(path: Optional[str]) -> Optional[str]:
    if not path:
        return None
    return str(Path(path).expanduser())


def _maybe_tool_path(tool) -> Optional[str]:
    try:
        return _normalize_path(tool.path)
    except Exception:
        return None


def _validated_tool_path(path: Optional[str]) -> Optional[str]:
    path = _normalize_path(path)
    if not path:
        return None
    tool = knobs.MUSATool.from_path(path)
    return _normalize_path(tool.path) if tool else None


def _local_backend_bin_dir() -> Optional[Path]:
    bin_dir = Path(__file__).resolve().parent / "bin"
    return bin_dir if bin_dir.is_dir() else None


def _local_backend_tool_path(binary: str) -> Optional[str]:
    bin_dir = _local_backend_bin_dir()
    if not bin_dir:
        return None
    path = bin_dir / binary
    return str(path) if path.is_file() else None


def _select_tool_path(binary: str, explicit_path: Optional[str], tool_getter) -> Optional[str]:
    # Honor an explicit toolchain override before the bundled binaries. New
    # lowering contracts may require a newer MTCC than the wheel contains.
    path = _validated_tool_path(explicit_path)
    if path:
        return path
    local_path = _local_backend_tool_path(binary)
    if local_path:
        return local_path
    return _maybe_tool_path(tool_getter())


def _resolve_toolchain_paths(options: "MUSAOptions") -> Tuple[str, str, Optional[str]]:
    llc_path = _normalize_path(options.llc_path)
    lld_path = _normalize_path(options.lld_path)
    llc_asm_path = _normalize_path(options.llc_asm_path)

    if not llc_path:
        llc_path = _local_backend_tool_path("llc") or str(Path(_DEFAULT_MUSA_PREFIX) / "bin" / "llc")
    if not lld_path:
        lld_path = _local_backend_tool_path("ld.lld") or str(Path(_DEFAULT_MUSA_PREFIX) / "bin" / "ld.lld")

    return llc_path or "", lld_path or "", llc_asm_path


@functools.lru_cache(None)
def _detect_llvm_major_version(llc_path: str) -> Optional[int]:
    llc = str(Path(llc_path).expanduser()) if llc_path else ""
    if not llc:
        return None
    try:
        out = subprocess.check_output([llc, "--version"], stderr=subprocess.STDOUT, text=True)
    except Exception:
        return None
    match = re.search(r"LLVM version\s+(\d+)\.", out)
    if not match:
        return None
    try:
        return int(match.group(1))
    except Exception:
        return None


def _tool_output(stdout: Optional[str], stderr: Optional[str]) -> str:
    chunks = []
    if stdout and stdout.strip():
        chunks.append(stdout.strip())
    if stderr and stderr.strip():
        chunks.append(stderr.strip())
    return "\n".join(chunks)


def _is_known_mtgpu_register_failure(tool_name: str, output: str, returncode: Optional[int] = None) -> bool:
    """Recognize recoverable register-allocation failures from MTT LLVM tools.

    The MTGPU backend aborts instead of returning a regular diagnostic for a
    small set of register-pressure failures. These are invalid autotuning
    candidates, not fatal compiler errors. Keep the predicate deliberately
    narrow so unrelated LLVM failures still surface as ``RuntimeError``.
    """
    if tool_name not in {"llc", "llc-asm"}:
        return False
    text = output.lower()
    if "no registers from class available to allocate" in text:
        return True

    # At -O0 the same limitation can reach the post-RA helper and terminate by
    # signal. Require both the pass name and an explicit crash indication.
    post_ra = "mtgpu post-ra internal registers related optimization" in text
    crash_markers = ("segmentation fault", "sigsegv", "signal 11", "exit code 139")
    return post_ra and (returncode in (-11, 139) or any(marker in text for marker in crash_markers))


def _run_tool_command(tool_name: str, cmd: list[str], *, repro_dir: Path, dump_log: bool = False) -> None:
    proc = subprocess.run(cmd, check=False, text=True, capture_output=True)
    output = _tool_output(proc.stdout, proc.stderr)
    if dump_log and output:
        print(f"// -----// MUSA {tool_name} Log //----- //")
        print(output)
    if proc.returncode == 0:
        return
    if _is_known_mtgpu_register_failure(tool_name, output, proc.returncode):
        raise PTXASError("MTGPU register allocation rejected this candidate.\n"
                         f"{output or '<empty>'}\n"
                         f"Repro command: {shlex.join(cmd)}\n"
                         f"Artifacts kept in: {repro_dir}")
    error = (f"`{tool_name}` failed with error code {proc.returncode}\n"
             f"`{tool_name}` output:\n{output or '<empty>'}\n"
             f"Repro command: {shlex.join(cmd)}\n"
             f"Artifacts kept in: {repro_dir}")
    raise RuntimeError(error)


def _should_apply_llvm_compat(llc_major: Optional[int]) -> bool:
    return llc_major is None or llc_major < 19


def _strip_target_memory_kinds(ir_text: str) -> str:
    out = re.sub(r",\s*target_mem\d\s*:\s*[a-z]+(?=\s*[,)])", "", ir_text)
    out = re.sub(r"\btarget_mem\d\s*:\s*[a-z]+,\s*", "", out)
    return out


def _llc_opaque_pointer_options(llc_major: Optional[int]) -> list[str]:
    return ["--opaque-pointers"] if llc_major is not None and llc_major < 15 else []


def _strip_range_attributes(ir_text: str) -> str:
    out = ir_text
    pos = 0
    call_ret_re = re.compile(r"[^,\n@][^,\n@]*\s+@[A-Za-z_$.][A-Za-z0-9_$.]*\s*\(")
    operand_value_re = re.compile(
        r"(?:[-+]?\d+|0x[0-9A-Fa-f]+|true|false|null|none|zeroinitializer|undef|poison)(?=$|[\s,)\]}])")
    while True:
        start = out.find("range(", pos)
        if start < 0:
            break
        cur = start + len("range(")
        depth = 1
        while cur < len(out) and depth > 0:
            ch = out[cur]
            if ch == "(":
                depth += 1
            elif ch == ")":
                depth -= 1
            cur += 1
        if depth != 0:
            pos = start + 1
            continue
        end = cur
        while end < len(out) and out[end].isspace():
            end += 1
        tail = out[end:]
        if end < len(out) and (out[end] == "%" or operand_value_re.match(tail) or call_ret_re.match(tail)):
            out = out[:start] + out[end:]
            pos = start
        else:
            pos = end
    return out


def _rewrite_bare_splat_operands(ir_text: str) -> str:
    vec_re = re.compile(r"<\s*(\d+)\s+x\s*([A-Za-z0-9_.]+)\s*>")
    bare_splat_re = re.compile(r"splat\s*\(\s*([A-Za-z0-9_.]+)\s+([^)]+)\s*\)")

    out_lines = []
    for line in ir_text.splitlines():
        search_pos = 0
        while search_pos < len(line):
            match = bare_splat_re.search(line, search_pos)
            if match is None:
                break
            elem_ty = match.group(1)
            elem_val = match.group(2).strip()
            prefix = line[:match.start()]

            lane_count = -1
            for vec_match in vec_re.finditer(prefix):
                if vec_match.group(2) == elem_ty:
                    lane_count = int(vec_match.group(1))

            if lane_count <= 0:
                search_pos = match.end()
                continue

            lane_str = str(lane_count)
            vec_ty = f"<{lane_str} x {elem_ty}>"
            mask_ty = f"<{lane_str} x i32>"
            insert_expr = (f"insertelement ({vec_ty} undef, {elem_ty} {elem_val}, i32 0)")
            replacement = (f"shufflevector ({vec_ty} {insert_expr}, {vec_ty} undef, "
                           f"{mask_ty} zeroinitializer)")

            line = line[:match.start()] + replacement + line[match.end():]
            search_pos = match.start() + len(replacement)

        out_lines.append(line)
    return "\n".join(out_lines) + ("\n" if ir_text.endswith("\n") else "")


def _rewrite_musa_isspacep_shared(ir_text: str) -> str:
    call_re = re.compile(
        r"^([ \t]*)(%[A-Za-z0-9_.]+|%\d+)\s*=\s*(?:tail\s+)?call\s+i1\s+"
        r"@llvm\.musa\.isspacep\.shared\s*\(\s*ptr(?:\s+[^()%]+)*\s+(%[A-Za-z0-9_.]+|%\d+)\s*\)\s*(,.*)?$")

    def _tmp_name(base_pred: str, kind: str) -> str:
        if re.fullmatch(r"%\d+", base_pred):
            return f"%musa_isspacep_{kind}_{base_pred[1:]}"
        return f"{base_pred}.isspacep.{kind}"

    out_lines = []
    for line in ir_text.splitlines():
        m = call_re.match(line)
        if m is None:
            out_lines.append(line)
            continue

        indent, pred_name, ptr_name, dbg_suffix = m.groups()
        dbg_suffix = dbg_suffix or ""
        ptr_i64 = _tmp_name(pred_name, "i64")
        ptr_hi32 = _tmp_name(pred_name, "hi32")
        out_lines.append(f"{indent}{ptr_i64} = ptrtoint ptr {ptr_name} to i64{dbg_suffix}")
        out_lines.append(f"{indent}{ptr_hi32} = lshr i64 {ptr_i64}, 32{dbg_suffix}")
        out_lines.append(f"{indent}{pred_name} = icmp eq i64 {ptr_hi32}, 0{dbg_suffix}")

    out = "\n".join(out_lines)
    if ir_text.endswith("\n"):
        out += "\n"

    out = re.sub(
        r"(?m)^[ \t]*declare\s+i1\s+@llvm\.musa\.isspacep\.shared\s*\(\s*ptr\s*\)\s*(?:#\d+)?\s*\n?",
        "",
        out,
    )
    return out


def _rewrite_llvm_is_fpclass_f32(ir_text: str) -> str:
    call_re = re.compile(r"^([ \t]*)(%[A-Za-z0-9_.]+|%\d+)\s*=\s*(?:tail\s+)?call\s+i1\s+"
                         r"@llvm\.is\.fpclass\.f32\s*\(\s*float\s+([^,]+)\s*,\s*i32\s+64\s*\)\s*(,.*)?$")
    out_lines = []
    changed = False
    for line in ir_text.splitlines():
        m = call_re.match(line)
        if m is None:
            out_lines.append(line)
            continue
        indent, pred_name, val, dbg_suffix = m.groups()
        dbg_suffix = dbg_suffix or ""
        out_lines.append(f"{indent}{pred_name} = fcmp oeq float {val.strip()}, 0.000000e+00{dbg_suffix}")
        changed = True

    out = "\n".join(out_lines)
    if ir_text.endswith("\n"):
        out += "\n"
    if not changed:
        return out

    out = re.sub(
        r"(?m)^[ \t]*declare\s+i1\s+@llvm\.is\.fpclass\.f32\s*"
        r"\(\s*float\s*,\s*i32\s+immarg\s*\)\s*(?:#\d+)?\s*\n?",
        "",
        out,
    )
    return out


def _rewrite_lifetime_intrinsics_to_two_arg_form(ir_text: str) -> str:
    out = ir_text

    out = re.sub(
        r"(?m)^([ \t]*(?:tail\s+|musttail\s+|notail\s+)?call\s+void\s+@llvm\.lifetime\.(start|end)\.p0)"
        r"\(\s*ptr(\s+[^()%,]+(?:\s+[^()%,]+)*)?\s+([^,)]+)\s*\)",
        r"\1(i64 -1, ptr\3 \4)",
        out,
    )

    out = re.sub(
        r"(?m)^([ \t]*declare\s+void\s+@llvm\.lifetime\.(start|end)\.p0)"
        r"\(\s*ptr(\s+[^()%,]+(?:\s+[^()%,]+)*)?\s*\)",
        r"\1(i64 immarg, ptr\3)",
        out,
    )

    return out


_SCMP_UCMP_CALL_RE = re.compile(r"^(\s*)(%\w+)\s*=\s*(?:tail\s+|musttail\s+|notail\s+)?call\s+(?P<ret>i\d+)\s+"
                                r"@llvm\.(?P<kind>scmp|ucmp)\.(?P<opty>i\d+)\.(?P=opty)\s*"
                                r"\(\s*(?P=opty)\s+(?P<a>[^,]+)\s*,\s*(?P=opty)\s+(?P<b>[^)]+)\)\s*(?P<tail>.*)$")


def _rewrite_llvm_scmp_ucmp_to_icmp(ir_text: str) -> str:
    pred = {"scmp": ("slt", "sgt"), "ucmp": ("ult", "ugt")}
    out_lines: list[str] = []
    counter = 0
    for line in ir_text.splitlines():
        m = _SCMP_UCMP_CALL_RE.match(line)
        if not m:
            out_lines.append(line)
            continue
        counter += 1
        indent = m.group(1)
        result = m.group(2)
        ret_ty = m.group("ret")
        kind = m.group("kind")
        opty = m.group("opty")
        a = m.group("a").strip()
        b = m.group("b").strip()
        tail = m.group("tail").rstrip()
        p_lo, p_hi = pred[kind]
        lt = f"%.musa_scmp_lt_{counter}"
        gt = f"%.musa_scmp_gt_{counter}"
        mid = f"%.musa_scmp_mid_{counter}"
        out_lines.append(f"{indent}{lt} = icmp {p_lo} {opty} {a}, {b}")
        out_lines.append(f"{indent}{gt} = icmp {p_hi} {opty} {a}, {b}")
        out_lines.append(f"{indent}{mid} = select i1 {gt}, {ret_ty} 1, {ret_ty} 0")
        last = f"{indent}{result} = select i1 {lt}, {ret_ty} -1, {ret_ty} {mid}"
        if tail:
            last = f"{last} {tail}"
        out_lines.append(last)

    out = "\n".join(out_lines)
    if ir_text.endswith("\n"):
        out += "\n"
    out = re.sub(
        r"(?m)^[ \t]*declare\s+i\d+\s+@llvm\.(?:scmp|ucmp)\.i\d+\.i\d+\s*"
        r"\(\s*i\d+\s*,\s*i\d+\s*\)[^\n]*\n",
        "",
        out,
    )
    return out


def _get_unsupported_attrs(llc_major: Optional[int]) -> tuple[str, ...]:
    if llc_major is not None and llc_major >= 20:
        return ("nocreateundeforpoison", )
    else:
        return ("nocallback", "nocreateundeforpoison", "mustprogress", "speculatable", "willreturn")


def _drop_unsupported_attrs(ir_text: str, llc_major: Optional[int]) -> str:
    out = ir_text
    for attr in _get_unsupported_attrs(llc_major):
        out = re.sub(rf"(?<![A-Za-z0-9_.]){attr}(?![A-Za-z0-9_.])", "", out)
    out = re.sub(r"\s+initializes\(\([^)]*\)\)", "", out)
    return out


def _sdk_sqmma_descriptor_compat(ir_text: str, volatile: bool = False) -> str:
    """Adapt the pointer descriptor ABI to the SDK LLVM-14 scalar ABI.

    SDK crt/sqmma.h emits a load consumed by sqmma.desc, rather than a
    pointer argument. This must run after LLVM optimization: FlagTree's LLVM
    intrinsic table uses the pointer ABI. New named values leave numeric SSA
    numbering intact. This adapter is opt-in because bundled and SDK llc can
    report the same version while accepting different intrinsic signatures.
    """
    scalar_types = {"i8": ("i8", 1), "half": ("i16", 2), "fp32": ("float", 4)}
    pattern = re.compile(r"@llvm\.musa\.sqmma\.desc\.(i8|half|fp32)\(")
    counter = 0
    output = []
    for line in ir_text.splitlines(keepends=True):
        match = pattern.search(line)
        if not match:
            output.append(line)
            continue
        # Find the first top-level comma, accounting for address-space types
        # and constant GEP expressions (whose operands also contain commas).
        start = match.end()
        depth = 0
        end = start
        for end in range(start, len(line)):
            c = line[end]
            if c in "([<{":
                depth += 1
            elif c in ")]>}":
                if depth == 0:
                    break
                depth -= 1
            elif c == "," and depth == 0:
                break
        first = line[start:end].strip()
        scalar, alignment = scalar_types[match.group(1)]
        if first == scalar or first.startswith(scalar + " "):
            output.append(line)  # Already SDK ABI; make the adapter idempotent.
            continue
        if not first.startswith("ptr addrspace(3)"):
            raise ValueError(f"Unsupported SQMMA descriptor operand: {first!r}")
        if line.lstrip().startswith("declare "):
            first = scalar
        else:
            pointer = first[len("ptr addrspace(3)"):].strip()
            if not (pointer.startswith("%") or pointer.startswith("@") or pointer.startswith("getelementptr ")):
                raise ValueError(f"Unsupported SQMMA descriptor pointer: {pointer!r}")
            while True:
                name = f"%musa.sdk.desc.{counter}"
                counter += 1
                if not re.search(re.escape(name) + r"(?![\w.])", ir_text):
                    break
            indent = line[:len(line) - len(line.lstrip())]
            qualifier = "volatile " if volatile else ""
            output.append(f"{indent}{name} = load {qualifier}{scalar}, ptr addrspace(3) {pointer}, align {alignment}\n")
            first = f"{scalar} {name}"
        output.append(line[:start] + first + line[end:])
    return "".join(output)


def _llvm_compat(ir_text: str) -> str:
    replacements = [
        ("memory\\(none\\)", "readnone"),
        ("memory\\(read\\)", "readonly"),
        ("memory\\(write\\)", "writeonly"),
        ("memory\\(argmem: readwrite\\)", "argmemonly"),
        ("memory\\(argmem: read\\)", "argmemonly readonly"),
        ("memory\\(argmem: write\\)", "argmemonly writeonly"),
        ("memory\\(inaccessiblemem: readwrite\\)", "inaccessiblememonly"),
        ("memory\\(inaccessiblemem: read\\)", "inaccessiblememonly readonly"),
        ("memory\\(inaccessiblemem: write\\)", "inaccessiblememonly writeonly"),
        ("memory\\(argmem: readwrite, inaccessiblemem: readwrite\\)", "inaccessiblemem_or_argmemonly"),
        ("memory\\(argmem: read, inaccessiblemem: read\\)", "inaccessiblemem_or_argmemonly readonly"),
        ("memory\\(argmem: write, inaccessiblemem: write\\)", "inaccessiblemem_or_argmemonly writeonly"),
    ]
    out = ir_text
    for new, old in replacements:
        out = re.sub(new, old, out)

    out = re.sub(r"\bicmp\s+samesign\b", "icmp", out)

    splat_re = re.compile(r"<(\d+)\s+x\s+([^>]+)>\s+splat\s*\(\s*\2\s+([^)]+)\)")

    def _expand_splat(match: re.Match) -> str:
        count = int(match.group(1))
        ty = match.group(2)
        val = match.group(3)
        elems = ", ".join([f"{ty} {val}"] * count)
        return f"<{count} x {ty}> <{elems}>"

    out = splat_re.sub(_expand_splat, out)
    out = _rewrite_bare_splat_operands(out)
    out = _strip_range_attributes(out)
    out = re.sub(r"\s+captures\(\s*none\s*\)", " nocapture", out)
    out = re.sub(r"\s+captures\([^)]*\)", "", out)
    out = re.sub(r"\bor\s+disjoint\s+", "or ", out)
    out = re.sub(r"\bzext\s+nneg\s+", "zext ", out)
    out = re.sub(r"\bsext\s+nneg\s+", "sext ", out)
    out = re.sub(r"\buitofp\s+nneg\s+", "uitofp ", out)
    out = re.sub(r"\bsitofp\s+nneg\s+", "sitofp ", out)
    out = re.sub(r"\btrunc\s+nuw\s+nsw\s+", "trunc ", out)
    out = re.sub(r"\btrunc\s+nsw\s+nuw\s+", "trunc ", out)
    out = re.sub(r"\btrunc\s+nuw\s+", "trunc ", out)
    out = re.sub(r"\btrunc\s+nsw\s+", "trunc ", out)
    out = re.sub(r"\bgetelementptr\s+inbounds\s+nusw\s+", "getelementptr inbounds ", out)
    out = re.sub(r"\bgetelementptr\s+inbounds\s+nuw\s+", "getelementptr inbounds ", out)
    out = re.sub(r"\bgetelementptr\s+inbounds\s+nsw\s+", "getelementptr inbounds ", out)
    out = re.sub(r"\bgetelementptr\s+nusw\s+", "getelementptr ", out)
    out = re.sub(r"\bgetelementptr\s+nuw\s+", "getelementptr ", out)
    out = re.sub(r"\bgetelementptr\s+nsw\s+", "getelementptr ", out)
    out = _rewrite_musa_isspacep_shared(out)
    out = _rewrite_llvm_is_fpclass_f32(out)
    out = _rewrite_lifetime_intrinsics_to_two_arg_form(out)
    out = re.sub(r"\bmemory\([^)]*\)", "", out)
    out = re.sub(r"[ \t]{2,}", " ", out)
    return out


def _extract_kernel_name(ir_text: str) -> str:
    for line in ir_text.splitlines():
        if "nvvm.annotations" in line and "\"kernel\"" in line and "@" in line:
            m = re.search(r"@([A-Za-z_][A-Za-z0-9_\\.]+)", line)
            if m:
                return m.group(1)

    matches = re.findall(r"^define\s+[^@]*@([A-Za-z_][A-Za-z0-9_\.]*)", ir_text, flags=re.MULTILINE)
    if matches:
        return matches[0]
    raise RuntimeError("Unable to determine kernel name from LLVM IR")


def _llc_extra_options(metadata: Dict[str, object], options: "MUSAOptions", capability: int) -> list[str]:
    uses_mulhi = bool(metadata.get("uses_mulhi_helper"))
    const_calc_opt = [] if uses_mulhi else ["-mtgpu-enable-const-calc=1"]

    uses_sqmma = bool(metadata.get("uses_sqmma"))
    enable_backend_opt = bool(options.enable_llc_opt or options.enable_backend_opt)
    llc_options_map = {
        (False, False): [*const_calc_opt],
        (True, False): [
            *const_calc_opt,
            "-mtgpu-alloc-shared-memory-from-zero=1",
        ],
        (False, True): [
            "-mtgpu-enable-const-calc=1",
            "-mtgpu-tiny-offset-hint=1",
            "-mtgpu-combine-instr-with-burst=1",
            "-mtgpu-combine-fop-instr=1",
        ],
        (True, True): [
            "-mtgpu-opt-level=1",
            "-mtgpu-combine-instr-with-burst=1",
            "-mtgpu-combine-fop-instr=1",
            "-misched=mtgpu-max-ilp",
        ],
    }
    opts = list(llc_options_map[(uses_sqmma, enable_backend_opt)])
    # This option is deliberately narrow: it suppresses only the SQMMA
    # optimized LLC scheduling flag when that flag is otherwise selected.
    if options.disable_max_ilp_scheduler:
        opts = [opt for opt in opts if opt != "-misched=mtgpu-max-ilp"]
    if capability == 22:
        opts.append("-mtgpu-alloc-shared-memory-from-zero=1")
    if options.llc_options:
        # Explicit scheduler and MTGPU optimization-level switches replace the
        # backend defaults. Several bundled llc versions reject conflicting
        # duplicates instead of applying a deterministic last-one-wins rule.
        user_opts = shlex.split(options.llc_options)
        filtered_user_opts = []
        override_prefixes = ("-misched=", "-mtgpu-opt-level=")
        for user_opt in user_opts:
            # The pass-manager -O level is emitted at a fixed command position
            # by ``_llc_opt_level`` below.
            if re.fullmatch(r"-O[0-3]", user_opt):
                continue
            if user_opt.startswith(override_prefixes):
                prefix = user_opt.split("=", 1)[0] + "="
                opts = [opt for opt in opts if not opt.startswith(prefix)]
            elif user_opt in opts:
                continue
            filtered_user_opts.append(user_opt)
        opts.extend(filtered_user_opts)
    return opts


def _decode_msgpack_value(buf: bytes, pos: int) -> Tuple[Any, int]:
    """Minimal dependency-free MsgPack decoder for MTGPU ELF `.note` metadata."""
    b = buf[pos]
    pos += 1
    if b <= 0x7F:
        return b, pos
    if b >= 0xE0:
        return b - 256, pos
    if 0x80 <= b <= 0x8F:
        n = b & 0x0F
        d = {}
        for _ in range(n):
            k, pos = _decode_msgpack_value(buf, pos)
            v, pos = _decode_msgpack_value(buf, pos)
            d[k] = v
        return d, pos
    if 0x90 <= b <= 0x9F:
        n = b & 0x0F
        arr = []
        for _ in range(n):
            v, pos = _decode_msgpack_value(buf, pos)
            arr.append(v)
        return arr, pos
    if 0xA0 <= b <= 0xBF:
        n = b & 0x1F
        return buf[pos:pos + n].decode("utf-8", "replace"), pos + n
    if b == 0xC0:
        return None, pos
    if b == 0xC2:
        return False, pos
    if b == 0xC3:
        return True, pos
    if b in (0xC4, 0xC5, 0xC6):
        fmt = {0xC4: ">B", 0xC5: ">H", 0xC6: ">I"}[b]
        sz = struct.calcsize(fmt)
        n = struct.unpack_from(fmt, buf, pos)[0]
        pos += sz
        return buf[pos:pos + n], pos + n
    if b == 0xCA:
        return struct.unpack_from(">f", buf, pos)[0], pos + 4
    if b == 0xCB:
        return struct.unpack_from(">d", buf, pos)[0], pos + 8
    if b in (0xCC, 0xCD, 0xCE, 0xCF, 0xD0, 0xD1, 0xD2, 0xD3):
        fmt = {
            0xCC: ">B",
            0xCD: ">H",
            0xCE: ">I",
            0xCF: ">Q",
            0xD0: ">b",
            0xD1: ">h",
            0xD2: ">i",
            0xD3: ">q",
        }[b]
        return struct.unpack_from(fmt, buf, pos)[0], pos + struct.calcsize(fmt)
    if b in (0xD9, 0xDA, 0xDB):
        fmt = {0xD9: ">B", 0xDA: ">H", 0xDB: ">I"}[b]
        sz = struct.calcsize(fmt)
        n = struct.unpack_from(fmt, buf, pos)[0]
        pos += sz
        return buf[pos:pos + n].decode("utf-8", "replace"), pos + n
    if b in (0xDC, 0xDD):
        fmt = ">H" if b == 0xDC else ">I"
        n = struct.unpack_from(fmt, buf, pos)[0]
        pos += struct.calcsize(fmt)
        arr = []
        for _ in range(n):
            v, pos = _decode_msgpack_value(buf, pos)
            arr.append(v)
        return arr, pos
    if b in (0xDE, 0xDF):
        fmt = ">H" if b == 0xDE else ">I"
        n = struct.unpack_from(fmt, buf, pos)[0]
        pos += struct.calcsize(fmt)
        d = {}
        for _ in range(n):
            k, pos = _decode_msgpack_value(buf, pos)
            v, pos = _decode_msgpack_value(buf, pos)
            d[k] = v
        return d, pos
    raise ValueError(f"Unsupported MsgPack marker: 0x{b:02x}")


def _mubin_private_memory_bytes(mubin_bytes: bytes) -> int:
    """Return total per-thread `.private_memory_size` bytes from an ELF64 MTGPU `.note`."""
    try:
        if len(mubin_bytes) < 64 or mubin_bytes[:4] != b"\x7fELF":
            return 0
        if mubin_bytes[4] != 2 or mubin_bytes[5] != 1:  # ELF64 little-endian
            return 0
        e_shoff = struct.unpack_from("<Q", mubin_bytes, 40)[0]
        e_shentsize, e_shnum, e_shstrndx = struct.unpack_from("<HHH", mubin_bytes, 58)
        if e_shoff == 0 or e_shnum == 0 or e_shstrndx >= e_shnum:
            return 0
        shstr_off = struct.unpack_from("<Q", mubin_bytes, e_shoff + e_shstrndx * e_shentsize + 24)[0]
        for i in range(e_shnum):
            off = e_shoff + i * e_shentsize
            sh_name, _, _, _, sh_offset, sh_size = struct.unpack_from("<IIQQQQ", mubin_bytes, off)
            end = mubin_bytes.index(b"\x00", shstr_off + sh_name)
            if mubin_bytes[shstr_off + sh_name:end] != b".note":
                continue
            note = mubin_bytes[sh_offset:sh_offset + sh_size]
            cursor = 0
            while cursor + 12 <= len(note):
                namesz, descsz, _ = struct.unpack_from("<III", note, cursor)
                name_start = cursor + 12
                name_bytes = note[name_start:name_start + namesz].rstrip(b"\x00")
                desc_start = name_start + ((namesz + 3) & ~3)
                desc_end = desc_start + descsz
                cursor = desc_start + ((descsz + 3) & ~3)
                if name_bytes != b"MTGPU" or desc_end > len(note):
                    continue
                obj, _ = _decode_msgpack_value(note[desc_start:desc_end], 0)
                if isinstance(obj, dict):
                    kernels = obj.get("mtgpu.kernels") or []
                    return sum(int(k.get(".private_memory_size", 0) or 0) for k in kernels if isinstance(k, dict))
    except Exception:
        return 0
    return 0


def _codegen_opt_level(options: "MUSAOptions", metadata: Dict[str, object], capability: int,
                       llc_major: Optional[int]) -> str:
    # MP31 llc 14 fails to select a system-scope atomic i64 load at -O0.
    # Use normal optimized lowering for that operation. Other FlagCX kernels
    # keep the existing workaround for optimized codegen crashes.
    needs_optimized_load = capability == 31 and llc_major == 14 and metadata.get("flagcx_system_i64_load")
    if metadata.get("uses_flagcx") and not needs_optimized_load:
        return "-O0"
    return _llc_opt_level(options)


def _llc_opt_level(options: "MUSAOptions") -> str:
    """Return the effective llc pass-manager optimization level."""
    level = "-O2"
    if not options.llc_options:
        return level
    for option in shlex.split(options.llc_options):
        if re.fullmatch(r"-O[0-3]", option):
            level = option
    return level


@dataclass(frozen=True)
class MUSAOptions:
    sqmma_descriptor_abi: str = "pointer"
    # Opt-in: TME transaction issuers must supply warp-uniform inputs.
    tme_issue_warp: bool = False
    # Retain side effects and input dependencies of unused empty register identities.
    lower_dead_tied_register_fences: bool = False
    num_warps: int = 4
    num_ctas: int = 1
    num_stages: int = 1
    warp_size: int = 32
    maxnreg: Optional[int] = None
    cluster_dims: tuple = (1, 1, 1)  # flagtree mthreads3.2
    enable_fp_fusion: bool = True
    launch_cooperative_grid: bool = False
    # MP31 has no cooperative-launch API; mesh grid/grid_axis barriers use an
    # ordinary launch plus zeroed global-scratch counters instead.
    supports_cooperative_grid: bool = False
    supported_fp8_dtypes: Tuple[str, ...] = ("fp8e5", )
    supported_fp8_storage_dtypes: Tuple[str, ...] = ("fp8e5", )
    supported_fp8_cast_dtypes: Tuple[str, ...] = ()
    custom_cast_fp8_dtypes: Tuple[str, ...] = ()
    async_copy_dtypes: Tuple[str, ...] = ()
    descriptor_dtypes: Tuple[str, ...] = ()
    deprecated_fp8_dot_operand_dtypes: Tuple[str, ...] = ()
    default_dot_input_precision: str = "ieee"
    allowed_dot_input_precisions: Tuple[str, ...] = ("ieee", "tf32", "tf32x3", "bf16x3", "bf16x6")
    max_num_imprecise_acc_default: int = 0
    sanitize_overflow: bool = True
    llc_path: Optional[str] = None
    lld_path: Optional[str] = None
    llc_asm_path: Optional[str] = None
    llc_options: Optional[str] = None
    enable_llc_opt: bool = False
    enable_backend_opt: bool = False
    disable_max_ilp_scheduler: bool = False
    disable_sqmma_m_split_preference: bool = False
    enable_fp8_burst2: bool = False
    fp8_downcast_burst4: bool = False
    exp2_vector_width: int = 1
    exp2_native: bool = False
    fp32_vector_width: int = 1
    local_max_vector_width: int = 1
    mp31_vector_arithmetic: bool = False
    canonicalize_lane_shuffles: bool = False
    enable_llvm_compat: bool = True
    extern_libs: Optional[tuple] = None
    debug: bool = False
    backend_name: str = "musa"
    supports_noinline: bool = True
    arch: Optional[str] = None
    instrumentation_mode: str = ""
    inplace_alias_pairs: str = ""
    # flagtree pipeline enhance: per-kernel switches of the MUSA pipelining
    # fixes (all gated at runtime by FLAGTREE_PIPELINE_ENHANCE).
    pipeline_enhance: bool = True
    pipeline_hoist_copy: bool = True
    pipeline_index_prefetch: bool = True
    pipeline_merge_loads: str = "all"
    pipeline_wgmma_carry: bool = True

    def __post_init__(self):
        if type(self.pipeline_enhance) is not bool:
            raise ValueError(f"pipeline_enhance must be a bool, got {self.pipeline_enhance!r}")
        if type(self.pipeline_hoist_copy) is not bool:
            raise ValueError(f"pipeline_hoist_copy must be a bool, got {self.pipeline_hoist_copy!r}")
        if type(self.pipeline_index_prefetch) is not bool:
            raise ValueError(f"pipeline_index_prefetch must be a bool, got {self.pipeline_index_prefetch!r}")
        if type(self.pipeline_wgmma_carry) is not bool:
            raise ValueError(f"pipeline_wgmma_carry must be a bool, got {self.pipeline_wgmma_carry!r}")
        if self.pipeline_merge_loads not in ("off", "all", "any"):
            raise ValueError("pipeline_merge_loads must be 'off', 'all' or 'any', "
                             f"got {self.pipeline_merge_loads!r}")
        default_libdir = Path(__file__).parent / "lib"
        extern_libs = {} if self.extern_libs is None else dict(self.extern_libs)
        if not extern_libs.get("libdevice", None):
            extern_libs["libdevice"] = knobs.musa.libdevice_path or str(default_libdir / "libdevice.31.bc")
        if self.arch is not None and _capability_from_arch(self.arch) == 31 and not extern_libs.get("printf", None):
            extern_libs["printf"] = knobs.musa.libprintf_path or str(default_libdir / "libprintf.bc")
        if Distributed is not None and "flagcx" not in extern_libs:
            extern_libs.update(Distributed().get_extern_libs())
        object.__setattr__(self, "extern_libs", tuple(extern_libs.items()))
        assert self.num_warps > 0 and (self.num_warps & (self.num_warps - 1)) == 0, \
            "num_warps must be a power of 2"

    def hash(self):
        hash_dict = dict(self.__dict__)
        if not hash_dict.get("inplace_alias_pairs"):
            hash_dict.pop("inplace_alias_pairs", None)
        llc_path, lld_path, llc_asm_path = _resolve_toolchain_paths(self)
        hash_dict["effective_llc_path"] = llc_path
        hash_dict["effective_lld_path"] = lld_path
        hash_dict["effective_llc_asm_path"] = llc_asm_path or ""
        hash_dict["effective_llc_major"] = _detect_llvm_major_version(llc_path)
        hash_dict["llc_tool_signature"] = _tool_version_signature(llc_path)
        hash_dict["lld_tool_signature"] = _tool_version_signature(lld_path)
        hash_dict["llc_asm_tool_signature"] = _tool_version_signature(llc_asm_path or "")
        hash_dict["musa_k128_sqmma_opt_in_live"] = os.getenv("TRITON_MUSA_ENABLE_K128_SQMMA", "") == "1"
        hash_dict["musa_pipeline_enhance_live"] = bool(self.pipeline_enhance)
        if hash_dict["extern_libs"]:
            if extern_libs_hash is not None:
                hash_dict["extern_libs"] = extern_libs_hash(hash_dict["extern_libs"])
            else:
                hash_dict["extern_libs"] = tuple((k, file_hash(v)) for k, v in sorted(hash_dict["extern_libs"]))
        key = "_".join([f"{name}-{val}" for name, val in sorted(hash_dict.items())])
        return hashlib.sha256(key.encode("utf-8")).hexdigest()


class MUSABackend(BaseBackend):

    _TME_TAIL_DIVISIBILITY_ATTR = "musa.tme_tail_divisibility"

    @staticmethod
    def parse_attr(desc):
        assert isinstance(desc, str)
        if desc == "D":
            return [["tt.divisibility", 16]]
        if desc in {"D8", "D4", "D2"}:
            return [["tt.divisibility", int(desc[1:])]]
        if desc in {"T4", "T2", "T1"}:
            return [[MUSABackend._TME_TAIL_DIVISIBILITY_ATTR, int(desc[1:])]]
        return []

    @staticmethod
    def get_int_specialization(arg, **kwargs):
        if not kwargs.get("align", False):
            return ""
        for divisor in (16, 8, 4, 2):
            if arg % divisor == 0:
                return "D" if divisor == 16 else f"D{divisor}"
        return ""

    @staticmethod
    def _resolve_jit_ast_value(node, scope):
        if isinstance(node, ast.Name):
            return scope.get(node.id)
        if isinstance(node, ast.Attribute):
            base = MUSABackend._resolve_jit_ast_value(node.value, scope)
            if base is None:
                return None
            return getattr(base, node.attr, None)
        return None

    @classmethod
    def _jit_function_uses_device_descriptor(cls, jit_function, seen=None):
        if jit_function is None:
            return False
        if seen is None:
            seen = set()
        identity = id(jit_function)
        if identity in seen:
            return False
        seen.add(identity)

        scope = jit_function.get_capture_scope()
        for node in ast.walk(jit_function.parse()):
            if not isinstance(node, ast.Call):
                continue
            callee = cls._resolve_jit_ast_value(node.func, scope)
            if (getattr(callee, "__triton_builtin__", False)
                    and getattr(callee, "__name__", "") == "make_tensor_descriptor"):
                return True
            if (callee is not None and callee.__class__.__name__ == "JITFunction"
                    and cls._jit_function_uses_device_descriptor(callee, seen)):
                return True
        return False

    def _uses_device_descriptor(self, jit_function):
        if jit_function is None:
            return True
        cache_key = jit_function.cache_key
        cached = self._device_descriptor_use_cache.get(cache_key)
        if cached is None:
            cached = self._jit_function_uses_device_descriptor(jit_function)
            self._device_descriptor_use_cache[cache_key] = cached
        return cached

    @staticmethod
    def _refine_specialization_key(arg, ty, key, align, refine_ints):
        if isinstance(arg, tuple) and isinstance(ty, tuple):
            old_keys = key if isinstance(key, tuple) else (None, ) * len(arg)
            new_keys = [
                MUSABackend._refine_specialization_key(value, child_ty, child_key, align, refine_ints)
                for value, child_ty, child_key in zip(arg, ty, old_keys)
            ]
            return type(arg)(*new_keys) if hasattr(arg, "_fields") else tuple(new_keys)

        if isinstance(arg, int) and not isinstance(arg, bool) and ty != "constexpr":
            return MUSABackend.get_int_specialization(arg, align=align) if refine_ints else key

        if (isinstance(ty, str) and ty.startswith("tensordesc<") and hasattr(arg, "shape") and hasattr(arg, "base")
                and hasattr(arg.base, "element_size")):
            tail_bytes = int(arg.shape[-1]) * int(arg.base.element_size())
            if tail_bytes % 4 == 0:
                return "T4"
            if tail_bytes % 2 == 0:
                return "T2"
            return "T1"

        return key

    def refine_specialization(self, bound_args, params, specialization, *, jit_function=None):
        refine_ints = self._uses_device_descriptor(jit_function)
        refined = list(specialization)
        for idx, (param, arg) in enumerate(zip(params, bound_args.values())):
            if param.do_not_specialize:
                continue
            ty, key = refined[idx]
            refined[idx] = (
                ty,
                self._refine_specialization_key(
                    arg,
                    ty,
                    key,
                    align=not param.do_not_specialize_on_alignment,
                    refine_ints=refine_ints,
                ),
            )
        return refined

    @staticmethod
    def supports_target(target: GPUTarget):
        return target.backend == "musa"

    def __init__(self, target: GPUTarget) -> None:
        super().__init__(target)
        self.binary_ext = "mubin"
        self._device_descriptor_use_cache = {}

    def set_env_option_defaults(self, options: dict) -> None:
        enabled = bool(knobs.musa.pipeline_enhance)
        options["pipeline_enhance"] = enabled
        if not enabled:
            options["pipeline_hoist_copy"] = False
            options["pipeline_index_prefetch"] = True
            options["pipeline_merge_loads"] = "off"
            options["pipeline_wgmma_carry"] = True
        else:
            options.setdefault("pipeline_hoist_copy", True)
            options.setdefault("pipeline_index_prefetch", True)
            options.setdefault("pipeline_merge_loads", "all")
            options.setdefault("pipeline_wgmma_carry", True)

    def parse_options(self, opts) -> Any:
        opts = dict(opts)
        if "k128_sqmma_opt_in" in opts:
            raise ValueError("k128_sqmma_opt_in is not a per-kernel MThreads option; "
                             "set TRITON_MUSA_ENABLE_K128_SQMMA=1 before compilation")
        arch = knobs.runtime.override_arch or opts.get("arch", None) or self.target.arch
        args = {"arch": _normalize_arch(arch)}
        capability = _capability_from_arch(args["arch"])
        if opts.get("sqmma_descriptor_abi", "pointer") not in ("pointer", "sdk_scalar", "sdk_scalar_volatile",
                                                               "native_mp31_sg16", "native_mp31_shared"):
            raise ValueError("sqmma_descriptor_abi must be pointer, sdk_scalar, sdk_scalar_volatile, "
                             "native_mp31_sg16, or native_mp31_shared")
        if opts.get("sqmma_descriptor_abi") in ("native_mp31_sg16", "native_mp31_shared") and capability != 31:
            raise ValueError("native MP31 descriptors require MP31")
        if type(opts.get("tme_issue_warp", False)) is not bool:
            raise ValueError("tme_issue_warp must be a bool")
        if opts.get("tme_issue_warp", False) and capability != 31:
            raise ValueError("tme_issue_warp is currently supported only on MP31")
        exp2_width = opts.get("exp2_vector_width", 1)
        if isinstance(exp2_width, bool) or not isinstance(exp2_width, int) or exp2_width not in (1, 2, 4):
            raise ValueError(f"exp2_vector_width must be 1, 2, or 4, got {exp2_width!r}")
        if type(opts.get("exp2_native", False)) is not bool:
            raise ValueError("exp2_native must be a bool")
        if opts.get("exp2_native", False) and exp2_width == 1:
            raise ValueError("exp2_native requires exp2_vector_width 2 or 4")
        fp32_width = opts.get("fp32_vector_width", 1)
        if type(fp32_width) is not int or fp32_width not in (1, 4):
            raise ValueError("fp32_vector_width must be 1 or 4")
        max_width = opts.get("local_max_vector_width", 1)
        if type(max_width) is not int or max_width not in (1, 4):
            raise ValueError("local_max_vector_width must be 1 or 4")
        if max_width == 4 and capability != 31:
            raise ValueError("local_max_vector_width 4 currently requires MP31")
        if type(opts.get("fp8_downcast_burst4", False)) is not bool:
            raise ValueError("fp8_downcast_burst4 must be a bool")
        if opts.get("fp8_downcast_burst4", False) and capability != 31:
            raise ValueError("fp8_downcast_burst4 currently requires MP31")
        if type(opts.get("lower_dead_tied_register_fences", False)) is not bool:
            raise ValueError("lower_dead_tied_register_fences must be a bool")
        for name in ("mp31_vector_arithmetic", "canonicalize_lane_shuffles", "pipeline_hoist_copy",
                     "pipeline_index_prefetch", "pipeline_wgmma_carry"):
            if name in opts and opts[name] is not None and type(opts[name]) is not bool:
                raise ValueError(f"{name} must be a bool")
        for name in ("mp31_vector_arithmetic", "canonicalize_lane_shuffles"):
            if opts.get(name) and capability != 31:
                raise ValueError(f"{name} requires MP31")
        if "pipeline_merge_loads" in opts and opts["pipeline_merge_loads"] is not None:
            if opts["pipeline_merge_loads"] not in ("off", "all", "any"):
                raise ValueError("pipeline_merge_loads must be 'off', 'all' or 'any', "
                                 f"got {opts['pipeline_merge_loads']!r}")
        # The bundled MTGPU llc currently only provides processors through
        # mp_32. Reject future numeric capabilities here rather than letting
        # instruction selection terminate the compiler process.
        if capability > 32:
            raise ValueError(f"Unsupported MUSA arch {args['arch']}: "
                             "this FlagTree toolchain supports capabilities up to 32")
        if opts.get("num_ctas", 1) > 1 and capability == 31:
            raise ValueError("num_ctas > 1 requires MUSA cluster launch support. "
                             f"Current target is {args['arch']} (capability {capability}).")
        if "enable_fp_fusion" not in opts:
            args["enable_fp_fusion"] = knobs.language.default_fp_fusion
        if "supported_fp8_dtypes" not in opts:
            supported_fp8_dtypes = {"fp8e5"}
            if capability >= 31:
                supported_fp8_dtypes.add("fp8e4nv")
            args["supported_fp8_dtypes"] = tuple(sorted(supported_fp8_dtypes))
        if "supported_fp8_storage_dtypes" not in opts:
            supported_fp8_storage_dtypes = set(opts.get("supported_fp8_dtypes") or args.get("supported_fp8_dtypes", ()))
            if capability >= 31:
                supported_fp8_storage_dtypes.update({"fp8e4b15", "fp8e4b8", "fp8e5b16"})
            args["supported_fp8_storage_dtypes"] = tuple(sorted(supported_fp8_storage_dtypes))
        storage_dtypes = opts.get("supported_fp8_storage_dtypes") or args.get("supported_fp8_storage_dtypes", ())
        if "supported_fp8_cast_dtypes" not in opts:
            # every storable fp8 dtype has a hardware or software cast lowering
            args["supported_fp8_cast_dtypes"] = tuple(storage_dtypes)
        if "custom_cast_fp8_dtypes" not in opts:
            custom_cast_fp8_dtypes = set()
            if capability >= 31:
                custom_cast_fp8_dtypes.update({"fp8e4b15", "fp8e4b8", "fp8e5b16"})
            args["custom_cast_fp8_dtypes"] = tuple(sorted(custom_cast_fp8_dtypes))
        if "async_copy_dtypes" not in opts:
            args["async_copy_dtypes"] = tuple(sorted(set(_MOVEMENT_DTYPES) | set(storage_dtypes)))
        if "descriptor_dtypes" not in opts:
            args["descriptor_dtypes"] = opts.get("async_copy_dtypes") or args.get("async_copy_dtypes", ())
        if "deprecated_fp8_dot_operand_dtypes" not in opts:
            args["deprecated_fp8_dot_operand_dtypes"] = ()
        if "llc_path" not in opts:
            args["llc_path"] = _select_tool_path("llc", knobs.musa.llc_path, lambda: knobs.musa.llc)
        if "lld_path" not in opts:
            args["lld_path"] = _select_tool_path("ld.lld", knobs.musa.lld_path, lambda: knobs.musa.lld)
        if "llc_asm_path" not in opts:
            args["llc_asm_path"] = _normalize_path(knobs.musa.llc_asm_path)
        if "llc_options" not in opts:
            args["llc_options"] = knobs.musa.llc_options
        if "enable_llc_opt" not in opts:
            args["enable_llc_opt"] = knobs.musa.enable_llc_opt
        if "enable_fp8_burst2" not in opts:
            args["enable_fp8_burst2"] = knobs.musa.enable_fp8_burst2
        if "enable_llvm_compat" not in opts:
            args["enable_llvm_compat"] = knobs.musa.enable_llvm_compat
        is_snapshot = "backend_name" in opts and isinstance(opts.get("pipeline_enhance"), bool)
        raw_pe = opts.get("pipeline_enhance", None)
        if raw_pe is not None and not isinstance(raw_pe, bool):
            raise ValueError(f"pipeline_enhance must be a bool, got {raw_pe!r}")
        if is_snapshot:
            args["pipeline_enhance"] = raw_pe
        elif not knobs.musa.pipeline_enhance:
            # FLAGTREE_PIPELINE_ENHANCE=0 is a global rollback whatever a kernel passes.
            args["pipeline_enhance"] = False
        elif raw_pe is None:
            args["pipeline_enhance"] = True
        else:
            args["pipeline_enhance"] = raw_pe
        maxnreg = opts.get("maxnreg", None)
        if maxnreg is not None and (not isinstance(maxnreg, int) or maxnreg <= 0):
            raise ValueError(f"maxnreg must be a positive integer, got {maxnreg!r}")
        # ``arch`` has already been resolved using the backend precedence
        # (runtime override, per-kernel option, then target) and canonicalized
        # above.  Do not copy the raw user spelling back over it here.
        args.update({
            k: opts[k]
            for k in MUSAOptions.__dataclass_fields__.keys()
            if k not in ("arch", "pipeline_enhance") and k in opts and opts[k] is not None
        })
        if "warp_size" not in args:
            args["warp_size"] = _warp_size_from_capability(capability)
        return MUSAOptions(**args)

    def pack_metadata(self, metadata):
        return (
            metadata.num_warps,
            metadata.num_ctas,
            metadata.shared,
        )

    def get_codegen_implementation(self, options):
        from triton.language.extra.musa import utils as musa_utils

        capability = _capability_from_arch(options.arch)
        codegen_fns = {
            "convert_custom_types": musa_utils.convert_custom_float8,
            "min_dot_size": min_dot_size(self.target),
        }
        # without the resolve_dot contract the semantic layer keeps the dot whitelist rules
        if knobs.language.low_precision_float:
            codegen_fns["resolve_dot"] = _make_resolve_dot(capability)
            codegen_fns["resolve_dot_scaled"] = _make_resolve_dot_scaled(capability)
        return codegen_fns

    def get_module_map(self) -> Dict[str, object]:
        try:
            from triton.language.extra.musa import libdevice as musa_libdevice  # type: ignore
            libdevice = musa_libdevice
        except Exception:
            from triton.language.extra import libdevice
        return {"triton.language.extra.libdevice": libdevice}

    def load_dialects(self, ctx):
        mthreads.load_dialects(ctx)
        if COMMON_IR_ENABLED and tle is not None:
            tle.load_dialects(ctx)
            tle.load_tile_dialects(ctx)

    @staticmethod
    def make_ttir(mod, metadata, opt, capability):
        pre_pm = ir.pass_manager(mod.context)
        pre_pm.enable_debug()
        passes.common.add_inliner(pre_pm)
        if COMMON_IR_ENABLED and tle is not None:
            tle.passes.commonir.add_to_ttgir(pre_pm, False)  # CommonIR(tile.*) -> ttg.local_*
        passes.ttir.add_rewrite_tensor_pointer(pre_pm)
        pre_pm.run(mod, "make_ttir_pre")

        pm = ir.pass_manager(mod.context)
        pm.enable_debug()
        requires_tail_fallback = capability >= 31 and mthreads.requires_tme_tail_pointer_fallback(mod)
        if _module_requires_descriptor_pointer_fallback(mod, capability) or requires_tail_fallback:
            passes.ttir.add_rewrite_tensor_descriptor_to_pointer(pm)
        passes.common.add_canonicalizer(pm)
        passes.ttir.add_combine(pm)
        passes.ttir.add_reorder_broadcast(pm)
        passes.common.add_cse(pm)
        passes.common.add_symbol_dce(pm)
        passes.ttir.add_loop_vectorize(pm)
        passes.ttir.add_loop_unroll(pm)
        pm.run(mod, "make_ttir")
        return mod

    @staticmethod
    def _add_assign_latencies(pm, opt):
        """Run assign_latencies and optional duplicate-load merging."""
        if opt.pipeline_enhance and hasattr(passes.ttgpuir, "add_merge_duplicate_loads"):
            passes.ttgpuir.add_assign_latencies(pm, opt.num_stages, opt.pipeline_index_prefetch)
            if opt.pipeline_merge_loads != "off":
                passes.ttgpuir.add_merge_duplicate_loads(pm, opt.pipeline_merge_loads)
        else:
            passes.ttgpuir.add_assign_latencies(pm, opt.num_stages)

    @staticmethod
    def _add_pipeline(pm, opt, dump_enabled):
        """Run MUSA loop lowering, expansion, SQMMA scheduling, and copy hoisting."""
        if opt.pipeline_enhance and hasattr(passes.ttgpuir, "add_merge_duplicate_loads"):
            mthreads.passes.ttgpuir.add_pipeline(
                pm,
                opt.num_stages,
                dump_enabled,
                opt.pipeline_index_prefetch,
                opt.pipeline_merge_loads,
                opt.pipeline_hoist_copy,
                opt.pipeline_wgmma_carry,
                True,
            )
        else:
            mthreads.passes.ttgpuir.add_pipeline(pm, opt.num_stages, dump_enabled)

    @staticmethod
    def make_ttgir(mod, metadata, opt, arch, capability):
        if opt.maxnreg is not None:
            mod.set_attr("ttg.maxnreg", ir.builder(mod.context).get_int32_attr(opt.maxnreg))
        if opt.disable_sqmma_m_split_preference:
            mod.set_attr(
                "musa_tle.disable_sqmma_m_split_preference",
                ir.builder(mod.context).get_int32_attr(1),
            )

        pm = ir.pass_manager(mod.context)
        dump_enabled = pm.enable_debug()
        emu_tf32 = capability >= 31

        # Keep the source pointer DAG visible in TTIR, just like the device
        # remote path. Fuse remote transfers only at the TTIR -> TTGIR boundary,
        # while pointer provenance and original argument ordinals are intact.
        # mthreads builds expose this under mthreads.tle (no standalone tle plugin).
        tle_mod = getattr(mthreads, "tle", None)
        if tle_mod is not None and hasattr(tle_mod, "passes"):
            tle_mod.passes.add_fuse_remote_transfers(pm)
            # flagtree tle distributed: after fuse, prepend lite device_comm/mem
            # params while remote transfer bindings still use pre-shift arg indices.
            if (DistributedRtContext().is_lite_mode and hasattr(tle_mod.passes, "add_params_for_distribution")):
                tle_mod.passes.add_params_for_distribution(pm)

        passes.ttir.add_convert_to_ttgpuir(pm, f"musa:{arch}", opt.num_warps, opt.warp_size, opt.num_ctas)
        passes.ttgpuir.add_coalesce(pm)
        passes.ttgpuir.add_f32_dot_tc(pm, emu_tf32)
        passes.ttgpuir.add_remove_layout_conversions(pm)
        passes.ttgpuir.add_optimize_thread_locality(pm)

        if hasattr(mthreads.passes.ttgpuir, "add_tle_optimize_local_pointer_async_stores"):
            mthreads.passes.ttgpuir.add_tle_optimize_local_pointer_async_stores(pm)
        if hasattr(mthreads.passes.ttgpuir, "add_tle_early_assign_memory_space"):
            mthreads.passes.ttgpuir.add_tle_early_assign_memory_space(pm)
        if hasattr(mthreads.passes.ttgpuir, "add_tle_select_encodings"):
            mthreads.passes.ttgpuir.add_tle_select_encodings(pm)
        if hasattr(mthreads.passes.ttgpuir, "add_tle_lower_exclusive_cumsum"):
            mthreads.passes.ttgpuir.add_tle_lower_exclusive_cumsum(pm)
        if hasattr(mthreads.passes.ttgpuir, "add_tle_insert_local_pointer_barriers"):
            mthreads.passes.ttgpuir.add_tle_insert_local_pointer_barriers(pm)
        if hasattr(mthreads.passes.ttgpuir, "add_tle_optimize_local_pointer_loads"):
            mthreads.passes.ttgpuir.add_tle_optimize_local_pointer_loads(pm)
        if hasattr(mthreads.passes.ttgpuir, "add_tle_optimize_local_pointer_stores"):
            mthreads.passes.ttgpuir.add_tle_optimize_local_pointer_stores(pm)
        if hasattr(mthreads.passes.ttgpuir, "add_tle_lower_sqmma"):
            mthreads.passes.ttgpuir.add_tle_lower_sqmma(pm)
        if hasattr(mthreads.passes.ttgpuir, "add_tle_lower_pipe"):
            mthreads.passes.ttgpuir.add_tle_lower_pipe(pm)
        mthreads.passes.ttgpuir.add_accelerate_matmul(pm)
        passes.ttgpuir.add_remove_layout_conversions(pm)
        mthreads.passes.ttgpuir.add_optimize_dot_operands(pm)
        mthreads.passes.ttgpuir.add_optimize_descriptor_encoding(pm)
        passes.ttir.add_loop_aware_cse(pm)

        if capability >= 31:
            passes.ttgpuir.add_fuse_nested_loops(pm)
            passes.common.add_canonicalizer(pm)
            passes.ttir.add_triton_licm(pm)
            passes.common.add_canonicalizer(pm)
            mthreads.passes.ttgpuir.add_optimize_accumulator_init(pm)
            passes.ttgpuir.add_combine_tensor_select_and_if(pm)
            MUSABackend._add_assign_latencies(pm, opt)
            passes.ttgpuir.add_schedule_loops(pm)
            MUSABackend._add_pipeline(pm, opt, dump_enabled)
        else:
            passes.ttgpuir.add_fuse_nested_loops(pm)
            passes.common.add_canonicalizer(pm)
            passes.ttir.add_triton_licm(pm)

        passes.common.add_canonicalizer(pm)
        passes.ttir.add_loop_aware_cse(pm)
        passes.ttgpuir.add_prefetch(pm)
        mthreads.passes.ttgpuir.add_optimize_dot_operands(pm)
        if hasattr(mthreads.passes.ttgpuir, "add_tle_lower_async_load"):
            mthreads.passes.ttgpuir.add_tle_lower_async_load(pm)
        passes.ttgpuir.add_coalesce_async_copy(pm)
        mthreads.passes.ttgpuir.add_tme_lowering(pm)
        mthreads.passes.ttgpuir.add_canonicalize_sqmma_result_conversions(pm)
        passes.ttgpuir.add_remove_layout_conversions(pm)
        mthreads.passes.ttgpuir.add_issue_barrier_insertion(pm)
        passes.ttgpuir.add_reduce_data_duplication(pm)
        passes.ttgpuir.add_reorder_instructions(pm)
        mthreads.passes.ttgpuir.add_convert_sqmma_to_mtgpu(pm)
        passes.ttir.add_loop_aware_cse(pm)
        passes.common.add_symbol_dce(pm)
        passes.common.add_sccp(pm)
        passes.common.add_cse(pm)
        passes.common.add_canonicalizer(pm)
        if capability == 31:
            mthreads.passes.ttgpuir.add_mark_inplace_loads(pm, opt.inplace_alias_pairs)
        if hasattr(mthreads.passes.ttgpuir, "add_tle_lower_barrier_allocations"):
            mthreads.passes.ttgpuir.add_tle_lower_barrier_allocations(pm)
        if hasattr(mthreads.passes.ttgpuir, "add_tle_lower_tme_transactions"):
            mthreads.passes.ttgpuir.add_tle_lower_tme_transactions(pm)
        if hasattr(mthreads.passes.ttgpuir, "add_tle_lower_barrier_operations"):
            mthreads.passes.ttgpuir.add_tle_lower_barrier_operations(pm)
        mthreads.passes.ttgpuir.add_finalize_barriers(pm)
        if hasattr(mthreads.passes.ttgpuir, "add_tle_prepare_warp_specialize"):
            mthreads.passes.ttgpuir.add_tle_prepare_warp_specialize(pm)
        if hasattr(mthreads.passes.ttgpuir, "add_tle_finalize_explicit_layouts"):
            mthreads.passes.ttgpuir.add_tle_finalize_explicit_layouts(pm)
        pm.run(mod, "make_ttgir")
        metadata["pipeline_wgmma_carry_applied"] = bool(
            mod.get_operation().get_bool_attr("flagtree.pipeline_wgmma_carry"))
        metadata["uses_sqmma"] = _module_uses_sqmma(mod)
        metadata["tle_remote_buffer_bindings"] = mod.get_operation().get_str_attr("tle.remote_buffer_bindings") or ""
        # launch_cooperative_grid may be toggled during frontend mesh/barrier
        # lowering; refresh metadata like nvidia so the launcher sees False on
        # MUSA (supports_cooperative_grid=False).
        metadata["launch_cooperative_grid"] = opt.launch_cooperative_grid
        metadata["cluster_dims"] = tuple(opt.cluster_dims)
        metadata["tensordesc_meta"] = mod.get_tensordesc_metadata()
        return mod

    @staticmethod
    def make_llir(src, metadata, options, arch):
        src.set_attr("musa.tme_issue_warp", ir.builder(src.context).get_int32_attr(int(options.tme_issue_warp)))
        from triton._C.libtriton import llvm

        src.set_attr("musa.sqmma_native_sg16",
                     ir.builder(src.context).get_int32_attr(int(options.sqmma_descriptor_abi == "native_mp31_sg16")))
        src.set_attr("musa.sqmma_native_shared",
                     ir.builder(src.context).get_int32_attr(int(options.sqmma_descriptor_abi == "native_mp31_shared")))
        src.set_attr("musa.exp2_vector_width", ir.builder(src.context).get_int32_attr(options.exp2_vector_width))
        src.set_attr("musa.exp2_native", ir.builder(src.context).get_int32_attr(int(options.exp2_native)))
        src.set_attr("musa.fp8_downcast_burst4",
                     ir.builder(src.context).get_int32_attr(int(options.fp8_downcast_burst4)))
        src.set_attr("musa.fp32_vector_width", ir.builder(src.context).get_int32_attr(options.fp32_vector_width))
        src.set_attr("musa.local_max_vector_width",
                     ir.builder(src.context).get_int32_attr(options.local_max_vector_width))
        mod = src
        total_num_warps = src.get_int_attr("ttg.total-num-warps")
        launch_num_warps = total_num_warps if total_num_warps is not None else options.num_warps
        metadata["num_warps"] = launch_num_warps
        pm = ir.pass_manager(mod.context)
        pm.enable_debug()
        capability = _capability_from_arch(arch)

        metadata["uses_sqmma"] = bool(metadata.get("uses_sqmma")) or _module_uses_sqmma(mod)

        has_static_ws = total_num_warps is not None and hasattr(mthreads.passes.ttgpuir,
                                                                "add_tle_lower_warp_specialize")
        passes.convert.add_scf_to_cf(pm)
        passes.convert.add_index_to_llvmir(pm)
        mthreads.passes.ttgpuir.add_allocate_shared_memory(pm, capability)
        passes.ttgpuir.add_allocate_global_scratch_memory(pm)
        mthreads.passes.ttgpuir.add_mtgpu_to_llvm(pm, capability)
        mthreads.passes.ttgpuir.add_to_llvmir(pm, capability, options.enable_fp8_burst2, options.mp31_vector_arithmetic)
        if has_static_ws:
            # The retained operation still owns the default and static worker
            # regions here. Lower their hardware barriers once, then emit
            # direct static CFG dispatch without control shared memory.
            mthreads.passes.ttgpuir.add_tle_lower_warp_specialize(pm)
            passes.convert.add_scf_to_cf(pm)
        passes.common.add_canonicalizer(pm)
        passes.common.add_cse(pm)
        passes.convert.add_cf_to_llvmir(pm)
        passes.convert.add_arith_to_llvmir(pm)
        passes.common.add_canonicalizer(pm)
        passes.common.add_cse(pm)
        passes.common.add_symbol_dce(pm)

        if not knobs.compilation.disable_line_info and not knobs.compilation.dump_ir_extract_di_local_variables:
            passes.llvmir.add_di_scope(pm)

        pm.run(mod, "make_llir")

        llvm.init_targets()
        context = llvm.context()
        llvm_mod = llvm.to_module(mod, context)
        mthreads.attach_datalayout(llvm_mod)

        if link_flagcx is not None and link_flagcx(llvm_mod, options.extern_libs, llvm, options.arch):
            metadata["uses_flagcx"] = True
        if options.extern_libs:
            inline_paths = [path for (name, path) in options.extern_libs if name not in ("printf", "flagcx")]
            printf_paths = [path for (name, path) in options.extern_libs if name == "printf"]
            if inline_paths:
                llvm.link_extern_libs(llvm_mod, inline_paths)
            if printf_paths:
                llvm.link_extern_libs(llvm_mod, printf_paths, force_inline=False)

        # Optimize with FlagCX definitions available for inlining.
        MUSABackend._optimize_llir_module(llvm_mod, metadata, capability)
        metadata["readonly_register_fence_count"] = (mthreads.lower_dead_tied_register_fences(llvm_mod)
                                                     if options.lower_dead_tied_register_fences else 0)
        if options.canonicalize_lane_shuffles:
            metadata["canonicalized_lane_shuffle_count"] = mthreads.canonicalize_lane_shuffles(llvm_mod)
        if options.mp31_vector_arithmetic:
            metadata["mp31_fp32_add_count"] = mthreads.lower_mp31_fp32_adds(llvm_mod)
        maxntidx = max(1, int(launch_num_warps) * int(options.warp_size))
        kernel_name_hint = src.get_entry_func_name() if hasattr(src, "get_entry_func_name") else ""
        mthreads.decorate_kernel_abi(llvm_mod, kernel_name_hint, maxntidx)
        if capability == 31 and metadata.get("uses_flagcx"):
            metadata["flagcx_system_i64_load"] = mthreads.has_musa_system_i64_load(llvm_mod)
        metadata["uses_mulhi_helper"] = mthreads.module_uses_mulhi_helper(llvm_mod)

        metadata["shared"] = src.get_int_attr("ttg.shared")

        ret = str(llvm_mod)
        metadata["uses_sqmma"] = bool(metadata.get("uses_sqmma")) or "llvm.musa.sqmma." in ret
        del llvm_mod
        del context
        metadata["global_scratch_size"] = src.get_int_attr("ttg.global_scratch_memory_size")
        metadata["global_scratch_align"] = src.get_int_attr("ttg.global_scratch_memory_alignment")
        return ret

    @staticmethod
    def _build_llvm_opt_flags(metadata: Dict[str, Any], capability: int) -> list:
        """Build the target-aware SLP contract for LLVM middle-end tuning.

        Triton 3.6's common optimizer enables SLP by default for all callers.
        MUSA must opt into the PH1 TTI path, or explicitly turn targetless SLP
        off for unsupported architectures and SQMMA kernels.  Returning the
        disable flag here is intentional: an empty flag list would preserve
        the common targetless SLP default and silently reintroduce the old
        unsafe behavior.
        """
        if (capability == 31 and not bool(metadata.get("uses_sqmma")) and _llvm_slp_enabled()):
            return [
                "enable-mtgpu-slp-vectorization",
                "mtgpu-slp-triple=mtgpu-mt-musa",
                "mtgpu-slp-cpu=mp_31",
            ]
        return ["disable-slp-vectorization"]

    @staticmethod
    def _optimize_llir_module(llvm_mod, metadata: Dict[str, Any], capability: int) -> None:
        llvm_flags = MUSABackend._build_llvm_opt_flags(metadata, capability)
        from triton._C.libtriton import llvm

        llvm.optimize_module(llvm_mod, llvm.OPTIMIZE_O3, "", "", llvm_flags)

    @staticmethod
    def make_mubin(src, metadata, opt, arch):
        if not isinstance(src, str):
            raise TypeError("Expected LLVM IR as a string for MUSA codegen")
        _check_static_shared_memory(metadata, arch)

        llc_path, lld_path, llc_asm_path = _resolve_toolchain_paths(opt)
        if not llc_path or not lld_path:
            raise RuntimeError("MUSA toolchain not configured. Set TRITON_MUSA_LLC_PATH/TRITON_MUSA_LLD_PATH "
                               f"(default {_DEFAULT_MUSA_PREFIX}).")

        ir_text = src
        if opt.sqmma_descriptor_abi in ("sdk_scalar", "sdk_scalar_volatile"):
            ir_text = _sdk_sqmma_descriptor_compat(ir_text, volatile=opt.sqmma_descriptor_abi.endswith("_volatile"))
        llc_major = _detect_llvm_major_version(llc_path)
        if opt.enable_llvm_compat:
            ir_text = _drop_unsupported_attrs(ir_text, llc_major)
            if _should_apply_llvm_compat(llc_major):
                ir_text = _llvm_compat(ir_text)
            elif llc_major == 20:
                ir_text = _strip_target_memory_kinds(ir_text)
                ir_text = _rewrite_lifetime_intrinsics_to_two_arg_form(ir_text)
        ir_text = _rewrite_llvm_scmp_ucmp_to_icmp(ir_text)

        if knobs.musa.dump_llir:
            print("// -----// MUSA LLVMIR Dump //----- //")
            print(ir_text)

        capability = _capability_from_arch(arch)
        llc_opts = [
            "-march=mtgpu",
            f"-mcpu=mp_{capability}",
            *_llc_opaque_pointer_options(llc_major),
            _codegen_opt_level(opt, metadata, capability, llc_major),
            "-filetype=obj",
        ]
        if not metadata.get("uses_flagcx"):
            llc_opts.extend(_llc_extra_options(metadata, opt, capability))

        tmp_dir = tempfile.mkdtemp(prefix="triton-musa-")
        tmp_path = Path(tmp_dir)
        keep_artifacts = True
        try:
            tmp_path = Path(tmp_dir)
            ll_file = tmp_path / "kernel.ll"
            obj_file = tmp_path / "kernel.o"
            mubin_file = tmp_path / "kernel.mubin"

            ll_file.write_text(ir_text)

            replace_llir = knobs.musa.replace_llir
            if replace_llir and Path(replace_llir).exists():
                ll_file = Path(replace_llir)
            kernel_name = _extract_kernel_name(ll_file.read_text())

            if llc_asm_path:
                llc_asm_major = _detect_llvm_major_version(llc_asm_path)
                asm_file = tmp_path / "kernel.s"
                asm_cmd = [
                    llc_asm_path,
                    str(ll_file),
                    "-march=mtgpu",
                    f"-mcpu=mp_{capability}",
                    *_llc_opaque_pointer_options(llc_asm_major),
                    _codegen_opt_level(opt, metadata, capability, llc_asm_major),
                    "-filetype=asm",
                    "-o",
                    str(asm_file),
                ]
                asm_cmd.extend(_llc_extra_options(metadata, opt, capability))
                _run_tool_command(
                    "llc-asm",
                    asm_cmd,
                    repro_dir=tmp_path,
                    dump_log=knobs.musa.dump_toolchain_log,
                )
                if knobs.musa.dump_muasm:
                    print("// -----// MUASM Dump //----- //")
                    print(asm_file.read_text())

            # FlagCX helpers are separate functions in the same module; PIC
            # avoids REL32 against non-preemptible locals under -shared.
            if metadata.get("uses_flagcx"):
                llc_opts = list(llc_opts) + ["-relocation-model=pic"]
            llc_cmd = [llc_path, str(ll_file), *llc_opts, "-o", str(obj_file)]
            _run_tool_command(
                "llc",
                llc_cmd,
                repro_dir=tmp_path,
                dump_log=knobs.musa.dump_toolchain_log,
            )

            lld_cmd = [lld_path, "-flavor", "gnu", "-shared", "-Bsymbolic", str(obj_file), "-o", str(mubin_file)]
            _run_tool_command(
                "ld.lld",
                lld_cmd,
                repro_dir=tmp_path,
                dump_log=knobs.musa.dump_toolchain_log,
            )

            replace_mubin = knobs.musa.replace_mubin
            if replace_mubin and Path(replace_mubin).exists():
                mubin_file = Path(replace_mubin)

            metadata["name"] = kernel_name
            result = mubin_file.read_bytes()
            metadata["mubin_private_memory_bytes"] = _mubin_private_memory_bytes(result)
            keep_artifacts = False
            return result
        finally:
            if not keep_artifacts:
                shutil.rmtree(tmp_dir, ignore_errors=True)

    # begin flagtree pipeline enhance
    def _make_mubin_with_carry_guard(self, src, metadata, options, arch, capability, source_ir):
        """Assemble, and revert SQMMA carry when it causes MTGPU RA failure or extra spills.

        Keeping the SQMMA accumulator in flight across loop iterations can raise
        register pressure on large tiles, either triggering a recoverable MTGPU
        RA failure (`PTXASError`) or spilling per-thread registers to local stack
        (`.private_memory_size` in the MTGPU ELF `.note`). When carry was
        applied (`pipeline_wgmma_carry_applied`), retry lowering once with
        `pipeline_wgmma_carry=False` and replace the lowering via
        `ReplaceLowering` if the retry recovers from RA failure or spills less.
        """
        can_retry = (bool(options.pipeline_enhance) and bool(metadata.get("pipeline_wgmma_carry_applied"))
                     and "ttir" in source_ir and not metadata.get("ir_override") and not knobs.compilation.override
                     and not knobs.compilation.use_ir_loc and knobs.runtime.add_stages_inspection_hook is None
                     and not knobs.musa.replace_llir and not knobs.musa.replace_mubin)

        def _probe_without_carry():
            probe_options = dataclass_replace(options, pipeline_wgmma_carry=False)
            probe_metadata = dict(metadata)
            context = ir.context()
            ir.load_dialects(context)
            self.load_dialects(context)
            try:
                from flagtree import _flagprism

                _flagprism.load_dialects(context)
            except Exception:
                pass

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

            mod = self.make_ttgir(
                parse_module(source_ir["ttir"], ".ttir"),
                probe_metadata,
                probe_options,
                arch,
                capability,
            )
            ttgir = str(mod)
            llir = self.make_llir(mod, probe_metadata, probe_options, arch)
            probe_mubin = self.make_mubin(llir, probe_metadata, probe_options, arch)
            # Only update the changed carry option; preserve lowering-derived
            # metadata (such as ttg.total-num-warps -> metadata["num_warps"]).
            probe_metadata["pipeline_wgmma_carry"] = False
            products = {
                "ttgir": parse_module(ttgir, ".ttgir"),
                "llir": llir,
                "mubin": probe_mubin,
            }
            return products, probe_metadata

        try:
            mubin = self.make_mubin(src, metadata, options, arch)
        except PTXASError as orig_err:
            if not can_retry:
                raise
            try:
                products, probe_metadata = _probe_without_carry()
            except Exception:
                raise orig_err
            raise ReplaceLowering(
                products,
                probe_metadata,
                "wgmma carry failed MTGPU register allocation; recovered without carry",
            )

        spills = int(metadata.get("mubin_private_memory_bytes", 0) or 0)
        if not can_retry or spills == 0:
            return mubin

        try:
            products, probe_metadata = _probe_without_carry()
        except Exception:
            return mubin
        probe_spills = int(probe_metadata.get("mubin_private_memory_bytes", 0) or 0)
        if probe_spills < spills:
            raise ReplaceLowering(
                products,
                probe_metadata,
                f"wgmma carry spills {spills} private bytes, {probe_spills} without it",
            )
        return mubin

    # end flagtree pipeline enhance

    def add_stages(self, stages, options, language):
        arch = options.arch
        capability = _capability_from_arch(arch)
        if language == Language.TRITON:
            stages["ttir"] = lambda src, metadata: self.make_ttir(src, metadata, options, capability)
            stages["ttgir"] = lambda src, metadata: self.make_ttgir(src, metadata, options, arch, capability)
        elif language == Language.GLUON:
            raise RuntimeError("MUSA backend does not support GLUON yet")
        stages["llir"] = lambda src, metadata: self.make_llir(src, metadata, options, arch)
        stages["mubin"] = lambda src, metadata: self.make_mubin(src, metadata, options, arch)
        # begin flagtree pipeline enhance: retain TTIR so the carry guard can
        # lower the kernel once more with pipeline_wgmma_carry=False on spill
        # or recoverable MTGPU register-allocation failure.
        source_ir = {}
        if language == Language.TRITON:
            make_ttgir = stages["ttgir"]

            def make_ttgir_keeping_ttir(src, metadata):
                if options.pipeline_enhance and options.pipeline_wgmma_carry:
                    source_ir["ttir"] = str(src)
                return make_ttgir(src, metadata)

            stages["ttgir"] = make_ttgir_keeping_ttir
        stages["mubin"] = lambda src, metadata: self._make_mubin_with_carry_guard(src, metadata, options, arch,
                                                                                  capability, source_ir)
        # end flagtree pipeline enhance
        if knobs.runtime.add_stages_inspection_hook is not None:
            knobs.runtime.add_stages_inspection_hook(self, stages, options, language, arch)

    @functools.lru_cache()
    def hash(self):
        version = get_musa_version()
        return f"{version}-{self.target.arch}"
