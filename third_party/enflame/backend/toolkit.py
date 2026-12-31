#
# Copyright 2024 Enflame. All Rights Reserved.
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#  http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.
#
import functools
import os
import re
from pathlib import Path
import subprocess
from typing import Any

device_name = "gcu"
datadir = os.getenv("TRITON_GCU_PATH") or "/opt/triton_gcu"

TOOLKIT_PATH = os.path.join(datadir, "bin")
RUNTIME_PATH = os.path.join(datadir, "lib")

PY_TOOLS_PATH = Path(__file__).parent


# The triton-gcu deb installs its tools under $TRITON_GCU_PATH (default
# /opt/triton_gcu).  Installing that deb is optional for the GCU500/draco
# target, whose compiler is carried by the triton-gcu-triton38-nda wheel
# (see resolve_gcu500_tool), so the directory may legitimately be missing.
# Do not fail at import time -- the module is imported on every arch path --
# and only complain when a deb-provided tool is actually going to be used.
def _require_toolkit_tool(cmd):
    if not os.path.isdir(datadir):
        raise Exception("Cannot find data directory in " + datadir)
    tool = os.path.join(TOOLKIT_PATH, cmd)
    if not os.path.isfile(tool):
        raise Exception("Cannot find " + tool + " in data directory " + datadir)
    return tool


# toolkit
def _run_command(cmd, content, *args):
    if not isinstance(content, str):
        content = str(content)
    result = subprocess.run([_require_toolkit_tool(cmd)] + list(args), input=content, capture_output=True, text=True,
                            encoding="utf-8", errors='replace')
    if result.returncode != 0:
        raise Exception(result.stderr)
    # print(__file__, "run command: \n", [os.path.join(TOOLKIT_PATH, cmd)] + list(args))
    # print subprocess std::cerr << log to terminator
    print(result.stderr)
    return result.stdout


def _run_command2(cmd, content, *args):
    if not isinstance(content, str):
        content = str(content)
    result = subprocess.run([PY_TOOLS_PATH / cmd] + list(args), input=content, capture_output=True, text=True,
                            encoding="utf-8", errors='replace')
    if result.returncode != 0:
        raise Exception(result.stderr)
    # print(__file__, "run command: \n", [os.path.join(PY_TOOLS_PATH, cmd)] + list(args))
    # print(subprocess.stderr)
    print(result.stderr)
    return result.stdout


# Module-level cache to avoid reloading .so files for each arch
_gcu_opt_module_cache: dict[str, Any] = {}

# ===== GCU500 Target Configuration =====


def get_gcu500_target_constants():
    """Query EFGCU target triple/mcpu from the C++ backend.
    Returns: (triple, mcpu) tuple
    Falls back to hardcoded values when extension is not available.
    """
    try:
        gcu500 = _load_gcu_opt_module('gcu500')
        if gcu500 is not None:
            return gcu500.TARGET_TRIPLE, gcu500.TARGET_MCPU
    except (ImportError, AttributeError):
        pass
    return "efgcu-enflame-tops", "efgcu500"


def get_gcu500_triple():
    """Get EFGCU target triple."""
    return get_gcu500_target_constants()[0]


def get_gcu500_mcpu():
    """Get EFGCU target mcpu."""
    return get_gcu500_target_constants()[1]


def get_tops_home():
    """Get TOPS installation home directory."""
    return os.environ.get("TOPS_HOME", "/opt/tops")


# caps 4.2 moved the Draco (GCU500) compiler out of $TOPS_HOME/bin into its own
# LLVM 22 tree, and that tree also carries the libdevice bitcode the compiler
# links against.  Both the tools and the library are therefore resolved from
# one root, so the whole GCU500 pipeline has a single place to change.
GCU500_LLVM_SUBDIR = "llvm22"
GCU500_LIBDEVICE = "gculibdevice.efgcu_tops.bc"

# caps 4.3 retired the EFGCU LLVM-IR -> machine-code backend.  `llc` now refuses
# every IR input with
#   LLVM ERROR: EFGCU: the LLVM-IR backend has been retired. ...
#   Compile .epx files with the epxas tool instead.
# and `clang` no longer knows the "efgcu-enflame-tops" triple at all.  The
# replacement interface is an EPX assembly step, which is the only flow this
# module implements: the `efepx64` target still selects and emits *text*
# (`--filetype=asm`, PTX-like ".version/.target" syntax, one file per kernel),
# and `epxas` assembles that text into the object file the rest of the pipeline
# (objcopy -> lld -> bundler) expects.
#
# The EPX target registers `efgcu500` as its CPU and ships the same libdevice
# bytes as the retired path (gculibdevice.efepx_tops.bc and
# gculibdevice.efgcu_tops.bc are identical in 4.3), so kurama's IR and
# libdevice do not change - only the llc output format and the extra epxas call.
#
# The kernel entry also needs the `epx_kernel` calling convention, which
# patch_llir applies in C++ (it cannot go through llvm::parseIR).  With the
# retired `efgcu_kernel` CC the .epx declared `.visible .func` instead of
# `.visible .entry`, so `epxas` emitted a plain device function -- no kernel
# prologue (param_base / barrier / stack setup), STT_FUNC instead of
# STT_GNU_IFUNC -- and `topsModuleLoadData` rejected the image with
#   Code: 303, "initialization of the shared library failed".
# `epx_kernel` restores `.entry`, the prologue and the IFUNC export.
GCU500_EPX_ARCH = "efepx64"


def gcu500_epx_triple() -> str:
    """efgcu-enflame-tops -> efepx64-enflame-tops (keep the vendor/OS fields)."""
    triple = get_gcu500_triple()
    parts = triple.split("-")
    parts[0] = GCU500_EPX_ARCH
    return "-".join(parts)


def gcu500_tops_path(*subpath: str) -> str:
    """A path inside the TOPS LLVM 22 tree that ships the Draco compiler."""
    return os.path.join(get_tops_home(), GCU500_LLVM_SUBDIR, *subpath)


def resolve_gcu500_tool(name: str) -> str:
    """Resolve the full path to a GCU500 tool (llc, lld, clang-offload-bundler, ...).

    Looked up in the wheel first (python/triton/bin/{name}, where the build puts
    the GCU opt/translate tools), then in the TOPS LLVM 22 tree.  Raises
    FileNotFoundError if neither has it.
    """
    candidates = [
        os.path.join(os.path.dirname(os.path.abspath(__file__)), "bin", name),
        gcu500_tops_path("bin", name),
    ]
    for candidate in candidates:
        if os.path.isfile(candidate):
            return candidate
    raise FileNotFoundError(f"Cannot find '{name}' in {gcu500_tops_path('bin')}. Install a TOPS "
                            f"package that ships the GCU500 LLVM {GCU500_LLVM_SUBDIR} toolchain.")


def resolve_gcu500_libdevice() -> str:
    """The libdevice bitcode belonging to that same LLVM 22 toolchain.

    It has to be the one shipped with llc/lld above: the other copy a TOPS
    install carries ($TOPS_HOME/lib/gcu) is built by LLVM 18, and linking it
    into an LLVM 22 module leaves __ef_* helpers the linker cannot resolve.
    """
    return gcu500_tops_path("lib", "gcu", GCU500_LIBDEVICE)


# ===== GCU Pipeline API =====


class Pipeline:
    """Pure-Python wrapper around the C pipeline_* functions.

    Uses flat functions (no custom Python types) so that Python's GC
    never traverses C-owned memory.
    """

    def __init__(self, mod):
        self._mod = mod
        self._handle = mod.pipeline_create()

    def add_pass(self, name, options=''):
        self._mod.pipeline_add_pass(self._handle, name, options)

    def run(self, input_ir):
        return self._mod.pipeline_run(self._handle, input_ir)

    def __del__(self):
        if getattr(self, '_handle', 0):
            self._mod.pipeline_destroy(self._handle)
            self._handle = 0


def get_gcu_pipeline_class(arch):
    """Get a factory that creates Pipeline instances for the given arch.

    Returns a callable (not a class) so existing call sites still work:
        PipelineClass = get_gcu_pipeline_class('gcu300')
        pipeline = PipelineClass()   # -> Pipeline wrapping gcu300
    """
    mod = _load_gcu_opt_module(arch)

    def _factory():
        return Pipeline(mod)

    return _factory


def _load_gcu_opt_module(arch):
    """Load the in-process pybind11 .so for the given arch (cached)."""
    if arch in _gcu_opt_module_cache:
        return _gcu_opt_module_cache[arch]

    import importlib.util
    if importlib.util.find_spec("triton.backends.enflame") is None:
        mod = __import__(f'triton_gcu.triton._triton_{arch}', fromlist=[f'_triton_{arch}'])
        _gcu_opt_module_cache[arch] = mod
        return mod
    else:
        mod = __import__(f'triton.backends.enflame._triton_{arch}', fromlist=[f'_triton_{arch}'])
        _gcu_opt_module_cache[arch] = mod
        return mod


def triton_gcu_opt(content, *args, arch):
    passes = ["-mlir-print-op-generic"] + list(args)
    if arch == "gcu410":
        arch = "gcu400"

    # Prefer in-process .so (no subprocess overhead).
    try:
        mod = _load_gcu_opt_module(arch)
        return mod.run_opt(str(content) if not isinstance(content, str) else content, passes)
    except (ImportError, AttributeError):
        pass

    return _run_command2(f"triton-{arch}-opt", content, *passes)


def gcu_compiler_opt(content, *args):
    passes = ["-mlir-print-op-generic"] + list(args)
    return _run_command("gcu-compiler-opt", content, *passes)


def compile(content, *args):
    return _run_command("gcu-compiler-compile", content, *args)


# Return the boolean value of an environment variable.
#
# Helpful environment variables:
#
# - "MLIR_ENABLE_DUMP=1` dumps the IR before every MLIR pass Triton runs and
# the IR after every MLIR pass GCU runs.
def get_bool_env(env, defaultValue=False):
    s = os.getenv(env, "").lower()
    if (s == "1" or s == "true" or s == "on"):
        return True
    if (s == "0" or s == "false" or s == "off"):
        return False
    return defaultValue


# The pass options make_llir hands to gcu-compiler-opt for a kernel that needs
# 64-bit integers. 'enable_i64' is newer than some toolkits still in the field:
# the tops1.9.10 toolkit answers with the marker below, and since the error is
# raised while the pass is being constructed it fails every kernel, not only the
# ones that use i64.
_ENABLE_I64_PROBE_OPTIONS = "--convert-gpu-to-gcu=chipset=gcu300 vector-bit-width=4096 enable_i64=true"
_UNKNOWN_ENABLE_I64_MARKER = "no such option enable_i64"


@functools.lru_cache(maxsize=None)
def toolkit_supports_enable_i64():
    """Whether the toolkit's pass-options parser knows 'enable_i64'.

    Asked of the toolkit rather than inferred from its version, because whether
    the option exists is an implementation detail of whichever gcu-compiler-opt
    the user installed. A pass-options error is reported while the pass is being
    constructed, before any IR is visited, so an empty module is enough to get an
    answer. The exit status is deliberately ignored: a toolkit that knows the
    option may still object to an empty module.

    An inconclusive probe (no toolkit, timeout, crash) reports True. Dropping the
    option for a kernel that needs it would run 64-bit code through passes that
    cannot handle it, which is worse than letting the toolkit reject the command.

    Set TRITON_GCU_ENABLE_I64 to 0 or 1 to skip the probe.  Any other value
    falls back to True, matching the conservative default below: an unusable
    override must not silently drop the option.
    """
    override = os.getenv("TRITON_GCU_ENABLE_I64")
    if override is not None:
        return get_bool_env("TRITON_GCU_ENABLE_I64", True)

    cmd = [os.path.join(TOOLKIT_PATH, "gcu-compiler-opt"), _ENABLE_I64_PROBE_OPTIONS]
    try:
        result = subprocess.run(cmd, input="module {}\n", capture_output=True, text=True, encoding="utf-8",
                                errors='replace', timeout=60)
    except (OSError, subprocess.SubprocessError):
        return True
    return _UNKNOWN_ENABLE_I64_MARKER not in (result.stderr or "")


# The pass option make_llir hands to gcu-compiler-opt when line info is enabled.
# Toolkits built without the debug-info scope pass reject it, and the rejection
# happens while the pipeline is being constructed, so every kernel compiled with
# TRITON_DISABLE_LINE_INFO=0 fails before any IR is visited.
_DEBUG_INFO_SCOPE_OPTION = "--ensure-debug-info-scope-on-llvm-func"
_UNKNOWN_DEBUG_INFO_SCOPE_MARKER = "Unknown command line argument '" + _DEBUG_INFO_SCOPE_OPTION + "'"


@functools.lru_cache(maxsize=None)
def toolkit_supports_debug_info_scope():
    """Whether the toolkit knows '--ensure-debug-info-scope-on-llvm-func'.

    Same probe contract as toolkit_supports_enable_i64: asked of the installed
    gcu-compiler-opt, the exit status is ignored (a toolkit that knows the
    option may still object to an empty module), and an inconclusive probe
    reports True so the option is not silently dropped where it exists.  A
    toolkit without the pass still gets line info from the TTIR passes; only
    the extra LLVM-level scope fixup is skipped.
    """
    cmd = [os.path.join(TOOLKIT_PATH, "gcu-compiler-opt"), _DEBUG_INFO_SCOPE_OPTION]
    try:
        result = subprocess.run(cmd, input="module {}\n", capture_output=True, text=True, encoding="utf-8",
                                errors='replace', timeout=60)
    except (OSError, subprocess.SubprocessError):
        return True
    return _UNKNOWN_DEBUG_INFO_SCOPE_MARKER not in (result.stderr or "")


def normalize_float_literals(llir_str: str) -> str:
    """Rewrite float immediates into a form LLVM's parser accepts.

    The EFGCU LLVM printer (caps' libtriton_gcu500_core) spells float constants
    in ways no LLVM tool parses, and answers "expected value token" when the
    text is loaded again (llvm-link, llc):

      - ``f0x<8 hex digits>`` for a finite value, e.g.
        ``fmul float %x, f0x3F3504F3``
      - bare non-finite words, e.g. ``select i1 %7, float %9, float +qnan``
        or the untyped ``fcmp une float %x, +inf`` form the inlined libdevice
        produces

    Rewrite all of them to the classic LLVM hex-float form (``0x`` + the
    IEEE754 *double* bits of the value), which every LLVM release accepts for a
    ``float``/``double`` immediate.  Decimal literals get the same treatment:
    the TOPS llc rejects those for float types, and the printer is free to emit
    either spelling.

    Idempotent: the rewritten form does not match any of the patterns.
    """
    import re
    import struct

    def bits32_to_llvm_hex(bits32: int) -> str:
        fval = struct.unpack("<f", struct.pack("<I", bits32))[0]
        dbits = struct.unpack("<Q", struct.pack("<d", fval))[0]
        return f"0x{dbits:016X}"

    def repl_f0x(m: re.Match) -> str:
        return bits32_to_llvm_hex(int(m.group(1), 16))

    def repl_dec(m: re.Match) -> str:
        bits32 = struct.unpack("<I", struct.pack("<f", float(m.group(1))))[0]
        return bits32_to_llvm_hex(bits32)

    def half_bits(value: float) -> int:
        """IEEE754 binary16 bits, rounding like the hardware does."""
        return struct.unpack("<H", struct.pack("<e", value))[0]

    def bfloat_bits(value: float) -> int:
        """bfloat16 bits: the top half of the binary32 pattern (round to odd
        is not needed here - the printer only emits values it already holds)."""
        bits32 = struct.unpack("<I", struct.pack("<f", value))[0]
        return (bits32 >> 16) & 0xFFFF

    def make_repl_half(kind: str):
        """Decimal -> ``0xH<4 hex>`` (half) / ``0xR<4 hex>`` (bfloat).

        llc rejects a decimal immediate for a 16-bit float type
        ("floating point constant invalid for type"), and the 16-bit types do
        not accept the 64-bit ``0x`` form either: LLVM spells them with the
        ``0xH`` / ``0xR`` prefixes.
        """
        conv = half_bits if kind == "half" else bfloat_bits
        prefix = "0xH" if kind == "half" else "0xR"

        def repl(m: re.Match) -> str:
            return f"{prefix}{conv(float(m.group(1))):04X}"

        return repl

    #: Exponent field of a float/double infinity or NaN, already shifted into
    #: the double bit layout the rewritten literal uses.
    _EXP_ALL_ONES = 0x7FF << 52

    def nonfinite_to_llvm_hex(sign: str, word: str, payload: str | None) -> str:
        """``+qnan(0x3FFFFF)`` -> the double-bits hex float of the same value.

        caps' printer writes a non-finite constant in three parts: sign,
        the word (inf/nan/qnan/snan) and, for a NaN, its payload in
        parentheses.  The payload only carries the low 22 mantissa bits (`q`/`s`
        says whether the quiet bit is set), which is exactly how it maps onto
        the double mantissa after shifting by 52 - 23.
        """
        negative = 1 if sign == "-" else 0
        if word == "inf":
            dbits = (negative << 63) | _EXP_ALL_ONES
        else:
            mantissa = (int(payload, 0) & 0x3FFFFF) if payload else 0
            if word in ("qnan", "nan"):
                mantissa |= 0x400000  # quiet bit
            elif mantissa == 0:
                mantissa = 1  # a signalling NaN needs a non-zero mantissa
            dbits = (negative << 63) | _EXP_ALL_ONES | (mantissa << 29)
        return f"0x{dbits:016X}"

    def repl_nonfinite(m: re.Match) -> str:
        return nonfinite_to_llvm_hex(m.group(1), m.group(2).lower(), m.group(3))

    def repl_hex_payload(m: re.Match) -> str:
        """Merge caps' ``0x7FF8000000000000(0x3FFFFF)`` NaN payload into the hex.

        Once the constant has been rewritten to hex, a round trip through caps'
        parser/printer re-attaches the mantissa payload in parentheses (a
        spelling LLVM rejects).  Keep the payload: it is the low 22 mantissa
        bits, which live at bit 29 in the double layout.
        """
        bits = int(m.group(1), 16)
        payload = int(m.group(2), 0) & 0x3FFFFF
        return f"0x{(bits & ~(0x3FFFFF << 29)) | (payload << 29):016X}"

    lit = re.compile(r"(?<![A-Za-z0-9_.])"
                     r"(-?(?:\d+\.\d*|\.\d+)(?:[eE][+-]?\d+)?)"
                     r"(?![fFdDxX0-9.])")
    f0x = re.compile(r"\bf0x([0-9A-Fa-f]{8})\b")
    # A non-finite word is only a constant where a float/double value can appear,
    # and caps' printer puts it after the type ("float +qnan"), after the
    # operand comma ("fcmp une float %x, +inf") or inside a phi incoming list
    # ("[ +inf, %bb ]").  Requiring it to be a whole token - not part of an
    # identifier or attribute name such as @__ef_inf or "no-nans-fp-math" -
    # covers all three without touching anything else on the line.
    nonfinite = re.compile(
        r"(?<![A-Za-z0-9_.@%$#\"])([+-]?)(qnan|snan|nan|inf)(?![A-Za-z0-9_])"
        r"(?:\((0[xX][0-9A-Fa-f]+|\d+)\))?",
        re.IGNORECASE,
    )
    hex_payload = re.compile(r"\b(0[xX][0-9A-Fa-f]{16})\((0[xX][0-9A-Fa-f]+|\d+)\)")

    out_lines = []
    for line in llir_str.splitlines(keepends=True):
        if line.lstrip().startswith("!"):
            out_lines.append(line)
            continue
        # 16-bit float types first: "half"/"bfloat" lines must not fall into the
        # "float" branch below (that would rewrite them to the 64-bit 0x form,
        # which llc rejects for a 16-bit type).
        if "half" in line:
            line = lit.sub(make_repl_half("half"), line)
        elif "bfloat" in line:
            line = lit.sub(make_repl_half("bfloat"), line)
        elif "float" in line:
            line = f0x.sub(repl_f0x, line)
            line = nonfinite.sub(repl_nonfinite, line)
            line = hex_payload.sub(repl_hex_payload, line)
            line = lit.sub(repl_dec, line)
        elif "double" in line:
            # Leave decimal literals alone here: repl_dec reproduces f32
            # precision, which would silently round a double constant.  They
            # are valid LLVM as printed; only the non-finite words are not.
            line = nonfinite.sub(repl_nonfinite, line)
            line = hex_payload.sub(repl_hex_payload, line)
        out_lines.append(line)
    return "".join(out_lines)


def _gcu500_llc_flags(enable_fp_fusion: bool = True) -> list[str]:
    """Shared llc flags for GCU500 EPX assembly emission.

    Use ``--fp-contract=on`` (not ``fast``) so llc only contracts ops that
    already carry IR ``contract`` FMF; unmarked libdevice ops stay unfused.
    ``off`` disables contraction. Do not pass ``-disable-machine-licm``.
    """
    flags = [
        resolve_gcu500_tool("llc"),
        f"-march={GCU500_EPX_ARCH}",
        f"-mtriple={gcu500_epx_triple()}",
        f"-mcpu={get_gcu500_mcpu()}",
        "-O3",
        "--relocation-model=pic",
        "-vectorize-slp=false",
        "--vectorize-loops=false",
    ]
    # Lazy import: backend imports toolkit at module load.
    from triton.backends.enflame.backend import _triton_version
    if _triton_version() >= (3, 8):
        # on = contract-FMF only; fast would also fuse unmarked libdevice ops.
        flags.append("--fp-contract=" + ("on" if enable_fp_fusion else "off"))
    return flags


def compile_llir_to_asm_gcu500(llir_str: str, kernel_name: str = "kernel", enable_fp_fusion: bool = True) -> str:
    """LLIR -> EPX asm (llc --filetype=asm). Single llc entry point."""
    import tempfile
    import subprocess

    with tempfile.TemporaryDirectory() as tmpdir:
        ll_path = os.path.join(tmpdir, "kernel.ll")
        asm_path = os.path.join(tmpdir, "kernel.epx")
        # The kernel CC (`epx_kernel`) and the undef->zero pinning are applied
        # in C++ (patch_llir), where the module is already parsed.
        llir_str = normalize_float_literals(llir_str)
        with open(ll_path, "w", encoding="utf-8") as f:
            f.write(llir_str)

        result = subprocess.run(
            _gcu500_llc_flags(enable_fp_fusion) + ["--filetype=asm", "-o", asm_path, ll_path], capture_output=True,
            text=True, encoding="utf-8", errors="replace")
        if result.returncode != 0 or not os.path.isfile(asm_path):
            raise RuntimeError(f"llc (gcu500 EPX text) failed for kernel '{kernel_name}':\n"
                               f"{result.stderr}")
        if result.stderr:
            print(result.stderr)
        with open(asm_path, "r", encoding="utf-8") as f:
            return f.read()


def compile_llir_to_fatbin_gcu500(llir_str: str, kernel_name: str = "kernel", enable_fp_fusion: bool = True,
                                  epx_asm: str | None = None) -> dict[str, bytes | str | None]:
    """Compile LLVM IR (or pre-emitted EPX asm) to fatbin using EFGCU toolchain.

    Args:
        llir_str: LLVM IR text; ignored when ``epx_asm`` is provided.
        kernel_name: Kernel name for debug output
        enable_fp_fusion: Triton >= 3.8: llc ``--fp-contract=on|off``.
            Still needed with IR FMF: ``on`` respects contract bits; ``off``
            disables backend contraction even if FMF is present.
        epx_asm: Optional EPX assembly text already produced by the ``s`` stage.
            When provided, skips re-running llc and feeds it straight to epxas.

    Returns:
        Dictionary with 'fatbin' (bytes) and 'asm' (str | None) keys

    Pipeline:
        1. llc: LLVM IR -> .epx (skipped when epx_asm is supplied)
        2. epxas: .epx -> .o
        3. llvm-objcopy: strip .eh_frame sections
        4. lld: .o -> .so
        5. clang-offload-bundler: .so -> .fatbin

    caps 4.3 retired llc's IR -> object codegen, so the object is produced by the
    EPX two-stage flow (see GCU500_EPX_ARCH): llc emits text only
    (--filetype=asm, the .epx assembly) and the `epxas` assembler turns that
    text into the .o.  EPX is the only supported flow here - an install without
    `epxas` fails at tool resolution instead of silently falling back to the
    retired backend.

    Every tool comes from the TOPS LLVM 22 tree (see resolve_gcu500_tool), the
    same one the libdevice is taken from, so the IR, the bitcode and the code
    generator always belong to the same llvm22 release.
    """
    import tempfile
    import subprocess

    lld_bin = resolve_gcu500_tool("lld")
    objcopy_bin = resolve_gcu500_tool("llvm-objcopy")
    bundler_bin = resolve_gcu500_tool("clang-offload-bundler")
    # epxas ships next to llc and is the only object emitter on caps 4.3.
    epxas_bin = resolve_gcu500_tool("epxas")

    with tempfile.TemporaryDirectory() as tmpdir:
        obj_path = os.path.join(tmpdir, "kernel.o")
        asm_path = os.path.join(tmpdir, "kernel.epx")
        so_path = os.path.join(tmpdir, "kernel.so")
        bin_path = os.path.join(tmpdir, "kernel.fatbin")

        if epx_asm is None:
            epx_asm = compile_llir_to_asm_gcu500(llir_str, kernel_name, enable_fp_fusion=enable_fp_fusion)
        with open(asm_path, "w", encoding="utf-8") as f:
            f.write(epx_asm)

        # epxas is the EPX assembler (the replacement for llc's object
        # emitter).  -o <obj> plus --compile-only is the ptxas-analogue form;
        # the .epx carries its own ".target", so no -arch is needed.
        result_asm = subprocess.run([epxas_bin, "--compile-only", "-o", obj_path, asm_path], capture_output=True,
                                    text=True, encoding="utf-8", errors='replace')
        if result_asm.returncode != 0:
            raise RuntimeError(f"epxas (gcu500 assemble) failed for kernel '{kernel_name}':\n"
                               f"{result_asm.stderr}")
        if result_asm.stderr:
            print(result_asm.stderr)

        subprocess.run([objcopy_bin, "--remove-section=.eh_frame", "--remove-section=.rela.eh_frame", obj_path],
                       capture_output=True, text=True, encoding="utf-8", errors='replace')

        result = subprocess.run(
            [lld_bin, "-flavor", "gnu", "-o", so_path, obj_path, "--Ttext=0", "-shared", "-z", "notext", "--entry=0"],
            capture_output=True, text=True, encoding="utf-8", errors='replace')
        if result.returncode != 0:
            raise RuntimeError(f"lld (gcu500 link) failed for kernel '{kernel_name}':\n{result.stderr}")

        # The host entry needs the full five-field triple
        # (<kind>-<arch>-<vendor>-<os>-<env>); LLVM 22's bundler rejects the
        # four-field "host-x86_64-unknown-linux", so spell the empty env out as
        # a trailing "--".
        # The device arch here is the offload-target arch, NOT the mcpu and not
        # GCU500_EPX_ARCH: caps 4.3's bundler rejects the legacy "dtu" and
        # accepts "efgcu", while the driver side (libefrt) only extracts the
        # tags tops-dtu-... / tops-efgcu-... / tops-gcu-..., so "efgcu" is the
        # one value that works end to end.
        result = subprocess.run([
            bundler_bin, "-type=o", f"-output={bin_path}", "-targets=host-x86_64-unknown-linux--,"
            f"tops-efgcu-enflame-tops--{get_gcu500_mcpu()}", "-input=/dev/null", f"-input={so_path}"
        ], capture_output=True, text=True, encoding="utf-8", errors='replace')
        if result.returncode != 0:
            raise RuntimeError(f"clang-offload-bundler failed for kernel '{kernel_name}':\n{result.stderr}")

        with open(bin_path, "rb") as f:
            fatbin = f.read()

        # Same EPX text epxas consumed (and h.asm["s"] when from s stage).
        return {"fatbin": fatbin, "asm": epx_asm}
