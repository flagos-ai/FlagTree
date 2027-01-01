import os
import sys
import math
import statistics
import hashlib
import shutil
import subprocess
import sysconfig
import tempfile
import functools
from typing import List
from pathlib import Path

from triton._utils import find_paths_if, get_iterable_path
from triton.backends.compiler import GPUTarget
from triton.backends.driver import GPUDriver
from triton.runtime.build import _build
from triton.runtime.cache import get_cache_manager

# Imported once here, not per launch. A `from ... import` inside the hot
# XPULauncher.__call__ still calls builtins.__import__ every launch; in envs
# that wrap __import__ (vllm/xpytorch import hooks) that costs ~11us/launch and
# shows up as a big fixed per-call overhead on descriptor kernels (e.g.
# block_diag's tle.gpu copy). Resolve the symbol at module load instead.
try:
    from triton.tools.tensor_descriptor import TensorDescriptor as _TensorDescriptor
except Exception:
    _TensorDescriptor = None

# torch resolved once at module load, not per launch. `_get_current_xpu_device`
# runs on every kernel launch; a per-call `import torch` there still calls
# builtins.__import__ each time, which in envs that wrap __import__
# (vllm/xpytorch import hooks) costs several us per launch and dominates small
# multi-kernel ops (e.g. block_diag). Cache the module; fall back to a lazy
# import only if torch was not importable at load (compile-only/smoke paths).
try:
    import torch as _torch
except Exception:
    _torch = None

dirname = os.path.dirname(os.path.realpath(__file__))


def _file_identity(path):
    st = path.stat()
    return (str(path.resolve()), st.st_ino, st.st_size, st.st_mtime_ns, st.st_ctime_ns)


@functools.lru_cache(maxsize=16)
def _xre_symbols(identity, archive=False):
    # Inspect the selected file without dlopen'ing a second runtime into torch.
    # Cache by file identity, not just the (possibly retargeted) unversioned name.
    args = ["-u"] if archive else ["-D", "-g", "--defined-only"]
    try:
        output = subprocess.check_output(["nm", *args, identity[0]], text=True)
    except (OSError, subprocess.CalledProcessError) as exc:
        raise RuntimeError(f"Cannot inspect XRE launch ABI with nm: {identity[0]}") from exc
    return frozenset(line.split()[-1].split("@@")[0] for line in output.splitlines() if line.strip())


def _get_xre_abi_flags(symbols):
    # libxpurt.so can be either the historical .2 or the redesigned .3.
    # Prefer the old ABI when both complete sets of entry points are present.
    legacy = {
        "xpu_launch_config", "xpu_launch_argument_set", "xpu_launch_async", "xpu_malloc", "xpu_free", "xpu_memcpy",
        "xpu_device_get_attr"
    }
    api2 = {"xpuLaunchConfig", "xpuLaunchArgumentSet", "xpuLaunchAsync", "xpuMalloc", "xpuFree", "xpuMemcpy"}
    if legacy.issubset(symbols):
        return []
    if not api2.issubset(symbols):
        return None
    flags = ["-DTRITON_XRE_API2"]
    if "xpuDeviceGetAttributeV1" in symbols:
        flags.append("-DTRITON_XRE_ATTR_V1")
    elif "xpu_device_get_attr" not in symbols:
        return None
    if "xpuGetErrorString" in symbols:
        flags.append("-DTRITON_XRE_GET_ERROR_STRING")
    return flags


def _external_xre(root):
    # Import lazily: the default wheel layout needs no discovery. Only use
    # the public path helpers available in the released abi3 module.
    from triton.backends.xre_utils import get_xre_include_dirs, get_xre_lib_dirs

    root = str(Path(root).expanduser().resolve())
    dirs = get_xre_lib_dirs(root)
    # The build helper passes versioned filenames to ld with -l:<filename>.
    for lib, filename in (("xpurt", "libxpurt.so"), ("xpu_rt", "libxpu_rt.so"), ("libxpurt.so.2", "libxpurt.so.2"),
                          ("libxpurt.so.3", "libxpurt.so.3")):
        for directory in dirs:
            path = Path(directory) / filename
            if not path.is_file():
                continue
            flags = _get_xre_abi_flags(_xre_symbols(_file_identity(path)))
            if flags is None:
                continue
            # With libraries only, both ABIs can use the wheel's XPU3
            # attribute definitions. Never mix a partial SDK into that tree.
            header = "xpu/runtime_legacy.h" if "-DTRITON_XRE_API2" in flags else "xpu/runtime.h"
            includes = []
            for d in get_xre_include_dirs(root):
                runtime_header = Path(d) / header
                if runtime_header.is_file() and (Path(d) / "xpu/defs.h").is_file():
                    contents = runtime_header.read_bytes()
                    if b"XPUATTR_MODEL" in contents and b"XPUATTR_NUM_CLUSTER" in contents:
                        includes.append(d)
            return includes, [directory] + [d for d in dirs if d != directory], lib, flags
    raise RuntimeError(f"TRITON_XRE_PATH={root} has no compatible libxpurt.so or libxpu_rt.so "
                       "in so/, lib/ or lib64/. Unset it to use the bundled XRE.")


def _xpu_build_inputs(arch):
    # XPUUtils (arch == -1) and the launcher must select the same runtime.
    base = Path(dirname) / f"xpu{3 if arch == -1 else arch}"
    libdir, sodir = base / "lib", base / "so"
    includes, dirs, runtime, flags = [], [], "xpurt", []
    override = os.environ.get("TRITON_XRE_PATH")
    if override and arch in (-1, 3):
        includes, dirs, runtime, flags = _external_xre(override)
    includes = list(dict.fromkeys([*includes, str(base / "include"), dirname]))
    api2 = "-DTRITON_XRE_API2" in flags
    # Keep the static archive local. The packaged shared launcher has a
    # DT_NEEDED on libxpurt.so.2 and must not pull that runtime into API2.
    library_dirs = [str(libdir), *dirs]
    if not api2:
        library_dirs.append(str(sodir))
    libraries = [runtime]
    if arch != -1:
        archive = libdir / "liblaunch.a"
        if api2 and (not archive.is_file() or any("try_launch_table" in s
                                                  for s in _xre_symbols(_file_identity(archive), archive=True))):
            raise RuntimeError(f"XRE API2 requires a standalone {archive} built without USE_XHPC")
        libraries.insert(0, "liblaunch.a" if archive.is_file() else "launch")
        if not api2 and ((sodir / "libLaunch_shared.a").exists() or (sodir / "liblaunch_shared.so").exists()):
            libraries.append("launch_shared")
    return includes, list(dict.fromkeys(library_dirs)), libraries, flags


def get_xpu_library_dirs(arch: int = -1):
    return _xpu_build_inputs(arch)[:3]


def _xpu_jit_key(src, arch, includes, dirs, libraries, flags):
    # RUNPATH, selected ABI and Python ABI all affect the cached extension.
    inputs = (dirname, arch, sysconfig.get_config_var("SOABI"), sysconfig.get_path("include"), includes, dirs,
              libraries, flags)
    key = hashlib.sha256(repr(inputs).encode())
    key.update(src.encode("utf-8"))
    headers = ("xpu/runtime.h", "xpu/runtime_legacy.h", "xpu/defs.h", "xpu/version.h", "xpu/runtime_types.h",
               "xpu/runtime_integration.h", "xpu_runtime_api.h")
    files = [Path(d) / header for d in includes for header in headers]
    files.extend(sorted(Path(dirname).glob("xre_launch*.h")))
    for lib in libraries:
        filename = lib if lib.startswith("lib") else f"lib{lib}.so"
        for directory in dirs:
            path = Path(directory) / filename
            if path.is_file():
                files.append(path)
                break
    for path in files:
        if path.is_file():
            # Never read the multi-GB shared launcher into memory.
            key.update(repr(_file_identity(path)).encode())
            if path.suffix in (".h", ".a"):
                key.update(hashlib.sha256(path.read_bytes()).digest())
    return key.hexdigest()


def get_xpu_spec(xpu_arch, is_sdnn=False):
    """
    `is_sdnn=False`: return a tuple represents (num_clusters, num_cores)

    `is_sdnn=True`: return a tuple represents (num_sdnns, num_cores)
    """
    if xpu_arch == 2:
        return (8, 8) if is_sdnn else (8, 64)
    elif xpu_arch == 3:
        return (12, 8) if is_sdnn else (12, 64)
    elif xpu_arch == 4:
        return (6, 8) if is_sdnn else (12, 64)
    else:
        raise RuntimeError(f"Unknown XPU architecture: {xpu_arch}")


def compile_module_from_src(src, name, arch: int = -1):
    _print_startup_banner_once()
    # Ensure a GLIBCXX_3.4.30-capable libstdc++ is loaded before the launcher .so
    # is dlopened, so no manual LD_LIBRARY_PATH/LD_PRELOAD is needed at runtime.
    _preload_libstdcxx()
    include_dir, library_dirs, libraries, abi_flags = _xpu_build_inputs(arch)
    key = _xpu_jit_key(src, arch, include_dir, library_dirs, libraries, abi_flags)
    cache = get_cache_manager(key)
    cache_path = cache.get_file(f"{name}.so")

    if cache_path is None:
        _build_debug = os.environ.get("TRITON_XPU_BUILD_DEBUG", "0") not in ("", "0", "false", "False")
        if _build_debug:
            _dump_build_inputs(name, arch, include_dir, library_dirs, libraries)
        with tempfile.TemporaryDirectory() as tmpdir:
            src_path = os.path.join(tmpdir, "main.c")
            with open(src_path, "w") as f:
                f.write(src)
            if _build_debug:
                # Preserve source for post-mortem inspection.
                import shutil as _sh
                _sh.copy(src_path, f"/tmp/triton_xpu_{name}_main.c")
                print(f"[BUILD-DEBUG] saved src -> /tmp/triton_xpu_{name}_main.c", flush=True)
            try:
                # driver.c contains C++ constructs (static_cast, new, reinterpret_cast),
                # so force g++ as compiler. ccflags is appended after src in cc_cmd, so
                # `-x c++` there doesn't take effect; switching CC is the reliable fix.
                _saved_cc = os.environ.get("CC")
                _gxx = shutil.which("g++")
                if _gxx is not None:
                    os.environ["CC"] = _gxx
                try:
                    so = _build(name, src_path, tmpdir, library_dirs, include_dir, libraries,
                                _xpu_runtime_rpath_flags(library_dirs) + abi_flags)
                finally:
                    if _saved_cc is None:
                        os.environ.pop("CC", None)
                    else:
                        os.environ["CC"] = _saved_cc
            except Exception as build_exc:
                _dump_build_failure(name, arch, src_path, library_dirs, include_dir, libraries, build_exc)
                raise
            if _build_debug:
                _dump_build_output(name, so, library_dirs)
            with open(so, "rb") as f:
                cache_path = cache.put(f.read(), f"{name}.so", binary=True)

    # check  compiled library cache
    if not os.path.exists(cache_path):
        raise RuntimeError(f"Compiled library not found: {cache_path}")

    if not os.access(cache_path, os.R_OK):
        raise RuntimeError(f"Compiled library not readable: {cache_path}")

    try:
        import importlib.util

        spec = importlib.util.spec_from_file_location(name, cache_path)
        if spec is None:
            raise RuntimeError(f"Could not create module spec from {cache_path}")
        # NOTE: For ExtensionFileLoader, module_from_spec() itself triggers
        # dlopen (via create_dynamic), so symbol-resolution failures surface
        # here, not in exec_module(). The except-block below MUST cover both.
        mod = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(mod)

        return mod
    except Exception as e:
        try:
            _dump_loader_failure_debug(cache_path, library_dirs, e)
        except Exception as dump_exc:  # noqa: BLE001
            print(f"[debug] _dump_loader_failure_debug itself failed: {dump_exc}", flush=True)
        print(f"Error loading module {name} from {cache_path}:")
        print(f"Error type: {type(e).__name__}")
        print(f"Error message: {e}")
        raise


def _flatten_library_dirs(library_dirs):
    flat = []
    for d in library_dirs:
        if isinstance(d, (list, tuple)):
            flat.extend(d)
        else:
            flat.append(d)
    return flat


@functools.lru_cache(maxsize=1)
def _compatible_libstdcxx():
    """Locate a libstdc++.so.6 that exports GLIBCXX_3.4.30.

    The prebuilt liblaunch_shared.so requires GLIBCXX_3.4.30, which the system
    libstdc++ (e.g. Ubuntu 20.04 => 3.4.28) does not provide. The active Python
    environment (conda/venv) ships a newer libstdc++, so resolve it from the
    interpreter prefixes. Returns an absolute path or None.
    """
    import glob
    candidates = []
    for prefix in (sys.prefix, sys.base_prefix):
        libdir = os.path.join(prefix, "lib")
        candidates.append(os.path.join(libdir, "libstdc++.so.6"))
        candidates.extend(sorted(glob.glob(os.path.join(libdir, "libstdc++.so.6.*"))))
    seen = set()
    for cand in candidates:
        if cand in seen or not os.path.isfile(cand):
            continue
        seen.add(cand)
        try:
            with open(cand, "rb") as f:
                blob = f.read()
        except OSError:
            continue
        if b"GLIBCXX_3.4.30" in blob:
            return cand
    return None


_libstdcxx_preloaded = False


def _preload_libstdcxx():
    """Preload a GLIBCXX_3.4.30-capable libstdc++ into the global namespace.

    Must run before the launcher .so is dlopened so its (and liblaunch_shared.so's)
    NEEDED libstdc++.so.6 binds to this newer library instead of the system one.
    Idempotent and best-effort; failures are non-fatal.
    """
    global _libstdcxx_preloaded
    if _libstdcxx_preloaded:
        return
    path = _compatible_libstdcxx()
    if path is None:
        return
    try:
        import ctypes
        ctypes.CDLL(path, mode=ctypes.RTLD_GLOBAL)
        _libstdcxx_preloaded = True
    except OSError:
        pass


def _xpu_runtime_rpath_flags(library_dirs):
    flags = []
    seen = set()
    dirs = list(_flatten_library_dirs(library_dirs))
    # Bake the env libstdc++ dir into the launcher RUNPATH so a cached launcher
    # resolves GLIBCXX_3.4.30 without any manual LD_LIBRARY_PATH/LD_PRELOAD.
    _libcxx = _compatible_libstdcxx()
    if _libcxx is not None:
        dirs.append(os.path.dirname(_libcxx))
    for libdir in dirs:
        if not libdir or libdir in seen:
            continue
        seen.add(libdir)
        if os.path.isdir(libdir):
            flags.append(f"-Wl,-rpath,{libdir}")
    return flags


def _md5_short(path, n=12):
    import hashlib as _h
    try:
        with open(path, "rb") as f:
            return _h.md5(f.read()).hexdigest()[:n]
    except Exception:  # noqa: BLE001
        return "?"


def _dump_build_inputs(name, arch, include_dir, library_dirs, libraries):
    """Print resolved build inputs before invoking _build (gated by TRITON_XPU_BUILD_DEBUG)."""
    print(f"\n========== TRITON-XPU BUILD-DEBUG: inputs for '{name}' arch={arch} ==========", flush=True)
    print(f"include_dir  = {include_dir}", flush=True)
    print(f"library_dirs = {library_dirs}", flush=True)
    print(f"libraries    = {libraries}", flush=True)
    print(f"LD_LIBRARY_PATH={os.environ.get('LD_LIBRARY_PATH', '<unset>')}", flush=True)
    # show which physical .so each requested library will resolve to in the given dirs
    for d in _flatten_library_dirs(library_dirs):
        if not os.path.isdir(d):
            continue
        for lib in libraries:
            cand = os.path.join(d, f"lib{lib}.so")
            if os.path.exists(cand):
                print(f"  resolves: -l{lib} -> {cand}  md5={_md5_short(cand)}  size={os.path.getsize(cand)}",
                      flush=True)
    print("=" * 70, flush=True)


def _dump_build_output(name, so_path, library_dirs):
    """Print readelf/ldd of the freshly produced .so (gated by TRITON_XPU_BUILD_DEBUG)."""
    import subprocess
    print(f"\n========== TRITON-XPU BUILD-DEBUG: output {so_path}  md5={_md5_short(so_path)} ==========", flush=True)
    for cmd in (["ls", "-la", so_path], ["readelf", "-d", so_path], ["ldd", so_path]):
        try:
            r = subprocess.run(cmd, capture_output=True, text=True, timeout=30)
            if r.stdout:
                print(r.stdout, end="", flush=True)
            if r.stderr:
                print(r.stderr, end="", flush=True)
        except Exception as ee:  # noqa: BLE001
            print(f"[build-debug] {cmd!r} failed: {ee}", flush=True)
    print("=" * 70, flush=True)


def _dump_build_failure(name, arch, src_path, library_dirs, include_dir, libraries, exc):
    """Always-on dump when _build itself raises. Saves source for post-mortem."""
    import shutil
    print(f"\n========== TRITON-XPU BUILD-FAILED: '{name}' arch={arch} ==========", flush=True)
    print(f"exception: {type(exc).__name__}: {exc}", flush=True)
    print(f"include_dir  = {include_dir}", flush=True)
    print(f"library_dirs = {library_dirs}", flush=True)
    print(f"libraries    = {libraries}", flush=True)
    print(f"LD_LIBRARY_PATH={os.environ.get('LD_LIBRARY_PATH', '<unset>')}", flush=True)
    # preserve the temp source so user can rerun the failing compile manually
    try:
        keep = os.path.join(tempfile.gettempdir(), f"triton_xpu_failed_{name}_{os.getpid()}.c")
        shutil.copyfile(src_path, keep)
        print(f"failing source copied to: {keep}", flush=True)
    except Exception as ee:  # noqa: BLE001
        print(f"[build-debug] could not preserve source: {ee}", flush=True)
    print("=" * 70, flush=True)


def _dump_loader_failure_debug(cache_path, library_dirs, exc):
    """Dump diagnostic info when the JIT-launcher .so fails to import.

    Designed to be CI-friendly: prints everything needed to pin down
    cross-machine ABI / RUNPATH / LD_LIBRARY_PATH issues without requiring
    the user to ssh into the failing host.
    """
    import subprocess
    import hashlib as _hashlib
    import re as _re

    def _section(title):
        print(f"\n========== TRITON-XPU DEBUG: {title} ==========", flush=True)

    def _run(cmd, **kw):
        try:
            r = subprocess.run(cmd, capture_output=True, text=True, timeout=30, **kw)
            if r.stdout:
                print(r.stdout, end="", flush=True)
            if r.stderr:
                print(r.stderr, end="", flush=True)
            return r
        except Exception as ee:  # noqa: BLE001
            print(f"[debug] command {cmd!r} failed: {ee}", flush=True)
            return None

    def _md5(path, n=12):
        try:
            with open(path, "rb") as f:
                return _hashlib.md5(f.read()).hexdigest()[:n]
        except Exception:  # noqa: BLE001
            return "?"

    _section(f"loader exception: {type(exc).__name__}: {exc}")

    # ---- 0. process / env basics ----
    _section("environment")
    print(f"sys.executable = {sys.executable}", flush=True)
    print(f"sys.version    = {sys.version.splitlines()[0]}", flush=True)
    for k in ("LD_LIBRARY_PATH", "LD_PRELOAD", "TRITON_XPU_ARCH", "CUDA_VISIBLE_DEVICES"):
        print(f"{k}={os.environ.get(k, '<unset>')}", flush=True)

    # ---- 1. cache_path itself ----
    _section(f"target launcher: {cache_path}")
    _run(["ls", "-la", cache_path])
    _run(["readelf", "-d", cache_path])
    _run(["ldd", cache_path])

    # ---- 2. liblaunch_shared.so & sibling .so ----
    library_dir_flat = []
    for d in library_dirs:
        if isinstance(d, (list, tuple)):
            library_dir_flat.extend(d)
        else:
            library_dir_flat.append(d)
    for d in library_dir_flat:
        liblaunch = os.path.join(d, "liblaunch_shared.so")
        if not os.path.exists(liblaunch):
            continue
        _section(f"liblaunch_shared.so @ {liblaunch}  md5={_md5(liblaunch)}")
        _run(["readelf", "-d", liblaunch])
        # undefined xpurtc symbols (the failing symbol class)
        try:
            r = subprocess.run(
                ["nm", "-DC", "--undefined-only", liblaunch],
                capture_output=True,
                text=True,
                timeout=30,
            )
            undef = [ln for ln in r.stdout.splitlines() if "xpurtc" in ln]
            print(f"undefined xpurtc symbols ({len(undef)}):", flush=True)
            for ln in undef[:20]:
                print(f"  {ln}", flush=True)
        except Exception as ee:  # noqa: BLE001
            print(f"[debug] nm failed: {ee}", flush=True)
        # neighbouring libxpujitc.so
        sib = os.path.join(d, "libxpujitc.so")
        if os.path.exists(sib):
            _section(f"sibling libxpujitc.so @ {sib}  md5={_md5(sib)}")
            try:
                r = subprocess.run(
                    ["nm", "-DC", "--defined-only", sib],
                    capture_output=True,
                    text=True,
                    timeout=30,
                )
                hits = [
                    ln for ln in r.stdout.splitlines() if _re.search(r"xpurtc::Kernel::(hash|code|size|xpu_arch)", ln)
                ]
                print(f"xpurtc::Kernel symbols defined here ({len(hits)}):", flush=True)
                for ln in hits[:10]:
                    print(f"  {ln}", flush=True)
            except Exception as ee:  # noqa: BLE001
                print(f"[debug] nm failed: {ee}", flush=True)

    # ---- 3. ALL libxpujitc.so visible to the loader ----
    _section("libxpujitc.so visible via LD_LIBRARY_PATH (and a few common roots)")
    seen = set()
    search_dirs = list(filter(None, os.environ.get("LD_LIBRARY_PATH", "").split(":")))
    search_dirs.extend(library_dir_flat)
    # also typical roots known to contain stale copies in some envs
    for extra in [
            os.path.join(sys.prefix, "lib"),
            os.path.join(sys.prefix, "lib", f"python{sys.version_info.major}.{sys.version_info.minor}", "site-packages",
                         "torch_xmlir"),
    ]:
        search_dirs.append(extra)
    for d in search_dirs:
        cand = os.path.join(d, "libxpujitc.so")
        if cand in seen or not os.path.isfile(cand):
            continue
        seen.add(cand)
        try:
            r = subprocess.run(
                ["nm", "-DC", "--defined-only", cand],
                capture_output=True,
                text=True,
                timeout=30,
            )
            has_hash = any("xpurtc::Kernel::hash() const" in ln for ln in r.stdout.splitlines())
        except Exception:  # noqa: BLE001
            has_hash = "?"
        size = os.path.getsize(cand)
        print(f"  hash_def={has_hash} size={size} md5={_md5(cand)} {cand}", flush=True)

    # ---- 4. LD_DEBUG=libs trace of the actual dlopen ----
    _section("LD_DEBUG=libs trace of dlopen(cache_path)")
    helper = ("import ctypes,sys; "
              f"ctypes.CDLL({cache_path!r}, ctypes.RTLD_GLOBAL)")
    env = os.environ.copy()
    env["LD_DEBUG"] = "libs"
    try:
        r = subprocess.run(
            [sys.executable, "-c", helper],
            capture_output=True,
            text=True,
            timeout=60,
            env=env,
        )
        # Filter to the interesting lines (libxpujitc / undefined / search path / RPATH)
        keep = []
        for ln in (r.stderr or "").splitlines():
            if ("libxpujitc" in ln or "undefined symbol" in ln or "RPATH" in ln or "RUNPATH" in ln
                    or "calling init: " in ln and "libxpujitc" in ln):
                keep.append(ln)
        print(f"(filtered LD_DEBUG output, {len(keep)} lines)", flush=True)
        for ln in keep[:80]:
            print(ln, flush=True)
    except Exception as ee:  # noqa: BLE001
        print(f"[debug] LD_DEBUG trace failed: {ee}", flush=True)

    # ---- 5. /proc/self/maps: which xpujitc/launch_shared are ALREADY mapped ----
    _section("/proc/self/maps (xpujitc / launch_shared / xpurt)")
    try:
        with open("/proc/self/maps") as f:
            seen_paths = set()
            for ln in f:
                if any(k in ln for k in ("libxpujitc", "liblaunch_shared", "libxpurt", "libxhpc")):
                    # only print the first occurrence per path (maps has many segments per file)
                    parts = ln.split()
                    p = parts[-1] if parts else ""
                    if p and p not in seen_paths:
                        seen_paths.add(p)
                        print(f"mapped: {p}  md5={_md5(p)}  size={os.path.getsize(p) if os.path.exists(p) else '?'}",
                              flush=True)
    except Exception as ee:  # noqa: BLE001
        print(f"[debug] /proc/self/maps read failed: {ee}", flush=True)

    # ---- 6. direct ctypes probe of sibling libxpujitc.so ----
    _section("direct ctypes.CDLL probe of sibling libxpujitc.so (RTLD_NOW)")
    for d in library_dir_flat:
        sib = os.path.join(d, "libxpujitc.so")
        if not os.path.exists(sib):
            continue
        probe = ("import os, ctypes\n"
                 f"try:\n"
                 f"    h = ctypes.CDLL({sib!r}, mode=os.RTLD_NOW)\n"
                 f"    print('probe-OK', {sib!r})\n"
                 f"except OSError as e:\n"
                 f"    print('probe-FAIL', {sib!r}, '->', e)\n")
        try:
            r = subprocess.run(
                [sys.executable, "-c", probe],
                capture_output=True,
                text=True,
                timeout=30,
            )
            if r.stdout:
                print(r.stdout, end="", flush=True)
            if r.stderr:
                print(r.stderr, end="", flush=True)
        except Exception as ee:  # noqa: BLE001
            print(f"[debug] probe failed: {ee}", flush=True)

    _section("END")


_STARTUP_BANNER_PRINTED = False


def _print_startup_banner_once():
    """Print backend dir contents once at first compile (gated by TRITON_XPU_BUILD_DEBUG).

    Helps confirm what wheel was actually installed on a CI machine before any
    failure happens.
    """
    global _STARTUP_BANNER_PRINTED
    if _STARTUP_BANNER_PRINTED:
        return
    _STARTUP_BANNER_PRINTED = True
    if os.environ.get("TRITON_XPU_BUILD_DEBUG", "0") in ("", "0", "false", "False"):
        return
    print("\n========== TRITON-XPU STARTUP BANNER ==========", flush=True)
    print(f"backend dir = {dirname}", flush=True)
    for arch_n in (3, 4):
        so_dir = os.path.join(dirname, f"xpu{arch_n}", "so")
        if not os.path.isdir(so_dir):
            continue
        print(f"  [xpu{arch_n}/so]", flush=True)
        for fn in sorted(os.listdir(so_dir)):
            if fn.endswith(".so") or fn.endswith(".a"):
                p = os.path.join(so_dir, fn)
                try:
                    print(f"    {fn}  size={os.path.getsize(p)}  md5={_md5_short(p)}", flush=True)
                except Exception:  # noqa: BLE001
                    pass
    print(f"LD_LIBRARY_PATH={os.environ.get('LD_LIBRARY_PATH', '<unset>')}", flush=True)
    print("=" * 70, flush=True)


# ------------------------
# Launcher
# ------------------------


def ty_to_cpp(ty):
    if ty[0] == "*":
        return "void *"
    return {
        "i1": "int32_t",
        "i8": "int8_t",
        "i16": "int16_t",
        "i32": "int32_t",
        "i64": "int64_t",
        "u1": "uint32_t",
        "u8": "uint8_t",
        "u16": "uint16_t",
        "u32": "uint32_t",
        "u64": "uint64_t",
        "fp16": "float",
        "bf16": "float",
        "fp32": "float",
        "f32": "float",
        "fp64": "double",
    }[ty]


_LAUNCHER_XRE_PREAMBLE = r"""
#ifdef TRITON_XRE_API2
#include <xpu/defs.h>
#include "xre_launch_compat_v2.h"
#ifdef TRITON_XRE_GET_ERROR_STRING
extern "C" const char *xpuGetErrorString(int error);
#endif
#else
#include "xre_launch_compat_v1.h"
#endif
#include "xre_launch_error.h"

static inline const char *triton_xpu_strerror(int code) {
#ifdef TRITON_XRE_GET_ERROR_STRING
  if (const char *msg = xpuGetErrorString(code))
    return msg;
#endif
  return triton_xpu_legacy_strerror(code);
}
"""


def make_launcher(signature, metadata):
    xpu_arch = metadata.xpu_arch
    is_sdnn = metadata.is_sdnn
    ewtable = metadata.ewtable
    tensor_args = metadata.tensor_args
    kernel_name = metadata.name

    # The launcher receives only flattened runtime parameters. Grid dimensions
    # appended by LoopGrid are injected separately by xpuLaunchKernel.
    if getattr(metadata, "flagcx_implicit_args", False):
        signature = {0: "i64", 1: "i64", **{i + 2: ty for i, ty in enumerate(signature.values())}}

    # TensorDescType is lowered to a single ptr<1> in the LLVM kernel (no
    # multi-arg expansion). Map "tensordesc<...>" to a pointer type in the
    # C launcher so it is passed as void*.
    signature = {i: (f"*{ty}" if ty.startswith("tensordesc") else ty) for i, ty in signature.items()}

    # A tensor descriptor argument reaches the kernel as (4*rank + 2) flat
    # parameters.  tensor_descriptor_base_type contributes the handle group --
    # base pointer, shape and strides as i64, then the padding flag -- and
    # tensor_descriptor_type appends the Python-visible `.shape` (i32) and
    # `.strides` (i64) tuples on top of it, so shape and strides appear twice.
    # For rank 2 that is:
    #   (ptr<1>, i64 x4, i1, i32 x2, i64 x2)  — 10 parameters
    # The C launcher must declare all of them: passing fewer shifts every later
    # parameter, including the three grid arguments the LoopGrid pass appends at
    # the end, which then read as zero and the loop_grid body never runs.
    def _tensordesc_rank(ty):
        """Parse rank from tensordesc type string, e.g. '*tensordesc<f32[128]>' → 1, '*tensordesc<f32[128,64]>' → 2."""
        try:
            inner = ty.split("[")[1].split("]")[0]
            return len(inner.split(","))
        except (IndexError, ValueError):
            return 1  # default to 1D if parsing fails

    expanded_signature = {}
    exp_idx = 0
    for i, ty in signature.items():
        if ty.startswith("*tensordesc"):
            rank = _tensordesc_rank(ty)
            expanded_signature[exp_idx] = ty  # base pointer (void*)
            exp_idx += 1
            # The pointer rewrite and SDNN both keep the descriptor fields.
            if is_sdnn or getattr(metadata, "expanded_descriptors", False):
                for _ in range(2 * rank):
                    expanded_signature[exp_idx] = "i64"  # handle shape, then strides
                    exp_idx += 1
                expanded_signature[exp_idx] = "i1"  # padding == "nan"
                exp_idx += 1
            for _ in range(rank):
                expanded_signature[exp_idx] = "i32"  # .shape
                exp_idx += 1
            for _ in range(rank):
                expanded_signature[exp_idx] = "i64"  # .strides
                exp_idx += 1
        else:
            expanded_signature[exp_idx] = ty
            exp_idx += 1
    signature = expanded_signature
    constants = {}  # constexprs already removed from signature; nothing to skip

    # Record the end of regular arguments;
    # subsequent arguments are architecture-specific descriptors, such as tensor descriptors for CUDA.
    arg_decls = ", ".join(f"{ty_to_cpp(ty)} arg{i}" + (f", int64_t arg{i}_numel" if ty[0] == "*" else "")
                          for i, ty in signature.items())

    def _extracted_type(ty):
        if ty[0] == "*":
            return "PyObject*"
        return ty_to_cpp(ty)

    def format_of(ty):
        return {
            "PyObject*": "O",
            "float": "f",
            "double": "d",
            "long": "l",
            "int8_t": "b",
            "int16_t": "h",
            "int32_t": "i",
            "int64_t": "l",  # TODO[dyq]: L?
            "uint8_t": "B",
            "uint16_t": "H",
            "uint32_t": "I",
            "uint64_t": "K",
        }[ty]

    def generate_kernel_params(signature, constants, type_mapping=None):
        params = []
        if type_mapping is None:
            type_mapping = {
                "*fp32": 1,
                "*f64": 2,
                "*int32": 3,
                "*int64": 4,
                "bool": 5,
                "*fp16": 6,
                "*bf16": 7,
                "int32": 8,
                "int64": 9,
                "int8": 10,
                "int16": 11,
            }

        for i, ty in signature.items():
            if i in constants:
                continue
            type_enum = type_mapping.get(ty, 0)
            params.append(f"{{{i}l, (int64_t)&arg{i}, (int64_t)(sizeof(arg{i})), "
                          f"{f'arg{i}_numel' if i in tensor_args else '0l'}, "
                          f"{type_enum}l}}")
        return f"{{ {', '.join(params) + (', ' if params else ' ')}{{0l, 0l, 0l, 0l, 0l}} }}"

    def generate_const_params(constants):
        params = []
        for i, val in constants.items():
            if isinstance(val, bool):
                params.append(f"{{{i}l, 5, {1 if val else 0}l}}")
            elif isinstance(val, int):
                params.append(f"{{{i}l, 4, {val}l}}")
        return f"{{ {', '.join(params) + (', ' if params else ' ')}{{0l, 0l, 0l}} }}"

    # drop type info
    args_format = "".join([format_of(_extracted_type(ty)) for ty in signature.values()])
    format = "iiiKKOOOO" + args_format

    args_list = ", " + ", ".join(f"&_arg{i}" for i, ty in signature.items()) if len(signature) > 0 else ""

    def read_data_to_hexstr(file_name):
        if not file_name:
            return ""
        with open(file_name, "rb") as f:
            data = f.read()
            hex_lines = []
            for i in range(0, len(data), 128):
                chunk = data[i:i + 128]
                hex_string = ",".join(f"0x{byte:02x}" for byte in chunk)
                hex_lines.append(hex_string)
        return ",\n    ".join(hex_lines)

    # Expose the existing typed _launch to a bound dense launcher. Only
    # integer scalars and live tensor addresses have a fixed packet ABI.
    packet_code, packet_export = "", ""
    word_types = {"i1": "b", "i32": "i", "i64": "l"}
    if (xpu_arch == 3 and 1 <= len(signature) <= 23
            and all(ty.startswith("*") or ty in word_types for ty in signature.values())):
        types = "".join("p" if ty.startswith("*") else word_types[ty] for ty in signature.values())
        args = ", ".join(f"(void *)(uintptr_t)v[{i}], sizes[{i}]" if ty.startswith("*") else f"({ty_to_cpp(ty)})v[{i}]"
                         for i, ty in signature.items())
        packet_code = f"""
struct DenseLaunchABI {{
  const char *types;
  void (*issue)(const int *, uintptr_t, uintptr_t, const int64_t *, const int64_t *);
}};
static void issue_dense(const int *g, uintptr_t stream, uintptr_t fn, const int64_t *v, const int64_t *sizes) {{
  _launch(g[0], g[1], g[2], g[3], g[4], g[5], (XPUStream)stream, (XPUFunc)fn, {args});
}}
static DenseLaunchABI dense_abi = {{"{types}", issue_dense}};
"""
        packet_export = """
  PyObject *capsule = PyCapsule_New(&dense_abi, "triton.xpu.dense_launch.v1", NULL);
  if (!capsule || PyModule_AddObject(m, "_dense_launch_abi", capsule) < 0) {
    Py_XDECREF(capsule); Py_DECREF(m); return NULL;
  }
"""

    # generate glue code
    src = f"""
{_LAUNCHER_XRE_PREAMBLE}
#include <stdbool.h>
#include <Python.h>
#include <dlfcn.h>
#include <iostream>

// XPU_SPEC_START
static inline void xpuAssert(int code, const char *file, int line,
                             const char *call)
{{
   if (code != XPU_SUCCESS)
   {{
      const char* err_msg = triton_xpu_strerror(code);
      char buf[1024] = {{0}};
      sprintf(buf, "%s:%d: %s -> %s(err_code: %d)",
              file, line, call, err_msg, code);
      PyGILState_STATE gil_state;
      gil_state = PyGILState_Ensure();
      PyErr_SetString(PyExc_RuntimeError, buf);
      PyGILState_Release(gil_state);
   }}
}}

#define XPU_CHECK(ans) {{ xpuAssert((ans), __FILE__, __LINE__, #ans); }}

enum {{
  kINVALID = 0,
  kL3,
  kGM
}};

static inline int xpu2PointerCheck(void *ptr) {{
  unsigned int ptr_high = (((unsigned long long) ptr) >> 32);
  unsigned int ptr_low = (((unsigned long long) ptr));
  if (ptr_high == 0 && ptr_low >= 0xC0000000 && ptr_low <= 0xC3FFFFFF) {{
      return kL3;
  }}
  if (ptr_high >= 8 && ptr_high <= 15) {{
      return kGM;
  }}
  printf("ptr_high = %u\\n", ptr_high);
  printf("ptr_low = %u\\n", ptr_low);
  return kINVALID;
}}

static inline int xpu3PointerCheck(void *ptr) {{
  // TODO: do it for XPU3.
  return kGM;
}}

static inline int xpu4PointerCheck(void *ptr) {{
  // TODO: do it for XPU4.
  return kGM;
}}

unsigned char ewtable[] = {{ {read_data_to_hexstr(ewtable)} }};

int xpuLaunchKernel(const char *kernel_name, void *func, int gridX, int gridY, int gridZ, int ncluster,
                    int ncores, void *stream, void **kernelParams, void **kernelConsts, void **extra);

static void _launch(int gridX, int gridY, int gridZ, int clusterDimX, int clusterDimY, int clusterDimZ, XPUStream stream, XPUFunc function{", " + arg_decls if len(arg_decls) > 0 else ""}) {{
  if (gridX*gridY*gridZ > 0) {{
    // printf("gridX: %d, gridY: %d, gridZ: %d\\n", gridX, gridY, gridZ);
    int nclusters = {get_xpu_spec(xpu_arch, is_sdnn)[0]};
    int ncores = {get_xpu_spec(xpu_arch, is_sdnn)[1]};
    int64_t kernel_params[][5] = {generate_kernel_params(signature, constants)};
    int64_t kernel_consts[][3] = {generate_const_params(constants)};
    void *extra_data[] = {{ {"&ewtable[0]" if ewtable else "nullptr"} }};

    // asm("int3");
    XPU_CHECK(xpuLaunchKernel(\"{kernel_name}\", function, gridX, gridY, gridZ, nclusters, ncores, stream, (void **)&kernel_params[0][0], (void **)&kernel_consts[0][0], &extra_data[0]));
  }}
}}
// XPU_SPEC_END

typedef struct _DevicePtrInfo {{
    void *dev_ptr;
    int64_t numel;
    bool valid;
}} DevicePtrInfo;

static inline DevicePtrInfo getPointer(PyObject *obj, int idx) {{
  DevicePtrInfo ptr_info;
  ptr_info.dev_ptr = 0;
  // numel is only read for TE-scaled arguments (see generate_kernel_params),
  // but both early returns below skip the tensor, so initialize it here rather
  // than leaving the field indeterminate for them.
  ptr_info.numel = 0;
  ptr_info.valid = true;
  // A bound descriptor already knows its dense element count. Keep the
  // complete launch ABI while avoiding two Python tensor calls per pointer.
  if ({int(xpu_arch == 3 and not is_sdnn)} && PyTuple_CheckExact(obj)) {{
    PyObject *address, *count;
    if (!PyArg_UnpackTuple(obj, "XPU pointer and numel", 2, 2, &address, &count)) {{
      ptr_info.valid = false;
      return ptr_info;
    }}
    if (!PyLong_CheckExact(address) || !PyLong_CheckExact(count)) {{
      PyErr_SetString(PyExc_TypeError, "XPU pointer and numel must be integers");
      ptr_info.valid = false;
      return ptr_info;
    }}
    ptr_info.dev_ptr = (void *)(uintptr_t)PyLong_AsUnsignedLongLong(address);
    if (PyErr_Occurred()) {{
      ptr_info.valid = false;
      return ptr_info;
    }}
    ptr_info.numel = PyLong_AsLongLong(count);
    if (PyErr_Occurred()) {{
      ptr_info.valid = false;
    }} else if (ptr_info.numel < 0 || (!ptr_info.dev_ptr && ptr_info.numel != 0) ||
               xpu{xpu_arch}PointerCheck(ptr_info.dev_ptr) == kINVALID) {{
      PyErr_Format(PyExc_ValueError, "Invalid XPU pointer or element count at argument %d", idx);
      ptr_info.valid = false;
    }}
    return ptr_info;
  }}
  if (PyLong_Check(obj)) {{
    ptr_info.dev_ptr = PyLong_AsVoidPtr(obj);
    return ptr_info;
  }}
  if (obj == Py_None) {{
    // valid nullptr
    return ptr_info;
  }}
  PyObject *ptr = PyObject_GetAttrString(obj, "data_ptr");
  PyObject *len = PyObject_GetAttrString(obj, "numel");
  if(ptr && len){{
    PyObject *empty_tuple = PyTuple_New(0);
    PyObject *ret_ptr = PyObject_Call(ptr, empty_tuple, NULL);
    PyObject *ret_len = PyObject_Call(len, empty_tuple, NULL);
    Py_DECREF(empty_tuple);
    Py_DECREF(ptr);
    Py_DECREF(len);
    if (!PyLong_Check(ret_ptr)) {{
      PyErr_SetString(PyExc_TypeError, "data_ptr method of Pointer object must return 64-bit int");
      ptr_info.valid = false;
      return ptr_info;
    }}
    if (!PyLong_Check(ret_len)) {{
      PyErr_SetString(PyExc_TypeError, "numel method of Pointer object must return 64-bit int");
      ptr_info.valid = false;
      return ptr_info;
    }}
    ptr_info.dev_ptr = PyLong_AsVoidPtr(ret_ptr);
    if(!ptr_info.dev_ptr)
      return ptr_info;
    void *dev_ptr = PyLong_AsVoidPtr(ret_ptr);
    int64_t numel = PyLong_AsLong(ret_len);
    if (xpu{xpu_arch}PointerCheck(dev_ptr) == kINVALID) {{
        PyErr_Format(PyExc_ValueError,
                     "Pointer argument (at %d) cannot be accessed from Triton (cpu tensor?)", idx);
        ptr_info.valid = false;
    }}
    ptr_info.dev_ptr = dev_ptr;
    ptr_info.numel = numel;
    Py_DECREF(ret_ptr);  // Thanks ChatGPT!
    Py_DECREF(ret_len);  // Thanks ChatGPT!
    return ptr_info;
  }}
  PyErr_SetString(PyExc_TypeError, "Pointer argument must be either uint64 or have data_ptr and numel method");
  ptr_info.valid = false;
  return ptr_info;
}}

{packet_code}
static PyObject* launch(PyObject* self, PyObject* args) {{
  int gridX, gridY, gridZ;
  uint64_t _stream;
  uint64_t _function;
  PyObject *launch_enter_hook = NULL;
  PyObject *launch_exit_hook = NULL;
  PyObject *kernel_metadata = NULL;
  PyObject *launch_metadata = NULL;
  {" ".join([f"{_extracted_type(ty)} _arg{i}; " for i, ty in signature.items()])}
  if(!PyArg_ParseTuple(args, \"{format}\", &gridX, &gridY, &gridZ, &_stream, &_function,
                                           &kernel_metadata, &launch_metadata,
                                           &launch_enter_hook, &launch_exit_hook {args_list})) {{
    return NULL;
  }}

  int numWarps, numCtas, shared;
  int clusterDimX, clusterDimY, clusterDimZ;
  if (!PyArg_ParseTuple(kernel_metadata, \"iiiiii\", &numWarps, &numCtas, &shared, &clusterDimX, &clusterDimY, &clusterDimZ)) {{
    PyErr_SetString(PyExc_TypeError, "kernel_metadata must be a tuple");
    return NULL;
  }}

  // extract launch metadata
  if (launch_enter_hook != Py_None){{
    PyObject* args = Py_BuildValue("(O)", launch_metadata);
    PyObject* ret = PyObject_CallObject(launch_enter_hook, args);
    Py_DECREF(args);
    if (!ret)
      return NULL;
  }}

  // raise exception asap
  {"; ".join([f"DevicePtrInfo ptr_info{i} = getPointer(_arg{i}, {i}); if (!ptr_info{i}.valid) return NULL;" if ty[0] == "*" else "" for i, ty in signature.items()])};
  Py_BEGIN_ALLOW_THREADS;
  _launch(gridX, gridY, gridZ, clusterDimX, clusterDimY, clusterDimZ, (XPUStream)_stream, (XPUFunc)_function{", " + ", ".join(f"ptr_info{i}.dev_ptr, ptr_info{i}.numel" if ty[0] == "*" else f"_arg{i}" for i, ty in signature.items()) if len(signature) > 0 else ""});
  Py_END_ALLOW_THREADS;
  if (PyErr_Occurred()) {{
    return NULL;
  }}

  if(launch_exit_hook != Py_None){{
    PyObject* args = Py_BuildValue("(O)", launch_metadata);
    PyObject* ret = PyObject_CallObject(launch_exit_hook, args);
    Py_DECREF(args);
    if (!ret)
      return NULL;

  }}

  // return None
  Py_INCREF(Py_None);
  return Py_None;
}}

static PyMethodDef ModuleMethods[] = {{
  {{"launch", (PyCFunction)launch, METH_VARARGS | METH_KEYWORDS, "Entry point for all kernels with this signature"}},
  {{NULL, NULL, 0, NULL}} // sentinel
}};

static struct PyModuleDef ModuleDef = {{
  PyModuleDef_HEAD_INIT,
  \"__triton_launcher\",
  NULL, //documentation
  -1, //size
  ModuleMethods
}};


PyMODINIT_FUNC PyInit___triton_launcher_xpu(void) {{
  PyObject *m = PyModule_Create(&ModuleDef);
  if(m == NULL) {{
    return NULL;
  }}
  {packet_export}
  PyModule_AddFunctions(m, ModuleMethods);
  return m;
}}

"""
    return src


class XPUUtils(object):
    procedure: List[int] = [0, 0, 0]

    def __init__(self):
        mod = compile_module_from_src(Path(os.path.join(dirname, "driver.c")).read_text(), "xpu_utils")
        self.load_binary = mod.load_binary
        self.get_device_properties = mod.get_device_properties


def _get_launcher_fn_name(src):
    """Robustly extract kernel name from ASTSource, handling JITFunction variants."""
    fn = getattr(src, 'fn', None)
    if fn is None:
        return 'unknown'
    return (getattr(fn, 'name', None) or getattr(fn, '__name__', None)
            or getattr(getattr(fn, 'fn', None), '__name__', None) or str(fn))


# Read once: this sits on the launch path, where a `os.environ` lookup per call is
# a measurable share of a small kernel's cost. Set it before the first launch.
_PRINT_TRITON_FUNC = bool(int(os.environ.get("PRINT_TRITON_FUNC", 0)))


def _print_triton_launcher_info(fn_name, signature, constants, args):
    """Print kernel launch info when PRINT_TRITON_FUNC env var is set.
    args layout: grid_0, grid_1, grid_2, stream, function, packed_metadata,
                 launch_metadata, launch_enter_hook, launch_exit_hook, *kernel_args
    """
    print(f"[Triton XPU Run] kernel={fn_name}")
    print(f"  grid      = ({args[0]}, {args[1]}, {args[2]})")
    if signature:
        print(f"  signature = {signature}", flush=True)
    if constants:
        print(f"  constants = {constants}", flush=True)
    for i, v in enumerate(args[9:]):
        if hasattr(v, 'shape'):
            print(f"  arg[{i}]   shape={tuple(v.shape)}, dtype={v.dtype}", flush=True)
        elif isinstance(v, int):
            print(f"  arg[{i}]   int={v}", flush=True)


class XPULauncher(object):

    def __init__(self, src, metadata):
        self.supports_sized_pointers = metadata.xpu_arch == 3 and not metadata.is_sdnn
        self._fn_name = _get_launcher_fn_name(src)
        self._signature = dict(src.signature) if hasattr(src, 'signature') else {}
        self._constants = dict(src.constants) if hasattr(src, 'constants') else {}
        # Use the same leaf order for the launcher signature and its values.
        # A DistributedRtContext supplies its two handles through indexing.
        arg_types = tuple(self._signature.values())
        self._runtime_arg_paths = find_paths_if(arg_types, lambda _, ty: ty != "constexpr")
        signature = {i: get_iterable_path(arg_types, path) for i, path in enumerate(self._runtime_arg_paths)}
        self._is_sdnn = bool(getattr(metadata, "is_sdnn", False))
        self._expanded_descriptors = self._is_sdnn or getattr(metadata, "expanded_descriptors", False)
        self._implicit_dist = bool(getattr(metadata, "flagcx_implicit_args", False))
        src = make_launcher(signature, metadata)
        mod = compile_module_from_src(src, "__triton_launcher_xpu", metadata.xpu_arch)
        self.launch = mod.launch
        # Flat kernels with no descriptors or implicit handles can use the
        # arguments directly. Nested tuples need the same leaf order as the ABI.
        self._num_operands = len(arg_types)
        self._can_launch_flat = (not self._implicit_dist
                                 and self._runtime_arg_paths == [(i, ) for i in range(self._num_operands)]
                                 and not any(ty.startswith("tensordesc") for ty in signature.values()))

        # Only ordinary named operands have a one-to-one launch ABI. Select
        # their live values by name, preserving order and dropping constexprs.
        from operator import itemgetter
        self._bound_operands = None
        if (not getattr(self, "_implicit_dist", False) and all(
                isinstance(k, str) and isinstance(t, str) and not t.startswith(("tensordesc", "*tensordesc"))
                for k, t in self._signature.items())):
            names = tuple(k for k, t in self._signature.items() if t != "constexpr")
            if len(names) > 1:
                self._bound_operands = itemgetter(*names)
            elif names:
                self._bound_operands = lambda values: (values[names[0]], )
            else:
                self._bound_operands = lambda values: ()

    def launch_bound(self, x, y, z, stream, function, metadata, values):
        select = self._bound_operands
        if select is None or _PRINT_TRITON_FUNC:
            return self(x, y, z, stream, function, metadata, None, None, None, *values.values())
        return self.launch(x, y, z, stream, function, metadata, None, None, None, *select(values))

    def __call__(self, *args):
        if _PRINT_TRITON_FUNC:
            _print_triton_launcher_info(self._fn_name, self._signature, self._constants, args)
        # args = (gridX, gridY, gridZ, stream, function, metadata,
        #         launch_metadata, enter_hook, exit_hook, *bound_args)
        # Drop constexpr entries from bound_args: kernel ABI only takes
        # non-constexpr runtime params; gridX/Y/Z are injected by
        # xpuLaunchKernel itself (LoopGrid pass appended them as kernel args).
        if self._can_launch_flat and len(args) == 9 + self._num_operands:
            self.launch(*args)
            return

        fixed = args[:9]
        kernel_args = args[9:]
        # A TensorDescriptor expands to (4*rank + 2) flat arguments, matching
        # tensor_descriptor_type._flatten_ir: the handle group (base pointer,
        # shape and strides as i64, padding flag) followed by the Python-visible
        # `.shape` (i32) and `.strides` (i64) tuples.  Shape and strides are
        # therefore passed twice, with the same values.
        TensorDescriptor = _TensorDescriptor
        expanded = []
        for path in self._runtime_arg_paths:
            arg = kernel_args[path[0]] if len(path) == 1 else get_iterable_path(kernel_args, path)
            if TensorDescriptor is not None and isinstance(arg, TensorDescriptor):
                expanded.append(arg.base)  # tensor with data_ptr/numel
                if self._expanded_descriptors:
                    expanded.extend(arg.shape)  # handle shape, i64
                    expanded.extend(arg.strides)  # handle strides, i64
                    expanded.append(arg.padding == "nan")
                expanded.extend(arg.shape)  # .shape, i32
                expanded.extend(arg.strides)  # .strides, i64
            else:
                expanded.append(arg)
        if self._implicit_dist:
            from triton.backends.xpu.distributed import get_implicit_context
            ctx = get_implicit_context()
            # Context indices are DevMem then DevComm. The kernel expects DevComm first.
            expanded[:0] = [int(ctx[1]), int(ctx[0])]
        self.launch(*fixed, *expanded)


@functools.lru_cache(maxsize=1)
def _xpu_utils_singleton():
    return XPUUtils()


def make_flat_launcher(kernel, grid):
    """Bind a compiled kernel to a grid; the result takes the kernel ABI directly,
    skipping per-launch specialization/keying so a hot-loop caller pays almost no
    Python overhead (ported from internal triton for FlagGems flat fast paths)."""
    launch = kernel.run.launch  # C entry of the generated launcher
    fn, packed_metadata = kernel.function, kernel.packed_metadata
    grid_size = len(grid)
    grid_0 = grid[0]
    grid_1 = grid[1] if grid_size > 1 else 1
    grid_2 = grid[2] if grid_size > 2 else 1

    def flat_launch(stream, *operands):
        launch(grid_0, grid_1, grid_2, stream, fn, packed_metadata, None, None, None, *operands)

    return flat_launch


class FlatLauncherCache:
    """Bind compiled kernels once, launch them flat many times (per-device split).
    `key` must cover everything the compiled kernel depends on (dtypes, constexprs,
    grid). Mirrors internal triton's cache so FlagGems' `driver.active.flat_launchers`
    fast path is available on FlagTree too."""

    def __init__(self, drv):
        self._driver = drv
        self._entries = {}

    def acquire(self, kernel_fn, key):
        device = self._driver.get_current_device()
        return self._entries.get((device, kernel_fn, key)), self._driver.get_current_stream(device)

    def bind(self, kernel_fn, key, kernel, grid):
        device = self._driver.get_current_device()
        self._entries[(device, kernel_fn, key)] = make_flat_launcher(kernel, grid)


class XPUDriver(GPUDriver):

    make_flat_launcher = staticmethod(make_flat_launcher)

    def __init__(self):
        self.utils = _xpu_utils_singleton()
        self.xpu_utils = _xpu_utils_singleton()
        self.launcher_cls = XPULauncher
        self.launcher_cls_xpu = XPULauncher
        super().__init__()
        # ==================== FLAGTREE XPU SYNC MARK ====================
        # GPUDriver wires these methods to torch.cuda.*, which initializes the
        # NVIDIA CUDA driver.  The XPU3 smoke/runtime path must not require a
        # CUDA-capable NVIDIA driver just to identify the active XPU target.
        # ==================== FLAGTREE XPU SYNC MARK ====================
        self.get_current_device = self._get_current_xpu_device
        self.set_current_device = self._set_current_xpu_device
        self.flat_launchers = FlatLauncherCache(self)

    @staticmethod
    def _get_current_xpu_device():
        # torch (torch_xmlir) owns the device/stream state: every kernel launch
        # and every CUDA-graph capture happens on torch's *current* device, and
        # torch.cuda.set_device(n) does NOT touch TRITON_XPU_DEVICE.  Reading
        # the env var here made triton submit to the wrong device/stream
        # whenever the torch device != the env default (multi-GPU rank != 0:
        # capture failed with xpuLaunchKernel err -900, or silently recorded an
        # empty graph).  Device masking itself is done via CUDA_VISIBLE_DEVICES,
        # so torch's index space IS the runtime's.  Query torch as the source
        # of truth; keep the env var as a fallback for compile-only/smoke paths
        # with no usable torch device (the original reason for this override).
        try:
            t = _torch if _torch is not None else __import__("torch")
            return int(t.cuda.current_device())
        except Exception:
            return int(os.environ.get("TRITON_XPU_DEVICE", os.environ.get("XPU_VISIBLE_DEVICE", "0")))

    @staticmethod
    def _set_current_xpu_device(device):
        # Mirror into torch so the runtime device state and the env marker
        # cannot disagree; the env var stays for consumers reading it directly.
        try:
            import torch
            torch.cuda.set_device(device)
        except Exception:
            pass
        os.environ["TRITON_XPU_DEVICE"] = str(device)

    @staticmethod
    def is_active():
        if os.environ.get("TRITON_BACKEND") == "xpu" or os.environ.get("FLAGTREE_BACKEND") == "xpu":
            return True
        try:
            from triton._flagtree_backend import FLAGTREE_BACKEND
            return FLAGTREE_BACKEND == "xpu"
        except Exception:
            return False

    def get_current_target(self):
        device = self.get_current_device()
        arch = self.utils.get_device_properties(device)["device_model"]
        warp_size = 1  # we don't have warp
        # Backend string reported in GPUTarget, configurable for ecosystem
        # compatibility:
        #   default "cuda": this stack's torch presents the XPU under the
        #       torch.cuda interface, and downstream projects (sglang / vLLM /
        #       FlagGems-style kernels) key their device dispatch on
        #       target.backend == "cuda".
        #   TRITON_XPU_TARGET_BACKEND=xpu restores the pre-3.6-migration string
        #       (Intel-xtriton heritage).
        #   Any other string (e.g. "kunlun") is accepted too; XPUBackend
        #       .supports_target accepts the configured string plus the
        #       "cuda"/"xpu" aliases so kernels cached under any prior setting
        #       still deserialize and route here.
        backend_str = os.environ.get("TRITON_XPU_TARGET_BACKEND", "cuda")
        return GPUTarget(backend_str, arch, warp_size)

    def map_python_to_cpp_type(self, ty: str) -> str:
        return ty_to_cpp(ty)

    def get_active_torch_device(self):
        import torch
        # Must agree with get_device_interface(): on this stack torch is
        # torch_xmlir, which presents the XPU under the torch.cuda interface
        # (native torch here is built without USE_XPU, so a torch.device("xpu")
        # object would be rejected by every torch API).  Mirror native xtriton
        # 3.0, which also has no "xpu" torch device: only the compilation
        # GPUTarget is named "xpu".  If this stack ever moves to a torch build
        # with native XPU support, flip this together with get_device_interface.
        return torch.device("cuda", self.get_current_device())

    def get_device_interface(self):
        import torch
        # On this stack PyTorch itself is built without USE_XPU. torch_xmlir
        # injects an XPU runtime shim under torch.cuda.* (see
        # "SYMBOL_REWRITE torch success" at import time). Returning torch.xpu
        # would hit PyTorch's native unsupported stub and trigger
        # "Torch not compiled with XPU enabled" inside _lazy_init().
        return torch.cuda

    def get_benchmarker(self):
        return _do_bench_wall_clock

    def get_empty_cache_for_benchmark(self):
        # torch_xmlir maps the XPU runtime onto torch.cuda.*; allocating with
        # device='xpu' would hit PyTorch's native unsupported XPU path. Use
        # device='cuda' so we go through the torch_xmlir shim.
        import torch
        return torch.empty(int(256e6 // 4), dtype=torch.int, device='cuda')

    def clear_cache(self, cache):
        cache.zero_()


# Ceiling on the warmup / repetition counts the benchmarker below will run.
# `do_bench` sizes both from the estimate alone, so a bad estimate multiplies
# straight through; this bounds the damage whatever the estimate says.
_BENCH_MAX_ITERS = 1000


def _bench_quantile(a, q):
    n = len(a)
    a = sorted(a)

    def get_quantile(q_):
        if not (0 <= q_ <= 1):
            raise ValueError("Quantiles must be in the range [0, 1]")
        point = q_ * (n - 1)
        lower = math.floor(point)
        upper = math.ceil(point)
        t = point - lower
        return (1 - t) * a[lower] + t * a[upper]

    return [get_quantile(q_) for q_ in q]


def _bench_summarize(times, quantiles, return_mode):
    """Local copy of triton.testing's private ``_summarize_statistics``.

    Importing a leading-underscore helper couples the XPU benchmarker to
    upstream's internals; a rename would only surface as an ImportError on the
    first autotune.  The behaviour here is the version this was copied from
    (linear-interpolation quantiles, statistics.mean/median).
    """
    if quantiles is not None:
        ret = _bench_quantile(times, quantiles)
        if len(ret) == 1:
            ret = ret[0]
        return ret
    if return_mode == "all":
        return times
    elif return_mode == "min":
        return min(times)
    elif return_mode == "max":
        return max(times)
    elif return_mode == "mean":
        return statistics.mean(times)
    elif return_mode == "median":
        return statistics.median(times)


def _do_bench_wall_clock(fn, warmup=25, rep=100, grad_to_none=None, quantiles=None, return_mode="mean"):
    """`triton.testing.do_bench` with wall-clock timing instead of device events.

    `triton.testing.do_bench` sizes its repetition count from an estimate taken
    with device events.  On this stack `get_device_interface()` hands back
    torch_xmlir's `torch.cuda` shim, and that shim's `Event.elapsed_time()`
    reports 0 for kernels that have already completed, so the estimate comes
    out as 0, the 1e-3 ms floor in `testing.py` turns it into 1e-3, and
    `n_repeat = int(100 / 1e-3)` becomes 100_000 -- 125k launches per autotune
    config.  Measured cost: FlagGems `fractional_max_pool3d` needs ~2 h per
    autotune key, six configs, which reads as a compiler hang.

    Wall clock does not go through the shim, so the estimate is real.  Each
    repetition is timed between two synchronizes: with a single synchronize at
    the end the loop would only measure how fast the host can enqueue, and the
    quantiles autotuning asks for need per-repetition samples anyway.  A
    synchronize per repetition costs little next to any kernel large enough for
    its timing to matter.

    Set TRITON_XPU_BENCH_USE_EVENTS=1 to get the upstream implementation back,
    e.g. once the shim returns real elapsed times.
    """
    assert return_mode in ["min", "max", "mean", "median", "all"]

    if os.getenv("TRITON_XPU_BENCH_USE_EVENTS", "0") == "1":
        from triton.testing import do_bench
        return do_bench(fn, warmup=warmup, rep=rep, grad_to_none=grad_to_none, quantiles=quantiles,
                        return_mode=return_mode)

    import time

    from triton.runtime import driver

    active = driver.active
    di = active.get_device_interface()

    fn()
    di.synchronize()

    cache = active.get_empty_cache_for_benchmark()

    def once():
        if grad_to_none is not None:
            for x in grad_to_none:
                x.grad = None
        # Clear the L2 cache before each run, as the upstream implementation does.
        active.clear_cache(cache)
        fn()

    # Estimate on wall clock.  The first batch is untimed warmup: it pays for
    # the JIT of any lazily-built launch path, which would otherwise land in
    # the estimate below.
    for _ in range(5):
        once()
    di.synchronize()

    start = time.perf_counter()
    for _ in range(5):
        once()
    di.synchronize()
    estimate_ms = (time.perf_counter() - start) * 1000.0 / 5
    # Keep the upstream floor so a genuinely free closure does not divide by zero.
    estimate_ms = max(estimate_ms, 1e-3)

    n_warmup = min(max(1, int(warmup / estimate_ms)), _BENCH_MAX_ITERS)
    n_repeat = min(max(1, int(rep / estimate_ms)), _BENCH_MAX_ITERS)

    for _ in range(n_warmup):
        once()

    times = []
    for _ in range(n_repeat):
        # Upstream do_bench flushes the L2 cache before start_event.record(),
        # so the flush is not part of the sample; keep the same boundary here.
        # The synchronize makes the start time the first instruction of fn.
        if grad_to_none is not None:
            for x in grad_to_none:
                x.grad = None
        active.clear_cache(cache)
        di.synchronize()
        start = time.perf_counter()
        fn()
        di.synchronize()
        times.append((time.perf_counter() - start) * 1000.0)

    return _bench_summarize(times, quantiles, return_mode)
