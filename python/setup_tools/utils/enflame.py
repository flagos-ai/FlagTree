# Copyright 2025-     FlagOS Contributors
#
# Permission is hereby granted, free of charge, to any person obtaining a copy
# of this software and associated documentation files (the "Software"), to deal
# in the Software without restriction, including without limitation the rights
# to use, copy, modify, merge, publish, distribute, sublicense, and/or sell
# copies of the Software, and to permit persons to whom the Software is
# furnished to do so, subject to the following conditions:
#
# The above copyright notice and this permission notice shall be included in all
# copies or substantial portions of the Software.
#
# THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR
# IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY,
# FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT. IN NO EVENT SHALL THE
# AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER
# LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING FROM,
# OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS IN THE
# SOFTWARE.

import glob
import importlib.util
import os
import shutil
import sys
from pathlib import Path

from python.setup_tools.utils.default import FlagCXRegistrar, printinfo


def register_cache(cache, flagtree_backend, check_env, set_llvm_env):
    cache.store(
        file="llvm-fc83c68-gcc9-x64",
        condition=("enflame" == flagtree_backend),
        url="https://baai-cp-web.ks3-cn-beijing.ksyuncs.com/trans/enflame-llvm23-fc83c68-gcc9-x64_v0.4.0.tar.gz",
        pre_hook=lambda: check_env("KURAMA_LLVM_DIR"),
        post_hook=lambda path: os.environ.update({
            "KURAMA_LLVM_DIR": str(path),
            "LLVM_INCLUDE_DIRS": str(Path(path) / "include"),
            "LLVM_LIBRARY_DIR": str(Path(path) / "lib"),
            "LLVM_SYSPATH": str(path),
        }),
    )

def get_package_data_tools():
    """Declare tool files to be packaged"""
    return [
        "triton-gcu300-opt",
        "triton-gcu400-opt",
        "libtriton_gcu300_core.so",
        "libtriton_gcu400_core.so",
        "_triton_gcu300*.so",
        "_triton_gcu400*.so",
        # Generated in the build dir by triton_global.cmake and staged into
        # the backend dir by install_extension; declared here for packaging.
        "VERSION",
    ]


def _find_mlir_core_path():
    """Find MLIR Python bindings (mlir_core) from LLVM env vars or flagtree cache."""
    search_roots = []
    for env_var in ("LLVM_SYSPATH", "KURAMA_LLVM_DIR"):
        val = os.environ.get(env_var, "")
        if val:
            search_roots.append(val)

    home = os.environ.get("HOME", os.path.expanduser("~"))
    flagtree_cache = os.environ.get("FLAGTREE_CACHE_DIR", os.path.join(home, ".flagtree"))
    enflame_cache = os.path.join(flagtree_cache, "enflame")
    if os.path.isdir(enflame_cache):
        for entry in os.listdir(enflame_cache):
            entry_path = os.path.join(enflame_cache, entry)
            if os.path.isdir(entry_path) and "llvm" in entry.lower():
                search_roots.append(entry_path)

    for root in search_roots:
        candidate = os.path.join(root, "python_packages", "mlir_core")
        if os.path.isdir(os.path.join(candidate, "mlir")):
            return candidate

    try:
        spec = importlib.util.find_spec("mlir")
        if spec and spec.origin:
            return None
    except (ModuleNotFoundError, ValueError):
        pass
    return None


def install_extension(*args, **kargs):
    """Copy GCU binaries and shared libraries to the backend directory."""
    _python_dir = Path(__file__).parent.parent.parent
    if str(_python_dir) not in sys.path:
        sys.path.insert(0, str(_python_dir))
    from build_helpers import get_cmake_dir

    cmake_dir = get_cmake_dir()
    binary_dir = cmake_dir / "bin"
    lib_dir = cmake_dir / "lib"

    project_root_dir = cmake_dir.parent.parent

    dst_dir = project_root_dir / "third_party" / "enflame" / "backend"
    dst_dir.mkdir(parents=True, exist_ok=True)

    # Copy triton-gcu*-opt executables from bin/
    for target in ["triton-gcu300-opt", "triton-gcu400-opt"]:
        src_path = binary_dir / target
        dst_path = dst_dir / target
        if src_path.exists():
            print(f"Copying {src_path} -> {dst_path}")
            shutil.copy(src_path, dst_path)
            os.chmod(dst_path, 0o755)
        else:
            print(f"Warning: {src_path} not found, skipping")

    # Stage the VERSION file generated in the build dir by triton_global.cmake.
    # It is read at runtime by backend.py::_triton_version(); we only copy (not
    # generate) it here, keeping the source tree clean.
    version_src = binary_dir / "VERSION"
    if version_src.exists():
        version_dst = dst_dir / "VERSION"
        print(f"Copying {version_src} -> {version_dst}")
        shutil.copy2(version_src, version_dst)
    else:
        print(f"Warning: {version_src} not found, skipping")

    # The FlagCX python wrapper (triton/experimental/tle/language/flagcx_wrapper.py)
    # is staged by EnflameFlagCXRegistrar (the handle_flagcx hook), which runs at
    # setup time, before build_py. Keeping the copy in one place avoids staging
    # two different versions of the file.

    # Copy core shared libraries and Python binding .so from lib/
    # toolkit.py expects these next to the backend directory
    so_patterns = [
        "libtriton_gcu300_core.so*",
        "libtriton_gcu400_core.so*",
        "_triton_gcu300*.so",
        "_triton_gcu400*.so",
    ]
    for pattern in so_patterns:
        for src_path in sorted(glob.glob(str(lib_dir / pattern))):
            src_path = Path(src_path)
            dst_path = dst_dir / src_path.name
            print(f"Copying {src_path} -> {dst_path}")
            shutil.copy2(src_path, dst_path)

    # gcu.cpp now lives in backend/utils/, so it is installed together with the
    # backend directory (which is symlinked/packaged as a whole). No explicit copy needed.

    # Copy MLIR Python bindings to build_lib for packaging
    build_ext = kargs.get('build_ext')
    if build_ext and hasattr(build_ext, 'build_lib'):
        mlir_core_path = _find_mlir_core_path()
        if mlir_core_path:
            mlir_src = os.path.join(mlir_core_path, "mlir")
            mlir_dst = os.path.join(build_ext.build_lib, "mlir")
            if os.path.isdir(mlir_src):
                if os.path.exists(mlir_dst):
                    shutil.rmtree(mlir_dst)
                shutil.copytree(mlir_src, mlir_dst)
                print(f"Copied MLIR Python bindings from {mlir_src} to {mlir_dst}", file=sys.stderr)
                _stage_multipython_mlir(mlir_dst)


def _stage_multipython_mlir(mlir_dst):
    """Add the MLIR extension modules built for the other python versions.

    The package copied from the LLVM syspath only carries the extension modules
    of the interpreter LLVM was built with.  build.sh's mlir_python step builds
    the same modules once per version the wheel promises and leaves them in
    FLAGTREE_MLIR_PY_DIR, where this copies them from; their file names carry
    each interpreter's EXT_SUFFIX, so python loads the one built for it.

    Every module the wheel ships has to exist for every version (anything else
    breaks the py3-none-any promise), so the modules that are not in the list the
    step wrote are removed: the two python_test modules are among them, as they
    cannot be built outside of LLVM at all.
    """
    staging_dir = os.environ.get("FLAGTREE_MLIR_PY_DIR")
    if not staging_dir:
        return

    modules_file = os.path.join(staging_dir, "modules.txt")
    if not os.path.isfile(modules_file):
        raise RuntimeError(f"FLAGTREE_MLIR_PY_DIR is set to {staging_dir}, but it holds no "
                           "modules.txt: run `.pipeline/build.sh mlir_python` before building "
                           "the wheel")
    with open(modules_file, encoding="utf-8") as stream:
        modules = {line.strip() for line in stream if line.strip()}

    libs_dst = os.path.join(mlir_dst, "_mlir_libs")
    copied = 0
    for name in sorted(os.listdir(staging_dir)):
        if name.endswith(".so"):
            shutil.copy2(os.path.join(staging_dir, name), os.path.join(libs_dst, name))
            copied += 1

    removed = 0
    for name in sorted(os.listdir(libs_dst)):
        if not name.endswith(".so") or name.startswith("libMLIRPythonCAPI"):
            continue
        if name.split(".")[0] not in modules:
            os.remove(os.path.join(libs_dst, name))
            removed += 1

    print(f"Staged {copied} per-version MLIR modules in {libs_dst} "
          f"({removed} removed that no version can supply)", file=sys.stderr)


<<<<<<< HEAD
# Language extension packages that are aliased onto the GCU one when the wheel
# is packaged.  GCU has no CUDA/HIP semantics, but upstream code imports these
# names directly, so both are replaced by a copy of the sibling `gcu` package.
LANGUAGE_EXTRA_ALIASES = ("cuda", "hip")


def _remove_path(path):
    """Drop whatever sits at `path`: a symlink, a plain file or a directory."""
    if os.path.islink(path) or os.path.isfile(path):
        os.unlink(path)
    elif os.path.isdir(path):
        shutil.rmtree(path)


def finalize_build_tree(build_lib):
    """Fill triton/language/extra/{cuda,hip} with the GCU package.

    setup.py calls this right after build_py has staged the tree, at which point
    every backend's `language` directory has been copied under its vendor name:
    `triton/language/extra/cuda` comes from the NVIDIA backend and `hip` from the
    AMD one.  Neither is GCU code, yet the names are imported by upstream code,
    so each is dropped and replaced by a copy of the sibling `gcu` package.

    A copy is used instead of a symlink on purpose: build_py copies *through* a
    link, so the vendor files of the next packaging run would land inside `gcu`,
    and bdist_wheel resolves the links anyway (dir_util.copy_tree keeps no
    symlinks), so the wheel always ends up carrying real files.  Copying keeps
    the staging tree equal to the wheel and leaves nothing to clean up later.
    """
    extra_dir = os.path.join(build_lib, "triton", "language", "extra")
    if not os.path.isdir(extra_dir):
        print(f"[enflame] no {extra_dir}, skipping language extra aliases")
        return

    gcu_dir = os.path.join(extra_dir, "gcu")
    # Without a gcu package there is nothing to copy: an empty directory would
    # ship less than what is there now.
    if not os.path.isdir(gcu_dir):
        print(f"[enflame] no gcu package in {extra_dir}, skipping language extra aliases")
        return

    for name in LANGUAGE_EXTRA_ALIASES:
        alias_path = os.path.join(extra_dir, name)
        _remove_path(alias_path)
        shutil.copytree(gcu_dir, alias_path)
        print(f"[enflame] triton/language/extra/{name} <- gcu")
=======
# ---------------------------------------------------------------------------
# FlagCX (TLE distributed) build and packaging
# ---------------------------------------------------------------------------

# TEMPORARY (enflame): the nvidia path pulls FlagCX from
# https://github.com/flagos-ai/FlagCX and compiles it into the triton wheel.
# The default enflame flow takes the prebuilt artifacts from the installed
# flagcx wheel; when no wheel is installed this build falls back to a FlagCX
# checkout (FLAGCX_SRC_DIR, then the path below) and builds it there with the
# same make flow as nvidia. Once the upstream git source is wired, the checkout
# path can be replaced by the downloaded submodule.
DEFAULT_FLAGCX_SRC_DIR = "/home/xingxing.li/aicompiler_3.0/flagcx/FlagCX"


class EnflameFlagCXRegistrar(FlagCXRegistrar):
    """Stage the FlagCX artifacts into the flagtree wheel.

    Mirrors ``FlagCXRegistrar`` on nvidia: the python wrapper, the headers, the
    host library (``libflagcx.so``) and the device bitcode
    (``libflagcx_device.bc``) all ship inside the triton wheel, so an installed
    wheel is self-contained. Like nvidia, when no flagcx wheel is installed the
    artifacts are built from a FlagCX checkout (reusing ``build/lib`` or the
    ``~/.flagtree/flagcx`` cache before invoking make).
    """

    include_dst_rel = Path("triton") / "experimental" / "tle" / "language" / "include"
    wrapper_dsts_rel = (
        Path("python") / "triton" / "experimental" / "tle" / "language" / "flagcx_wrapper.py",
        Path("third_party") / "enflame" / "backend" / "flagcx_wrapper.py",
    )
    shared_lib_dst_rel = Path("python") / "triton" / "_C"
    bitcode_dst_rel = Path("third_party") / "enflame" / "backend" / "lib"

    def _source_roots(self):
        # The installed flagcx wheel is handled separately; these are the
        # checkout roots, in order: FLAGCX_SRC_DIR, the temporary local
        # checkout, then the submodule path the nvidia path uses.
        roots = []
        src_dir = os.environ.get("FLAGCX_SRC_DIR")
        if src_dir:
            roots.append(Path(src_dir))
        default_src = Path(DEFAULT_FLAGCX_SRC_DIR)
        if default_src.is_dir() and default_src not in roots:
            roots.append(default_src)
        if self.flagcx_src_dir and Path(self.flagcx_src_dir) not in roots:
            roots.append(Path(self.flagcx_src_dir))
        return roots

    def _candidates(self, in_wheel, in_checkout):
        """Wheel first (nvidia-aligned), then the checkout roots."""
        whl_path = self._get_flagcx_wheel_path()
        if whl_path is not None:
            yield whl_path.joinpath(*in_wheel)
        for root in self._source_roots():
            yield root.joinpath(*in_checkout)

    @staticmethod
    def _first_file(paths):
        return next((path for path in paths if path.is_file()), None)

    @staticmethod
    def _first_dir(paths):
        return next((path for path in paths if path.is_dir()), None)

    def _get_wrapper_src(self):
        """The FlagCX python API the TLE runtime imports (``flagcx/api.py``)."""
        paths = list(self._candidates(("api.py",), ("src", "flagcx", "api.py")))
        # Older checkouts keep the wrapper under plugin/interservice.
        paths += [root / "plugin" / "interservice" / "flagcx_wrapper.py" for root in self._source_roots()]
        return self._first_file(paths)

    def _get_include_src(self):
        """The FlagCX headers a consumer compiles against."""
        return self._first_dir(self._candidates(("include",), ("flagcx", "include")))

    def _get_shared_lib_src(self):
        return self._first_file(
            self._candidates(("lib", self.shared_lib_name), ("build", "lib", self.shared_lib_name)))

    def _get_bitcode_src(self):
        return self._first_file(
            self._candidates(("lib", self.bitcode_name), ("build", "lib", self.bitcode_name)))

    def is_available(self):
        # Staging is best-effort: missing artifacts only warn, so a wheel can
        # still be built and the runtime can fall back to FLAGCX_* or the flagcx wheel.
        return True

    def _copy_file(self, src, dst_rel, what):
        if src is None:
            printinfo(f"Enflame FlagCX: no {what} found (flagcx wheel, FLAGCX_SRC_DIR "
                      f"or {DEFAULT_FLAGCX_SRC_DIR})")
            return
        dst = Path(self.flagtree_dir) / dst_rel
        dst.parent.mkdir(parents=True, exist_ok=True)
        if dst.exists() and dst.resolve() == src.resolve():
            return
        shutil.copy2(src, dst)
        printinfo(f"FlagCX: {what} copied from {src} to {dst}")

    def get_compile_cmds(self):
        """NV-compatible build commands, run with cwd=flagcx_src_dir.

        The base registrar reuses ~/.flagtree/flagcx and <src>/build/lib before
        invoking these. device_bitcode also builds the host library (it depends
        on `all` with COMPILE_KERNEL=1), so it runs first; the shared-lib entry
        then finds build/lib/libflagcx.so already built.
        """
        nproc = str(os.cpu_count())
        arch = os.environ.get("FLAGCX_BITCODE_ARCH", "gcu400")
        return {
            self.bitcode_name: ["make", "-j", nproc, "USE_ENFLAME=1",
                                f"DEVICE_BITCODE_ARCH={arch}", "device_bitcode"],
            self.shared_lib_name: ["make", "-j", nproc, "USE_ENFLAME=1"],
        }

    def _materialize_source_tree(self):
        """Materialize the FlagCX source tree this build compiles.

        nvidia clones the FlagCX submodule into third_party/tle/third_party/
        flagcx and compiles there. Until the upstream source is wired, replace
        that clone with a copy of the local checkout, placed under
        <repo>/build/flagcx-src (gitignored) so a build never mutates the
        shared checkout. The cache -> build/lib -> make flow then runs on the
        copy exactly as it does on nvidia.
        """
        src = next((root for root in self._source_roots()
                    if (root / "Makefile").is_file() and (root / "bindings" / "ir" / "enflame").is_dir()),
                   None)
        if src is None:
            return False
        dst = Path(self.flagtree_dir) / "build" / "flagcx-src"
        if src.resolve() != dst.resolve():
            if self._is_flagcx_recompile_required():
                shutil.rmtree(dst, ignore_errors=True)
            if not (dst / "Makefile").is_file():
                printinfo(f"FlagCX: copying local checkout {src} -> {dst} "
                          "(temporary replacement for the nvidia git clone)")

                def _ignore(dir_path, names):
                    ignored = {name for name in names if name == ".git"}
                    if Path(dir_path).name == "build" and "obj" in names:
                        ignored.add("obj")
                    return ignored

                shutil.copytree(src, dst, ignore=_ignore)
        root = dst if (dst / "Makefile").is_file() else src
        self.flagcx_src_dir = str(root)
        self.src_lib_dir = root / "build" / "lib"
        # _set_path cached these from the (possibly absent) submodule path;
        # refresh them so the cache/build/lib short-circuits see this tree.
        for lib_name in (self.bitcode_name, self.shared_lib_name):
            setattr(self, f"{lib_name.split('.')[0]}_src_path", self.src_lib_dir / lib_name)
        return True

    def run(self):
        # Same payload as the nvidia registrar, so the triton wheel is
        # self-contained; the python wrapper is what the TLE runtime imports.
        wrapper_src = self._get_wrapper_src()
        for dst_rel in self.wrapper_dsts_rel:
            self._copy_file(wrapper_src, dst_rel, "flagcx_wrapper.py")
        include_src = self._get_include_src()
        if include_src is None:
            printinfo("Enflame FlagCX: no FlagCX headers found; the runtime falls "
                      "back to FLAGCX_INCLUDE_PATH or the flagcx wheel")
        else:
            include_dst = Path(self.flagtree_dir) / "python" / self.include_dst_rel
            if include_dst.exists():
                shutil.rmtree(include_dst)
            shutil.copytree(include_src, include_dst)
            printinfo(f"FlagCX headers copied from {include_src} to {include_dst}")

        if self._get_flagcx_wheel_path() is not None:
            # Default flow: the installed flagcx wheel already carries the
            # prebuilt host library and device bitcode.
            self._copy_file(self._get_shared_lib_src(),
                            self.shared_lib_dst_rel / self.shared_lib_name, self.shared_lib_name)
            self._copy_file(self._get_bitcode_src(), self.bitcode_dst_rel / self.bitcode_name,
                            self.bitcode_name)
            return

        # NV-compatible flow: no wheel, so materialize the source tree (local
        # copy instead of the nvidia git clone) and let the base registrar run
        # cache -> build/lib -> make, then stage python/triton/_C/libflagcx.so
        # and backend/lib/*.bc.
        if not self._materialize_source_tree():
            printinfo("Enflame FlagCX: no flagcx wheel and no FlagCX checkout to build "
                      f"from (set FLAGCX_SRC_DIR or {DEFAULT_FLAGCX_SRC_DIR}); the "
                      "runtime falls back to FLAGCX_* or the flagcx wheel.")
            return
        # The base registrar copies into the runtime paths without creating
        # them; python/triton/_C exists already, backend/enflame/lib does not.
        for lib_name in (self.bitcode_name, self.shared_lib_name):
            runtime_path = self._get_runtime_path(lib_name)
            if runtime_path is not None:
                runtime_path.parent.mkdir(parents=True, exist_ok=True)
        self._compile_and_cache()


def handle_flagcx(*args, **kwargs):
    registrar = EnflameFlagCXRegistrar(kwargs)
    if not registrar.is_available():
        printinfo("FlagCX is not available, skipping compilation...")
        return
    registrar.run()

>>>>>>> 80ac05b1f ([Feature](TCC-2634) triton-tle: integrate flagcx(backend:eccl)+gcu runtime to tle distribute)
