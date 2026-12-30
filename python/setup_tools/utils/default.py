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

import hashlib
import json
import os
import shutil
import subprocess
import sys
import tempfile
from importlib.machinery import PathFinder
from pathlib import Path

global registrar


def printinfo(msgs):
    print(f" [TLE-DIST-INFO]: {msgs}.")


def _is_dist_dev_mode():
    ENVS = ("DIST_DEV", "DEV_MODE", "FLAGCX_DEV")
    for env in ENVS:
        env_value = os.environ.get(env, "0")
        if env_value in ("1", "true", "True", "ON"):
            printinfo("Running in Tle-Distributed development mode...")
            return True
    printinfo("\033[32mRunning in Tle-Distributed release mode, if\033[0m " \
    "\033[32myou want to run in development mode, please set DIST_DEV=1\033[0m")
    return False


DIST_DEV_MODE = _is_dist_dev_mode()


class FlagCXRegistrar:

    def __init__(self, external):
        self.bitcode_name = "libflagcx_device.bc"
        self.shared_lib_name = "libflagcx.so"
        self._set_path(external)

    def _is_flagcx_recompile_required(self):
        ENVS = ("FLAGCX_RECOMPILE", "DIST_RECOMPILE")
        for env in ENVS:
            env_value = os.environ.get(env, "0")
            if env_value in ("1", "true", "True", "ON"):
                printinfo(f"Recompiling FlagCX due to {env}={env_value}\n ")
                return env_value
        return False

    def _get_flagcx_wheel_path(self):
        if os.environ.get("FLAGCX_SRC_DIR") and self.backend_name != "enflame":
            return None
        spec = PathFinder.find_spec("flagcx", sys.path)
        return Path(spec.origin).parent if spec and spec.origin else None

    def _is_cache_available(self):
        ENVS = ("FLAGCX_CACHE", "DIST_CACHE")

        for env in ENVS:
            env_value = os.environ.get(env, "1")
            if env_value == "clean":
                shutil.rmtree(self.cache_lib_dir, ignore_errors=True)
                os.makedirs(self.cache_lib_dir, exist_ok=True)
                printinfo(f"Cache {self.cache_lib_dir} cleaned due to {env}={env_value}\n ")
            if env_value in ("0", "false", "False", "OFF", "clean"):
                return False
        return True

    def is_available(self):
        return Path(self.flagcx_src_dir).exists()

    def _set_path(self, external):
        submodule = external['backend']
        flagtree_cache = external['cache']
        flagtree_config = external['configs']
        backend_name = flagtree_config.flagtree_backend
        self.backend_name = "nvidia" if not backend_name else backend_name
        self.flagcx_src_dir = submodule.dst_path
        self.flagtree_dir = flagtree_config.flagtree_root_dir
        self.src_lib_dir = Path(self.flagcx_src_dir) / "build" / "lib"
        # Host and device artifacts must match the selected backend and revision.
        self.flagcx_revision = submodule.commit_id
        if self.flagcx_revision:
            revision = self.flagcx_revision[:12]
        else:
            # Local checkouts always rebuild, including uncommitted changes.
            head = subprocess.run(["git", "-C", self.flagcx_src_dir, "rev-parse", "HEAD"], capture_output=True,
                                  text=True)
            revision = "local-" + (head.stdout.strip()[:12] or Path(self.flagcx_src_dir).name)
        self.cache_lib_dir = Path(flagtree_cache.dir_path) / "flagcx" / self.backend_name / revision
        self.cache_lib_dir.mkdir(parents=True, exist_ok=True)

    def _get_runtime_path(self, lib_name):
        return {
            self.shared_lib_name:
            Path(self.flagtree_dir) / "python" / "triton" / "_C" / self.shared_lib_name, self.bitcode_name:
            Path(self.flagtree_dir) / "third_party" / self.backend_name / "backend" / "lib" / self.bitcode_name
        }.get(lib_name)

    def get_compile_cmds(self):
        if os.getenv("COMPILE_KERNEL", "1") != "1":
            raise ValueError("NVIDIA FlagCX distributed builds require COMPILE_KERNEL=1 for network contexts")
        jobs = os.getenv("MAX_JOBS") or str(os.cpu_count() or 1)
        host = ["make", "-j", jobs, "USE_NVIDIA=1", "COMPILE_KERNEL=1"]
        device = ["make", "-C", "bindings/ir/nvidia", "EMIT_LLVM_IR=1"]
        # Without an override the IR makefile chooses the architecture from CUDA.
        if arch := os.getenv("DEVICE_BITCODE_ARCH"):
            device.append(f"BITCODE_LIB_ARCH={arch}")
        return [host, device]

    def _bundle_cache_path(self, commands):
        # Fingerprint the build rules, excluding the temporary output directory.
        config = {
            key: os.getenv(key)
            for key in ("DEVICE_HOME", "CCL_HOME", "CUDA_MAJOR", "CUDA_MINOR", "NVCC", "DEVICE_COMPILER_GENCODE",
                        "BITCODE_LIB_ARCH", "BITCODE_CXX_STD", "DEVICE_API_BACKEND", "USE_SHMEM", "USE_XPUNETIO",
                        "SHMEM_HOME", "GDA_PROVIDER_HOME", "CLANG", "OPT", "LLVM_DIS", "LLVM_AS", "LLVM_LINK",
                        "USE_MPI", "MPI_HOME", "USE_UCX", "UCX_HOME", "USE_IBUC", "USE_SHCA", "USE_GLOO",
                        "HOST_CCL_HOME", "HOST_COMPILER", "USE_SHARED_P2P_ENGINE", "USE_BOOTSTRAP")
        }
        if self.backend_name == "nvidia":
            # The standalone IR makefile selects its default arch from nvcc.
            nvcc = Path(os.getenv("DEVICE_HOME") or "/usr/local/cuda") / "bin/nvcc"
            if nvcc.is_file():
                config["nvcc"] = (str(nvcc.resolve()), nvcc.stat().st_mtime_ns)
        for key, default in (("CLANG", "clang"), ("OPT", "opt"), ("HOST_COMPILER", "g++")):
            if tool := shutil.which(os.environ.get(key) or default):
                binary = Path(tool).resolve()
                config[key + "_identity"] = (str(binary), binary.stat().st_mtime_ns)
        # Parallelism does not affect compatibility.
        rules = [cmd[:1] + cmd[3:] if cmd[1:2] == ["-j"] else cmd for cmd in commands]
        key = json.dumps([self.backend_name, self.flagcx_revision, rules, config], sort_keys=True)
        return self.cache_lib_dir / ("bundle-v1-" + hashlib.sha256(key.encode()).hexdigest()[:16])

    def _complete_bundle(self, root):
        headers = root / "include"
        manifest = headers / ".flagcx_device_headers"
        if not manifest.is_file():
            return False
        names = manifest.read_text().splitlines()
        required = [root / name for name in (self.shared_lib_name, self.bitcode_name, "flagcx_wrapper.py")]
        required.extend(headers / name for name in names)
        return ("flagcx_device_enums.h" in names and "flagcx.h" in names
                and all(path.is_file() and path.stat().st_size for path in required))

    def _compile_and_cache(self):
        """Build and publish matching libraries, consumer headers and wrapper."""
        commands = self.get_compile_cmds()
        cache = self._bundle_cache_path(commands)
        reuse = self._is_cache_available() and self.flagcx_revision and not self._is_flagcx_recompile_required()
        if not reuse or not self._complete_bundle(cache):
            # A clean output directory prevents a stale build/lib or a half-built
            # cache from supplying the other half of a new host/device pair.
            with tempfile.TemporaryDirectory(dir=self.cache_lib_dir) as tmp:
                build = Path(tmp).resolve()
                for cmd in commands:
                    subprocess.run([*cmd, f"BUILDDIR={build}"], cwd=self.flagcx_src_dir, check=True)
                bundle = build / "bundle"
                bundle.mkdir()
                for name in (self.shared_lib_name, self.bitcode_name):
                    shutil.copy2(build / "lib" / name, bundle / name)
                (build / "include").rename(bundle / "include")
                shutil.copy2(self._source_wrapper(), bundle / "flagcx_wrapper.py")
                if not self._complete_bundle(bundle):
                    raise FileNotFoundError(f"Incomplete FlagCX {self.backend_name} build in {build}")
                if cache.exists():
                    cache.rename(build / "previous")
                bundle.rename(cache)

        for name in (self.shared_lib_name, self.bitcode_name):
            dst = self._get_runtime_path(name)
            dst.parent.mkdir(parents=True, exist_ok=True)
            shutil.copy2(cache / name, dst)
        return cache

    def _build_from_source(self):
        cache = self._compile_and_cache()
        if cache is None:
            # Backends with their own staging rules resolve their own headers.
            self._copy_required_files()
        else:
            self._copy_required_files({"wrapper": cache / "flagcx_wrapper.py", "include": cache / "include"})

    def _source_paths(self, wrapper, include):
        # Only a source build may supplement the exported headers from its checkout.
        return {
            "wrapper": wrapper,
            "include": include,
            "enum_header": Path(self.flagcx_src_dir) / "flagcx/adaptor/include/device_api/flagcx_device_enums.h",
        }

    def _source_wrapper(self):
        source = Path(self.flagcx_src_dir)
        for path in (source / "src/flagcx/api.py", source / "plugin/interservice/flagcx_wrapper.py"):
            if path.is_file():
                return path
        raise FileNotFoundError(f"FlagCX Python wrapper not found in {source}")

    def _get_required_src_files_paths(self):
        whl_path = self._get_flagcx_wheel_path()
        if whl_path is None:
            source = Path(self.flagcx_src_dir)
            wrapper = self._source_wrapper()
            headers = source / "build" / "include"
            if not (headers / "flagcx_device_enums.h").is_file():
                headers = source / "flagcx" / "include"
            return self._source_paths(wrapper, headers)
        include = whl_path / "include"
        if not include.is_dir():
            include = whl_path / "lib" / "include"
        return {"wrapper": whl_path / "api.py", "include": include}

    def _get_required_dst_files_paths(self):
        return {
            "wrapper":
            (Path(self.flagtree_dir) / "python" / "triton" / "experimental" / "tle" / "language" / "flagcx_wrapper.py",
             Path(self.flagtree_dir) / "third_party" / self.backend_name / "backend" / "flagcx_wrapper.py"), "include":
            (Path(self.flagtree_dir) / "python" / "triton" / "experimental" / "tle" / "language" / "include", )
        }

    def _copy_required_files(self, src_paths=None):
        src_paths = src_paths or self._get_required_src_files_paths()
        dst_paths = self._get_required_dst_files_paths()
        wrapper_src = src_paths["wrapper"]
        include_src = src_paths["include"]
        fallback = src_paths.get("enum_header")
        if fallback and not (include_src / fallback.name).is_file() and not fallback.is_file():
            raise FileNotFoundError(f"Missing FlagCX enum header in {include_src} and {fallback} "
                                    f"for {dst_paths['include']}")
        for wrapper_dst in dst_paths["wrapper"]:
            wrapper_dst.parent.mkdir(parents=True, exist_ok=True)
            shutil.copy(wrapper_src, wrapper_dst)
            printinfo(f"flagcx_wrapper.py copied from {wrapper_src} to {wrapper_dst}")
        for include_dst in dst_paths["include"]:
            if include_dst.exists():
                shutil.rmtree(include_dst)
            shutil.copytree(include_src, include_dst)
            if fallback and not (include_dst / fallback.name).is_file():
                shutil.copy2(fallback, include_dst)
            printinfo(f"FlagCX headers copied from {include_src} to {include_dst}")

    def run(self):
        whl = self._get_flagcx_wheel_path()
        if whl is not None:
            printinfo("FlagCX is already installed, skipping compilation...")
        elif DIST_DEV_MODE or os.environ.get("FLAGCX_SRC_DIR"):
            return self._build_from_source()
        self._copy_required_files()


def handle_flagcx(*args, **kwargs):
    global registrar
    registrar = FlagCXRegistrar(kwargs)
    if not registrar.is_available():
        printinfo("FlagCX is not available, skipping compilation...")
    try:
        registrar.run()
    except Exception as error:
        if os.environ.get("FLAGCX_SRC_DIR") or (registrar.backend_name == "nvidia" and DIST_DEV_MODE):
            raise
        print(
            f"[TLE-DIST-WARNING] Failed to prepare FlagCX ({error}). "
            "Missing FlagCX runtime files can leave flagcx_rt_conf.is_available=False "
            "and disable TLE distributed features.",
            file=sys.stderr,
            flush=True,
        )
        printinfo("IF you are using AMD backend, please set the FLAGTREE_BACKEND=amd")


if __name__ == "__main__":
    # scripts/build-flagcx-project.sh also uses the source registrar, without
    # loading setup.py or probing for a preinstalled wheel.
    from types import SimpleNamespace

    root, source, revision, cache = sys.argv[1:]
    FlagCXRegistrar({
        "configs": SimpleNamespace(flagtree_backend="nvidia", flagtree_root_dir=root),
        "backend": SimpleNamespace(dst_path=source, commit_id=revision or None),
        "cache": SimpleNamespace(dir_path=cache),
    })._build_from_source()
