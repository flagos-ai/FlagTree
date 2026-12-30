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

import os
from pathlib import Path
import shutil
import subprocess

from python.setup_tools.utils.default import FlagCXRegistrar, printinfo


def _llvm_tools(home):
    """The MACA LLVM tools. Only MACA's own can read and write an mxc module, and the
    consumer links the result with MACA's llvm-link, so the versions have to match."""
    maca = Path(home) / "mxgpu_llvm" / "bin"
    tools = {
        name: Path(os.environ.get(name.upper().replace("-", "_"), maca / name))
        for name in ("llvm-as", "llvm-dis", "llvm-link")
    }
    missing = [name for name, path in tools.items() if not path.is_file()]
    if missing:
        raise RuntimeError(f"FlagCX MetaX device bitcode needs {', '.join(missing)} from {maca}.")
    return tools


def _opt_shim(tools, build_dir):
    """Stand in for the opt that no MACA release ships.

    internalize is honored through llvm-link, which takes the same public-api list;
    every other pass FlagCX asks for is size-only. Both call shapes the FlagCX
    makefile uses end up here: the internalize pipeline, and check_ir's verify,
    which disassembles so the module verifier runs.
    """
    build_dir.mkdir(parents=True, exist_ok=True)
    shim = build_dir / "opt"
    shim.write_text(f"""#!/usr/bin/env bash
set -euo pipefail
input="" output="" api="" passes="" want_output=1 expect_output=0
for arg in "$@"; do
  if [ "$expect_output" = 1 ]; then output="$arg"; expect_output=0; continue; fi
  case "$arg" in
    --passes=*) passes="${{arg#*=}}" ;;
    -internalize-public-api-file=*) api="${{arg#*=}}" ;;
    -disable-output) want_output=0 ;;
    -o) expect_output=1 ;;
    -*) ;;
    *) input="$arg" ;;
  esac
done
[ -n "$input" ] || {{ echo "opt: no input module" >&2; exit 1; }}
work=$(mktemp -d)
trap 'rm -rf "$work"' EXIT
if [ "${{passes#*internalize}}" != "$passes" ]; then
  args=(--internalize)
  [ -z "$api" ] || args+=("--internalize-public-api-file=$api")
  "{tools['llvm-link']}" "${{args[@]}}" "$input" -o "$work/out.bc"
else
  cp "$input" "$work/out.bc"
fi
if [ "$want_output" = 1 ] && [ -n "$output" ]; then
  cp "$work/out.bc" "$output"
else
  "{tools['llvm-dis']}" "$work/out.bc" -o /dev/null
fi
""")
    shim.chmod(0o755)
    return shim


class MetaxFlagCXRegistrar(FlagCXRegistrar):
    """MetaX FlagCX build using the shared runtime layout and the MACA bitcode target."""

    def _set_path(self, external):
        self.backend_name = external["configs"].flagtree_backend or "metax"
        self.flagcx_src_dir = external["backend"].dst_path
        self.flagtree_dir = external["configs"].flagtree_root_dir
        self.src_lib_dir = Path(self.flagcx_src_dir) / "build/lib"

    def get_compile_cmds(self):
        source = Path(self.flagcx_src_dir)
        if os.environ.get("COMPILE_KERNEL", "1") != "1":
            raise RuntimeError("MetaX FlagCX device bitcode requires COMPILE_KERNEL=1.")
        makefile = source / "bindings/ir/metax/Makefile"
        if not makefile.is_file():
            raise RuntimeError(f"{source} lacks the MetaX bitcode build. Use the pinned FlagCX revision, "
                               "or set FLAGCX_SOURCE_DIR to a compatible checkout.")
        sdk = os.environ.get("MACA_PATH") or os.environ.get("DEVICE_HOME") or "/opt/maca"
        # MACA names the device target xcoreNNNN; FlagCX defaults to xcore1000.
        self.arch = os.environ.get("METAX_ARCH") or os.environ.get("DEVICE_BITCODE_ARCH") or "xcore1000"
        llvm_tools = _llvm_tools(sdk)
        build_dir = source / "build/metax" / self.arch
        self.src_lib_dir = build_dir / "lib"
        opt = _opt_shim(llvm_tools, build_dir)
        cmd = [
            "make",
            "-j",
            os.environ.get("MAX_JOBS", "8"),
            "USE_METAX=1",
            "COMPILE_KERNEL=1",
            f"DEVICE_HOME={sdk}",
            f"CCL_HOME={os.environ.get('CCL_HOME') or sdk}",
            f"DEVICE_BITCODE_ARCH={self.arch}",
            f"BUILDDIR={build_dir}",
            f"OPT={opt}",
            f"LLVM_AS={llvm_tools['llvm-as']}",
            f"LLVM_DIS={llvm_tools['llvm-dis']}",
        ]
        for key in ("HOST_COMPILER", "USE_UCX", "UCX_HOME", "USE_IBUC", "USE_MPI", "MPI_HOME"):
            if os.environ.get(key):
                cmd.append(f"{key}={os.environ[key]}")
        cmd.append("device_bitcode")
        # Both artifacts come out of the same build; the hook runs this target once.
        return {self.shared_lib_name: cmd, self.bitcode_name: cmd}

    def _compile_and_cache(self):
        cmds = self.get_compile_cmds()
        for cmd in dict.fromkeys(tuple(cmd) for cmd in cmds.values()):
            printinfo(f"Compiling MetaX FlagCX in {self.flagcx_src_dir}")
            subprocess.run(list(cmd), cwd=self.flagcx_src_dir, check=True)
        for name in cmds:
            source = self.src_lib_dir / name
            if not source.is_file():
                raise FileNotFoundError(f"Expected FlagCX build artifact not found: {source}")
        for name in cmds:
            destination = self._get_runtime_path(name)
            destination.parent.mkdir(parents=True, exist_ok=True)
            shutil.copy2(self.src_lib_dir / name, destination)

    def _get_required_src_files_paths(self):
        whl_path = self._get_flagcx_wheel_path()
        if whl_path is None:
            source = Path(self.flagcx_src_dir)
            wrapper = source / "src/flagcx/api.py"
            include = self.src_lib_dir.parent / "include"
            if not include.is_dir():
                include = source / "flagcx/include"
            return {"wrapper": wrapper, "include": include}
        include = whl_path / "include"
        if not include.is_dir():
            include = whl_path / "lib" / "include"
        return {"wrapper": whl_path / "api.py", "include": include}


def handle_flagcx(*args, **kwargs):
    MetaxFlagCXRegistrar(kwargs).run()


def get_package_data(backends):
    return {
        "triton._C": ["libflagcx.so"],
        "triton.backends.metax": ["lib/libflagcx_device.bc"],
        "triton.experimental.tle.language": ["include/*.h"],
    }


def register_cache(cache, flagtree_backend, check_env, set_llvm_env):
    is_metax = "metax" == flagtree_backend
    cache.store(
        file="metax-llvm19",
        condition=is_metax,
        url="https://baai-cp-web.ks3-cn-beijing.ksyuncs.com/trans/metax-llvm19-3.8.0.6-x86_64_v0.6.0.tar.gz",
        pre_hook=lambda: check_env("LLVM_SYSPATH"),
        post_hook=set_llvm_env,
    )
    cache.store(
        file="metaxTritonPlugin.so", condition=is_metax and not os.environ.get("FLAGTREE_PLUGIN"),
        url="https://baai-cp-web.ks3-cn-beijing.ksyuncs.com/trans/metaxTritonPlugin-cpython3.12-x86_64_v0.6.2.tar.gz",
        copy_dst_path=f"third_party/{flagtree_backend}", md5_digest="de37eb01")


def prepare_plugin_mode(backend=None, cache=None):
    """Drop the prebuilt plugin copies a non-plugin build leaves behind, which would
    otherwise be packaged instead of the one FLAGTREE_PLUGIN builds from this tree."""
    if backend != "metax":
        return
    plugin_so = "metaxTritonPlugin.so"
    repo_root = Path(__file__).resolve().parents[3]
    candidates = [repo_root / "python" / "triton" / "_C" / plugin_so]
    candidates += list(repo_root.glob(f"build/lib*/triton/_C/{plugin_so}"))
    for path in candidates:
        if path.exists():
            path.unlink()
            print(f"[metax] removed stale {path.relative_to(repo_root)} "
                  "(plugin is built from source)")


def install_extension(*args, **kargs):
    return
