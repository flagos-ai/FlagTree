"""Exercise FlagCX source builds and packaging without a vendor SDK."""
import os
from pathlib import Path
import re
import runpy
import subprocess
import sys
from types import SimpleNamespace

import pytest

ROOT = Path(__file__).resolve().parents[4]
UTILS = ROOT / "python/setup_tools/utils"
REVISION = (ROOT / "cmake/flagcx-hash.txt").read_text().strip()


@pytest.fixture
def build(tmp_path, monkeypatch):
    for key in ("FLAGCX_SRC_DIR", "FLAGCX_RECOMPILE", "DIST_RECOMPILE", "DIST_CACHE", "FLAGCX_CACHE",
                "FLAGCX_BITCODE_ARCH", "DEVICE_BITCODE_ARCH", "BITCODE_LIB_ARCH", "COMPILE_KERNEL",
                "FLAGCX_XPU_LLVM_LINK", "FLAGCX_XPU_CLANG"):
        monkeypatch.delenv(key, raising=False)
    monkeypatch.setenv("DIST_DEV", "1")
    # Import individual setup modules without invoking setup.py or initializing a GPU.
    default = SimpleNamespace(**runpy.run_path(str(UTILS / "default.py")))
    monkeypatch.setitem(sys.modules, "python.setup_tools.utils.default", default)
    monkeypatch.setattr(default.FlagCXRegistrar, "_get_flagcx_wheel_path", lambda self: None)
    source = tmp_path / "checkout"
    (source / "src/flagcx").mkdir(parents=True)
    (source / "src/flagcx/api.py").write_text("source")
    (source / "Makefile").touch()
    log = tmp_path / "commands"
    monkeypatch.setenv("BUILD_LOG", str(log))
    monkeypatch.setenv("PATH", str(tmp_path) + os.pathsep + os.environ["PATH"])
    make = tmp_path / "make"
    make.write_text("""#!/bin/sh
set -eu
echo "$*" >> "$BUILD_LOG"
for arg in "$@"; do
    case "$arg" in BUILDDIR=*) root=${arg#*=};; esac
done
mkdir -p "$root/lib" "$root/include"
case "$*" in
    *USE_NVIDIA=1*) echo host > "$root/lib/libflagcx.so"; exit 0;;
    *USE_ENFLAME=1*) echo host > "$root/lib/libflagcx.so";;
esac
if [ -n "${FAIL_IR:-}" ]; then exit 1; fi
echo device > "$root/lib/libflagcx_device.bc"
echo flagcx.h > "$root/include/.flagcx_device_headers"
echo flagcx_device_enums.h >> "$root/include/.flagcx_device_headers"
echo public > "$root/include/flagcx.h"
echo enums > "$root/include/flagcx_device_enums.h"
""")
    make.chmod(0o755)

    def registrar(backend, cls):
        module = default if backend == "nvidia" else SimpleNamespace(**runpy.run_path(str(UTILS / f"{backend}.py")))
        return getattr(module, cls)({
            "backend":
            SimpleNamespace(dst_path=source, commit_id=REVISION),
            "cache":
            SimpleNamespace(dir_path=tmp_path / "cache"),
            "configs":
            SimpleNamespace(flagtree_backend=backend, flagtree_root_dir=tmp_path / "tree"),
        })

    return SimpleNamespace(source=source, log=log, registrar=registrar)


def test_flagcx_source_revision(monkeypatch):
    assert re.fullmatch(r"[0-9a-f]{40}", REVISION)
    # Load the real registration without running setup_helper's downloads.
    monkeypatch.setenv("FLAGTREE_BACKEND", "nvidia")
    subprocess.run([
        sys.executable, "-B", "-c", """
import sys
from pathlib import Path
sys.path.insert(0, "python/setup_tools")
from utils import flagtree_submodules
module = flagtree_submodules["flagcx"]
assert module.commit_id == sys.argv[1]
assert Path(module.dst_path).name == "flagcx-nvidia-" + sys.argv[1][:12]
""", REVISION
    ], cwd=ROOT, check=True)


def test_xpu_host_and_bitcode_use_shmem(build, tmp_path, monkeypatch):
    (build.source / "makefiles").mkdir()
    (build.source / "makefiles/kunlunxin.mk").touch()
    (build.source / "bindings/ir/kunlunxin").mkdir(parents=True)
    for name in ("clang", "opt", "llvm-as", "llvm-link"):
        tool = tmp_path / name
        tool.write_text("#!/bin/sh\necho 'clang version 19.1'\n")
        tool.chmod(0o755)
    monkeypatch.setenv("FLAGCX_XPU_CLANG", str(tmp_path / "clang"))
    registrar = build.registrar("xpu", "XPUFlagCXRegistrar")
    cmds = registrar.get_compile_cmds(tmp_path / "build", tmp_path, tmp_path)
    assert len(cmds) == 2
    for cmd in cmds.values():
        assert "DEVICE_API_BACKEND=shmem" in cmd and "USE_SHMEM=1" not in cmd
    assert "COMPILE_KERNEL=0" in cmds[registrar.shared_lib_name]


def test_enflame_joint_build(build, monkeypatch):
    (build.source / "bindings/ir/enflame").mkdir(parents=True)
    registrar = build.registrar("enflame", "EnflameFlagCXRegistrar")
    registrar.run()
    registrar.run()
    cmd, = build.log.read_text().splitlines()
    assert "DEVICE_API_BACKEND=ccl" in cmd and "DEVICE_BITCODE_ARCH=gcu400" in cmd and "device_bitcode" in cmd
    monkeypatch.setenv("FLAGCX_RECOMPILE", "ON")
    registrar.run()
    assert len(build.log.read_text().splitlines()) == 2
    assert registrar._get_runtime_path(registrar.shared_lib_name).read_text().strip() == "host"
    assert registrar._get_runtime_path(registrar.bitcode_name).read_text().strip() == "device"
    monkeypatch.delenv("FLAGCX_RECOMPILE")
    cache = registrar._bundle_cache_path(registrar.get_compile_cmds())
    (cache / registrar.bitcode_name).unlink()
    monkeypatch.setenv("FAIL_IR", "1")
    with pytest.raises(subprocess.CalledProcessError):
        registrar.run()
    assert not registrar._complete_bundle(cache)
    monkeypatch.delenv("FAIL_IR")
    registrar.run()
    assert registrar._complete_bundle(cache)
    assert len(build.log.read_text().splitlines()) == 4


def test_enflame_wheel(build, tmp_path, monkeypatch):
    wheel = tmp_path / "wheel"
    registrar = build.registrar("enflame", "EnflameFlagCXRegistrar")
    for file in ("include/flagcx.h", "api.py", "lib/libflagcx.so", "lib/libflagcx_device.bc"):
        path = wheel / file
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text("wheel")
    monkeypatch.setattr(registrar, "_get_flagcx_wheel_path", lambda: wheel)
    registrar.run()
    assert not build.log.exists()
    for name in (registrar.shared_lib_name, registrar.bitcode_name):
        assert registrar._get_runtime_path(name).read_text() == "wheel"


def test_nvidia_build_cache_and_retry(build, monkeypatch):
    registrar = build.registrar("nvidia", "FlagCXRegistrar")
    # Neither the old per-file cache nor an unverified source build is reusable.
    registrar.src_lib_dir.mkdir(parents=True)
    for path in (registrar.src_lib_dir, registrar.cache_lib_dir):
        for name in (registrar.shared_lib_name, registrar.bitcode_name):
            (path / name).write_text("old")
    registrar.run()
    monkeypatch.setenv("MAX_JOBS", "3")
    registrar.run()
    host, device = build.log.read_text().splitlines()
    assert "USE_NVIDIA=1 COMPILE_KERNEL=1" in host
    assert "bindings/ir/nvidia" in device and "BITCODE_LIB_ARCH=" not in device
    assert registrar._get_runtime_path(registrar.shared_lib_name).read_text().strip() == "host"
    assert registrar._get_runtime_path(registrar.bitcode_name).read_text().strip() == "device"

    cache = registrar._bundle_cache_path(registrar.get_compile_cmds())
    (cache / "include/flagcx.h").unlink()
    registrar.run()
    assert len(build.log.read_text().splitlines()) == 4
    (cache / registrar.shared_lib_name).unlink()
    monkeypatch.setenv("FAIL_IR", "1")
    with pytest.raises(subprocess.CalledProcessError):
        registrar.run()
    assert not registrar._complete_bundle(cache)
    monkeypatch.delenv("FAIL_IR")
    registrar.run()
    assert registrar._complete_bundle(cache)
    assert len(build.log.read_text().splitlines()) == 8

    monkeypatch.setenv("DEVICE_BITCODE_ARCH", "sm_80")
    registrar.run()
    assert "BITCODE_LIB_ARCH=sm_80" in build.log.read_text().splitlines()[-1]
    monkeypatch.setenv("COMPILE_KERNEL", "0")
    with pytest.raises(ValueError, match="COMPILE_KERNEL=1"):
        registrar.run()


@pytest.mark.parametrize("key", ["USE_UCX", "USE_MPI", "USE_IBUC", "USE_SHCA", "UCX_HOME", "MPI_HOME"])
def test_network_build_options_invalidate_cache(build, monkeypatch, key):
    registrar = build.registrar("nvidia", "FlagCXRegistrar")
    monkeypatch.setenv(key, "0")
    commands = registrar.get_compile_cmds()
    old = registrar._bundle_cache_path(commands)
    monkeypatch.setenv(key, "1")
    assert old != registrar._bundle_cache_path(commands)


def test_nvidia_build_script(build, tmp_path, monkeypatch):
    # Shell startup scripts can override the fixture's PATH and invoke the real make.
    monkeypatch.delenv("BASH_ENV", raising=False)
    root = tmp_path / "project"
    for name in ("scripts/build-flagcx-project.sh", "cmake/flagcx-hash.txt", "python/setup_tools/utils/default.py"):
        (root / name).parent.mkdir(parents=True, exist_ok=True)
        (root / name).write_bytes((ROOT / name).read_bytes())
    monkeypatch.setenv("FLAGCX_SRC_DIR", str(build.source))
    monkeypatch.setenv("FLAGTREE_CACHE_DIR", str(tmp_path / "cache"))
    monkeypatch.setenv("PYTHON", sys.executable)
    for _ in range(2):
        subprocess.run(["bash", root / "scripts/build-flagcx-project.sh"], check=True)
    # A local checkout may have changed at the same revision.
    commands = build.log.read_text().splitlines()
    assert len(commands) == 4
    assert all("COMPILE_KERNEL=1" in cmd for cmd in commands[::2])
    assert all("bindings/ir/nvidia" in cmd for cmd in commands[1::2])
    assert (root / "python/triton/_C/libflagcx.so").is_file()
    assert (root / "third_party/nvidia/backend/lib/libflagcx_device.bc").is_file()
    assert (root / "python/triton/experimental/tle/language/include/flagcx_device_enums.h").is_file()

    # A pinned checkout built by the Python entry point is reusable by Bash.
    monkeypatch.delenv("FLAGCX_SRC_DIR")
    registrar = build.registrar("nvidia", "FlagCXRegistrar")
    registrar.run()
    git = tmp_path / "git"
    git.write_text('#!/bin/sh\ntest "$3" = rev-parse && cat "$2/HEAD"\n')
    git.chmod(0o755)

    def run_pinned(revision):
        checkout = root / "third_party/tle/third_party" / f"flagcx-nvidia-{revision[:12]}"
        checkout.mkdir(parents=True)
        (checkout / "HEAD").write_text(revision)
        (checkout / "src/flagcx").mkdir(parents=True)
        (checkout / "src/flagcx/api.py").write_text(revision)
        subprocess.run(["bash", root / "scripts/build-flagcx-project.sh"], check=True)

    run_pinned(REVISION)
    assert len(build.log.read_text().splitlines()) == 6
    # A revision change must build a new pair of libraries and stage its wrapper.
    updated = ("0" if REVISION[0] != "0" else "1") + REVISION[1:]
    (root / "cmake/flagcx-hash.txt").write_text(updated + "\n")
    run_pinned(updated)
    assert len(build.log.read_text().splitlines()) == 8
    assert (root / "third_party/nvidia/backend/flagcx_wrapper.py").read_text() == updated
