# Copyright 2025-     FlagOS Contributors
# SPDX-License-Identifier: MIT
"""Source-tree packaging regressions; no compiler or SDK build is required."""

import importlib.util
import shutil
import zipfile
from pathlib import Path

from setuptools import Distribution
from setuptools.command.build_py import build_py


def test_wheel_packages_flir_license_and_excludes_diagnostic_plugins(tmp_path, monkeypatch):
    root = Path(__file__).resolve().parents[4]
    hook_path = tmp_path / "python/setup_tools/utils/evas.py"
    hook_path.parent.mkdir(parents=True)
    shutil.copy2(root / "python/setup_tools/utils/evas.py", hook_path)
    flir_license = tmp_path / "third_party/flir/LICENSE"
    flir_license.parent.mkdir(parents=True)
    flir_license.write_bytes(b"Synthetic FLIR license for testing wheel staging.\n")
    spec = importlib.util.spec_from_file_location("evas_packaging", hook_path)
    hook = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(hook)
    source = tmp_path / "python/triton"
    plugins = ("libGPUInstrumentationTestLib.so", "libPrintLoadStoreMemSpaces.so")
    files = {
        "__init__.py": b"",
        "backends/__init__.py": b"",
        "_C/__init__.py": b"",
        "_C/libtriton.so": b"native compiler payload",
        "spec/unused.dat": b"excluded by common packaging rules",
        **{f"instrumentation/{name}": b"source plugin payload"
           for name in plugins},
    }
    for name, contents in files.items():
        target = source / name
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_bytes(contents)
    backend = tmp_path / "third_party/evas/backend"
    backend.mkdir(parents=True)
    (backend / "__init__.py").write_text("")
    for name in ("LICENSE", "MANIFEST.in"):
        shutil.copy2(root / name, tmp_path / name)
    (tmp_path / "setup.py").write_text("# Isolated test of the repository's wheel packaging inputs.\n")

    class EvasBuildPy(build_py):

        def run(self):
            staged = Path(self.build_lib) / "triton/instrumentation"
            staged.mkdir(parents=True, exist_ok=True)
            for name in plugins:
                (staged / name).write_bytes(b"CMake plugin output")
            # Exercise a cached manifest as well as CMake's direct outputs.
            _ = self.data_files
            hook.overlay_runtime_so(cache=None, build_py_command=self)
            super().run()

    monkeypatch.chdir(tmp_path)
    distribution = Distribution({
        "name": "flagtree-evas-packaging-test",
        "version": "0",
        "packages": ["triton", "triton._C", "triton.backends", "triton.backends.evas"],
        "package_dir": {"": "python", "triton.backends.evas": "third_party/evas/backend"},
        "include_package_data": True,
        "exclude_package_data": {"triton": ["spec/*"]},
        "license_files": ["LICENSE"],
        "cmdclass": {"build_py": EvasBuildPy},
    })
    distribution.script_name = "setup.py"
    # Run egg_info before bdist_wheel (like pip wheel on a clean checkout) to
    # prove triton/FLAGTREE_BACKEND lands in the wheel even when absent earlier.
    distribution.run_command("egg_info")
    distribution.run_command("bdist_wheel")
    with zipfile.ZipFile(next((tmp_path / "dist").glob("*.whl"))) as wheel:
        names = wheel.namelist()
        assert not any(name.startswith(("triton/instrumentation/", "triton/spec/")) for name in names)
        assert wheel.read("triton/FLAGTREE_BACKEND") == b"evas"
        assert wheel.read("triton/_C/libtriton.so") == files["_C/libtriton.so"]
        assert wheel.read("triton/backends/evas/LICENSE.FLIR") == flir_license.read_bytes()
        record = next(name for name in names if name.endswith(".dist-info/RECORD"))
        assert "triton/instrumentation/" not in wheel.read(record).decode()
    assert all((source / "instrumentation" / name).read_bytes() == b"source plugin payload" for name in plugins)


def test_evas_register_cache_allows_python_310_to_314_and_rejects_outside(monkeypatch):
    root = Path(__file__).resolve().parents[4]
    spec = importlib.util.spec_from_file_location("evas_packaging_reg", root / "python/setup_tools/utils/evas.py")
    hook = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(hook)
    for version in ((3, 10, 12), (3, 12, 15), (3, 14, 0)):
        monkeypatch.setattr(hook.sys, "version_info", version)
        hook.register_cache(None, "evas", None, None)
    for bad in ((3, 9, 18), (3, 15, 0)):
        monkeypatch.setattr(hook.sys, "version_info", bad)
        try:
            hook.register_cache(None, "evas", None, None)
        except RuntimeError as error:
            assert "Python 3.10-3.14" in str(error)
        else:
            raise AssertionError(f"Expected unsupported Python {bad} to fail")


def test_evas_init_backends_excludes_nvidia_and_amd(tmp_path, monkeypatch):
    import sys
    root = Path(__file__).resolve().parents[4]
    monkeypatch.setenv("FLAGTREE_BACKEND", "evas")
    monkeypatch.setenv("TRITON_OFFLINE_BUILD", "ON")
    monkeypatch.setenv("FLAGTREE_CACHE_DIR", str(tmp_path / "cache"))
    monkeypatch.syspath_prepend(str(root))
    for name in [m for m in sys.modules if m == "python" or m.startswith("python.")]:
        monkeypatch.delitem(sys.modules, name)
    from python.setup_tools import setup_helper

    class DummyInstaller:

        @staticmethod
        def copy(names):
            return list(names)

        @staticmethod
        def copy_externals():
            return []

    assert setup_helper.init_backends(DummyInstaller) == ["evas"]


def test_wheel_excludes_vendor_spec_packages_registered_by_setup_helper(tmp_path, monkeypatch):
    root = Path(__file__).resolve().parents[4]
    hook_path = tmp_path / "python/setup_tools/utils/evas.py"
    hook_path.parent.mkdir(parents=True)
    shutil.copy2(root / "python/setup_tools/utils/evas.py", hook_path)
    flir_license = tmp_path / "third_party/flir/LICENSE"
    flir_license.parent.mkdir(parents=True)
    flir_license.write_bytes(b"Synthetic FLIR license.\n")
    spec = importlib.util.spec_from_file_location("evas_packaging_spec", hook_path)
    hook = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(hook)

    # Mirror the repository's python/triton/spec/<vendor> -> third_party/<vendor>/spec/
    # layout and SpecPackageHelper.get_spec_packages() registration.
    source = tmp_path / "python/triton"
    for rel, contents in {
            "__init__.py": b"",
            "backends/__init__.py": b"",
            "_C/__init__.py": b"",
            "_C/libtriton.so": b"native compiler payload",
    }.items():
        target = source / rel
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_bytes(contents)

    ascend_spec = tmp_path / "third_party/ascend/spec"
    for rel, contents in {
            "triton/__init__.py": b"# ascend spec\n",
            "triton/compiler/compiler.py": b"# ascend compiler\n",
    }.items():
        target = ascend_spec / rel
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_bytes(contents)
    (source / "spec").mkdir(parents=True, exist_ok=True)
    (source / "spec/ascend").symlink_to("../../../third_party/ascend/spec")

    backend = tmp_path / "third_party/evas/backend"
    backend.mkdir(parents=True)
    (backend / "__init__.py").write_text("")
    for name in ("LICENSE", "MANIFEST.in"):
        shutil.copy2(root / name, tmp_path / name)
    (tmp_path / "setup.py").write_text("# Isolated test of vendor spec exclusion.\n")

    spec_package_dirs = {
        "triton.spec": "python/triton/spec",
        "triton.spec.ascend": "python/triton/spec/ascend",
        "triton.spec.ascend.triton": "python/triton/spec/ascend/triton",
        "triton.spec.ascend.triton.compiler": "python/triton/spec/ascend/triton/compiler",
    }

    class EvasBuildPy(build_py):

        def run(self):
            stale_spec = Path(self.build_lib) / "triton/spec/ascend"
            stale_spec.mkdir(parents=True, exist_ok=True)
            (stale_spec / "stale.py").write_text("# stale incremental build output\n")
            _ = self.data_files
            hook.overlay_runtime_so(cache=None, build_py_command=self)
            # Mirror setup_helper.refresh_generated_backend_packages() syncing from distribution.packages.
            self.packages = list(self.distribution.packages)
            super().run()

    monkeypatch.chdir(tmp_path)
    distribution = Distribution({
        "name":
        "flagtree-evas-spec-exclusion-test",
        "version":
        "0",
        "packages": [
            "triton",
            "triton._C",
            "triton.backends",
            "triton.backends.evas",
            *spec_package_dirs.keys(),
        ],
        "package_dir": {
            "": "python",
            "triton.backends.evas": "third_party/evas/backend",
            **spec_package_dirs,
        },
        "include_package_data":
        True,
        "exclude_package_data": {"triton": ["spec/*"]},
        "license_files": ["LICENSE"],
        "cmdclass": {"build_py": EvasBuildPy},
    })
    distribution.script_name = "setup.py"
    distribution.run_command("egg_info")
    distribution.run_command("bdist_wheel")

    with zipfile.ZipFile(next((tmp_path / "dist").glob("*.whl"))) as wheel:
        names = wheel.namelist()
        assert not any(name.startswith("triton/spec/")
                       for name in names), [n for n in names if n.startswith("triton/spec/")]
        assert wheel.read("triton/FLAGTREE_BACKEND") == b"evas"
        assert wheel.read("triton/backends/evas/LICENSE.FLIR") == flir_license.read_bytes()
        record = next(name for name in names if name.endswith(".dist-info/RECORD"))
        assert "triton/spec/" not in wheel.read(record).decode()
    assert (ascend_spec / "triton/compiler/compiler.py").read_bytes() == b"# ascend compiler\n"
