import ast
import importlib.util
import shutil
import subprocess
import sys
import sysconfig
import types
from pathlib import Path

import pytest

_BACKEND_DIR = Path(__file__).resolve().parents[4] / "backend"

_MOCK_XPU_RUNTIME_H = """\
#pragma once
#include <stddef.h>
#include <stdint.h>
#define XPU_SUCCESS 0
#define XPUERR_INVALID_PARAM 1
typedef int XPUDeviceAttr;
#define XPUATTR_NUM_CLUSTER 0
#define XPUATTR_MODEL 1
#define XPU_HOST_TO_DEVICE 1
#define XPU_DEVICE_TO_HOST 2
#define XPU_DEVICE_TO_DEVICE 3
typedef void *XPUFunc;
extern "C" {
inline int xpu_malloc(void **, size_t) { return 0; }
inline int xpu_free(void *) { return 0; }
inline int xpu_memcpy(void *, const void *, size_t, int) { return 0; }
inline int xpu_launch_config(int, int, void *) { return 0; }
inline int xpu_launch_argument_set(const void *, size_t, size_t) { return 0; }
inline int xpu_launch_async(void *) { return 0; }
inline int xpu_device_get_attr(uint64_t *v, XPUDeviceAttr, int) {
  *v = 300;
  return 0;
}
}
"""


def _load_make_launcher():
    driver_py = _BACKEND_DIR / "driver.py"
    tree = ast.parse(driver_py.read_text(encoding="utf-8"))
    ns = {}
    wanted = {
        "get_xpu_spec",
        "ty_to_cpp",
        "_LAUNCHER_XRE_PREAMBLE",
        "make_launcher",
    }
    for node in tree.body:
        if isinstance(node, ast.FunctionDef) and node.name in wanted:
            code = compile(ast.Module(body=[node], type_ignores=[]), str(driver_py), "exec")
            exec(code, ns)
        elif isinstance(node, ast.Assign):
            for target in node.targets:
                if isinstance(target, ast.Name) and target.id in wanted:
                    code = compile(ast.Module(body=[node], type_ignores=[]), str(driver_py), "exec")
                    exec(code, ns)
    return ns["make_launcher"]


def _build_mock_launcher(tmp_path, kernel_name="test_kernel"):
    cxx = shutil.which("g++") or shutil.which("clang++") or shutil.which("c++")
    scheme = sysconfig.get_default_scheme()
    if scheme == "posix_local":
        scheme = "posix_prefix"
    py_inc = sysconfig.get_paths(scheme=scheme).get("include")
    if not cxx or not py_inc or not (Path(py_inc) / "Python.h").exists():
        pytest.skip("C++ compiler or Python.h headers unavailable")

    mock_xpu = tmp_path / "xpu"
    mock_xpu.mkdir()
    (mock_xpu / "runtime.h").write_text(_MOCK_XPU_RUNTIME_H, encoding="utf-8")

    make_launcher = _load_make_launcher()
    metadata = types.SimpleNamespace(
        xpu_arch=3,
        is_sdnn=False,
        ewtable="",
        tensor_args={0},
        name=kernel_name,
        flagcx_implicit_args=False,
    )
    src = make_launcher({0: "*fp32"}, metadata)
    stub = """\
static int g_launch_calls = 0;
int xpuLaunchKernel(const char *, void *, int gridX, int, int, int, int,
                    void *, void **, void **, void **) {
  ++g_launch_calls;
  return (gridX == 999) ? -1 : 0;
}
static PyObject *get_launch_calls(PyObject *, PyObject *) {
  return PyLong_FromLong(g_launch_calls);
}
"""
    anchor = "static void _launch("
    idx = src.index(anchor)
    src = src[:idx] + stub + src[idx:]
    src = src.replace(
        '{NULL, NULL, 0, NULL} // sentinel',
        '{"get_launch_calls", get_launch_calls, METH_NOARGS, ""},\n'
        '  {NULL, NULL, 0, NULL} // sentinel',
    )

    cpp_path = tmp_path / "launcher.cpp"
    cpp_path.write_text(src, encoding="utf-8")
    ext_suffix = sysconfig.get_config_var("EXT_SUFFIX") or ".so"
    so_path = tmp_path / f"__triton_launcher_xpu{ext_suffix}"

    cmd = [
        cxx,
        "-std=c++17",
        "-O1",
        "-shared",
        "-fPIC",
        f"-I{py_inc}",
        f"-I{tmp_path}",
        f"-I{_BACKEND_DIR}",
        str(cpp_path),
        "-o",
        str(so_path),
    ]
    if sys.platform == "darwin":
        cmd.extend(["-undefined", "dynamic_lookup"])
    subprocess.run(cmd, check=True)

    spec = importlib.util.spec_from_file_location("__triton_launcher_xpu", so_path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def test_driver_c_uses_bounded_snprintf():
    driver_c = (_BACKEND_DIR / "driver.c").read_text(encoding="utf-8")
    assert "snprintf(buf, sizeof(buf)," in driver_c
    assert "sprintf(buf," not in driver_c


def test_launcher_error_paths_and_refcounts(tmp_path):
    mod = _build_mock_launcher(tmp_path, kernel_name="k_" + "a" * 950)
    meta = (1, 1, 0, 1, 1, 1)

    # 1. Exceptions in data_ptr() / numel() must propagate cleanly without
    # crashing on NULL PyObject*.
    class FailingDataPtr:

        def data_ptr(self):
            raise RuntimeError("meta tensor has no data")

        def numel(self):
            return 4

    class FailingNumel:

        def data_ptr(self):
            return 0x1000

        def numel(self):
            raise RuntimeError("dynamic numel failed")

    with pytest.raises(RuntimeError, match="meta tensor has no data"):
        mod.launch(1, 1, 1, 0, 0, meta, None, None, None, FailingDataPtr())
    with pytest.raises(RuntimeError, match="dynamic numel failed"):
        mod.launch(1, 1, 1, 0, 0, meta, None, None, None, FailingNumel())
    assert mod.get_launch_calls() == 0

    # 2. Long kernel names in failing xpuAssert() must truncate safely via
    # snprintf instead of overflowing the 1024-byte stack buffer.
    with pytest.raises(RuntimeError, match="xpuLaunchKernel") as exc_info:
        mod.launch(999, 1, 1, 0, 0, meta, None, None, None, None)
    assert len(str(exc_info.value)) == 1023
    assert mod.get_launch_calls() == 1

    # 3. Overflowing integer pointers and numel must abort BEFORE _launch().
    class HugePtr:

        def data_ptr(self):
            return 1 << 128

        def numel(self):
            return 4

    class HugeNumel:

        def data_ptr(self):
            return 0x1000

        def numel(self):
            return 1 << 128

    with pytest.raises(OverflowError):
        mod.launch(1, 1, 1, 0, 0, meta, None, None, None, 1 << 128)
    with pytest.raises(OverflowError):
        mod.launch(1, 1, 1, 0, 0, meta, None, None, None, HugePtr())
    with pytest.raises(OverflowError):
        mod.launch(1, 1, 1, 0, 0, meta, None, None, None, HugeNumel())
    assert mod.get_launch_calls() == 1

    # 4. Missing attributes must raise TypeError without leaking attributes,
    # while non-AttributeError property failures propagate intact.
    attr_fn = lambda: 0x1000
    only_ptr = types.SimpleNamespace(data_ptr=attr_fn)
    before_attr = sys.getrefcount(attr_fn)
    for _ in range(10):
        with pytest.raises(TypeError, match="data_ptr and numel"):
            mod.launch(1, 1, 1, 0, 0, meta, None, None, None, only_ptr)
    assert sys.getrefcount(attr_fn) == before_attr

    class FailingProperty:

        @property
        def data_ptr(self):
            raise RuntimeError("broken property")

    with pytest.raises(RuntimeError, match="broken property"):
        mod.launch(1, 1, 1, 0, 0, meta, None, None, None, FailingProperty())

    # 5. Keyword arguments must be rejected (METH_VARARGS without
    # METH_KEYWORDS UB).
    with pytest.raises(TypeError):
        mod.launch(1, 1, 1, 0, 0, meta, None, None, None, None, bogus=1)

    # 6. Refcounts must not leak on empty tensors, invalid returns, or hooks.
    big_numel = 10**12 + 7

    class EmptyTensor:

        def data_ptr(self):
            return 0

        def numel(self):
            return big_numel

    before = sys.getrefcount(big_numel)
    for _ in range(10):
        mod.launch(1, 1, 1, 0, 0, meta, None, None, None, EmptyTensor())
    assert sys.getrefcount(big_numel) == before

    bad_ptr = object()
    before_bad = sys.getrefcount(bad_ptr)
    bad_obj = types.SimpleNamespace(data_ptr=lambda: bad_ptr, numel=lambda: big_numel)
    for _ in range(10):
        with pytest.raises(TypeError, match="data_ptr method"):
            mod.launch(1, 1, 1, 0, 0, meta, None, None, None, bad_obj)
    assert sys.getrefcount(bad_ptr) == before_bad
    assert sys.getrefcount(big_numel) == before

    sentinel = object()
    before_hook = sys.getrefcount(sentinel)
    for _ in range(10):
        mod.launch(1, 1, 1, 0, 0, meta, None, lambda _: sentinel, lambda _: sentinel, None)
    assert sys.getrefcount(sentinel) == before_hook
