"""Check the actual FlagCX bitcode selected for a TLE backend.

Set FLAGCX_BITCODE_PATH to test a staged bundle without a device. Use
FLAGCX_LLVM_DIS for vendor toolchains that need a specific LLVM version.
"""
import os
from pathlib import Path
import runpy
import subprocess
import sys
from types import SimpleNamespace

import pytest

# Load the same validator as the compiler without importing a GPU runtime.
ROOT = Path(__file__).resolve().parents[4]
abi = runpy.run_path(str(ROOT / "python/triton/experimental/_flagcx_config.py"))
Config = abi["FlagcxRuntimeConfig"]


def _mthreads_config(monkeypatch):
    monkeypatch.setitem(sys.modules, "triton.experimental._flagcx_config", SimpleNamespace(**abi))
    return runpy.run_path(str(ROOT / "third_party/mthreads/backend/distributed.py"))["flagcx_rt_conf"]


def test_flagcx_device_bitcode(monkeypatch):
    backend = os.getenv("FLAGTREE_BACKEND") or "nvidia"
    if backend not in ("nvidia", "mthreads", "iluvatar", "xpu", "hcu"):
        pytest.skip(f"no FlagCX ABI fixture for {backend}")
    triton = ROOT / "python/triton"
    config = _mthreads_config(monkeypatch) if backend == "mthreads" else Config(triton / "backends" / backend)
    path, include = config.bitcode_path, config.include_path
    if (not path and config.enabled and not config.module_path and not config.flagcx_whl_path
            and not any(os.getenv(k) for k in Config.override_keys)):
        path = ROOT / "third_party" / backend / "backend/lib/libflagcx_device.bc"
        if backend == "xpu":
            triton = ROOT / "third_party/xpu/python/triton"
        include = triton / "experimental/tle/language/include"
    if not path or not path.is_file():
        if os.getenv("FLAGCX_ABI_REQUIRED") == "1":
            pytest.fail(f"missing {backend} FlagCX bitcode")
        pytest.skip("no staged FlagCX bitcode")
    abi["validate_bundle"](backend, path, include, check_device=True)


def test_ignore_unversioned_flagcx_cache(tmp_path, monkeypatch):
    # A shared CI home may contain stale device bitcode from an unrelated build.
    monkeypatch.setenv("HOME", str(tmp_path))
    for key in (*Config.override_keys, "FLAGCX_SRC_DIR", "FLAGCX_MODULE_PATH", "USE_FLAGCX", "USE_DIST",
                "USE_DISTRIBUTED", "USE_TLE_DIST", "USE_TLE_DISTRIBUTED"):
        monkeypatch.delenv(key, raising=False)
    stale = tmp_path / ".flagtree/flagcx"
    stale.mkdir(parents=True)
    (stale / Config.bt_name).touch()
    config = runpy.run_path(str(ROOT / "python/triton/experimental/_flagcx_config.py"))["FlagcxRuntimeConfig"]
    monkeypatch.setattr(config, "_get_flagcx_wheel_path", lambda self: None)
    backend = tmp_path / "triton/backends/nvidia"
    assert config(backend).bitcode_path is None
    # Explicit bitcode must still be validated, never silently skipped.
    monkeypatch.setenv("FLAGCX_BITCODE_PATH", str(stale / Config.bt_name))
    assert config(backend).bitcode_path == (stale / Config.bt_name).resolve()


@pytest.mark.parametrize("vmm,expected", [(None, 1), ("1", 1), ("0", 0)])
def test_window_registration_flags(monkeypatch, vmm, expected):
    monkeypatch.setitem(sys.modules, "triton._flagtree_backend", SimpleNamespace(FLAGTREE_BACKEND="nvidia"))
    monkeypatch.setitem(sys.modules, "triton.backends.nvidia.distributed", None)
    flags = runpy.run_path(str(ROOT / "python/triton/experimental/tle/language/communication.py"),
                           init_globals={"FLAGCX_WIN_ASYMMETRIC": 0, "FLAGCX_WIN_COLL_SYMMETRIC":
                                         1})["_window_registration_flags"]
    if vmm is None:
        monkeypatch.delenv("FLAGCX_VMM_ENABLE", raising=False)
    else:
        monkeypatch.setenv("FLAGCX_VMM_ENABLE", vmm)
    assert flags(SimpleNamespace()) == expected
    assert flags(SimpleNamespace(window_registration_flags=0)) == 0
    assert flags(SimpleNamespace(window_registration_flags=1)) == 1


def test_source_build_ignores_installed_wheel(tmp_path, monkeypatch):
    backend = tmp_path / "backends/nvidia"
    wheel = tmp_path / "wheel"
    for path in (backend / "lib/libflagcx_device.bc", tmp_path / "_C/libflagcx.so", backend / "flagcx_wrapper.py",
                 tmp_path / "experimental/tle/language/include/flagcx.h", wheel / "lib/libflagcx_device.bc"):
        path.parent.mkdir(exist_ok=True, parents=True)
        path.touch()
    for key in ("FLAGCX_MODULE_PATH", "FLAGCX_BITCODE_PATH", "FLAGCX_LIB_PATH", "FLAGCX_INCLUDE_PATH", "FLAGCX_SRC_DIR",
                "USE_DIST", "USE_FLAGCX", "USE_DISTRIBUTED", "USE_TLE_DIST", "USE_TLE_DISTRIBUTED"):
        monkeypatch.delenv(key, raising=False)
    monkeypatch.setattr(Config, "_get_flagcx_wheel_path", lambda self: wheel)
    partial = Config(backend)
    assert not partial.is_available and partial.shared_lib_path is None
    monkeypatch.setenv("FLAGCX_SRC_DIR", str(tmp_path))
    staged = Config(backend, require_wheel=True)
    assert staged.is_available
    assert staged.bitcode_path == (backend / "lib/libflagcx_device.bc").resolve()
    monkeypatch.setenv("FLAGCX_MODULE_PATH", str(wheel))
    with pytest.raises(RuntimeError, match="Incomplete FlagCX bundle"):
        Config(backend)

    (wheel / "lib/libflagcx.so").touch()
    (wheel / "include").mkdir()
    monkeypatch.delenv("FLAGCX_MODULE_PATH")
    monkeypatch.delenv("FLAGCX_SRC_DIR")
    installed = Config(backend)
    assert installed.shared_lib_path == (wheel / "lib/libflagcx.so").resolve()
    (wheel / "api.py").write_text("incompatible")
    with pytest.raises(RuntimeError, match="wrapper"):
        abi["validate_link"]("nvidia", installed, installed.bitcode_path)

    other = tmp_path / "other"
    (other / "lib").mkdir(parents=True)
    (other / "include").mkdir()
    bitcode = other / "lib/libflagcx_device.bc"
    bitcode.touch()
    monkeypatch.setenv("FLAGCX_BITCODE_PATH", str(bitcode))
    assert Config(backend).shared_lib_path is None
    (other / "lib/libflagcx.so").touch()
    selected = Config(backend)
    assert selected.is_available
    assert selected.shared_lib_path == (other / "lib/libflagcx.so").resolve()
    assert selected.include_path == (other / "include").resolve()


def test_mthreads_module_prefixes(tmp_path, monkeypatch):
    for key in (*Config.override_keys, "FLAGCX_MODULE_PATH", "FLAGCX_SRC_DIR", "FLAGCX_PATH", "USE_DIST", "USE_FLAGCX",
                "USE_DISTRIBUTED", "USE_TLE_DIST", "USE_TLE_DISTRIBUTED"):
        monkeypatch.delenv(key, raising=False)
    monkeypatch.setattr(Config, "_get_flagcx_wheel_path", lambda self: None)
    old, new = tmp_path / "old", tmp_path / "new"
    for root in (old, new):
        (root / "lib").mkdir(parents=True)
        (root / "include").mkdir()
        (root / "lib" / Config.shared_name).touch()
        (root / "lib" / Config.bt_name).touch()

    assert _mthreads_config(monkeypatch).module_path is None
    monkeypatch.setenv("FLAGCX_PATH", str(old))
    assert _mthreads_config(monkeypatch).bitcode_path == old / "lib" / Config.bt_name
    assert Config(tmp_path / "backends/nvidia").module_path is None
    assert "FLAGCX_MODULE_PATH" not in os.environ

    monkeypatch.setenv("FLAGCX_MODULE_PATH", str(new))
    selected = _mthreads_config(monkeypatch)
    assert selected.shared_lib_path == new / "lib" / Config.shared_name
    assert selected.bitcode_path == new / "lib" / Config.bt_name
    assert selected.include_path == new / "include"
    monkeypatch.delenv("FLAGCX_PATH")
    monkeypatch.setenv("FLAGCX_LIB_PATH", str(old / "lib"))
    assert _mthreads_config(monkeypatch).shared_lib_path == old / "lib" / Config.shared_name

    monkeypatch.delenv("FLAGCX_LIB_PATH")
    monkeypatch.delenv("FLAGCX_MODULE_PATH")
    monkeypatch.setenv("FLAGCX_PATH", str(old))
    (old / "include").rmdir()
    with pytest.raises(RuntimeError, match="Incomplete FlagCX bundle"):
        _mthreads_config(monkeypatch)
    (new / "lib" / Config.shared_name).unlink()
    monkeypatch.setenv("FLAGCX_PATH", str(new))
    compile_only = _mthreads_config(monkeypatch)
    assert compile_only.bitcode_path and not compile_only.shared_lib_path
    assert not compile_only.is_available
    assert compile_only.include_path == new / "include"
    monkeypatch.delenv("FLAGCX_PATH")
    monkeypatch.setenv("FLAGCX_BITCODE_PATH", str(new / "lib" / Config.bt_name))
    assert _mthreads_config(monkeypatch).bitcode_path == compile_only.bitcode_path


@pytest.mark.parametrize("wheel_installed,local", [(False, False), (True, False), (True, True)])
def test_xpu_stages_source_enums(tmp_path, monkeypatch, wheel_installed, local):
    # Load the registrars without executing python/setup_tools/__init__.py (setup.py).
    utils = ROOT / "python/setup_tools/utils"
    default = SimpleNamespace(**runpy.run_path(str(utils / "default.py")))
    monkeypatch.setitem(sys.modules, "python.setup_tools.utils.default", default)
    xpu = runpy.run_path(str(utils / "xpu.py"))["XPUFlagCXRegistrar"]
    source = tmp_path / "src"
    wheel = tmp_path / "wheel/flagcx"
    name = "flagcx_device_enums.h"
    headers = source / "flagcx/include"
    fallback = source / "flagcx/adaptor/include/device_api" / name
    headers.mkdir(parents=True)
    files = {
        source / "src/flagcx/api.py": "source",
        fallback: "source enums",
        wheel / "__init__.py": "",
        wheel / "api.py": "wheel",
        wheel / "include" / name: "wheel enums",
    }
    for path, value in files.items():
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(value)
    if wheel_installed:
        monkeypatch.syspath_prepend(str(wheel.parent))
    else:
        monkeypatch.setattr(xpu, "_get_flagcx_wheel_path", lambda self: None)
    monkeypatch.delenv("FLAGCX_SRC_DIR", raising=False)
    if local:
        monkeypatch.setenv("FLAGCX_SRC_DIR", str(source))
    external = {
        "backend": SimpleNamespace(dst_path=source, commit_id="test"),
        "cache": SimpleNamespace(dir_path=tmp_path / "cache"),
        "configs": SimpleNamespace(flagtree_backend="xpu", flagtree_root_dir=tmp_path / "tree"),
    }
    registrar = xpu(external)
    destinations = registrar._get_required_dst_files_paths()["include"]
    registrar._copy_required_files()
    assert len(destinations) == 2
    assert all((dest / name).read_text() == "source enums" for dest in destinations)

    if wheel_installed and not local:
        # Conversely, the normal wheel registrar must never borrow the source header.
        (wheel / "include" / name).unlink()
        external["configs"].flagtree_backend = "nvidia"
        packaged = default.FlagCXRegistrar(external)
        packaged._copy_required_files()
        assert not (packaged._get_required_dst_files_paths()["include"][0] / name).exists()

    (headers / name).write_text("in tree")
    fallback.unlink()
    registrar._copy_required_files()
    assert all((dest / name).read_text() == "in tree" for dest in destinations)
    (headers / name).unlink()
    with pytest.raises(FileNotFoundError, match=name):
        registrar._copy_required_files()


HEADER = """
    FLAGCX_MEMORY_ORDER_WEAK = 0,
    FLAGCX_MEMORY_ORDER_RELAXED = 1,
    FLAGCX_MEMORY_ORDER_ACQUIRE = 2,
    FLAGCX_MEMORY_ORDER_RELEASE = 3,
    FLAGCX_MEMORY_ORDER_ACQ_REL = 4,
    flagcxDevPeerAccessReadWrite = 0,
    flagcxDevPeerAccessWriteOnly = 1,
    flagcxDevPeerAccessReadOnly = 2,
    """


def test_reject_incompatible_enum_values():
    abi["check_enums"](HEADER)
    for key in ("ACQUIRE", "PeerAccessReadOnly"):
        with pytest.raises(ValueError, match=key):
            abi["check_enums"](HEADER.replace(key + " = 2", key + " = 1"))


@pytest.mark.parametrize("kind", ["Arrive", "Wait", "Sync"])
@pytest.mark.parametrize("template", [
    "define internal void @{name}(ptr, i32, i32, i32, i32, i32, i32)",
    "define private void @{name}(ptr, i32, i32, i32, i32, i32, i32)",
    "define available_externally void @{name}(ptr, i32, i32, i32, i32, i32, i32)",
    "declare void @{name}(ptr, i32, i32, i32, i32, i32, i32)",
    "define void @flagcxDevIntraBarrier{kind}(ptr, i32, i32, i32, i32, i32)",
    "define void @{name}(ptr, i32, i32, i32, i32, i32)",
    "define void @{name}(ptr addrspace(1), i32, i32, i32, i32, i32, i32)",
])
def test_reject_incompatible_unified_barrier(kind, template):
    name = "flagcxDevBarrier" + kind
    ir = template.format(name=name, kind=kind) + " {"
    with pytest.raises(ValueError, match=name):
        abi["check_definitions"](ir, "nvidia", {name})


@pytest.mark.parametrize("pointer", ["i8*", "ptr"])
def test_musa_disassembly(pointer):
    ir = f"""
define protected {pointer} @flagcxGetIntraPointerWithAccessC({pointer} noundef %0, i64 %1, i32 %2, i32 %3) #2 {{
define protected void @flagcxDevBarrierWait({pointer} %0, i32 %1, i32 %2, i32 %3, i32 %4, i32 %5, i32 %6) #3 {{
"""
    abi["check_definitions"](ir, "mthreads", {"flagcxGetIntraPointerWithAccessC", "flagcxDevBarrierWait"})


def test_parameter_attributes_do_not_change_signature():
    name = "flagcxGetIntraPointerWithAccessC"
    ir = f"define ptr @{name}(ptr %0, i64 %1, i32 %2, i32 range(i32 0, 3) %3) {{"
    abi["check_definitions"](ir, "nvidia", {name})


@pytest.mark.parametrize("backend,ret,first,offset", [
    ("mthreads", "i8**", "i8*", "i64"),
    ("mthreads", "i8*", "i8**", "i64"),
    ("mthreads", "i8*", "i8* addrspace(1)*", "i64"),
    ("mthreads", "i8*", "i8 addrspace(1)*", "i64"),
    ("mthreads", "ptr", "ptr addrspace(1)", "i64"),
    ("mthreads", "i8*", "i8*", "i32"),
    ("mthreads", "i8*", "i32*", "i64"),
    ("nvidia", "i8*", "i8*", "i64"),
    ("iluvatar", "ptr addrspace(1)", "ptr", "i64"),
])
def test_reject_wrong_pointer_signature(backend, ret, first, offset):
    name = "flagcxGetIntraPointerWithAccessC"
    ir = f"define {ret} @{name}({first} %0, {offset} %1, i32 %2, i32 %3) {{"
    with pytest.raises(ValueError, match="incompatible.*" + name):
        abi["check_definitions"](ir, backend, {name})


@pytest.mark.parametrize("backend", ["nvidia", "mthreads", "hcu", "xpu", "iluvatar"])
def test_consumed_interfaces(backend):
    specialized = backend in ("xpu", "iluvatar")
    ptr = "ptr addrspace(1)" if specialized else "ptr"
    signatures = {name: (ret, args) for name, ret, args in abi["expected_signatures"](backend)}
    for suffix in ("IntraRank", "IntraSize"):
        assert signatures["flagcxDevCommGet" + suffix] == ("i32", (ptr, ))
    if specialized:
        assert "flagcxDevCommGetRank" not in signatures
        assert "flagcxDevBarrierSync" not in signatures
    else:
        assert signatures["flagcxDevCommGetRank"] == ("i32", (ptr, ))
    if backend == "iluvatar":
        assert "flagcxDevSignalAdd" not in signatures
        assert "flagcxDevWaitSignalMeetShadow" not in signatures
    else:
        assert signatures["flagcxDevSignalAdd"] == ("void", (ptr, "i32", "i32", "i32", "i64", "i32", "i32", "i32"))
        assert signatures["flagcxDevWaitSignalMeetShadow"] == ("void", (ptr, "i32", "i32", "i32", "i32", "i32"))
    if backend == "xpu":
        assert signatures["flagcxDevInit"] == ("void", (ptr, "ptr"))
        assert "flagcxGetIntraPointerC" not in signatures


def test_xpu_legacy_pointer_is_checked_if_referenced():
    name = "flagcxGetIntraPointerC"
    ir = f"define ptr addrspace(1) @{name}(ptr addrspace(1) %0, i64 %1, i32 %2) {{"
    abi["check_definitions"](ir, "xpu", {name})
    with pytest.raises(ValueError, match=name):
        abi["check_definitions"](ir.replace("i64", "i32"), "xpu", {name})


@pytest.mark.parametrize("name", [
    "flagcxDevCommGetRank",
    "flagcxDevCommGetIntraRank",
    "flagcxDevCommGetIntraSize",
    "flagcxDevSignalAdd",
    "flagcxDevWaitSignalMeetShadow",
])
def test_reject_missing_consumed_definition(name):
    with pytest.raises(ValueError, match="missing.*" + name):
        abi["check_definitions"]("", "nvidia", {name})


def test_signal_add_argument_order():
    name = "flagcxDevSignalAdd"
    ir = f"define void @{name}(ptr, i32, i32, i64, i32, i32, i32, i32) {{"
    with pytest.raises(ValueError, match="incompatible.*" + name):
        abi["check_definitions"](ir, "nvidia", {name})


def test_xpu_link_checks_only_used_definitions(tmp_path, monkeypatch):
    monkeypatch.setenv("USE_FLAGCX", "OFF")
    monkeypatch.setitem(sys.modules, "triton.experimental._flagcx_config", SimpleNamespace(**abi))
    toolchain = SimpleNamespace(get_llvm19_bin_dir=lambda _: tmp_path, llvm19_env=lambda _: {})
    monkeypatch.setitem(sys.modules, "triton.backends", SimpleNamespace(llvm19_toolchain=toolchain))
    link = runpy.run_path(str(ROOT / "third_party/xpu/backend/distributed.py"))["link_flagcx_device_ir"]
    tool = tmp_path / "llvm-link"
    tool.touch()
    monkeypatch.setenv("FLAGCX_XPU_LLVM_LINK", str(tool))
    path = tmp_path / "lib/libflagcx_device.bc"
    path.parent.mkdir()
    path.touch()
    (tmp_path / "include").mkdir()
    (tmp_path / "include/flagcx_device_enums.h").write_text(HEADER)
    kernel = "declare void @flagcxDevInit(ptr addrspace(1), ptr)"
    linked = "define void @flagcxDevInit(ptr addrspace(1) %0, ptr %1) { ret void }"

    def run(cmd, **kwargs):
        if "--version" in cmd:
            return SimpleNamespace(stdout="LLVM version 19.1")
        Path(cmd[-1]).write_text(linked)
        return SimpleNamespace(returncode=0)

    monkeypatch.setattr(subprocess, "run", run)
    assert link(kernel, str(path)) == linked
    linked = linked.replace("ptr %1", "ptr addrspace(1) %1")
    with pytest.raises(RuntimeError, match="flagcxDevInit"):
        link(kernel, str(path))


def test_musa_linker_types(tmp_path):
    path = tmp_path / "libflagcx_device.bc"
    path.touch()
    (tmp_path / "flagcx_device_enums.h").write_text(HEADER)
    types = {
        name: f"{result} ({', '.join(args)})".replace("ptr", "i8*")
        for name, result, args in abi["expected_signatures"]("mthreads")
    }
    abi["validate_bundle"]("mthreads", path, tmp_path, read_types=lambda _: types)
    types["flagcxDevBarrierWait"] = "void (i8**, i32, i32, i32, i32, i32, i32)"
    with pytest.raises(RuntimeError, match="flagcxDevBarrierWait"):
        abi["validate_bundle"]("mthreads", path, tmp_path, read_types=lambda _: types)


def test_incompatible_llvm_reader(tmp_path, monkeypatch):
    path = tmp_path / "libflagcx_device.bc"
    path.touch()
    (tmp_path / "flagcx_device_enums.h").write_text(HEADER)
    monkeypatch.setenv("FLAGCX_LLVM_DIS", "/tools/llvm-dis")

    def fail(cmd, **kwargs):
        raise subprocess.CalledProcessError(1, cmd, stderr="Unknown attribute (Producer: LLVM22 Reader: LLVM20)")

    monkeypatch.setattr(subprocess, "check_output", fail)
    with pytest.raises(RuntimeError, match=r"/tools/llvm-dis.*Producer: LLVM22 Reader: LLVM20.*FLAGCX_LLVM_DIS"):
        abi["validate_bundle"]("iluvatar", path, tmp_path)


def test_validate_selected_bitcode_once_per_revision(tmp_path):
    path = tmp_path / "libflagcx_device.bc"
    path.touch()
    header = tmp_path / "flagcx_device_enums.h"
    header.write_text(HEADER)
    calls = []

    def read_types(filename):
        calls.append(filename)
        return {
            name: f"{result} ({', '.join(args)})"
            for name, result, args in abi["expected_signatures"]("nvidia")
            if not Path(filename).stat().st_size
        }

    for _ in range(2):
        abi["validate_bundle"]("nvidia", path, tmp_path, read_types=read_types)
    assert calls == [str(path.resolve())]
    digest = abi["file_hash"](path)
    path.write_bytes(b"old")
    assert abi["file_hash"](path) != digest
    with pytest.raises(RuntimeError, match="flagcxGetIntraPointerWithAccessC"):
        abi["validate_bundle"]("nvidia", path, tmp_path, read_types=read_types)
    header.write_text(HEADER.replace("RELEASE = 3", "RELEASE = 2"))
    with pytest.raises(RuntimeError, match="RELEASE"):
        abi["validate_bundle"]("nvidia", path, tmp_path, read_types=read_types)
