# Copyright 2025-     FlagOS Contributors
#
# Permission is hereby granted, free of charge, to any person obtaining a copy
# of this software and associated documentation files (the "Software"), to deal
# in the Software without restriction, including without limitation the rights
# to use, copy, modify, merge, publish, distribute, sublicense, and/or sell
# copies of the Software, and to permit persons to whom the Software is
# furnished to do so, subject to the following conditions:
#
# The above copyright notice and this permission notice shall be included in
# all copies or substantial portions of the Software.
#
# THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR
# IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY,
# FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT. IN NO EVENT SHALL THE
# AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER
# LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING FROM,
# OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS IN
# THE SOFTWARE.

from concurrent.futures import ThreadPoolExecutor
import importlib.util
from pathlib import Path
import shutil
import subprocess
import sys
from types import ModuleType, SimpleNamespace

import pytest

CALLBACK_SOURCE = r"""
#define CALLBACK(name, value) long test_infer_##name##_function(void) { return value; }
CALLBACK(task_type, 3)
CALLBACK(workspace_shape, 16)
CALLBACK(sync_block_lock_num, 4)
CALLBACK(sync_block_lock_init, 0)
"""
CALLBACK_METADATA = {
    "kernel_name": "test",
    "bs_task_type": 3,
    "workspace_size": 16,
    "sync_block_lock_layout": 4,
    "lock_init_val": 0,
}


def _stub_import(monkeypatch, name, **attributes):
    module = ModuleType(name)
    module.__dict__.update(attributes)
    monkeypatch.setitem(sys.modules, name, module)
    return module


@pytest.fixture(autouse=True)
def assign_npu():
    # This test only loads its own CPU fixture; it does not require an NPU.
    pass


@pytest.fixture
def compiler(monkeypatch):
    backend_dir = Path(__file__).resolve().parents[2] / "backend"
    for name in ("triton", "triton._C", "triton.backends", "triton.backends.ascend", "triton.runtime"):
        mod = _stub_import(monkeypatch, name)
        mod.__path__ = [str(backend_dir)] if name == "triton.backends.ascend" else []
    _stub_import(monkeypatch, "triton._C.libtriton", ir=SimpleNamespace(), passes=SimpleNamespace(),
                 ascend=SimpleNamespace(ir=SimpleNamespace()), buffer_ir=SimpleNamespace())
    _stub_import(monkeypatch, "triton._C.libtriton.ascend", ir=SimpleNamespace())
    _stub_import(monkeypatch, "triton.backends.ascend.debug_line_rewriter", rewrite_debug_line=lambda s, *a, **k: s)
    utils_names = (
        "_multibuffer_mode_to_tuple",
        "_check_bishengir_api_change",
        "_check_bishengir_able_save_ir",
        "_check_bishengir_is_regbased",
        "_enable_print_ub_bits",
        "_enable_dump_memory_info",
        "_enable_msdebug",
        "_get_kernel_target",
        "_get_npucompiler_path",
        "_get_triton_adapter_opt_path",
        "_get_triton_mlir_opt_path",
        "_get_triton_opt_path",
        "_get_bishengir_opt_path",
        "_is_ascend_sanitizer_enabled",
        "_is_debug_line_info_disabled",
        "_is_auto_map_parallel_blocks_enabled",
        "_get_auto_blockify_blacklist_reasons",
        "_warn_auto_blockify_disabled",
        "_remove_deprecated_npu_options",
        "_warn_deprecated_npu_option",
        "_warn_deprecated_ascend_env_vars",
        "downgrade_llir",
        "force_disable_ffts",
        "graph_ub_budget_bytes_for_arch",
        "ub_size_in_kbytes_for_arch",
        "get_cann_version_file_hash",
        "is_cann_version_at_least",
    )
    _stub_import(monkeypatch, "triton.backends.ascend.utils", **{name: lambda *_a, **_k: False for name in utils_names})
    _stub_import(monkeypatch, "triton.backends.ascend.driver", NPUUtils=object)
    _stub_import(
        monkeypatch,
        "triton.backends.ascend.program_grid",
        DEFAULT_GRAPH_OPTIMIZATION_RULE_MASK=0,
        PROGRAM_GRID_TRANSFORMS_ATTR="hacc.program_grid_transforms",
        ProgramGridContractError=RuntimeError,
        get_persistent_transform=lambda *_a, **_k: None,
        normalize_graph_optimization_rule_mask=lambda *_a, **_k: 0,
        normalize_program_grid_transforms=lambda *_a, **_k: (),
    )
    _stub_import(monkeypatch, "triton.backends.compiler", BaseBackend=object, GPUTarget=object)
    _stub_import(monkeypatch, "triton.runtime.cache", get_dump_manager=lambda _hash: None)

    path = backend_dir / "compiler.py"
    spec = importlib.util.spec_from_file_location("triton.backends.ascend.compiler", path)
    module = importlib.util.module_from_spec(spec)
    monkeypatch.setitem(sys.modules, spec.name, module)
    spec.loader.exec_module(module)
    return module


@pytest.fixture(scope="module")
def callback_source(tmp_path_factory):
    cc = shutil.which("cc")
    if cc is None:
        pytest.skip("a C compiler is required for the callback lifecycle fixture")
    directory = tmp_path_factory.mktemp("callback-fixture")
    library = directory / "libkernel.so"
    cmd = [cc, "-O1", "-fPIC", "-shared", "-x", "c", "-", "-o", str(library)]
    if sys.platform.startswith("linux"):
        cmd.insert(4, "-nostdlib")
    subprocess.run(
        cmd,
        input=CALLBACK_SOURCE,
        text=True,
        check=True,
        capture_output=True,
    )
    return library.read_bytes()


def _callback_mappings(library):
    maps = Path("/proc/self/maps")
    if not maps.is_file():
        return []
    return [line for line in maps.read_text().splitlines() if str(library) in line]


def test_callback_metadata_and_mappings_are_released(compiler, callback_source, tmp_path, monkeypatch):
    closed = []
    real_dlclose = compiler._ctypes.dlclose

    def track_dlclose(handle):
        closed.append(handle)
        return real_dlclose(handle)

    monkeypatch.setattr(compiler._ctypes, "dlclose", track_dlclose)
    for index in range(10):
        directory = tmp_path / str(index)
        directory.mkdir()
        library = directory / "libkernel.so"
        library.write_bytes(callback_source)
        metadata = {"kernel_name": "test"}
        compiler._read_metadata_by_callback(str(library), metadata)
        assert metadata == CALLBACK_METADATA
        library.unlink()
        assert _callback_mappings(library) == []
    assert len(closed) == 10


def test_callback_metadata_unloads_after_callback_error(compiler, callback_source, tmp_path, monkeypatch):
    library = tmp_path / "libkernel.so"
    library.write_bytes(callback_source)
    closed = []
    real_dlclose = compiler._ctypes.dlclose

    def track_dlclose(handle):
        closed.append(handle)
        return real_dlclose(handle)

    def fail(*_args):
        raise RuntimeError("callback read failed")

    monkeypatch.setattr(compiler._ctypes, "dlclose", track_dlclose)
    monkeypatch.setattr(compiler, "__get_metadata_attr_by_callback", fail)
    with pytest.raises(RuntimeError, match="callback read failed"):
        compiler._read_metadata_by_callback(str(library), {"kernel_name": "test"})
    library.unlink()
    assert len(closed) == 1
    assert _callback_mappings(library) == []


@pytest.mark.parametrize("compile_on_910_95", [False, True])
def test_compile_paths_release_callback_library(compiler, callback_source, tmp_path, monkeypatch, compile_on_910_95):
    library = tmp_path / "libkernel.so"
    library.write_bytes(callback_source)
    binary = tmp_path / "kernel_reloc.o"
    binary.write_bytes(b"kernel binary")
    closed = []
    real_dlclose = compiler._ctypes.dlclose

    def track_dlclose(handle):
        closed.append(handle)
        return real_dlclose(handle)

    def fake_temporary_directory():

        class Directory:

            def __enter__(self):
                return str(tmp_path)

            def __exit__(self, *_args):
                library.unlink(missing_ok=True)
                assert _callback_mappings(library) == []
                return False

        return Directory()

    monkeypatch.setattr(compiler._ctypes, "dlclose", track_dlclose)
    monkeypatch.setattr(compiler.tempfile, "TemporaryDirectory", fake_temporary_directory)
    monkeypatch.setattr(compiler, "_parse_linalg_metadata", lambda source, metadata: (source, metadata.copy()))
    monkeypatch.setattr(compiler, "_finalize_program_launch_policy", lambda _metadata, _opt: None)
    monkeypatch.setattr(compiler, "_auto_multi_buffer_limit", lambda _metadata: None)
    monkeypatch.setattr(compiler, "_full_row_copy_compile_options", lambda _metadata, _path: [])
    monkeypatch.setattr(compiler, "get_common_bishengir_compile_options", lambda _metadata: [])
    monkeypatch.setattr(compiler, "get_auto_bind_sub_block_option", lambda _metadata: False)
    monkeypatch.setattr(compiler, "NPUUtils",
                        lambda: SimpleNamespace(get_arch=lambda: "Ascend910B1", has_device_limit=lambda: False))
    monkeypatch.setattr(compiler, "_get_npucompiler_path", lambda: ("bishengir-compile", None))
    monkeypatch.setattr(compiler, "get_libdevice", lambda: "libdevice.bc")
    monkeypatch.setattr(compiler, "_check_bishengir_api_change", lambda: False)
    monkeypatch.setattr(compiler, "_check_bishengir_is_regbased", lambda: False)
    for name in ("_is_ascend_sanitizer_enabled", "_is_debug_line_info_disabled", "_enable_print_ub_bits",
                 "_enable_dump_memory_info", "_enable_msdebug", "force_disable_ffts",
                 "_is_auto_map_parallel_blocks_enabled"):
        monkeypatch.setattr(compiler, name, lambda *_args: False)
    monkeypatch.setattr(compiler, "_supports_bishengir_option", lambda *_args: False)
    monkeypatch.setattr(compiler.subprocess, "run",
                        lambda *args, **kwargs: SimpleNamespace(returncode=0, stdout=b"", stderr=b""))
    metadata = SimpleNamespace(arch="Ascend910B1")
    options = SimpleNamespace(use_bytecode=False, debug=False, mix_mode="aiv", enable_auto_blockify=False,
                              target_arch="Ascend910B1")
    compile_function = (compiler.linalg_to_bin_enable_npu_compile_910_95
                        if compile_on_910_95 else compiler.linalg_to_bin_enable_npu_compile_A2_A3)
    result_dict = {
        key: None
        for key in (
            "multibuffer",
            "num_stages",
            "enable_auto_bind_sub_block",
            "enable_hivm_auto_cv_balance",
            "sync_solver",
            "unit_flag",
            "inject_barrier_all",
            "inject_block_all",
            "limit_auto_multi_buffer_only_for_local_buffer",
            "limit_auto_multi_buffer_of_local_buffer",
            "limit_auto_multi_buffer_buffer",
            "set_workspace_multibuffer",
            "enable_mixed_cv",
            "enable_dynamic_cv_pipeline",
            "enable_cce_vf_auto_sync",
            "enable_cce_vf_remove_membar",
            "enable_drop_unit_dims",
            "enable_flatten",
            "enable_auto_vectorize_v2",
            "auto_vectorize_v2_max_fused_ops_num",
            "prevec_max_fused_ops_num",
            "disable_auto_inject_block_sync",
            "bitcodes",
            "disable_auto_cv_work_space_manage",
            "enable_legacy_insert_load_store_for_mix_cv",
            "enable_tuning_mode",
            "bisheng_options",
            "enable_ubuf_saving",
            "enable_preload",
            "tile_mix_vector_loop",
            "tile_mix_cube_loop",
            "multibuffer_mode",
            "enable_auto_blockify",
            "auto_blockify_enabled",
            "disable_size_align_for_cast",
            "plan_memory_strategy",
            "vf_fusion_mode",
        )
    }
    result_dict.update(
        target=metadata,
        vf_merge_level=1,
        disable_tightly_coupled_buffer_reuse=False,
        hfusion_enable_multiple_consumer_fusion=False,
        enable_auto_blockify=False,
        auto_blockify_enabled=False,
        hash="test",
    )
    result_dict["kernel_name"] = "test"
    assert compile_function("", result_dict, options) == b"kernel binary"
    assert len(closed) == 1


def test_concurrent_callback_libraries_are_independent(compiler, callback_source, tmp_path):
    libraries = []
    for index in range(8):
        directory = tmp_path / str(index)
        directory.mkdir()
        library = directory / "libkernel.so"
        library.write_bytes(callback_source)
        libraries.append(library)

    def read_and_unlink(library):
        metadata = {"kernel_name": "test"}
        compiler._read_metadata_by_callback(str(library), metadata)
        assert metadata == CALLBACK_METADATA
        library.unlink()
        assert _callback_mappings(library) == []

    with ThreadPoolExecutor(max_workers=8) as executor:
        list(executor.map(read_and_unlink, libraries))
