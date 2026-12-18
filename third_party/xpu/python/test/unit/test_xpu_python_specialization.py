import sys
from pathlib import Path

from triton import _utils
import triton.language as tl
import triton.testing as triton_testing
import triton.tools.disasm as shared_disasm
import triton.tools.tensor_descriptor as tensor_descriptor
from triton.tools.tensor_descriptor import TensorDescriptor
from triton.spec.xpu.triton.testing import do_bench as xpu_do_bench
from triton.spec.xpu.triton.language import language_extend_globals
from triton.spec.xpu.triton._utils import apply_with_path as xpu_apply_with_path


def test_shared_tool_module_is_not_loaded_from_xpu_spec():
    shared_path = Path(shared_disasm.__file__).resolve()
    assert shared_path.name == "disasm.py"
    assert shared_path.parent.name == "tools"
    assert "spec" not in shared_path.parts


def test_tensor_descriptor_uses_xpu_spec_and_accepts_unaligned_layout():
    assert Path(tensor_descriptor.__file__).parts[-6:] == (
        "triton",
        "spec",
        "xpu",
        "triton",
        "tools",
        "tensor_descriptor.py",
    )

    descriptor = TensorDescriptor(object(), [3, 513], [513, 1], [16, 32])
    assert descriptor.shape == [3, 513]


def test_language_exports_use_xpu_spec_init_hook():
    language_globals = {}
    language_extend_globals(language_globals)
    assert language_globals["atomic_mul"] is tl.atomic_mul
    assert language_globals["gelu"] is tl.gelu


def test_root_modules_use_xpu_function_hooks():
    assert _utils.validate_block_shape([3, 5]) == 15
    assert _utils.TRITON_MAX_TENSOR_NUMEL == sys.maxsize
    assert _utils.get_xpu_arch(default=7) == 7
    assert triton_testing.do_bench is xpu_do_bench


def test_apply_with_path_uses_xpu_hook_and_preserves_leaf_paths():
    assert _utils.apply_with_path is xpu_apply_with_path
    value = [1, (2, [3]), [], (), None]
    leaves = []
    assert _utils.apply_with_path(value, lambda path, leaf: leaves.append((path, leaf))) is None
    assert leaves == [((0, ), 1), ((1, 0), 2), ((1, 1, 0), 3), ((4, ), None)]
    assert _utils.find_paths_if(
        value, lambda _path, leaf: leaf is not None) == [path for path, leaf in leaves if leaf is not None]
    prefixed = []
    _utils.apply_with_path(5, lambda path, leaf: prefixed.append((path, leaf)), _path=(7, ))
    assert prefixed == [((7, ), 5)]
    # Tuple types are traversed too, as in main's XPU helper.
    tuple_type = tl.tuple_type([tl.int64, tl.int64])
    assert _utils.is_iterable(tuple_type)
    type_leaves = []
    _utils.apply_with_path(tuple_type, lambda path, leaf: type_leaves.append((path, leaf)))
    assert type_leaves == [((0, ), tl.int64), ((1, ), tl.int64)]
    assert _utils.find_paths_if(tuple_type, lambda _path, _leaf: True) == [(0, ), (1, )]


def test_shared_typed_const_remains_available_with_xpu_hooks():
    value = _utils.TypedConst(1, tl.int64)
    assert value.value == 1
    assert value.dtype is tl.int64
    assert str(value) == "1"
    assert repr(value) == f"TypedConst(1, {tl.int64!r})"
