import ctypes
import gc
import weakref

import pytest
from triton._C.libtriton import ir


@pytest.mark.parametrize("entrypoint", ["builder", "parser", "clone", "clone_with_context"])
def test_module_owns_context(tmp_path, entrypoint):
    context = ir.context()
    ir.load_dialects(context)
    if entrypoint == "builder":
        module = ir.builder(context).create_module()
    elif entrypoint == "parser":
        path = tmp_path / "empty.mlir"
        path.write_text("module {}")
        module = ir.parse_mlir_module(str(path), context)
    elif entrypoint == "clone":
        src = ir.builder(context).create_module()
        module = src.clone()
        assert not hasattr(module, "context")
        del src
    else:
        src = ir.builder(context).create_module()
        src.context = context
        module = src.clone()
        assert module.context is context
        del src

    # Raw binding callers need not set module.context as the compiler does.
    context_ref = weakref.ref(context)
    del context
    gc.collect()
    assert context_ref() is not None
    assert isinstance(module, ir.module)
    assert module.verify()

    module_ref = weakref.ref(module)
    module.cycle = module
    del module
    gc.collect()
    assert module_ref() is None
    assert context_ref() is None


def test_parse_failure_leaves_context_usable(tmp_path):
    context = ir.context()
    ir.load_dialects(context)
    path = tmp_path / "bad.mlir"
    path.write_text("module {")
    with pytest.raises(RuntimeError, match="Parse MLIR file failed"):
        ir.parse_mlir_module(str(path), context)
    assert ir.builder(context).create_module().verify()


@pytest.mark.parametrize("entrypoint", ["parser", "clone"])
def test_owned_module_releases_native_body(tmp_path, entrypoint):
    libc = ctypes.CDLL(None)
    if not hasattr(libc, "mallinfo2") or not hasattr(libc, "malloc_trim"):
        pytest.skip("requires glibc heap accounting")

    class MallInfo(ctypes.Structure):
        _fields_ = [(name, ctypes.c_size_t)
                    for name in "arena ordblks smblks hblks hblkhd usmblks fsmblks uordblks fordblks keepcost".split()]

    libc.mallinfo2.restype = MallInfo

    def heap():
        gc.collect()
        libc.malloc_trim(0)
        return libc.mallinfo2().uordblks

    # Keep a single context alive to isolate the lifetime of the operations.
    context = ir.context()
    ir.load_dialects(context)
    path = tmp_path / "nested.mlir"
    path.write_text("module {\n" + "  module {}\n" * 400 + "}\n")
    template = None
    if entrypoint == "clone":
        template = ir.parse_mlir_module(str(path), context)

    def step():
        if entrypoint == "parser":
            return ir.parse_mlir_module(str(path), context)
        return template.clone()

    for _ in range(5):
        step()
    before = heap()
    for _ in range(100):
        step()
    assert heap() - before < 1024 * 1024
