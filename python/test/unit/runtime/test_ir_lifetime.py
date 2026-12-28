import ctypes
import gc
import weakref

import pytest
from triton._C.libtriton import ir, llvm


@pytest.mark.parametrize("entrypoint", ["builder", "parser"])
def test_owned_module_lifetime(tmp_path, entrypoint):
    libc = ctypes.CDLL(None)
    if not hasattr(libc, "mallinfo2") or not hasattr(libc, "malloc_trim"):
        pytest.skip("requires glibc heap accounting")

    class MallInfo(ctypes.Structure):
        _fields_ = [(name, ctypes.c_size_t)
                    for name in "arena ordblks smblks hblks hblkhd usmblks fsmblks uordblks fordblks keepcost".split()]

    libc.mallinfo2.restype = MallInfo
    path = tmp_path / "tiny.mlir"
    path.write_text("module { tt.func public @tiny(%arg0: i32) attributes {noinline = false} {\n" +
                    "".join(f"%v{i} = arith.addi %arg0, %arg0 : i32\n" for i in range(400)) + "tt.return\n} }\n")

    def build():
        context = ir.context()
        ir.load_dialects(context)
        if entrypoint == "parser":
            module = ir.parse_mlir_module(str(path), context)
        else:
            builder = ir.builder(context)
            module = builder.create_module()
            function = builder.get_or_insert_function(module, "tiny",
                                                      builder.get_function_ty([builder.get_int32_ty()], []), "public",
                                                      False)
            module.push_back(function)
            entry = function.add_entry_block()
            builder.set_insertion_point_to_start(entry)
            argument = entry.arg(0)
            for _ in range(400):
                builder.create_add(argument, argument)
            builder.ret([])
            del builder, function, entry, argument
        context_ref = weakref.ref(context)
        del context
        assert context_ref() is not None
        assert module.verify()
        module.cycle = module
        module_ref = weakref.ref(module)
        del module
        gc.collect()
        assert module_ref() is None and context_ref() is None

    for _ in range(5):
        build()
    libc.malloc_trim(0)
    before = libc.mallinfo2().uordblks
    for _ in range(100):
        build()
    libc.malloc_trim(0)
    assert libc.mallinfo2().uordblks - before < 1024 * 1024


def test_llvm_import_failure_raises():
    try:
        from triton._C.libtriton import tle
    except ImportError:
        pytest.skip("Common TLE plugin is unavailable")

    context = ir.context()
    ir.load_dialects(context)
    llvm_context = llvm.context()
    source = ('define void @bad() { callbr void asm sideeffect "", "!i"() '
              'to label %fallthrough [label %indirect]\n'
              'fallthrough: ret void\nindirect: ret void }')
    with pytest.raises(RuntimeError, match="Failed to import LLVM IR into MLIR"):
        tle.llvm.parse_llvm_ir(source, llvm_context, context)
    recovered = tle.llvm.parse_llvm_ir("define void @tiny() { ret void }", llvm_context, context)
    assert recovered.verify()
