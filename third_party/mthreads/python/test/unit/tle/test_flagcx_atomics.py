import pytest
from triton._C.libtriton import ir, llvm

distributed = pytest.importorskip("triton.backends.mthreads.distributed")


def test_only_flagcx_library_atomics_are_lowered(tmp_path):
    kernel = tmp_path / "kernel.mlir"
    kernel.write_text("""module {
  llvm.func @flagcxDevPut(!llvm.ptr)
  llvm.func @helper(!llvm.ptr)
  llvm.func @kernel(%p: !llvm.ptr) {
    %v = llvm.load volatile %p atomic syncscope("musa_system") acquire {alignment = 4 : i64} : !llvm.ptr -> i32
    llvm.call @helper(%p) : (!llvm.ptr) -> ()
    llvm.call @flagcxDevPut(%p) : (!llvm.ptr) -> ()
    llvm.return
  }
}""")
    context = ir.context()
    ir.load_dialects(context)
    module = llvm.to_module(ir.parse_mlir_module(str(kernel), context), llvm.context())

    # The same instructions in an ordinary external library must survive linking.
    body = """(ptr %p) {
  %a = load atomic volatile i32, ptr %p syncscope("musa_system") acquire, align 4
  %b = load atomic volatile i32, ptr %p syncscope("musa_system") monotonic, align 4
  store atomic volatile i32 %b, ptr %p syncscope("musa_system") monotonic, align 4
  store atomic volatile i32 %a, ptr %p syncscope("musa_system") release, align 4
  %c = load atomic i32, ptr %p syncscope("musa_system") acquire, align 4
  %d = load atomic volatile i32, ptr %p syncscope("musa_device") acquire, align 4
  %e = load atomic volatile i32, ptr %p syncscope("musa_system") seq_cst, align 4
  ret void
}"""
    helper = tmp_path / "helper.ll"
    helper.write_text("define void @helper" + body)
    llvm.link_extern_libs(module, [str(helper)])
    flagcx = tmp_path / "flagcx.ll"
    flagcx.write_text("define void @flagcxDevPut" + body)
    assert distributed.link_flagcx(module, (("flagcx", str(flagcx)), ), llvm, "mp_31")

    text = str(module)
    assert "define internal void @helper" + body in text
    assert text.count('load atomic i32, ptr %p syncscope("musa_system") acquire') == 2
    assert text.count('syncscope("musa_device") acquire') == 2
    assert text.count('syncscope("musa_system") seq_cst') == 2
    assert """%a = load volatile i32, ptr %p, align 4
  call void @llvm.musa.fence.acq.rel()
  %b = load volatile i32, ptr %p, align 4
  store volatile i32 %b, ptr %p, align 4
  call void @llvm.musa.fence.acq.rel()
  store volatile i32 %a, ptr %p, align 4""" in text

    # After inlining, the kernel and helper still have their acquire loads.
    llvm.optimize_module(module, llvm.OPTIMIZE_O3)
    optimized = str(module)
    acquires = [line for line in optimized.splitlines() if 'syncscope("musa_system") acquire' in line]
    assert sum("load atomic volatile" in line for line in acquires) == 2
    assert optimized.count("call void @llvm.musa.fence.acq.rel()") == 2
