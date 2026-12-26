"""Exercise the file entry point with real XPU passes and an isolated cache."""
import hashlib

import pytest

import triton
from triton._C import libtriton
from triton.backends.compiler import GPUTarget

pytestmark = pytest.mark.skipif(not hasattr(libtriton, "xpu"), reason="XPU build required")


def _input(dtype):
    return """module {
  tt.func public @retune(%x: !tt.ptr<T>, %y: !tt.ptr<T>) {
    %r = tt.make_range {end = 128 : i32, start = 0 : i32} : tensor<128xi32>
    %a = tt.splat %x : !tt.ptr<T> -> tensor<128x!tt.ptr<T>>
    %b = tt.splat %y : !tt.ptr<T> -> tensor<128x!tt.ptr<T>>
    %p = tt.addptr %a, %r : tensor<128x!tt.ptr<T>>, tensor<128xi32>
    %q = tt.addptr %b, %r : tensor<128x!tt.ptr<T>>, tensor<128xi32>
    %v = tt.load %p : tensor<128x!tt.ptr<T>>
    tt.store %q, %v : tensor<128x!tt.ptr<T>>
    tt.return
  }
}
""".replace("<T>", f"<{dtype}>")


@pytest.mark.parametrize("dtype", ["f32", "f16", "bf16", "i32"])
def test_retry_uses_hashed_input(tmp_path, monkeypatch, dtype):
    from triton.backends.xpu.compiler import XPUBackend
    from triton.compiler.compiler import IRSource

    monkeypatch.setenv("TRITON_CACHE_DIR", str(tmp_path / "cache"))
    path = tmp_path / "retry.ttir"
    content = _input(dtype)
    path.write_text(content)
    original = IRSource.make_ir
    check = XPUBackend.is_elf_stack_size_oob
    attempts = []
    modules = []

    def capture(self, *args, **kwargs):
        module = original(self, *args, **kwargs)
        assert module.verify()
        assert self.hash() == hashlib.sha256(content.encode()).hexdigest()
        assert all(module is not prev for prev in modules)
        modules.append(module)
        return module

    def reject_first(elf, margin=0):
        attempts.append(elf)
        if len(attempts) == 1:
            # Re-reading a replaced input would compile the wrong cache key.
            path.write_text("replaced")
            return True
        return check(elf, margin)

    monkeypatch.setattr(IRSource, "make_ir", capture)
    monkeypatch.setattr(XPUBackend, "is_elf_stack_size_oob", staticmethod(reject_first))
    k = triton.compile(str(path), target=GPUTarget("cuda", 3, 1), options={"buffer_size_limit": 512})
    assert k.asm["xpubin"] and k.metadata.buffer_size_limit == 256
    assert len(attempts) == len(modules) == 2
    assert path.read_text() == "replaced"


@pytest.mark.parametrize("budget,expected", [(16, [16]), (24, [24, 16]), (63, [63, 31, 16]), (128, [128, 64, 32, 16])])
def test_oversize_terminates_at_minimum(tmp_path, monkeypatch, budget, expected):
    from triton.backends.xpu.compiler import XPUBackend

    monkeypatch.setenv("TRITON_CACHE_DIR", str(tmp_path / "cache"))
    path = tmp_path / "minimum.ttir"
    path.write_text(_input("f32"))
    seen = []
    lower = XPUBackend.make_ttxir

    def track(module, metadata, options):
        seen.append(metadata["buffer_size_limit"])
        assert seen == expected[:len(seen)]
        return lower(module, metadata, options)

    monkeypatch.setattr(XPUBackend, "make_ttxir", staticmethod(track))
    monkeypatch.setattr(XPUBackend, "is_elf_stack_size_oob", staticmethod(lambda elf, margin=0: True))
    with pytest.raises(RuntimeError, match="Failed to tune buffer size"):
        triton.compile(str(path), target=GPUTarget("cuda", 3, 1), options={"buffer_size_limit": budget})
    assert seen == expected
