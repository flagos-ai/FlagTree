"""Cross-compile scalar workgroups without requiring a gfx938 device."""

import pytest
import triton
import triton.language as tl
from triton.backends.compiler import GPUTarget, Language
from triton.compiler.compiler import make_backend

pytestmark = pytest.mark.skipif("hcu" not in triton.backends.backends, reason="HCU backend only")
TARGET = GPUTarget("hip", "gfx938", 64)


@triton.jit
def _kernel(out, x, ASM: tl.constexpr, STORE: tl.constexpr):
    if ASM:
        x = tl.inline_asm_elementwise("v_mov_b32 $0, $1", constraints="=v,v", args=[x], dtype=tl.int32, is_pure=False,
                                      pack=1)
    if STORE == "tensor":
        tl.store(out + tl.arange(0, 128), x)
    elif STORE == "scalar":
        tl.store(out + tl.program_id(0), x)


def _compile(waves, *, enabled=True, asm=True, store="none"):
    src = triton.compiler.ASTSource(
        fn=_kernel,
        signature={"out": "*i32", "x": "i32", "ASM": "constexpr", "STORE": "constexpr"},
        constexprs={"ASM": asm, "STORE": store},
    )
    options = {"num_warps": waves, "enable_scalar_asm_workgroup": enabled}
    return triton.compile(src, target=TARGET, options=options)


@pytest.mark.parametrize("waves", [10, 12])
def test_scalar_asm_workgroup(waves):
    kernel = _compile(waves)
    assert kernel.asm["hsaco"].startswith(b"\x7fELF")
    assert f'"amdgpu-flat-work-group-size"="1,{waves * 64}"' in kernel.asm["llir"]
    assert f".max_flat_workgroup_size: {waves * 64}" in kernel.asm["amdgcn"]
    assert make_backend(TARGET).pack_metadata(kernel.metadata)[:2] == (waves, 1)


@pytest.mark.parametrize("waves", [10, 12])
def test_requires_opt_in(waves):
    with pytest.raises(AssertionError, match="power of 2"):
        make_backend(TARGET).parse_options({"num_warps": waves})


@pytest.mark.parametrize("override", [
    {"num_warps": 8},
    {"num_warps": 6},
    {"num_warps": 10.0},
    {"num_ctas": 2},
    {"wasp_enabled": True},
    {"wdra_enabled": True},
    {"arch": "gfx936"},
    {"enable_scalar_asm_workgroup": "false"},
])
def test_incompatible_options(override):
    with pytest.raises(ValueError):
        make_backend(TARGET).parse_options({"num_warps": 10, "enable_scalar_asm_workgroup": True, **override})


def test_requires_gfx938():
    backend = make_backend(GPUTarget("hip", "gfx936", 64))
    with pytest.raises(ValueError, match="gfx938"):
        backend.parse_options({"num_warps": 10, "enable_scalar_asm_workgroup": True, "arch": "gfx938"})


def test_requires_triton_ir():
    backend = make_backend(TARGET)
    options = backend.parse_options({"num_warps": 10, "enable_scalar_asm_workgroup": True})
    with pytest.raises(ValueError, match="Triton IR"):
        backend.add_stages({}, options, Language.GLUON)


def test_requires_scalar_asm():
    with pytest.raises(ValueError, match="require inline assembly"):
        _compile(10, asm=False)
    with pytest.raises(ValueError, match="distributed tensors"):
        _compile(12, store="tensor")
    with pytest.raises(ValueError, match="tt.store"):
        _compile(10, store="scalar")


def test_ttgir_input_cannot_bypass_check(tmp_path):
    kernel = _compile(4, enabled=False, store="scalar")
    src = tmp_path / "scalar.ttgir"
    src.write_text(kernel.asm["ttgir"].replace('"ttg.num-warps" = 4', '"ttg.num-warps" = 10'))
    with pytest.raises(ValueError, match="tt.store"):
        triton.compile(str(src), target=TARGET, options={"enable_scalar_asm_workgroup": True})
