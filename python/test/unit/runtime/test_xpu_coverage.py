"""KL3 descriptor ABI, signed unary minus and BF16 storage regression tests."""
import pytest
import torch
import triton
import triton.language as tl
from triton import knobs
from triton.runtime import driver
from triton.tools.tensor_descriptor import TensorDescriptor


@pytest.fixture(autouse=True)
def _kl3():
    from triton.compiler.compiler import make_backend
    active = driver.active
    target = getattr(active, "get_current_target_inside", active.get_current_target)()
    if target.arch != 3 or make_backend(target).binary_ext != "xpubin":
        pytest.skip("KL3 storage lowering")


@triton.jit
def _copy(a, b):
    row = tl.program_id(0)
    b.store([row, 0], a.load([row, 0]))


@pytest.mark.parametrize("dtype,pad", [(dt, pad)
                                       for dt in (torch.float32, torch.float16, torch.bfloat16)
                                       for pad in ("zero", "nan")] + [(torch.int32, "zero")])
@pytest.mark.parametrize("sdnn", [False, True])
def test_descriptor_independent_bounds(dtype, sdnn, pad):
    # Reuse the specialization with new widths, values, base offsets and pitches.
    for j, (width, pitch, out_width) in enumerate([(109, 151, 128), (128, 162, 103), (1, 135, 128)]):
        src = (torch.arange(18 * pitch, dtype=torch.int32) % 37).to(dtype).reshape(18, pitch) + j
        ref = torch.full_like(src, -17)
        dst = ref.cuda()
        ref[:16, 2:2 + out_width] = float("nan") if pad == "nan" else 0
        valid = min(width, out_width)
        ref[:16, 2:2 + valid] = src[:16, 1:1 + valid]
        a = TensorDescriptor.from_tensor(src.cuda()[:16, 1:1 + width], [1, 128], pad)
        b = TensorDescriptor.from_tensor(dst[:16, 2:2 + out_width], [1, 128])
        with knobs.runtime.scope():
            knobs.runtime.disable_launch_fast_path = j == 1
            k = _copy[(16, )](a, b, is_sdnn=sdnn)
        assert k.metadata.is_sdnn == sdnn and k.metadata.expanded_descriptors
        torch.testing.assert_close(dst.cpu(), ref, atol=0, rtol=0, equal_nan=True)


@triton.jit
def _row_to_vector(a, b, read: tl.constexpr):
    r = tl.program_id(0)
    i = r * 128 + tl.arange(0, 128)
    if read:
        tl.store(b + i, tl.reshape(a.load([r, 0]), [128]))
    else:
        b.store([r, 0], tl.reshape(tl.load(a + i), [1, 128]))


@pytest.mark.parametrize("sdnn", [False, True])
@pytest.mark.parametrize("dtype", [torch.float32, torch.float16, torch.bfloat16])
@pytest.mark.parametrize("read", [False, True])
def test_descriptor_single_row_copy(sdnn, dtype, read):
    src = (torch.arange(18 * 151, dtype=torch.int32) % 41).to(dtype).reshape(18, 151)
    ref = torch.full_like(src, -99.)
    dst = ref.cuda()
    x = src.cuda()
    if read:
        arg = TensorDescriptor.from_tensor(x[:16, 1:110], [1, 128])
        ref.flatten()[:2048].view(16, 128)[:, :109] = src[:16, 1:110]
        ref.flatten()[:2048].view(16, 128)[:, 109:] = 0
        k = _row_to_vector[(16, )](arg, dst, True, is_sdnn=sdnn)
    else:
        arg = TensorDescriptor.from_tensor(dst[:16, 1:110], [1, 128])
        ref[:16, 1:110] = src.flatten()[:2048].view(16, 128)[:, :109]
        k = _row_to_vector[(16, )](x, arg, False, is_sdnn=sdnn)
    assert k.metadata.is_sdnn == sdnn and k.metadata.expanded_descriptors
    assert torch.equal(dst.cpu(), ref)


@triton.jit
def _nested(inputs, dst):
    i = tl.program_id(0) * 256 + tl.arange(0, 256)
    x = tl.load(inputs[0] + i)
    y = tl.load(inputs[1][0] + i)
    tl.store(dst + i, x + y)


@pytest.mark.parametrize("sdnn", [False, True])
@pytest.mark.parametrize("left,right", [
    (torch.float32, torch.float32),
    (torch.float16, torch.float16),
    (torch.bfloat16, torch.bfloat16),
    (torch.float32, torch.float16),
    (torch.float16, torch.float32),
    (torch.float32, torch.bfloat16),
    (torch.bfloat16, torch.float32),
    (torch.int32, torch.int32),
])
def test_nested_runtime_args(sdnn, left, right):
    for j in range(3):
        x = (torch.arange(512) % 33) + j
        a = x.to(left).cuda()
        b = (x + 2).to(right).cuda()
        y = torch.full_like(a, -80, dtype=torch.promote_types(left, right))
        with knobs.runtime.scope():
            knobs.runtime.disable_launch_fast_path = j == 1
            k = _nested[(2, )]((a, (b, 1)), y, is_sdnn=sdnn)
        assert k.metadata.is_sdnn == sdnn and getattr(k.run, "_bound_operands", None) is None
        assert torch.equal(y.cpu(), (2 * x + 2).to(y.dtype))
