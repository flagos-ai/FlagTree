from pathlib import Path

import torch
import triton
import triton.language as tl

from triton.experimental.tle.raw import dialect
import triton.experimental.tle.language.gpu as tle_gpu
import triton.experimental.tle.language.raw as tle_raw


@dialect(
    name="hip",
    file=Path(__file__).with_suffix(".hip"),
    extern_func_name="add_fragment",
    deferred=True,
)
def hip_add(*args, **kwargs):
    ...


@triton.jit
def add_kernel(
    x_ptr,
    y_ptr,
    output_ptr,
    n_elements,
    BLOCK_SIZE: tl.constexpr,
    LAYOUT: tl.constexpr,
):
    offsets = tl.program_id(0) * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)
    mask = offsets < n_elements
    # Both fragments must assign the same elements to each thread.
    x = tle_gpu.set_layout(tl.load(x_ptr + offsets, mask=mask, other=0.0), LAYOUT)
    y = tle_gpu.set_layout(tl.load(y_ptr + offsets, mask=mask, other=0.0), LAYOUT)
    result = tle_raw.call(hip_add, [tle_raw.fragment(x), tle_raw.fragment(y)], output_indices=[0])
    tl.store(output_ptr + offsets, result, mask=mask)


def add(x: torch.Tensor, y: torch.Tensor):
    assert x.device == y.device and x.shape == y.shape
    assert x.dtype == y.dtype == torch.float32
    assert x.is_contiguous() and y.is_contiguous()
    output = torch.empty_like(x)
    if x.numel() == 0:
        return output

    warp_size = torch.cuda.get_device_properties(x.device).warp_size
    num_warps = 256 // warp_size
    layout = tle_gpu.BlockEncoding(
        size_per_thread=[4],
        threads_per_warp=[warp_size],
        warps_per_cta=[num_warps],
        order=[0],
    )
    block_size = 1024
    grid = (triton.cdiv(x.numel(), block_size), )
    add_kernel[grid](x, y, output, x.numel(), BLOCK_SIZE=block_size, LAYOUT=layout, num_warps=num_warps)
    return output


if __name__ == "__main__":
    device = triton.runtime.driver.active.get_active_torch_device()
    torch.manual_seed(0)
    for size in (0, 1, 1023, 1024, 1025, 2048, 4099):
        x = torch.randn(size, device=device)
        y = torch.randn_like(x)
        torch.testing.assert_close(add(x, y), x + y)
    print("Vector addition correctness checks passed.")
