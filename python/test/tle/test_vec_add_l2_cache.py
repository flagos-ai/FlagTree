# Copyright 2026- Xcoresigma Technology Co., Ltd
import torch
import torch_npu  # noqa
import pytest
import triton
import triton.language as tl
import triton.experimental.tle as tle


@triton.jit
def add_kernel_l2_disable(x_ptr,  # *Pointer* to first input vector.
                          y_ptr,  # *Pointer* to second input vector.
                          output_ptr,  # *Pointer* to output vector.
                          n_elements,  # Size of the vector.
                          BLOCK_SIZE: tl.constexpr,  # Number of elements each program should process.
                          ):
    pid = tl.program_id(axis=0)
    block_start = pid * BLOCK_SIZE
    offsets = block_start + tl.arange(0, BLOCK_SIZE)

    a_ub = tle.dsa.alloc([BLOCK_SIZE], dtype=tl.float32, mem_addr_space=tle.dsa.ascend.UB)
    b_ub = tle.dsa.alloc([BLOCK_SIZE], dtype=tl.float32, mem_addr_space=tle.dsa.ascend.UB)
    c_ub = tle.dsa.alloc([BLOCK_SIZE], dtype=tl.float32, mem_addr_space=tle.dsa.ascend.UB)

    tail_size = tl.minimum(n_elements - block_start, BLOCK_SIZE)

    # Loads and the store all bypass L2.
    tle.dsa.copy(x_ptr + offsets, a_ub, [tail_size], cache_modifier=".l2_disable")
    tle.dsa.copy(y_ptr + offsets, b_ub, [tail_size], cache_modifier=".l2_disable")

    tle.dsa.add(a_ub, b_ub, c_ub)
    tle.dsa.copy(c_ub, output_ptr + offsets, [tail_size], cache_modifier=".l2_disable")


def custom_func(x: torch.Tensor, y: torch.Tensor):
    output = torch.empty_like(x)
    n_elements = output.numel()
    grid = lambda meta: (triton.cdiv(n_elements, meta['BLOCK_SIZE']), )
    add_kernel_l2_disable[grid](x, y, output, n_elements, BLOCK_SIZE=128)
    return output


def test_add_l2_disable():
    torch.manual_seed(0)
    size = 1024
    x = torch.rand(size, dtype=torch.float).npu()
    y = torch.rand(size, dtype=torch.float).npu()
    output_triton = custom_func(x, y)

    torch.testing.assert_close(output_triton, x + y)


@triton.jit
def add_kernel_load_store_l2_disable(x_ptr,  # *Pointer* to first input vector.
                                     y_ptr,  # *Pointer* to second input vector.
                                     output_ptr,  # *Pointer* to output vector.
                                     n_elements,  # Size of the vector.
                                     BLOCK_SIZE: tl.constexpr,  # Number of elements each program should process.
                                     BYPASS_STORE: tl.constexpr):  # Whether the store bypasses L2 too.
    pid = tl.program_id(axis=0)
    block_start = pid * BLOCK_SIZE
    offsets = block_start + tl.arange(0, BLOCK_SIZE)
    mask = offsets < n_elements

    # The input loads bypass L2.
    x = tl.load(x_ptr + offsets, mask=mask, other=0.0, cache_modifier=".l2_disable")
    y = tl.load(y_ptr + offsets, mask=mask, other=0.0, cache_modifier=".l2_disable")
    value = x + y
    if BYPASS_STORE:
        tl.store(output_ptr + offsets, value, mask=mask, cache_modifier=".l2_disable")
    else:
        tl.store(output_ptr + offsets, value, mask=mask)


def run_add_load_store(x: torch.Tensor, y: torch.Tensor, bypass_store: bool):
    output = torch.empty_like(x)
    n_elements = output.numel()
    grid = lambda meta: (triton.cdiv(n_elements, meta['BLOCK_SIZE']), )
    add_kernel_load_store_l2_disable[grid](x, y, output, n_elements, BLOCK_SIZE=128, BYPASS_STORE=bypass_store)
    return output


@pytest.mark.parametrize("bypass_store", [False, True])
def test_add_load_store_l2_disable(bypass_store: bool):
    torch.manual_seed(0)
    # Not a multiple of BLOCK_SIZE, so the last program runs with a mask.
    size = 1000
    x = torch.rand(size, dtype=torch.float).npu()
    y = torch.rand(size, dtype=torch.float).npu()
    output_triton = run_add_load_store(x, y, bypass_store)

    torch.testing.assert_close(output_triton, x + y)


if __name__ == "__main__":
    test_add_l2_disable()
    test_add_load_store_l2_disable(False)
    test_add_load_store_l2_disable(True)
