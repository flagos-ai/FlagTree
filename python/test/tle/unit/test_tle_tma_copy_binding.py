# Copyright 2026 FlagOS Contributors
# SPDX-License-Identifier: MIT
"""Keep existing builder call forms when adding an optional copy policy."""

import pytest
import triton
import triton.language as tl
import triton.experimental.tle.language as tle
from triton.experimental.tle.language.gpu import semantic as tle_semantic
from triton._filecheck import run_parser
from triton.backends.compiler import GPUTarget
from triton.language.core import builtin, _unwrap_if_constexpr


@builtin
def _copy_with_binding(descriptor, destination, logical_shape, policy, _semantic=None):
    offsets = [_semantic.to_tensor(0).handle for _ in destination.shape]
    memdesc = tle_semantic.get_memdesc(destination, _semantic)
    arguments = [descriptor.handle, memdesc, offsets, None, -1]
    if _unwrap_if_constexpr(logical_shape):
        arguments.append(list(destination.shape))
    if _unwrap_if_constexpr(policy):
        _semantic.builder.create_tma_copy(*arguments, eviction_policy=_semantic._str_to_eviction_policy(policy))
    else:
        _semantic.builder.create_tma_copy(*arguments)


@triton.jit
def _binding_kernel(logical_shape: tl.constexpr, policy: tl.constexpr):
    # Parser-only kernel: the address is never accessed on a device.
    pointer = tl.full((), 0, tl.uint64).to(tl.pointer_type(tl.uint8))
    shared = tle.gpu.alloc([8, 8], tl.float16, scope=tle.gpu.smem)
    descriptor = tle.gpu.reinterpret_tensor_map(pointer, shared)
    _copy_with_binding(descriptor, shared, logical_shape, policy)


@pytest.mark.skip_if_tle_unsupported("gpu.reinterpret_tensor_map")
@pytest.mark.parametrize("logical_shape", [False, True])
@pytest.mark.parametrize("policy", ["", "evict_first", "evict_last"])
def test_tma_copy_binding_preserves_call_forms(logical_shape, policy):
    module = run_parser(
        _binding_kernel,
        kwargs={"logical_shape": logical_shape, "policy": policy, "num_warps": 4},
        target=GPUTarget("cuda", 90, 32),
    )
    source = module.str_nodebug()
    assert source.count("ttg.tma_copy") == 1
    if policy:
        assert policy in source
    if logical_shape:
        assert "tle.logical_copy_shape = array<i64: 8, 8>" in source


@builtin
def _round_trip_with_binding(descriptor, shared, _semantic=None):
    offsets = [_semantic.to_tensor(0).handle for _ in shared.shape]
    memdesc = tle_semantic.get_memdesc(shared, _semantic)
    copy = _semantic.builder.create_tma_copy
    copy(descriptor.handle, memdesc, offsets, barrier=None, expect_bytes=-1, copy_shape=list(shared.shape))
    copy(memdesc, descriptor.handle, offsets)


@triton.jit
def _round_trip_kernel():
    pointer = tl.full((), 0, tl.uint64).to(tl.pointer_type(tl.uint8))
    shared = tle.gpu.alloc([2, 8, 8], tl.float16, scope=tle.gpu.smem).slot(1)
    descriptor = tle.gpu.reinterpret_tensor_map(pointer, shared)
    _round_trip_with_binding(descriptor, shared)


@pytest.mark.skip_if_tle_unsupported("gpu.reinterpret_tensor_map")
def test_tma_binding_keyword_load_and_three_argument_store():
    module = run_parser(_round_trip_kernel, kwargs={"num_warps": 4}, target=GPUTarget("cuda", 90, 32))
    load, store = [line for line in module.str_nodebug().splitlines() if "ttg.tma_copy" in line]
    assert "tle.logical_copy_shape = array<i64: 8, 8>" in load
    assert "!ttg.memdesc" in load and "!ttg.memdesc" in store
