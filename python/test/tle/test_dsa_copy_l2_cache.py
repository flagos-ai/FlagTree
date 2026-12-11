"""Regression tests for the Ascend L2-disable cache modifier.

Run from the FlagTree repository root after rebuilding or reinstalling FlagTree::

    python -m pytest -q python/test/tle/test_dsa_copy_l2_cache.py

To test directly against the existing local build tree::

    cmake --build build/cmake.linux-aarch64-cpython-3.11 --target triton -j 8
    PYTHONPATH=build/lib.linux-aarch64-cpython-311 \
        python -m pytest -q python/test/tle/test_dsa_copy_l2_cache.py

The tests only build the kernels in-process and do not require an available NPU.
"""

import re

import pytest
import triton
import triton.experimental.tle as tle
import triton.language as tl

from triton.compiler.compiler import ASTSource
from triton.compiler.code_generator import ast_to_ttir
from triton._C.libtriton import ir, tle as tle_ir
from triton._C.libtriton.ascend import ir as ascend_ir, passes


class Options:
    num_warps = 4
    num_stages = 3
    num_ctas = 1
    cluster_dims = (1, 1, 1)
    enable_fp_fusion = True
    debug = False


def build_module(kernel, signature=None):
    # {} is a kernel without arguments; only None means "one pointer argument named src".
    src = ASTSource(kernel, {"src": "*fp32"} if signature is None else signature, {})
    context = ir.context()
    ir.load_dialects(context)
    tle_ir.load_dialects(context)
    # tle.dsa.* emits tile.* ops; load that dialect the way tle_compile does.
    if hasattr(tle_ir, "dsa_ir"):
        tle_ir.dsa_ir.load_tile_dialects(context)
    ascend_ir.load_dialects(context)
    return ast_to_ttir(kernel, src, context, Options(), {}, {}), context


def compile_kernel(kernel, signature=None):
    module, _ = build_module(kernel, signature)
    return str(module)


def lower_commonir_to_hivm(kernel, signature=None):
    """The module after CommonIRToHIVM, the pass that lowers the tile.* ops of tle.dsa.*."""
    module, context = build_module(kernel, signature)
    pm = ir.pass_manager(context)
    passes.ttir.add_commonir_to_hivm(pm)
    pm.run(module)
    return str(module)


@triton.jit
def copy_default(src):
    offsets = tl.arange(0, 128)
    dst = tle.dsa.alloc([128], dtype=tl.float32, mem_addr_space=tle.dsa.ascend.UB)
    tle.dsa.copy(src + offsets, dst, [128])


@triton.jit
def copy_disable_l2(src):
    offsets = tl.arange(0, 128)
    dst = tle.dsa.alloc([128], dtype=tl.float32, mem_addr_space=tle.dsa.ascend.UB)
    tle.dsa.copy(src + offsets, dst, [128], cache_modifier=".l2_disable")


@triton.jit
def load_store_disable_l2(src, dst):
    offsets = tl.arange(0, 128)
    value = tl.load(src + offsets, cache_modifier=".l2_disable")
    tl.store(dst + offsets, value, cache_modifier=".l2_disable")


@triton.jit
def store_disable_l2(dst):
    offsets = tl.arange(0, 128)
    src = tle.dsa.alloc([128], dtype=tl.float32, mem_addr_space=tle.dsa.ascend.UB)
    tle.dsa.copy(src, dst + offsets, [128], cache_modifier=".l2_disable")


@triton.jit
def copy_invalid_modifier(src):
    offsets = tl.arange(0, 128)
    dst = tle.dsa.alloc([128], dtype=tl.float32, mem_addr_space=tle.dsa.ascend.UB)
    tle.dsa.copy(src + offsets, dst, [128], cache_modifier=".invalid")


@triton.jit
def copy_scalar_pointer(src, dst):
    ub = tle.dsa.alloc([128], dtype=tl.float32, mem_addr_space=tle.dsa.ascend.UB)
    tle.dsa.copy(src, ub, [128], cache_modifier=".l2_disable")
    tle.dsa.copy(ub, dst, [128], cache_modifier=".l2_disable")


@triton.jit
def copy_ub_to_ub():
    src = tle.dsa.alloc([128], dtype=tl.float32, mem_addr_space=tle.dsa.ascend.UB)
    dst = tle.dsa.alloc([128], dtype=tl.float32, mem_addr_space=tle.dsa.ascend.UB)
    tle.dsa.copy(src, dst, [128], cache_modifier=".l2_disable")


def test_dsa_copy_l2_cache_mode_attribute():
    default_ir = compile_kernel(copy_default)
    disable_ir = compile_kernel(copy_disable_l2)

    assert "l2_cache_mode" not in default_ir
    assert "l2_cache_mode = 4 : i32" in disable_ir


def test_load_store_l2_cache_modifier():
    module = compile_kernel(load_store_disable_l2, {"src": "*fp32", "dst": "*fp32"})

    assert module.count("cacheModifier = l2_disable") == 2


def test_dsa_copy_l2_cache_mode_reaches_the_triton_load_store():
    # A copy whose GM side is a block of pointers becomes a tt.load / tt.store that
    # carries the same modifier, so it continues on the path of tl.load / tl.store.
    load = lower_commonir_to_hivm(copy_disable_l2)
    store = lower_commonir_to_hivm(store_disable_l2, {"dst": "*fp32"})
    default = lower_commonir_to_hivm(copy_default)

    assert "tile.copy" not in load and "tile.copy" not in store
    assert re.search(r"tt\.load .*cacheModifier = l2_disable", load)
    assert re.search(r"tt\.store .*cacheModifier = l2_disable", store)
    assert "l2_cache_mode" not in load and "l2_cache_mode" not in store
    assert "l2_disable" not in default and "l2_cache_mode" not in default


def test_dsa_copy_l2_cache_mode_is_forwarded_only_to_a_transfer_with_a_gm_endpoint():
    # The other forms of tile.copy: a scalar pointer as the GM side becomes a memref.copy
    # (GM to on-chip) or an hivm.hir.copy (on-chip to GM) that carries the mode; a copy
    # between two on-chip buffers does not get it.
    pointers = lower_commonir_to_hivm(copy_scalar_pointer, {"src": "*fp32", "dst": "*fp32"})
    load = re.search(
        r"memref\.copy .* \{l2_cache_mode = 4 : i32\} : memref<\?xf32, #hivm\.address_space<gm>> "
        r"to memref<128xf32, #hivm\.address_space<ub>>",
        pointers,
    )
    store = re.search(
        r"hivm\.hir\.copy ins\(.*address_space<ub>>\) outs\(.*address_space<gm>>\) "
        r"\{l2_cache_mode = 4 : i32\}",
        pointers,
    )

    assert load and store
    assert "tile.copy" not in pointers

    local = lower_commonir_to_hivm(copy_ub_to_ub, {})
    assert "hivm.hir.copy" in local
    assert "l2_cache_mode" not in local


def test_dsa_copy_rejects_invalid_cache_modifier():
    with pytest.raises(Exception, match=r"Cache modifier \.invalid not supported"):
        compile_kernel(copy_invalid_modifier)
