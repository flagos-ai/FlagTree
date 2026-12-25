import functools

import pytest

import triton.experimental.tle as tle
from triton.experimental.tle.language import semantic

if tle.backends.BACKEND != "ascend":
    pytest.skip("requires the Ascend backend", allow_module_level=True)


@pytest.mark.parametrize("name", sorted(tle.get_supported_primitives()))
def test_ascend_primitive_callable(name):
    if name.startswith("pipe."):
        _, endpoint, *methods = name.split(".")
        owner = getattr(tle.dsa.ascend, f"pipe_{endpoint}") if methods else tle.dsa.ascend.pipe_value
        primitive = getattr(owner, methods[0] if methods else endpoint)
    else:
        primitive = tle.language if name in ("load", "range", "raw.call") else tle
        for attr in name.split("."):
            primitive = getattr(primitive, attr)
    assert callable(primitive)
    assert tle.primitive_name(primitive) == name
    assert tle.is_tle_supported(primitive)
    tle.require_tle(f"tle.{name}")


@pytest.mark.parametrize("names", [
    ("dsa.tile_set_flag", "dsa.tile_wait_flag", "raw.call"),
    ("dsa.tile_alloc", "dsa.tile_copy", "dsa.tile_subview", "dsa.tile_to_tensor", "dsa.tile_pipe_barrier",
     "dsa.tile_gm_offset", "dsa.tile_cube_wait"),
    ("scope", "dsa.ascend.sync_block_wait", "dsa.ascend.sync_block_set", "dsa.ascend.sync_block_all",
     "dsa.ascend.sub_vec_id", "dsa.alloc", "dsa.copy", "dsa.extract_slice", "dsa.hint", "dsa.subview", "dsa.to_tensor"),
    ("make_partition_view", "make_strided_view", "make_gather_scatter_view", "tile_load", "tile_store"),
    ("dsa.ascend.raw", "dsa.ascend.rint", "dsa.ascend.compile_hint", "dsa.ascend.multibuffer",
     "dsa.ascend.sub_vec_num"),
    ("dsa.ascend.pipe_scheduler", "dsa.ascend.run_pipe"),
    ("remote", "distributed_barrier"),
    ("dsa.ascend.swizzle2d_Nz", "dsa.ascend.gemm_swizzle2d_Nz", "dsa.ascend.consume_token", "dsa.ascend.shmem_put_nbi",
     "dsa.ascend.shmem_get_nbi"),
    tle.backends.ops(),
])
def test_ascend_primitive_groups(names):
    assert tle.is_tle_supported(names)


def test_ascend_primitive_aliases():
    assert tle.is_tle_supported(("tle.dsa.tile_set_flag", "triton.experimental.tle.language.dsa.core.tile_wait_flag",
                                 "language.raw.call", tle.dsa.ascend.sync_block_wait))


@pytest.mark.parametrize("name", ["block.sync", "raw.call_smem", "gpu.alloc", "dsa.ascend.unknown"])
def test_ascend_unsupported_primitive(name):
    assert not tle.is_tle_supported(("dsa.alloc", name))
    with pytest.raises(tle.TLEUnsupportedPrimitiveError, match=name):
        tle.require_tle(name)


def test_ascend_unlowered_cube_launch():
    assert tle.primitive_name(tle.dsa.tile_cube_launch) == "dsa.tile_cube_launch"
    assert not tle.is_tle_supported(tle.dsa.tile_cube_launch)


def test_ascend_rejects_unregistered_callable():

    def sync_block_set():
        pass

    with pytest.raises(ValueError):
        tle.is_tle_supported(sync_block_set)


@functools.wraps(tle.dsa.tile_set_flag)
def _wrapped_tile_set_flag():
    pass


@functools.wraps(tle.dsa.ascend.rint)
def _wrapped_rint():
    pass


@pytest.mark.parametrize("primitive", [
    semantic.tile_load,
    tle.dsa.semantic.tile_alloc,
    _wrapped_tile_set_flag,
    _wrapped_rint,
    tle.language.gpu.scope,
])
@pytest.mark.parametrize("resolve", [tle.primitive_name, tle.is_tle_supported])
def test_ascend_rejects_non_public_callable(primitive, resolve):
    with pytest.raises(ValueError):
        resolve(primitive)
