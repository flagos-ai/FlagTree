"""warp_specialize with a constexpr ``device_mesh`` argument.
Regression cover for ``gpu/core.py``: the warp_specialize argument plumbing must
pass a ``constexpr(tle.device_mesh)`` into the outlined worker partitions.
Before the fix, the argument container was unwrapped with
``tl._unwrap_if_constexpr``, which rebuilds ``language.tuple`` values through
``tuple(values)`` and recomputes their type.  That turns ``constexpr(device_mesh)``
into a bare ``tle.device_mesh`` (no ``.type``), and the rebuild then fails with
``'device_mesh' object has no attribute 'type'``.  ``gpu/core.py`` now unwraps
with a type-preserving helper and re-wraps compile-time objects as constexpr.
The kernel here actually consumes the mesh inside both partitions
(``tle.shard_id(mesh, "cluster_x")``), so the constexpr mesh has to survive the
partition outline and also drives the cluster launch inferred from the mesh.
"""
import importlib.util

import torch
import triton
import triton.language as tl

if importlib.util.find_spec("triton.backends.enflame") is None:
    import triton_gcu.triton
from torch_gcu import transfer_to_gcu  # noqa: F401  (enables .gcu() on tensors)
import triton.experimental.tle.language as tle

BLOCK_SIZE = 64
NUM_STAGES = 1
CLUSTER_N = 2
DEVICE = triton.runtime.driver.active.get_active_torch_device()

# One cluster of CLUSTER_N CTAs along cluster_x; tle.shard_id infers cluster_dims
# (CLUSTER_N, 1, 1) from this mesh.
MESH_2X = tle.device_mesh({"block_cluster": [("cluster_x", CLUSTER_N)]})


@triton.jit
def _mesh_producer(x_ptr, writer, mesh: tl.constexpr, BLOCK: tl.constexpr):
    """Worker partition: resolve the cluster rank from the constexpr mesh, then load -> smem -> commit."""
    rank = tle.shard_id(mesh, "cluster_x")
    slot = writer.acquire(0)
    offs = rank * BLOCK + tl.arange(0, BLOCK)
    vals = tl.load(x_ptr + offs)
    tl.store(tle.gpu.local_ptr(slot.a, (tl.arange(0, BLOCK), )), vals)
    writer.commit(0)


@triton.jit
def _mesh_consumer(out_ptr, reader, mesh: tl.constexpr, BLOCK: tl.constexpr):
    """Default partition: wait -> load smem -> add 1 -> store, ranking through the same constexpr mesh."""
    rank = tle.shard_id(mesh, "cluster_x")
    result = reader.wait(0)
    vals = tl.load(tle.gpu.local_ptr(result.slot.a, (tl.arange(0, BLOCK), )))
    offs = rank * BLOCK + tl.arange(0, BLOCK)
    tl.store(out_ptr + offs, vals + 1.0)
    reader.release(0)


@triton.jit
def _ws_constexpr_mesh_kernel(x_ptr, out_ptr, mesh: tl.constexpr, BLOCK: tl.constexpr, NUM_STAGES: tl.constexpr):
    smem = tle.gpu.alloc(
        (NUM_STAGES, BLOCK),
        dtype=tl.float32,
        layout=None,
        scope=tle.gpu.smem,
        nv_mma_shared_layout=False,
    )
    p = tle.pipe(capacity=NUM_STAGES, a=smem)
    writer = p.writer()
    reader = p.reader()

    # The mesh travels as a constexpr argument into BOTH partitions, in the two
    # forms the frontend has to accept:
    #   - consumer: an explicit ``tl.constexpr(mesh)``;
    #   - producer: a bare ``mesh`` compile-time object, which ``_as_call_args``
    #     must re-wrap as constexpr instead of handing to flatten_values_to_ir
    #     (the old behaviour raised "'device_mesh' object has no attribute 'type'").
    tle.gpu.warp_specialize([
        (_mesh_consumer, (out_ptr, reader, tl.constexpr(mesh), tl.constexpr(BLOCK))),
        (_mesh_producer, (x_ptr, writer, mesh, tl.constexpr(BLOCK))),
    ], [1],  # worker_num_warps
                            [8],  # worker_num_regs
                            )


class TestTLEWarpSpecializeConstexprMesh:

    def test_constexpr_mesh_in_warp_specialize(self):
        numel = CLUSTER_N * BLOCK_SIZE
        x = torch.randn(numel, device=DEVICE, dtype=torch.float32)
        out = torch.empty_like(x)

        _ws_constexpr_mesh_kernel[(1, 1)](
            x,
            out,
            mesh=MESH_2X,
            BLOCK=BLOCK_SIZE,
            NUM_STAGES=NUM_STAGES,
            num_ctas=1,
            num_warps=4,
        )

        torch.testing.assert_close(out, x + 1.0, atol=1e-6, rtol=1e-6)

    def test_constexpr_mesh_nested_in_partition_tuple(self):
        """The constexpr mesh nested inside a partition argument tuple survives.

        This is the nested form of the regression above: both the default and
        the worker partition receive ``(constexpr(mesh), constexpr(<int/float>))``
        as a single tuple argument.  The argument normalizer must restore the
        constexpr leaves after unpacking, otherwise the default partition fails
        on ``.type`` and the worker partition on ``._flatten_ir``.
        """
        numel = CLUSTER_N * BLOCK_SIZE
        x = torch.randn(numel, device=DEVICE, dtype=torch.float32)
        out = torch.empty_like(x)

        _ws_constexpr_mesh_tuple_kernel[(1, 1)](
            x,
            out,
            mesh=MESH_2X,
            BLOCK=BLOCK_SIZE,
            NUM_STAGES=NUM_STAGES,
            num_ctas=1,
            num_warps=4,
        )

        torch.testing.assert_close(out, x + 1.0, atol=1e-6, rtol=1e-6)


@triton.jit
def _mesh_producer_tuple(x_ptr, writer, ctx, BLOCK: tl.constexpr):
    """Worker partition: unpack the mesh from a nested tuple argument."""
    mesh, base_rank = ctx
    rank = tle.shard_id(mesh, "cluster_x") + base_rank
    slot = writer.acquire(0)
    offs = rank * BLOCK + tl.arange(0, BLOCK)
    vals = tl.load(x_ptr + offs)
    tl.store(tle.gpu.local_ptr(slot.a, (tl.arange(0, BLOCK), )), vals)
    writer.commit(0)


@triton.jit
def _mesh_consumer_tuple(out_ptr, reader, ctx, BLOCK: tl.constexpr):
    """Default partition: unpack the mesh from a nested tuple argument."""
    mesh, addend = ctx
    rank = tle.shard_id(mesh, "cluster_x")
    result = reader.wait(0)
    vals = tl.load(tle.gpu.local_ptr(result.slot.a, (tl.arange(0, BLOCK), )))
    offs = rank * BLOCK + tl.arange(0, BLOCK)
    tl.store(out_ptr + offs, vals + addend)
    reader.release(0)


@triton.jit
def _ws_constexpr_mesh_tuple_kernel(x_ptr, out_ptr, mesh: tl.constexpr, BLOCK: tl.constexpr, NUM_STAGES: tl.constexpr):
    smem = tle.gpu.alloc(
        (NUM_STAGES, BLOCK),
        dtype=tl.float32,
        layout=None,
        scope=tle.gpu.smem,
        nv_mma_shared_layout=False,
    )
    p = tle.pipe(capacity=NUM_STAGES, a=smem)
    writer = p.writer()
    reader = p.reader()

    # Both partitions get the mesh as a *leaf* of a nested argument tuple, the
    # form that used to lose its constexpr wrapper during argument unwrapping.
    tle.gpu.warp_specialize([
        (_mesh_consumer_tuple, (out_ptr, reader, (tl.constexpr(mesh), tl.constexpr(1.0)), tl.constexpr(BLOCK))),
        (_mesh_producer_tuple, (x_ptr, writer, (tl.constexpr(mesh), tl.constexpr(0)), tl.constexpr(BLOCK))),
    ], [1],  # worker_num_warps
                            [8],  # worker_num_regs
                            )
