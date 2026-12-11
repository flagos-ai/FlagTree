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

    def test_mixed_constexpr_mesh_and_runtime_leaf_in_partition_tuple(self):
        """A constexpr mesh leaf survives next to a runtime tuple leaf.

        Regression for ``mesh, offset = ctx`` on the mixed tuple
        ``(tl.constexpr(mesh), tl.program_id(0))``: the assignment sanitizer
        used to unwrap the constexpr mesh leaf and hand the host object to
        ``to_tensor``, so both the default and worker partitions failed while
        unpacking.  The mesh must stay a constexpr leaf while the sibling
        ``program_id(0)`` stays a runtime tensor.

        ``program_id(0)`` is the CTA's rank inside the cluster launch, the same
        value ``tle.shard_id(mesh, "cluster_x")`` resolves, so the producer must
        not add it to the shard rank (that double-counts and reads past the
        tensor).  The default partition instead folds it into the stored value,
        which also verifies the runtime leaf crossed the partition boundary with
        the right value: the CTA of rank r writes ``x + 1 + r`` into its half.
        """
        numel = CLUSTER_N * BLOCK_SIZE
        x = torch.randn(numel, device=DEVICE, dtype=torch.float32)
        out = torch.empty_like(x)

        _ws_mixed_constexpr_mesh_tuple_kernel[(1, 1)](
            x,
            out,
            mesh=MESH_2X,
            BLOCK=BLOCK_SIZE,
            NUM_STAGES=NUM_STAGES,
            num_ctas=1,
            num_warps=4,
        )

        # The default partition adds the CTA's cluster rank to every element of
        # its half, so the expected value grows by one across the cluster.
        ranks = torch.arange(numel, device=DEVICE, dtype=torch.float32) // BLOCK_SIZE
        torch.testing.assert_close(out, x + 1.0 + ranks, atol=1e-6, rtol=1e-6)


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


@triton.jit
def _mesh_producer_mixed_tuple(x_ptr, writer, ctx, BLOCK: tl.constexpr):
    """Worker partition: unpack a constexpr mesh next to a runtime tensor leaf."""
    mesh, base_rank = ctx
    # ``base_rank`` is the CTA's cluster rank, the same coordinate shard_id
    # resolves; adding it here would double-count the rank and read past the
    # tensor.  It only has to survive unpacking, keeping the tuple mixed.
    rank = tle.shard_id(mesh, "cluster_x")
    slot = writer.acquire(0)
    offs = rank * BLOCK + tl.arange(0, BLOCK)
    vals = tl.load(x_ptr + offs)
    tl.store(tle.gpu.local_ptr(slot.a, (tl.arange(0, BLOCK), )), vals)
    writer.commit(0)


@triton.jit
def _mesh_consumer_mixed_tuple(out_ptr, reader, ctx, BLOCK: tl.constexpr):
    """Default partition: unpack a constexpr mesh next to a runtime tensor leaf."""
    mesh, addend = ctx
    # ``addend`` is the picked-up CTA rank; folding it into the payload checks
    # that the runtime leaf crossed the partition boundary with its value.
    rank = tle.shard_id(mesh, "cluster_x")
    result = reader.wait(0)
    vals = tl.load(tle.gpu.local_ptr(result.slot.a, (tl.arange(0, BLOCK), )))
    offs = rank * BLOCK + tl.arange(0, BLOCK)
    tl.store(out_ptr + offs, vals + (addend + 1.0))
    reader.release(0)


@triton.jit
def _ws_mixed_constexpr_mesh_tuple_kernel(x_ptr, out_ptr, mesh: tl.constexpr, BLOCK: tl.constexpr,
                                          NUM_STAGES: tl.constexpr):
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

    # The mesh leaf stays compile-time while ``program_id(0)`` is a runtime
    # tensor, so the argument is a *mixed* tuple.  Unpacking it in either
    # partition (``mesh, offset = ctx``) must preserve the constexpr mesh leaf.
    # ``program_id(0)`` is the CTA's cluster rank: the worker only unpacks it,
    # while the default partition adds it to the payload (hence x + 1 + rank).
    tle.gpu.warp_specialize([
        (_mesh_consumer_mixed_tuple, (out_ptr, reader, (tl.constexpr(mesh), tl.program_id(0)), tl.constexpr(BLOCK))),
        (_mesh_producer_mixed_tuple, (x_ptr, writer, (tl.constexpr(mesh), tl.program_id(0)), tl.constexpr(BLOCK))),
    ], [1],  # worker_num_warps
                            [8],  # worker_num_regs
                            )
