# flagtree tle
"""Minimal cluster-scope-pipe dot with the dual-remote (A/B) DSM layout.

Four CTAs cooperate on ONE GEMM C = A @ B over a 2x2 cluster:

    cluster_dims = (2, 2, 1)   # (cluster_x = N axis, cluster_y = M axis)
    grid         = (1, 1)      # one CLUSTER -> 4 CTAs; program_id(0/1) in {0,1}

Operand sharing (exactly the prodlaunch topology, shrunk to 2x2):

    * LEFT  operand A is shared along cluster_y : the A row-block depends only
      on the M-rank, so the CLUSTER_N CTAs that differ only in cluster_x (same
      rank_y) all read the SAME a_buf copy, remote(a_buf, rank_y).
    * RIGHT operand B is shared along cluster_x : the B col-block depends only
      on the N-rank, so the CLUSTER_M CTAs that differ only in cluster_y (same
      rank_x) all read the SAME b_buf copy, remote(b_buf, rank_x).

Every CTA owns one output tile C[M-pos = rank_y, N-pos = rank_x]; the four
tiles together are the full 2x2 output block, so the four CTAs cooperate to
compute the dot.

    CTA(rank_x, rank_y) = A rows [rank_y*BM, ..)  @  B cols [rank_x*BN, ..)

Pipe structure (one producer CTA per pipe, mirroring prodlaunch) -- 4 slabs in
a 2x2 cluster means 2 A slabs + 2 B slabs and exactly 4 loader roles, i.e. every
CTA is the producer for exactly one slab and nobody idles:

    hw_linear = rank_x + rank_y * CLUSTER_N          (= program_id linear, 0..3)
    .-------------------------------------------------------------.
    | hw_linear | producer role        | drives pipe | writes shard|
    |-----------+----------------------+-------------+-------------|
    |    0      | A loader, slab 0     | a_pipe "a0" | a_buf <- 0  |
    |    1      | A loader, slab 1     | a_pipe "a1" | a_buf <- 1  |
    |    2      | B loader, slab 0     | b_pipe "b0" | b_buf <- 0  |
    |    3      | B loader, slab 1     | b_pipe "b1" | b_buf <- 1  |
    '-------------------------------------------------------------'
    (A slab s lives in linear-shard-s's a_buf, read as remote(a_buf, s);
     B slab c lives in linear-shard-c's b_buf, read as remote(b_buf, c).
     a_buf and b_buf are different buffers, so slabs 0/1 reusing shards 0/1 is
     fine -- same trick as prodlaunch.)

Consumer (every CTA): selects a_pipe[rank_y] and b_pipe[rank_x], waits both,
remote-reads A row-block rank_y and B col-block rank_x, does acc = dot(a, b),
releases both.

Warp budget: 4 compute subthreads (default partition, num_warps=4) + 1
data-movement subthread (one worker partition, worker_num_warps=[1]) ->
ThreadDim 5, matching the prodlaunch file's "4 compute + 1 producer".

Status: a structural 2x2 reduction of
test_tle_cluster_pipe_dot_gcu_prodlaunch.py; not run here (no GCU device in the
dev environment).
"""

import torch
from torch_gcu import transfer_to_gcu  # noqa: F401  (enables GCU tensors)
import triton
import triton.language as tl
import triton.experimental.tle.language as tle

# cluster_x = N axis (2), cluster_y = M axis (2) -> cluster_dims (2,2,1), 4 CTAs.
BLOCK_CLUSTER_MESH_2X2 = tle.device_mesh({"block_cluster": [("cluster_x", 2), ("cluster_y", 2)]})


# ===========================================================================
# Producer (worker partition, 1 warp): one loader role per CTA.
#   hw_linear <  CLUSTER_M -> A loader for slab hw_linear
#   hw_linear >= CLUSTER_M -> B loader for slab hw_linear - CLUSTER_M
# ===========================================================================
@triton.jit
def _min_producer(
    a_ptr,
    b_ptr,
    a_w0,
    a_w1,
    b_w0,
    b_w1,
    M,
    N,
    K,
    stride_am,
    stride_ak,
    stride_bk,
    stride_bn,
    rank_x,
    rank_y,
    hw_linear,
    mesh: tl.constexpr,
    BLOCK_SIZE_M: tl.constexpr,
    BLOCK_SIZE_N: tl.constexpr,
    BLOCK_SIZE_K: tl.constexpr,
    CLUSTER_M: tl.constexpr,
    CLUSTER_N: tl.constexpr,
    K_LOOP: tl.constexpr,
):
    a_rows_full = tl.broadcast_to(tl.arange(0, BLOCK_SIZE_M)[:, None], (BLOCK_SIZE_M, BLOCK_SIZE_K))
    a_cols_full = tl.broadcast_to(tl.arange(0, BLOCK_SIZE_K)[None, :], (BLOCK_SIZE_M, BLOCK_SIZE_K))
    b_rows_full = tl.broadcast_to(tl.arange(0, BLOCK_SIZE_K)[:, None], (BLOCK_SIZE_K, BLOCK_SIZE_N))
    b_cols_full = tl.broadcast_to(tl.arange(0, BLOCK_SIZE_N)[None, :], (BLOCK_SIZE_K, BLOCK_SIZE_N))

    offs_k = tl.arange(0, BLOCK_SIZE_K)

    for t in range(0, K_LOOP):
        k0 = t * BLOCK_SIZE_K

        if hw_linear < CLUSTER_M:
            # ----- A loader: slab = this CTA's M-position (== hw_linear) -----
            a_row = hw_linear  # runtime slab index -> tle.remote shard
            if hw_linear == 0:
                a_slot = a_w0.acquire(t)
            else:
                a_slot = a_w1.acquire(t)

            a_load_offs_m = a_row * BLOCK_SIZE_M + tl.arange(0, BLOCK_SIZE_M)
            a_ptrs = a_ptr + a_load_offs_m[:, None] * stride_am + (k0 + offs_k)[None, :] * stride_ak
            a_mask = (a_load_offs_m[:, None] < M) & ((k0 + offs_k)[None, :] < K)
            a_tile = tl.load(a_ptrs, mask=a_mask, other=0.0)

            # A slab a_row lives in linear-shard-a_row's a_buf; consumers at
            # rank_y == a_row read remote(a_buf, a_row).
            a_target = tle.remote(a_slot.a_buf, a_row, scope=mesh)
            tl.store(tle.gpu.local_ptr(a_target, (a_rows_full, a_cols_full)), a_tile, mask=a_mask)

            if hw_linear == 0:
                a_w0.commit(t)
            else:
                a_w1.commit(t)
        else:
            # ----- B loader: slab = this CTA's N-position (== hw_linear -M) ---
            b_col = hw_linear - CLUSTER_M  # runtime slab index
            if hw_linear == CLUSTER_M:
                b_slot = b_w0.acquire(t)
            else:
                b_slot = b_w1.acquire(t)

            b_load_offs_n = b_col * BLOCK_SIZE_N + tl.arange(0, BLOCK_SIZE_N)
            b_ptrs = b_ptr + (k0 + offs_k)[:, None] * stride_bk + b_load_offs_n[None, :] * stride_bn
            b_mask = ((k0 + offs_k)[:, None] < K) & (b_load_offs_n[None, :] < N)
            b_tile = tl.load(b_ptrs, mask=b_mask, other=0.0)

            # B slab b_col lives in linear-shard-b_col's b_buf; consumers at
            # rank_x == b_col read remote(b_buf, b_col).
            b_target = tle.remote(b_slot.b_buf, b_col, scope=mesh)
            tl.store(tle.gpu.local_ptr(b_target, (b_rows_full, b_cols_full)), b_tile, mask=b_mask)

            if hw_linear == CLUSTER_M:
                b_w0.commit(t)
            else:
                b_w1.commit(t)


# ===========================================================================
# Consumer (default partition, 4 warps): every CTA computes its own output tile
# from the A row-block shared along cluster_y and the B col-block along cluster_x.
# ===========================================================================
@triton.jit
def _min_consumer(
    c_ptr,
    a_r0,
    a_r1,
    b_r0,
    b_r1,
    M,
    N,
    stride_cm,
    stride_cn,
    rank_x,
    rank_y,
    mesh: tl.constexpr,
    BLOCK_SIZE_M: tl.constexpr,
    BLOCK_SIZE_N: tl.constexpr,
    BLOCK_SIZE_K: tl.constexpr,
    K_LOOP: tl.constexpr,
):
    a_rows_full = tl.broadcast_to(tl.arange(0, BLOCK_SIZE_M)[:, None], (BLOCK_SIZE_M, BLOCK_SIZE_K))
    a_cols_full = tl.broadcast_to(tl.arange(0, BLOCK_SIZE_K)[None, :], (BLOCK_SIZE_M, BLOCK_SIZE_K))
    b_rows_full = tl.broadcast_to(tl.arange(0, BLOCK_SIZE_K)[:, None], (BLOCK_SIZE_K, BLOCK_SIZE_N))
    b_cols_full = tl.broadcast_to(tl.arange(0, BLOCK_SIZE_N)[None, :], (BLOCK_SIZE_K, BLOCK_SIZE_N))

    acc = tl.zeros((BLOCK_SIZE_M, BLOCK_SIZE_N), dtype=tl.float32)

    for t in range(0, K_LOOP):
        # Pick the A pipe by this CTA's M-rank and the B pipe by its N-rank (the
        # prodlaunch: a_pipe by cluster_y, b_pipe by cluster_x).  The pipe
        # ENDPOINT embeds the pipe name and cannot cross the branch, but the wait
        # RESULT can (same buffer/dtype/layout), so only a_result/b_result escape.
        if rank_y == 0:
            a_result = a_r0.wait(t)
        else:
            a_result = a_r1.wait(t)

        if rank_x == 0:
            b_result = b_r0.wait(t)
        else:
            b_result = b_r1.wait(t)

        # Remote-read the A row-block shared along cluster_y and the B col-block
        # shared along cluster_x.  This is the CTA<->CTA cooperation.
        a_read = tle.remote(a_result.slot.a_buf, rank_y, scope=mesh)
        a = tl.load(tle.gpu.local_ptr(a_read, (a_rows_full, a_cols_full)))

        b_read = tle.remote(b_result.slot.b_buf, rank_x, scope=mesh)
        b = tl.load(tle.gpu.local_ptr(b_read, (b_rows_full, b_cols_full)))

        acc = tl.dot(a, b, acc)

        if rank_y == 0:
            a_r0.release(t)
        else:
            a_r1.release(t)

        if rank_x == 0:
            b_r0.release(t)
        else:
            b_r1.release(t)

    # Store this CTA's output tile at (M-position = pid1, N-position = pid0).
    offs_m = tl.program_id(1) * BLOCK_SIZE_M + tl.arange(0, BLOCK_SIZE_M)
    offs_n = tl.program_id(0) * BLOCK_SIZE_N + tl.arange(0, BLOCK_SIZE_N)
    c_ptrs = c_ptr + offs_m[:, None] * stride_cm + offs_n[None, :] * stride_cn
    c_mask = (offs_m[:, None] < M) & (offs_n[None, :] < N)
    tl.store(c_ptrs, acc.to(c_ptr.dtype.element_ty), mask=c_mask)


@triton.jit
def _min_kernel(
    a_ptr,
    b_ptr,
    c_ptr,
    M,
    N,
    K,
    stride_am,
    stride_ak,
    stride_bk,
    stride_bn,
    stride_cm,
    stride_cn,
    mesh: tl.constexpr,
    BLOCK_SIZE_M: tl.constexpr,
    BLOCK_SIZE_N: tl.constexpr,
    BLOCK_SIZE_K: tl.constexpr,
    CLUSTER_M: tl.constexpr,
    CLUSTER_N: tl.constexpr,
    K_LOOP: tl.constexpr,
    NUM_STAGES: tl.constexpr,
):
    # program_id(0) = N axis, program_id(1) = M axis; grid=(1,1) -> 4 CTAs.
    rank_x = tl.program_id(0) % CLUSTER_N  # N-axis rank, [0, CLUSTER_N)
    rank_y = tl.program_id(1) % CLUSTER_M  # M-axis rank, [0, CLUSTER_M)
    hw_linear = rank_x + rank_y * CLUSTER_N

    # One A buffer + one B buffer per CTA (DSM).  A slabs are sharded along
    # cluster_y, B slabs along cluster_x; per-slab selection is done with
    # tle.remote + local_ptr, not by allocating one buffer per slab.
    a_buf = tle.gpu.alloc([NUM_STAGES, BLOCK_SIZE_M, BLOCK_SIZE_K], dtype=tl.float16, layout=None, scope=tle.gpu.smem,
                          nv_mma_shared_layout=False)
    b_buf = tle.gpu.alloc([NUM_STAGES, BLOCK_SIZE_K, BLOCK_SIZE_N], dtype=tl.float16, layout=None, scope=tle.gpu.smem,
                          nv_mma_shared_layout=False)

    # 2 A pipes (one per M-rank) + 2 B pipes (one per N-rank).  The NAME keeps the
    # same-buffer pipes distinct; each is produced by exactly one CTA.
    a_pipe0 = tle.pipe(capacity=NUM_STAGES, scope="cluster", name="a0", a_buf=a_buf)
    a_pipe1 = tle.pipe(capacity=NUM_STAGES, scope="cluster", name="a1", a_buf=a_buf)
    b_pipe0 = tle.pipe(capacity=NUM_STAGES, scope="cluster", name="b0", b_buf=b_buf)
    b_pipe1 = tle.pipe(capacity=NUM_STAGES, scope="cluster", name="b1", b_buf=b_buf)

    a_w0, a_w1 = a_pipe0.writer(), a_pipe1.writer()
    b_w0, b_w1 = b_pipe0.writer(), b_pipe1.writer()
    a_r0, a_r1 = a_pipe0.reader(), a_pipe1.reader()
    b_r0, b_r1 = b_pipe0.reader(), b_pipe1.reader()

    tle.gpu.warp_specialize(
        [
            # Default partition: 4 compute warps.
            (_min_consumer, (
                c_ptr,
                a_r0,
                a_r1,
                b_r0,
                b_r1,
                M,
                N,
                stride_cm,
                stride_cn,
                rank_x,
                rank_y,
                tl.constexpr(mesh),
                tl.constexpr(BLOCK_SIZE_M),
                tl.constexpr(BLOCK_SIZE_N),
                tl.constexpr(BLOCK_SIZE_K),
                tl.constexpr(K_LOOP),
            )),
            # Worker partition: 1 data-movement warp.
            (_min_producer, (
                a_ptr,
                b_ptr,
                a_w0,
                a_w1,
                b_w0,
                b_w1,
                M,
                N,
                K,
                stride_am,
                stride_ak,
                stride_bk,
                stride_bn,
                rank_x,
                rank_y,
                hw_linear,
                tl.constexpr(mesh),
                tl.constexpr(BLOCK_SIZE_M),
                tl.constexpr(BLOCK_SIZE_N),
                tl.constexpr(BLOCK_SIZE_K),
                tl.constexpr(CLUSTER_M),
                tl.constexpr(CLUSTER_N),
                tl.constexpr(K_LOOP),
            )),
        ],
        [1],  # worker_num_warps -> 4 compute + 1 producer = ThreadDim 5
        [8],
    )


class TestTLEClusterPipeDotMinimal:

    def test_four_cta_cluster_pipe_dot(self):
        """4 CTAs (2x2 cluster) cooperate on C = A @ B: A shared along cluster_y,
        B shared along cluster_x; each CTA owns one output tile.  4 compute +
        1 producer warp.
        """
        bm = 128
        bn = 128
        bk = 128
        num_stages = 2
        cluster_m = 2  # cluster_y (M axis)
        cluster_n = 2  # cluster_x (N axis)
        m = cluster_m * bm  # 256
        n = cluster_n * bn  # 256
        k = 512
        k_loop = k // bk  # 4 rounds
        assert (m, n, k_loop) == (256, 256, 4)
        assert k_loop > num_stages  # ring buffer is actually recycled

        grid = (1, 1)  # one cluster -> 2x2 = 4 CTAs

        a = torch.randn((m, k), device="cuda", dtype=torch.float16)
        b = torch.randn((k, n), device="cuda", dtype=torch.float16)
        c = torch.empty((m, n), device="cuda", dtype=torch.float16)

        launch_args = dict(mesh=BLOCK_CLUSTER_MESH_2X2, BLOCK_SIZE_M=bm, BLOCK_SIZE_N=bn, BLOCK_SIZE_K=bk,
                           CLUSTER_M=cluster_m, CLUSTER_N=cluster_n, K_LOOP=k_loop, NUM_STAGES=num_stages,
                           num_ctas=1,  # cluster size is inferred from the mesh
                           num_warps=4,  # 4 compute warps; +1 producer warp = ThreadDim 5
                           )
        ptr_args = (
            a,
            b,
            c,
            m,
            n,
            k,
            a.stride(0),
            a.stride(1),
            b.stride(0),
            b.stride(1),
            c.stride(0),
            c.stride(1),
        )

        _min_kernel[grid](*ptr_args, **launch_args)
        torch.cuda.synchronize()

        ref = torch.matmul(a.float(), b.float())
        torch.testing.assert_close(c.float(), ref, atol=5e-2, rtol=5e-2)
        print("success!")


if __name__ == "__main__":
    TestTLEClusterPipeDotMinimal().test_four_cta_cluster_pipe_dot()
