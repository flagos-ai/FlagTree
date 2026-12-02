# flagtree tle
"""
TLE Cluster Pipe Dot + warp-specialized dual-remote GEMM, launched with the
PRODUCTION launch geometry and the PRODUCTION 5-pipeline structure (the Python
analog of test_block_cluster_ws_5p_parity_prodlaunch.cc).

Derived from test_tle_cluster_pipe_dot_gcu.py.  The warp-specialized dual-remote
DSM topology (A shared along cluster_y, B shared along cluster_x) and the
`tl.dot` consumer are unchanged.  What changes is the LAUNCH and the PIPE
STRUCTURE: this file reproduces the .cc's five `shared_fast_pipeline` objects
(3 A-pipes + 2 B-pipes, independent barriers per slab) instead of the .py's
single pipe carrying both payloads.

=========================================================================
1. LAUNCH: what the .cc sets, and how it maps onto the Triton GCU launcher
=========================================================================
  .cc host launch                         | Triton GCU launch equivalent
  ----------------------------------------+--------------------------------
  l_config.gridDim = (2,2,1)              | grid = (2, 2)  [*1]
  l_config.blockDim = (3,2,1)  x=M,y=N   | cluster_dims = (2,3,1)  [*2]
  ThreadDim = (6,1,1)                     | num_warps -> ThreadDim  [*3]
  dynamicSmemBytes = 3932160              | 2 shared pipe buffers     [*4]
  ProgrammaticStreamSerializationAllowed=1| (no equivalent)        [*5]

  The enflame launcher (backend.py generate_launcher, gcu400 branch) builds
  exactly this C++ object for us:
      l_config.gridDim   = dim3(gridX, gridY, gridZ)
      l_config.blockDim  = dim3(clusterDimX, clusterDimY, clusterDimZ)
      attrs[0].id = topsLaunchAttributeThreadDimension
      attrs[0].val.ThreadDim = {num_warps, 1, 1}
  so the launch config the .cc writes by hand is what `kernel[grid]` emits here.
  No PDL attribute is emitted.

  [*1] Triton's `grid` counts CLUSTERS here (the launcher passes it straight to
       gridDim), and program_id() enumerates the CTAs: program_id(0) covers the
       N axis over grid_x * CLUSTER_N positions, program_id(1) the M axis over
       grid_y * CLUSTER_M.  The .py test used a coverage-derived (1,1); the
       production geometry is (2,2) = "one wave on a 4-block chip", NOT a
       coverage-derived number -- identical to the .cc.
  [*2] The two orderings are transposed relative to each other: the .cc's
       blockDim is (x=M, y=N) = 3 along M and 2 along N, while a Triton
       device_mesh lists (cluster_x=N, cluster_y=M).  So physical (3 M, 2 N)
       is mesh {"cluster_x": 2, "cluster_y": 3} -> cluster_dims (2,3,1).
       This is the same BLOCK_CLUSTER_MESH_3X2 the .py already used; only the
       tuple order differs from the .cc's blockDim.  (The .cc header section 2
       describes the same transposition for its own loop layout.)
  [*3] NOT exactly reproducible.  After warp-specialization the metadata's
       num_warps is taken from ttg.total-num-warps (compiler.py), i.e.
       default partition (4) + worker partitions (1) = 5.  The .cc's 6 is
       4 compute + 1 producer + 1 IDLE sub-thread; an idle worker partition
       is not supported by the enflame WS backend (see
       test_tle_warp_specialize.py: the 3-partition kernel is disabled).
       So ThreadDim is (5,1,1) here vs (6,1,1) in the .cc -- one fewer idle
       sub-thread, which does no work in either case.
  [*4] NOT the same bytes, and NOT the same pipeline depth.  The .cc reserves one
       A slab per threadIdx.x (3) and one B slab per threadIdx.y (2), each
       NUM_STAGES=3 deep, per CTA:
           3*3*256*512*2 + 2*3*256*512*2 = 3932160 B.
       Here the 5 pipes share ONE A buffer and ONE B buffer per CTA, each
       NUM_STAGES=2 deep.  Production's 3 cannot be expressed: tle.gpu.alloc
       requires a power-of-2 leading dim and tle.pipe requires that dim to equal
       the capacity (pipe.py validates field.shape[0] == capacity), so the stage
       count has to be 1, 2, 4, 8 ...; 2 is used here (the .py test used 4):
           2 * (2*256*512*2) = 1048576 B.
       Same addressing (one A row-block per cluster_y copy, one B col-block per
       cluster_x copy, reached with tle.remote + local_ptr), different
       reservation.  metadata.shared follows this number, so the .cc's 3932160
       is a target, not an assertion.
  [*5] The .cc requests PDL (topsLaunchAttributeProgrammaticStreamSerialization,
       Allowed=1).  GCUOptions has a `launch_pdl` field but nothing wires it
       into the generated launcher, and the launcher emits only ThreadDimension
       (+ Cooperative when launch_cooperative_grid is set).  PDL is an
       *allowed* hint, not a required behaviour, so omitting it does not change
       results -- but the launch is not byte-identical to the .cc's.

=========================================================================
2. PIPES: 5 pipes, one per DSM slab (the .cc's 5 shared_fast_pipeline)
=========================================================================
  The .cc creates one pipeline object per slab so that A and B have
  INDEPENDENT flow control (A can run ahead of B), with explicit consumer
  counts A_CONS = COMPUTE_SUBTHREADS*BLOCK_Y = 8 and
  B_CONS = COMPUTE_SUBTHREADS*BLOCK_X = 12.  The .py's single pipe commits A
  and B together and the consumer waits both together -- a joint barrier.
  still one pipe per slab, but the payload storage is just ONE A buffer and ONE
  B buffer (per CTA) -- the same two buffers test_tle_cluster_pipe_dot_gcu.py
  allocates.  Which peer copy a given slab lives in is decided by
  tle.remote + tle.gpu.local_ptr, not by giving each slab its own allocation:

      loader for A slab m : store into tle.remote(slot.a_buf, m)   -> cluster_y copy m
      consumer at rank_y  : read      tle.remote(slot.a_buf, rank_y)
      loader for B slab c : store into tle.remote(slot.b_buf, c)   -> cluster_x copy c
      consumer at rank_x  : read      tle.remote(slot.b_buf, rank_x)

  Sharing is safe because the three A pipes write DIFFERENT copies of a_buf
  (m = 0,1,2 -> cluster_y copy 0,1,2), so slot stage t % NUM_STAGES never
  collides across pipes; likewise the two B pipes write different copies of
  b_buf.  Only the flow-control edges (barriers) are per slab.

  .cc pipeline          | TLE pipe here              | loaders     -> consumers
  ----------------------+----------------------------+---------------------------
  APipe pip0  cons=8    | a_pipe0 (a_buf, mesh cl_y) | hw_lin==0   -> rank_y==0 (2 CTAs x 4 warps)
  APipe pip1  cons=8    | a_pipe1 (a_buf, mesh cl_y) | hw_lin==1   -> rank_y==1
  APipe pip2  cons=8    | a_pipe2 (a_buf, mesh cl_y) | hw_lin==2   -> rank_y==2
  BPipe pip3  cons=12   | b_pipe0 (b_buf, mesh cl_x) | hw_lin==3   -> rank_x==0 (3 CTAs x 4 warps)
  BPipe pip4  cons=12   | b_pipe1 (b_buf, mesh cl_x) | hw_lin==4   -> rank_x==1
  ----------------------+----------------------------+---------------------------
  (hw_lin==5 idles -- the .cc's parity CTA with the largest tx; the parity rule
  itself is not needed here, see the loader comment below.)

  The consumer counts fall out of the cluster shape: a_buf's copy m is read by
  every CTA whose rank_y == m, of which there are CLUSTER_N == 2 (each with 4
  compute warps) = 8 == A_CONS; b_buf's copy c is read by every CTA whose
  rank_x == c, of which there are CLUSTER_M == 3 (x 4 warps) = 12 == B_CONS.

  Pipe identity.  A pipe's IR identity is its buffer handle(s) plus its name
  (pipe_value._field_handles / _ir_name, passed to tle.pipe.create as
  `name or ""`).  Since all five pipes share only two buffers, without `name=`
  the five tle.pipe.create ops are byte-identical and the five pipes collapse
  into two -- which is what the first cut of this file produced (verified: the
  emitted IR had five identical creates over %a_buf / %b_buf, a vacuous scf.if
  selecting among three equal memdescs, and a warp_specialize partition whose
  operands deduplicated to `(%arg11, %arg11, %arg11, %arg12, %arg12)`).  So the
  pipes are named "a0".."b1".

  Pipe selection.  The .cc holds `APipe *a_pipe = (tx == 0) ? a_pipe0 : ...` and
  indexes it at run time.  In Triton an if/elif can only carry values whose
  branch types compare equal (code_generator.visit_then_else_blocks), and the two
  pipe-shaped values behave differently:

    - the ENDPOINT cannot cross: pipe_reader_type / pipe_writer_type embed the
      pipe value_type, which includes the NAME, so the "a0"/"a1"/"a2" readers
      are three different types;
    - the wait RESULT / acquired SLOT can cross: its type bottoms out in the
      slot's buffered_tensor_type, i.e. the buffer's dtype+shape+layout -- the
      same for every slab pipe over one buffer.

  The slot path needed a fix in gpu/types.py.  buffered_tensor.slot() calls
  _make_slot_layout(), which builds a FRESH swizzled_shared_layout per call, and
  swizzled_shared_layout had no __eq__ (its sibling _shared_linear_layout does),
  so two branches' slots were never equal even over the same buffer -- the
  symptom was `AssertionError: Mismatched type for a_result ...` with two
  identical-looking printed types.  swizzled_shared_layout and
  tensor_memory_layout now define structural __eq__/__hash__, which makes the
  rebinding type-check.

  So the pipe is selected at the wait/acquire site and only the result crosses,
  leaving the body shared and the ordering the .cc's:

      if rank_y == 0:   a_result = a_r0.wait(t)
      elif rank_y == 1: a_result = a_r1.wait(t)
      else:             a_result = a_r2.wait(t)
      if rank_x == 0:   b_result = b_r0.wait(t)
      else:             b_result = b_r1.wait(t)
      ... read both ...  acc = tl.dot(a, b, acc) ...  release both (in matching
      per-rank branches, since release goes out on the endpoint) ...

  The producer does the same with acquire() / commit(), so each CTA touches
  exactly one A pipe and one B pipe per round, as in the .cc.

  Still unverified: whether the GCU lowering keys the barrier on the pipe name.
  The naming makes the five pipes distinguishable in the IR, but the C++ side
  decides whether that yields five barriers -- not checkable from this repo.
  The warp_specialize partition operands also still deduplicate to two (captures
  are keyed by the flattened buffer handle, not the pipe), which is fine as long
  as the pipe ops carry their names.

=========================================================================
3. CONFIG: production numbers reproduced here
=========================================================================
  field           | .py test              | PRODUCTION (this file)
  ----------------+-----------------------+--------------------------
  tile            | 64x64x256             | 256x256x512 (atom 128x128x32)
  pipes           | 1 (a_buf+b_buf joint) | 5 (3 A + 2 B, shared buffers)
  per-CTA DSM     | 262144 B              | 1048576 B (2 buffers, as the .py)
  grid (clusters) | (1,1) coverage-derived| (2,2)  one wave
  cluster_dims    | (2,3,1)               | (2,3,1)   (same physical 3M x 2N)
  num_warps       | 4 (+1 worker)         | 4 (+1 worker)  -> ThreadDim 5
  NUM_STAGES      | 4                     | 2  (production is 3; must be 2^n)
  shape M,N,K     | 192,128,8192          | 4608,2048,8192
  tiles/CTA       | 1                     | 6  (SHARED_M_LOOP 3 x SHARED_N_LOOP 2)
  rounds/CTA      | 16                    | 96

=========================================================================
4. DATAFLOW: the tile loop that grid=(2,2) forces
=========================================================================
  With grid (2,2) and cluster (3,2), one wave covers m_pos_num = grid_y *
  CLUSTER_M = 6 M-positions and n_pos_num = grid_x * CLUSTER_N = 4 N-positions
  -- 24 output tiles, but the production shape needs ceil(4608/256)=18 M-tiles x
  ceil(2048/256)=8 N-tiles = 144, i.e. 6 tiles per CTA.  Exactly as in the .cc
  (and in production's shared_loop_info {M:3, N:2, K:16}), the .py kernel's
  single-tile body is wrapped in

      for mi in range(SHARED_M_LOOP):        # M tile pass
        for ni in range(SHARED_N_LOOP):      # N tile pass
          for k in range(K_LOOP):            # K sweep

  driven by the flattened round counter

      t = (mi * SHARED_N_LOOP + ni) * K_LOOP + k        (0 .. 95)

  which indexes EVERY pipe, so slot = t % NUM_STAGES stays the tile ordinal
  (the pipe maps acquire/commit index to a slot as `index % capacity`) and the
  producer and consumer stay in lockstep across tile boundaries with no extra
  barrier -- the same argument as the .py's "(stepping by 1), NOT the byte
  offset" comment, now across the flattened (mi, ni, k) nest.

  Consequences carried over from the .cc:
    - The accumulator is re-zeroed per tile (tl.zeros at the top of the ni body,
      equivalent to production's acc_flag = k > 0 on a persistent acc_reg).
    - The store moved INSIDE the (mi, ni) loop: each 256x256 output tile is
      written right after its own K sweep, before the next tile re-zeroes acc.
    - A is (re)loaded for every (mi, ni, k) round even though it only depends on
      (mi, k); B for every (mi, ni, k) though it only depends on (ni, k).  This
      redundancy is production's own behaviour (shared_A_dataflow_gemm's shared_n
      loop does not change the loaded A tile) and is kept on purpose: the point
      is to compare the DSM-sharing mechanism against production on the SAME
      dataflow volume.  It also keeps the pipe protocol intact -- the consumer
      waits once per round, so the producer must commit once per round.

Status: this file has NOT been run on GCU hardware.  The launch mapping in
section 1 is traced from the enflame backend source; the pipe/slab mapping in
section 2 is a structural translation of the .cc; the kernel-level claims are
mirrored from the two files it is derived from.
"""

import pytest
import torch
from torch_gcu import transfer_to_gcu
import triton
import triton.language as tl
import triton.experimental.tle.language as tle

# cluster_x = CLUSTER_N (2, N axis), cluster_y = CLUSTER_M (3, M axis).
# Physical cluster shape is 3 CTAs along M, 2 along N == the .cc's
# blockDim (3,2,1) with x=M, y=N (see docstring section 1, note [*2]).
BLOCK_CLUSTER_MESH_3X2 = tle.device_mesh({"block_cluster": [("cluster_x", 2), ("cluster_y", 3)]})

# The .cc creates one pipeline per DSM slab: BLOCK_X == 3 A pipes (pip0..pip2)
# and BLOCK_Y == 2 B pipes (pip3..pip4).  The if/elif chains below are unrolled
# to that fixed count, exactly as the .cc's pointer selectors are.


# ===========================================================================
# Warp-specialized dual-remote GEMM, production launch geometry + 5 pipes.
#
#   - Producer (worker, 1 warp): exactly ONE loader per slab drives that slab's
#     pipe.  The A loader for slab m (hw_linear == m < CLUSTER_M) loads the A row
#     block it owns into a_buf's copy m; the B loader for slab c
#     (hw_linear == CLUSTER_M + c) loads the B col block into b_buf's copy c.
#     (hw_linear == CLUSTER_M + CLUSTER_N == 5 idles.)
#   - Consumer (default, 4 warps): waits a_pipe[rank_y] and b_pipe[rank_x] -- its
#     own M- and N-rank -- remote-reads both slabs, accumulates
#     acc = tl.dot(a, b, acc) over the K sweep, stores its (BM x BN) tile, then
#     moves to the next (mi, ni).
#
# Pipe selection.  The pipes are NAMED ("a0".."b1"), so a pipe ENDPOINT cannot be
# rebound in a variable: its type embeds the pipe name, and the if/elif branches
# would then have unequal types.  What CAN cross an if/elif is the wait result /
# acquired slot -- its type bottoms out in the buffer's dtype+shape+layout, which
# is the same for every slab pipe over one buffer.  That requires the layout
# classes to compare structurally, which swizzled_shared_layout (and
# tensor_memory_layout) did not do before: buffered_tensor.slot() builds a fresh
# swizzled_shared_layout per call and the class had no __eq__, so two branches'
# slots never compared equal.  gpu/types.py now gives both classes __eq__ and
# __hash__ (structural), so the rebinding type-checks (see docstring section 2).
#
# Ordering is therefore the .cc's: both consumer waits, then both reads, then the
# MMA, then both releases.  The slab index stays a runtime value and is resolved
# by tle.remote, exactly as in test_tle_cluster_pipe_dot_gcu.py.
# ===========================================================================
@triton.jit
def _ws_5p_producer(
    a_ptr,
    b_ptr,
    a_w0, a_w1, a_w2,
    b_w0, b_w1,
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
    M_POS_NUM: tl.constexpr,
    N_POS_NUM: tl.constexpr,
    SHARED_M_LOOP: tl.constexpr,
    SHARED_N_LOOP: tl.constexpr,
    K_LOOP: tl.constexpr,
):
    a_rows_full = tl.broadcast_to(tl.arange(0, BLOCK_SIZE_M)[:, None], (BLOCK_SIZE_M, BLOCK_SIZE_K))
    a_cols_full = tl.broadcast_to(tl.arange(0, BLOCK_SIZE_K)[None, :], (BLOCK_SIZE_M, BLOCK_SIZE_K))
    b_rows_full = tl.broadcast_to(tl.arange(0, BLOCK_SIZE_K)[:, None], (BLOCK_SIZE_K, BLOCK_SIZE_N))
    b_cols_full = tl.broadcast_to(tl.arange(0, BLOCK_SIZE_N)[None, :], (BLOCK_SIZE_K, BLOCK_SIZE_N))

    for mi in range(0, SHARED_M_LOOP):
        for ni in range(0, SHARED_N_LOOP):
            for k in range(0, K_LOOP):
                # Tile ordinal, not the byte offset: each pipe maps acquire/commit
                # index to a slot as `index % capacity`, so a byte-offset loop
                # would alias every iteration to slot 0 and let the capacity-N
                # pipeline overwrite unread data.  t spans the flattened nest so
                # the two sides stay in lockstep across tile boundaries.
                t = (mi * SHARED_N_LOOP + ni) * K_LOOP + k
                k0 = k * BLOCK_SIZE_K
                offs_k = tl.arange(0, BLOCK_SIZE_K)

                # One loader per slab, picked by the linear rank the .py already
                # computes: hw_linear < CLUSTER_M -> A slab hw_linear, then the
                # CLUSTER_N B slabs, then idle.  The .cc reaches the same
                # "one loader per slab + one idle CTA" assignment through its
                # (tx ^ ty) & 1 parity rule; that rule is only needed to satisfy
                # production's shared_fast_pipeline ownership, so it is not
                # reproduced here -- any one loader per slab is equivalent.
                #
                # Each loader is acquire -> strip load -> remote DSM store ->
                # commit on ITS OWN slab's pipe (the .cc's producer_acquire /
                # producer_commit around async_load_tile).  The pipe endpoint is
                # named and cannot cross a branch, so each branch acquires on its
                # own pipe; the acquired SLOT can cross (its type bottoms out in
                # the buffer, thanks to the structural layout __eq__), so the body
                # is shared, and commit goes out in a matching branch.
                if hw_linear < CLUSTER_M:
                    a_row = hw_linear  # runtime slab index; tle.remote resolves it
                    if hw_linear == 0:
                        a_slot = a_w0.acquire(t)
                    elif hw_linear == 1:
                        a_slot = a_w1.acquire(t)
                    else:
                        a_slot = a_w2.acquire(t)

                    # This mi's M-position is mi * M_POS_NUM + program_id(1); the
                    # CTA that owns M-rank a_row inside its own cluster is
                    # program_id(1) - rank_y + a_row (program_id(1) enumerates
                    # CTAs cluster-contiguously, so the cluster base is
                    # program_id(1) - rank_y).
                    a_load_offs_m = (mi * M_POS_NUM + tl.program_id(1) - rank_y + a_row) * BLOCK_SIZE_M + tl.arange(0, BLOCK_SIZE_M)
                    a_ptrs = a_ptr + a_load_offs_m[:, None] * stride_am + (k0 + offs_k)[None, :] * stride_ak
                    a_mask = (a_load_offs_m[:, None] < M) & ((k0 + offs_k)[None, :] < K)
                    a_tile = tl.load(a_ptrs, mask=a_mask, other=0.0)

                    # Slab a_row lives in the DSM copy at cluster_y = a_row (the
                    # .cc's a_slab for threadIdx.x == a_row), so write it remotely.
                    a_target = tle.remote(a_slot.a_buf, a_row, scope=mesh)
                    a_store_ptrs = tle.gpu.local_ptr(a_target, (a_rows_full, a_cols_full))
                    tl.store(a_store_ptrs, a_tile, mask=a_mask)

                    if hw_linear == 0:
                        a_w0.commit(t)
                    elif hw_linear == 1:
                        a_w1.commit(t)
                    else:
                        a_w2.commit(t)

                elif hw_linear < CLUSTER_M + CLUSTER_N:
                    b_col = hw_linear - CLUSTER_M  # runtime slab index
                    if hw_linear == CLUSTER_M:
                        b_slot = b_w0.acquire(t)
                    else:
                        b_slot = b_w1.acquire(t)

                    b_load_offs_n = (ni * N_POS_NUM + tl.program_id(0) - rank_x + b_col) * BLOCK_SIZE_N + tl.arange(0, BLOCK_SIZE_N)
                    b_ptrs = b_ptr + (k0 + offs_k)[:, None] * stride_bk + b_load_offs_n[None, :] * stride_bn
                    b_mask = ((k0 + offs_k)[:, None] < K) & (b_load_offs_n[None, :] < N)
                    b_tile = tl.load(b_ptrs, mask=b_mask, other=0.0)

                    b_target = tle.remote(b_slot.b_buf, b_col, scope=mesh)
                    b_store_ptrs = tle.gpu.local_ptr(b_target, (b_rows_full, b_cols_full))
                    tl.store(b_store_ptrs, b_tile, mask=b_mask)

                    if hw_linear == CLUSTER_M:
                        b_w0.commit(t)
                    else:
                        b_w1.commit(t)
                # hw_linear == CLUSTER_M + CLUSTER_N (== 5): idle, like the .cc's
                # parity CTA with the largest tx -- it loads no slab (the .cc
                # reserves its second DTE sub-thread and never uses it in the
                # >=2x>=2 branch).


@triton.jit
def _ws_5p_consumer(
    c_ptr,
    a_r0, a_r1, a_r2,
    b_r0, b_r1,
    M,
    N,
    K,
    stride_cm,
    stride_cn,
    rank_x,
    rank_y,
    mesh: tl.constexpr,
    BLOCK_SIZE_M: tl.constexpr,
    BLOCK_SIZE_N: tl.constexpr,
    BLOCK_SIZE_K: tl.constexpr,
    M_POS_NUM: tl.constexpr,
    N_POS_NUM: tl.constexpr,
    SHARED_M_LOOP: tl.constexpr,
    SHARED_N_LOOP: tl.constexpr,
    K_LOOP: tl.constexpr,
):
    a_rows_full = tl.broadcast_to(tl.arange(0, BLOCK_SIZE_M)[:, None], (BLOCK_SIZE_M, BLOCK_SIZE_K))
    a_cols_full = tl.broadcast_to(tl.arange(0, BLOCK_SIZE_K)[None, :], (BLOCK_SIZE_M, BLOCK_SIZE_K))
    b_rows_full = tl.broadcast_to(tl.arange(0, BLOCK_SIZE_K)[:, None], (BLOCK_SIZE_K, BLOCK_SIZE_N))
    b_cols_full = tl.broadcast_to(tl.arange(0, BLOCK_SIZE_N)[None, :], (BLOCK_SIZE_K, BLOCK_SIZE_N))

    for mi in range(0, SHARED_M_LOOP):
        for ni in range(0, SHARED_N_LOOP):
            # Re-zeroed per tile: production clears acc_reg on the first K-tile of
            # each output tile (acc_flag = k > 0 on a persistent accumulator).
            acc = tl.zeros((BLOCK_SIZE_M, BLOCK_SIZE_N), dtype=tl.float32)

            for k in range(0, K_LOOP):
                # Round ordinal, shared by every pipe.  The .cc computes
                #     const int slot = t % NUM_STAGES;   // then a_slab + slot*SLOT_BYTES
                # Here the slot is implicit: wait(t) hands back the slot for stage
                # t % capacity (pipe._stage_phase), so the SAME ordinal t is what
                # must be passed -- not a byte offset, and not a pre-reduced slot.
                t = (mi * SHARED_N_LOOP + ni) * K_LOOP + k

                # Both waits first, then both reads, then the MMA, then both
                # releases -- the .cc's consumer_wait(); consumer_wait(); ...
                # mma ... ; consumer_release(); consumer_release() ordering.
                #
                # This CTA's own M-rank selects the A pipe, its own N-rank the B
                # pipe (the .cc: a_pipe by threadIdx.x, b_pipe by threadIdx.y).
                # All CTAs in a CTA take the same branch, so the wait stays
                # partition-uniform.  The named ENDPOINT cannot cross a branch (its
                # type embeds the pipe name), but the wait RESULT can: its type
                # bottoms out in the buffer's dtype+shape+layout, now structurally
                # comparable (layout __eq__ in gpu/types.py), so the three A
                # branches yield equal types.
                if rank_y == 0:
                    a_result = a_r0.wait(t)
                elif rank_y == 1:
                    a_result = a_r1.wait(t)
                else:
                    a_result = a_r2.wait(t)

                if rank_x == 0:
                    b_result = b_r0.wait(t)
                else:
                    b_result = b_r1.wait(t)

                # Remote-read both slabs: the slab index is the CTA's own rank,
                # resolved by tle.remote into the peer DSM copy + local_ptr.
                a_read = tle.remote(a_result.slot.a_buf, rank_y, scope=mesh)
                a = tl.load(tle.gpu.local_ptr(a_read, (a_rows_full, a_cols_full)))

                b_read = tle.remote(b_result.slot.b_buf, rank_x, scope=mesh)
                b = tl.load(tle.gpu.local_ptr(b_read, (b_rows_full, b_cols_full)))

                acc = tl.dot(a, b, acc)

                # Releases go out through the same per-rank pipe that waited.
                if rank_y == 0:
                    a_r0.release(t)
                elif rank_y == 1:
                    a_r1.release(t)
                else:
                    a_r2.release(t)

                if rank_x == 0:
                    b_r0.release(t)
                else:
                    b_r1.release(t)

            # Store this tile before the next tile re-zeroes acc (the .cc moved
            # its store inside the (mi, ni) loop for the same reason).
            offs_m = (mi * M_POS_NUM + tl.program_id(1)) * BLOCK_SIZE_M + tl.arange(0, BLOCK_SIZE_M)
            offs_n = (ni * N_POS_NUM + tl.program_id(0)) * BLOCK_SIZE_N + tl.arange(0, BLOCK_SIZE_N)
            c_ptrs = c_ptr + offs_m[:, None] * stride_cm + offs_n[None, :] * stride_cn
            c_mask = (offs_m[:, None] < M) & (offs_n[None, :] < N)
            tl.store(c_ptrs, acc.to(c_ptr.dtype.element_ty), mask=c_mask)


@triton.jit
def _ws_5p_kernel(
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
    M_POS_NUM: tl.constexpr,
    N_POS_NUM: tl.constexpr,
    SHARED_M_LOOP: tl.constexpr,
    SHARED_N_LOOP: tl.constexpr,
    K_LOOP: tl.constexpr,
    NUM_STAGES: tl.constexpr,
):
    # hw coordinates: program_id(0) covers N (fast), program_id(1) covers M (slow)
    rank_x = tl.program_id(0) % CLUSTER_N   # hw-x, N-axis, range [0, CLUSTER_N)
    rank_y = tl.program_id(1) % CLUSTER_M   # hw-y, M-axis, range [0, CLUSTER_M)
    hw_linear = rank_x + rank_y * CLUSTER_N

    # -----------------------------------------------------------------------
    # ONE A buffer + ONE B buffer, as in test_tle_cluster_pipe_dot_gcu.py.
    # Both are cluster-shared DSM allocs: a_buf sharded along cluster_y (copy at
    # cluster_y = s holds A row-block s), b_buf sharded along cluster_x (copy at
    # cluster_x = s holds B col-block s).  The per-slab selection is done at
    # access time with tle.remote + local_ptr, NOT by allocating one buffer per
    # slab -- see docstring section 2.
    # -----------------------------------------------------------------------
    a_buf = tle.gpu.alloc([NUM_STAGES, BLOCK_SIZE_M, BLOCK_SIZE_K], dtype=tl.float16, layout=None,
                          scope=tle.gpu.smem, nv_mma_shared_layout=False)
    b_buf = tle.gpu.alloc([NUM_STAGES, BLOCK_SIZE_K, BLOCK_SIZE_N], dtype=tl.float16, layout=None,
                          scope=tle.gpu.smem, nv_mma_shared_layout=False)

    # ---- 5 pipes: 3 A (one per M-rank) + 2 B (one per N-rank), all over the
    #      two shared payload buffers.  The NAME is what makes them five
    #      distinct pipes: a pipe's IR identity is its buffer handle plus name
    #      (pipe_value._field_handles / _ir_name), so without `name=` the five
    #      tle.pipe.create ops are byte-identical and collapse -- see docstring
    #      section 2.
    a_pipe0 = tle.pipe(capacity=NUM_STAGES, scope="cluster", name="a0", a_buf=a_buf)
    a_pipe1 = tle.pipe(capacity=NUM_STAGES, scope="cluster", name="a1", a_buf=a_buf)
    a_pipe2 = tle.pipe(capacity=NUM_STAGES, scope="cluster", name="a2", a_buf=a_buf)
    b_pipe0 = tle.pipe(capacity=NUM_STAGES, scope="cluster", name="b0", b_buf=b_buf)
    b_pipe1 = tle.pipe(capacity=NUM_STAGES, scope="cluster", name="b1", b_buf=b_buf)

    # One writer/reader endpoint per pipe (the .cc's APipe/BPipe objects).
    a_w0, a_w1, a_w2 = a_pipe0.writer(), a_pipe1.writer(), a_pipe2.writer()
    b_w0, b_w1 = b_pipe0.writer(), b_pipe1.writer()
    a_r0, a_r1, a_r2 = a_pipe0.reader(), a_pipe1.reader(), a_pipe2.reader()
    b_r0, b_r1 = b_pipe0.reader(), b_pipe1.reader()

    # Consumer (default, 4 warps) drains the five cluster pipes into the GEMM
    # accumulator; producer (worker, 1 warp) fills them with cooperative A/B
    # strip loads.  Each scope='cluster' pipe orders its own commit before wait
    # across the cluster, so the consumer's remote reads see the matching
    # producer's DSM writes -- production's per-pipeline shared_fast_pipeline
    # barriers, and (as in the .cc) A and B retain independent flow control.
    tle.gpu.warp_specialize(
        [
            (_ws_5p_consumer, (
                c_ptr,
                a_r0, a_r1, a_r2,
                b_r0, b_r1,
                M, N, K, stride_cm, stride_cn,
                rank_x, rank_y,
                tl.constexpr(mesh),
                tl.constexpr(BLOCK_SIZE_M), tl.constexpr(BLOCK_SIZE_N), tl.constexpr(BLOCK_SIZE_K),
                tl.constexpr(M_POS_NUM), tl.constexpr(N_POS_NUM),
                tl.constexpr(SHARED_M_LOOP), tl.constexpr(SHARED_N_LOOP), tl.constexpr(K_LOOP),
            )),
            (_ws_5p_producer, (
                a_ptr, b_ptr,
                a_w0, a_w1, a_w2,
                b_w0, b_w1,
                M, N, K,
                stride_am, stride_ak, stride_bk, stride_bn,
                rank_x, rank_y, hw_linear,
                tl.constexpr(mesh),
                tl.constexpr(BLOCK_SIZE_M), tl.constexpr(BLOCK_SIZE_N), tl.constexpr(BLOCK_SIZE_K),
                tl.constexpr(CLUSTER_M), tl.constexpr(CLUSTER_N),
                tl.constexpr(M_POS_NUM), tl.constexpr(N_POS_NUM),
                tl.constexpr(SHARED_M_LOOP), tl.constexpr(SHARED_N_LOOP), tl.constexpr(K_LOOP),
            )),
        ],
        [1], # worker_num_warps
        [8], # worker_num_regs
    )


class TestTLEClusterPipeDotProdLaunch:

    def test_remote_dot_gcu_share_dsm_ws_prodlaunch(self):
        """Warp-specialized dual-remote matmul over 5 scope='cluster' pipes,
        launched with the .cc's production geometry: grid (2,2,1) clusters,
        physical cluster 3M x 2N, 256x256x512 tiles, and production's shape
        M=4608 N=2048 K=8192 (6 tiles/CTA, 96 rounds/CTA).  Pipeline depth is 2,
        not production's 3 -- see the num_stages comment below.
        """
        bm = 256
        bn = 256
        bk = 512
        cluster_m = 3  # cluster_y dimension (M axis) == the .cc's BLOCK_X
        cluster_n = 2  # cluster_x dimension (N axis) == the .cc's BLOCK_Y
        # Production's pipeline_stage is 3, but tle.gpu.alloc requires a
        # power-of-2 leading dim and tle.pipe requires it to equal the capacity,
        # so the depth must be 1, 2, 4, 8 ...; 3 is not expressible.  2 is used
        # here (the .py test used 4).
        num_stages = 2
        # Production grid: one wave on a 4-block chip (tuner log blockNum 2 2 1),
        # NOT coverage-derived.  grid[0] -> program_id(0) -> N axis,
        # grid[1] -> program_id(1) -> M axis.
        grid = (2, 2)
        m_pos_num = grid[1] * cluster_m  # 6 M-positions per wave
        n_pos_num = grid[0] * cluster_n  # 4 N-positions per wave
        # Production default shape (M_loop 3 x N_loop 2 tiles per CTA).
        m = 4608
        n = 2048
        k = 8192
        # m = 2048, n = 2048, k = 2048

        num_pid_m = triton.cdiv(m, bm)  # 18
        num_pid_n = triton.cdiv(n, bn)  # 8
        shared_m_loop = triton.cdiv(num_pid_m, m_pos_num)  # 3
        shared_n_loop = triton.cdiv(num_pid_n, n_pos_num)  # 2
        k_loop = triton.cdiv(k, bk)                        # 16
        assert (shared_m_loop, shared_n_loop, k_loop) == (3, 2, 16)
        assert shared_m_loop * shared_n_loop == 6          # tiles per CTA
        assert shared_m_loop * shared_n_loop * k_loop == 96  # rounds per CTA

        # Per-CTA DSM budget: ONE A buffer + ONE B buffer, each NUM_STAGES deep
        # (the .py's layout; the .cc's 3 A-slabs + 2 B-slabs at 3 stages would
        # be 3932160 B).
        per_cta_dsm = 2 * num_stages * bm * bk * 2
        assert per_cta_dsm == 1048576

        a = torch.randn((m, k), device="cuda", dtype=torch.float16)
        b = torch.randn((k, n), device="cuda", dtype=torch.float16)
        c = torch.empty((m, n), device="cuda", dtype=torch.float16)

        launch_args = dict(
            mesh=BLOCK_CLUSTER_MESH_3X2,
            BLOCK_SIZE_M=bm,
            BLOCK_SIZE_N=bn,
            BLOCK_SIZE_K=bk,
            CLUSTER_M=cluster_m,
            CLUSTER_N=cluster_n,
            M_POS_NUM=m_pos_num,
            N_POS_NUM=n_pos_num,
            SHARED_M_LOOP=shared_m_loop,
            SHARED_N_LOOP=shared_n_loop,
            K_LOOP=k_loop,
            NUM_STAGES=num_stages,
            num_ctas=1,
            num_warps=4,  # default/compute partition; +1 worker warp = ThreadDim 5
        )
        ptr_args = (
            a, b, c, m, n, k,
            a.stride(0), a.stride(1),
            b.stride(0), b.stride(1),
            c.stride(0), c.stride(1),
        )

        # compiled = _ws_5p_kernel.warmup(
        #     *ptr_args,
        #     grid=grid,
        #     **launch_args,
        # )
        # # cluster_dims (2,3,1) == the .cc's physical blockDim (3,2,1) with
        # # x=M, y=N (transposed tuple order; see docstring note [*2]).
        # assert compiled.metadata.cluster_dims == (2, 3, 1)
        # # The five pipe payload buffers must all be emitted as mesh-shared local
        # # allocs (3 A + 2 B) -- one per pipeline object.
        # ttgir = compiled.asm["ttgir"]
        # mesh_alloc_markers = ('mesh_share = true', '"ttg.local_alloc.mesh_share"')
        # n_mesh = sum(ttgir.count(marker) for marker in mesh_alloc_markers)
        # assert n_mesh >= 5, f"expected 5 mesh-shared pipe buffers, found {n_mesh}"

        _ws_5p_kernel[grid](*ptr_args, **launch_args)
        torch.cuda.synchronize()

        ref = torch.matmul(a, b)
        # K = 8192 fp16 accumulation end to end is a long reduction; the .py
        # test's 1e-1 tolerance was measured at K = 512.  Loosen if the GCU run
        # reports a near-miss rather than a layout error.
        torch.testing.assert_close(c, ref, atol=1e-1, rtol=1e-1)
