"""A conjunction mask on ``tl.load`` must reach the memory op as a whole.

``tl.load(ptr, mask=a & b, other=0.0)`` loads only the lanes where the whole
mask is true. The Mask pass turns a comparison ``lhs < rhs`` into the DMA
length ``rhs - lhs`` so the load becomes one block transfer, and it used to do
so after checking only that *one* comparison of the mask is a regular prefix
bound. When the mask was a conjunction, the other conjuncts were dropped from
the transfer. They were still applied to the loaded values, but by then the
data had already been read: the transfer read past the end of the input.

A small finite value read past the input is harmless, because the caller
masks those lanes with a zero weight, so it cannot reveal the over-read. NaN
can: ``0 * NaN`` is NaN, so it survives the masking and ends up in the result.
A large finite value can as well: its square overflows to inf, and inf times
the zero weight is NaN. The tests therefore put NaN, and a huge finite value,
behind the input.

The kernel below is the production case, copied verbatim from Inductor's
BatchNorm split-reduction stage 1
(``triton_red_fused__native_batch_norm_legit_functional_6``). Its load mask is

    r0_mask & (r0_2 + x1 * rows < ks0) & xmask

Only ``r0_mask`` is a regular prefix bound, so it was the only conjunct kept
as the length. The ``< ks0`` term is the one that stops the last split from
reading past the input: ``rows = ceil(ks0 / 20)`` and the last split starts at
``19 * rows``, so whenever ``20 * rows > ks0`` its tail runs off the end. With
the residual batch ``ks0 = 2496`` the over-read is 4 rows (512 elements); with
a full batch ``ks0 = 8192`` it is 8 rows (1024 elements).

Before the fix the mean and the sum of squared deviations of the last split
came out as NaN as soon as the rows behind the input held NaN. In the
training run that first showed the bug, 64 of the 2560 values of the first
output were NaN, all in split 19.
"""

import pytest
import torch
import triton
import triton.language as tl
from torch._inductor.runtime import triton_helpers

# The kernel has the channel count and the split count compiled in: 128 is the
# channel count of the batch-normalized tensor and 20 is the number of splits.
CHANNELS = 128
SPLITS = 20
# Rows reserved behind the input for the sentinel. The largest over-read is
# 8 rows; 64 leaves room for a larger geometry.
PAD_ROWS = 64


@triton.jit
def _bn_split_reduce_stage1(in_ptr0, out_ptr0, out_ptr1, out_ptr2, ks0, xnumel, r0_numel, XBLOCK: tl.constexpr,
                            R0_BLOCK: tl.constexpr):
    # Verbatim copy of the Inductor kernel; only the name and the indentation
    # of this block are different.
    xoffset = tl.program_id(0) * XBLOCK
    xindex = xoffset + tl.arange(0, XBLOCK)[:, None]
    xmask = xindex < xnumel
    r0_base = tl.arange(0, R0_BLOCK)[None, :]
    x1 = xindex // 128
    x0 = (xindex % 128)
    tmp13_mean = tl.zeros([XBLOCK, R0_BLOCK], tl.float32)
    tmp13_m2 = tl.zeros([XBLOCK, R0_BLOCK], tl.float32)
    tmp13_weight = tl.zeros([XBLOCK, R0_BLOCK], tl.float32)
    x3 = xindex
    for r0_offset in tl.range(0, r0_numel, R0_BLOCK):
        r0_index = r0_offset + r0_base
        r0_mask = r0_index < r0_numel
        r0_2 = r0_index
        tmp0 = r0_2 + x1 * ((19 + ks0) // 20)
        tmp1 = ks0
        tmp2 = tmp0 < tmp1
        tmp3 = tl.load(in_ptr0 + (x0 + 128 * r0_2 + 128 * x1 * ((19 + ks0) // 20)), r0_mask & tmp2 & xmask,
                       eviction_policy='evict_first', other=0.0)
        tmp4 = tl.full([1, 1], 0.0, tl.float32)
        tmp5 = tl.full(tmp4.shape, 0, tmp4.dtype)
        tmp6 = tl.where(tmp2, tmp4, tmp5)
        tmp7 = tl.full([1, 1], 1.0, tl.float32)
        tmp8 = tl.full(tmp7.shape, 0, tmp7.dtype)
        tmp9 = tl.where(tmp2, tmp7, tmp8)
        tmp10 = tl.broadcast_to(tmp3, [XBLOCK, R0_BLOCK])
        tmp11 = tl.broadcast_to(tmp6, [XBLOCK, R0_BLOCK])
        tmp12 = tl.broadcast_to(tmp9, [XBLOCK, R0_BLOCK])
        tmp13_mean_next, tmp13_m2_next, tmp13_weight_next = triton_helpers.welford_combine(
            tmp13_mean, tmp13_m2, tmp13_weight, tmp10, tmp11, tmp12)
        tmp13_mean = tl.where(r0_mask & xmask, tmp13_mean_next, tmp13_mean)
        tmp13_m2 = tl.where(r0_mask & xmask, tmp13_m2_next, tmp13_m2)
        tmp13_weight = tl.where(r0_mask & xmask, tmp13_weight_next, tmp13_weight)
    tmp14, tmp15, tmp16 = triton_helpers.welford(tmp13_mean, tmp13_m2, tmp13_weight, 1)
    tl.store(out_ptr0 + (x3), tmp14[:, None], xmask)
    tl.store(out_ptr1 + (x3), tmp15[:, None], xmask)
    tl.store(out_ptr2 + (x3), tmp16[:, None], xmask)


def _reference(x, ks0, rows):
    """Per-split mean, sum of squared deviations and weight, in float64.

    The layout matches the kernel's outputs reshaped to
    ``[SPLITS, CHANNELS]``.
    """
    xd = x.double().cpu()
    mean = torch.zeros(SPLITS, CHANNELS, dtype=torch.float64)
    m2 = torch.zeros(SPLITS, CHANNELS, dtype=torch.float64)
    weight = torch.zeros(SPLITS, CHANNELS, dtype=torch.float64)
    for split in range(SPLITS):
        lo, hi = split * rows, min((split + 1) * rows, ks0)
        if hi <= lo:
            continue
        seg = xd[lo:hi]
        mean[split] = seg.mean(0)
        m2[split] = ((seg - mean[split])**2).sum(0)
        weight[split] = float(hi - lo)
    return mean, m2, weight


def _run(ks0, sentinel, relu_like, xblock=16, r0_block=32):
    """Run the kernel on an input followed by ``PAD_ROWS`` rows of ``sentinel``."""
    rows = -(-ks0 // SPLITS)
    xnumel = SPLITS * CHANNELS
    torch.manual_seed(0)
    big = torch.empty(ks0 + PAD_ROWS, CHANNELS, device="cuda")
    if relu_like:
        # About half of the values are exactly 0, like the ReLU output that
        # feeds this kernel in training.
        big[:ks0] = torch.relu(torch.randn(ks0, CHANNELS, device="cuda"))
    else:
        big[:ks0] = torch.rand(ks0, CHANNELS, device="cuda") * 0.8 + 0.2
    big[ks0:] = sentinel
    outs = [torch.full((xnumel, ), -1.0, device="cuda") for _ in range(3)]
    _bn_split_reduce_stage1[(triton.cdiv(xnumel, xblock), )](big, outs[0], outs[1], outs[2], ks0, xnumel, rows,
                                                             XBLOCK=xblock, R0_BLOCK=r0_block)
    torch.cuda.synchronize()
    # Move to the host before widening to float64: the device keeps float32.
    outs = [t.cpu().double().reshape(SPLITS, CHANNELS) for t in outs]
    return outs, _reference(big[:ks0], ks0, rows)


def _assert_matches_reference(outs, ref):
    for got, want in zip(outs, ref):
        assert torch.isfinite(got).all(), "NaN or inf in the output: the load read past the input"
        torch.testing.assert_close(got, want, rtol=1e-4, atol=1e-3)


# ks0 = 2496 is the residual batch of the production run (rows = 125, the last
# split reads 4 rows past the input). ks0 = 8192 is a full batch (rows = 410,
# the last split reads 8 rows past the input): the over-read is not limited to
# a short batch.
@pytest.mark.parametrize("ks0", [2496, 8192])
@pytest.mark.parametrize("relu_like", [True, False])
def test_nan_after_input_does_not_reach_the_result(ks0, relu_like):
    outs, ref = _run(ks0, float("nan"), relu_like)
    _assert_matches_reference(outs, ref)


@pytest.mark.parametrize("ks0", [2496, 8192])
def test_huge_finite_value_after_input_does_not_reach_the_result(ks0):
    # 1e30 squared overflows float32 to inf, and inf times the zero weight of
    # the masked lanes is NaN, so a huge finite value exposes the over-read
    # the same way NaN does.
    outs, ref = _run(ks0, 1e30, relu_like=True)
    _assert_matches_reference(outs, ref)


@pytest.mark.parametrize("ks0", [2496, 8192])
def test_small_finite_value_after_input_is_harmless(ks0):
    # Control. A small finite value read past the input is multiplied by a
    # zero weight and disappears, so this case passes whether or not the load
    # reads past the input. It is here to show why the other sentinels are
    # needed.
    outs, ref = _run(ks0, 3.5, relu_like=True)
    _assert_matches_reference(outs, ref)
