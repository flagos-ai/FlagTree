"""Board numerics for packed FA and representative generic mask/tail/GQA profiles."""
from pathlib import Path

import numpy as np

from _profile_board import (arguments, compile_contract, manifest, numeric_metrics, output_buffer, read_outputs,
                            run_suite)
from triton.backends.rpu.profile import FA_PROFILES, fa_profile

CASES = dict(FA_PROFILES)
CASES.update({
    "causal-gqa-tail":
    fa_profile(seq_q=33, seq_k=65, logical_head_dim=32, storage_head_dim=32, q_heads=8, kv_heads=2, cores=4, block_q=32,
               block_kv=32, mask_kind="causal"),
    "additive-gqa":
    fa_profile(seq_q=32, seq_k=64, logical_head_dim=32, storage_head_dim=32, q_heads=4, kv_heads=1, cores=2, block_q=32,
               block_kv=32, mask_kind="additive_2d"),
})
# Exercise the same contracts with original low-amplitude controls and
# nonuniform attention inputs.
CASES.update({name + "-nonuniform": contract for name, contract in tuple(CASES.items())})
CASES["head-image-nonuniform"] = fa_profile(seq_q=192, seq_k=96, logical_head_dim=48, storage_head_dim=48, q_heads=16,
                                            kv_heads=16, block_q=32, block_kv=32, batch=2, per_image_ctx=96,
                                            layout="head_image", scalar_kind="image_length")


def attention(q, k, v, mask, scale):
    scores = (q.astype(np.float32) @ k.astype(np.float32).swapaxes(-1, -2)) * np.float32(scale)
    scores += mask.astype(np.float32)
    row_max = scores.max(axis=-1, keepdims=True)
    shifted = np.full_like(scores, -np.inf)
    np.subtract(scores, row_max, out=shifted, where=np.isfinite(row_max))
    probabilities = np.exp(shifted)
    denominator = probabilities.sum(axis=-1, keepdims=True)
    np.divide(probabilities, denominator, out=probabilities, where=denominator > 0)
    return probabilities @ v.astype(np.float32)


def make_inputs(c, *, nonuniform=False):
    rng = np.random.default_rng(20261110)
    image = c.layout in ("packed_a", "head_image")
    q_rows = c.per_image_ctx if image else c.physical_q
    k_rows = c.per_image_ctx if image else c.physical_k
    # Unit-scale Q/K make softmax depend on their dot products. The original
    # small Q/K produce nearly uniform attention and remain useful controls.
    qk_std, v_std = (1.0, 0.5) if nonuniform else (0.125, 0.125)
    q = rng.normal(0, qk_std, (c.batch, c.q_heads, q_rows, c.logical_head_dim)).astype("<f2")
    k = rng.normal(0, qk_std, (c.batch, c.logical_kv_heads or c.kv_heads, k_rows, c.logical_head_dim)).astype("<f2")
    v = rng.normal(0, v_std, k.shape).astype("<f2")
    # Distinct heads make accidental KV-head broadcast detectable. Finite tail
    # values check that padding is excluded without widening the input domain.
    if not image:
        q[:, :, c.seq_q:] = 11
        k[:, :, c.seq_k:] = 13
        v[:, :, c.seq_k:] = 17
    mask = np.zeros((1, 1, q_rows, k_rows), dtype="<f2")
    scalar = c.per_image_ctx if image else c.seq_q
    if c.mask_kind == "causal":
        scalar = c.seq_k - c.seq_q
        mask[..., np.arange(k_rows)[None, :] > scalar + np.arange(q_rows)[:, None]] = -np.inf
    elif c.mask_kind.startswith("additive"):
        mask[..., 7::11] = -np.inf
    if not image:
        mask[..., c.seq_k:] = -np.inf
    return q, k, v, mask, scalar


def pack_kv(values, c, kind):
    if c.layout in ("packed_a", "head_image"):
        padded = np.pad(values, ((0, 0), (0, 0), (0, 0), (0, c.storage_head_dim - c.logical_head_dim)))
        # Per token tile, interleave the eight core head chunks. V transposes the inner 16x16 tile.
        tiled = padded.transpose(0, 2, 1, 3).reshape(c.seq_q // 16, 16, 8, c.kv_heads // 8, c.storage_head_dim // 16,
                                                     16)
        order = (0, 3, 4, 2, 1, 5) if kind == "k" else (0, 3, 4, 2, 5, 1)
        return np.ascontiguousarray(tiled.transpose(order))
    if c.layout in ("packed_b", "packed_c"):
        values = np.broadcast_to(values, (c.batch, c.kv_heads, values.shape[2], values.shape[3]))
    capacity = c.kv_cache_capacity if c.layout == "kv_cache" else c.physical_k
    padded = np.pad(values[0], ((0, 0), (0, capacity - values.shape[2]), (0, c.storage_head_dim - c.logical_head_dim)),
                    constant_values=17)
    tiled = padded.reshape(c.kv_heads, capacity // 16, 16, c.storage_head_dim // 16, 16)
    order = (1, 3, 0, 2, 4) if kind == "k" else (1, 3, 0, 4, 2)
    return np.ascontiguousarray(tiled.transpose(order))


def prepare(name, contract, directory):
    directory = Path(directory)
    kernel = compile_contract(contract, directory)
    c = contract.fa
    q, k, v, mask, scalar = make_inputs(c, nonuniform=name.endswith("-nonuniform"))
    image = c.layout in ("packed_a", "head_image")
    valid_q = c.per_image_ctx if image else c.seq_q
    # Repeat logical KV heads only in the CPU reference, according to GQA.
    ratio = c.q_heads // k.shape[1]
    expected = attention(q[:, :, :valid_q], np.repeat(k[:, :, :c.seq_k], ratio, axis=1),
                         np.repeat(v[:, :, :c.seq_k], ratio, axis=1), mask[:, :, :valid_q, :c.seq_k],
                         c.logical_head_dim**-0.5 if c.scale else 1)
    np.save(directory / "expected.npy", expected, allow_pickle=False)
    padded = np.pad(q, ((0, 0), (0, 0), (0, 0), (0, c.storage_head_dim - c.logical_head_dim)))
    heads = c.q_heads // contract.cores
    query = np.stack([
        padded[:, core * heads:(core + 1) * heads].transpose(0, 2, 1, 3).reshape(-1, heads, c.storage_head_dim)
        for core in range(contract.cores)
    ])
    for core, part in enumerate(query):
        np.ascontiguousarray(part).tofile(directory / f"q_{core}.bin")
    keys, values = pack_kv(k, c, "k"), pack_kv(v, c, "v")
    keys.tofile(directory / "k.bin")
    values.tofile(directory / "v.bin")
    if c.mask_kind == "causal":
        # The aligned diagonal path uses one reusable triangular mask tile.
        mask = np.where(np.arange(c.block_kv)[None, :] > np.arange(c.block_kv)[:, None], -np.inf, 0).astype("<f2")
    if c.mask_kind != "none":
        np.ascontiguousarray(mask).tofile(directory / "mask.bin")
        mask_bytes, mask_file = mask.nbytes, "mask.bin"
    else:
        mask_bytes, mask_file = 4, "-"
    size = output_buffer(directory, query[0].size)
    if c.layout == "packed_b":
        k_scratch = c.block_kv * c.storage_head_dim * 2
        v_scratch = k_scratch + contract.grid[0] * c.block_q * c.block_kv * 2
    elif c.layout == "kv_cache":
        k_scratch = v_scratch = c.block_kv * c.storage_head_dim * 2
    else:
        k_scratch = v_scratch = 4
    manifest(directory, contract, kernel, [
        f'spm 0 1 {size} "output_init.bin" "output_{{core}}.bin"',
        f'spm 2 1 {query[0].nbytes} "q_{{core}}.bin" "-"',
        f'ddr 4 256 {keys.nbytes} "k.bin" "-"',
        f'ddr 6 256 {values.nbytes} "v.bin" "-"',
        f'spm 8 1 {mask_bytes} "{mask_file}" "-"',
        f'u32 10 {scalar}',
        f'spm 12 1 {k_scratch} "-" "-"',
        f'spm 14 1 {v_scratch} "-" "-"',
    ])


def check(contract, directory):
    c = contract.fa
    heads = c.q_heads // contract.cores
    image = c.layout in ("packed_a", "head_image")
    rows = c.seq_q if image else c.physical_q
    output = read_outputs(directory, contract.cores, rows * heads * c.storage_head_dim)
    if image:
        actual = output.reshape(contract.cores, c.batch, c.per_image_ctx, heads, c.storage_head_dim)
        actual = actual.transpose(1, 0, 3, 2, 4).reshape(c.batch, c.q_heads, c.per_image_ctx, c.storage_head_dim)
    else:
        actual = output.reshape(contract.cores, rows, heads, c.storage_head_dim)
        actual = actual.transpose(0, 2, 1, 3).reshape(1, c.q_heads, rows, c.storage_head_dim)[:, :, :c.seq_q]
    actual = actual[..., :c.logical_head_dim]
    expected = np.load(Path(directory) / "expected.npy", allow_pickle=False)
    return numeric_metrics(actual, expected, c.batch * c.q_heads, atol=0.005, rtol=0.01, min_cosine=0.9999)


if __name__ == "__main__":
    run_suite(arguments(__doc__, CASES), CASES, prepare, check)
