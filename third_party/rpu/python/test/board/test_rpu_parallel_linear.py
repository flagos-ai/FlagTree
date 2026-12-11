"""Board numerics for the PL presets and multi-panel FP16 carry."""
import hashlib
from pathlib import Path

import numpy as np

from _profile_board import (arguments, compile_contract, manifest, numeric_metrics, output_buffer, read_outputs,
                            run_suite)
from triton.backends.rpu.profile import PL_PROFILES, pl_profile

CASES = dict(PL_PROFILES)
CASES.update({
    # Exercise the FP32 carry loader's partial final M16 fragment.
    "PL-M255-K3136":
    pl_profile(m=255, n=1152, k=3136, cores=1, partition="col", bias=False, tile_m=256, tile_n=256,
               accumulation="full_f32"),
    "PL-PACKED-C-O-c4":
    pl_profile(m=50, n=1024, k=2048, cores=4, partition="row", bias=False, tile_m=608, tile_n=32,
               accumulation="full_f32"),
    "PL-PACKED-C-QKV-c4":
    pl_profile(m=50, n=2048, k=1024, cores=4, partition="col", bias=False, tile_m=64, tile_n=256,
               accumulation="full_f32"),
    "PL-PACKED-C-COL-K32-BIAS-c4":
    pl_profile(m=50, n=1024, k=32, cores=4, partition="col", bias=True, tile_m=64, tile_n=256, accumulation="full_f32"),
    "PL-PACKED-A-O-c4":
    pl_profile(m=768, n=1152, k=1280, cores=4, partition="row", bias=True, tile_m=384, tile_n=256,
               accumulation="full_f32"),
    "panel-col-c4":
    pl_profile(m=17, n=256, k=256, cores=4, partition="col", bias=True, tile_m=320, tile_n=128),
    "panel-row-c4":
    pl_profile(m=17, n=64, k=1024, cores=4, partition="row", bias=True, tile_m=320, tile_n=128),
    "panel-col":
    pl_profile(m=17, n=64, k=256, cores=1, partition="col", bias=True, tile_m=320, tile_n=128),
    "panel-row":
    pl_profile(m=17, n=64, k=512, cores=2, partition="row", bias=True, tile_m=320, tile_n=128),
})


def prepare(name, contract, directory):
    directory = Path(directory)
    kernel = compile_contract(contract, directory)
    p = contract.pl
    words = np.frombuffer(hashlib.sha256(name.encode()).digest()[:16], dtype="<u4").tolist()
    rng = np.random.Generator(np.random.PCG64(np.random.SeedSequence([20261030, *words])))
    x = rng.normal(0, 0.125, (p.m, p.k)).astype("<f2")
    w = rng.normal(0, 0.125, (p.n, p.k)).astype("<f2")
    bias = rng.normal(0, 0.125, p.n).astype("<f2") if p.bias else np.zeros(p.n, dtype="<f2")
    if p.partition == "row":
        inputs = x.reshape(p.m, p.cores, p.local_k).transpose(1, 0, 2)
        weights = w.reshape(p.n, p.cores, p.local_k).transpose(1, 0, 2)
        biases = np.zeros((p.cores, p.local_n), dtype="<f2")
        biases[0] = bias
    else:
        inputs = np.broadcast_to(x, (p.cores, p.m, p.local_k))
        weights = w.reshape(p.cores, p.local_n, p.local_k)
        biases = bias.reshape(p.cores, p.local_n)
    # Compare against the independent FP32 mathematical result using the
    # original PL gate, including for the panel-half-carry implementation.
    expected = inputs.astype(np.float32) @ weights.astype(np.float32).transpose(0, 2, 1)
    expected += biases[:, None].astype(np.float32)
    np.save(directory / "expected.npy", expected, allow_pickle=False)
    for core in range(p.cores):
        np.ascontiguousarray(inputs[core]).tofile(directory / f"input_{core}.bin")
        np.ascontiguousarray(biases[core]).tofile(directory / f"bias_{core}.bin")
    packed = np.ascontiguousarray(
        weights.reshape(p.cores, p.local_n // 16, 16, p.local_k // 16, 16).transpose(1, 3, 0, 2, 4))
    packed.tofile(directory / "weights.bin")
    size = output_buffer(directory, p.m * p.local_n)
    if p.accumulation == "full_f32":
        # Source parameters are Y, X, packed W, optional Bias.
        out, inp, weight, bias_reg = 0, 2, 4, 6
        bindings = []
    else:
        # Source parameters are X, packed W, unused Scale, Bias, Y.
        out, inp, weight, bias_reg = 8, 0, 2, 6
        bindings = ['u32 4 0']
    bindings += [
        f'spm {out} 1 {size} "output_init.bin" "output_{{core}}.bin"',
        f'spm {inp} 1 {p.m * p.local_k * 2} "input_{{core}}.bin" "-"',
        f'ddr {weight} 256 {packed.nbytes} "weights.bin" "-"'
    ]
    if p.bias:
        bindings.append(f'spm {bias_reg} 1 {p.local_n * 2} "bias_{{core}}.bin" "-"')
    elif p.accumulation != "full_f32":
        bindings.append(f'u32 {bias_reg} 0')
    # The compiler reserves registers 62/63 for its per-core spill workspace.
    bindings.append('spm 62 1 262144 "-" "-"')
    manifest(directory, contract, kernel, bindings)


def check(contract, directory):
    p = contract.pl
    actual = read_outputs(directory, p.cores, p.m * p.local_n).reshape(p.cores, p.m, p.local_n)
    expected = np.load(Path(directory) / "expected.npy", allow_pickle=False)
    return numeric_metrics(actual, expected, p.cores, atol=0.005, rtol=0.01, min_cosine=0.9999)


if __name__ == "__main__":
    run_suite(arguments(__doc__, CASES), CASES, prepare, check)
