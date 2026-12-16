# Ascend L2 Cache Control

[中文](tle.dsa.ascend.l2_cache.md)

## 1. Overview

The Ascend backend can request that a single GM transfer disable or bypass L2 caching. This feature is available on Ascend 910B and Ascend 910C (the `Ascend910_93` series) through two API forms:

1. `cache_modifier` on `tl.load` / `tl.store`;
2. `cache_modifier` on `tle.dsa.copy`.

The modifier is `cache_modifier=".l2_disable"` and the leading `.` is mandatory. Unknown modifiers and unsupported targets fail compilation instead of silently ignoring the request.

## 2. `tl.load` and `tl.store`

### 2.1 GM Load

```python
x_gm = x_ptr + offsets
x = tl.load(
    x_gm,
    mask=mask,
    other=0.0,
    cache_modifier=".l2_disable",
)
```

The modifier applies only to this GM-to-on-chip load.

### 2.2 GM Store

```python
z_gm = z_ptr + offsets
tl.store(
    z_gm,
    value,
    mask=mask,
    cache_modifier=".l2_disable",
)
```

The modifier applies only to this on-chip-to-GM store. Load and store policies are independent: disabling L2 for an input load does not implicitly disable it for an output store, or vice versa.

## 3. `tle.dsa.copy`

`tle.dsa.copy` supports this modifier for transfers with exactly one GM endpoint.

### 3.1 GM to On-Chip Memory

```python
x_ub = tle.dsa.alloc(
    [BLOCK_SIZE],
    dtype=tl.float16,
    mem_addr_space=tle.dsa.ascend.UB,
)
tle.dsa.copy(
    x_gm,
    x_ub,
    [BLOCK_SIZE],
    cache_modifier=".l2_disable",
)
```

### 3.2 On-Chip Memory to GM

```python
tle.dsa.copy(
    z_ub,
    z_gm,
    [BLOCK_SIZE],
    cache_modifier=".l2_disable",
)
```

Supported paths include GM → UB, GM → L1/CBUF, and UB/L1/CC → GM. Local-to-local and GM-to-GM transfers do not support this modifier.

## 4. Semantics and Constraints

`.l2_disable` only requests a different L2 cache policy for the selected GM transfer. It does not change:

- pointer address calculation;
- mask, boundary-check, or padding behavior;
- loaded or stored values and data types;
- synchronization or memory ordering;
- cache contents unrelated to the selected transfer.

It is not a volatile access, cache flush, cache invalidation, global cache switch, or memory-ordering primitive, and it does not guarantee a performance improvement.

Common mistakes include:

- writing `"l2_disable"` without the leading `.`;
- assuming an input-load modifier also applies to an output store;
- treating the modifier in the source or a successful compilation as proof of changed hardware behavior;
- comparing baseline and bypass with different warmup, L2-clearing policies, or stale Triton caches;
- bypassing stores by default: on the workload below the store modifier takes effect but makes the kernel slower (section 5.3).

## 5. Verification

### 5.1 Compilation and IR

After compilation to TTIR, check for:

- `cacheModifier = l2_disable` on the `tl.load` / `tl.store`;
- `l2_cache_mode = 4 : i32` on the `tile.copy` that `tle.dsa.copy` emits.

The repository provides two regressions:

```bash
# Check tle.dsa.copy and tl.load / tl.store (compiled in-process, no NPU needed)
python -m pytest -q python/test/tle/test_dsa_copy_l2_cache.py

# Check both API forms end to end on an NPU: tl.load / tl.store with a masked
# tail, with and without a bypassed store, and tle.dsa.copy
python -m pytest -q python/test/tle/test_vec_add_l2_cache.py
```

### 5.2 Correctness

Compare both normal and bypass variants against the same PyTorch NPU reference. L2 control must not alter numerical results. The complete repository example is `python/tutorials/tle/09-tle-set-l2-cache.py`. Its default workload is an FP16 `8192 x 8192` add with 48 programs and `BLOCK_SIZE=16384`; it requests L2 bypass only for the one-pass x/y input loads and leaves the output store in normal mode.

The bypass specialization differs only in the modifier of the two loads; computation and tiling are identical:

```python
if DISABLE_L2:
    x = tl.load(x_gm, mask=mask, other=0.0, cache_modifier=".l2_disable")
    y = tl.load(y_gm, mask=mask, other=0.0, cache_modifier=".l2_disable")
else:
    x = tl.load(x_gm, mask=mask, other=0.0)
    y = tl.load(y_gm, mask=mask, other=0.0)
tl.store(output_ptr + gm_offsets, x + y, mask=mask)
```

### 5.3 Hardware Performance

Use fresh, separate Triton caches for baseline and bypass, for example:

```bash
export TRITON_ALWAYS_COMPILE=1
export TRITON_CACHE_DIR=/tmp/triton_cache_l2_normal
```

Use a different directory, such as `/tmp/triton_cache_l2_bypass`, for the bypass run.

Collect hardware data with:

```bash
msprof op \
  --kernel-name=<kernel_name> \
  --output=<output_dir> \
  --aic-metrics=BasicInfo,L2Cache,Memory,PipeUtilization,ArithmeticUtilization \
  --warm-up=5 \
  --launch-count=1 \
  python3 <application.py>
```

Compare `Task Duration(us)` in `OpBasicInfo.csv`, read/write hit, miss, and hit rate in `L2Cache.csv`, and the values in `Memory.csv`. A modifier in the source or a successful compilation alone does not prove that hardware behavior changed; verify it with data from the target device.

Five normal / bypass `msprof op` pairs were collected for the default tutorial workload on Ascend 910B3 (AI Core at 1800 MHz), with a fresh Triton cache per run:

| Metric | Normal | L2 bypass |
|---|---:|---:|
| Median Task Duration | 297.9 us | 225.2 us |
| x/y L2 read miss allocations | 2,097,154 | 2 |

In pair order the Task Duration reductions were 24.36%, 24.00%, 24.47%, 24.26%, 24.64%, with a median of 24.36%. A Task Duration is the median over the 10 launches of a run; the table shows the median over the five runs of a variant. The inputs of this workload are read once and never reused, which is what makes L2 bypass pay off here. Do not generalize the gain to workloads that benefit from L2 reuse.

Bypassing the store is a separate decision. A `tle.dsa.copy` add over the same FP16 `8192 x 8192` inputs (64 programs, `BLOCK_SIZE=16384`), with the loads and the store bypassed independently, gave the following results on the same device. Each Task Duration is the median over the pairs of the per-run median of 10 launches; the percentage is the change of the L2-bypass median against the Normal median.

| Bypassed transfers | Pairs | Normal | L2 bypass | x/y L2 read miss allocations | L2 write miss allocations |
|---|---:|---:|---:|---:|---:|
| the two input loads | 5 | 268.1 us | 186.5 us (-30.4%) | 2,097,154 -> 2 | 262,144 |
| the output store | 3 | 267.8 us | 317.8 us (+18.7%) | 2,097,154 | 262,144 -> 0 |
| the two input loads and the output store | 3 | 268.4 us | 317.5 us (+18.3%) | 2,097,154 -> 2 | 262,144 -> 0 |

The store modifier does reach the hardware (write allocations drop to 0), but on this workload the kernel gets slower. Leave stores in normal mode unless a measurement on the target workload shows otherwise.

For comparison, in a build that has only the FlagTree part of the change set (upstream flir and AscendNPU-IR, CANN's `bishengir-compile`), the same bypass variant of the tutorial kernel ran in 299.3 us with 2,097,154 L2 read miss allocations: the modifier is accepted and has no effect.

The same method was applied on Ascend 910C (`Ascend910_9362`, CANN 9.1.0, AI Core at 1650 MHz). For the tutorial add the median Task Duration went from 336.7 us to 246.8 us, with paired reductions of 27.70%, 25.74%, 28.47%, 26.71% and 25.72% (median 26.71%); x/y L2 read miss allocations went from 2,097,154 -> 2. The `tle.dsa.copy` add on the same device (same inputs and tiling) gave the following:

| Bypassed transfers | Pairs | Normal | L2 bypass | x/y L2 read miss allocations | L2 write miss allocations |
|---|---:|---:|---:|---:|---:|
| the two input loads | 5 | 307.5 us | 224.2 us (-27.1%) | 2,097,154 -> 2 | 262,144 |
| the output store | 3 | 306.7 us | 312.9 us (+2.0%) | 2,097,154 | 262,144 -> 0 |
| the two input loads and the output store | 3 | 308.3 us | 313.8 us (+1.8%) | 2,097,154 -> 2 | 262,144 -> 0 |

Paired changes of Task Duration, positive = slower, where the pairs differ by more than 5 percentage points: the two input loads and the output store +14.2%, +1.4%, +2.0%.

The modifier only takes effect when the flir `TritonToLinalg` conversion and the `FlagTree-AscendNPU-IR` lowering that handle `l2_cache_mode` are in the build. With a toolchain that does not have them, the kernels compile and run correctly, but the modifier is dropped and the hardware behavior does not change.

Reproduction also requires a `bishengir-compile` that encodes `l2_cache_mode`. The backend prefers the compiler found through `PATH`. If it selects a CANN compiler without that encoding, the TTIR can carry the modifier while hardware L2 read misses remain unchanged. Check `which bishengir-compile`, use a fresh Triton cache, and confirm the effect in `L2Cache.csv`.
