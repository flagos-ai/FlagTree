# Flagtree Third Party Backend - RPU Accelerator Support

## Overview

Flagtree Third Party Backend for the **Rhino RPU** accelerator, providing the Triton compiler backend and the test suite for developing and deploying Triton kernels on RPU hardware.

The Rhino RPU is an AI accelerator from **Huixi Intelligence** (辉羲智能, [rhino.auto](https://www.rhino.auto/)), a company building high-performance, low-power compute platforms and chips for embodied AI and autonomous driving.

> 中文版: [README_cn.md](./README_cn.md)

## Prerequisites

- aarch64 Linux board with the RPU device node (`/dev/rpu`) and kernel module
- Hxcc toolchain (providing `bin/hxcc`)
- RPU launch runtime library `rhino-launch-kernel` (ships `librhino_launch.so`), plus the `launch_kernel_runner` CLI built against it (see "On-board launch_kernel check")
- Minimum 24 GB RAM and 60 GB free disk (clean build is ~18-25 minutes on a 24-core board)
- Python 3.10+, `cmake >= 3.20`, `ninja`, a recent `pip`

## Environment Preparation

### 1. Pull Source Code

```bash
cd ~
git clone https://github.com/flagos-ai/FlagTree.git
cd FlagTree
git checkout main
```

### 2. Install RPU Driver and Runtime

Install the RPU kernel driver (provides `/dev/rpu`) and the `rhino-launch-kernel` runtime **library** (`librhino_launch.so`, used by the on-board launch_kernel test) per vendor instructions. Verify the device node:

```bash
ls /dev/rpu
```

### 3. Prepare the Hxcc Toolchain

The RPU backend uses the official Hxcc 1.1.0 compiler and its bundled
headers to compile generated RPU-C into executable REF files. Point
`HXCC_ROOT` at the toolchain install prefix containing `bin/hxcc`:

```bash
# Toolchain layout:
#   $HXCC_ROOT/bin/hxcc
#   $HXCC_ROOT/lib/...
export HXCC_ROOT=/opt/rpu/hxcc
```

Contact the vendor to obtain the toolchain.

## Build and Install

### 1. Configure Build Environment

```bash
export FLAGTREE_BACKEND=rpu
export MAX_JOBS=8                # tune to available RAM
```

### 2. Install Python Dependencies

```bash
cd ~/FlagTree/python
pip3 install -r requirements.txt
```

### 3. Build and Install Package

```bash
cd ~/FlagTree

# Initial build
pip3 install . --no-build-isolation -v

# Rebuild after source changes
pip3 install . --no-build-isolation --force-reinstall -v
```

The Triton support libraries are downloaded automatically from the public oaitriton blob the first time setup runs; no manual action needed.

## Compile a profile

A profile specifies an operator family's data layout, arithmetic and launch
geometry. Set `HXCC_ROOT` as above and enable the RPU AOT driver on the
build host with `export TRITON_RPU_ACTIVE=1`.

```python
from triton.backends.rpu.profile import (
    compile_profile, get_fa_profile, get_pl_profile,
)

attention = compile_profile(get_fa_profile("packed_a"), board=True)
linear = compile_profile(get_pl_profile("PL-PACKED-C-O"), board=True)

print(attention.asm["ttir"], attention.asm["rpuplan"])
print(linear.asm["rpurc"], linear.asm["rpuelf"])
```

| Family | packed presets | Arithmetic and layout |
| --- | --- | --- |
| FlashAttention | `packed_a`, `packed_b`, `packed_c` | Each preset specifies its attention shape, packed layout and scalar arguments. |
| ParallelLinear | 16 configurations in `PL_PROFILES` | FP16 input, packed weights and output; full local-K FP32 accumulation, followed by optional bias and FP16 rounding. |

`FA_PROFILES` and `PL_PROFILES` list the optional model presets in
[backend/presets.py](./backend/presets.py). Existing imports from
`triton.backends.rpu.profile` remain available. The `fa_profile()` and
`pl_profile()` factories construct custom configurations within the supported
contracts; `pl_profile()` also supports K128-panel FP16 carry.
Both families use `RPUProfileContract.validate()` and `compile_profile()`.
The packed FA presets use eight cores and their derived launch grids. PL core
counts and tiling are configurable within the contract's alignment and SPM limits.

### User-defined kernels and supported layouts

`compile_profile()` is a convenience layer that constructs Triton kernels.
The standard backend also accepts user-written kernels through
`triton.compile(ASTSource(...), target=GPUTarget("rpu", "rpu-v1", 1))`;
the graph and its layout/ABI attributes must satisfy the same matcher and
Plan checks. See the independent kernels in
[the compile tests](./python/test/unit/test_rpu_compile_independent_kernels.py)
for the standard entry, and [the family compile adapter](./backend/compile.py)
for FA/PL attribute construction.

| Layout / family | Supported execution contract |
| --- | --- |
| FA packed KV cache | 1–8 cores, packed KV heads dividing the core count, power-of-two Q/KV tiles of 16–128, and FP16 storage D16–D256; masks and logical tails are validated by `FAConfig.validate()`. |
| FA image minibatch | Eight cores; Q and KV tile sizes are powers of two of at least 16 that divide the image span, with at least two Q tiles per image. |
| packed FA layouts | The three fixed shape/layout/ABI contracts; use a generic layout when its supported semantics match a new workload. |
| FP16 PL | Row/column partition, optional bias; `full_f32` and `panel_half_carry` are distinct accumulation/rounding contracts. |

The FA and PL profiles use FP16 input and output tensors. FP32 input and output are reserved for future work.

Generic FA bounds the query length and per-core Q row stride to 32767. Packed KV and additive-mask byte offsets must fit signed 32-bit addressing. Each launch-grid dimension is at most 65535.

Model shapes and tuning choices live in the optional presets module.
Compiler constraints for fixed packed layouts remain in the matcher and
verifier because they describe the generated graph and external ABI.

For example, save and run this standalone add kernel:

```python
import triton
import triton.language as tl
from triton.compiler import ASTSource
from triton.backends.compiler import GPUTarget

@triton.jit
def add(out, x, y, N: tl.constexpr):
    i = tl.arange(0, N)
    tl.store(out + i, tl.load(x + i) + tl.load(y + i))

source = ASTSource(add, signature={"out": "*fp16", "x": "*fp16", "y": "*fp16"},
                   constexprs={(3,): 256})
kernel = triton.compile(source, target=GPUTarget("rpu", "rpu-v1", 1),
                        options={"num_warps": 1})
print(kernel.asm["rpurc"])
```

### Lowering and execution

The compilation path is Triton → TTIR → Plan → RPU-C → instructions → binary.
`kernel.asm` exposes `ttir`, `rpuplan`, `rpuexec`, `rpurc` and executable
REF bytes in `rpuelf`. The implementation starts in [backend/compile.py](./backend/compile.py)
and [backend/kernel_source.py](./backend/kernel_source.py); the
[RPUProfileMatcher](./lib/RPUTransforms/RPUProfileMatcher.cpp) checks the
supported graph patterns before Plan verification and RPU-C emission.

Execution is AOT compilation followed by an external runtime launch; the
Triton JIT launcher is not implemented. `board=True` selects the board ABI.
The in-repo `profile_runner` and family board tests prepare packed DDR/SPM
buffers and execute FA/PL through the vendor launch runtime. `contract.cores` specifies the
physical core count and `contract.launch_grid` the grid per core. Call
`contract.validate_launch(cores=cores, grid=grid)` before dispatch.
For PL, `contract.grid[2]` is the logical core index. Row partitioning produces
per-core partial sums for the caller to reduce; column partitioning produces
per-core column slices. The full-K PL signature is `(y, x, w[, bias])`.

The SPM [launch runner](./tools/launch_runner/README.md) provides `--cores`,
`--grid` and required ELF-bound `--metadata`. Automatic `block_split`
partitions supported add graphs. FA/PL use the partition and launch geometry
defined by their profiles.

### Adding an operator family

Extend the shared [contract](./backend/contract.py),
[kernel builder](./backend/kernel_source.py) and
[compile entry](./backend/compile.py), then implement C++ validation in
[RPUProfileContract.h](./lib/RPUTransforms/RPUProfileContract.h), graph recognition
in [RPUProfileMatcher.cpp](./lib/RPUTransforms/RPUProfileMatcher.cpp), and the
corresponding Plan verifier/emitter. Add family tests under
[python/test/unit](./python/test/unit).

## Test Validation

### Unit tests

The compile tests drive the real toolchain, so set `HXCC_ROOT` first (the
directory containing `bin/hxcc`). If it is unset or its path is missing, the
tests stop with a clear message naming the variable.

```bash
cd ~/FlagTree
export HXCC_ROOT=/opt/rpu/hxcc
unset TRITON_RPU_ACTIVE
pytest -s third_party/rpu/python/test/unit
```

The suite covers the compile pipeline and per-op contracts.

The unit suite and on-board launch tests use the official Hxcc 1.1.0
compiler and its bundled headers. Generated kernels and native RPU-C performance
references use the same release and compilation options.
To check the public profile entry alone, run
`pytest -q third_party/rpu/python/test/unit/test_rpu_profile_contract.py`.

### On-board numerical checks

Build the launch tools from the same checkout as the backend. The installed
vendor runtime must provide its CMake package, headers and device libraries.

```bash
cmake -S third_party/rpu/tools/launch_runner -B build/rpu-launch-runner \
    -DCMAKE_PREFIX_PATH=/path/to/rhino-launch-kernel/install
cmake --build build/rpu-launch-runner --parallel 2
export RPU_LK_RUNNER=$PWD/build/rpu-launch-runner/launch_kernel_runner
export RPU_PROFILE_RUNNER=$PWD/build/rpu-launch-runner/profile_runner
python3 third_party/rpu/python/test/board/lk_board_smoke.py --require-board --cores 1 2 4 8
python3 third_party/rpu/python/test/board/test_rpu_flashattention.py --require-board
python3 third_party/rpu/python/test/board/test_rpu_parallel_linear.py --require-board
```

Run these checks on an available board with `/dev/rpu`, NumPy and the compiler
environment above. The SPM smoke checks each selected core's output and guards.
The FA/PL tests compile through `compile_profile()`, run the emitted ELF with
its profile geometry, and compare deterministic inputs against NumPy references.
FA/PL require every element to satisfy
`abs(actual - reference) <= 0.005 + 0.01 * abs(reference)`, together with
per-head/per-core cosine similarity of at least 0.9999 and intact output guards.
FA covers both control and nonuniform attention inputs; CPU regressions reject
half-amplitude outputs and substitution of masked V averages for attention.
`--require-board` makes missing execution prerequisites fail.

For separate build and execution hosts, use `--prepare-only --output DIR`
on the build host. On the board, set `RPU_PROFILE_RUNNER` and run
`python3 third_party/rpu/python/test/board/_profile_board.py DIR/CASE`
for the prepared case directories. Then use `--check-only --output DIR`
on the build host. Keep the prepared files, outputs and execution receipts
together; the checker verifies their recorded identities before comparison.

See the [launch tools](./tools/launch_runner/README.md) for ABI details and
optional integration with the backend package build.
