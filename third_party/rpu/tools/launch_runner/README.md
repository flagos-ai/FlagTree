# launch_kernel_runner

A small CLI front-end over the **rhino-launch-kernel** runtime library
(`librhino_launch.so`). It loads a flagtree-emitted `.ref` ELF, stages one
local SPM buffer per kernel argument (with host DDR used for DMA staging), dispatches the kernel on `/dev/rpu`, and
writes the outputs back to file.

It is what the on-board test
[`../../python/test/board/lk_board_smoke.py`](../../python/test/board/lk_board_smoke.py)
runs via `RPU_LK_RUNNER`.

## Build

Requires the vendor `rhino-launch-kernel` runtime 1.0 or later installed (provides
`librhino_launch.so` + headers and the system `libHxil.so` / `librpu_api.so`).

```bash
cd third_party/rpu/tools/launch_runner
cmake -S . -B build -DCMAKE_PREFIX_PATH=/path/to/rhino-launch-kernel/install
cmake --build build
```

This produces `build/launch_kernel_runner` and `build/profile_runner`.
Point the board tests at them:

```bash
export RPU_LK_RUNNER=$PWD/build/launch_kernel_runner
export RPU_PROFILE_RUNNER=$PWD/build/profile_runner
```

### As part of the RPU backend build (optional)

The runner can instead be built together with the RPU backend by enabling the
`RPU_BUILD_LAUNCH_RUNNER` switch (OFF by default). It is declared only inside the
RPU backend CMake, so it has no effect on the main build or other backends. Pass
it through the package build:

```bash
# from the repo root, with FLAGTREE_BACKEND=rpu
export TRITON_APPEND_CMAKE_ARGS="-DRPU_BUILD_LAUNCH_RUNNER=ON -DCMAKE_PREFIX_PATH=/path/to/rhino-launch-kernel/install"
pip3 install . --no-build-isolation -v
```

The SPM runner is emitted at the stable in-tree path
`third_party/rpu/tools/launch_runner/launch_kernel_runner`, so the board test
can point at it directly:

```bash
export RPU_LK_RUNNER=$PWD/third_party/rpu/tools/launch_runner/launch_kernel_runner
```

## CI execution

The RPU workflow builds this runner from its checked-out source in
`build/rpu-launch-runner` and selects that absolute path with `RPU_LK_RUNNER`.
It also builds `profile_runner` for the packed FA/PL test ABI and selects it
with `RPU_PROFILE_RUNNER`. It logs both runner source and executable digests. The board environment must
provide the runtime package through `CMAKE_PREFIX_PATH`, its shared libraries,
and the toolchain variables described in the backend README.

The board smoke accepts `--cores 1 2 4 8`, replicates the existing inputs on
each selected core, and checks every output and trailing guard. The workflow
holds the shared board locks and fails on an occupied device.

## CLI

```text
launch_kernel_runner [options] <elf> <kernel_name> <arg_spec> ...

arg_spec:
  in:<size_bytes>:<input.bin>
  out:<size_bytes>:<output.bin>

options:
  --cores N          physical cores, 1..8 (default 1)
  --core-base B      first core, 0..7 (default 0)
  --grid X[,Y[,Z]]   blocks on each core; must match compiler metadata
  --metadata FILE   compiler metadata (default <elf>.json)
```

Export the ELF and its metadata from the same compiled kernel:

```python
import json
from pathlib import Path

Path("kernel.ref").write_bytes(kernel.asm["rpuelf"])
Path("kernel.ref.json").write_text(json.dumps(kernel.metadata._asdict(), indent=2, default=str))
```

The profile compilation path emits the REF image together with its metadata. Metadata is required
even for a single block. It records the kernel name, required block grid and a
checksum of the actual ELF bytes. It also identifies the SPM ABI and any
required physical core count; packed profile ABIs are rejected by this runner.
Missing metadata, a different kernel/ELF, or
an explicit grid that disagrees with the compiled grid is rejected before
kernel staging or dispatch. The default grid is read from metadata. The
FNV-1a checksum detects accidental artifact mismatches;
`rpu_artifacts.rpuelf` records the SHA-256 digest.

Each argument has a private local SPM allocation on each selected core.
Parameter slots `2*i` and `2*i+1` contain its low/high address halves.
Core 0 uses the existing DMA staging path; dispatches touching other cores
use each SPM host mapping because the runtime DMA helpers do not select the
per-core bank. Multi-core dispatch enables broadcast mode and checks that
allocations have identical core-relative offsets without aliasing host
mappings.

For more than one core, output paths must contain `%d`, which is replaced by
the physical core ID. Inputs containing `%d` load a distinct file per core;
other input paths are replicated. The caller supplies the per-core tensor slices.

```bash
sudo ./launch_kernel_runner --cores 8 --grid 4   kernel.ref rpu_add_kernel   'out:2048:out-core%d.bin' 'in:2048:a-core%d.bin' 'in:2048:b-core%d.bin'
```

This example requires a 1024-element add compiled with
`options={"block_split": 4}`. Every core computes its own 1024-element input;
four blocks partition that core's work into 256-element slices.

## Compile-time partitioning

`block_split` is a cached RPU compiler option. For values greater than one, its current support is canonical
unmasked FP16 add with `N % (block_split * 256) == 0`, and a split in
`1..32768`. The generated code uses the actual Triton element count,
`bid<0>()` selects a disjoint slice, and a device grid guard prevents a
mismatched launch from accessing another slice. Unsupported patterns, partial
V256 slices and incompatible explicit grids are errors.
The historical `RPU_EMIT_BLOCK_SPLIT` environment variable is rejected because
it was not included in the compilation cache key.

FA and PL already partition by their profile. They use
`contract.cores`, `contract.launch_grid` and `contract.validate_launch()`;
do not apply `block_split` or multiply the grid's Z axis by the core count.
Their packed DDR and scratch ABIs use `profile_runner`.

Check board occupancy and use the shared device lock before dispatch.
The runner does not coordinate with unrelated processes using the same cores.

## Profile manifests

The FA and PL board tests prepare a fresh ELF, packed inputs and `test.launch`
from `compile_profile(contract, board=True)`. The profile runner executes that
manifest once and writes the output buffers and a completion record:

```bash
sudo "$RPU_PROFILE_RUNNER" /path/to/test.launch /path/to/result.json
```

The manifest records `ref`, `kernel`, `cores`, `grid X Y Z`, and ordered register
bindings. A buffer row is `spm|ddr REGISTER ADDRESS_UNIT BYTES INPUT OUTPUT`;
`-` denotes a zero-initialized input or an output that is not read back.
`u16|u32 REGISTER VALUE` binds a scalar. File paths are relative to the manifest;
SPM files can use `{core}` for separate per-core data. The Python tests derive
these fields from the selected contract and check every output against their
reference, including the trailing guard.

For a complete compile, launch and numeric check, run
[`test_rpu_flashattention.py`](../../python/test/board/test_rpu_flashattention.py)
or [`test_rpu_parallel_linear.py`](../../python/test/board/test_rpu_parallel_linear.py)
with `--require-board`. Use the standalone build above for both runners.

For a separate build host, prepare cases with `--prepare-only --output DIR`.
On the board, set `RPU_PROFILE_RUNNER` and run:

```bash
python3 third_party/rpu/python/test/board/_profile_board.py DIR/CASE
```

This entry checks prepared-file identities, takes the shared board locks,
executes the runner and writes its execution receipt. Return the outputs and
receipt to the build host and run the family script with
`--check-only --output DIR` and the same `--cases` selection.
