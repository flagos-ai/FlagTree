# TLE x FlagCX on Enflame (GCU) — Implementation Reference

Self-contained notes for adding FlagCX-backed TLE distributed support to the
enflame backend. Nvidia is the reference path; only the delta is described here.
Scope of this file: frontend (Python + FlagCX host API) plus the compiler /
launcher plumbing needed for parameter injection and bitcode attachment.
Device-side lowering of FlagCx ops is tracked separately.

Code snapshot used to write this: flagtree `triton_v3.6.x_new` @ `f9383714b`;
FlagCX checkout with the new `bindings/ir/enflame` (uncommitted at the time).

Architecture overview (shared layers + the two parallel stacks):
[`tle-flagcx-architecture.svg`](tle-flagcx-architecture.svg) /
[`tle-flagcx-architecture.png`](tle-flagcx-architecture.png) /
[`tle-flagcx-architecture.mmd`](tle-flagcx-architecture.mmd).

```mermaid
flowchart TB
  subgraph SHARED["Shared, backend-neutral"]
    direction TB
    A["1 TLE frontend - triton.experimental.tle.language<br/>device_mesh · shard_id · n_pes · remote(space=device|cluster|node)<br/>distributed_barrier · signal / signal_wait · create_dist_tensor · get_mem_pool"]
    B["2 Host runtime provider interface - communication.py<br/>dist_backend · set_device · compile_allocator · pluggable_allocator · make_mem_pool<br/>flagcx_wrapper.py (ctypes -> libflagcx.so): CommInitRank · WindowRegister · DevComm/DevMemCreate<br/>DistributedRtContext(mem, comm) <- jit.py injects two i64"]
    A --> B
  end

  B --> N3
  B --> E3

  subgraph NV["NVIDIA path (reference)"]
    direction TB
    N3["3 Runtime provider<br/>_CudaCommunicationRuntime<br/>torch.cuda · NCCL · CUDAPluggableAllocator · torch.cuda.MemPool"]
    N4["4 Compile and launch<br/>Options.extern_libs + llvm.link_extern_libs + O3<br/>driver.py: flat_signature prepends *i64"]
    N5["5 Mid-end lowering<br/>tle abstract ops -> FlagCx ops -> FlagCxOpToLLVM -> NVPTX"]
    N6["6 FlagCX libraries<br/>device: libflagcx_device.bc (NVPTX triple)<br/>host: libflagcx.so + NCCL adaptor"]
    N7["7 Platform<br/>NVIDIA GPU · CUDA · NCCL · torch + torch.cuda"]
    N3 --> N4 --> N5 --> N6 --> N7
  end

  subgraph EF["Enflame GCU path"]
    direction TB
    E3["3 Runtime provider<br/>GcuCommunicationRuntime<br/>torch.gcu · cpu:gloo,gcu:eccl · GCUPluggableAllocator · MemPool(no_split)"]
    E4["4 Compile and launch<br/>make_ttir: add_params_for_distribution · --gcu-attach-target l=bc<br/>GcuLauncher: signature + constant indices shifted by 2"]
    E5["5 Mid-end lowering<br/>tle abstract ops -> TritonToGCU.TLEFlagCxDistributeOpToGCU<br/>-> gcu.extern_device_call(libflagcx, flagcxDev*) -> GCU ISA"]
    E6["6 FlagCX libraries<br/>device: libflagcx_device.bc (gcu-enflame-tops, gcu400)<br/>host: libflagcx.so + ECCL adaptor + topsrt"]
    E7["7 Platform<br/>Enflame GCU · ECCL · TOPS runtime · torch + torch_gcu"]
    E3 --> E4 --> E5 --> E6 --> E7
  end

  N6 -. "same flagcxDev* symbols, different triple" .- E6
```

Only 5 swap points: device API · bootstrap process group · allocator/mem
pool · lowering backend · device bitcode triple.

---

## 1. Nvidia path in one screen

```text
host: torch.distributed(nccl) bootstrap
      flagcxCommInitRank -> flagcxCommWindowRegister(SYMMETRIC)
      -> flagcxDevCommCreate -> flagcxDevMemCreate
      -> GetDevicePtr x2 -> DistributedRtContext(mem, comm)
inject: compiler pass TleAddDistributedParams inserts i64,i64 (named
        device_comm_ptr/device_mem_ptr); driver flat_signature inserts two
        slots; jit.run passes [comm, mem] before the bound args
lower:  FlagCx ops -> calls to flagcxDevCommGetIntraRank / GetIntraSize /
        GetRank / flagcxGetIntraPointerC / flagcxDevBarrier* /
        flagcxDevSignal* / flagcxDevNet*
link:   llvm.link_extern_libs(libflagcx_device.bc, LinkOnlyNeeded), then O3
```

Key files:

- `third_party/nvidia/backend/distributed.py` — env switch + 4 path candidates
- `python/triton/experimental/tle/language/communication.py` — host runtime
- `python/triton/runtime/_distributed.py` — `DistributedRtContext`, lite mode
- `python/triton/runtime/jit.py:793-795` — `dist_param += [comm_ptr, mem_ptr]`
- `third_party/nvidia/backend/driver.py:222-224` — flat_signature insertion
- `third_party/nvidia/backend/compiler.py:337-340, 623-627` — pass + link
- `third_party/tle/dialect/lib/Transforms/TleAddDistributedParams.cpp:52-70`

Naming trap (behavior is correct, names are not): the constructor is called as
`DistributedRtContext(dev_mem_ptr, dev_comm_ptr)`, so `_comm_ptr` holds DevMem
and `_mem_ptr` holds DevComm. Slot 0 (`device_comm_ptr`) is DevMem, slot 1
(`device_mem_ptr`) is DevComm; every lowering reads `func.getArgument(1)`.

---

## 2. What enflame already has

| Capability | Where |
|---|---|
| FlagCX ECCL window registration (`ecclCommWindowRegister`, flags passthrough) | FlagCX `flagcx/adaptor/ccl/eccl_adaptor.cc:110-129` |
| `ECCL_WIN_COLL_SYMMETRIC == 0x1 == FLAGCX_WIN_COLL_SYMMETRIC` | `/usr/include/eccl.h:269`, `flagcx.h` |
| DevComm / DevMem / GetDevicePtr device-API backend | FlagCX `flagcx/adaptor/device_api/eccl_dev_api_backend.cc` |
| `flagcxMemAlloc/Free` in ctypes wrapper | FlagCX `src/flagcx/api.py:373-377` |
| `--gcu-attach-target ... l=<bc>` extern-lib mechanism | `third_party/enflame/backend/compiler.py:345-386` |
| `triton._C.libtriton.tle.passes.add_params_for_distribution` present | `third_party/tle/triton_tle.cc:1190` |
| `torch.gcu.GCUPluggableAllocator / MemPool / use_mem_pool` | torch_gcu (verified in 73 container) |
| `dist` backend list contains `eccl`; `libefml.so` loadable | 73 container |

Hard blocker today: `triton.backends.enflame.distributed` does not exist, so
`communication.enabled` is False and the whole TLE distributed API is silently
disabled on GCU.

---

## 3. FlagCX artifacts for enflame

```bash
cd /home/xingxing.li/aicompiler_3.0/flagcx/FlagCX
make USE_ENFLAME=1 -j                     # build/lib/libflagcx.so
make USE_ENFLAME=1 DEVICE_BITCODE_ARCH=gcu400 device_bitcode -j
                                          # build/lib/libflagcx_device.bc
```

`bindings/ir/enflame/Makefile` uses TOPS tools:

- `topscc -dbc -O3 -std=c++17 -arch gcu400 -D__clang_llvm_bitcode_lib__ ...`
  (`-dbc` = device-only bitcode; topscc rejects `-O1`/`-O2`)
- strip `@llvm.used`, then
  `opt --passes=internalize,inline,globaldce -internalize-public-api-file=../public_symbols.txt`
- no `llvm-as`/`llvm-dis` in the TOPS SDK: convert with `opt -S` / `opt`
- checks: all `public_symbols.txt` defined, `opt --passes=verify`, triple is
  `gcu-enflame-tops`

Verified output: `target triple = "gcu-enflame-tops"`, 162 defines, all public
symbols present, 253 KB.

---

## 4. Frontend work list (enflame)

1. `third_party/enflame/backend/distributed.py` (copy nvidia; bitcode is
   required, unlike iluvatar's `required=False`).
2. FlagCX artifacts are generated, not committed (same as nvidia). Two flows,
   mirroring `FlagCXRegistrar`:
   - **flagcx wheel installed** (default): `EnflameFlagCXRegistrar` copies
     `flagcx/api.py`, `flagcx/include/`, `flagcx/lib/libflagcx.so` and
     `flagcx/lib/libflagcx_device.bc` into the triton tree before `build_py`.
   - **no wheel**: exactly like nvidia, the FlagCX submodule the build
     downloads (or `FLAGCX_SRC_DIR`) is compiled in place with the same
     cache -> `build/lib` -> `make USE_ENFLAME=1 ... device_bitcode` flow.
     No local copy is made and no checkout path is baked into the source.
   Destinations: `triton/experimental/tle/language/{flagcx_wrapper.py,include/}`,
   `triton/backends/enflame/flagcx_wrapper.py`, `triton/_C/libflagcx.so`,
   `triton/backends/enflame/lib/libflagcx_device.bc`.
3. `communication.py` backend abstraction (final design: runtime provider):
   - `communication.py` has no per-backend branches: `_runtime = getattr(
     flagcx_rt_conf, "communication_runtime", None) or
     _CudaCommunicationRuntime()`, and the six call sites (PG backend,
     set_device, allocator compile, allocator class, MemPool, uid tensor)
     always call the provider. `_CudaCommunicationRuntime` in the same file is
     the nvidia/iluvatar default running the original CUDA/NCCL code.
   - The GCU implementation lives in
     `third_party/enflame/backend/gcu_communication.py` and is published from
     `distributed.py` with `communication_runtime = GcuCommunicationRuntime()`.
   - GCU specifics: `cpu:gloo,gcu:eccl` (probe `libefml.so`, fall back to
     `gloo`); `torch.gcu` device module (torch.cuda is not an alias);
     gcc-built allocator plugin (`load_inline` has no GCU path; link
     `-lflagcx -ltopsrt`); `GCUPluggableAllocator` + `MemPool(no_split=True)`
     (4KB alignment); the unique-id tensor stays on the host for the
     composite PG.
   - The pool must be backed by `flagcxMemAlloc(flagcxMemCCL)`; plain torch
     memory (either allocator backend) cannot be registered as a symmetric
     window (verified on 172).
   - nvidia/iluvatar do not define `communication_runtime`, so they run the
     original CUDA/NCCL code. Do not add `FLAGTREE_BACKEND` branching here.
4. launcher parameter injection (see section 5).
5. `compiler.py` / `backend.py` (option A parameter injection, same as nvidia):
   - `make_ttir`: when lite mode, call
     `tle.passes.add_params_for_distribution(pm)`; raise if the pass is
     missing (do not silently skip, or the launcher slots would mismatch)
   - `GcuLauncher.__init__`: when lite mode, prepend two `"*i64"` entries to
     `signature`; shift `constants` path keys and `ptr_int_args` by +2
   - stamp `metadata['tle_flagcx']` when TTIR uses distributed ops;
     `make_llir` appends `libflagcx_device.bc` to `extern_libs`; `hash()`
     includes the bc content hash
   - `GCUBackend.load_dialects` probes `_lt.distributed`, which does not exist;
     TLE is registered via `_lt.tle`
6. `python/setup_tools/`:
   - `setup_helper.py:42` `FLAGCX_SUPPORT_BACKENDS` add `"enflame"`
   - `utils/enflame.py`: `EnflameFlagCXRegistrar` + `handle_flagcx`
     (device cmd: `make -C bindings/ir/enflame BITCODE_LIB_ARCH=gcu400 ...`;
     host cmd: `make USE_ENFLAME=1 ...`; cache per arch; copy wrapper/include/bc)
   - flagcx submodule pinned commit must contain `bindings/ir/enflame`
7. `third_party/enflame/backend/tle_supported.py` already whitelists
   `distributed_barrier`/`remote`/`sharding`; `signal`/`signal_wait` are not in
   `TLE_PRIMITIVES`, so no whitelist change is needed yet.

FlagCX host-side unknowns to verify: 4KB alignment of `flagcxMemAlloc`; how the
ECCL device API consumes `barrierCount=8/intraBarrierCount=8/interSignalCount=8/
interCounterCount=8`; `intraScratchBytes` missing from the ctypes struct (legacy
10-field ABI); `libflagcx.so` rpath for eccl/topsrt.

### 4.1 Verified on 172 (2026-11-17)

Environment: torch 2.11.0+cpu + torch_gcu, ECCL 4.1.4+tops1.7, TOPS 4.1.6,
FlagCX 1.0.0 (`build/lib/libflagcx.so` resolves libeccl/libtopsrt/libefrt).

Allocator / MemPool:

- `GCUPluggableAllocator(so, alloc_name, free_name)` expects
  `void* alloc(size_t size, int device, topsStream_t stream)` and
  `void free(void* ptr, size_t size, int device, topsStream_t stream)`
  (same shape as CUDA).
- `MemPool` takes the **raw handle**, not the Python wrapper:
  `pool = torch.gcu.MemPool(alloc.allocator(), no_split=True)`. Passing the
  wrapper raises the pybind `TypeError` (`GCUCachingAllocator::GCUAllocator`
  expected). `change_current_allocator` takes the wrapper.
- `with torch.gcu.use_mem_pool(pool): ...` works; a triton kernel ran on pool
  memory correctly.
- Alignment: a default pool splits segments, so the second tensor lands at
  +512B. `no_split=True` gives each tensor a 4KB-aligned segment.
- `torch.cuda.MemPool` / `torch.cuda.memory.CUDAPluggableAllocator` /
  `torch.cuda.set_device` are **not** aliases of `torch.gcu.*` (identity check
  False); `communication.py` needs explicit branching.

Symmetric window:

- Only ECCL-managed memory can be registered:
  `flagcxMemAlloc(&p, size, flagcxMemCCL)` on enflame maps to `ecclMemAlloc`
  (FlagCX `flagcx/adaptor/ccl/eccl_adaptor.cc:92-97`).
- A plain `torch.ones(..., device="gcu")` buffer fails in
  `flagcxCommWindowRegister` with `FLAGCX error: Not implemented` plus ECCL
  `efdrvMemRetainAllocationHandle No VMM mapping found`, under both
  `PYTORCH_GCU_ALLOC_CONF` backends (`native` and `topsMallocAsync`).
- A MemPool backed by a `flagcxMemAlloc` plugin was validated end-to-end:
  4KB-aligned tensor -> window register OK -> DevComm/DevMem create OK.
  The plugin must link `-lflagcx -ltopsrt` and call
  `flagcxMemAlloc(&p, size, flagcxMemCCL)` / `flagcxMemFree(p, flagcxMemCCL)`.

Device pointer translation:

- `topsPointerGetAttribute(..., TOPS_POINTER_ATTRIBUTE_DEVICE_POINTER=3, ptr)`
  returns status 0 and the **same** address for: FlagCX pool buffer,
  `flagcxDevMemGetDevicePtr`, `flagcxDevCommGetDevicePtr`; MEMORY_TYPE is 2
  (device). `translateToDevicePtr()` is therefore a no-op for these values;
  raw i64 args are correct.
- Avoid `topsPointerGetAttributes` (plural, struct form): it segfaulted on the
  FlagCX dev pointers in one run and returned an odd alias for the pool buffer.
  The GCU launcher uses the singular call, which is safe.

### 4.2 TTIR-only runs and the toolkit blocker (2026-11-17)

- GCU test ports live in
  `third_party/enflame/python/test/tle/distribute_flagcx/`; keep
  `python/test/tle/unit/` unchanged for enflame.
- `bash test_tle_get_local_pe.sh ttir` sets `MLIR_ENABLE_DUMP=1`,
  `TRITON_KERNEL_DUMP=1`, `TRITON_ALWAYS_COMPILE=1` and runs 2 ranks. The TTIR
  lands in `~/.triton/dump/<hash>/<kernel>.ttir`.
- Full mode (`bash test_tle_get_local_pe.sh`) currently stops after TTIR:
  `toolkit.gcu_compiler_opt` invokes
  `$TRITON_GCU_PATH/bin/gcu-compiler-opt` (172: `/opt/triton_gcu/bin`), whose
  dialect list has no `tle`:
  `error: operation being parsed with an unregistered dialect`.
  The wheel's `triton-gcu400-opt` does register `tle`, so a toolkit rebuilt
  from a TLE-enabled tree is required for the TTGIR/LLVM stages.
- Observed TTIR with `FLAGTREE_LITE_DIST=1` already starts with
  `%device_comm_ptr: i64`, `%device_mem_ptr: i64`, then the user args, and
  contains `"tle.get_device_id"`.

### 4.3 FlagCX/ECCL capability limits on 172 (2026-11-17, verified)

FlagCX on 172 (ECCL 4.1.4+tops1.7) supports **intra only**, and
`flagcxGetIntraPointerC` is **write-only**:

| Path | 172 status |
|---|---|
| IntraRank / IntraSize / Rank queries | works |
| remote store through `flagcxGetIntraPointerC` (put) | works |
| remote load through `flagcxGetIntraPointerC` (get) | device SIP error |
| `flagcxDevBarrier*` team INTRA | works |
| `flagcxDevSignalInc/Add` | SIP error: the remote signal is a read-modify-write |
| wait handshakes needing remote signals | blocked by the same limit |

- Only `ecclMemAlloc` / `flagcxMemAlloc(flagcxMemCCL)` memory registers as a
  symmetric window; `topsExtMallocWithFlags(topsMallocHostAccessable)` memory is
  rejected (`FLAGCX error: Not implemented`).
- `FLAGCX_VMM_ENABLE=0` also makes window registration fail; keep the default 1.
- Device-side window fields on 172: both ranks report the same
  `lsaFlatBase`, `stride4G=0x24`; only the local LSA alias is mapped in each
  process, which is why peer reads fault.
- GCU test ports and the status matrix live in
  `third_party/enflame/python/test/tle/distribute_flagcx/`.

---

## 5. Passing the two device pointers into a GCU kernel

GCU launcher facts (all in `third_party/enflame/backend/backend.py`):

- `GcuLauncher.__init__` (718-736) builds the C launcher from `src.signature`;
  there is no nvidia-style `flat_signature` dict in driver.py.
- `generate_launcher` (337) emits `_launch(..., <arg_decls>)` and
  `void *params[] = { &arg0, &arg1, ... }` (399-403). The kernel receives the
  address of each launcher-local variable, so a plain `i64` slot is 8 bytes of
  value, exactly what an `i64` kernel param expects.
- For every signature type starting with `*`, the launcher emits
  `getPointer(_arg{i}, i)` (387-391) and passes `ptr_info.dev_ptr` (376-385).
  `getPointer` (534-574) **accepts a Python int** via `PyLong_Check` and treats
  it as a device pointer; tensors go through `data_ptr`. `topsDeviceptr_t` is
  `typedef void*` (`/opt/tops/include/tops/driver_types.h:54`).
- `translateToDevicePtr()` is applied only to plain `i64/u64` entries listed in
  `metadata['ptr_int_args']` (382-383), and `collect_ptr_int_args` (181-207)
  only scans TTIR `int_to_ptr`. TLE lowering emits `int_to_ptr` in LLVMIR, so
  the injected params will not be collected.

Options for the two context values:

**Decision (2026-11-17, revised): option A — launcher-level injection, exactly
like nvidia/iluvatar.** The earlier option C implementation touched `jit.py`
and `_distributed.py`; those changes were reverted so that non-enflame runtime
code stays untouched.

| Option | How | Trade-off |
|---|---|---|
| **A. `*i64` in launcher (CHOSEN)** | compiler pass prepends two i64 params; `GcuLauncher.__init__` prepends two `*i64` slots (constants +2, ptr_int_args +2) | identical to nvidia/iluvatar; jit passes `[None, None]` and `getPointer(None)` yields nullptr. Real pointers still come from the constexpr `device_dptr` constants baked at trace time |
| B. plain `i64` in launcher | same insertion with `i64` | requires real values (None -> PyArg "l" TypeError), i.e. the `current_distributed_context` change |
| C. JIT parameter injection (earlier choice, reverted) | inject two params + kwargs before the binder runs | works but edits shared `jit.py`/`_distributed.py`; see the checklist below for why it is invasive |
| D. no injection | require every TLE distributed call to pass `device_dptr` explicitly | zero launch-path changes; API ergonomics cost |
| E. out-of-band | device global symbol + `topsMemcpy` per launch | rejected: symbol lookup + copy + sync per launch |

### A implementation (current)

- `third_party/enflame/backend/compiler.py` `make_ttir`: when
  `DistributedRtContext().is_lite_mode`, call
  `tle.passes.add_params_for_distribution(pm)`; raise if the pass is missing.
- `third_party/enflame/backend/backend.py` `GcuLauncher.__init__`: when lite
  mode, prepend two `"*i64"` entries to `signature`, shift `constants` keys by
  +2 and `ptr_int_args` by +2.
- `signature` keys are ints, but `constants` keys are index **paths** (tuples,
  e.g. `(1,)`; nested constexprs go deeper). Shift only the leading element:
  `(i,) -> (i+2,)`, `(i, j) -> (i+2, j)`. A plain `k + 2` raises
  `TypeError: can only concatenate tuple (not "int") to tuple` at launcher
  construction.
- `python/triton/runtime/jit.py` and `_distributed.py`: **unmodified**. jit's
  legacy path passes `[ctx.comm_ptr, ctx.mem_ptr]`, which are `None`; `*`
  arguments accept `None` as nullptr (backend.py `getPointer`, line ~542).
- The injected parameters are therefore 0; real values come from the constexpr
  `device_dptr` (`_parse_src_arg` -> `builder.get_int64(ctx[i])`). An op that
  omits `device_dptr` would read 0 via the `func.getArgument(1)` fallback, the
  same limitation nvidia/iluvatar have.
- Verified on 172 (2026-11-23, 2 GCUs): `test_tle_get_local_pe`,
  put-based `test_tle_distributed_d2d`, and `test_tle_d2d_barrier` all pass
  with the shared files unmodified; the TTIR shows the two
  `tt.name = "device_comm_ptr"/"device_mem_ptr"` i64 params inserted by the
  compiler pass.

### C implementation checklist (alternative, not used)

1. Inject in `JITFunction.run` **before** `self.device_caches[device]` is
   touched, and only when lite mode is active (`FLAGTREE_LITE_DIST` +
   `_init_count == 1` + communication enabled). Guard idempotency: the params
   must be added exactly once per JIT function.
2. `DistributedRtContext.add_args_to_jitfunction` (`_distributed.py:73-96`) is
   **not sufficient as written**:
   - it mutates only `self.params`;
   - `create_function_from_signature` (`jit.py:421-426`) asserts
     `len(sig.parameters) == len(kparams)` and builds the binder from
     `self.signature`, so the matching `inspect.Parameter` entries must also
     be prepended to `self.signature`;
   - **the traced AST is parsed from `self.src`**, and
     `visit_FunctionDef` (`code_generator.py:676-690`) zips the AST argument
     names with the prototype types. Prepending to the signature alone makes
     the first user argument absorb an injected `i64` type (observed as
     `Unsupported ptr type ... in tl.store`). Rewrite the source with
     `_unsafe_update_src()` (insert the two names right after `def name(`)
     before clearing the hash;
   - `self.arg_names` (`jit.py:835`) and `self.constexprs` (index-based) go
     stale;
   - the two new `KernelParam`s are created with
     `do_not_specialize=False`, so the runtime pointer values would enter the
     specialization and the cache key would change on every launch. They must
     be created with `do_not_specialize=True` and
     `do_not_specialize_on_alignment=True`.
3. Invalidate `self.device_caches` (`defaultdict(self.create_binder)`,
   `jit.py:838`) after mutating params, otherwise the binder and kernel caches
   were built for the old signature.
4. Remove or gate the legacy `dist_param += [ctx.comm_ptr, ctx.mem_ptr]` in
   `jit.py:793-795`; otherwise the values are passed twice.
5. Do **not** run `TleAddDistributedParams` on this path — the MLIR function
   already gets the two params from the JIT signature. For enflame that means
   `compiler.py` simply does not call `add_params_for_distribution`.
6. Order is `[comm, mem]`; the binder's dict follows signature order, so
   `bound_args.values()` already starts with the two values.
7. Audit `launch_metadata` (`jit.py:566-575` zips `src.fn.arg_names` with the
   args) and `validate_remote_launch_bindings` for the two extra leading values;
   they matter only for kernels that define `launch_metadata`.

Calibration: passing a Python int to a `*i64` slot does NOT fail parsing;
`getPointer`'s first branch is `PyLong_Check` (`backend.py:534-541`), and
`topsDeviceptr_t` is `typedef void*`. Option A would work too; C was chosen to
keep injection in one place (the JIT signature) instead of duplicating it in
the launcher.

### C status (historical: implemented, then reverted in favour of A)

Option C was implemented first and verified on 172; it was then reverted so
that `jit.py` / `_distributed.py` stay untouched. The notes are kept because
the AST/signature pitfalls below still apply if C is ever revisited.

- `python/triton/runtime/_distributed.py`: `current_distributed_context()`
  plus a class-level pointer to the last fully-initialised context (the JIT
  used to construct an empty context, whose pointers were `None`).
- `python/triton/runtime/jit.py`: `JITFunction._enable_distributed_params()`
  (source rewrite + signature + params + cache invalidation), prepends the two
  values before binding; the legacy `dist_param` path is kept for non-enflame
  backends.
- Verified on 172 (torchrun, 1 rank, 2 GCUs): TTIR starts with
  `%device_comm_ptr: i64` / `%device_mem_ptr: i64`; the kernel launches twice
  with values; a kernel launched without FlagCX is unaffected.
- Not yet exercised: attaching `libflagcx_device.bc` (requires the FlagCx
  lowering, which enflame does not have yet). `compiler.py` already stamps
  `metadata['tle_flagcx']`, appends the bitcode to `extern_libs`, and includes
  the bitcode hash in `options.hash()`.

---

## 6. Minimal validation (2-GCU node: 172)

73/74 each have a single GCU, so cross-rank checks only work on 172 (2 cards).
Sibling enflame tests live in
`third_party/enflame/python/test/tle/distribute_flagcx/`.

```bash
# 1. module resolves and paths are found
python3 -c "import triton.experimental.tle.language.communication as c; print(c.enabled)"

# 2. host-only 2-PE flow (no kernel): InitRank -> WindowRegister(symmetric)
#    -> DevCommCreate -> DevMemCreate -> GetDevicePtr
#    check data_ptr % 4096, window flag 0x1

# 3. lite-mode compile (FLAGTREE_LITE_DIST=1)
#    expect: TTIR starts with two i64 args named device_comm_ptr/device_mem_ptr
#    (inserted by the compiler pass); the launcher C source has two extra
#    "*i64" slots parsed as PyObject* and resolved by getPointer(None) -> 0.

# 4. end-to-end (2 ranks)
bash run_2p.sh test_tle_distributed_d2d.py     # remote put
bash run_2p.sh test_tle_d2d_barrier.py         # put + intra barrier
bash run_2p.sh test_tle_get_local_pe.py        # rank query
```

Remote reads, `signal`, and `signal_wait` are blocked by the 172 capability
limits in 4.3; do not use them as validation targets on that node.

---

## 7. Known issues carried from the nvidia audit

1. comm/mem naming inversion (positional correctness, misleading names).
2. Python `GroupKind` has 6 values; `FlagCXCoopKind` has 3; `tile_span`/`lanes`/
   `grid` reach lowering and fail there.
3. `get_num_pes` bypasses the FlagCx op layer.
4. node put/get still calls deprecated `flagcxDevNetPutS`/`flagcxDevNetGetS`.
5. ctypes `flagcxDevCommRequirements` is the legacy 10-field layout.
6. `flagcx_wrapper.py`, `tle/language/include`, and
   `third_party/nvidia/backend/lib/libflagcx_device.bc` are not in git (they are
   staged at build time); missing any of them silently disables the distributed
   API. On enflame the wrapper comes from the flagcx wheel or `FLAGCX_SRC_DIR`.
7. `FlagCXRegistrar.get_compile_cmds` hardcodes `bindings/ir/nvidia`, already
   inconsistent with iluvatar support.

---

## 8. Current implementation map and status (2026-11-23)

Shared files (keep the diff small; nvidia/iluvatar behaviour unchanged):

- `python/triton/experimental/tle/language/communication.py`: optional
  `flagcx_rt_conf.communication_runtime` hook (six call sites). Defaults are
  the original CUDA/NCCL code.
- `python/triton/runtime/jit.py`, `runtime/_distributed.py`: **unmodified**.

Enflame-private files:

| File | Role |
|---|---|
| `third_party/enflame/backend/distributed.py` | FlagCX artifact lookup, `communication_runtime` |
| `third_party/enflame/backend/gcu_communication.py` | GCU runtime hooks (torch.gcu, ECCL PG, allocator, MemPool) |
| `third_party/enflame/backend/compiler.py` | TLE pass injection, bc attach, hash |
| `third_party/enflame/backend/backend.py` | `GcuLauncher` signature injection |

Build the self-contained wheel (no network clone):

```bash
ln -sfn /home/xingxing.li/aicompiler_3.0/flagcx/FlagCX \
        third_party/tle/third_party/flagcx      # git_clone sees it and skips
mkdir -p third_party/enflame/backend/lib
source /home/xingxing.li/.venvs/kurama-build/bin/activate
cd /home/xingxing.li/aicompiler_3.0/flagtree/flagtree
USE_FLAGCX=ON ENABLE_TLE=ON ./.pipeline/build.sh   # dist/flagtree-*.whl
```

Install on 172 with `pip install --no-deps --force-reinstall <wheel>`.

Verified on 172 (2 GCUs, 2026-11-23): `test_tle_get_local_pe`,
`test_tle_distributed_d2d` (put), `test_tle_d2d_barrier` pass. `signal` /
`signal_wait` remain blocked by the 172 capability limits in 4.3.

---

## 9. Related pages

- Wiki: `FlagCX 在 flagtree 中的实现（nvidia 视角，当前代码）`
  (pageId 395685779)
- Wiki: `enflame backend 接入 FlagCX：前端工作拆解`
  (pageId 408047097)
- Wiki: `communication.py 通用运行时 hook 改动说明（社区评审用）`
  (pageId 411212459)
- Wiki: `tle 在eflame后端对接 flagcx 初步工作总结`
  (pageId 408049830)
