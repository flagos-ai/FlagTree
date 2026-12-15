`中文版 <README_cn.rst>`_ | English

EVAS backend
============

EVAS integrates the epoch100 SDK with FlagTree's in-tree Triton compiler. Ordinary
``@triton.jit`` kernels are lowered through FLIR to Linalg, SDK ``kernel`` operations
and memrefs, then compiled by EvoFC and ``evcc``. The backend also provides the
synchronous launcher, tensor buffer planning and optional eager preparation of
read-only data for two dies.

The distribution is named ``flagtree`` and imported as ``triton``. The backend
identifier is ``evas``; PyTorch devices remain ``lpu``. SDK package names such as
``epu`` and ``jax_plugins.epu`` retain their external names.

This guide describes the current source tree. Shell commands use Bash and run
from the FlagTree root unless stated otherwise. Source builds need no SDK;
executable compilation and device launches require a separately installed SDK.

Supported environment
---------------------

FlagTree EVAS targets the bundled Linux x86_64 EVAS SDK release (HGSS, VISA,
``evcc``, ``jax_plugins/epu`` EvoFC tools, ``torch`` with C++11 ABI and
``torch-lpu``). Source/editable builds support CPython 3.10–3.14; release
wheels must match the bundled SDK Python ABI. Deployments on Linux
distributions with an older glibc require the matching SDK and a wheel built
for the host system ABI; a wheel built against a newer glibc may not load on an
older runtime. Set ``EVAS_GCC_INSTALL_DIR`` explicitly when the host uses a
non-default GCC installation; FlagTree performs no automatic GCC detection.

.. list-table::
   :header-rows: 1
   :widths: 25 40 35

   * - Component
     - Selected version or source
     - Purpose
   * - Python
     - CPython 3.10–3.14 (matching the bundled SDK runtime ABI)
     - Release wheel ABI must match the target SDK Python runtime
   * - LLVM/MLIR
     - ``f6ded0be897e2878612dd903f7e8bb85448269e5``
     - Native frontend build; recorded in ``cmake/llvm-hash.txt``
   * - FLIR
     - ``4ad96efad2f890c2b1d6135674775787d6c7f363``
     - Pointer analysis and reusable lowering; pinned for EVAS in setup tools
   * - EVAS SDK
     - Bundled EVAS SDK release
     - HGSS (``hpe.h``), VISA, ``evcc``, ``npurt.h`` and device runtime
   * - EPU package
     - Bundled ``epu`` wheel
     - Provides ``jax_plugins/epu`` (``fc-opt``, ``fc-translate``)
   * - PyTorch
     - Bundled ``torch`` wheel (C++11 ABI enabled)
     - Framework runtime dependency
   * - torch-lpu
     - Bundled ``torch-lpu`` wheel
     - Framework allocation, copies, streams and device APIs

Use one Triton-providing distribution per virtual environment. Installing
standalone ``triton`` alongside ``flagtree`` can overwrite their shared import
paths. Native extensions and wheels must match the Python interpreter ABI.
The EVAS runtime/planner itself does not import NumPy; the Triton interpreter,
some optional tests and SDK packages have their own dependencies.

Build FlagTree
--------------

On Ubuntu 22.04, prepare the host tools and a dedicated build environment::

   sudo apt-get update
   sudo apt-get install -y build-essential git python3.10-dev python3.10-venv \
     zlib1g-dev libzstd-dev libtinfo5 libuuid1
   python3.10 -m venv .venv
   source .venv/bin/activate
   python -m pip install -r python/requirements.txt 'pybind11-stubgen>=0.16.1'

Build a FlagTree wheel configured for the EVAS backend::

   PYTHON="$VIRTUAL_ENV/bin/python" MAX_JOBS=8 \
     bash third_party/evas/scripts/build_flagtree_evas.sh --wheel

The default output is ``dist/``. Set ``WHEEL_DIR`` to change it; a relative path
is resolved from the FlagTree root. The script does not install the SDK or its
Python packages, apply external patches, or build EvoFC.

The wheel build defaults to Release, disables TLE and NVIDIA/AMD codegen
backends, removes Triton diagnostic plugins and strips debug information from
wheel copies of shared libraries. Original build outputs retain their symbols
and include the standalone ``triton-opt`` CLI under ``<build-dir>/bin`` together
with EVAS compiler regression tests. The package includes ``libtriton.so``,
``triton/FLAGTREE_BACKEND`` (set to ``evas``), EVAS Python modules, language
extensions and license notices (including ``LICENSE.FLIR``); NVIDIA/AMD Python
backends, SDK binaries, development LLVM/FLIR sources and ``triton-opt`` are
excluded. The wheel is repacked with a regenerated ``RECORD`` before
publication.

For development, use an editable build instead::

   PYTHON="$VIRTUAL_ENV/bin/python" \
     bash third_party/evas/scripts/build_flagtree_evas.sh --editable

To use the ``triton-opt`` CLI from a build directory::

   export PATH=/absolute/path/to/flagtree-build/bin:$PATH

Rebuild the native extension after changing C++ or TableGen sources; an older
installed ``libtriton.so`` does not exercise those changes.

Dependency acquisition and offline builds
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

The common FlagTree setup code obtains LLVM and the pinned public FLIR checkout.
EVAS does not download a private LLVM or require a separate triton-shared checkout.
FLIR still uses some ``triton-shared`` header/target names internally.

An existing ``third_party/flir`` checkout is reused without resetting or checking
its revision. Keep it at the pinned commit unless deliberately validating another
version. ``USE_FLIR=OFF`` only disables acquisition: FLIR sources are still needed
by CMake, including their ``CMakeLists.txt`` and ``LICENSE``.

For the pinned FLIR revision, EVAS builds a guarded copy of its common pointer
analysis in the build tree. Nonrectangular lane masks remain masked Triton
loads/stores for unstructured lowering, instead of becoming invalid rectangular
dimensions. The dependency checkout is unchanged. Configuration checks the two
guard insertion sites and requires review if the dependency's source changes.

To reuse a compatible LLVM/MLIR installation, set::

   export LLVM_SYSPATH=/absolute/path/to/llvm-install

It must contain ``bin/mlir-tblgen``, ``lib/cmake/llvm/LLVMConfig.cmake`` and
``lib/cmake/mlir/MLIRConfig.cmake``. The common setup also supports an installed
compatible ``mlir`` wheel. Select one source rather than mixing that wheel with
explicit LLVM paths; this follows FlagTree's common resolver rules.

For an offline build, prepare Python build dependencies, the pinned FLIR checkout
and LLVM/MLIR first, then set ``TRITON_OFFLINE_BUILD=ON``. The common
``FLAGTREE_OFFLINE_BUILD_DIR`` mechanism is also honored. With sources prepared,
check prerequisites without building or downloading::

   PYTHON="$VIRTUAL_ENV/bin/python" \
     bash third_party/evas/scripts/build_flagtree_evas.sh --check

This check requires FLIR to exist already. A successful online check can still
leave LLVM acquisition to the later build; it is not a compilation test.
``MAX_JOBS`` controls parallelism, ``TRITON_BUILD_DIR`` selects the common build
location, and ``TRITON_APPEND_CMAKE_ARGS`` passes additional CMake options through
setup. EVAS defaults ``TRITON_BUILD_PROTON`` to ``OFF``.

Configure and deploy the SDK environment
----------------------------------------

The SDK root is mandatory and manually selected through ``EVAS_SDK_ROOT``.
There is no SDK path autodetection. The expected extracted layout is::

   <SDK_ROOT>/
     base_env/hgss/
       bin/evcc
       bin/ev-clang
       include/
       dev/include/devrt/
       misc/include/
       lib/
     application/visa/include/

Prepare a virtual environment matching the bundled SDK Python ABI and install
the bundled SDK Python packages (``torch``, ``torch-lpu`` and ``epu``). For a
complete local SDK wheel directory, for example::

   python3 -m venv /absolute/path/to/sdk-venv
   /absolute/path/to/sdk-venv/bin/python -m pip install --no-index \
     --find-links /absolute/path/to/sdk-python-wheels \
     torch torch-lpu epu

The source-tree environment helper activates an existing environment and selects
one SDK/tool pair. Source it from Bash::

   source third_party/evas/scripts/env_evas.sh \
     /absolute/path/to/sdk-root /absolute/path/to/sdk-venv

An optional third argument selects the directory containing both ``fc-opt`` and
``fc-translate``. Otherwise the helper selects
``<venv>/lib/python*/site-packages/jax_plugins/epu``. Without a second argument,
the default environment is ``$PWD/.flagtree/sdk/venv``.

The helper checks the SDK directory layout, Python virtual environment and
compiler pair before activation. It exports ``EVAS_SDK_ROOT``,
``FLAGTREE_BACKEND=evas``, ``TRITON_BUILD_PROTON=OFF`` and ``PYTHONNOUSERSITE=1``;
it configures ``PATH``, SDK and torch-lpu library paths, and a static TLS
reserve. Existing TLS settings and user-configured ``EVAS_GCC_INSTALL_DIR``
values are preserved unchanged without automatic host GCC detection.

Install the FlagTree wheel into that prepared SDK environment::

   bash third_party/evas/scripts/deploy_evas.sh \
     --sdk-root /absolute/path/to/sdk-root \
     --venv /absolute/path/to/sdk-venv \
     --wheel /absolute/path/to/flagtree-wheel.whl

Add ``--fc-bin /absolute/path/to/fc-tools`` when using an explicit EvoFC tool
directory (this skips requiring the ``epu`` package). The script installs only
the supplied FlagTree wheel with ``--no-index --no-deps --force-reinstall``
under an isolated Python invocation. It checks wheel contents (including
``FLAGTREE_BACKEND`` and ``LICENSE.FLIR``), required SDK package presence and
conflicting Triton installations, then verifies imports, ``FLAGTREE_BACKEND``,
``GPUTarget("evaca", "epoch100", 0)`` routing, PyTorch C++11 ABI, EvoFC
pipeline registration, Python headers and host launcher linking.

Check an existing installation without installing a wheel::

   bash third_party/evas/scripts/deploy_evas.sh \
     --sdk-root /absolute/path/to/sdk-root \
     --venv /absolute/path/to/sdk-venv --check

Both deployment modes compile a temporary host shared library. They do not run
a device kernel or establish device numerical correctness.

Wheel-only configuration
~~~~~~~~~~~~~~~~~~~~~~~~

An installed wheel does not need the source tree to find SDK dependencies. Set
up the same environment manually before starting Python::

   source /absolute/path/to/sdk-venv/bin/activate
   export EVAS_SDK_ROOT=/absolute/path/to/sdk-root
   export FLAGTREE_BACKEND=evas
   export PYTHONNOUSERSITE=1
   site_dir="$(python -c 'import sysconfig; print(sysconfig.get_path("platlib"))')"
   export PATH="$site_dir/jax_plugins/epu:$VIRTUAL_ENV/bin:$EVAS_SDK_ROOT/base_env/hgss/bin:$PATH"
   export LD_LIBRARY_PATH="$site_dir/torch_lpu/lib:$EVAS_SDK_ROOT/base_env/hgss/lib${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}"
   case ":${GLIBC_TUNABLES:-}:" in
     *:glibc.rtld.optional_static_tls=*:*) ;;
     *) export GLIBC_TUNABLES="${GLIBC_TUNABLES:+${GLIBC_TUNABLES}:}glibc.rtld.optional_static_tls=262144" ;;
   esac

The backend resolves ``evcc``, VISA headers and HGSS headers from
``EVAS_SDK_ROOT`` and keeps its child tools in that same SDK. EvoFC tools are selected
as a pair: if either tool is found on ``PATH``, both must be executable and resolve
to the same directory. If neither is found, the backend looks in installed
``jax_plugins.epu``. A partial or mixed PATH pair is rejected.

Run an ordinary JIT kernel
--------------------------

After environment setup, save this example as a Python file and execute it::

   import torch
   import torch_lpu
   import triton
   import triton.language as tl

   @triton.jit
   def add(x, y, out, n, BLOCK: tl.constexpr):
       offsets = tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)
       mask = offsets < n
       a = tl.load(x + offsets, mask, other=0)
       b = tl.load(y + offsets, mask, other=0)
       tl.store(out + offsets, a + b, mask)

   n, block = 1000, 128
   x = torch.ones(n, device="lpu", dtype=torch.float32)
   y = torch.ones_like(x)
   out = torch.empty_like(x)
   grid = (triton.cdiv(n, block),)
   add[grid](x, y, out, n, BLOCK=block)
   torch.testing.assert_close(out.cpu(), torch.full((n,), 2.0))

The kernel contains no die-specific intrinsic. Ordinary launches automatically
use two-die scheduling with built-in local-window planning (falling back to the
shared full-buffer bridge when local access proofs are unavailable). CPU tensor
arguments are staged by storage, including mixed CPU/LPU calls; alias offsets
are retained and potentially written data is copied back.

For dense, complete dtype views, torch-lpu may expose physical shard shapes in
the original allocation's element units. The bridge recovers a 1-, 2-, or 4-byte
integer view only when both shard geometries, ownership, pointers and exact or
padded storage extents prove the allocation's byte width. This preserves odd
split boundaries and logical singleton views spanning both dies. Equivalent
root layouts with equal element widths share one temporary while each kernel
argument retains its own dtype. Unproved allocation extents remain rejected;
mixed-width local accesses use the existing full-buffer fallback.

Launches are synchronous. The launcher waits for the torch-lpu producer stream,
executes on the SDK default stream and completes output handling before returning.
The Triton stream argument does not enable asynchronous SDK execution. Benchmark
times therefore include host preparation/staging and completed SDK work.

Two-die scheduling and data preparation
---------------------------------------

Automatic dual-die scheduling and local-window planning are built in and always
enabled for ordinary kernels, keeping the global pointer/program-ID interface
with no extra launch options::

   add[grid](x, y, out, n, BLOCK=block)

The C++ adapter partitions the SDK's per-die PID loop into two contiguous global
ranges, keeping the original grid coordinates, and adds per-die pointers and
element origins to the exported wrapper whenever local access proofs succeed.
This requires no extra ``fc-opt`` pipeline flags. Unrecognized SDK scheduler
forms are rejected. The compiler exports tensor read/write roles and address
expressions; the runtime evaluates them using the actual shapes, scalar
arguments and grid. Tensor contents are not inspected to predict data-dependent
indices.

The planner preserves exact access sets for dependence checks and write-back;
input allocation windows can include gaps. Existing compatible storage is
borrowed, owned windows are copied and only required writes are scattered back.
Aliases need verified common-root coordinates, including detached views.
Unsupported address/layout proofs select the shared full-buffer path. Proven
out-of-bounds accesses or cross-die read/write dependence raise an error rather
than silently executing an unsafe local plan. Shared fallback can still require
full-buffer copies and does not establish kernel-level parallel safety.

Prepare immutable inputs before an eager launch
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

``ReadonlyDataCache`` retains full read-only roots on consuming dies across
launches. It is intended for finalized contiguous LPU weights or lookup tables.
Model file loading, CPU-to-LPU transfer, dtype/layout conversion and output
allocation stay with the application.

Using ``add``, its arguments and ``grid`` from the preceding example::

   from triton.backends.evas.eager import prepare_for_kernel
   from triton.backends.evas.readonly_data import ReadonlyDataCache

   compiled = add.warmup(x, y, out, n, BLOCK=block, grid=grid)
   cache = ReadonlyDataCache(max_bytes=4 * n * x.element_size())
   try:
       cache.register(x, immutable=True)
       cache.register(y, immutable=True)
       report = prepare_for_kernel(compiled, (x, y, out, n),
                                   grid=grid, cache=cache)
       print(report["mode"], report["prepared_arguments"])
       with cache.activate():
           add[grid](x, y, out, n, BLOCK=block)
   finally:
       cache.close()

Warmup compiles an executable specialization; preparation does not compile or
launch a kernel. It synchronously prepares registered inputs on proven consumer
dies and returns ``local``, ``shared`` or ``empty`` mode. Shared fallback prepares
nothing. Use the same cache during later launches; each launch still validates
its actual arguments and grid. A report is not a reusable launch plan.

Registration alone allocates and copies nothing. Without explicit preparation,
the first eligible launch prepares missing replicas. A complete source already
on a requested die is borrowed; another consuming die needs one full-root copy.
A split source needs a copy for each requested complete replica. Ready replicas
are reused without another copy. Full-root replicas trade initial transfer and
DDR capacity for reuse across kernels and grids.

``cache.prepare(tensor, immutable=True, dies=(0, 1))`` can prepare explicitly
chosen dies without a compiled kernel. ``cache.acquire(tensor, dies=...)`` returns
ready replicas/views, preparing missing registered ones; an unknown root returns
``None``. Contiguous views with a verified common base share registration and
replica storage. Registering a view protects and budgets its full logical root.
Independently created storage aliases are not automatically merged by this cache.

``immutable=True`` forbids writes through every alias while registered. Version
counters are an additional check, not a coherence mechanism. Active-cache launch
checks reject potential writes to registered storage. Call
``cache.invalidate(tensor)`` before any update, then register/prepare again after
it. Mutable training weights and KV-cache updates need a different coherence
policy. There is no implicit eviction or asynchronous prefetch.
``max_bytes`` bounds owned replica payloads, excluding borrowed source storage
and SDK workspace; ``cache.stats`` reports logical copies and resident payload.

Compiler and runtime organization
---------------------------------

The compilation boundary is::

   @triton.jit
     -> TTIR optimization and descriptor-to-pointer normalization
     -> FLIR structured/unstructured pointer analysis
     -> EVAS Linalg / kernel / memref IR
     -> fc-opt --evofc-flagtree-evas-codegen-pipeline=...
     -> fc-translate -mlir-to-cpp
     -> generated C++ adapter
     -> evcc device ELF
     -> SDK launcher and buffer plans

The frontend runs inside ``triton._C.libtriton.evas``. An external optimizer is
not required by JIT. The development ``triton-opt`` CLI invokes the same native
pipeline. TTIR supplied directly through ``IRSource`` skips AST-stage optimization;
it must already satisfy the frontend's input contract.

The `lowering design <docs/lowering-analysis.rst>`_ describes pass ordering,
memory safety and SDK handoff. The `dialect contracts <docs/dialect-analysis.rst>`_
describe operation verification, executable regions and SDK index constraints.
The `implementation and boundary notes <docs/implementation-boundaries.rst>`_ summarize
the index, FMA, SDK compatibility, buffer-layout and hot-path invariants, their
tests and validation limits. The `script guide <scripts/README.rst>`_ documents
all build, environment, CI test, release verification and deployment scripts.

.. list-table::
   :header-rows: 1
   :widths: 30 70

   * - Source area
     - Responsibility
   * - ``include/evas`` and ``lib``
     - Dialect definitions/verifiers, FLIR integration, memory and compute lowering
   * - ``triton_evas.cc`` and ``bin``
     - Python native bindings and standalone CLI registration
   * - ``backend/compiler.py``
     - Compilation stages, access metadata, SDK handoff and toolchain identity
   * - ``backend/driver.py`` and ``launcher.py``
     - Triton runtime interface, synchronous execution and SDK resource lifetime
   * - ``backend/arg_access.py`` and ``access_regions.py``
     - Argument effects and compact arithmetic access sets
   * - ``backend/buffer_bridge.py`` and ``local_shards.py``
     - Storage/alias descriptors, shared buffers, local windows and write-back
   * - ``backend/readonly_data.py`` and ``eager.py``
     - Scoped immutable replicas and explicit pre-launch preparation
   * - ``backend/hardware.py`` and ``utils.py``
     - Hardware profile, SDK selection and shared host/device compiler helpers
   * - ``language/evas``
     - TopK wrapper and libdevice implementations
   * - ``cmake`` and ``scripts``
     - FLIR build integration, wheel build and SDK deployment

``evas.topk`` preserves frontend TopK semantics; the ``kernel`` dialect describes
SDK-compatible named operations rather than a complete local device compiler.
Structured loads/stores become memrefs; irregular accesses use gather/scatter
lowering with mask handling. Scalar DDR accesses use the TE/local-memory bridge
and completion fences instead of direct MCU DDR dereferences. EvoFC/SDK owns
hardware scheduling, local-memory placement and final device code generation.

The EVAS language extension is
``from triton.language.extra.evas import topk``. It returns values and i32 indices;
``k`` must be a compile-time positive power of two within the selected axis.
RoPE uses ordinary Triton math, and dual-die scheduling is automatic.
EVAS libdevice overrides are selected through the backend module map.

Hardware and support boundaries
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

The compiler target is ``GPUTarget("evaca", "epoch100", 0)``. Its backend name
identifies the EVACA software stack and its architecture field denotes the
current ``EPOCH100`` compiler contract; it does not discover hardware. No Triton
warp layout ABI is exposed. Framework device indices select logical LPU devices,
not physical dies.

``hardware.py`` currently enables only ``EPOCH100``: two dies, four clusters per
die, four workers per cluster and a 1024-bit vector width. The SDK/buffer ABI
requires two physical dies. Adding another profile alone does not enable a new
architecture; target selection, SDK scheduling and pointer/index ABI must agree.

Grids have one to three non-negative dimensions. The SDK uses signed i32
scheduling, with a maximum grid product of ``INT32_MAX - 16``. Empty grids perform
no preparation or launch. Software/numerical bounds live separately in
``include/evas/Support/CompilerLimits.h``: address tensors above 65,536 elements
disable local-window analysis, while exact i32 chunked cumsum currently supports
at most 65,536 elements and rejects longer scans.

This is not full TTIR or SDK feature coverage. Atomics, scalar i64 memory values,
scalar i1 pointer storage and unsupported residual pointer forms are diagnosed.
Public kernel arguments of FP16, BF16, FP32, i16 or i32 pointer type used only
through scalar casts to byte pointers are normalized to byte-storage arguments.
This covers byte reads and writes without changing the launch pointer ABI.
Mixed typed/byte access and typed pointer arithmetic before the cast are not
covered by this normalization.
AST descriptor operations are normalized to pointers; there is no native tensor-map
launch ABI. FP8 frontend/debug options do not establish complete FP8 lowering.
Triton-managed dynamic shared allocation is not exposed. Actual dtype, shape,
precision and performance support also depends on the selected SDK; device
compilation uses its fast-math path and needs device validation for the workload.

SDK failures can retain buffers/modules whose completion is uncertain. After
restoring the runtime, use the relevant explicit recovery API:
``readonly_data.recover_pending_copies()``,
``buffer_bridge.recover_buffer_temporaries()``,
``local_shards.recover_local_temporaries()`` or
``launcher.recover_launcher_modules()``. These wait/release retained resources;
they do not replay kernels or roll back visible writes.

Inspect stages and intermediate IR
----------------------------------

Compiled kernels expose the stages ``ttir``, ``ttsharedir``, ``cc`` and ``elf``.
``ttsharedir`` denotes the FLIR-based EVAS frontend output rather than a separate
triton-shared dependency. For an executable specialization::

   from pathlib import Path

   Path("add.ttir").write_text(compiled.asm["ttir"])
   Path("add.linalg.mlir").write_text(compiled.asm["ttsharedir"])
   Path("add.cc").write_text(compiled.asm["cc"])
   Path("add.elf").write_bytes(compiled.asm["elf"])

For frontend-only compilation without an SDK or device::

   from pathlib import Path
   import triton
   from triton.backends.compiler import GPUTarget

   source = "third_party/evas/test/Inputs/add.ttir"
   frontend = triton.compile(source, target=GPUTarget("evaca", "epoch100", 0),
                             options={"to_ttsharedir": True})
   Path("add.linalg.mlir").write_bytes(frontend.asm["elf"])

``to_ttsharedir=True`` stores textual frontend IR bytes in the final ``elf`` slot
for debugging. Those bytes are not an ELF executable and cannot be launched or
used as a preparation contract.

The CLI accepts either pipeline spelling::

   triton-opt third_party/evas/test/Inputs/add.ttir --triton-to-evas -o add.linalg.mlir
   triton-opt third_party/evas/test/Inputs/add.ttir \
     '--pass-pipeline=builtin.module(triton-to-evas)' -o add.linalg.mlir

To capture stages and per-pass IR while running tests, configure paths before
starting Python::

   export TRITON_CACHE_DIR="$PWD/.evas-artifacts/cache"
   export TRITON_DUMP_DIR="$PWD/.evas-artifacts/dump"
   export TRITON_KERNEL_DUMP=1
   export TRITON_ALWAYS_COMPILE=1
   export TRITON_STORE_BINARY_ONLY=0
   export TMPDIR="$PWD/.evas-artifacts/tmp"
   mkdir -p "$TRITON_CACHE_DIR" "$TRITON_DUMP_DIR" "$TMPDIR"
   python -m pytest -q third_party/evas/test/python/compiler/test_jit.py

Stage dumps use a source hash; EVAS per-pass dumps use the compilation hash and
subdirectories ``ttir_ir`` and ``ttshared_ir``. A full SDK compilation also
writes ``evopt_ir`` under the dump directory, including EvoFC passes such as
AutoBlockify. Frontend-only tests do not invoke EvoFC. ``TRITON_ALWAYS_COMPILE``
bypasses persistent compilation cache hits; a kernel already cached in the same
Python process can still avoid recompilation.

Generated C++ and ELF are stage cache/dump artifacts. SDK incbin auxiliaries use
a separate persistent compilation-keyed cache directory. Raw temporary SDK
inputs, EmitC and host extension build files are normally removed; setting
``TMPDIR`` relocates their temporary directories without preserving their contents.
Use per-pass IR dumps for inspection. SDK tool paths/content and the hardware
profile participate in compilation identity; Python/native frontend identity is
handled by the common Triton cache.

Tests
-----

Tests are grouped by execution dependencies and can be run independently from
downstream operator libraries.

.. list-table::
   :header-rows: 1
   :widths: 30 40 30

   * - Path under ``third_party/evas/test``
     - Coverage
     - Required environment
   * - ``python/runtime``
     - Access sets, buffers, aliases, eager replicas, driver and launcher
     - Python/pytest; native launcher tests also need g++ and Python headers
   * - ``python/compiler``
     - Bindings, effects, JIT, language, mapping, tools and cache contracts
     - EVAS native extension matching the active Python ABI
   * - ``python/cli``
     - Arithmetic semantics, dialects, scalar memory and standalone pipelines
     - EVAS CLI; host payload execution also needs LLVM tools and cc
   * - ``packaging``
     - Wheel contents, licenses, stripping and environment/deployment scripts
     - Packaging tools and Python 3.10–3.14
   * - ``lit/Dialect``, ``lit/Conversion``, ``lit/Transform``, ``lit/FLIR``
     - Verifiers, lowering, individual passes and retained FLIR compatibility cases
     - lit, EVAS CLI and FileCheck

Run the complete local frontend/host regression suites with the CI test runner
(see `scripts/README.rst <scripts/README.rst>`_ for all options, JUnit XML
output and release wheel verification)::

   # Lightweight standalone runtime + packaging check (no Triton build or SDK)
   bash third_party/evas/scripts/test_evas.sh --standalone

   # Complete host regression (MLIR lit + full host pytest)
   bash third_party/evas/scripts/test_evas.sh --host

   # Real EVAS SDK ELF compilation gate
   bash third_party/evas/scripts/test_evas.sh --sdk --sdk-root /absolute/path/to/sdk-root

   # Release wheel guard (static audit + isolated install & frontend smoke)
   bash third_party/evas/scripts/verify_release_evas.sh --wheel dist/flagtree-*.whl

Equivalent direct commands with matching build tools::

   build_dir=/absolute/path/to/flagtree-build
   llvm_dir=/absolute/path/to/llvm-install
   export PATH="$build_dir/bin:$llvm_dir/bin:$PATH"
   TORCH_DEVICE_BACKEND_AUTOLOAD=0 TRITON_KERNEL_DUMP=0 \
     python -m pytest -q third_party/evas/test
   lit -sv "$build_dir/third_party/evas/test"
   cmake --build "$build_dir" --target check-evas

The last two commands are alternative lit entry points. The standalone runtime
and packaging suites can run without installed Triton or an SDK::

   PYTEST_DISABLE_PLUGIN_AUTOLOAD=1 python3.10 -I -m pytest -q \
     third_party/evas/test/python/runtime third_party/evas/test/packaging

Select a file, a name pattern or an exact parameterized node::

   python -m pytest -q third_party/evas/test/python/runtime/test_local_shards.py
   python -m pytest -q third_party/evas/test/python/compiler/test_jit.py -k cache
   python -m pytest --collect-only -q third_party/evas/test/python/compiler/test_jit.py

For an exact node, quote the collected ``file.py::test_name[parameters]`` string.
Optional LLVM tools, NumPy or CPU PyTorch enable additional cases; their absence
can cause skips. The compiler suite requires a working native frontend rather
than treating every import error as a skip. Five retained FLIR limitations are
marked XFAIL with source provenance and licenses.

Simulation, host payload execution and frontend compilation do not prove device
numerical correctness or performance. Validate the executable kernel on the
matching SDK/device or simulator separately. Reusable IR inputs and assertions
live in the test tree; design documents refer to those inputs directly.

Troubleshooting
---------------

``cannot allocate memory in static TLS block``
   Configure ``GLIBC_TUNABLES`` before starting Python, as above. On hosts with
   older glibc, preloading the ``torch-lpu`` runtime shared library before
   Python starts can also be needed.

   Diagnose a wrapped backend import error with
   ``TORCH_DEVICE_BACKEND_AUTOLOAD=0 python -c 'import torch; import torch_lpu'``.
   Disabling automatic loading alone does not fix device execution.

``crtbeginS.o``, ``-lstdc++`` or ``-lgcc`` cannot be found
   The SDK host driver may select the wrong GCC installation. Find the matching
   development files with ``gcc -print-file-name=crtbeginS.o`` and
   ``g++ -print-file-name=libstdc++.so``. Select the GCC directory explicitly::

      export EVAS_GCC_INSTALL_DIR=/path/to/gcc-install-dir

   This is the directory containing ``crtbeginS.o``, not a shared-library search
   path. The backend passes it as ``--gcc-install-dir`` for host compilation only.
   It performs no GCC autodetection; the directory must match the deployed host.

Missing SDK or incompatible ``fc-opt``
   Set the extracted SDK root, select both EvoFC tools from one installation and
   run deployment ``--check``. The selected ``fc-opt`` must register
   ``--evofc-flagtree-evas-codegen-pipeline``. External optimizer path overrides
   outside ``PATH`` / ``jax_plugins.epu`` are not supported.

LLVM download or incompatible headers
   Prepare a complete LLVM/MLIR build at the recorded commit and set
   ``LLVM_SYSPATH``. Pointing at SDK ``evcc`` does not supply FlagTree's LLVM/MLIR
   development dependency. Keep the FLIR checkout aligned with the pinned version.

Licenses
--------

Preserve the repository and third-party notices when redistributing sources or
wheels. The EVAS packaging hook copies the selected FLIR checkout's ``LICENSE``
to ``triton/backends/evas/LICENSE.FLIR``. Retained FLIR test inputs keep their own
license and provenance records. The SDK is distributed separately
and follows its own licensing terms.
