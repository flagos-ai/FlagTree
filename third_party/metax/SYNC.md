# Syncing the MetaX backend

FlagTree keeps the MetaX CommonIR passes and layout-tuning bindings in
`commonir/`. Leave this directory intact when importing a vendor snapshot.
Replacing the mirrored files can still disconnect those passes or change how
the compiler handles an explicit layout or an async wait.

When syncing, merge the following FlagTree changes into the new vendor files:

| Files under `third_party/metax/` | What to preserve |
| --- | --- |
| `CMakeLists.txt`, `python/src/{ir,main,passes}.cc` | The guarded CommonIR build entry and Python bindings. |
| `plugin/mctle/`, `spec_cpp/lib/Conversion/TritonGPUToLLVM/ViewOpToLLVM.cpp` | Keep the `mctle.memdesc_alias` definition, verifier and bindings together with the view lowering in `libtriton` so the prebuilt plugin can use it. |
| `backend/{compiler,layout_tune,tle_supported}.py` | Pass registration in the compiler pipeline, layout candidates and supported TLE operations. |
| `spec/triton/__init__.py`, `spec/triton/experimental/tle/language/gpu/metax/layouts.py`, `spec/triton/runtime/_commonir_layout_tune.py` | The public MetaX layout types and the implementation of `@triton.layout_tune()`. |
| `spec_cpp/` | The CommonIR changes in `TritonGPUConversion.cpp`, `TritonToTritonGPUPass.cpp`, `Ops.cpp`, `Coalesce.cpp` and `RemoveLayoutConversions.cpp` preserve explicit layouts. The changes in `PipeliningUtility.cpp` and `WGMMAPipeline.cpp` preserve explicit async waits. |

After syncing, build with `FLAGTREE_COMMON_IR=1` and `0` and run the existing
MetaX unit and FlagGems tests. With CommonIR enabled, also run the CommonIR
regressions in the [MetaX CI workflow](../../.github/workflows/metax3.6-build-and-test.yml).
