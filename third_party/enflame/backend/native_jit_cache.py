"""Out-of-tree native JIT-cache hook for Triton GCU.

Triton 3.8 upstream is left untouched.  This sidecar monkey-patches
``JITFunction.__getitem__`` to return the C vectorcall proxy implemented by the
standalone ``_triton_specialize`` extension (in the same package) when a
compiled kernel is available.  Unsupported cases (non-GCU target, callable
grid, inspect hooks, missing extension, disabled env switch) fall back to the
original implementation unchanged.

Environment switches (read at install time):
  TRITON_GCU_ENABLE_NATIVE_JIT_CACHE=1  enable this vector-add/native-cache
                                        optimization (default: disabled)
  TRITON_USE_NATIVE_JIT_CACHE=0         legacy kill-switch, also disables
  TRITON_USE_PREBOUND_LAUNCHER=0        legacy kill-switch, also disables

The extension is built for the Python ABI versions listed in the packaging
manifests (cp39/cp310/cp311/cp312); on an unsupported interpreter the hook
degrades to the original implementation.

When op_trace is enabled, its wrapper runs outside the C proxy: tracing still
sees every launch, but the end-to-end host cost includes the Python trace
layer instead of the bare native fast path.
"""

from __future__ import annotations

import inspect
import os

_INSTALLED = False
_ORIG_GETITEM = None
_PROXY_FN = None
_PROXY_LOADED = False
_KNOBS = None
_DRIVER = None


def _env_bool(name: str, default: bool = True) -> bool:
    v = os.environ.get(name)
    if v is None or v.strip() == "":
        return default
    return v.strip().lower() in ("1", "true", "yes", "on")


def _load_proxy():
    global _PROXY_FN, _PROXY_LOADED
    if _PROXY_LOADED:
        return _PROXY_FN
    _PROXY_LOADED = True
    try:
        from triton_gcu.triton import _triton_specialize
        _PROXY_FN = _triton_specialize.native_create_jit_cache_proxy
        return _PROXY_FN
    except Exception:
        pass
    # Fallback: 3.6-style patch compiled into libtriton itself.
    try:
        from triton._C.libtriton import native_create_jit_cache_proxy as fn
        _PROXY_FN = fn
    except Exception:
        _PROXY_FN = None
    return _PROXY_FN


def _fast_getitem(self, grid):
    global _KNOBS, _DRIVER
    fn = _PROXY_FN
    if fn is None:
        fn = _load_proxy()
        if fn is None:
            return _ORIG_GETITEM(self, grid)
    if not isinstance(grid, tuple) or not (1 <= len(grid) <= 3):
        return _ORIG_GETITEM(self, grid)
    knobs = _KNOBS
    driver = _DRIVER
    if knobs is None:
        try:
            import triton.knobs as knobs
            from triton.runtime.driver import driver
        except Exception:
            return _ORIG_GETITEM(self, grid)
        _KNOBS = knobs
        _DRIVER = driver

    rt = knobs.runtime
    debug_on = getattr(self, "debug", False) or rt.debug
    instr_mode = knobs.compilation.instrumentation_mode
    if getattr(rt, "add_stages_inspection_hook", None) is not None:
        return _ORIG_GETITEM(self, grid)

    option_state = (debug_on, instr_mode)

    eligible = getattr(self, "_ltj_eligible", None)
    if eligible is None:
        try:
            eligible = all(
                p.kind == inspect.Parameter.POSITIONAL_OR_KEYWORD
                and p.default is inspect.Parameter.empty
                for p in self.signature.parameters.values())
        except Exception:
            eligible = False
        self._ltj_eligible = eligible
    if not eligible:
        return _ORIG_GETITEM(self, grid)

    try:
        device = driver.active.get_current_device()
        kernel_cache, kernel_key_cache, target, backend, _ = self.device_caches[device]
    except Exception:
        return _ORIG_GETITEM(self, grid)
    if getattr(target, "backend", None) != "gcu":
        return _ORIG_GETITEM(self, grid)

    # Hot-path memo: field-wise comparison with identity checks on the device
    # cache dicts and target so switching devices or swapping/rebuilding the
    # device cache never reuses a proxy bound to the old state.  Keeping those
    # objects (not just their ids) in the memo also pins them alive.
    memo = getattr(self, "_ltj_last_memo", None)
    if (memo is not None and memo[0] == device
            and memo[3] is kernel_cache
            and memo[4] is kernel_key_cache
            and memo[5] is target
            and memo[1] == grid
            and memo[2] == option_state):
        return memo[6]

    proxy_key = (device, grid, option_state, id(kernel_cache), id(kernel_key_cache))
    options = {"debug": option_state[0], "instrumentation_mode": option_state[1]}
    proxy = getattr(self, "_ltj_proxy", None)
    if proxy is None or proxy_key != getattr(self, "_ltj_proxy_key", None):
        # The native launcher bypasses GcuLauncher.__call__'s grid bounds
        # checks.  Keep oversized grids on the original path so they raise the
        # same OutOfResources errors instead of reaching the TOPS runtime.
        try:
            if (grid[0] > 65535
                    or (len(grid) > 1 and grid[1] > 255)
                    or (len(grid) > 2 and grid[2] > 255)):
                return _ORIG_GETITEM(self, grid)
        except Exception:
            return _ORIG_GETITEM(self, grid)
        try:
            proxy = fn(
                _ORIG_GETITEM(self, grid), backend, kernel_cache, kernel_key_cache,
                str(options), grid, driver.active.get_current_stream,
                driver.active.get_current_device, device, self.used_global_vals,
                self.params, self.pre_run_hooks,
                getattr(knobs.runtime.launch_enter_hook, "calls", []),
                getattr(knobs.runtime.launch_exit_hook, "calls", []),
                self, option_state)
        except Exception:
            return _ORIG_GETITEM(self, grid)
        self._ltj_proxy = proxy
        self._ltj_proxy_key = proxy_key

    self._ltj_last_memo = (device, grid, option_state,
                           kernel_cache, kernel_key_cache, target, proxy)
    return proxy


def install() -> bool:
    """Monkey-patch Triton's JITFunction.__getitem__.  Idempotent."""
    global _INSTALLED, _ORIG_GETITEM
    if _INSTALLED:
        return True
    try:
        import triton as _triton
        if not str(getattr(_triton, "__version__", "")).startswith("3.8"):
            return False
    except Exception:
        return False
    if not _env_bool("TRITON_GCU_ENABLE_NATIVE_JIT_CACHE", False):
        return False
    if not _env_bool("TRITON_USE_NATIVE_JIT_CACHE", True):
        return False
    if not _env_bool("TRITON_USE_PREBOUND_LAUNCHER", True):
        return False
    # The legacy int64 compatible mode wraps KernelInterface.__getitem__ to
    # rewrite arguments; a JITFunction override would bypass it.  Stay off.
    if _env_bool("TRITON_GCU_ENABLE_TORCH64_COMPATIBLE", False):
        return False
    try:
        from triton.runtime.jit import JITFunction
    except Exception:
        return False
    orig = getattr(JITFunction, "__getitem__", None)
    if orig is None or getattr(orig, "_ltj_fast_getitem", False):
        return False
    _ORIG_GETITEM = orig
    setattr(_fast_getitem, "_ltj_fast_getitem", True)
    JITFunction.__getitem__ = _fast_getitem
    _INSTALLED = True
    return True


def uninstall() -> None:
    global _INSTALLED
    if not _INSTALLED:
        return
    try:
        from triton.runtime.jit import JITFunction
        if getattr(JITFunction, "__getitem__", None) is _fast_getitem:
            JITFunction.__getitem__ = _ORIG_GETITEM
    except Exception:
        pass
    _INSTALLED = False
