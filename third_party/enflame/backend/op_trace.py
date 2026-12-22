#
# Copyright 2024 Enflame. All Rights Reserved.
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#  http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.
#
"""Op Trace for the Enflame GCU Triton backend.

One implementation, shared by both wheel layouts.  In the plain kurama wheel
this module is ``triton_gcu.triton.op_trace`` and ``triton_gcu/triton/__init__
.py`` installs it at the end of its module body.  In the TLE (flagtree) wheel
sync-code.sh copies this same file to ``triton.backends.enflame.op_trace``,
and that package's ``__init__.py`` installs it from a deferred hook: the
backend package is imported from ``triton.runtime.jit``, i.e. while
``triton.runtime.jit`` is still executing and ``KernelInterface`` does not
exist yet.

torch is imported lazily, and the inductor hook is installed when torch's
heuristics module is imported.  Neither is needed to compile the module, and
in the TLE layout they must not run during the first ``import triton``.
"""

import importlib.abc as _importlib_abc
import sys


def _install_op_trace(trace_config):
    """
    Install Op Trace by monkey-patching Triton kernel launches; emit two host-side
    traces before the kernel actually runs:
      1. Operator level (stack introspection): find the operator frame that
         launched the kernel and print its parameters.
         - L1: first non-wrapper frame with a named torch.Tensor parameter
         - L2: fallback — first non-internal, non-wrapper frame
         - Same operator frame launching multiple kernels in one call (e.g. host
           calls a_kernel then b_kernel): operator trace once ([op:N]); kernels
           use [op:N kernel:1], [op:N kernel:2], ...
      2. Triton kernel level: print the kernel's actual arguments

    Hook:
      KernelInterface.__getitem__ —— the only entry for kernel[grid](...).
      All KernelInterface subclasses (JITFunction, Autotuner, Heuristics,
      third-party wrappers) go through this method.

      Kernel metadata is obtained via _find_jit_function() walking the wrapper
      chain (fn / jit_function) down to the underlying JITFunction.

      Warmup/benchmark code that calls fn.run() directly does not go through __getitem__.

    Output policy (topsop-style):
      Per-thread file: <output_dir>/triton_optrace_<hostname>_<pid>_<tid>.log
      - One file handle per thread (no interleaved writes)
      - Filename includes hostname, pid, tid (multi-host/process/thread safe)
      - Filenames are auto-generated; users need not specify names
      - Rotate when a file exceeds 102400KB: .log -> .log.1 -> .log.2 -> ...
      - Install banner goes to stderr; trace data goes to per-thread files

    TopsFlame ApiTrace-compatible blocks:
      Header: I! triton (<version>) operator/kernel <name>() called/FAILED:
      Version: OpTrace (<optrace_version>)
      Params: Tensor multi-line (tensor_host_handle/mem_handle/torch.dtype/.../device)
              scalar single-line (type=<type>; value=<value>;)
      IDs: [op:N] on operator; [op:N kernel:M] on each kernel (per-thread hierarchy)
      Footer: Time + Process/Thread

    All trace lines are written and flushed before the original launcher runs so
    crashes during compile/launch still leave "called" records on disk.
    """
    import sys
    import threading
    import weakref
    import datetime as _dt
    import os as _os_inner

    # ---------- Parse config ----------
    # Format: "mode" or "mode:/path/to/output_dir".
    # Special: "device_kernel_name:<kernel_name>[:<dir>|:stderr]" — device-level
    #   trace restricted to a single kernel name; an optional second ':'
    #   separates the output destination (dir or "stderr").
    if ":" in trace_config:
        mode, trace_output_dir = trace_config.split(":", 1)
    else:
        mode, trace_output_dir = trace_config, ""

    mode = mode.strip().lower()
    # When set (device_kernel_name mode), only kernels whose name equals this
    # value are traced; all others are skipped with zero trace overhead.
    _kernel_name_filter = None
    if mode in ("1", "true", "on", "all", ""):
        enable_op = True
        enable_triton = True
    elif mode == "host":
        enable_op = True
        enable_triton = False
    elif mode == "device":
        enable_op = False
        enable_triton = True
    elif mode == "device_kernel_name":
        # Device-level trace restricted to a single kernel name. The substring
        # after the first ':' is the (case-sensitive) kernel name; an optional
        # second ':' separates the output destination (dir or "stderr"), e.g.
        #   device_kernel_name:_softmax_kernel:/tmp/triton_trace
        # Kernel names are Python identifiers (never contain ':'), so splitting
        # on the second ':' is unambiguous.
        enable_op = False
        enable_triton = True
        _rest = trace_output_dir
        if ":" in _rest:
            _kname, trace_output_dir = _rest.split(":", 1)
        else:
            _kname, trace_output_dir = _rest, ""
        _kernel_name_filter = _kname.strip() or None
    elif mode == "none":
        enable_op = False
        enable_triton = False
    else:
        enable_op = True
        enable_triton = True

    # ---------- TOPSTX integration (kernel level, default-on) ----------
    _topstx = None
    _topstx_domain = None
    _topstx_active = False
    try:
        import topstx as _topstx_mod
        from topstx import get_domain
        from topstx._lib import Domain as _TopstxDomain
        _topstx = _topstx_mod
        _topstx_domain = _topstx.Domain("triton")
        _topstx_active = isinstance(get_domain("triton"), _TopstxDomain)
    except (ImportError, Exception):
        _topstx = None

    _TOPSTX_KERNEL_COLOR = "green"

    # ---------- Output destination (file-based trace) ----------
    _file_trace_enabled = enable_op or enable_triton
    trace_output_dir = trace_output_dir.strip()
    _use_stderr = (trace_output_dir.lower() == "stderr")

    if _use_stderr:
        trace_output_dir = ""
    elif _file_trace_enabled:
        if not trace_output_dir:
            trace_output_dir = _os_inner.path.join(_os_inner.getcwd(), "triton_trace")
        _os_inner.makedirs(trace_output_dir, exist_ok=True)
    else:
        trace_output_dir = ""

    import socket as _socket
    _hostname = _socket.gethostname()
    _thread_local = threading.local()
    _seq_state = threading.local()
    _MAX_FILE_SIZE = 102400 * 1024  # 102400 KiB
    _cached_pid = _os_inner.getpid()
    _cached_tid_local = threading.local()

    # Re-entrancy guards shared between the KernelInterface.__getitem__ hook and
    # the inductor CachingAutotuner.run hook (avoid double-tracing one launch).
    _getitem_reentrant = threading.local()
    _inductor_reentrant = threading.local()

    # Hoisted launch-path constants (these never change after install, so compute
    # them once instead of re-evaluating on every kernel launch).
    _BUILD_KERNEL_TEXT = enable_triton or _topstx_active

    def _get_trace_file():
        """Return the trace sink for the current thread.

        stderr mode: return sys.stderr (terminal).
        file mode: one file per thread, created on demand; rotate when oversized.
          Basename: triton_optrace_<hostname>_<pid>_<tid>.log
          Rotated:  triton_optrace_<hostname>_<pid>_<tid>.log.1, .2, ...
        PID is tracked so forked children get fresh handles after fork.
        """
        nonlocal _cached_pid
        if _use_stderr:
            return sys.stderr

        f = getattr(_thread_local, 'trace_file', None)
        stored_pid = getattr(_thread_local, 'trace_pid', None)
        current_pid = _os_inner.getpid()

        if f is not None and stored_pid == current_pid:
            try:
                if getattr(_thread_local, 'trace_bytes', 0) >= _MAX_FILE_SIZE:
                    f.flush()
                    f.close()
                    idx = _thread_local.trace_file_idx + 1
                    _thread_local.trace_file_idx = idx
                    fpath = f"{_thread_local.trace_base_path}.{idx}"
                    f = open(fpath, "a")
                    _thread_local.trace_file = f
                    _thread_local.trace_bytes = 0
            except Exception:
                pass
            return f

        if stored_pid != current_pid:
            _cached_pid = current_pid
            _cached_tid_local.tid = None
        tid = threading.current_thread().ident
        _cached_tid_local.tid = tid
        fname = f"triton_optrace_{_hostname}_{current_pid}_{tid}.log"
        fpath = _os_inner.path.join(trace_output_dir, fname)
        f = open(fpath, "a")
        _thread_local.trace_file = f
        _thread_local.trace_pid = current_pid
        _thread_local.trace_base_path = fpath
        _thread_local.trace_file_idx = 0
        _thread_local.trace_bytes = 0
        return f

    # ---------- Version & timing ----------
    try:
        import triton as _triton_mod
        _triton_version = getattr(_triton_mod, '__version__', 'unknown')
    except Exception:
        _triton_version = 'unknown'

    _OPTRACE_VERSION = "v0.0.3"
    _start_time = _dt.datetime.now()
    def _trace_print(*args, **kwargs):
        """Print install banner to stderr (low frequency, user-visible)."""
        kwargs.setdefault("file", sys.stderr)
        print(*args, **kwargs)

    def _trace_flush(text):
        """Write pre-joined trace text to this thread's file and flush.

        One file handle per thread; no lock required.
        Tracks approximate bytes written for rotation without fstat.
        """
        if not text:
            return
        f = _get_trace_file()
        f.write(text)
        f.write("\n")
        f.flush()
        _thread_local.trace_bytes = getattr(_thread_local, 'trace_bytes', 0) + len(text) + 1

    def _timestamp():
        """TopsFlame-style timestamp: ISO time and elapsed time since start."""
        now = _dt.datetime.now()
        elapsed = now - _start_time
        days = elapsed.days
        hours, rem = divmod(elapsed.seconds, 3600)
        minutes, seconds = divmod(rem, 60)
        ts = now.strftime("%Y-%m-%dT%H:%M:%S.%f")
        return f"{ts} ({days}d+{hours}h+{minutes}m+{seconds}s since start)"

    def _footer():
        """TopsFlame-style footer: Process/Thread line.

        pid is cached (invalidated on fork by _get_trace_file's pid check).
        tid is cached per-thread in a threading.local.
        """
        nonlocal _cached_pid
        pid = _cached_pid
        tid = getattr(_cached_tid_local, 'tid', None)
        if tid is None:
            tid = threading.current_thread().ident
            _cached_tid_local.tid = tid
        return f"Process={pid};Thread={tid};"

    # ---------- tensor-like detection (torch.Tensor / StridedBuffer / ...) ----------
    # torch is resolved lazily: in the TLE wheel op trace is installed at the end
    # of the first `import triton`, and importing torch right there re-enters
    # torch's own module body through torch_gcu's device-backend entry point
    # (aborting with "Only a single TORCH_LIBRARY").  By the time a kernel is
    # actually launched torch is imported, so the first lookup finds it.
    _torch_tensor_type = [False]  # [False = not looked up yet, None = no torch]

    def _get_torch_tensor_type():
        if _torch_tensor_type[0] is False:
            try:
                import torch as _torch_mod
                _torch_tensor_type[0] = _torch_mod.Tensor
            except Exception:
                _torch_tensor_type[0] = None
        return _torch_tensor_type[0]

    def _is_tensor_like(val):
        """Return True if val looks like a tensor for formatting purposes.

        Prefer isinstance(torch.Tensor); otherwise duck-typing:
        callable data_ptr(), plus shape and dtype (covers StridedBuffer, etc.).
        """
        _torch_tensor = _get_torch_tensor_type()
        if _torch_tensor is not None and isinstance(val, _torch_tensor):
            return True
        return (hasattr(val, 'data_ptr') and callable(getattr(val, 'data_ptr', None))
                and hasattr(val, 'shape') and hasattr(val, 'dtype'))

    def _ptr_hex(val):
        """Format a pointer or integer as 0x... (ApiTrace style)."""
        try:
            if val is None:
                return "0x0"
            if isinstance(val, int):
                return f"0x{val:x}"
            iv = int(val)
            return f"0x{iv:x}"
        except Exception:
            return "0x0"

    def _tensor_host_and_mem_handles(t):
        """Resolve tensor_host_handle / mem_handle; fall back to id(t) and data_ptr()."""
        th = getattr(t, "tensor_host_handle", None)
        if th is None:
            th = getattr(t, "_tensor_host_handle", None)
        if th is None:
            th = id(t)
        mh = getattr(t, "mem_handle", None)
        if mh is None:
            mh = getattr(t, "_mem_handle", None)
        if mh is None:
            try:
                mh = t.data_ptr()
            except Exception:
                mh = 0
        return th, mh

    # ---------- Formatting helpers ----------
    def _format_tensor_block(t, indent="  "):
        """Format a tensor as a multi-line attribute block (operator + kernel).

        Example:
          tensor_host_handle: type=void*; value=0x...;
          mem_handle: type=void*; value=0x...;
          data_type: type=torch.dtype; value=torch.float32;
          rank: type=long; value=2;
          storage_offset: type=long; value=0;
          dims: type=long; value=[128,256];
          strides: type=long; value=[256,1];
          device: type=torch.device; value=gcu:0;
        """
        th, mh = _tensor_host_and_mem_handles(t)
        lines = [
            f"{indent}tensor_host_handle: type=void*; value={_ptr_hex(th)};",
            f"{indent}mem_handle: type=void*; value={_ptr_hex(mh)};",
            f"{indent}data_type: type=torch.dtype; value={getattr(t, 'dtype', 'N/A')};",
            f"{indent}rank: type=long; value={t.ndim};",
        ]
        try:
            lines.append(f"{indent}storage_offset: type=long; value={t.storage_offset()};")
        except Exception:
            off = getattr(t, "offset", None)
            if off is not None:
                lines.append(f"{indent}storage_offset: type=long; value={off};")
            else:
                lines.append(f"{indent}storage_offset: type=long; value=N/A;")
        lines.append(f"{indent}dims: type=long; value={list(t.shape)};")
        try:
            lines.append(f"{indent}strides: type=long; value={list(t.stride())};")
        except Exception:
            pass
        try:
            lines.append(f"{indent}device: type=torch.device; value={t.device};")
        except Exception:
            pass
        return "\n".join(lines)

    def _format_scalar_inline(value):
        """Format a scalar on one line (TopsFlame style): type=<type>; value=<repr>;
        floats also get ieee-754 hex (TopsOp ApiTrace alignment).
        """
        if isinstance(value, (list, tuple)) and len(value) > 10:
            return f"type={type(value).__name__}; value=(len={len(value)});"
        r = repr(value)
        if len(r) > 200:
            r = r[:200] + "..."
        base = f"type={type(value).__name__}; value={r};"
        if isinstance(value, float):
            base += f" ieee-754={value.hex()};"
        return base

    def _format_param(name, value, prefix="", indent="  "):
        """Format one parameter: tensor multi-line, scalar one line, None as tensor null.

        Tensor:
          <prefix><name>
            tensor_host_handle / mem_handle / torch.dtype / ...
        List of tensors:
          <prefix><name>: type=list; len=N;
            [0]
              tensor_host_handle / mem_handle / ...
            [1]
              ...
        Scalar:
          <prefix><name>: type=int; value=1024;
        None:
          <prefix><name>  tensor null
        """
        if _is_tensor_like(value):
            return f"{prefix}{name}\n{_format_tensor_block(value, indent)}"
        if value is None:
            return f"{prefix}{name}  tensor null"
        if isinstance(value, (list, tuple)) and any(_is_tensor_like(v) for v in value):
            parts = [f"{prefix}{name}: type={type(value).__name__}; len={len(value)};"]
            for idx, elem in enumerate(value):
                if _is_tensor_like(elem):
                    parts.append(f"{indent}[{idx}]")
                    parts.append(_format_tensor_block(elem, indent + "  "))
                else:
                    parts.append(f"{indent}[{idx}]: {_format_scalar_inline(elem)}")
            return "\n".join(parts)
        return f"{prefix}{name}: {_format_scalar_inline(value)}"

    def _format_tensor_block_kernel(t, indent="  "):
        """Kernel tensor block (same as `_format_tensor_block`)."""
        return _format_tensor_block(t, indent)

    def _format_param_kernel_trace(name, value, indent="  "):
        """Kernel params: same tensor layout as operator; bare param names (no [i] prefix)."""
        if _is_tensor_like(value):
            return f"{name}\n{_format_tensor_block_kernel(value, indent)}"
        if value is None:
            return f"{name}  tensor null"
        return f"{name}: {_format_scalar_inline(value)}"

    def _kernel_compile_options_lines(jit_fn, kwargs, kernel_iface=None):
        """Read num_warps / num_stages without calling backend.parse_options.

        Priority: Autotuner Config (walk wrapper chain) > launch kwargs > defaults.
        This avoids triggering GCUOptions.__init__ / os.makedirs on every launch.
        """
        num_warps = None
        num_stages = None
        if kernel_iface is not None:
            fn = kernel_iface
            seen = set()
            while fn is not None and id(fn) not in seen:
                seen.add(id(fn))
                if hasattr(fn, 'configs'):
                    cfg = getattr(fn, 'best_config', None)
                    if cfg is None and fn.configs:
                        cfg = fn.configs[0]
                    if cfg is not None:
                        num_warps = getattr(cfg, 'num_warps', None)
                        num_stages = getattr(cfg, 'num_stages', None)
                    break
                fn = getattr(fn, 'jit_function', None) or getattr(fn, 'fn', None)
        if num_warps is None:
            num_warps = kwargs.get('num_warps', None)
        if num_stages is None:
            num_stages = kwargs.get('num_stages', None)
        out = []
        if num_warps is not None:
            out.append(f"num_warps: {_format_scalar_inline(num_warps)}")
        if num_stages is not None:
            out.append(f"num_stages: {_format_scalar_inline(num_stages)}")
        return out

    # Skip only Triton-internal frames (minimal set to reduce false positives).
    # Also match os.sep variants for Windows compatibility.
    _TRITON_INTERNAL_1 = "triton/runtime"
    _TRITON_INTERNAL_2 = "triton/__init__"
    _TRITON_INTERNAL_3 = "triton_gcu/"

    def _is_triton_internal(filename):
        return (_TRITON_INTERNAL_1 in filename
                or _TRITON_INTERNAL_2 in filename
                or _TRITON_INTERNAL_3 in filename)

    # Python code object flags
    _CO_VARARGS = 0x04       # function uses *args
    _CO_VARKEYWORDS = 0x08   # function uses **kwargs

    def _is_likely_wrapper(frame):
        """Heuristic: is this frame a decorator / thin wrapper?

        Rule: no named params (except self/cls) + *args and/or **kwargs in co_flags
        (typical pass-through). Covers __getitem__ bridge lambdas, functools.wraps, etc.

        CO_VARARGS / CO_VARKEYWORDS separate wrappers from zero-arg real functions:
          - def main():               → no *args/**kwargs → not a wrapper
          - def run(self, *a, **kw):  → *args/**kwargs → wrapper
          - lambda *a, **kw: f(*a)    → wrapper
          - lambda A, B: f[g](A, B)   → named params → not a wrapper (user op)
        """
        code = frame.f_code

        nargs = code.co_argcount + code.co_kwonlyargcount
        params = code.co_varnames[:nargs]
        named_params = [p for p in params if p not in ("self", "cls")]
        has_varargs = bool(code.co_flags & _CO_VARARGS)
        has_varkeywords = bool(code.co_flags & _CO_VARKEYWORDS)

        if len(named_params) == 0 and (has_varargs or has_varkeywords):
            return True

        return False

    def _has_tensor_param(frame):
        """True if this frame's function has a named torch.Tensor parameter (L1 signal).

        Uses isinstance(torch.Tensor) only — not _is_tensor_like.
        Internal wrappers (e.g. add_func_wrapper_rank_1 from @pointwise_dynamic) take
        StridedBuffer, not Tensor; _is_tensor_like would stop on the wrapper instead of
        the real operator (e.g. add(A, B)).
        """
        _torch_tensor = _get_torch_tensor_type()
        if _torch_tensor is None:
            return False
        code = frame.f_code
        nargs = code.co_argcount + code.co_kwonlyargcount
        param_names = code.co_varnames[:nargs]
        locals_dict = frame.f_locals
        for name in param_names:
            if name in ("self", "cls"):
                continue
            if isinstance(locals_dict.get(name), _torch_tensor):
                return True
        return False

    def _find_operator_frame():
        """Walk the stack upward to find the operator frame that launched the kernel.

        Two-tier strategy:
          L1 — first non-wrapper frame with a named Tensor parameter
          L2 — first non-internal, non-wrapper frame (fallback)

        Returns the resolved operator frame (L1/L2 best effort).
        """
        frame = sys._getframe(2)

        tensor_frame = None
        fallback_frame = None
        first_non_triton = None

        depth = 0
        MAX_DEPTH = 20

        while frame is not None and depth < MAX_DEPTH:
            filename = frame.f_code.co_filename or ""

            if _is_triton_internal(filename):
                frame = frame.f_back
                continue

            depth += 1

            if first_non_triton is None:
                first_non_triton = frame

            if _is_likely_wrapper(frame):
                frame = frame.f_back
                continue

            if fallback_frame is None:
                fallback_frame = frame

            if _has_tensor_param(frame):
                tensor_frame = frame
                break

            frame = frame.f_back

        return tensor_frame or fallback_frame or first_non_triton

    def _alloc_op_kernel_seq(op_frame):
        """Return (op_id, kernel_idx) for this launch (per-thread, hierarchical).

        op_id increments when the operator frame changes (new host invocation).
        kernel_idx counts kernels under the current op session (1-based).
        If op_frame is None, use op_id=0 and a per-thread orphan counter.
        """
        tl = _seq_state
        if op_frame is None:
            k = getattr(tl, "orphan_k", 0) + 1
            tl.orphan_k = k
            return (0, k)
        same = False
        ref = getattr(tl, "sess_frame_ref", None)
        if ref is not None:
            prev = ref()
            if prev is not None and prev is op_frame:
                same = True
        if not same and getattr(tl, "sess_frame_id", None) == id(op_frame):
            same = True
        if not same:
            tl.op_session = getattr(tl, "op_session", 0) + 1
            tl.kernel_in_sess = 0
            try:
                tl.sess_frame_ref = weakref.ref(op_frame)
                if hasattr(tl, "sess_frame_id"):
                    tl.__dict__.pop("sess_frame_id", None)
            except TypeError:
                tl.sess_frame_ref = None
                tl.sess_frame_id = id(op_frame)
        tl.kernel_in_sess = getattr(tl, "kernel_in_sess", 0) + 1
        return (tl.op_session, tl.kernel_in_sess)

    def _build_op_trace_buf(op_id, op_frame):
        """Build TopsFlame-style operator trace lines.

        Format:
          I! triton (<version>) operator <func_name>() called:
          OpTrace (<optrace_version>)
          [op:<op_id>]
            File: <file>:<co_firstlineno> (definition line, not the kernel call line)
          <param>   (tensor multi-line, scalar single-line)
          Time: ...
          Process=...;Thread=...;

        Returns the list of lines (empty list if op_frame is None).
        The same buf is used for both file-trace output and topstx payload.
        """
        if op_frame is None:
            return []

        code = op_frame.f_code
        func_name = code.co_name
        filename = code.co_filename
        lineno = code.co_firstlineno

        nargs = code.co_argcount + code.co_kwonlyargcount
        param_names = list(code.co_varnames[:nargs])
        if param_names and param_names[0] in ("self", "cls"):
            param_names = param_names[1:]
        locals_dict = op_frame.f_locals

        buf = []
        buf.append("")
        buf.append(f"I! triton ({_triton_version}) operator {func_name}() called:")
        buf.append(f"OpTrace ({_OPTRACE_VERSION})")
        buf.append(f"[op:{op_id}]")
        buf.append(f"  File: {filename}:{lineno}")

        buf.append("")

        for name in param_names:
            if name in locals_dict:
                buf.append(_format_param(name, locals_dict[name]))

        buf.append(f"Time: {_timestamp()}")
        buf.append(_footer())
        return buf

    # ================================================================
    # Triton kernel level (KernelInterface.__getitem__ monkey-patch)
    #
    # Call path:
    #   kernel_fn[grid](*args, **kwargs)
    #     → KernelInterface.__getitem__(grid) returns launcher lambda
    #     → launcher(*args, **kwargs)
    #       → self.run(*args, grid=grid, warmup=False, **kwargs)
    #
    # KernelInterface.__getitem__ is the only entry for kernel[grid](...).
    # All KernelInterface subclasses (JITFunction, LibEntry, Autotuner, Heuristics,
    # third-party wrappers) go through this path.
    #
    # Benefits:
    # - Single hook covers all frameworks/caches
    # - Warmup/benchmark paths that call self.fn.run() skip __getitem__
    # - No thread-local re-entrancy flags
    # - No circular import issues (depends only on Triton)
    #
    # Metadata: _find_jit_function() walks fn / jit_function to the JITFunction,
    # then reads params / constexprs / etc. Works for arbitrarily nested wrappers.
    # ================================================================
    _KernelInterface = None
    try:
        from triton.runtime.jit import JITFunction

        _KernelInterface = None
        for _base in JITFunction.__mro__:
            if _base.__name__ == 'KernelInterface':
                _KernelInterface = _base
                break
        if _KernelInterface is None:
            raise ImportError("Cannot find KernelInterface in JITFunction MRO")

        _original_getitem = _KernelInterface.__getitem__

        def _find_jit_function(kernel_iface):
            """Walk wrappers downward to the underlying JITFunction.

            Nesting e.g. LibEntry → Autotuner → Heuristics → JITFunction.
            Prefer jit_function (LibEntry), else fn.
            """
            fn = kernel_iface
            seen = set()
            while fn is not None and id(fn) not in seen:
                if isinstance(fn, JITFunction):
                    return fn
                seen.add(id(fn))
                fn = getattr(fn, 'jit_function', None) or getattr(fn, 'fn', None)
            return None

        def _resolve_grid(grid, kernel_iface, jit_fn, args, kwargs):
            """Evaluate a callable grid to its actual tuple value.

            Builds a meta dict from positional args (mapped to param names),
            kwargs, and autotuner config values (BLOCK_M, BLOCK_N, etc.).
            Returns a formatted string like '(1,) (<callable at ...>)'.
            Falls back to just the source location on failure.
            """
            if not callable(grid):
                return f"grid: {grid}"
            try:
                gc = grid.__code__
                grid_src = f"<callable at {gc.co_filename}:{gc.co_firstlineno}>"
            except Exception:
                grid_src = "<callable>"
            meta = dict(kwargs)
            if jit_fn is not None:
                params = jit_fn.params
                for i, a in enumerate(args):
                    if i < len(params):
                        meta[params[i].name] = a
            fn = kernel_iface
            seen = set()
            while fn is not None and id(fn) not in seen:
                seen.add(id(fn))
                if hasattr(fn, 'configs'):
                    try:
                        cfg = getattr(fn, 'best_config', None)
                        if cfg is None and fn.configs:
                            cfg = fn.configs[0]
                        if cfg is not None:
                            meta.update(cfg.all_kwargs())
                    except Exception:
                        pass
                    break
                fn = getattr(fn, 'jit_function', None) or getattr(fn, 'fn', None)
            try:
                grid_val = grid(meta)
                return f"grid: {grid_val}"
            except Exception:
                return f"grid: {grid_src}"

        def _wrap_traced(self, grid, launcher):
            def _traced_launcher(*args, **kwargs):
                # Nested launch from an already-traced call (e.g. the native
                # cache proxy falling back to the wrapped launcher it captured
                # at proxy-build time): pass through without double-tracing.
                if getattr(_getitem_reentrant, "active", False):
                    return launcher(*args, **kwargs)
                jit_fn = _find_jit_function(self)
                kernel_name = None
                if jit_fn is not None:
                    kernel_name = getattr(jit_fn.fn, '__name__', None) or getattr(jit_fn, '_fn_name', 'unknown')

                # Kernel-name filter (device_kernel_name mode): only the specified
                # kernel is traced; every other launch runs the original launcher
                # untouched. The re-entrancy flag is still set so the inductor hook
                # also skips this launch.
                if _kernel_name_filter is not None and kernel_name != _kernel_name_filter:
                    _getitem_reentrant.active = True
                    try:
                        return launcher(*args, **kwargs)
                    finally:
                        _getitem_reentrant.active = False

                # Operator-frame resolution (stack introspection) is only needed
                # when emitting operator-level trace. Device-only mode skips it
                # to avoid the per-launch stack-walk overhead, and drops the
                # [op:N kernel:M] correlation tag along with it.
                if enable_op:
                    op_frame = _find_operator_frame()
                    op_id, kernel_idx = _alloc_op_kernel_seq(op_frame)
                    _op_tag = f"[op:{op_id} kernel:{kernel_idx}]"
                else:
                    op_frame = None
                    op_id = 0
                    kernel_idx = 0
                    _op_tag = ""

                # ---------- Operator level (first kernel under this host op session) ----------
                if enable_op and op_frame is not None and kernel_idx == 1:
                    _op_buf = _build_op_trace_buf(op_id, op_frame)
                    if _op_buf:
                        _trace_flush("\n".join(_op_buf))

                # ---------- Triton kernel level (called) ----------
                _kernel_text = None

                if _BUILD_KERNEL_TEXT and jit_fn is not None:
                    # Trace construction must never break the actual launch:
                    # any formatting failure degrades to "no trace for this
                    # kernel" instead of propagating into model execution.
                    try:
                        params = jit_fn.params

                        _kernel_buf = []
                        _kernel_buf.append(f"I! triton ({_triton_version}) kernel {kernel_name}() called:")
                        _kernel_buf.append(f"OpTrace ({_OPTRACE_VERSION})")
                        if _op_tag:
                            _kernel_buf.append(_op_tag)

                        try:
                            src_file = jit_fn.fn.__code__.co_filename
                            src_line = jit_fn.fn.__code__.co_firstlineno
                            _kernel_buf.append(f"  Defined at: {src_file}:{src_line}")
                        except Exception:
                            pass

                        for i, a in enumerate(args):
                            pname = params[i].name if i < len(params) else f"arg{i}"
                            _kernel_buf.append(_format_param_kernel_trace(pname, a))

                        param_name_set = {p.name for p in params}
                        for k, v in sorted(kwargs.items()):
                            if k in param_name_set:
                                _kernel_buf.append(_format_param_kernel_trace(k, v))

                        _kernel_buf.append(_resolve_grid(grid, self, jit_fn, args, kwargs))

                        for _opt_line in _kernel_compile_options_lines(jit_fn, kwargs, self):
                            _kernel_buf.append(_opt_line)

                        _kernel_buf.append(f"Time: {_timestamp()}")
                        _kernel_buf.append(_footer())

                        _kernel_text = "\n".join(_kernel_buf)
                    except Exception:
                        _kernel_text = None

                if enable_triton and _kernel_text:
                    _trace_flush(_kernel_text)

                # TOPSTX: kernel push_range (only when running under topsprof)
                _topstx_kernel_pushed = False
                if _topstx_active and _kernel_text:
                    try:
                        _attrs = _topstx_domain.get_event_attributes(
                            message=f"triton kernel:{kernel_name}",
                            color=_TOPSTX_KERNEL_COLOR,
                            payload=_kernel_text,
                        )
                        _topstx_domain.push_range(_attrs)
                        _topstx_kernel_pushed = True
                    except Exception:
                        pass

                # ---- Original launcher (compile + launch) ----
                # Mark this thread as inside the __getitem__ launch path so the
                # inductor CachingAutotuner.run hook can skip re-tracing if the
                # launcher routes through a CachingAutotuner internally.
                _getitem_reentrant.active = True
                try:
                    ret = launcher(*args, **kwargs)
                except Exception as e:
                    if enable_triton:
                        kn = (getattr(jit_fn.fn, '__name__', None) or getattr(jit_fn, '_fn_name', 'unknown')) if jit_fn else "unknown"
                        _fail = [
                            f"I! triton ({_triton_version}) kernel {kn}() FAILED:",
                            f"OpTrace ({_OPTRACE_VERSION})",
                        ]
                        _fail.append(_resolve_grid(grid, self, jit_fn, args, kwargs))
                        _fail.extend(_kernel_compile_options_lines(jit_fn, kwargs, self))
                        _fail.extend([
                            (_op_tag + " " if _op_tag else "") + f"{type(e).__name__}: {e}",
                            f"Time: {_timestamp()}",
                            _footer(),
                        ])
                        _trace_flush("\n".join(_fail))
                    raise
                finally:
                    _getitem_reentrant.active = False
                    if _topstx_kernel_pushed:
                        try:
                            _topstx_domain.pop_range()
                        except Exception:
                            pass

                return ret

            _traced_launcher._optrace_wrapped = True
            return _traced_launcher

        def _traced_getitem(self, grid):
            launcher = _original_getitem(self, grid)
            if getattr(launcher, "_optrace_wrapped", False):
                return launcher
            return _wrap_traced(self, grid, launcher)

        # JITFunction overrides __getitem__ (native JIT-cache proxy + memo), so
        # wrapping only KernelInterface.__getitem__ would miss it. Wrap the
        # override too; the _optrace_wrapped marker keeps a fall-through to
        # super().__getitem__ from being traced twice.
        # When the native C proxy is active, tracing runs outside it on each
        # launch (the tracing overhead is intentional; without op_trace the
        # proxy's exact/structural fast path runs from C directly).
        _original_jit_getitem = getattr(JITFunction, "__getitem__", None)

        def _traced_getitem_jit(self, grid):
            launcher = _original_jit_getitem(self, grid)
            if getattr(launcher, "_optrace_wrapped", False):
                return launcher
            return _wrap_traced(self, grid, launcher)

        if _file_trace_enabled or _topstx_active:
            _KernelInterface.__getitem__ = _traced_getitem
            if _original_jit_getitem is not None:
                JITFunction.__getitem__ = _traced_getitem_jit

        if _file_trace_enabled:
            _trace_print(f"I! triton ({_triton_version}) OpTrace installed.")
            _trace_print(f"OpTrace ({_OPTRACE_VERSION})")
            _trace_print(f"  mode={mode}, host={enable_op}, device={enable_triton}")
            if _kernel_name_filter is not None:
                _trace_print(f"  kernel_filter={_kernel_name_filter}")
            _trace_print(f"  hook=KernelInterface.__getitem__ (universal)")
            if _use_stderr:
                _trace_print(f"  output=stderr")
            else:
                _trace_print(f"  output_dir={trace_output_dir}")
                _trace_print(f"  file_pattern=triton_optrace_<hostname>_<pid>_<tid>.log")
            _trace_print(f"Time: {_timestamp()}")
            _trace_print(_footer())
    except Exception as e:
        _trace_print(f"I! triton OpTrace WARNING: failed to install: {e}")

    # ================================================================
    # Inductor path: CachingAutotuner.run() hook
    #
    # torch.inductor's CachingAutotuner calls .run(*args, stream=...)
    # directly, bypassing KernelInterface.__getitem__. Patch its run()
    # to emit kernel-level trace for inductor-compiled kernels.
    #
    # Re-entrancy guard: the __getitem__ hook sets _getitem_reentrant.active
    # while the launcher runs; if CachingAutotuner.run is invoked from within
    # that path (normal kernel[grid](...) flow that routes through a
    # CachingAutotuner), the inductor hook below skips to avoid double-tracing.
    # The flag is now set directly inside _traced_launcher (no extra wrapper),
    # saving one closure/try-finally layer per kernel launch.
    # ================================================================
    # The hook is installed when torch.inductor's heuristics module is imported
    # (or at once if it already is).  Importing torch here instead would
    # re-enter torch's module body when op trace is installed from the first
    # `import triton` -- see the module docstring.
    _inductor_hook_state = [False]  # [installed]

    def _install_inductor_hook():
        if _inductor_hook_state[0]:
            return
        _inductor_hook_state[0] = True
        # Also callable from a deferred import (see _schedule_inductor_hook)
        # once torch.inductor's heuristics is loaded.
        try:
            from torch._inductor.runtime.triton_heuristics import CachingAutotuner as _CachingAutotuner

            _original_ca_run = _CachingAutotuner.run

            def _get_inductor_kernel_name(ca_instance):
                """Extract kernel name from a CachingAutotuner instance."""
                fn = getattr(ca_instance, 'fn', None)
                if fn is not None:
                    if isinstance(fn, JITFunction):
                        return getattr(fn.fn, '__name__', None) or getattr(fn, '_fn_name', 'unknown')
                    return getattr(fn, '__name__', None) or getattr(fn, '_fn_name', 'unknown')
                inductor_meta = getattr(ca_instance, 'inductor_meta', None)
                if inductor_meta and 'kernel_name' in inductor_meta:
                    return inductor_meta['kernel_name']
                return 'unknown_inductor_kernel'

            def _get_inductor_grid_info(ca_instance, args):
                """Best-effort grid info from inductor_meta."""
                inductor_meta = getattr(ca_instance, 'inductor_meta', None)
                if inductor_meta:
                    grid_expr = inductor_meta.get('grid', None)
                    if grid_expr is not None:
                        if callable(grid_expr):
                            try:
                                grid_val = grid_expr(*args)
                                return f"grid: {grid_val}"
                            except Exception:
                                pass
                        return f"grid: {grid_expr}"
                return "grid: (inductor-managed)"

            def _get_inductor_kernel_params(ca_instance):
                """Get parameter names from the inner JITFunction."""
                fn = getattr(ca_instance, 'fn', None)
                if fn is not None:
                    if isinstance(fn, JITFunction):
                        return fn.params
                    inner = getattr(fn, 'fn', None)
                    if inner is not None and isinstance(inner, JITFunction):
                        return inner.params
                return None

            def _get_inductor_compile_info(ca_instance):
                """Extract compile options (num_warps, num_stages) from CachingAutotuner.

                These values are NOT in triton_meta; they live on Config objects:
                  - After autotune: self.launchers[0].config.num_warps/num_stages
                  - Before autotune: self.configs[0].num_warps/num_stages (first/only config)
                """
                lines = []
                num_warps = None
                num_stages = None
                launchers = getattr(ca_instance, 'launchers', None)
                if launchers:
                    try:
                        cfg = launchers[0].config
                        num_warps = getattr(cfg, 'num_warps', None)
                        num_stages = getattr(cfg, 'num_stages', None)
                    except (IndexError, AttributeError):
                        pass
                if num_warps is None:
                    configs = getattr(ca_instance, 'configs', None)
                    if configs:
                        try:
                            cfg = configs[0]
                            num_warps = getattr(cfg, 'num_warps', None)
                            num_stages = getattr(cfg, 'num_stages', None)
                        except (IndexError, AttributeError):
                            pass
                if num_warps is not None:
                    lines.append(f"num_warps: {_format_scalar_inline(num_warps)}")
                if num_stages is not None:
                    lines.append(f"num_stages: {_format_scalar_inline(num_stages)}")
                return lines

            def _traced_ca_run(self, *args, **kwargs):
                if getattr(_inductor_reentrant, 'active', False):
                    return _original_ca_run(self, *args, **kwargs)
                if getattr(_getitem_reentrant, 'active', False):
                    return _original_ca_run(self, *args, **kwargs)

                # Kernel-name filter (device_kernel_name mode): skip non-matching
                # kernels with zero trace overhead.
                if _kernel_name_filter is not None:
                    if _get_inductor_kernel_name(self) != _kernel_name_filter:
                        return _original_ca_run(self, *args, **kwargs)

                _inductor_reentrant.active = True
                try:
                    if enable_op:
                        op_frame = _find_operator_frame()
                        op_id, kernel_idx = _alloc_op_kernel_seq(op_frame)
                        _op_tag = f"[op:{op_id} kernel:{kernel_idx}]"
                    else:
                        op_frame = None
                        op_id = 0
                        kernel_idx = 0
                        _op_tag = ""

                    if enable_op and op_frame is not None and kernel_idx == 1:
                        _op_buf = _build_op_trace_buf(op_id, op_frame)
                        if _op_buf:
                            _trace_flush("\n".join(_op_buf))

                    kernel_name = _get_inductor_kernel_name(self)
                    params = _get_inductor_kernel_params(self)
                    _kernel_text = None

                    if _BUILD_KERNEL_TEXT:
                        # Trace construction must never break the actual launch:
                        # any formatting failure degrades to "no trace for this
                        # kernel" instead of propagating into model execution.
                        try:
                            _kernel_buf = []
                            _kernel_buf.append(f"I! triton ({_triton_version}) kernel {kernel_name}() called:")
                            _kernel_buf.append(f"OpTrace ({_OPTRACE_VERSION})")
                            if _op_tag:
                                _kernel_buf.append(f"{_op_tag} (inductor)")

                            fn = getattr(self, 'fn', None)
                            if fn is not None:
                                try:
                                    jit_fn = fn if isinstance(fn, JITFunction) else getattr(fn, 'fn', None)
                                    if jit_fn is not None and isinstance(jit_fn, JITFunction):
                                        src_file = jit_fn.fn.__code__.co_filename
                                        src_line = jit_fn.fn.__code__.co_firstlineno
                                        _kernel_buf.append(f"  Defined at: {src_file}:{src_line}")
                                except Exception:
                                    pass

                            non_stream_args = args
                            if params is not None:
                                for i, a in enumerate(non_stream_args):
                                    pname = params[i].name if i < len(params) else f"arg{i}"
                                    _kernel_buf.append(_format_param_kernel_trace(pname, a))
                            else:
                                for i, a in enumerate(non_stream_args):
                                    _kernel_buf.append(_format_param_kernel_trace(f"arg{i}", a))

                            _kernel_buf.append(_get_inductor_grid_info(self, args))

                            for opt_line in _get_inductor_compile_info(self):
                                _kernel_buf.append(opt_line)

                            stream_val = kwargs.get('stream', None)
                            if stream_val is not None:
                                _kernel_buf.append(f"stream: {_format_scalar_inline(stream_val)}")

                            _kernel_buf.append(f"Time: {_timestamp()}")
                            _kernel_buf.append(_footer())

                            _kernel_text = "\n".join(_kernel_buf)
                        except Exception:
                            _kernel_text = None

                    if enable_triton and _kernel_text:
                        _trace_flush(_kernel_text)

                    # TOPSTX: kernel push_range (inductor path, only when running under topsprof)
                    _topstx_kernel_pushed = False
                    if _topstx_active and _kernel_text:
                        try:
                            _attrs = _topstx_domain.get_event_attributes(
                                message=f"triton kernel:{kernel_name}",
                                color=_TOPSTX_KERNEL_COLOR,
                                payload=_kernel_text,
                            )
                            _topstx_domain.push_range(_attrs)
                            _topstx_kernel_pushed = True
                        except Exception:
                            pass

                    try:
                        ret = _original_ca_run(self, *args, **kwargs)
                    except Exception as e:
                        if enable_triton:
                            kn = _get_inductor_kernel_name(self)
                            _fail = [
                                f"I! triton ({_triton_version}) kernel {kn}() FAILED:",
                                f"OpTrace ({_OPTRACE_VERSION})",
                                (_op_tag + " " if _op_tag else "") + f"(inductor) {type(e).__name__}: {e}",
                                f"Time: {_timestamp()}",
                                _footer(),
                            ]
                            _trace_flush("\n".join(_fail))
                        raise
                    finally:
                        if _topstx_kernel_pushed:
                            try:
                                _topstx_domain.pop_range()
                            except Exception:
                                pass

                    return ret
                finally:
                    _inductor_reentrant.active = False

            _CachingAutotuner.run = _traced_ca_run

            if _file_trace_enabled:
                _trace_print(f"  hook=CachingAutotuner.run (inductor path)")
        except ImportError:
            pass
        except Exception as e:
            _trace_print(f"I! triton OpTrace WARNING: failed to install inductor hook: {e}")

    def _schedule_inductor_hook():
        if _inductor_hook_state[0]:
            return
        if 'torch._inductor.runtime.triton_heuristics' in sys.modules:
            _install_inductor_hook()
            return

        class _InductorHookLoader(_importlib_abc.Loader):
            def __init__(self, loader, finder):
                self._loader = loader
                self._finder = finder

            def create_module(self, spec):
                create = getattr(self._loader, 'create_module', None)
                return create(spec) if create is not None else None

            def exec_module(self, module):
                self._loader.exec_module(module)
                self._finder._retire()
                try:
                    _install_inductor_hook()
                except Exception:
                    pass

        class _InductorHookFinder(_importlib_abc.MetaPathFinder):
            _TARGET = 'torch._inductor.runtime.triton_heuristics'

            def _retire(self):
                try:
                    sys.meta_path.remove(self)
                except ValueError:
                    pass

            def find_spec(self, fullname, path=None, target=None):
                if fullname != self._TARGET:
                    return None
                spec = None
                for finder in sys.meta_path:
                    if finder is self:
                        continue
                    find_spec = getattr(finder, 'find_spec', None)
                    if find_spec is None:
                        continue
                    spec = find_spec(fullname, path, target)
                    if spec is not None:
                        break
                if spec is None or spec.loader is None:
                    return None
                spec.loader = _InductorHookLoader(spec.loader, self)
                return spec

        if not any(isinstance(f, _InductorHookFinder) for f in sys.meta_path):
            sys.meta_path.insert(0, _InductorHookFinder())

    _schedule_inductor_hook()


def install_op_trace_from_env():
    """Install op trace according to TRITON_GCU_OP_TRACE, mirroring kurama.

    - a mode set (and not a falsy token) -> install it;
    - unset/falsy, but topstx importable -> install "none", which keeps the
      topstx kernel ranges enabled without writing trace files;
    - otherwise -> nothing, zero overhead.
    """
    import os

    trace_config = os.environ.get("TRITON_GCU_OP_TRACE", "")
    if trace_config and trace_config.strip().lower() not in ("0", "false", "no", "off"):
        _install_op_trace(trace_config)
        return
    try:
        import topstx  # noqa: F401
    except ImportError:
        return
    _install_op_trace("none")
