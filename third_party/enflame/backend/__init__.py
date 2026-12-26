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

import os

# Disable the ASAN MMU map path in the GCU runtime.  Must be set before the
# backend is imported, since the native libraries read it at load time.
os.environ.setdefault("GCU_ASAN_MMUMAP", "false")

# ---------------------------------------------------------------------------
# Op Trace (TRITON_GCU_OP_TRACE), implemented in backend/op_trace.py.
#
# This package is imported from triton.runtime.jit, i.e. while
# triton.runtime.jit is still executing and KernelInterface does not exist yet.
# Op trace patches KernelInterface.__getitem__, so it cannot be installed here;
# it has to wait until triton.runtime is in place.  `import triton` imports
# triton.language right after triton.runtime, so a one-shot import hook on
# triton.language is a reliable late point to install from.
#
# Nothing is imported eagerly: the hook only runs op_trace.install_op_trace_
# from_env() once, and op_trace itself imports torch lazily (importing torch
# while `import triton` is still running re-enters torch_gcu and aborts).
# ---------------------------------------------------------------------------
import sys as _sys
import importlib.abc as _importlib_abc


def _install_op_trace_now():
    try:
        from triton.backends.enflame import op_trace
        op_trace.install_op_trace_from_env()
    except Exception as exc:  # never break `import triton` because of tracing
        print(f"I! triton OpTrace WARNING: failed to install op trace: {exc}", file=_sys.stderr)


def _runtime_ready():
    jit = _sys.modules.get("triton.runtime.jit")
    return jit is not None and hasattr(jit, "KernelInterface")


class _DeferredOpTraceInstaller(_importlib_abc.MetaPathFinder):
    """One-shot meta path finder that installs op trace after triton.language imports.

    It does not provide the module itself: it delegates the lookup to the
    remaining finders and wraps the returned loader, so triton.language (and
    everything underneath it) is imported exactly as before.  The hook removes
    itself before installing, so later imports and reloads are unaffected.
    """

    _TARGET = "triton.language"

    def find_spec(self, fullname, path, target=None):
        if fullname != self._TARGET:
            return None
        spec = None
        for finder in _sys.meta_path:
            if finder is self:
                continue
            find_spec = getattr(finder, "find_spec", None)
            if find_spec is None:
                continue
            spec = find_spec(fullname, path, target)
            if spec is not None:
                break
        if spec is None or spec.loader is None:
            return None

        inner_loader = spec.loader
        installer = self

        class _DeferredLoader(_importlib_abc.Loader):

            def create_module(self, spec_):
                return inner_loader.create_module(spec_)

            def exec_module(self, module):
                try:
                    inner_loader.exec_module(module)
                finally:
                    installer._uninstall()
                    _install_op_trace_now()

        spec.loader = _DeferredLoader()
        return spec

    def _uninstall(self):
        try:
            _sys.meta_path.remove(self)
        except ValueError:
            pass


if _runtime_ready():
    # Triton was fully imported before this package was (e.g. an explicit
    # `import triton.backends.enflame` after `import triton`): install at once.
    _install_op_trace_now()
elif not any(isinstance(finder, _DeferredOpTraceInstaller) for finder in _sys.meta_path):
    _sys.meta_path.insert(0, _DeferredOpTraceInstaller())
