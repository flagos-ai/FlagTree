# Copyright 2025-     FlagOS Contributors
#
# Permission is hereby granted, free of charge, to any person obtaining a copy
# of this software and associated documentation files (the "Software"), to deal
# in the Software without restriction, including without limitation the rights
# to use, copy, modify, merge, publish, distribute, sublicense, and/or sell
# copies of the Software, and to permit persons to whom the Software is
# furnished to do so, subject to the following conditions:
#
# The above copyright notice and this permission notice shall be included in all
# copies or substantial portions of the Software.
#
# THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR
# IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY,
# FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT. IN NO EVENT SHALL THE
# AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER
# LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING FROM,
# OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS IN THE
# SOFTWARE.
"""Resolve Ascend NPU event and graph replay timing."""

from __future__ import annotations

import os
import sys
import warnings
from dataclasses import dataclass
from enum import Enum
from importlib import import_module
from importlib.machinery import PathFinder
from inspect import unwrap
from threading import Lock
from typing import Any, Callable, Sequence

from triton.flagtune.runtime.device import UnsupportedFlagTuneDeviceError
from triton.runtime.driver import driver

_NPU_GRAPH_COMPAT_MODULE = "torch_npu.contrib.transfer_to_npu"
_NPU_GRAPH_ALIASES = (
    ("CUDAGraph", "NPUGraph"),
    ("graph", "graph"),
    ("Event", "Event"),
    ("Stream", "Stream"),
    ("stream", "stream"),
    ("synchronize", "synchronize"),
)
_NPU_GRAPH_COMPAT_LOCK = Lock()
_NPU_GRAPH_COMPAT_READY = False
_NPU_GRAPH_COMPAT_ERROR: str | None = None


class BenchmarkMode(str, Enum):
    """Select ordinary event timing or a backend replay mechanism."""

    EVENT = "event"
    REPLAY = "replay"


def resolve_requested_mode(
    mode: BenchmarkMode | str | None = None,
    *,
    default: BenchmarkMode = BenchmarkMode.EVENT,
) -> BenchmarkMode:
    """Resolve an explicit mode or ``FLAGTUNE_BENCHMARK_MODE``.

    ``default`` lets protocol owners preserve their historical behavior while
    still honoring the explicit environment override.
    """
    requested = mode if mode is not None else os.environ.get("FLAGTUNE_BENCHMARK_MODE")
    if requested is None or requested == "":
        return BenchmarkMode(default)
    return BenchmarkMode(requested)


@dataclass(frozen=True)
class BenchmarkProtocol:
    """Describe the exact resolved benchmark semantics used by one tuner."""

    requested_mode: BenchmarkMode
    resolved_mode: BenchmarkMode
    implementation: str
    cache_policy: str
    warmup_ms: int
    measurement_ms: int
    n_retries: int
    per_replay_ms: float | None
    fallback_reason: str | None = None

    def cache_key(self) -> tuple[Any, ...]:
        """Return a stable identity suitable for persistent benchmark caches."""
        if self.resolved_mode is BenchmarkMode.EVENT:
            # Preserve the existing FlagGems BenchmarkCache v2 event identity.
            return ("triton_do_bench", self.warmup_ms, self.measurement_ms)
        return (
            self.implementation,
            self.warmup_ms,
            self.measurement_ms,
            self.n_retries,
            self.per_replay_ms,
        )

    def as_dict(self) -> dict[str, Any]:
        """Return JSON-safe audit metadata."""
        return {
            "requested_mode": self.requested_mode.value,
            "resolved_mode": self.resolved_mode.value,
            "implementation": self.implementation,
            "cache_policy": self.cache_policy,
            "warmup_ms": self.warmup_ms,
            "measurement_ms": self.measurement_ms,
            "n_retries": self.n_retries,
            "per_replay_ms": self.per_replay_ms,
            "fallback_reason": self.fallback_reason,
        }


@dataclass(frozen=True)
class ResolvedBenchmarker:
    """Pair a two-argument Autotuner benchmark callable with its protocol."""

    protocol: BenchmarkProtocol
    benchmark: Callable[[Callable[..., Any], Sequence[float]], Sequence[float]]


def validate_benchmark_request(
    mode: BenchmarkMode | str,
    warmup_ms: int,
    measurement_ms: int,
    n_retries: int,
) -> BenchmarkMode:
    try:
        selected = BenchmarkMode(mode)
    except ValueError as exc:
        raise ValueError("benchmark mode must be 'event' or 'replay'") from exc
    if not isinstance(warmup_ms, int) or isinstance(warmup_ms, bool) or warmup_ms < 0:
        raise ValueError("benchmark warmup_ms must be a non-negative integer")
    if (not isinstance(measurement_ms, int) or isinstance(measurement_ms, bool) or measurement_ms <= 0):
        raise ValueError("benchmark measurement_ms must be a positive integer")
    if not isinstance(n_retries, int) or isinstance(n_retries, bool) or n_retries <= 0:
        raise ValueError("benchmark n_retries must be a positive integer")
    return selected


def _npu_graph_compat_available() -> bool:
    """Find the compatibility module without executing any parent packages."""
    if _NPU_GRAPH_COMPAT_MODULE in sys.modules:
        return sys.modules[_NPU_GRAPH_COMPAT_MODULE] is not None
    search_path = None
    for name in ("torch_npu", "torch_npu.contrib"):
        if name in sys.modules:
            search_path = getattr(sys.modules[name], "__path__", None)
        else:
            spec = PathFinder.find_spec(name, search_path)
            search_path = spec.submodule_search_locations if spec else None
        if search_path is None:
            return False
    return PathFinder.find_spec(_NPU_GRAPH_COMPAT_MODULE, search_path) is not None


def _npu_graph_unavailable_reason(device) -> str | None:
    with _NPU_GRAPH_COMPAT_LOCK:
        if _NPU_GRAPH_COMPAT_ERROR is not None:
            # Keep subsequent Replay requests on the failure path even if
            # initialization partially changed the available interfaces.
            return None
        required = ("current_stream", *(npu_name for _, npu_name in _NPU_GRAPH_ALIASES))
        if any(not callable(getattr(device, name, None)) for name in required):
            return "active Triton backend does not provide a registered replay benchmarker"
        if not _npu_graph_compat_available():
            return f"TorchNPU CUDA compatibility module {_NPU_GRAPH_COMPAT_MODULE} is unavailable"
    return None


def _enable_npu_graph_compat(device) -> None:
    """Initialize and validate the process-wide CUDA aliases at first replay."""
    global _NPU_GRAPH_COMPAT_READY, _NPU_GRAPH_COMPAT_ERROR
    with _NPU_GRAPH_COMPAT_LOCK:
        if _NPU_GRAPH_COMPAT_READY:
            return
        if _NPU_GRAPH_COMPAT_ERROR is not None:
            raise RuntimeError(_NPU_GRAPH_COMPAT_ERROR)
        try:
            # Python reuses a loaded module and waits for a concurrent import.
            import_module(_NPU_GRAPH_COMPAT_MODULE)
            import torch

            for cuda_name, npu_name in _NPU_GRAPH_ALIASES:
                native = getattr(device, npu_name, None)
                if native is None or unwrap(getattr(torch.cuda, cuda_name, None)) is not unwrap(native):
                    raise RuntimeError(f"TorchNPU CUDA compatibility layer did not redirect torch.cuda.{cuda_name}")
        except Exception as exc:
            # transfer_to_npu can change more than the aliases checked here.
            # Preserve the failure without retaining a benchmark's traceback.
            _NPU_GRAPH_COMPAT_ERROR = (f"Cannot initialize TorchNPU Graph replay: {exc}. "
                                       "PyTorch interfaces may have changed. Restart the process to restore them.")
            raise RuntimeError(_NPU_GRAPH_COMPAT_ERROR) from exc
        _NPU_GRAPH_COMPAT_READY = True


def resolve_benchmarker(
    mode: BenchmarkMode | str,
    *,
    warmup_ms: int,
    measurement_ms: int,
    n_retries: int = 10,
    allow_fallback: bool = True,
) -> ResolvedBenchmarker:
    """Resolve when event fallback is safe, before importing Graph compatibility."""
    selected = validate_benchmark_request(mode, warmup_ms, measurement_ms, n_retries)
    active = driver.active
    backend = active.get_current_target().backend
    if backend != "npu":
        raise UnsupportedFlagTuneDeviceError(
            f"FlagTune on Triton 3.5 supports only Ascend backend 'npu', got {backend!r}")
    if selected is BenchmarkMode.REPLAY:
        get_interface = getattr(active, "get_device_interface", None)
        device = get_interface() if callable(get_interface) else None
        reason = _npu_graph_unavailable_reason(device)
        if reason is None:
            replay_count = 10
            if n_retries != replay_count:
                warnings.warn(
                    f"Triton's graph benchmark uses {replay_count} replays, requested {n_retries}",
                    RuntimeWarning,
                    stacklevel=2,
                )
            per_replay_ms = measurement_ms / replay_count

            def replay_benchmark(kernel_call, quantiles):
                _enable_npu_graph_compat(device)
                from triton.testing import do_bench_cudagraph

                device.current_stream().synchronize()
                return do_bench_cudagraph(kernel_call, rep=per_replay_ms, quantiles=quantiles)

            return ResolvedBenchmarker(
                protocol=BenchmarkProtocol(
                    requested_mode=selected,
                    resolved_mode=BenchmarkMode.REPLAY,
                    implementation="triton_ascend_transfer_to_npu_graph_replay_v2",
                    cache_policy="warm_l2",
                    # Graph timing uses a primer and a short calibration, not a timed warmup.
                    warmup_ms=0,
                    measurement_ms=measurement_ms,
                    n_retries=replay_count,
                    per_replay_ms=per_replay_ms,
                ),
                benchmark=replay_benchmark,
            )
        if not allow_fallback:
            raise RuntimeError(reason)
        fallback_reason = reason
        warnings.warn(
            f"{fallback_reason}; falling back to event timing",
            RuntimeWarning,
            stacklevel=2,
        )
    else:
        fallback_reason = None

    event_benchmarker = active.get_benchmarker()

    def event_benchmark(kernel_call, quantiles):
        return event_benchmarker(
            kernel_call,
            warmup=warmup_ms,
            rep=measurement_ms,
            quantiles=quantiles,
        )

    return ResolvedBenchmarker(
        protocol=BenchmarkProtocol(
            requested_mode=selected,
            resolved_mode=BenchmarkMode.EVENT,
            implementation="triton_do_bench",
            cache_policy="cold_l2",
            warmup_ms=warmup_ms,
            measurement_ms=measurement_ms,
            n_retries=1,
            per_replay_ms=None,
            fallback_reason=fallback_reason,
        ),
        benchmark=event_benchmark,
    )
