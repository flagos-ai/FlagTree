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
"""Resolve event and graph-replay benchmark protocols.

Callers request an ``event`` or ``replay`` measurement and receive a callable
plus complete protocol metadata. Replay support is selected here by Triton
driver module name so backend driver implementations remain unchanged.
"""

from __future__ import annotations

import inspect
import os
import warnings
from dataclasses import dataclass
from enum import Enum
from typing import Any, Callable, Sequence

from triton.flagtune._dependencies import FlagTuneDependencyError
from triton.runtime.driver import driver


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


_REPLAY_IMPLEMENTATIONS = {
    "triton.backends.nvidia.driver": "triton_cuda_graph_replay_v1",
    "triton.backends.amd.driver": "triton_hip_graph_replay_v1",
    "triton.backends.metax.driver": "triton_metax_graph_replay_v1",
    "triton.backends.ppu.driver": "triton_ppu_graph_replay_v1",
    "triton.backends.mthreads.driver": "triton_musa_torchada_graph_replay_v3",
    # Caller-stream replay has different selection/timing semantics from v2,
    # which allocated a new side stream for every helper call. Namespace both
    # persistent best-config and per-config benchmark caches through this key.
    "triton.backends.hcu.driver": "triton_hcu_graph_calibrated_currentstream_adaptivewarmup_v5",
}
_OFFICIAL_TRITON_REPLAY_COUNT = 10


def _replay_implementation(active: Any) -> str | None:
    """Return the stable replay identity for a supported Triton driver."""
    return _REPLAY_IMPLEMENTATIONS.get(type(active).__module__)


def _supports_configurable_retries(benchmarker: Callable[..., Any]) -> bool:
    """Return whether a Triton graph helper accepts ``n_retries``."""
    try:
        return "n_retries" in inspect.signature(benchmarker).parameters
    except (TypeError, ValueError):
        return False


def _validate_request(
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


def resolve_benchmarker(
    mode: BenchmarkMode | str,
    *,
    warmup_ms: int,
    measurement_ms: int,
    n_retries: int = 10,
    allow_fallback: bool = True,
) -> ResolvedBenchmarker:
    """Resolve one Triton benchmarker without exposing device APIs.

    ``measurement_ms`` is a total timing budget.  Replay implementations
    receive ``measurement_ms / n_retries`` as their per-graph ``rep`` value so
    the graph helpers can retain their internal algorithms while the caller
    controls total timed work. HCU uses bounded caller-stream calibration.
    MUSA imports torchada on the first
    benchmark call to alias CUDA-style PyTorch APIs; resolving the benchmarker
    does not require torchada. Capture size and warmup follow the shared helper.
    """
    selected = _validate_request(mode, warmup_ms, measurement_ms, n_retries)
    active = driver.active
    if selected is BenchmarkMode.REPLAY:
        implementation = _replay_implementation(active)
        if implementation is not None:
            is_musa = type(active).__module__ == "triton.backends.mthreads.driver"
            is_hcu = type(active).__module__ == "triton.backends.hcu.driver"
            from triton.testing import do_bench_cudagraph

            configurable_retries = is_hcu or _supports_configurable_retries(do_bench_cudagraph)
            effective_retries = (n_retries if configurable_retries else _OFFICIAL_TRITON_REPLAY_COUNT)
            if not configurable_retries and n_retries != effective_retries:
                warnings.warn(
                    "official Triton's graph benchmark uses a fixed replay "
                    f"count of {effective_retries}; ignoring "
                    f"n_retries={n_retries}",
                    RuntimeWarning,
                    stacklevel=2,
                )
            per_replay_ms = float(measurement_ms) / effective_retries

            def replay_benchmark(kernel_call, quantiles):
                if is_hcu:
                    from triton.flagtune.runtime.graph_benchmark import do_bench_calibrated_graph

                    # HCU uses the caller stream for warmup and replay.
                    return do_bench_calibrated_graph(
                        kernel_call,
                        rep=per_replay_ms,
                        quantiles=quantiles,
                        n_retries=n_retries,
                        warmup_ms=warmup_ms,
                        device_interface=active.get_device_interface(),
                    )
                if is_musa:
                    import triton

                    device_interface = active.get_device_interface()
                    next_power_of_2 = triton.next_power_of_2
                    try:
                        # Importing torchada installs the CUDA-to-MUSA API aliases.
                        import torchada
                    except ImportError as exc:
                        raise FlagTuneDependencyError(
                            "FlagTune MUSA replay requires torchada and its MUSA dependencies; "
                            "install torchada with 'python -m pip install torchada' in the MUSA environment "
                            "and check the chained import error") from exc
                    finally:
                        # TorchADA's SGLang import chain may replace this constexpr helper.
                        triton.next_power_of_2 = next_power_of_2
                    get_backend = getattr(torchada, "get_backend", None)
                    if get_backend is None or get_backend() is not device_interface:
                        raise RuntimeError(
                            "FlagTune MUSA replay requires torchada.get_backend() to select the active torch.musa backend"
                        )

                kwargs = {
                    "rep": per_replay_ms,
                    "quantiles": quantiles,
                }
                if configurable_retries:
                    kwargs["n_retries"] = effective_retries
                return do_bench_cudagraph(kernel_call, **kwargs)

            return ResolvedBenchmarker(
                protocol=BenchmarkProtocol(
                    requested_mode=selected,
                    resolved_mode=BenchmarkMode.REPLAY,
                    implementation=implementation,
                    cache_policy="warm_l2",
                    # The shared helper has no configurable timed warmup.
                    warmup_ms=0 if is_musa else warmup_ms,
                    measurement_ms=measurement_ms,
                    n_retries=effective_retries,
                    per_replay_ms=per_replay_ms,
                ),
                benchmark=replay_benchmark,
            )
        reason = "active Triton backend does not provide a registered replay benchmarker"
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
