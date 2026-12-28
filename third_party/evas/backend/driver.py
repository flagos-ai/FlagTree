# Copyright 2025-     FlagOS Contributors
# SPDX-License-Identifier: MIT
"""Triton runtime registration, device selection and timing for EVAS.

Entry points and call order
--------------------------
EvasDriver registers EvasLauncher, EvasUtils and the ELF extension. Triton's lazy
driver selection calls is_active(); an explicit FLAGTREE_BACKEND environment
value overrides the installed package's selection. Selecting EVAS does not import
PyTorch or locate an SDK. With neither selection, activation probes torch.lpu.
Being selected permits offline compilation; it does not prove device readiness.

CompiledKernel._init_handles() constructs EvasLauncher, checks the exposed
resource contract and calls EvasUtils.load_binary(). That method returns ELF
bytes as both the initialization token and function payload. The non-None token
prevents repeated launcher construction and load-hook execution. Actual SDK
module loading is deferred to the first non-empty launch; EvasLauncher owns its
native handles, buffer preparation, synchronous execution and failure recovery.

Device and type contracts
-------------------------
get_current_device() reads already loaded torch-lpu state, otherwise returning
logical device zero for offline/CPU use. Explicit framework device APIs require
torch-lpu and propagate its failures. Device indices select LPU devices, not
individual dies. Dual-die placement/scheduling belongs to the compiled metadata
and launcher/buffer plans. get_current_stream() returns None: the launcher fences
producer work and completes execution on the SDK default stream.

The evaca/epoch100 target and compatibility capability identify the current compiler
contract; they do not probe hardware or enable a new architecture. Scalar and
opaque-pointer C++ types share the launcher's ABI. Tensor-map arguments pass
through unchanged; this hook supplies no native descriptor-launch mechanism.
Register/spill counts are unknown. Triton-managed dynamic shared allocation is
not exposed; EvoFC/SDK local-memory limits remain separately enforced.

Benchmarking
------------
get_benchmarker() returns do_bench, which measures completed synchronous calls
in milliseconds with a monotonic host clock and no NumPy dependency. One setup
call runs outside the timing budgets, even with zero warmup. Samples include
host preparation/staging and SDK execution, while gradient resets occur outside
each measured interval. Budgets can overrun by the last completed call.
Quantiles and min/max/mean/median/all summaries support autotuning; failures
propagate without synthetic timing results. No hardware cache flush is claimed.
The cache hooks allocate nothing and do not clear the SDK module cache, read-only
replicas or framework allocator. Arbitrary asynchronous benchmark callables must
establish their own completion fence.
"""

import math
import os
import statistics
import sys
from time import perf_counter_ns

from triton._flagtree_backend import FLAGTREE_BACKEND
from triton.backends.driver import DriverBase
from triton.backends.compiler import GPUTarget
from . import hardware
from .launcher import EvasLauncher, _current_device, _ty_to_cpp


def _timings(kernel_call, duration_ms, grad_to_none):
    """Yield milliseconds for completed calls, with at least one sample.

    The wall-clock budget includes loop/gradient-reset overhead; individual
    samples time only kernel_call(). A call is never interrupted at the deadline.
    """
    deadline = perf_counter_ns() + duration_ms * 1e6
    while True:
        for tensor in grad_to_none:
            tensor.grad = None
        start = perf_counter_ns()
        kernel_call()
        yield (perf_counter_ns() - start) / 1e6
        if perf_counter_ns() >= deadline:
            return


def _summarize(times, quantiles, return_mode):
    """Summarize non-empty samples; quantiles are returned in requested order.

    Interpolation sorts a copy. return_mode='all' retains measurement order.
    Validation belongs to do_bench; an empty quantile sequence returns [].
    """
    if quantiles is not None:
        ordered = sorted(times)
        result = []
        for quantile in quantiles:
            point = quantile * (len(ordered) - 1)
            lower = math.floor(point)
            upper = min(lower + 1, len(ordered) - 1)
            result.append(ordered[lower] + (ordered[upper] - ordered[lower]) * (point - lower))
        return result[0] if len(result) == 1 else result
    if return_mode == "all":
        return times
    return {"min": min, "max": max, "mean": statistics.mean, "median": statistics.median}[return_mode](times)


def do_bench(kernel_call, warmup=25, rep=100, grad_to_none=None, quantiles=None, return_mode="mean"):
    """Measure completed EVAS calls; benchmark options never reach the kernel.

    warmup/rep are milliseconds. Quantiles use linear interpolation and take
    priority over return_mode, matching triton.testing.do_bench. One quantile
    returns a scalar; several return a list. Without quantiles, return_mode is
    min/max/mean/median/all, defaulting to a scalar mean. Empty quantiles return
    an empty list. Finite warmup >= 0, finite rep > 0, a recognized return_mode
    and quantiles within [0, 1] are required before the first kernel call.

    kernel_call takes no arguments. One untimed setup call precedes optional
    warmup and at least one measured call. grad_to_none is snapshotted once and
    reset before every warmup/measured call, but not before the setup call.
    Kernel/gradient-reset errors propagate immediately. Calls must complete
    synchronously, as EvasLauncher does; arbitrary asynchronous framework
    operations require their own fence. This function performs no cache flush.
    """
    if not math.isfinite(warmup) or warmup < 0:
        raise ValueError("EVAS benchmark warmup must be finite and non-negative")
    if not math.isfinite(rep) or rep <= 0:
        raise ValueError("EVAS benchmark rep must be finite and positive")
    if return_mode not in ("min", "max", "mean", "median", "all"):
        raise ValueError(f"Unknown EVAS benchmark return_mode: {return_mode}")
    quantiles = None if quantiles is None else tuple(quantiles)
    if quantiles is not None and any(not 0 <= q <= 1 for q in quantiles):
        raise ValueError("Quantiles must be in the range [0, 1]")
    gradients = () if grad_to_none is None else tuple(grad_to_none)
    # Compile/load and first-use setup must finish before either timing budget.
    kernel_call()
    if warmup:
        for _ in _timings(kernel_call, warmup, gradients):
            pass
    return _summarize(list(_timings(kernel_call, rep, gradients)), quantiles, return_mode)


class EvasUtils:
    """Stateless adapter for Triton's initialization protocol, without SDK work."""

    @staticmethod
    def get_device_properties(device):
        """Expose runtime compatibility fields without querying the SDK.

        max_shared_mem=0 rejects Triton-managed dynamic shared allocation; it
        does not describe physical SRAM capacity. Unknown hardware fields are
        None instead of fabricated clock rates, bus widths or worker counts.
        """
        return {
            # No Triton-managed dynamic shared allocation is exposed. EvoFC
            # independently allocates and checks the device's local memories.
            "max_shared_mem": 0,
            "multiprocessor_count": None,
            "sm_clock_rate": None,
            "mem_clock_rate": None,
            "mem_bus_width": None,
        }

    @staticmethod
    def load_binary(name, kernel_obj, shared, device):
        """Return (module token, ELF, registers, spills, thread-limit guard).

        Both first fields retain the original ELF object; neither is a native
        handle. Metrics remain None and sys.maxsize bypasses a CUDA-style guard,
        without advertising that many physical workers. name/shared/device are
        Triton protocol arguments; SDK loading and validation happen elsewhere.
        """
        # Keep initialization idempotent without loading an SDK module here.
        # The final value disables CUDA thread-limit checks for the evaca target.
        return kernel_obj, kernel_obj, None, None, sys.maxsize


class EvasDriver(DriverBase):
    """Lazy runtime adapter; construction performs no hardware initialization.

    Device selection and timing live here. Compilation, physical die placement,
    allocations and SDK handle lifetime remain with their respective modules.
    """

    def __init__(self):
        self.utils = EvasUtils()
        self.launcher_cls = EvasLauncher
        self.binary_ext = "elf"

    @staticmethod
    def is_active():
        """Honor backend selection, otherwise require an available torch.lpu.

        An explicit EVAS selection supports offline frontend work; it is not an
        SDK/device readiness check. With no selection, a missing torch import
        makes the driver inactive. Other framework/runtime errors propagate.
        """
        selected = os.environ.get("FLAGTREE_BACKEND") or FLAGTREE_BACKEND
        if selected:
            return selected == "evas"
        try:
            import torch
        except ImportError:
            return False
        interface = getattr(torch, "lpu", None)
        return interface is not None and interface.is_available()

    def map_python_to_cpp_type(self, ty: str) -> str:
        """Use the same scalar/opaque-pointer ABI as the generated launcher."""
        try:
            return _ty_to_cpp(ty)
        except KeyError:
            raise ValueError(f"Unsupported EVAS argument type: {ty}") from None

    def get_device_capability(self):
        """Return the compatibility target identifier, without hardware probing."""
        target = self.get_current_target()
        return target.backend, target.arch

    def get_active_torch_device(self):
        """Return torch.device('lpu', current_index), requiring torch-lpu."""
        import torch

        return torch.device("lpu", self.get_device_interface().current_device())

    def get_benchmarker(self):
        """Return the synchronous host-clock benchmarker used by autotuning."""
        return do_bench

    def get_current_stream(self, device):
        """Return the default-stream sentinel; device is a Triton ABI argument."""
        # EvasLauncher fences producers and completes its SDK default-stream
        # work. A torch-lpu stream handle is not an SDK stream handle.
        return None

    def get_current_device(self):
        """Read loaded torch-lpu's current device, or zero without importing it."""
        return _current_device()

    def set_current_device(self, device):
        """Delegate LPU device selection/validation to torch-lpu, without a die switch."""
        self.get_device_interface().set_device(device)

    def get_current_target(self):
        """Select the current evaca/epoch100 compiler ABI, independent of device/die indices."""
        return GPUTarget("evaca", hardware.EPOCH100.name, 0)

    def assemble_tensormap_to_arg(self, tensormaps_info, args):
        """Preserve args unchanged; no native tensor-map launch ABI is added."""
        return args

    def get_device_interface(self):
        """Import torch and require its LPU interface; preserve import/init errors."""
        import torch

        interface = getattr(torch, "lpu", None)
        if interface is None:
            raise RuntimeError("EVAS device APIs require torch-lpu (torch.lpu)")
        return interface

    def get_empty_cache_for_benchmark(self):
        """Return None: no verified hardware cache-flush buffer is available."""
        # No verified EVAS cache-flush API: avoid a CUDA-sized scratch buffer.
        return None

    def clear_cache(self, cache):
        """Compatibility no-op; does not release modules, replicas or allocations."""
        pass
