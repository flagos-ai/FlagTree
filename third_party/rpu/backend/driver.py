import os

from triton.backends.compiler import GPUTarget
from triton.backends.driver import DriverBase


def _env_flag(name: str) -> bool:
    return os.getenv(name, "").upper() in {"1", "ON", "TRUE", "YES", "Y"}


RPU_NATIVE_TLE_ENABLED = os.getenv("TRITON_RPU_NATIVE_TLE") == "1"


class RPUFunction(str):
    """The kernel name exposed to hooks, with its REF for the JIT launcher."""

    def __new__(cls, name, binary):
        function = super().__new__(cls, name)
        function.binary = binary
        return function


class RPUUtils:

    def get_device_properties(self, device):
        return {
            "max_shared_mem": int(os.getenv("RPU_LOCAL_SPM_BYTES", "0")),
            "rpu_core_count": int(os.getenv("RPU_CORE_COUNT", "1")),
            "rpu_vlm_bytes": int(os.getenv("RPU_VLM_BYTES", "0")),
            "rpu_local_spm_bytes": int(os.getenv("RPU_LOCAL_SPM_BYTES", "0")),
        }

    def load_binary(self, name, kernel, shared, device):
        return kernel, RPUFunction(name, kernel), 0, 0, 1


class RPULauncher:

    def __init__(self, src, metadata):
        self.src = src
        self.metadata = metadata

    def __call__(self, grid_x, grid_y, grid_z, stream, function, _packed_metadata, launch_metadata, launch_enter_hook,
                 launch_exit_hook, *values):
        native = getattr(self.metadata, "rpu_native_tle", None)
        if native is None:
            raise NotImplementedError("Use triton.backends.rpu.aot.RPUAOTKernel for AOT launch")
        if not isinstance(function, RPUFunction) or function != self.metadata.name:
            raise RuntimeError("RPU JIT function does not match the compiled kernel")
        if stream != 0:
            raise ValueError("native RPU JIT requires the default synchronous stream")
        signature = tuple(self.src.signature.values())
        if len(signature) != len(values):
            raise ValueError("unexpected RPU JIT argument count")
        args = [value for kind, value in zip(signature, values) if kind != "constexpr"]
        from .native_tle_runtime import launch_ref

        if launch_enter_hook is not None:
            launch_enter_hook(launch_metadata)
        launch_ref(function.binary, str(function), native, args, (grid_x, grid_y, grid_z))
        if launch_exit_hook is not None:
            launch_exit_hook(launch_metadata)


class RPUDriver(DriverBase):
    launcher_cls = RPULauncher

    @staticmethod
    def is_active():
        return _env_flag("TRITON_RPU_ACTIVE")

    def __init__(self):
        self.utils = RPUUtils()

    def get_current_target(self):
        arch = os.getenv("RPU_ARCH", "rpu-v1")
        lanes = int(os.getenv("RPU_LOGICAL_LANES", "1"))
        return GPUTarget("rpu", arch, lanes)

    def get_current_device(self):
        return int(os.getenv("RPU_DEVICE", "0"))

    def get_current_stream(self, idx=None):
        return int(os.getenv("RPU_STREAM", "0"))

    def set_current_device(self, device):
        os.environ["RPU_DEVICE"] = str(device)

    # ---- v3.6 DriverBase abstract methods ----

    def map_python_to_cpp_type(self, ty: str) -> str:
        mapping = {
            "i1": "bool",
            "i8": "int8_t",
            "i16": "int16_t",
            "i32": "int32_t",
            "i64": "int64_t",
            "u8": "uint8_t",
            "u16": "uint16_t",
            "u32": "uint32_t",
            "u64": "uint64_t",
            "fp16": "_Float16",
            "bf16": "uint16_t",
            "fp32": "float",
            "fp64": "double",
        }
        if ty.startswith("*"):
            base = mapping.get(ty[1:])
            if base is None:
                raise NotImplementedError(f"RPU driver: unknown pointer base type {ty[1:]!r}")
            return f"{base}*"
        if ty in mapping:
            return mapping[ty]
        raise NotImplementedError(f"RPU driver: unknown type {ty!r}")

    def get_active_torch_device(self):
        import torch

        if RPU_NATIVE_TLE_ENABLED:
            import rpu_backend  # noqa: F401  # Registers the native PrivateUse1 device.

            return torch.device("rpu", self.get_current_device())
        return torch.device("cpu")

    def get_benchmarker(self):

        def _rpu_benchmark_unsupported(kernel_call, *, quantiles, **_kwargs):
            raise NotImplementedError("RPU benchmarking is not supported in this port; the launcher "
                                      "raises by design (see RPULauncher.__call__)")

        return _rpu_benchmark_unsupported
