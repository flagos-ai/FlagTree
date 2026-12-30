# Copyright 2018-2020 Philippe Tillet
# Copyright 2020-2022 OpenAI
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

import functools


class DistributedRtContext:
    _init_count = 0

    def __init__(self, _comm_ptr=None, _mem_ptr=None):
        if _comm_ptr is not None and _mem_ptr is not None:
            type(self)._init_count += 1
        self._comm_ptr = _comm_ptr
        self._mem_ptr = _mem_ptr
        self._registered_buffer = None

    def release(self):
        """Retire the registration once, even when a compiled kernel still holds this context."""
        if self._comm_ptr is not None and self._mem_ptr is not None:
            type(self)._init_count -= 1
        self._comm_ptr = self._mem_ptr = self._registered_buffer = None

    def register_buffer(self, buffer) -> None:
        self._registered_buffer = buffer

    @property
    def registered_buffer(self):
        return getattr(self, "_registered_buffer", None)

    def device_handles(self):
        """Registration order used by TLE, independent of the legacy packed ABI."""
        # create_dist_tensor historically passes (DevMem, DevComm) positionally.
        return self._comm_ptr, self._mem_ptr

    def get_packed_data(self):
        return int(self._mem_ptr), int(self._comm_ptr)

    @property
    def comm_ptr(self) -> int | None:
        """Communication runtime pointer."""
        return self._comm_ptr

    def _get_needed_params(self):
        return {"device_comm_ptr": self._comm_ptr, "device_mem_ptr": self._mem_ptr}

    @property
    def mem_ptr(self) -> int | None:
        """Distributed memory runtime pointer."""
        return self._mem_ptr

    @property
    def is_lite_mode(self) -> bool:
        return self.lite_enabled()

    @classmethod
    def lite_enabled(cls) -> bool:
        if cls._init_count != 1:
            return False
        import os
        return os.getenv("FLAGTREE_LITE_DIST", "").strip().upper() in {
            "1",
            "ON",
            "TRUE",
        }

    def __getitem__(self, index=0):
        return self.device_handles()[index]

    def add_args_to_jitfunction(self, **kwargs):
        params = kwargs['params']  # list
        _kwargs = kwargs['kwargs']
        if (isinstance(params, list) and len(params) > 0):
            needed_params = self._get_needed_params()
            needed_params_size = len(needed_params)
            template_ele = params[0]
            KernelParam = type(template_ele)  # KernelParam type
            Parameter = type(template_ele._param)  # inspect.Parameter type

            dist_params = []
            for i, (name, val) in enumerate(needed_params.items()):
                _kwargs[name] = val
                param = Parameter(name, kind=template_ele._param.kind)
                dist_params.append(KernelParam(i, param, False, False))

            new_params = []
            for param in params:
                new_loc = param.num + needed_params_size
                #num: int, param: inspect.Parameter, do_not_specialize: bool, do_not_specialize_on_alignment: bool
                new_params.append(
                    KernelParam(new_loc, param._param, param.do_not_specialize, param.do_not_specialize_on_alignment))
            new_params = dist_params + new_params
            params[:] = new_params


@functools.lru_cache(maxsize=256)
def _parse_remote_buffer_bindings(encoded_bindings):
    if not isinstance(encoded_bindings, str):
        raise RuntimeError("the compiled kernel information is invalid or out of date. "
                           "Please clear the Triton/FlagTree kernel cache and recompile. "
                           "If the problem persists, report it as a compiler/runtime issue.")

    roles = {"s": "source", "d": "destination"}
    bindings = []
    for encoded in encoded_bindings.split(","):
        # llvm::interleaveComma separates entries with a comma and a space.
        encoded = encoded.strip()
        try:
            role_code, ordinal_text, handle_text = encoded.split(":", 2)
            ordinal = int(ordinal_text)
            handle = int(handle_text)
        except (TypeError, ValueError):
            raise RuntimeError("the compiled kernel information is invalid or out of date. "
                               "Please clear the Triton/FlagTree kernel cache and recompile. "
                               "If the problem persists, report it as a compiler/runtime issue.") from None
        role = roles.get(role_code)
        if role is None:
            raise RuntimeError("the compiled kernel information is invalid or out of date. "
                               "Please clear the Triton/FlagTree kernel cache and recompile. "
                               "If the problem persists, report it as a compiler/runtime issue.")
        if ordinal < 0:
            raise RuntimeError("the compiled kernel information is invalid or out of date. "
                               "Please clear the Triton/FlagTree kernel cache and recompile. "
                               "If the problem persists, report it as a compiler/runtime issue.")
        bindings.append((encoded, role, ordinal, handle))
    return tuple(bindings)


def _collect_distributed_contexts(values):
    return tuple({id(value): value for value in values if isinstance(value, DistributedRtContext)}.values())


def lite_cache_key(key, enabled=None):
    # The effective mode depends on the number of contexts as well as the
    # environment. Lite kernels take two extra arguments even for the same IR.
    if enabled is None:
        enabled = DistributedRtContext.lite_enabled()
    return key + "-flagtree-lite-v3" if enabled else key


def single_lite_context(values):
    contexts = _collect_distributed_contexts(values)
    if len(contexts) > 1:
        raise ValueError("lite mode requires a single FlagCX context")
    return contexts[0] if contexts else None


def lite_launch_args(values, constants=()):
    """Resolve the two leading arguments for an already compiled Lite kernel."""
    ctx = single_lite_context(values) or single_lite_context(constants)
    if ctx is None:
        raise ValueError("lite mode requires a registered FlagCX context")
    handles = ctx.device_handles()
    if not all(handles):
        raise ValueError("lite mode requires registered FlagCX memory and communicator handles")
    return handles


def _collect_runtime_items(bound_args, specialization):
    return tuple(
        (name, value) for (name, value), spec in zip(bound_args.items(), specialization) if spec[0] != "constexpr")


def _remote_buffer_metadata_error(kernel_name):
    return RuntimeError(f"Could not launch kernel {kernel_name!r}: its compiled information is "
                        "invalid or out of date. Please clear the Triton/FlagTree kernel cache "
                        "and recompile. If the problem persists, report it as a compiler/runtime "
                        "issue.")


def validate_remote_buffer_bindings(
    contexts,
    runtime_args,
    encoded_bindings,
    kernel_name: str,
    arg_names=None,
    *,
    lite=False,
) -> None:
    if not encoded_bindings:
        return

    contexts_by_handle = {int(ctx[0]): ctx for ctx in contexts if ctx[0]}
    if lite and len(contexts_by_handle) == 1:
        # A zero binding denotes the live memory argument of a Lite kernel.
        contexts_by_handle[0] = next(iter(contexts_by_handle.values()))
    try:
        parsed_bindings = _parse_remote_buffer_bindings(encoded_bindings)
    except RuntimeError:
        raise _remote_buffer_metadata_error(kernel_name) from None
    for encoded, role, ordinal, handle in parsed_bindings:
        if ordinal >= len(runtime_args):
            raise _remote_buffer_metadata_error(kernel_name)

        ctx = contexts_by_handle.get(handle)
        if ctx is None:
            raise RuntimeError(f"kernel {kernel_name!r} did not receive the remote transfer context "
                               f"with mem handle 0x{handle:x}. Pass the same ctx returned by "
                               "ctx = tle.create_dist_tensor(buffer) to this launch")
        registered = ctx.registered_buffer
        if registered is None:
            raise RuntimeError(f"kernel {kernel_name!r} remote transfer context has no registered buffer. "
                               "Create it with ctx = tle.create_dist_tensor(buffer) instead of "
                               "constructing DistributedRtContext directly")

        value = runtime_args[ordinal]
        data_ptr = getattr(value, "data_ptr", None)
        if not isinstance(value, int) and not callable(data_ptr):
            raise TypeError(f"kernel {kernel_name!r} local {role} buffer must be a tensor "
                            "with data_ptr() or an integer device pointer. Pass the same buffer "
                            "used in ctx = tle.create_dist_tensor(buffer)")
        actual = value if isinstance(value, int) else data_ptr()
        expected = registered.data_ptr()
        if actual == expected:
            continue

        name = (arg_names[ordinal]
                if arg_names is not None and ordinal < len(arg_names) else f"runtime ordinal {ordinal}")
        raise ValueError(f"kernel {kernel_name!r} local {role} buffer argument "
                         f"{name!r} does not match its context buffer: expected "
                         f"0x{expected:x}, got 0x{actual:x}. Use ctx = "
                         "tle.create_dist_tensor(buffer) and launch with that same buffer/ctx "
                         "pair; a ctx created for a different buffer cannot be used")


def validate_remote_launch_bindings(kernel, bound_args, specialization):
    """Validate remote buffer bindings for one kernel launch."""
    encoded_bindings = getattr(kernel.metadata, "tle_remote_buffer_bindings", None)
    if encoded_bindings is None:
        # Older compiled kernels used the node-specific metadata key.
        encoded_bindings = getattr(kernel.metadata, "tle_node_buffer_bindings", "")
    if not encoded_bindings:
        return

    contexts = _collect_distributed_contexts(bound_args.values())
    runtime_items = _collect_runtime_items(bound_args, specialization)
    validate_remote_buffer_bindings(
        contexts,
        tuple(value for _, value in runtime_items),
        encoded_bindings,
        kernel.name,
        tuple(name for name, _ in runtime_items),
        lite=getattr(kernel.metadata, "flagcx_implicit_args", False),
    )


class FlagCXLaunch:
    """Resolve user arguments before the backend expands descriptors or adds hidden slots."""

    def __init__(self, src, metadata):
        self.lite = getattr(metadata, "flagcx_implicit_args", False)
        self.bindings = getattr(metadata, "tle_remote_buffer_bindings", None)
        if self.bindings is None:
            self.bindings = getattr(metadata, "tle_node_buffer_bindings", "")
        if not self:
            return
        self.constants = _collect_distributed_contexts(getattr(src, "constants", {}).values())
        self.runtime = [(i, name) for i, (name, ty) in enumerate(src.signature.items()) if ty != "constexpr"]
        self.name = getattr(src, "name", getattr(metadata, "name", "<compiled>"))

    def __bool__(self):
        return bool(self.lite or self.bindings)

    def prepare(self, args, prefix):
        values = args[prefix:]
        if self.bindings:
            contexts = _collect_distributed_contexts(values) or self.constants
            runtime = tuple(values[i] for i, _ in self.runtime if i < len(values))
            validate_remote_buffer_bindings(contexts, runtime, self.bindings, self.name,
                                            tuple(name for _, name in self.runtime), lite=self.lite)
        if self.lite:
            return (*args[:prefix], *lite_launch_args(values, self.constants), *values)
        return args
