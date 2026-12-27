# Copyright (c) Huawei Technologies Co., Ltd. 2025. All rights reserved.
#
# Permission is hereby granted, free of charge, to any person obtaining a copy
# of this software and associated documentation files (the "Software"), to deal
# in the Software without restriction, including without limitation the rights
# to use, copy, modify, merge, publish, distribute, sublicense, and/or sell
# copies of the Software, and to permit persons to whom the Software is
# furnished to do so, subject to the following conditions:
#
# The above copyright notice and this permission notice shall be included in
# all copies or substantial portions of the Software.
#
# THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR
# IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY,
# FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT. IN NO EVENT SHALL THE
# AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER
# LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING FROM,
# OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS IN
# THE SOFTWARE.

import os
import sys
from typing import Callable, Dict


class BackendStrategyRegistry:

    def __init__(self):
        self.strategies: Dict[str:Dict[str, Callable]] = {}

    def register(self, category: str, method: str):

        def decorator(func: Callable):
            if category not in self.strategies:
                self.strategies[category] = {}
            if method in self.strategies[category]:
                raise ValueError(f"Strategy {method} already registered")
            self.strategies[category][method] = func
            return func

        return decorator

    def execute_func(self, category, method, *args, **kwargs):
        if category not in self.strategies:
            raise ValueError(f"Strategy {category} not registered")
        if method not in self.strategies[category]:
            raise ValueError(f"Strategy {method} not registered")
        return self.strategies[category][method](*args, **kwargs)

    def list_categories(self):
        return list(self.strategies.keys())

    def list_methods(self, category):
        if category not in self.strategies:
            raise ValueError(f"Strategy {category} not registered")
        return list(self.strategies[category].keys())


class _LazyBackendStrategyRegister:

    def __init__(self):
        self._instance = None

    def _get_instance(self):
        if self._instance is None:
            self._instance = BackendStrategyRegistry()
        return self._instance

    def register(self, *args, **kwargs):
        return self._get_instance().register(*args, **kwargs)

    def execute_func(self, *args, **kwargs):
        return self._get_instance().execute_func(*args, **kwargs)


backend_strategy_registry = _LazyBackendStrategyRegister()


def get_flagos_device_module():
    """Return the device module after an Ascend Torch-FL build claims PrivateUse1."""
    torch = sys.modules.get("torch")
    torch_fl = sys.modules.get("torch_fl")
    if torch is None or torch_fl is None:
        return None
    device_module = getattr(torch, "flagos", None)
    if device_module is None or device_module is not getattr(torch_fl, "flagos", None):
        return None
    get_backend_name = getattr(torch._C, "_get_privateuse1_backend_name", None)
    build_accelerator = getattr(torch_fl, "_build_accelerator", None)
    if get_backend_name is None or get_backend_name() != "flagos":
        return None
    if build_accelerator is None or build_accelerator() != "ascend":
        return None
    return device_module


@backend_strategy_registry.register("mindspore", "version_hash")
def version_hash():
    import mindspore
    return [str(mindspore.version)]


@backend_strategy_registry.register("torch_npu", "version_hash")
def version_hash():
    import torch
    import torch_npu
    return [torch.version.git_version, torch_npu.version.git_version]


@backend_strategy_registry.register("mindspore", "cxx_abi")
def get_mindspore_cxx_abi():
    return 0


@backend_strategy_registry.register("flagos", "cxx_abi")
@backend_strategy_registry.register("torch_npu", "cxx_abi")
def get_torch_cxx_abi():
    import torch
    return 1 if torch._C._GLIBCXX_USE_CXX11_ABI else 0


@backend_strategy_registry.register("mindspore", "type_convert")
def type_convert():
    import mindspore
    import numpy as np
    MINDSPORE_TO_NUMPY_DTYPE = {
        mindspore.float32: np.float32,
        mindspore.float64: np.float64,
        mindspore.float16: np.float16,
        mindspore.int8: np.int8,
        mindspore.uint8: np.uint8,
        mindspore.int16: np.int16,
        mindspore.int32: np.int32,
        mindspore.int64: np.int64,
        mindspore.bool: np.bool_,
        mindspore.complex64: np.complex64,
        mindspore.complex128: np.complex128,
    }
    return MINDSPORE_TO_NUMPY_DTYPE


@backend_strategy_registry.register("flagos", "type_convert")
@backend_strategy_registry.register("torch_npu", "type_convert")
def type_convert():
    import torch
    import numpy as np
    TORCH_TO_NUMPY_DTYPE = {
        torch.float32: np.float32,
        torch.float64: np.float64,
        torch.float16: np.float16,
        torch.int8: np.int8,
        torch.uint8: np.uint8,
        torch.int16: np.int16,
        torch.int32: np.int32,
        torch.int64: np.int64,
        torch.bool: np.bool_,
        torch.complex64: np.complex64,
        torch.complex128: np.complex128,
    }
    return TORCH_TO_NUMPY_DTYPE


@backend_strategy_registry.register("mindspore", "get_device_interface")
def get_device_interface():
    import mindspore
    return mindspore


@backend_strategy_registry.register("torch_npu", "get_device_interface")
def get_device_interface():
    import torch
    return torch.npu


@backend_strategy_registry.register("mindspore", "get_empty_tensor")
def get_empty_tensor(size):
    import mindspore
    return mindspore.mint.empty(size, dtype=mindspore.int32)


@backend_strategy_registry.register("torch_npu", "get_empty_tensor")
def get_empty_tensor(size):
    import torch
    return torch.empty(size, dtype=torch.int32, device='npu')


@backend_strategy_registry.register("mindspore", "get_tensor_params_shape")
def get_tensor_params_shape(*args):
    import mindspore
    tensor_params = [arg for arg in args if isinstance(arg, mindspore.Tensor)]
    tensor_params_shape = []
    for t in tensor_params:
        tensor_params_shape.append([s for s in t.shape])
    return tensor_params_shape


@backend_strategy_registry.register("flagos", "get_tensor_params_shape")
@backend_strategy_registry.register("torch_npu", "get_tensor_params_shape")
def get_tensor_params_shape(*args):
    import torch
    tensor_params = [arg for arg in args if isinstance(arg, torch.Tensor)]
    tensor_params_shape = []
    for t in tensor_params:
        tensor_params_shape.append([s for s in t.shape])
    return tensor_params_shape


@backend_strategy_registry.register("mindspore", "get_cc_cmd")
def get_cc_cmd(build_pch):
    import mindspore
    mindspore_path = os.path.dirname(os.path.realpath(mindspore.__file__))
    cc_cmd = [
        f"-I{mindspore_path}",
        f"-I{os.path.join(mindspore_path, 'include/')}",
        f"-I{os.path.join(mindspore_path, 'include/third_party')}",
        f"-I{os.path.join(mindspore_path, 'include/third_party/robin_hood_hashing')}",
        f"-I{os.path.join(mindspore_path, 'include/mindspore/core')}",
        f"-I{os.path.join(mindspore_path, 'include/mindspore/core/include')}",
        f"-I{os.path.join(mindspore_path, 'include/mindspore/core/mindrt/include')}",
        f"-I{os.path.join(mindspore_path, 'include/mindspore/ccsrc')}",
        f"-I{os.path.join(mindspore_path, 'include/mindspore/ccsrc/include')}",
        f"-I{os.path.join(mindspore_path, 'include/mindspore/ops')}",
        f"-I{os.path.join(mindspore_path, 'include/mindspore/ops/include')}",
        f"-D_GLIBCXX_USE_CXX11_ABI={get_mindspore_cxx_abi()}",
        "-DENABLE_FAST_HASH_TABLE=1",
    ]
    if not build_pch:
        cc_cmd += [
            f"-L{os.path.join(mindspore_path, 'lib')}",
            f"-lmindspore_pynative_utils",
        ]
    return cc_cmd


@backend_strategy_registry.register("torch_npu", "get_cc_cmd")
def get_cc_cmd(build_pch):
    import torch
    import torch_npu
    torch_path = os.path.dirname(os.path.realpath(torch.__file__))
    torch_npu_path = os.path.dirname(os.path.realpath(torch_npu.__file__))
    cc_cmd = [
        f"-I{os.path.join(torch_path, 'include')}",
        f"-I{os.path.join(torch_npu_path, 'include')}",
        f"-D_GLIBCXX_USE_CXX11_ABI={get_torch_cxx_abi()}",
    ]
    if not build_pch:
        cc_cmd += [
            f"-L{os.path.join(torch_npu_path, 'lib')}",
            f"-ltorch_npu",
            "-ldl",
        ]
    return cc_cmd


@backend_strategy_registry.register("mindspore", "get_current_device")
def get_current_device():
    import mindspore
    return mindspore.get_current_device().device_id


@backend_strategy_registry.register("torch_npu", "get_current_device")
def get_current_device():
    import torch
    import torch_npu
    return torch.npu.current_device()


@backend_strategy_registry.register("mindspore", "set_current_device")
def set_current_device(device_id):
    import mindspore
    return mindspore.set_device("Ascend", device_id)


@backend_strategy_registry.register("torch_npu", "set_current_device")
def set_current_device(device_id):
    import torch
    import torch_npu
    return torch.npu.set_device(device_id)


@backend_strategy_registry.register("mindspore", "get_current_stream")
def get_current_stream(device):
    import mindspore
    try:
        return mindspore.current_stream().stream_ptr()
    except Exception:
        return mindspore.current_stream().id


@backend_strategy_registry.register("torch_npu", "get_current_stream")
def get_current_stream(device):
    import torch
    import torch_npu
    from triton.backends.ascend.utils import is_taskqueue_enabled
    if device is None:
        device = torch.npu.current_device()
    if is_taskqueue_enabled() and hasattr(torch_npu._C, "_npu_getCurrentRawStreamNoWait"):
        from torch_npu._C import _npu_getCurrentRawStreamNoWait
        return _npu_getCurrentRawStreamNoWait(device)
    else:
        from torch_npu._C import _npu_getCurrentRawStream
        return _npu_getCurrentRawStream(device)


@backend_strategy_registry.register("mindspore", "header_file")
def header_file(enable_taskqueue):
    return f'''#include "include/utils/device_manager_conf.h"
#include "include/runtime/hardware_abstract/device_context/device_context_manager.h"
#include "include/mindspore/ops/kernel/ascend/aclnn/pyboost_impl/aclnn_utils.h"
{'#include "include/pynative/utils/runtime/op_executor.h"' if {enable_taskqueue} else ''}
{'#include "include/runtime/pipeline/pipeline.h"' if {enable_taskqueue} else ''}'''


@backend_strategy_registry.register("torch_npu", "header_file")
def header_file(enable_taskqueue):
    op_command_include = '#include <torch_npu/csrc/framework/OpCommand.h>\n' if enable_taskqueue else ''
    return f'''#include <cstdlib>
#include <cstring>
#include <dlfcn.h>
#include <exception>
#include <limits>
#include <memory>
#include <stdexcept>
#include <utility>
#include <ATen/ATen.h>
#include <torch_npu/csrc/core/npu/NPUCachingAllocator.h>
#include <torch_npu/csrc/core/npu/NPUWorkspaceAllocator.h>
{op_command_include}namespace triton_npu_detail {{

static inline bool is_uncached_memory_mode() {{
  const char *env_val = std::getenv("PYTORCH_NO_NPU_MEMORY_CACHING");
  return env_val != nullptr && std::strcmp(env_val, "1") == 0;
}}

static inline bool is_stream_capturing(rtStream_t stream) noexcept {{
  if (stream == nullptr) {{
    return false;
  }}
  using CaptureInfoFn = aclError (*)(aclrtStream, int *, void **);
  static CaptureInfoFn capture_info_fn =
      reinterpret_cast<CaptureInfoFn>(dlsym(RTLD_DEFAULT, "aclmdlRICaptureGetInfo"));
  if (capture_info_fn == nullptr) {{
    return false;
  }}
  int status = 0;
  void *model_ri = nullptr;
  aclError err = capture_info_fn(static_cast<aclrtStream>(stream), &status, &model_ri);
  return err == ACL_SUCCESS && status != 0;
}}

struct WorkspaceAllocation {{
  void *ptr = nullptr;
  rtStream_t stream = nullptr;
  bool from_caching_allocator = false;
  bool capturing = false;
  bool needs_stream_sync = false;

  WorkspaceAllocation() = default;
  WorkspaceAllocation(const WorkspaceAllocation &) = delete;
  WorkspaceAllocation &operator=(const WorkspaceAllocation &) = delete;

  WorkspaceAllocation(WorkspaceAllocation &&other) noexcept
      : ptr(std::exchange(other.ptr, nullptr)),
        stream(std::exchange(other.stream, nullptr)),
        from_caching_allocator(std::exchange(other.from_caching_allocator, false)),
        capturing(std::exchange(other.capturing, false)),
        needs_stream_sync(std::exchange(other.needs_stream_sync, false)) {{}}

  WorkspaceAllocation &operator=(WorkspaceAllocation &&other) noexcept {{
    if (this != &other) {{
      reset();
      ptr = std::exchange(other.ptr, nullptr);
      stream = std::exchange(other.stream, nullptr);
      from_caching_allocator = std::exchange(other.from_caching_allocator, false);
      capturing = std::exchange(other.capturing, false);
      needs_stream_sync = std::exchange(other.needs_stream_sync, false);
    }}
    return *this;
  }}

  ~WorkspaceAllocation() {{ reset(); }}

  void reset() noexcept {{
    void *p = std::exchange(ptr, nullptr);
    rtStream_t s = std::exchange(stream, nullptr);
    bool cached = std::exchange(from_caching_allocator, false);
    bool sync_before_free = std::exchange(needs_stream_sync, false);
    capturing = false;
    if (p == nullptr) {{
      return;
    }}
    if (cached) {{
      c10_npu::NPUCachingAllocator::raw_delete(p);
    }} else {{
      // Uncached / fallback ACL allocation: wait only for the launch stream
      // via pure CANN runtime (never call npuSynchronizeDevice / MakeSureQueueEmpty,
      // which would self-deadlock when invoked from the TaskQueue consumer thread).
      if (sync_before_free) {{
        (void)rtStreamSynchronize(s);
      }}
      (void)aclrtFree(p);
    }}
  }}

  static WorkspaceAllocation allocate_raw_acl(uint64_t size, rtStream_t stream) {{
    WorkspaceAllocation alloc;
    if (size == 0) {{
      return alloc;
    }}
    // Match NPUCachingAllocator's 32-byte tail padding for 910B/910C MTE safety.
    constexpr uint64_t kTailPadBytes = 32;
    if (size > static_cast<uint64_t>(std::numeric_limits<size_t>::max()) - kTailPadBytes) {{
      throw std::overflow_error("workspace size overflows size_t");
    }}
    void *p = nullptr;
    aclError err = aclrtMalloc(&p, static_cast<size_t>(size + kTailPadBytes), ACL_MEM_MALLOC_HUGE_FIRST);
    if (err != ACL_SUCCESS || p == nullptr) {{
      throw std::runtime_error("aclrtMalloc failed for workspace allocation");
    }}
    alloc.ptr = p;
    alloc.stream = stream;
    alloc.from_caching_allocator = false;
    alloc.capturing = false;
    alloc.needs_stream_sync = false;
    return alloc;
  }}

  static WorkspaceAllocation allocate(uint64_t size, rtStream_t stream) {{
    WorkspaceAllocation alloc;
    if (size == 0) {{
      return alloc;
    }}
    if (size > static_cast<uint64_t>(std::numeric_limits<size_t>::max())) {{
      throw std::overflow_error("workspace size overflows size_t");
    }}
    const bool stream_capturing = is_stream_capturing(stream);
    auto *allocator = c10_npu::NPUCachingAllocator::get();
    if ((!is_uncached_memory_mode() || stream_capturing) && stream != nullptr && allocator != nullptr &&
        allocator->initialized()) {{
      alloc.ptr = c10_npu::NPUCachingAllocator::raw_alloc_with_stream(
          static_cast<size_t>(size), static_cast<aclrtStream>(stream));
      alloc.stream = stream;
      alloc.from_caching_allocator = (alloc.ptr != nullptr);
      alloc.capturing = stream_capturing;
      alloc.needs_stream_sync = false;
      return alloc;
    }}
    return allocate_raw_acl(size, stream);
  }}
}};

}}  // namespace triton_npu_detail'''


@backend_strategy_registry.register("mindspore", "allocate_memory")
def allocate_memory(size, stream):
    return f'''auto work_ptr = std::make_shared<mindspore::kernel::pyboost::MemBlock>(device_context, {size}, reinterpret_cast<uint64_t>({stream}));
    workspace_addr_ptr = work_ptr->ptr_;'''


@backend_strategy_registry.register("torch_npu", "allocate_memory")
def allocate_memory(size, stream):
    return f'''std::shared_ptr<triton_npu_detail::WorkspaceAllocation> workspace_owner;
  try {{
    workspace_owner = std::make_shared<triton_npu_detail::WorkspaceAllocation>(
        triton_npu_detail::WorkspaceAllocation::allocate({size}, {stream}));
  }} catch (const std::exception &error) {{
    PyErr_SetString(PyExc_RuntimeError, error.what());
    return;
  }}
  workspace_addr_ptr = workspace_owner->ptr;
  if ({size} > 0 && workspace_addr_ptr == nullptr) {{
    PyErr_SetString(PyExc_RuntimeError, "workspace allocation failed");
    return;
  }}'''


@backend_strategy_registry.register("torch_npu", "enter_launch_workspace")
def enter_launch_workspace(size, stream):
    return f'''triton_npu_detail::WorkspaceAllocation workspace_exec;
    if (workspace_owner && !workspace_owner->capturing) {{
      workspace_exec = std::move(*workspace_owner);
      if ({size} > 0 && workspace_exec.ptr == nullptr) {{
        // Consumer-thread retry fallback: use raw ACL directly so we never
        // re-enter NPUCachingAllocator GC/OOM -> MakeSureQueueEmpty deadlock.
        try {{
          workspace_exec = triton_npu_detail::WorkspaceAllocation::allocate_raw_acl({size}, {stream});
        }} catch (const std::exception &) {{
          return 1;
        }}
      }}
      if ({size} > 0 && workspace_exec.ptr == nullptr) {{
        return 1;
      }}
      workspace_exec_addr_ptr = workspace_exec.ptr;
    }} else if (workspace_owner) {{
      workspace_exec_addr_ptr = workspace_owner->ptr;
    }}'''


@backend_strategy_registry.register("flagos", "enter_launch_workspace")
@backend_strategy_registry.register("mindspore", "enter_launch_workspace")
def enter_launch_workspace(size, stream):
    return ""


@backend_strategy_registry.register("torch_npu", "mark_workspace_launched")
def mark_workspace_launched(enable_taskqueue, has_workspace=True, has_sync_lock=False):
    stmts = []
    if has_workspace:
        if enable_taskqueue:
            stmts.append(
                "if (ret == RT_ERROR_NONE && workspace_exec.ptr != nullptr) { workspace_exec.needs_stream_sync = true; }"
            )
        else:
            stmts.append(
                "if (ret == RT_ERROR_NONE && workspace_owner && workspace_owner->ptr != nullptr) { workspace_owner->needs_stream_sync = true; }"
            )
    if has_sync_lock:
        if enable_taskqueue:
            stmts.append(
                "if (ret == RT_ERROR_NONE && sync_lock_exec.ptr != nullptr) { sync_lock_exec.needs_stream_sync = true; }"
            )
        else:
            stmts.append(
                "if (ret == RT_ERROR_NONE && sync_lock_owner && sync_lock_owner->ptr != nullptr) { sync_lock_owner->needs_stream_sync = true; }"
            )
    return "\n    ".join(stmts)


@backend_strategy_registry.register("flagos", "mark_workspace_launched")
@backend_strategy_registry.register("mindspore", "mark_workspace_launched")
def mark_workspace_launched(enable_taskqueue, has_workspace=True, has_sync_lock=False):
    return ""


@backend_strategy_registry.register("torch_npu", "sync_stream_after_launch")
def sync_stream_after_launch(stream, has_workspace=False, has_sync_lock=False):
    clears = []
    if has_workspace:
        clears.append("\n      if (workspace_owner) { workspace_owner->needs_stream_sync = false; }")
    if has_sync_lock:
        clears.append("\n      if (sync_lock_owner) { sync_lock_owner->needs_stream_sync = false; }")
    clear_sync = "".join(clears)
    return f'''if (!triton_npu_detail::is_stream_capturing({stream})) {{
      ret = rtStreamSynchronize({stream});{clear_sync}
    }}'''


@backend_strategy_registry.register("flagos", "sync_stream_after_launch")
@backend_strategy_registry.register("mindspore", "sync_stream_after_launch")
def sync_stream_after_launch(stream, has_workspace=False, has_sync_lock=False):
    return f"ret = rtStreamSynchronize({stream});"


@backend_strategy_registry.register("torch_npu", "allocate_sync_block_lock_host")
def allocate_sync_block_lock_host(size, stream):
    return f'''std::shared_ptr<triton_npu_detail::WorkspaceAllocation> sync_lock_owner;
  try {{
    sync_lock_owner = std::make_shared<triton_npu_detail::WorkspaceAllocation>(
        triton_npu_detail::WorkspaceAllocation::allocate({size}, {stream}));
  }} catch (const std::exception &error) {{
    PyErr_SetString(PyExc_RuntimeError, error.what());
    return;
  }}
  if ({size} > 0 && sync_lock_owner->ptr == nullptr) {{
    PyErr_SetString(PyExc_RuntimeError, "syncBlockLock allocation failed");
    return;
  }}'''


@backend_strategy_registry.register("flagos", "allocate_sync_block_lock_host")
@backend_strategy_registry.register("mindspore", "allocate_sync_block_lock_host")
def allocate_sync_block_lock_host(size, stream):
    return ""


@backend_strategy_registry.register("mindspore", "allocate_sync_block_lock")
def allocate_sync_block_lock(size, stream, enable_taskqueue=False):
    return f'''auto sync_ptr = std::make_shared<mindspore::kernel::pyboost::MemBlock>(device_context, {size}, reinterpret_cast<uint64_t>({stream}));
    syncBlockLock_ptr = work_ptr->ptr_;'''


@backend_strategy_registry.register("torch_npu", "allocate_sync_block_lock")
def allocate_sync_block_lock(size, stream, enable_taskqueue=False):
    if not enable_taskqueue:
        return "syncBlockLock_ptr = sync_lock_owner ? sync_lock_owner->ptr : nullptr;"
    return f'''triton_npu_detail::WorkspaceAllocation sync_lock_exec;
    if (sync_lock_owner && !sync_lock_owner->capturing) {{
      sync_lock_exec = std::move(*sync_lock_owner);
      if ({size} > 0 && sync_lock_exec.ptr == nullptr) {{
        try {{
          sync_lock_exec = triton_npu_detail::WorkspaceAllocation::allocate_raw_acl({size}, {stream});
        }} catch (const std::exception &) {{
          return 1;
        }}
      }}
      syncBlockLock_ptr = sync_lock_exec.ptr;
    }} else if (sync_lock_owner) {{
      syncBlockLock_ptr = sync_lock_owner->ptr;
    }}'''


@backend_strategy_registry.register("mindspore", "pre_launch")
def pre_launch(first_call):
    if first_call:
        return '''static auto device_context = mindspore::device::DeviceContextManager::GetInstance().GetOrCreateDeviceContext({mindspore::device::DeviceType::kAscend, mindspore::DeviceManagerConf::GetInstance()->device_id()});
        device_context->device_res_manager_->BindDeviceToCurrentThread(false);'''
    else:
        return '''device_context->device_res_manager_->BindDeviceToCurrentThread(false);'''


@backend_strategy_registry.register("flagos", "pre_launch")
@backend_strategy_registry.register("torch_npu", "pre_launch")
def pre_launch(first_call):
    return ""


@backend_strategy_registry.register("mindspore", "async_launch")
def async_launch(func):
    return f'''mindspore::runtime::OpExecutor::DispatchLaunchTask({func});'''


@backend_strategy_registry.register("torch_npu", "async_launch")
def async_launch(func):
    return f'''at_npu::native::OpCommand cmd;
    cmd.Name(name.c_str()).SetCustomHandler({func}).Run();'''


def _flagos_device():
    device_module = get_flagos_device_module()
    if device_module is None:
        raise RuntimeError("The flagos Ascend policy requires a registered Ascend Torch-FL device")
    return device_module


@backend_strategy_registry.register("flagos", "version_hash")
def get_flagos_version_hash():
    from importlib.metadata import PackageNotFoundError, version

    import torch

    try:
        torch_fl_version = version("torch-fl")
    except PackageNotFoundError:
        torch_fl_version = "unknown"
    return [torch.version.git_version, "flagos", torch_fl_version]


@backend_strategy_registry.register("flagos", "get_device_interface")
def get_flagos_device_interface():
    return _flagos_device()


@backend_strategy_registry.register("flagos", "get_empty_tensor")
def get_flagos_empty_tensor(size):
    import torch

    return torch.empty(size, dtype=torch.int32, device="flagos")


@backend_strategy_registry.register("flagos", "get_cc_cmd")
def get_flagos_cc_cmd(build_pch):
    import torch

    torch_path = os.path.dirname(os.path.realpath(torch.__file__))
    flags = [
        f"-I{os.path.join(torch_path, 'include')}",
        f"-I{os.path.join(torch_path, 'include', 'torch', 'csrc', 'api', 'include')}",
        f"-D_GLIBCXX_USE_CXX11_ABI={get_torch_cxx_abi()}",
    ]
    if not build_pch:
        lib_dir = os.path.join(torch_path, "lib")
        flags.extend([f"-L{lib_dir}", f"-Wl,-rpath,{lib_dir}", "-ltorch_cpu", "-lc10"])
    return flags


@backend_strategy_registry.register("flagos", "get_current_device")
def get_flagos_current_device():
    return _flagos_device().current_device()


@backend_strategy_registry.register("flagos", "set_current_device")
def set_flagos_current_device(device_id):
    return _flagos_device().set_device(device_id)


@backend_strategy_registry.register("flagos", "get_current_stream")
def get_flagos_current_stream(device):
    from torch_fl.flagos._streams import get_raw_stream

    return get_raw_stream(device)


@backend_strategy_registry.register("flagos", "header_file")
def get_flagos_header_file(enable_taskqueue):
    return "#include <ATen/ATen.h>"


def _flagos_allocate(size, tensor, pointer):
    # The tensor stays in the enclosing launch scope through stream synchronization.
    return f"""
    at::Tensor {tensor};
    try {{
      {tensor} = at::empty({size}, at::TensorOptions().device(at::kPrivateUse1).dtype(at::kByte));
    }} catch (const c10::Error& error) {{
      PyErr_SetString(PyExc_RuntimeError, error.what());
      return;
    }}
    {pointer} = {tensor}.data_ptr();
    """


@backend_strategy_registry.register("flagos", "allocate_memory")
def allocate_flagos_workspace(size, stream):
    return _flagos_allocate(size, "workspace_tensor", "workspace_addr_ptr")


@backend_strategy_registry.register("flagos", "allocate_sync_block_lock")
def allocate_flagos_sync_lock(size, stream, enable_taskqueue=False):
    return _flagos_allocate(size, "sync_block_lock_tensor", "syncBlockLock_ptr")


@backend_strategy_registry.register("flagos", "async_launch")
def launch_flagos_async(func):
    raise RuntimeError("TRITON_ENABLE_TASKQUEUE requires torch_npu or MindSpore on Ascend")
