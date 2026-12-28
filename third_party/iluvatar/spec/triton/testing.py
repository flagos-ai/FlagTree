import os
import subprocess
import sys


def nvsmi(attrs):
    from triton._internal_testing import is_corex
    attrs = ','.join(attrs)
    visible = os.environ.get('CUDA_VISIBLE_DEVICES', '').strip()
    if visible:
        try:
            gpu_id = str(int(visible.split(',')[0].strip()))
        except ValueError:
            gpu_id = '0'
    else:
        gpu_id = '0'
    if is_corex():
        cmd = ['ixsmi', '-i', gpu_id, '--query-gpu=' + attrs, '--format=csv,noheader,nounits']
    else:
        cmd = ['nvidia-smi', '-i', gpu_id, '--query-gpu=' + attrs, '--format=csv,noheader,nounits']
    out = subprocess.check_output(cmd)
    ret = out.decode(sys.stdout.encoding).split(',')
    ret = [int(x) for x in ret]
    return ret


def get_max_tensorcore_tflops(dtype, clock_rate, device=None):
    import torch

    # NOTE: Must use absolute path import.
    from triton.runtime import driver
    from triton._internal_testing import is_corex
    from triton._utils import canonicalize_dtype
    if not device:
        device = torch.cuda.current_device()

    num_subcores = driver.active.utils.get_device_properties(device)["multiprocessor_count"] * 4
    capability = torch.cuda.get_device_capability(device)
    if not is_corex() and capability[0] < 8:
        assert dtype == torch.float16
        ops_per_sub_core = 256  # 2 4x4x4 Tensor Cores
    else:
        if dtype in [torch.float32, torch.int32]:
            ops_per_sub_core = 256
        elif dtype in [torch.float16, torch.bfloat16, torch.int16]:
            ops_per_sub_core = 512
        elif dtype == torch.int8 or canonicalize_dtype(dtype).startswith("fp8"):
            ops_per_sub_core = 1024
        else:
            raise RuntimeError("dtype not supported")
    tflops = num_subcores * clock_rate * ops_per_sub_core * 1e-9
    return tflops
