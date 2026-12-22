"""Enflame/GCU port of python/test/tle/unit/test_tle_get_local_pe.py.

Differences from the upstream test:
  - torch_gcu does not alias torch.cuda.* to torch.gcu.*; use the device
    module explicitly.
  - the tensor device is "gcu" on GCU and "cuda" elsewhere.

The test exercises `tle.shard_id(mesh, "device", device_dptr=...)`, i.e. the
`tle.get_device_id` -> `tle.get local rank` -> `flagcxDevCommGetIntraRank`
chain.

Note: on a toolkit whose `gcu-compiler-opt` does not register the `tle`
dialect (for example /opt/triton_gcu/bin on 172), compilation stops after
TTIR. Run run_ttir_only.py to inspect the TTIR in that case.
"""

import os

import pytest
import torch
import triton
import triton.language as tl

import triton.experimental.tle.language as tle

DEVICE = "gcu" if hasattr(torch, "gcu") else "cuda"
DEVICE_MODULE = torch.gcu if hasattr(torch, "gcu") else torch.cuda
DEVICE_MESH = tle.device_mesh(tle.MeshConfig(device=2))


@triton.jit
def _tle_local_pe_kernel(out_ptr, device_dptr: tl.constexpr, mesh: tl.constexpr, BLOCK: tl.constexpr):
    pid = tl.program_id(0)  # noqa: F841
    local_rank = tle.shard_id(mesh, 'device', device_dptr=device_dptr)  # type: ignore[arg-type]
    n_rank = mesh.shape[0]  # type: ignore[attr-defined]
    peer = (local_rank + 1) % n_rank  # noqa: F841


class TestLocalPeCount:

    @pytest.mark.skip_if_tle_unsupported("shard_id")
    def test_tle_local_pe_kernel(self):
        block = 64
        grid = 2
        N = 64
        with DEVICE_MODULE.use_mem_pool(tle.get_mem_pool()):
            x = torch.randn((N, N), dtype=torch.float32, device=DEVICE)
        y = torch.empty_like(x)
        device_dptr = tle.create_dist_tensor(x)

        compiled = _tle_local_pe_kernel.warmup(
            out_ptr=y,
            device_dptr=device_dptr,
            mesh=DEVICE_MESH,
            BLOCK=block,
            grid=(grid, ),
            num_ctas=1,
            num_warps=4,
        )
        assert "get_device_id" in compiled.asm["ttgir"]

        _tle_local_pe_kernel[(grid, )](out_ptr=y, device_dptr=device_dptr, mesh=DEVICE_MESH, BLOCK=block)

        tle.cleanup_communicator()


if __name__ == "__main__":
    if os.environ.get("TTIR_ONLY", "0") == "1":
        from run_ttir_only import main

        main()
    else:
        TestLocalPeCount().test_tle_local_pe_kernel()
