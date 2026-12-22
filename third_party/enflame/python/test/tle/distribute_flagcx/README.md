# Enflame FlagCX / TLE distributed tests

Enflame ports of the upstream TLE distributed tests. Keep upstream tests under
`python/test/tle/unit/` unchanged; adapt and run the GCU variants here.

## Why a separate copy

The upstream tests are written against `torch.cuda` and NCCL:

- `torch_gcu` does **not** alias `torch.cuda.*` to `torch.gcu.*`
  (`MemPool`, `use_mem_pool`, `set_device` are distinct objects), so tests
  have to pick the device module explicitly;
- tensors are created with `device="gcu"`;
- the process group is `cpu:gloo,gcu:eccl` instead of `nccl`;
- the FlagCX allocator pool must be backed by `flagcxMemAlloc` (ECCL memory),
  otherwise symmetric window registration fails with
  `efdrvMemRetainAllocationHandle No VMM mapping found`.

## 172 capability constraints (2026-11-17, verified here)

FlagCX on 172 (ECCL 4.1.4+tops1.7) only supports **intra**, and
`flagcxGetIntraPointerC` is **write-only**: a load through the peer pointer
faults the device (SIP error). Consequences:

| Path | Status on 172 |
|---|---|
| `flagcxDevCommGetIntraRank` / `GetIntraSize` / `GetRank` | works |
| remote **store** via `flagcxGetIntraPointerC` (put) | works |
| remote **load** via `flagcxGetIntraPointerC` (get) | SIP error, unsupported |
| `flagcxDevBarrier*` with team INTRA | works |
| `flagcxDevSignalInc` (intra, ECCL 4.1.4) | SIP error on 2026-11-17 (that ECCL implements the remote signal as a read-modify-write, which needs the unsupported read direction). With the 2026-12 dev ECCL, `inc` is mapped to `SignalSet(1)` and works over inter-node; intra with the new ECCL was not re-verified here |
| `flagcxDevSignalAdd` (`op="add"`, with value) | **temporarily unsupported**: requires cross-NIC `AMO_SIGNAL_ADD`, which GCU400 does not implement, so the device traps (SIP assert). Planned for a future ECCL/GCU release |
| `flagcxDevWait*` handshakes | signal/counter/shadow waits PASS over `inter_node`/`world` with the dev ECCL (`test_tle_signal_wait.py`, 73+74); on 172 with ECCL 4.1.4 they depend on the signal path above |

Only `ecclMemAlloc` / `flagcxMemAlloc(flagcxMemCCL)` memory can be registered
as a symmetric window; `topsExtMallocWithFlags(topsMallocHostAccessable)`
memory is rejected with `FLAGCX error: Not implemented`.

## ECCL versions and inter-node support (2026-12-04, verified on 73+74)

Cross-node `flagcxCommWindowRegister` (2-node communicator) depends on the
ECCL build:

| ECCL | `/usr/lib/libeccl.so` | cross-node window register |
|---|---|---|
| 4.1.4 (`ECCL_VERSION_CODE 40104`, 2025-10-16) | 541,292,912 B | **FAILS**: `net_ib/gin.cc EFDRV failure 801 'EF_ERROR_NOT_SUPPORTED'`; FlagCX returns `1` = `flagcxUnhandledDeviceError` |
| dev build `eccl_0.0.0.0-1_amd64.deb` (built 2025-11-10, ships GIN/mori headers) | 768,274,216 B | **works**: window register / DevComm / DevMem OK |

- `flagcxGetErrorString()` is a TODO stub that always returns
  `Not implemented.`; the real `flagcxResult_t` code is only visible from the
  ctypes return value (see `~/.efshmem_probe/window_code.py`).
  The hetero path (`FLAGCX_USE_HETERO_COMM=1 FLAGCX_MEM_ENABLE=1
  FLAGCX_VMM_ENABLE=0 FLAGCX_P2P_DISABLE=1`) returns `2` =
  `flagcxSystemError` with ECCL 4.1.4.
- The dev ECCL depends on `libmori-gcu.so`, which the deb does **not** ship:
  copy `<tree>/pcals/build/opt/tops/lib/libmori-gcu.so` to `/usr/lib` and run
  `ldconfig` (otherwise `import torch` fails with
  `OSError: libmori-gcu.so: cannot open shared object file`).
- Install (4.1.4 -> 0.0.0.0 is a downgrade, so `--force-downgrade` is required):

  ```bash
  mkdir -p /root/eccl_backup_20261126
  cp /usr/lib/libeccl.so /root/eccl_backup_20261126/libeccl.so.4.1.4
  cp /usr/include/eccl.h /root/eccl_backup_20261126/
  dpkg -i --force-downgrade /home/xingxing.li/aicompiler_3.0/eccl_0.0.0.0-1_amd64.deb
  ```

- **Reinstalling triton or other system packages can silently restore ECCL
  4.1.4** (pip/system upgrades pull it back). Before running inter tests check
  `ls -l /usr/lib/libeccl.so` — 768,274,216 B = new build, 541,292,912 B = old
  4.1.4.

### The dev ECCL requires a GIN-capable NIC — 172 must stay on 4.1.4

The dev ECCL (0.0.0) fails `ecclDevCommCreate` on hosts without GIN hardware:

```
ECCL WARN User requested GIN but not all ranks in the communicator support GIN
RuntimeError: FLAGCX error: Not implemented.     # flagcxDevCommCreate
```

- FlagCX's ECCL adaptor requests GIN unconditionally
  (`flagcx/adaptor/ccl/eccl_adaptor.cc`: `ginSignalCount = 2*nRanks`,
  `ginContextCount = 1`, `ginConnectionType = ECCL_GIN_CONNECTION_FULL`); the
  conditional FULL/RAIL/NONE selection above it is commented out.
- 172 has no RDMA NIC (`/sys/class/infiniband` is empty; only Intel X550/I210
  Ethernet), so GIN cannot exist there. `ECCL_GIN_ENABLE=0`,
  `ECCL_GIN_NCONTEXTS/NCONNECTIONS=0` and `ECCL_GIN_TYPE=none` do not help,
  because the GIN request comes from the devcomm requirements, not ECCL
  defaults.
- ECCL 4.1.4 tolerated the request, which is why intra worked before.
  **Verified 2026-12-11: with ECCL 4.1.4 the intra suite on 172 passes again**
  (`get_local_pe`, `distributed_d2d`, `d2d_barrier`). Keep 172 on 4.1.4 until
  either FlagCX requests GIN only for inter-node worlds (the commented-out
  block; TLE must also pass zero inter requirements for intra-only worlds) or
  ECCL gains a degrade-when-unsupported mode.
- The dev stack also needs `libmori-gcu.so` in `/usr/lib` on every host
  (`torch_gcu` links it); 4.1.4 does not use it.

Inter path matrix (2 nodes x 1 GCU, new ECCL):

| Path | Status |
|---|---|
| window register / DevComm / DevMem | works |
| `test_tle_get_local_pe.py` (rank queries) | PASS |
| node-space **PUT** (`space="node"`, `flagcxDevNetPutS`) | PASS |
| node-space **GET** (`flagcxDevNetGetS`) | SIP assert: ECCL's `Net::get` in `eccl_comm_traits.h` is an unimplemented stub that prints a device-side warning (device printf traps on GCU). ECCL GIN exposes put/putValue/Flush/signal only — there is no one-sided read. |
| `tle.signal(op="inc")` (`flagcxDevSignalInc`) | works, but GCU400 maps it to `SignalSet(1)` (a plain write, not an atomic increment): several senders must use per-sender slots and wait on each slot individually |
| `tle.signal(op="add", value=...)` (`flagcxDevSignalAdd`) | **temporarily unsupported**: GCU400 has no cross-NIC `AMO_SIGNAL_ADD`, so the device traps (SIP assert). Planned for a future ECCL/GCU release; verified on both `context_id=0` and `context_id=1` that the failure comes from the AMO, not from the context index |
| `tle.signal_wait(...)` (signal / counter / shadow) | PASS over `inter_node` and `world` (`test_tle_signal_wait.py`) |
| device-space remote (`space="device"`, `flagcxGetIntraPointerC`) | intra-only API; invalid across nodes (kernel aborts) |
| `run_2p.sh` (2 ranks on 1 GCU) | ECCL refuses: `rank 0 and rank 1 both on EFDRVDA device ...`; the intra tests need a 2-card host (172) |

Node-space compilation also requires
`tle.passes.add_fuse_node_remote_transfers(pm)` in the enflame `make_ttgir`;
without it the kernel fails with
`failed to legalize operation 'tle.remote_pointers' ... explicitly marked illegal`.

## Contents

| File | Purpose | 172 status | 73+74 status |
|---|---|---|---|
| `test_tle_get_local_pe.py` | `tle.shard_id` -> `get_device_id` -> `flagcxDevCommGetIntraRank` | PASS | PASS (inter, one rank per node) |
| `test_tle_distributed_d2d.py` | remote **put**; each rank writes its rank into the peer buffer and reads its local buffer | PASS | n/a (device space, intra only) |
| `test_tle_d2d_barrier.py` | remote put + `tle.distributed_barrier(space="device")` | PASS | n/a (device space, intra only) |
| `test_tle_distributed_node.py` / `.sh` | node-space (`space="node"`) cross-node put (get behind `TLE_NODE_TEST_GET=1`) | n/a | PUT PASS / GET SIP |
| `test_tle_signal.py` | `tle.signal` inc/add (intra) | expected SIP on 172 | uses `inter_node` when `nnodes > 1` |
| `test_tle_signal_wait.py` | signal/counter/shadow waits | blocked by the same remote-RMW limitation | uses `inter_node`/`world` |
| `run_ttir_only.py` | compile the get-local-pe kernel up to TTIR | PASS | — |
| `debug_*.py` | diagnostics used to establish the table above | — | — |


## Run

```bash
# one test, 2 ranks (2 GCUs on the same host, e.g. 172)
bash run_2p.sh test_tle_distributed_d2d.py
# or through the thin wrappers
bash test_tle_d2d_barrier.sh

# TTIR only (get-local-pe kernel)
bash test_tle_get_local_pe.sh ttir
```

Inter (2 nodes x 1 GCU: start on each node, node 0 first):

```bash
# node 0
NNODES=2 NODE_RANK=0 MASTER_ADDR=<node0 ip> MASTER_PORT=29521 \
    bash test_tle_distributed_node.sh
# node 1
NNODES=2 NODE_RANK=1 MASTER_ADDR=<node0 ip> MASTER_PORT=29521 \
    bash test_tle_distributed_node.sh
```

The script defaults `GLOO_SOCKET_IFNAME=TP_SOCKET_IFNAME=eth2`,
`FLAGTREE_LITE_DIST=1` and `FLAGCX_IB_HCA=mlx5_0`; `TLE_NODE_TEST_GET=1`
also runs the GET direction. `test_tle_get_local_pe.py` can also be launched
the same way (it only queries ranks).

The deployed FlagCX layout is `/usr`: `libflagcx.so` and
`libflagcx_device.bc` under `/usr/lib`, headers under `/usr/include`. The
runtime resolves these automatically; the `FLAGCX_*` variables below override
them (and also accept a directory, e.g. `FLAGCX_LIB_PATH=/usr`).

Environment defaults (override as needed):

```
FLAGCX_ROOT=/home/xingxing.li/aicompiler_3.0/flagcx/FlagCX
FLAGCX_BITCODE_PATH=$FLAGCX_ROOT/build/lib/libflagcx_device.bc
FLAGCX_LIB_PATH=$FLAGCX_ROOT/build/lib/libflagcx.so
FLAGCX_INCLUDE_PATH=$FLAGCX_ROOT/flagcx/include
FLAGTREE_LITE_DIST=1
```

## Debugging notes

- The device-side `ecclWindow_vidmem` fields can be read with
  `debug_window_dev.py`; on 172 both ranks report
  `lsaFlatBase=0x460320400000`, `stride4G=0x24`.
- Only the local LSA alias is mapped in each process; reading the peer alias
  is what produces the SIP error.
- `FLAGCX_VMM_ENABLE=0` makes window registration of the pool buffer fail with
  `Not implemented`; keep the default (1).
- Host-only probes (no kernel compilation) live in `~/.efshmem_probe/`:
  `diag_flagcx.py` (paths / `communication.enabled`),
  `check_window.py` (window register only) and `window_code.py` (prints the
  raw `flagcxResult_t` and `flagcxGetLastError`).
- To inspect the lowering, run with `TRITON_ALWAYS_COMPILE=1
  TRITON_KERNEL_DUMP=1` (+ `MLIR_ENABLE_DUMP=1` for every pass) and look in
  `~/.triton/dump/<hash>/_node_{put,get}_kernel.{ttir,ttgir,llir,gcuir}`:
  `tle.remote_pointers <{space="node"}>` is fused into `tle.node_put/get`,
  then lowered to `gcu.extern_device_call` on `flagcxDevNetPutS/GetS`.

