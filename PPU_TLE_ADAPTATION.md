# FlagTree PPU TLE-Lite 适配说明

本文记录 PPU 后端 TLE-Lite 的能力边界、构建与运行要求、关键 ABI/内存语义、
最小复现命令和已知限制。历史 Phase 流水账已压缩；测试结果按验证层级标注，
并区分历史记录与本轮（2026-12-09）实测。

## 1. 能力与验证矩阵

验证层级：

- **C**：编译/IR 级（无设备执行）。
- **R1**：单卡实机运行。
- **R2**：节点内多卡实机运行（真机）。
- **FN**：单机多卡 `forced-net`（强制走 BAREX 网络路径，非跨主机）。
- **R4**：两台物理 PPU 主机实机运行。

| 能力 | 状态 | 验证层级 | 主要证据 | 限制 / 阻塞 |
|---|---|---|---|---|
| `tle.shard_id` device 轴 | 支持 | C + R2（2/4 卡） | `test_tle_shard_id.py`、`test_tle_shard_id_distributed.py` | — |
| `tle.shard_id` node 轴 | 支持（node=0） | C + R2 | world rank 与 intra size 同时校验 | 多节点 `node>0` 未验证，需 R4 |
| `tle.remote(space="device")` | 支持 | C + R2（2/4 卡；历史 8 卡） | `test_tle_remote_compile.py`、`test_tle_remote_intra_node.py` | 跨 Rank 轮询需 `volatile=True` |
| `tle.signal` / `signal_wait` | 支持 | C + R2（block/warp/thread，单节点 world） | `test_tle_signal_compile.py`、`test_tle_signal_wait.py`、ping-pong | `counter`/`shadow` 仅编译验证 |
| Space barrier（`space="device"`/单节点 `"world"`） | 支持 | C + R2（2/4 卡；历史 8 卡） | `test_tle_barrier_compile.py`、`test_tle_barrier_space.py` | `thread`、多 warp warp-group、inter/多节点 world 编译拒绝 |
| Grid / grid_axis barrier | 支持 | R1（单进程单设备） | `test_tle_grid_barrier.py`（26 项） | 需 cooperative launch + `triton.set_allocator` |
| `tle.remote(space="node")` GET/PUT | 已实现 | C + FN | `test_tle_node_remote_compile.py`、`test_tle_node_remote.py` | **R4 未执行**；开发环境无第二台主机 |
| 远端通知（PUT+signal / remote signal） | **No-Go** | 源码核对 | BAREX `iputSignal = NULL` | 需 BAREX remote atomic 或经证实的代理通知 |
| inter / 多节点 world barrier | 未开放 | 编译拒绝 | 依赖 `iputSignal` | 同上 |
| cluster / submesh barrier | No-Go | 编译拒绝 | PPU cluster 语义未验证 | 后续专项 |
| Lite-mode TLE | 部分 | C | `lite_mode_probe.py` | 普通 kernel ABI 可用；TLE op 仍拒绝 |

判定规则：只有 R4 完成数据校验，才能标记“双节点实机通过”。FN 结果只证明
proxy/BAREX 数据链路与 lowering，不证明跨主机网络。

## 2. 构建与运行要求

### 2.1 构建

- Triton 3.6 / PPU SDK 2.1.0（LLVM 13） / `FLAGTREE_BACKEND=ppu`。
- 示例（本机路径可按环境替换）：

```bash
export PPU_SDK=/usr/local/PPU_SDK PPU_HOME=/usr/local/PPU_SDK
export FLAGTREE_BACKEND=ppu
export PYTHONPATH=$PWD/python
pip install -e . --no-build-isolation -v
```

- PPU 的 FlagCX 使用**独立 pin** `4879b88dafb631cef9361cc7eae5b0449d5b63ac`
  （含 `bindings/ir/ppu` Device IR），checkout 位于
  `third_party/ppu/third_party/flagcx`，注册名 `flagcx_ppu`。
  全局 `flagcx` pin 保持不变，避免影响 NVIDIA/Iluvatar/HCU 已验证路径。
- `python/setup_tools/utils/ppu.py`（`PPUFlagCXRegistrar`）负责构建 Host
  library 与 Device bitcode，产物：
  - `python/triton/_C/libflagcx.so`；
  - `third_party/ppu/backend/lib/libflagcx_device.bc`（LLVM 13，triple `ppu`）；
  - headers 与 Python wrapper、`metadata.json`（含 hash/triple/SDK/build flags）。
- 运行期按 `FLAGCX_MODULE_PATH` → backend `lib/` → `~/.flagtree/flagcx` 查找
  bundle；bundle 不完整时直接报错，不静默降级。

### 2.2 运行环境

多卡脚本默认设置以下值（验证过的组合）：

```bash
export FLAGCX_ADAPTOR=ppu
export FLAGCX_USE_HETERO_COMM=1
export FLAGCX_MEM_ENABLE=1
export FLAGCX_VMM_ENABLE=0
export FLAGCX_P2P_TRANSPORT=accl
export FLAGCX_P2P_BUFFER_SIZE=1048576
export FLAGCX_P2P_CHUNK_SIZE=1048576
export FLAGCX_DEBUG=WARN
export NCCL_SOCKET_IFNAME=eth0
```

- FlagCX 默认 64 MB P2P buffer 在 PPU proxy 线程分配失败；1 MB 是验证值。
  空闲设备上 64 MB 也可能通过，但跨 Rank 测试统一使用 1 MB。
- PPU 使用 **asymmetric IPC window**（`window_flags=0`）且 `FLAGCX_VMM_ENABLE=0`：
  symmetric window 要求 VMM，而 VMM signal buffer 在 PPU SDK 2.1.0 上无法完成
  IPC 导出。TLE 节点内原语只需要 peer pointer，不依赖 symmetric 集合窗口。
  其他后端的 symmetric 默认行为不变。
- grid / grid_axis barrier 额外要求：
  - `launch_cooperative_grid=True`（前端自动设置，PPU `make_ttir` 回填 metadata）；
  - 用户提供 `triton.set_allocator(...)`；launcher 在每次 launch 前清零
    per-kernel global scratch（`tle_zero_global_scratch`）；
  - grid 必须不超过 cooperative occupancy 上限（本机 nw=1/shared=0 实测
    ~4096 CTA；超限启动前报错，不会挂起）。

## 3. 关键 ABI 与内存语义

### 3.1 地址空间

- PPU datalayout：`e-p:64:64-p1:64:64-p2:32:32-p3:32:32-p4:64:64-p5:32:32-p6:32:32`。
- PPU kernel 全局指针为 AS1；FlagCX PPU Device IR 的 C ABI 使用 generic AS0。
- 共享 FlagCX lowering 同时参数化 **目标 ABI 地址空间**与**源地址空间**：
  - PPU：源/目标均为 AS0，LLIR 为 `inttoptr (i64 ...)` 到 AS0，无
    `addrspacecast`（已由 `ppu-llc` 与实机验证）；
  - MUSA：保留上游语义 `inttoptr AS1` → `addrspacecast AS0`（未在本机编译验证，
    但转换路径与主线一致）；
  - NVIDIA/HCU/Iluvatar：默认 AS1→AS1，行为不变。
- `tle.remote(space="device")` 返回的 peer 指针由 FlagCX 生成 AS0 后一次性
  `addrspacecast` 到 AS1 供 `tt.load/tt.store` 使用；这是 ABI 边界转换。

### 3.2 可见性与同步

- **signal/wait**：FlagCX collective signal 只由 leader thread/lane 发
  release atomic，其他线程的 payload 未被排序。PPU 在 block/warp 组的
  `signal` 前、`wait` 后为每个线程插入 `ppu.fence.sc.sys`（`thread` 组除外）。
- **remote / signal 轮询**：对端可能在被轮询期间更新内存，普通 `tl.load`
  可能命中本地缓存；跨 Rank 轮询必须使用 `volatile=True`。
- **barrier**：intra `wait` 末尾有 `_coop.sync()`，随后每线程执行
  `ppu.fence.sc.sys`；测试中 normal 与 `.cg` load 均可见。保守起见，
  跨 Rank 轮询仍推荐 `volatile=True`。
- FlagCX `flagcxDevBarrier*` 忽略 `order`/`scope` 形参；有效语义固定为
  system-scope release/acquire，不能依赖参数获得 relaxed 语义。
- 同进程 destroy → re-init 未开放：FlagCX/ACCL teardown 存在竞争，
  `cleanup_communicator()` 只承诺幂等 release。

### 3.3 Node GET/PUT 完成语义

FlagCX 的 unified put/get 在 PPU 上按 peer 可达性分发：P2P 路径同步拷贝，
网络路径经异步 proxy 传输：

- `flagcxDevPut/Get` 的网络路径只把请求入队 FIFO，返回时数据尚未完成传输；
- PPU lowering 在每个 PUT/GET 后追加 `flagcxDevFlush(comm, contextId, coop, ACQ_REL)`：
  先快照 `produced`，再自旋等待 `completed >= snapshot`；
- GET：flush 返回后本地目标 buffer 可读；kernel 返回即代表完成，Host 只需
  普通 stream/device 同步；
- PUT：flush 返回后本地源 buffer 可复用；但**对端消费仍需 rank 间同步**
  （测试使用 host `dist.barrier()`）。BAREX 没有 remote atomic，无法提供
  设备侧“PUT 完成通知”。

### 3.4 共享 dev_comm 配置契约

一个通信器上的所有 buffer 共享同一个 `dev_comm` 及其同步槽布局。计数参数
（`barrier_count`/`intra_barrier_count`/`inter_barrier_count`/
`inter_signal_count`/`inter_counter_count`）只在**第一次**创建 DevComm 时生效：

- 后续调用省略参数：复用首次生效的配置；
- 显式传入相同值：正常注册；
- 显式传入冲突值：在注册 window / 修改资源表之前抛 `ValueError`，信息包含
  参数名、已生效值与请求值；
- `cleanup_communicator()` 清空配置记录，下一次注册可重新选择；
- DevComm 创建失败不会记录配置。

node-transfer-only 上下文（跨节点 GET/PUT）必须显式使用：

```python
ctx = tle.create_dist_tensor(
    buf,
    barrier_count=0,
    intra_barrier_count=0,
    inter_barrier_count=0,
    inter_signal_count=0,
    inter_counter_count=1,
)
```

原因：BAREX 上请求 inter barrier/signal 会让 `flagcxDevCommCreate` 因
`netSignalReady=0` 失败；`inter_counter_count=1` 用于触发 FlagCX 的 PutValue
staging 注册（`flagcxDevMemCreate` 在多节点/forced-net 下要求
`netPutValueReady=1`），counter 本身不参与 GET/PUT。

默认配置（8/8/8/16/8）用于 barrier API。首次使用 node-only 配置后，第二个
buffer 按默认写法注册会复用该配置，不会创建第二个 DevComm。

## 4. 最小复现命令

```bash
export PPU_SDK=/usr/local/PPU_SDK PPU_HOME=/usr/local/PPU_SDK
export PYTHONPATH=$PWD/python
export CUDA_VISIBLE_DEVICES=1,3   # 选空闲设备
T=third_party/ppu/python/test/unit/tle
```

编译/配置级（无需多卡）：

```bash
python3 -m pytest -q $T/test_tle_comm_config.py $T/test_tle_runtime_config.py \
  $T/test_tle_shard_id.py $T/test_tle_remote_compile.py \
  $T/test_tle_signal_compile.py $T/test_tle_barrier_compile.py \
  $T/test_tle_node_remote_compile.py
```

单卡 grid barrier（需要 allocator 测试已内置）：

```bash
python3 -m pytest -q $T/test_tle_grid_barrier.py
```

节点内 2/4 卡（统一通过 `run_tle_distributed.sh` 启动）：

```bash
NPROC_PER_NODE=2 bash $T/run_tle_distributed.sh $T/test_tle_shard_id_distributed.py
NPROC_PER_NODE=2 bash $T/run_tle_distributed.sh $T/test_tle_remote_intra_node.py
NPROC_PER_NODE=2 bash $T/run_tle_distributed.sh $T/test_tle_signal_wait.py
NPROC_PER_NODE=2 bash $T/run_tle_distributed.sh $T/test_tle_signal_pingpong.py
NPROC_PER_NODE=2 bash $T/run_tle_distributed.sh $T/test_tle_barrier_space.py
```

launcher 保留了各测试原来的默认超时（signal_wait 600s、pingpong 900s、
barrier 1800s；shard_id/remote 无默认超时），可用 `RUN_TIMEOUT` 覆盖。

单机双卡 forced-net（**不是跨节点结果**）：

```bash
NPROC_PER_NODE=2 LOCAL_WORLD_SIZE=2 NNODES=1 \
TLE_NODE_ALLOW_SINGLE_NODE=1 TLE_NODE_FORCE_NET=1 \
NODE_REMOTE_N=64 NODE_REMOTE_ROUNDS=4 RUN_TIMEOUT=300 \
bash $T/test_tle_node_remote.sh
```

真实双节点（两台物理 PPU 主机，需 `MASTER_ADDR` 互通；当前环境未执行）：

```bash
# 两台主机分别执行，仅 NODE_RANK 不同
PYTHONPATH=$PWD/python FLAGTREE_BACKEND=ppu \
NNODES=2 NODE_RANK=0 MASTER_ADDR=<node0-ip> NPROC_PER_NODE=1 \
NODE_REMOTE_N=256 NODE_REMOTE_ROUNDS=16 RUN_TIMEOUT=900 \
bash $T/test_tle_node_remote.sh
```

## 5. 已知限制

1. **真实双主机未验证**：GET/PUT 只有 C + FN 结果；不得表述为“跨节点实机通过”。
2. **远端通知 No-Go**：BAREX `iputSignal=NULL`，PUT+signal、remote signal、
   inter barrier 均不可用。需要上游提供 remote atomic 或代理通知。
3. **PUT 对端消费需 rank 同步**：flush 只保证本端 NIC 写完成/源可复用。
4. node GET/PUT：仅支持 `coop_kind="block"`、`context_id` 0–3、连续 range /
   共享前缀 mask / 非负偏移；拒绝 thread/warp、cluster/chiplet、Lite-mode。
5. signal：`counter`/`shadow` wait 仅编译验证；多消费者同槽位未验证
   （一进程一设备）。
6. space barrier：`thread`、多 warp 的 warp-group、inter/多节点 world 拒绝；
   同进程 re-init 未开放（FlagCX/ACCL 限制）。
7. grid/grid_axis：单进程单设备 CTA barrier，不跨 Rank/设备；需要
   cooperative launch、allocator 与 scratch 清零；未验证 CUDA Graph。
8. Lite-mode TLE op 运行期不可用（共享 JIT 空 `DistributedRtContext` 指针）。
9. 非 editable wheel 端到端安装未验证（package_data 已静态检查）。

## 6. 代码地图（审阅顺序）

1. **FlagCX 构建与运行时**：`cmake/FlagTreeOptions.cmake`、
   `python/setup_tools/setup_helper.py`、`python/setup_tools/utils/ppu.py`、
   `third_party/ppu/backend/distributed.py`。
2. **公共 ABI**：`third_party/tle/dialect/include/Tools/FlagcxUtils.h`、
   `third_party/tle/dialect/lib/Tools/FlagcxUtils.cpp`、
   `third_party/tle/dialect/lib/Conversion/TleToLLVM/FlagCxOpToLLVM/*`、
   `python/triton/experimental/tle/language/communication.py`。
3. **节点内原语与同步**：`third_party/ppu/backend/compiler.py`（门控）、
   `third_party/ppu/backend/tle_supported.py`、
   `third_party/ppu/lib/TritonPPUGPUToLLVM/TritonGPUToLLVM.cpp` 及
   `test_tle_{shard_id,remote,signal,barrier,grid_barrier}*`。
4. **跨节点 GET/PUT**：
   `third_party/tle/dialect/lib/Conversion/TleToLLVM/RemoteTransferOpToLLVM.cpp`、
   `third_party/tle/dialect/lib/Transforms/TleFuseRemoteTransfers.cpp`、
   `third_party/ppu/backend/{compiler.py,driver.py}`、
   `test_tle_node_remote*`。

## 7. 验证记录

### 7.1 本轮实测（2026-12-09，upstream/main `ef54e18a0`）

| 项目 | 命令/范围 | 结果 |
|---|---|---|
| 增量构建 | `ninja -C build/cmake.linux-x86_64-cpython-3.12 /data/wenxuekun/FlagTree/python/triton/_C/libtriton.so` | EXIT=0 |
| 格式检查 | `pre-commit run --files <changed>` | 全部 Passed（ruff/yapf/clang-format/mypy） |
| 编译/配置单测 | 7 个文件（见 §4） | 49 passed |
| PPU TLE 全量单测 | `pytest -q third_party/ppu/python/test/unit/tle/` | 247 passed, 6 skipped, 1 xfailed |
| Grid barrier | `test_tle_grid_barrier.py`（单卡） | 26 passed |
| 2 卡 shard_id | `NPROC_PER_NODE=2` | PASS |
| 2 卡 remote intra-node | 同上 | ALL PASS（N=4096，large N=1M） |
| 2 卡 signal/wait | 同上 | ALL PASS（world=2, rounds=256） |
| 2 卡 ping-pong | 同上 | ALL PASS（world=2） |
| 2 卡 space barrier | 同上 | ALL PASS（含 4096 轮、1M payload） |
| 2 卡 node GET/PUT forced-net | `TLE_NODE_FORCE_NET=1`，含第二个 buffer 默认注册 | ALL PASS（PUT/GET/PUT2/GET2） |
| 4 卡 shard_id / remote / signal_wait / space barrier | `NPROC_PER_NODE=4` | 全部 ALL PASS |
| 真实双节点 GET/PUT（R4） | 需两台物理主机 | **BLOCKED**（当前环境无第二台） |
| 远端通知 | 源码核对 | **No-Go**（BAREX `iputSignal=NULL`） |

说明：4 卡结果为本轮新增；8 卡结果来自历史记录，本轮未复跑。

### 7.2 历史记录（压缩）

- Phase 1：PPU 基线构建、FlagCX Registrar、AS0/AS1 参数化、双卡通信上下文。
- Phase 2–4：shard_id、节点内 remote、signal/wait 的编译与 2/4/8 卡实机验证；
  发现并修复 collective signal 的 leader-only 可见性缺口（`ppu.fence.sc.sys`）。
- Phase 4.5：Runtime 环境延迟生效、bundle ABI 校验、Lite-mode plumbing、
  ping-pong 真实每轮发布/消费。
- Phase 5.1–5.2：FlagCX space barrier、grid/grid_axis barrier 的 cooperative
  launch、occupancy 校验与 scratch 清零。
- Phase 6：node GET/PUT lowering、`flagcxDevFlush`、单机 forced-net 验证。

### 7.3 upstream 合并（本次）

- 合并前 PR HEAD `688aaef8c`；upstream/main `ef54e18a0`。
- 冲突文件：`cmake/FlagTreeOptions.cmake`（后端列表取并集）、
  `python/setup_tools/setup_helper.py`（xpu 特判 + `flagcx_ppu` 别名）、
  `python/triton/experimental/tle/language/communication.py`（保留 PPU 延迟
  环境初始化与 upstream `backend` 参数）。
- MUSA 语义：共享 lowering 增加源地址空间参数，MUSA 保持
  `inttoptr AS1 → addrspacecast AS0`；PPU 显式源/目标 AS0。

## 8. PR #1809 审阅提示

建议按 §6 的顺序阅读；每组实现的测试文件已列在能力矩阵中。历史测试记录与
本轮实测分别见 §7.1/§7.2；不要把历史 8 卡或 Phase 记录当作本轮结果，也不要
把 FN 结果当作真实双节点结果。
