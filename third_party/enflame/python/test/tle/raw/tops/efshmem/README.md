# TLE-raw TOPS: efshmem 测试/示例

从 `python/tutorials/tle/raw/nvshmem/` 移植到 TOPS + efshmem 的用例。
每个用例都是「`.tops` 设备码 + `-host.cc` 主机 shim + `.py` 驱动」，用 `torchrun` 起。

| 用例 | 来源 | 说明 |
|---|---|---|
| `01-efshmem-simple-shift.*` | `01-simple-shift` | 最小端到端：每 PE 把 mype put 给右邻 |
| `02-ag-gemm.*` | `02-allgather-gemm` | allgather + 持久化 GEMM（`--mode intra\|inter\|mix`，**支持多机**） |
| `03-gemm-ar.*` | `03-gemm-allreduce` | GEMM + all-reduce，**intra（单机多卡）**，不含 multimem |
| `03-gemm-ar-inter.*` | 同上 | GEMM + all-reduce 的 **inter（多机）** 版，方案 A |
| `04-ipc-allreduce.*` | `04-cuda-ipc-allreduce` | vLLM 风格 IPC allreduce（oneshot/twoshot × fp16/bf16/fp32 × WS 2/4/6/8）；**intra（同机）** |

---

## 测试状态（2026-10-30）

实测环境：73 / 74 各 1 张 GCU；172 同机 2 张 GCU；efshmem 均为根前缀安装（`EFSHMEM_HOME=/`）。

| 用例 | 环境 | 结果 |
|---|---|---|
| 01 simple-shift | 73 单 PE / 同卡 2 PE / 73+74 跨机 | ✅ PASSED |
| 02 ag-gemm **inter** | 73+74 跨机 | ✅ PASSED（两边 `max_diff=0.0`） |
| 02 ag-gemm **intra** | 172 同机 2 卡 | ✅ PASSED（`max_diff=0.0`，ECCL 生效） |
| 03 gemm-ar **inter** | 73+74 跨机 | ✅ PASSED（日志可见 `ECCL version 4.1.2+tops1.7`） |
| 03 gemm-ar **intra** | 172 同机 2 卡 | ✅ PASSED（**并发编译**，多次连跑 `max_diff=0.0`） |
| 04 IPC allreduce | 172 同机 2 卡 | ✅ PASSED（oneshot / twoshot / auto；`--numel` 262144、1048576） |

### 复现过的失败与修复（都已关闭）

| 现象 | 真正根因 | 修复位置 |
|---|---|---|
| 03 intra：随机一个 rank 卡在 consumer 编译，随后两边被 SIGKILL/SIGABRT | peer 指针表用 `torch.uint64`，被 GCU 静默截断成 32 位 → 设备越界读 → VM window error → **FLR 复位**把两个进程一起打死 | `03-gemm-ar.py` / `03-gemm-ar-device.tops`：指针表改 `int32[2n]` (lo,hi) 打包，并补上漏掉的 peer-ready 指针表（详见 `IMPLEMENTATION.md` §11.8） |
| 04 intra：`topsIpcOpenMemHandle` 报 `IpcOpenMemHandle Out of Memory` | `topsMalloc` 的内存**不能**被另一张卡上的进程 IPC 打开 | `04-ipc-allreduce-host.cc`：改用 `topsExtMallocWithFlags(..., topsMallocHostAccessable)`（efshmem 对称堆同款） |
| 04 intra：IPC 打开成功但跑着跑着 host 卡在 `output.cpu()`（`iefdrvMemcpyAsync` 里自旋） | 收尾 barrier 用纯 volatile 的 store/load，读端没有 fence → 少数 block 永远读到陈旧缓存行 → kernel 不退场 | `04-ipc-allreduce-device.tops`：两个 barrier 统一 `store_flag_release` / `load_flag_acquire`（详见 `IMPLEMENTATION.md` §11.9） |

### 仍不可行的组合

- **04 同卡 2 PE**：两个进程同时 `topsExtMallocWithFlags` 会挂住，未解决。
- **02 同卡 2 PE（73）**：结果正确（`max_diff=0.0`），但两个 PE 的 persistent GEMM 挤同一张
  4-SM 卡，之后任意一次 GPU 操作（torch 参考的 matmul / diff）都可能卡死。正确性验证请用
  intra（2 卡）或 inter。
- 172 上 efshmem 的 **IBGDA transport 会被跳过**（缺 `peer_mem` sysfs），走回退传输；02/03/04 仍然正常。

---

## 测试方法

### 0. 环境变量

```bash
export EFSHMEM_HOME=/                                   # efshmem 根前缀安装；非根前缀改成实际路径
export EFSHMEM_LIBDEVICE_PATH=/lib/libefshmem_device.bc # 可省略，默认 $EFSHMEM_HOME/lib/...
```

PG backend 自动选择：`init_torch_distributed()` 探测 `libefml.so`，能加载就用
`cpu:gloo,gcu:eccl`，否则退回 `gloo`；`EFSHMEM_TORCH_DIST_BACKEND` 仅作覆盖。

### 1. 172：同机 2 卡、2 PE（intra 唯一能跑的形态）

```bash
cd third_party/enflame/python/test/tle/raw/tops/efshmem

# 02 allgather + GEMM
torchrun --nnodes=1 --node_rank=0 --nproc_per_node=2 \
  --master_addr=localhost --master_port=8342 \
  02-ag-gemm.py --M 1024 --N 1024 --K 256 --case check --mode intra

# 03 GEMM + allreduce（intra，peer 指针直读）
torchrun --nnodes=1 --node_rank=0 --nproc_per_node=2 \
  --master_addr=localhost --master_port=8343 \
  03-gemm-ar.py --M 1024 --N 1024 --K-per-rank 128 --case check

# 04 vLLM 风格 IPC allreduce
torchrun --nnodes=1 --node_rank=0 --nproc_per_node=2 \
  --master_addr=localhost --master_port=8344 \
  04-ipc-allreduce.py --numel 262144 --algorithm auto     # auto | oneshot | twoshot
```

判据：02/03 打印 `[check] max_diff=0.0` + `[check] Pass!`；04 打印 `[check] max_diff=0.0` +
`passed: dtype=..., selected=..., numel=...`。

- 2 卡时 `resolve_gcu_device(local_rank)` 让 rank0→dev0、rank1→dev1。
- 04 需要**同一台机器上 ≥2 张卡**（IPC 是节点本地的）。
- 03 脚本默认给每个 rank 独立的 `TRITON_CACHE_DIR=/tmp/triton_cache_rank<N>` 和
  `DUMP_ASM_DIR=/tmp/adump_rank<N>`，两个 rank 并发编译不会互相踩。

### 2. 73 + 74：跨机、每机 1 PE（inter 用例）

两机各起一条，`--rdzv_backend=static`，73 当 master：

```bash
# 两台都执行（node_rank 各取 0 / 1）
GLOO_SOCKET_IFNAME=eth2 TP_SOCKET_IFNAME=eth2 \
torchrun --nnodes=2 --nproc_per_node=1 --node_rank=<0|1> \
  --rdzv_backend=static --rdzv_endpoint=10.12.181.73:29500 \
  --master_addr=10.12.181.73 --master_port=29500 \
  02-ag-gemm.py --M 1024 --N 1024 --K 256 --case check --mode inter
# 03 的跨机版换成 03-gemm-ar-inter.py，参数同上
```

### 3. 73（单卡）上的单 PE 冒烟

```bash
torchrun --nnodes=1 --node_rank=0 --nproc_per_node=1 \
  --master_addr=localhost --master_port=8345 \
  01-efshmem-simple-shift.py
```

### 4. 调试/诊断开关

| 变量 | 作用 |
|---|---|
| `TRITON_ALWAYS_COMPILE=1` | 每次 launch 都重新编译（不读 Triton 缓存），改文件后必用 |
| `DUMP_ASM=1` + `DUMP_ASM_DIR=<dir>` | dump `kernel_before_llc(<name>).ll` / `kernel_before_spv(<name>).ll` / `kernel(<name>).isa` / `kernel_<pid>_<tid>*.<seq>.bin`；**同时会保留** `kernel_tops_*.bc` 临时文件（`DUMP_ASM=0` 时这些临时文件会被删掉） |
| `TRITON_GCU_TEMP_DIR=<dir>` | 把编译临时文件从 `/tmp` 重定向到指定目录 |
| `CAPS_LOG_LEVEL=10` | 打开 runtime（libtopsrt/libefrt）日志，定位卡在哪个 API |
| `SERIALIZE_COMPILE=1`（03） | 串行 warmup 编译，仅在怀疑编译竞争时用；正常路径已不需要 |
| `NUM_COMM_SMS=<n>`（03） | 覆盖 `num_comm_sms`（默认按 `multi_processor_count` 分配） |
| `IPC_MAX_BLOCKS=<n>`（04） | 覆盖 grid 上限（默认 36，与设备侧 `kMaxBlocks` 一致，只能调小） |

产物位置：

- 编译产物（`<kernel>.fatbin`、`.ttir/.ttgir/.gcuir/.llir/.json`）在 Triton 缓存目录：
  默认 `~/.triton/cache/<HASH>/`，03 在 `/tmp/triton_cache_rank<N>/<HASH>/`。
  fatbin 是 clang offload bundle（含 `host-x86_64...` 与 `tops-gcu-enflame-tops--gcu400` 两段）。
- 反汇编：`/opt/tops/bin/llvm-objdump -d -z --triple=gcu --mcpu=gcu400 <file>`
  （必须双横线 + 这个 triple/mcpu，否则全是 `<unknown>`；详见 skill `gcu-vs-gpu-memory-model`）。

---

## 移植时做的取舍（与 CUDA 原例的差异）

- 设备码用 `extern "C" __device__` 手工声明 efshmem 设备函数（`efshmemx_putmem_signal_block`
  等符号在 `libefshmem_device.bc` 里有，但公开头未声明），由 `--gcu-attach-target` 链接。
- `NVSHMEM_*` → `EFSHMEM_*`（`CMP_GE=5`、`SIGNAL_SET=9` 数值一致）。
- 设备选择不再从 `mype` 来（efshmem 支持一卡多 PE）。
- **02 支持多机**：行映射不用 CUDA 的 warp-shuffle swizzle（GCU 没有 lane 级
  warp 原语，swizzle 只影响缓存局部性），改成单机分支那个简单旋转（是对 `[0,num_pid_m)`
  的双射，所以每个 tile 仍只算一次）；跨节点用设备侧 RMA
  `efshmemx_putmem_signal_block` 把本 rank 段推到其它节点，节点内再用
  `efshmem_ptr` + `topsMemcpyAsync` 扇出。
- **03 分两份**：
  - `03-gemm-ar.py`（intra）：consumer 用 `efshmem_ptr` 直接读对端显存；手册明确跨节点返回
    NULL，所以这个版本**只用于同节点**。
  - `03-gemm-ar-inter.py`（inter，方案 A）：每 rank 把整份部分和用设备侧
    `putmem_signal_block` 推到**每个 peer 的 `slots[rank]`**（对称地址 + `pe`，全程不碰
    `efshmem_ptr`），再等齐 `signals` 后本地求和。代价是每 PE 需要 `npes × M × N` 对称内存、
    每轮每 PE 推一份完整部分和；好处是同一份代码 intra/inter 都成立。
- **03 去掉 `--use-multimem`**：`multimem.*` PTX 与 `cp.async` 无 GCU 内联汇编对应；
  release/acquire 用 `efshmem_fence()` + volatile（gcu400 的 `__threadfence_system()` 是
  `not implemented`，会 assert）。
- `cudaMemcpyAsync` / `cuStreamWriteValue64` 放进各自 host shim
  （`efshmemx_signal_op_on_stream` 做流序本地信号写）。
- **04**：TOPS 自带 IPC API，host 侧是 `cudaIpc*` → `topsIpc*` 的机械改名
  （声明在嵌套头 `tops/tops_runtime_api.h` 里）；设备侧把 PTX flag 换
  `__fence_device_memory()`（0xd8，L3/device barrier；04 不链 efshmem，所以不用
  `efshmem_fence()`）+ volatile，fp16/bf16 用**软件位运算**转换（`<tops/ef_fp16.h>` 会拖进
  `__efvm_*` 运行时内建，deferred `.tops` 链接不了）。IPC 是节点本地的，所以这个例子只能是 intra。
- **04 的块尺寸**：CUDA 原例固定 512 线程；GCU400 的 launcher 把 `threadDim.x` 设成
  `num_warps`（`blockDim.x == 1`、`threadIdx.x == 0`），所以并行单元是
  `subThreadIdx.x ∈ [0, num_warps)`。`MAX_BLOCKS=36` 与 `Signal` 结构体一致不能超。
- 04 的控制面用纯 **gloo**（`init_torch_distributed(backend="gloo")`），与 CUDA 原例的
  `get_backend()==GLOO` 前置条件一致；数据面是 IPC，不是 PG。

## 测试侧为适配 GCU 做的改动（与设备实现无关）

- 2 PE 同卡时 PG 被迫用 host gloo，参考实现不能在 gcu tensor 上做 `all_reduce` /
  `all_gather_into_tensor` → 改为 CPU gather/reduce 后再用 GCU 算 GEMM（02 的
  `torch_ag_gemm`、03 的 check 分支）。
- `torch.testing.assert_close` 在 gcu tensor 上可能卡住 → 改为拷回 CPU 算 `max_diff`。
- 03 的 `num_comm_sms` 不再硬编码 CUDA 原例的 12，按 `multi_processor_count` 分配。
- 04 的 peer-access 校验按 device index 比较（同卡多 PE 时跳过）。
- 02 的 consumer 是 persistent kernel，跑完先 `torch.gcu.synchronize()` 再做 torch 参考，
  避免两者抢同一张卡的 SM。

## 相关文档

- `IMPLEMENTATION.md`：机制拆解（device 链接、cumodule、host bootstrap、GCU SIMD 模型）、
  §11.8（int64 指针表截断）、§11.9（跨卡 IPC 前提 + barrier 内存序）。
- `NEXT_STEPS.md`：当前待办与每次排错的完整证据链。
- skill `gcu-vs-gpu-memory-model`：GCU400 vs NVIDIA 的内存序/同步指令差异、dump IR/ISA 方法。
