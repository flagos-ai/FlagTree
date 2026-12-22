# NEXT STEPS — efshmem / TLE-raw 测试（截至 2026-10-29）

新 session 先读：`docker-172-3.12`、`docker-73-3.12`、`docker-74-3.12` 三个 skill。

## 已验证

| 用例 | 环境 | 结果 |
|---|---|---|
| 01 simple-shift | 73 单 PE / 同卡 2 PE / 73+74 跨机 | ✅ PASSED |
| 02 ag-gemm inter | 73+74 跨机 | ✅ PASSED（两边 max_diff=0.0） |
| 02 ag-gemm intra | 172 同机 2 卡 | ✅ PASSED（max_diff=0.0，ECCL） |
| 03 gemm-ar inter | 73+74 跨机 | ✅ PASSED（ECCL 4.1.2+tops1.7） |
| 03 gemm-ar intra | 172 同机 2 卡 | ✅ PASSED（2026-10-29 修复后，连跑 3 次 max_diff=0.0） |
| 04 IPC allreduce | 172 同机 2 卡 | ✅ PASSED（2026-10-29 修复后，oneshot/twoshot/auto 均 max_diff=0.0） |

## 已解决（2026-10-29）：04 跨卡 IPC

**结论：172 的驱动**支持**跨卡 IPC**，之前的"驱动不支持"是被两件事误导的。**

1. **分配方式**（`04-ipc-allreduce-host.cc`）：`topsMalloc` 分配的内存，
   另一个进程在别的卡上 `topsIpcOpenMemHandle` 必失败
   （`IpcOpenMemHandle Out of Memory` / `Cannot attach IPC handle`），
   即使先 `topsDeviceEnablePeerAccess` 也没用。
   改成 `topsExtMallocWithFlags(&p, bytes, topsMallocHostAccessable)` 后 open 成功，
   打开后的指针 `topsPointerGetAttributes` 为 `type=device`，设备可直接访存。
   efshmem 自己的对称堆用的也是这个 flag（`pcals/efshmem/src/host/mem/mem_heap.cpp:327`）。

2. **grid 大小**（`04-ipc-allreduce.py`）：跨 PE 的 flag barrier 要求**一个 rank 的所有
   block 同时在卡上**，否则死锁。**一开始把 36 个 block 的死锁归因于"每卡 SIP 数上限"是错的**，
   真实原因是下面第 3 条的收尾 barrier 内存序；修好之后 24/36/64 个 block 都能稳定跑通。

3. **收尾 barrier 的内存序**（`04-ipc-allreduce-device.tops`）：`barrier_end<..., true>`
   原来用 `store_flag_volatile` + `load_flag_volatile`（纯 volatile，读端没有 fence）。
   等的一方可能一直读到 peer 通过 PCIe 写过来的**陈旧缓存行**，于是少数 block 永远自旋 →
   kernel 不退场 → 之后的 D2H 拷贝（`output.cpu()`）在 `iefdrvMemcpyAsync` 里永久阻塞。
   现在 `barrier_start` 和 `barrier_end` 的所有等待都统一用
   `store_flag_release` / `load_flag_acquire`（`barrier_start` 原先也用 volatile，只是暂时没暴露）。

   **证据**：给 kernel 加 per-block `__builtin_printf` 后，48/48 个 block 都进入了、都过了中间标记，
   只有 **rank1 的 block 3 和 13 没有打印 exit**——它们卡在最后一个 barrier 的自旋里。
   同时 `CAPS_LOG_LEVEL=10` 的 runtime log 显示：
   ```
   topsMemcpyAsyncImpl(dst, 0x460267c00000, 524288, topsMemcpyDeviceToHost, stream:<null>)
   iefdrvMemcpyAsync(同上)
   va_pointer_alloc reserved va pointer alloc pointer: 0x46026a000000 size: 4096 KB
   （此后该线程再无日志，gdb 显示在 iefdrvMemcpyAsync 里 R 状态自旋）
   ```
   改完之后：24/36/64 block 各跑 3 次以上全过，`IPC_MAX_BLOCKS` 也恢复成原例的 36 上限。

**排错过程里的教训**：我用 ctypes 写的三个探针都栽在同一个坑——
`bytes(c_char * 64)` 会**在第一个 NUL 处截断**，导致传给对端的 IPC handle 只剩 4 字节，
于是 open 返回 0 但映射不可用（`type=unregistered`）。用 `c_ubyte * 64` 或 `.raw`/`memmove`
才是完整的 64 字节。纯 C 的 `/tmp/ipc_c.cc` 一直是好的，可以当作对照。

**验证**（172 同机 2 卡，默认参数）：
```
numel=262144 auto     → max_diff=0.0 (oneshot)
numel=262144 twoshot  → max_diff=0.0
numel=1048576 oneshot → max_diff=0.0
```

## 待办

- 03/04 在 73 上复测（73 只有 1 卡；同卡两进程同时 `topsExtMallocWithFlags` 会挂住，未解决）。
- 每进程会加载**两份 `libtopsrt`**（`/opt/tops/lib` 与 `pcals/build/opt/tops/lib`，
  内容相同、inode 不同，后者由 `libefshmem_host.so` 的 RPATH 带入），两份 runtime 状态互不相通，建议收敛成一份。
- 若以后有用例把指针表传进设备：一律用 `_pack_pointer_table`，别再建 `torch.uint64` 张量。

## 已解决（2026-10-29）：03 intra 的"并发编译卡死"与 SIGABRT

**原结论（错误）**：以为两个 PE 并发编译时随机一个卡在 consumer 编译。

**真正根因**：`create_peer_pointer_table()` 用 `torch.uint64` 建指针表，
**GCU 没有 int64 tensor 支持，torch 会静默窄化成 int32**，
设备拿到的 peer 地址被截断成低 32 位（实测 `0x460341f00e00` → `0x41f00e00`），
解引用即触发设备 **VM window error / MMU invalid window → RAS → FLR 复位**，
复位把两个进程一起 SIGKILL / SIGABRT 掉。看起来"卡住的 rank"只是当时还在编译的那个。

**证据链**
- dmesg：`VM Window error: Master ID: 0x324(PCIE vm) ... Ops: read`，
  `Address Map: error address 0x80041f00c00`；
  与运行时打印的 peer 指针 `0x460341f00e00` / `0x4603c5500e00` 去掉高 32 位后一致。
- `/proc/<pid>/task/*/wchan`：卡住的 rank 主线程在 `do_poll`，子进程是
  `gcu-compiler-compile → gcu-compiler-opt → topscc/llc`，都在推进（不是死锁）。
- 单独并发跑两次 `topscc`（相同参数、16 次）全部 rc=0，编译侧无竞争。
- `efshmem_ptr` 的 peer 地址本身可跨卡读写（`window_probe.py` 扫 2MB 全 OK）。

**修复（`03-gemm-ar.py` + `03-gemm-ar-device.tops`）**
1. 指针表改成 `int32[2*n]` 的 (lo, hi) 打包（`_pack_pointer_table`，与 04 同款）。
   Triton consumer 用 `lo | (hi << 32)` 重建；`.tops` 的 `ar_wait_tile_ready`
   参数类型改成 `const int32_t *`，同样重建。
2. 补上 consumer 真正需要的 **peer ready 指针表**：之前直接把 flag 数组
   `ready` 传给了 `ar_wait_tile_ready`，而设备侧是 `peer_ready_ptrs[peer]` 取指针，
   会把 epoch 值当地址用。CUDA 原版有 `create_peer_pointer_table(host, ready_ptr, ...)`，
   移植时漏了。

**验证**：172 同机 2 卡，**并发编译**（不设 `SERIALIZE_COMPILE`），
`torchrun` 连跑 3 次均 `[check] Pass!`（max_diff=0.0）。

## 仓库里留下的东西

**测试脚本**
- `03-gemm-ar.py`
  - `SERIALIZE_COMPILE=1`：warmup 串行编译（诊断用，已非必需）
  - `NUM_COMM_SMS`：覆盖 `num_comm_sms`
  - per-rank `TRITON_CACHE_DIR` / `DUMP_ASM_DIR`
  - `[dbg]` 阶段打印
- `04-ipc-allreduce.py`：`IPC_MAX_BLOCKS`、`int32[2n]` 指针表（`_pack_pointer_table`）
- `04-ipc-allreduce-device.tops`：`load_pointer()`、flag 后 `__fence_device_memory()`

**运行环境修复**
- `utils.py`：PG 后端按 `LOCAL_WORLD_SIZE` 判断（已同步到 73/74/172）

**探针（`/home/xingxing.li/.efshmem_probe/`）**
- `compile_race.py`  两个进程并发编译同一 kernel（无 PG / 无 efshmem）
- `ptr_probe.py`     打印对称指针与 peer 指针，可 `TOUCH=1` 在设备上读写
- `window_probe.py`  按偏移扫 peer workspace 的可访问窗口
- `grab5..9.sh`      跑真实 03 并在卡住时抓 /proc、进程树、gdb 栈
- IR dump：
  - `consumer_before_dslregion_inline_172.mlir`
  - `consumer_convert_triton_to_gcu_172.mlir`

## 常用命令

```bash
# 172：同机 2 卡、2 PE
EFSHMEM_HOME=/ EFSHMEM_LIBDEVICE_PATH=/lib/libefshmem_device.bc \
torchrun --nnodes=1 --nproc_per_node=2 --master_addr=localhost --master_port=8343 \
  .../efshmem/03-gemm-ar.py --M 1024 --N 1024 --K-per-rank 128 --case check
```

> 多次 SIGKILL 会让 efshmem/IBGDA 状态变脏，下一次 init 卡住；`docker restart xingxing_3.12` 恢复。
> 设备一旦 FLR 复位，正在跑的进程会同时被 SIGKILL——排查时不要把它误认为"卡死"。
