# efshmem × TLE-Raw TOPS 实现说明（对照 NVSHMEM）

> 对象：commit `d3e2498`（`[Fix](TCC-3208) triton_gcu: support efshmem in tle raw`，分支 `3.6_new`）
> 参考：Wiki《flagtree 支持 nvshmem 总览》<http://wiki.enflame.cn/pages/viewpage.action?pageId=395677179>
> 本文按**当前代码**描述，而不是 Wiki 第六章里那份早期方案；两者的差异见 §9。

---

## 0. 一句话总结

efshmem 在 TLE-Raw 里的接入方式与 CUDA NVSHMEM **在机制上一一对应**（device 源码编译内联、device bitcode 链接、cumodule 注册、host uniqueid bootstrap），
但 GCU 是 **SIMD 架构、一个 warp 只有一条控制流线程**，因此：

- 块内 `blockDim.x == 1`、`threadDim.x == num_warps`（gcu400 上最多 4 个 sub-thread），CUDA 的 32/512 线程并行模型不成立；
- 没有 lane 级原语（`shfl` / `ballot` / `multimem` / `cp.async`），依赖这些的算法必须改写；
- 集合通信的主力从"每线程处理一个 peer"变成 **block 级 RMA（`putmem_signal_block`）**；
- 数据并行靠 Triton 的 tensor/vector lane，而不是靠块内线程数。

---

## 1. 两个东西是什么

| | NVIDIA | Enflame GCU |
|---|---|---|
| 库名 | NVSHMEM | efshmem（命名前缀 `efshmem*` / `efshmemx*`） |
| 运行时 | `cuda*` | `tops*` |
| 设备库 | `libnvshmem_device.bc`（或按 SM 分包） | `libefshmem_device.bc` |
| Host 库 | `libnvshmem_host.so` | `libefshmem_host.so` |
| 安装布局 | `$NVSHMEM_HOME/{include,lib}` | `$EFSHMEM_HOME/{include,lib}` |
| 对称堆 | `nvshmem_malloc` | `efshmem_malloc` |
| 设备内 PE 查询 | `nvshmem_my_pe` | `efshmem_my_pe` |

> 注意：efshmem 与 NVSHMEM **不是二进制兼容**，只是 API 形状相同。头文件里也没有导出 `*_block` 变体，所以设备代码要自己 `extern "C" __device__` 声明。

---

## 2. 端到端链路

```
┌─ 编译期 ────────────────────────────────────────────────────────────────┐
│                                                                         │
│  @dialect(name="tops", library="efshmem", file="x.tops",                │
│           extern_func_name="foo", deferred=True)                        │
│      │ import 时                                                         │
│      ▼                                                                  │
│  TOPSJITFunction.__init__            tops/runtime.py:103-131             │
│      ├─ enable_efshmem_device_bc(True)        → 全局开关                 │
│      ├─ extra_flags = -I$EFSHMEM_HOME/include                           │
│      └─ cache_key 纳入 library/arch/flags/源码                            │
│                                                                         │
│  tle_raw.call(foo, ...)              language/raw/core.py:70-90          │
│      ├─ mark_kernel_init_hook(...)   → module attr                      │
│      │     "tle.raw.kernel_init_hooks" = "efshmem_cumodule_init"        │
│      └─ deferred → register_pending_source + dsl_region.deferred        │
│                                                                         │
│  Triton 编译管线 ttir → ttgir → gcuir → llir                            │
│      ├─ make_ttir:  attr → metadata['kernel_init_hooks']  compiler.py:136 │
│      ├─ deferred .tops: topscc --device-only -emit-llvm  runtime.py:216  │
│      └─ make_llir:  extern_libs → --gcu-attach-target ... l=<bc>        │
│                       compiler.py:323                                    │
│                              │                                          │
│                              ▼ 工具链 llvm-link --only-needed <bc>       │
│                         libefshmem_device.bc 解析 efshmem_* 符号         │
└─────────────────────────────────────────────────────────────────────────┘

┌─ 运行期（host） ────────────────────────────────────────────────────────┐
│                                                                         │
│  torchrun → init_torch_distributed()          efshmem/utils.py:403      │
│      ├─ 探测 libefml.so → cpu:gloo,gcu:eccl，否则 gloo                   │
│      └─ resolve_gcu_device(local_rank)（处理一卡多 PE / MPG）            │
│                                                                         │
│  load_common_host()                           efshmem/utils.py:284      │
│      └─ g++ -shared -fPIC → ~/.triton/cache/.../common-host.so          │
│           链接 -l:libefshmem_host.so -ltopsrt                            │
│                                                                         │
│  init_efshmem_by_torch_pg()                   efshmem/utils.py:502      │
│      ├─ rank0: efshmemx_get_uniqueid → uid bytes                        │
│      ├─ broadcast_object_list(uid)                                      │
│      └─ 每 rank: topsSetDevice → efshmemx_set_attr_uniqueid_args         │
│                  → efshmemx_hostlib_init_attr(INIT_WITH_UNIQUEID)       │
│                                                                         │
│  用户 host shim: efshmem_malloc / calloc / ptr / team                   │
│                                                                         │
│  第一次 launch（触发编译 → load_binary → kernel.module）                 │
│      └─ run_kernel_init_hooks(kernel)         jit.py:900-918            │
│            └─ efshmemx_cumodule_init(kernel.module)  utils.py:308-320   │
│                                                                         │
│  … kernel 运行 …                                                        │
│                                                                         │
│  efshmemx_hostlib_finalize()                  common-host.cc:86         │
└─────────────────────────────────────────────────────────────────────────┘
```

---

## 3. 四个机制逐项对照

### A. device 源码 → LLVM IR → 内联进 Triton module

| | CUDA / NVSHMEM | TOPS / efshmem |
|---|---|---|
| 编译器 | clang ≥ 20 | topscc |
| 命令 | `clang -x cuda --cuda-device-only -emit-llvm -S` | `topscc -x c++ --device-only -emit-llvm -S --target=dtu-enflame-tops--<arch> --gcu-arch=<arch>` |
| 旧工具链 | — | 自动探测，退化为 `-x tops --cuda-device-only --cuda-gpu-arch=<arch>`（`runtime.py:158-214`） |
| 入口 | `make_llvm()` → `parse_llvm_ir()` → `create_tle_raw_region_by_llvm_func()` | 同一套接口（`TOPSJITFunction` 继承 `RawJITFunction`） |
| 设备函数写法 | `extern "C" __device__` 前向声明，不 include 头文件 | 相同，且因为公开头缺 `*_block` 声明，必须手写 |

要点：

- `.tops` 里**不要 include `<efshmem.h>`**。只写 `extern "C" __device__` 声明，让符号保持 external、无定义，留给 bitcode 链接。这样也避开了 topscc 对 efshmem 头文件宏环境的依赖。
- 函数名必须与 `extern_func_name` 一致（`extern "C"` 关闭 C++ name mangling）。该名字还用于 alias 推导：决定哪些参数是 in/out（`output_indices`）。
- 指针参数用 `__attribute__((address_space(1)))` 标注 global 地址空间。
- `deferred=True` 时不在 trace 阶段编译，只登记源码，等 GCU 编译期由 `tle_dslregion_inline` 落进去；eager 模式则当场编译成 IR 塞进 ttir。两种模式在 TOPS 侧都支持，4 个用例里两种都有使用。

### B. device bitcode 链接

| | CUDA / NVSHMEM | TOPS / efshmem |
|---|---|---|
| 开关 | `enable_nvshmem_device_bc(True)` | `enable_efshmem_device_bc(True)`（`runtime.py:44-60`） |
| 解析 | `$NVSHMEM_HOME/lib/libnvshmem_device.bc`，否则按 SM 降级 `_sm_{90,89,...}.bc` | `$EFSHMEM_HOME/lib/libefshmem_device.bc`（efshmem 只有统一包） |
| 注入 | `CUDAOptions.extern_libs["libnvshmem_device"]` | `GCUOptions.extern_libs["libefshmem_device"]`（`compiler.py:638-653`） |
| 真正链接 | `llvm.link_extern_libs(mod, paths)` | `--gcu-attach-target=arch=<arch> l=<bc>` → 工具链 `-link-bc` → `llvm-link --only-needed` |
| 兜底 | knob `NVSHMEM_HOME` | `EFSHMEM_LIBDEVICE_PATH` / `NVSHMEM_LIBDEVICE_PATH`（仅作逃生口） |

`--only-needed` 很关键：38MB 的 `libefshmem_device.bc` 只会把实际引用到的符号链进 kernel，不会把整个库塞进每个 module。

⚠️ GCU 后端目前**没有**把 `extern_libs` 纳入 kernel 缓存 hash（`compiler.py:662` 的 `hash_dict["extern_libs"]` 是注释掉的）。
CUDA 侧有这一步（wiki §2.4）。后果：原地升级 efshmem 的 `.bc` 不会让旧 kernel 缓存失效。建议后续补齐。

### C. cumodule 初始化

这是两边差异最大、也是 TOPS 侧做得更干净的一环。

**CUDA**：`nvshmemx_cumodule_init(CUmodule)` 注册到**全局** `knobs.runtime.jit_post_compile_hook`，
一旦某个 `@dialect(library="nvshmem")` 被 import，之后编译的**所有** kernel（哪怕与 nvshmem 无关）都会走一遍。
Wiki §3.4 也把这个行为标成了注意点。

**TOPS**：改成**按 kernel 打标**：

```
tle_raw.call()  → TOPSJITFunction.mark_kernel_init_hook()      tops/runtime.py:144-156
                → module attr "tle.raw.kernel_init_hooks"
                → GCU make_ttir 拷进 metadata                  compiler.py:136-140
                → jit.py 编译后 run_kernel_init_hooks(kernel)   jit.py:900-918
                → _initialize_efshmem_cumodule(kernel)          utils.py:316-320
                     kernel._init_handles()
                     efshmemx_cumodule_init(kernel.module)
```

好处：只有真正用了 efshmem 的 kernel 才注册，不会误伤普通 kernel;并且多 hook 名称可以用逗号分隔共存。

一个实现上的耦合：hook 注册表 `_KERNEL_INIT_HOOKS` 放在 `cuda/runtime.py` 里，
因为 `triton/runtime/jit.py` 在所有后端上统一从那里 import。TOPS 的 `register_efshmem_cumodule_init_hook()`
因此也是 import CUDA 模块拿注册表（`utils.py:322-339`）。注册表本身是后端无关的（由 kernel metadata 驱动）。

### D. host bootstrap

| | CUDA / NVSHMEM | TOPS / efshmem |
|---|---|---|
| 编译器 | nvcc | g++ / c++（`EFSHMEM_HOST_CC` 可覆盖） |
| 关键 flag | `-shared -fPIC -rdc=true -arch=sm_XX` | `-shared -fPIC`（**不需要 rdc**） |
| 链接 | `-l:libnvshmem_host.so -lnvshmem_device -lcuda` | `-l:libefshmem_host.so -ltopsrt` |
| init 入口 | `nvshmemx_init_attr(...)` | `efshmemx_hostlib_init_attr(...)` |
| finalize | `nvshmem_finalize()` | `efshmemx_hostlib_finalize()` |
| 缓存 key | `sha256(源码 + arch)` | `sha256(源码 + 编译器 + EFSHMEM_HOME + CAPS_PATH + include dir)` |

为什么 TOPS 版**故意**用 `*_hostlib_*`：

1. `efshmemx_hostlib_init_attr` 是 `libefshmem_host.so` 里真实导出的符号；而 `efshmemx_init_attr` 是 static inline，内部会调 `efshmemi_init_thread`。
2. `efshmemi_init_thread` 在 `libefshmem_device.a` 里，和 device fatbin 引用绑在一起。链它就得走 `--tops-link` 的 host 链接流程，host shim 不再是普通 `.so`。
3. 走 hostlib 入口后，host 侧**只需要** `libefshmem_host.so`，shim 与架构无关，也不需要 `-rdc`。
4. 设备那一半由 `efshmemx_cumodule_init()` 在 kernel 加载后补完（机制 C）。

> 历史坑：efshmem 自己的 `src/device/init/init_device.tops` 里 `topsGetSymbolAddress` 用了 `&symbol` 形式，
> 命中 C++ 重载陷阱（`tops_runtime.h` 的模板重载已经会再取一次地址），会报 `topsErrorInvalidSymbol (13)`。
> 当前方案绕开了这条路径；如果以后改回 `efshmemx_init_attr`，这个错误会重新出现。

---

## 4. Host 初始化时序细节

### 4.1 torch.distributed 后端选择

efshmem 本身不提供 bootstrap，uniqueid 必须走 out-of-band 通道。这里复用 torch.distributed：

- 默认 `cpu:gloo,gcu:eccl`（ECCL 提供 GCU 侧集合通信）；`libefml.so` 加载失败则退 `gloo`。
- 一卡多 PE（MPG）时 ECCL 会 `ecclInvalidUsage`，所以 `world_size > device_count` 强制 `gloo`。
- 控制面只做一次 ~1KB 的 uid 广播，CPU 侧 gloo 足够；数据面完全走 efshmem。

### 4.2 PE → device 映射

NVSHMEM CUDA 例子里一个 PE 对应一张卡，所以可以 `cudaSetDevice(mype_in_node)`。
efshmem 支持一卡多 PE，`mype` **不是** device index，`topsSetDevice(mype)` 会越界。
`resolve_gcu_device()`（`utils.py:352-380`）复刻了 efshmem `init.tops` 的映射：

```
if (dev_count > 1 && mype_node >= 0)
    device = mype_node / ceil(npes_node / dev_count)
else
    device = 0
```

单卡时所有 PE 都落在 device 0。

### 4.3 初始化不是"一步到位"

```
load_common_host()          → .so 可用，但 efshmem 还没起来
init_efshmem_by_torch_pg()  → host 半初始化（uniqueid + hostlib_init_attr）
用户 host shim              → efshmem_malloc 成功（对称堆已建立）
kernel 首次加载             → efshmemx_cumodule_init(module)（device 半初始化）
```

所以 01 用例里 `load_common_host()` 之后才 `load_host()`，顺序不能反。

---

## 5. 设备侧 API 与通信语义

| API | 侧 | 语义 | 备注 |
|---|---|---|---|
| `efshmem_my_pe` / `efshmem_n_pes` | host+device | 全局 PE id / 总数 | |
| `efshmem_team_my_pe(EFSHMEMX_TEAM_NODE)` | host | 节点内 PE id | 02 用 |
| `efshmem_malloc` / `efshmem_calloc` / `efshmem_free` | host | 对称堆 | 所有可被 RMA 访问的内存都必须来自这里 |
| `efshmem_ptr(ptr, pe)` | host | 对称地址 → 对端地址 | **跨节点返回 NULL** |
| `efshmem_int_p(dest, val, pe)` | device | 单值 put | 01 用 |
| `efshmem_signal_wait_until(addr, cmp, val)` | device | 自旋等待 | `EFSHMEM_CMP_GE=5` |
| `efshmemx_putmem_signal_block(dest, src, n, sig, v, op, pe)` | device | **block 级** put + signal | 跨节点主力；`EFSHMEM_SIGNAL_SET=9` |
| `efshmemx_barrier_all_on_stream(stream)` | host | 流序 barrier | |
| `efshmemx_signal_wait_until_on_stream(...)` | host | 流序等待 | |
| `efshmemx_signal_op_on_stream(sig, v, op, pe, stream)` | host | 流序本地信号写 | 替代 CUDA 的 `cuStreamWriteValue64` |

**intra vs inter 的分界线**：`efshmem_ptr` 只能用于同节点；跨节点必须用 `pe` 参数让运行时做地址翻译（设备侧 RMA）。
这条约束直接决定了 02/03 的算法形态（见 §7）。

---

## 6. ★ GCU SIMD 模型：一个 warp 只有一条线程

### 6.1 证据

| 事实 | 位置 |
|---|---|
| gcu300/400 的 Triton layout `threads-per-warp` 默认为 **1** | `third_party/enflame/backend/compiler.py:541`，传入 `...=num_warps, options.warp_size, ...`（`:176/222/248`） |
| gcu400 `num_warps` 上限 **4** | `compiler.py:586-592` |
| launcher：`l_config.blockDim = dim3(1,1,1)`，再用 `topsLaunchAttributeThreadDimension` 把 `threadDim.x` 设成 `num_warps` | `third_party/enflame/backend/backend.py:433/439/445/461/465` |
| Triton 的 `gpu.thread_id` → `tops_get_thread_id`，gcu4xx 上返回 **`subThreadIdx.x`** | `kurama/gcu_compiler/kernels/builtins_gcu4xx_base.h.inc:36` |
| `gpu.block_id` → `tops_get_global_block_id` = `blockDim.x * blockIdx.x + threadIdx.x` | `builtins_gcu4xx_base.h.inc:70-74` |
| `gpu.barrier` → `tops_syncsubthreads` | `kurama/gcu_compiler/lib/Conversion/GPUToGCU/LowerGpuOpsToGCUOps.cpp:5564` |
| gcu500 切换为 SIMT，`warp_size=128` | `compiler.py:602` |

即 GCU400 上一个 block 只有 **1 个 hardware thread**（`blockDim.x == 1`、`threadIdx.x == 0`），
这个 hardware thread 拥有 `threadDim.x == num_warps` 个 **sub-thread**（SIMD 上下文）。
**Triton 侧的"线程"/`thread_id` 就是 `subThreadIdx`**，全局线程号是
`(blockDim.x * blockIdx.x + threadIdx.x) * threadDim.x + subThreadIdx.x`
（`blockDim.x == 1` 时即 `blockIdx.x * threadDim.x + subThreadIdx.x`）。
SIMD 宽度体现在 layout 的 `sizePerThread` / `vector_length`（gcu400 为 2048）上，
而不是像 CUDA 那样"32 条 lane 同属一个 warp"。

> 注意 Python 侧 `target.warp_size` 是另一个量（`driver.get_warp_size()`：gcu300=12 / gcu400=8 / gcu500=128），
> README 里"gcu400 实测 6"也是这个值的历史观测。它只是测试里用来估算块大小的布局参数，
> **既不是 blockDim 也不是 threadDim**。真实线程数看 launcher 的 `threadDim.x = num_warps`。

### 6.2 直接后果

1. **没有 lane 级原语**
   `shfl.sync` / `ballot` / `__syncwarp` / `multimem.*` 都没有对应物。
   → 02 的 warp-shuffle swizzle 直接删掉（它只影响缓存局部性，不影响正确性，旋转映射仍是双射）；
   → 03 的 `--use-multimem` 整条路径不移植；release/acquire 用 `efshmem_fence()`（02/03）
     或 `__fence_device_memory()`（04）+ volatile。

2. **`threadIdx.x` 恒为 0，并行度在 `subThreadIdx.x`**
   `blockDim.x == 1`、`threadIdx.x == 0`；一个 block 的可并行单元是
   `subThreadIdx.x ∈ [0, threadDim.x)`，而 `threadDim.x == num_warps`（gcu400 ≤ 4）。
   所以 CUDA 原例的 `if (threadIdx.x < world_size)` 在 GCU 上恒真、且永远只处理 peer 0。
   → 已修复：02/03/04 全部改用 `subThreadIdx.x`；03 的 `ar_wait_tile_ready` 和
     04 的 `barrier_start/end` 改成按 `threadDim.x` 跨步：
     ```cpp
     for (int p = subThreadIdx.x; p < world_size; p += threadDim.x) { ... wait peer p ... }
     ```
     这样 world_size=6/8 而 num_warps=4 时每个 peer 仍会被等到；
     03 里 `peer_ready_ptrs[p]` 和 `slot = peer_ready + p * num_tiles + tile_id`
     的下标也要用循环变量 `p`，不能再用线程号。

3. **块级原语才是主力**
   `efshmemx_putmem_signal_block` 是 block-collective：所有线程参与，一次把一段数据推到对端并置信号。
   在 1 个 hardware thread / num_warps 个 sub-thread 的 block 上，这比"每线程负责一个 peer"的 CUDA 写法更自然。

4. **并行度来源改变**
   CUDA 例子靠 `512 threads × blocks` 铺开元素；
   GCU 上靠 `blocks × num_warps × vector_length(lane)`，而 TLE 的 tensor 部分（GEMM）由 Triton layout 自动向量化。
   移植时 `num_warps` 普遍从 32 降到 4，但总吞吐由向量宽度补回来。

5. **同步要用 `__syncsubthreads()`，不是 `__syncthreads()`**
   `gpu.barrier` 在 gcu4xx 上 lower 成 `tops_syncsubthreads`，源码对应 `__syncsubthreads()`。
   实测这个 topscc 版本里两者都生成 `get_spr_barrier + sync_subthreads_check + tcle.wait`
   同一套序列，所以本次替换**不改变当前 codegen**；但源码语义对齐到 sub-thread 模型，
   换 gcu500 / 新工具链时不会踩 `__syncthreads` 的 hardware-thread 语义。
   参与同步的 sub-thread 最多 num_warps 条，barrier 很轻；反过来，指望用大量线程掩盖延迟的写法
   （如 04 的 512 线程）需要重新设计成持久化 block + 循环。

6. **fp16/bf16 的坑**
   `<tops/ef_fp16.h>` 会拖进 `__efvm_*` 设备运行时内建，deferred `.tops` 链接不了。
   → 04 用软件位运算做 half/bf16 的转换与打包。

7. **gcu500 不是同一个模型**
   gcu500 是 SIMT（warp=128 线程），同一份 `.tops` 在 gcu500 上更接近 CUDA 语义。
   这意味着 `subThreadIdx.x`（gcu400）和 `threadIdx.x`（gcu500）的语义不同，移植时要按架构显式选择，
   而不是写死某一种。

8. **`__threadfence_system()` 在 gcu400 上不可用**
   `__tops_sync.h:105-107` 直接展开成 `__tops_assert(0 && "not implemented")`。
   编译出来的 IR 是"能力检查 + printf + abort"，而且 **abort 之后的代码会变成 dead code**
   （实测 `ready[rank]=1` 没有前驱 block），上卡必然出错。
   可用的替代：

   | API | gcu400 实现 | 适用 |
   |---|---|---|
   | `efshmem_fence()` | 传输层 fence（IBGDA/RDMA）+ `llvm.tcle.fence` | 02/03（已链 efshmem，跨节点需要传输层 ordering） |
   | `__fence_device_memory()` | `barrier(0xd8)`（L3） | 04（纯 IPC，不链 efshmem）；ECCL 的 `barrierL3()` 同款 |
   | `__fence_shared_memory()` / `__fence_local_memory()` | `0xd4` / `0xd2` | scope 不对，别用 |
   | `__threadfence()` / `__threadfence_block()` / `__fence_global_memory()` | 同样 not supported | — |

   release 用法是 `fence(); store;`，acquire 是 `load; fence();`（04 的
   `store_flag_release` / `load_flag_acquire` 已按此实现）。`efshmem_quiet()` 也能用，
   但它会等待本 PE 所有未完成的 RMA，语义比需要的强。

---

## 7. 四个用例的移植方式

| 用例 | CUDA 原例 | efshmem 移植 | 关键决策 |
|---|---|---|---|
| 01 simple-shift | 每 PE `nvshmem_int_p` 给右邻 | 同名 API，`num_warps=1`，无线程守卫 | 单 PE 时是自发送，只验证链路 |
| 02 allgather-GEMM | intra：cp_engine 拉取；inter：设备 push + 节点内扇出 | 同结构；intra 用 `efshmem_ptr` + `topsMemcpyAsync`；inter 用 `putmem_signal_block` | 去掉 warp swizzle；`num_warps 32→4`；copy/signal 下沉到 host shim |
| 03 gemm-allreduce (intra) | peer 指针直接读 + multimem 变体 | 只保留 peer 指针路径 | `efshmem_ptr` 跨节点返回 NULL，所以**只能 intra**；multimem 删除；peer 指针表必须按 `int32[2n]` (lo, hi) 打包（见 §11.8） |
| 03 gemm-allreduce (inter) | — | 方案 A：每 rank 把完整部分和推到每个 peer 的 `slots[rank]`，等齐信号本地求和 | 全程不碰 `efshmem_ptr`；代价是每 PE 需要 `npes × M × N` 对称内存 |
| 04 IPC allreduce | vLLM 风格 oneshot/twoshot | `topsIpc*` 机械替换；控制面纯 gloo | 块大小 512 → `NUM_WARPS × target.warp_size`；`MAX_BLOCKS=36` 与 `Signal` 结构体保持一致 |

02 的 inter 路径值得单独记住：

```
设备侧 putmem_signal_block: 本 rank 段 → 其它节点的 workspace（带 signal）
节点内:                      efshmem_ptr 拿对端 workspace → topsMemcpyAsync 扇出
                             + efshmemx_signal_op_on_stream 置本地信号
consumer:                    efshmemx_signal_wait_until_on_stream 等齐后消费
```

这样"跨节点只走 RMA、节点内才用 peer 指针"的边界非常清晰。

---

## 8. 缓存与可复现性

| 缓存 | key 组成 | 是否覆盖 efshmem 版本 |
|---|---|---|
| Triton kernel | `TOPSJITFunction.cache_key`：dialect/函数名/arch/library/flags/`.tops` 源码（`runtime.py:133-142`） | ❌（`.bc` 路径与内容都不在 key 里，且 GCU 后端 `extern_libs` hash 被注释） |
| host shim | `sha256(源码 + 编译器 + EFSHMEM_HOME + CAPS_PATH + include dir)`（`utils.py:241-244`） | ❌（只哈希路径，不哈希库内容） |
| TLE raw source | 源码文本 + 函数名（`source_store.py`） | ✅ 改 `.tops` 会失效 |

实践建议：
- 改 `.tops`、改编译 flag → 自动重编；
- 换 efshmem 安装/升级 `.bc` → 手动清 `~/.triton/cache`（或后续把 extern_lib 的 `file_hash` 加回 key）。

---

## 9. 与 Wiki 旧方案的差异

Wiki 第六章记录的是早期设计，落地版本改了几处：

| 项 | Wiki 旧方案 | 当前实现 | 原因 |
|---|---|---|---|
| host shim | `common-host.tops`，topscc 编 | `common-host.cc`，g++ 编 | host 侧不需要 device 工具链；普通 `.so` 更简单 |
| init 入口 | 未定 | `efshmemx_hostlib_init_attr` | 绕开 `libefshmem_device.a` + device fatbin |
| 开关 | `knobs.enflame` | 环境变量 `EFSHMEM_HOME` 等 | 不新增 knob 面 |
| cumodule hook | 全局 `jit_post_compile_hook`，用 extern_libs 做闸门 | 按 kernel 的 module attr + metadata | 避免误伤无关 kernel |
| 缓存 key | `cache_key.py` 加 library/arch | `TOPSJITFunction.cache_key` 直接覆盖 | 更局部 |
| 用例 | 只有 01 | 01/02/03-intra/03-inter/04 | 覆盖 AG、AR、IPC |

Wiki §2/§3 对 CUDA 侧的机制拆解（四个机制、`--only-needed`、host 编译链路）与当前 TOPS 实现仍然一一对应，可以直接当背景材料看。

---

## 10. 环境变量与运行

| 变量 | 作用 | 默认 |
|---|---|---|
| `EFSHMEM_HOME` / `NVSHMEM_HOME` | efshmem 安装前缀（可指向 build tree 的 `src/`） | 必填 |
| `EFSHMEM_LIBDEVICE_PATH` | 覆盖 device `.bc` 路径 | `$EFSHMEM_HOME/lib/libefshmem_device.bc` |
| `EFSHMEM_HOST_CC` | host shim 编译器 | `$CXX` → g++ → c++ → clang++ |
| `EFSHMEM_TORCH_DIST_BACKEND` | 覆盖 PG 后端 | 自动探测 ECCL/gloo |
| `CAPS_PATH` / `TOPSCC` / `GCU_ARCH` / `TOPS_INCLUDE_DIR` | TOPS 工具链定位 | `/opt/tops`、`topscc`、`gcu400` |

```bash
export EFSHMEM_HOME=/path/to/efshmem
export EFSHMEM_LIBDEVICE_PATH=$EFSHMEM_HOME/lib/libefshmem_device.bc

# 单机 2 PE
torchrun --nnodes=1 --nproc_per_node=2 --master_addr=localhost --master_port=8344 \
  third_party/enflame/python/test/tle/raw/tops/efshmem/01-efshmem-simple-shift.py
```

跨机（73 为 master，两机各 1 PE）时按 README 的 `--rdzv_backend=static` 写法；注意设 `GLOO_SOCKET_IFNAME` / `TP_SOCKET_IFNAME`。

---

## 11. 已知问题 / 待办

1. ~~**`world_size > num_warps` 的 peer 守卫**~~（已修，2026-10-22）：03 的 `ar_wait_tile_ready`、04 的 `barrier_*` 已改成按 `threadDim.x` 跨步循环，索引统一用循环变量 `peer`；02/03/04 的 `threadIdx.x` 已全部迁移到 `subThreadIdx.x`，`blockDim.x` 迁移到 `threadDim.x`，`__syncthreads()` 迁移到 `__syncsubthreads()`。
2. **03/04 尚未上卡运行**：README 记录 02/03 "已移植，尚未编译/运行"，04 "已通过编译/加载，未上卡"。
3. **extern_libs 不进 GCU kernel 缓存 hash**（`compiler.py:662`）：升级 efshmem 后可能拿到旧 kernel。
4. **efshmem 未安装时静默降级**：`get_efshmem_extern_libs()` 找不到 home 时返回 `{}`，最终表现为链接期符号未解析，而不是编译期的明确报错。建议在 `enable_efshmem_device_bc(True)` 时就校验 home。
5. **efshmem 自身的 `topsGetSymbolAddress` 重载陷阱**：走 `hostlib` 入口已绕开；若升级 efshmem 后发现 `topsErrorInvalidSymbol (13)`，先查这一点。
6. **gcu400 (SIMD) vs gcu500 (SIMT) 行为差异**：gcu400 用 `subThreadIdx.x` + `threadDim.x`（`threadIdx.x` 恒 0、`blockDim.x` 恒 1），gcu500 是 SIMT，语义更接近 CUDA 的 `threadIdx.x`/`blockDim.x`；跨架构验证时要按目标架构选择，不能写死。
7. ~~**04 的 `threads_per_block` 估算**~~（已修，2026-10-22）：已改成 `threads_per_block = NUM_WARPS`，与 launcher 的 `threadDim.x` 一致。
8. **设备指针不能放进 `torch.uint64` / `torch.int64` 张量**（2026-10-29 定位）：GCU 没有 64 位整型 tensor 支持，torch 只给一条
   `UserWarning: GCU not support UInt64 use UInt32 replace` 就**静默截断**。把 `efshmem_ptr` 的结果直接建 uint64 张量传进 kernel，
   设备拿到的是低 32 位地址，解引用会触发
   `VM Window error / MMU invalid window → RAS → FLR 复位`（dmesg 里的 `Address Map: error address` 就是截断后的地址），
   复位会把**所有**正在用卡的进程一起 SIGKILL/SIGABRT，看起来像"某个 rank 卡在编译"。
   正确做法见 04 的 `_pack_pointer_table()`：host 侧用 int64 精确打包，`view(torch.int32)` 成 `int32[2n]` (lo, hi) 再拷到设备，
   设备侧/Triton 侧再用 `lo | (hi << 32)` 还原。
   **注意 `TRITON_GCU_ENABLE_TORCH64_COMPATIBLE=1`（`_install_int64_downgrade`）救不了地址**：它在 kernel 启动时把
   int64/uint64 参数换成 32 位 view，但截断发生在**建张量时**，高位已经丢了，实测开启前后 kernel 看到的都是 `0x41d00e00`。
   它只对"值放得进 int32"的索引类张量有意义。真正保留 64 位的是 `TORCH_GCU_ENABLE_INT64_AND_UINT64=1`
   （`is_gcu_narrowed=False`，实测 host/kernel 都能拿到完整 `0x460341d00e00`），但它是全局开关、必须每个进程都设，
   忘设的后果是设备 FLR 复位而不是报错，所以测试里仍用打包方案。
   另一个同类坑：03 的 consumer 等的是「每个 peer 的 ready 地址表」，不是 flag 数组本身——把 flag 数组传进
   `ar_wait_tile_ready` 会让设备把 epoch 值当地址用（CUDA 原版有 `create_peer_pointer_table(host, ready_ptr, ...)`，移植时漏了）。
9. **跨卡 IPC 的前提条件**（2026-10-29 定位）：GCU 驱动**支持**跨卡
   `topsIpcOpenMemHandle`，但需要两个条件同时满足：
   1. 被导出的内存必须由 `topsExtMallocWithFlags(&p, bytes, topsMallocHostAccessable)` 分配
      （efshmem 的对称堆就是这么分配的，`mem_heap.cpp:327`）。普通 `topsMalloc` 的内存在
      别的卡上打开会报 `IpcOpenMemHandle Out of Memory` / `Cannot attach IPC handle`，
      先 `topsDeviceEnablePeerAccess` 也没用；打开成功的标志是对返回指针调用
      `topsPointerGetAttributes` 得到 `type=device`（否则是 `unregistered`，设备不可用）。
   2. 跨 PE 的 flag barrier 必须用 release/acquire 语义，**不能**用纯 volatile。04 收尾的
      `barrier_end<..., FinalSync=true>` 原先走 volatile store/load，等待方会读到 peer 经 PCIe
      写来的陈旧缓存行，少数 block 永远自旋（实测 48 个 block 里 rank1 的 block 3、13），
      kernel 不退场，后续 D2H `output.cpu()` 就永久卡在 `iefdrvMemcpyAsync`。改成
      `store_flag_release` / `load_flag_acquire`（`0xd8` L3 barrier）后，24/36/64 个 block
      均稳定通过；`barrier_start` 也一并统一，它原先用同样的 volatile 组合，只是没暴露。排错手法：`CAPS_LOG_LEVEL=10` 看 runtime log 定位到卡在 D2H，
      再在 kernel 里加 per-block `__builtin_printf` 找出没退出的 block。
   > 排错提醒：用 ctypes 传 `topsIpcMemHandle_t`（64 字节、按值）时，
   > `bytes(c_char * 64)` **会在第一个 NUL 处截断**，对端拿到的 handle 只剩 4 字节，
   > 表现就是"open 返回 0 但映射 unregistered"。用 `c_ubyte * 64` + `memmove` 才是完整的。

---

## 12. 文件清单

设备/主机代码与驱动：

```
python/triton/experimental/tle/raw/tops/efshmem/
├── __init__.py             包说明
├── utils.py                home 解析、host shim 编译缓存、torch PG 初始化、
│                           cumodule hook、tensor 视图、perf 打印
└── common-host.cc          uniqueid / init / finalize 的 C shim

python/triton/experimental/tle/raw/tops/runtime.py
                            TOPSJITFunction：topscc 编译、cache_key、
                            efshmem 开关、kernel init hook 打标

third_party/enflame/backend/compiler.py
                            metadata['kernel_init_hooks']、efshmem extern_lib 注入

third_party/enflame/python/test/tle/raw/tops/efshmem/
├── 01-efshmem-simple-shift.{py,tops,-host.cc}
├── 02-ag-gemm.{py,device.tops,-host.cc}
├── 03-gemm-ar.{py,device.tops,-host.cc}         intra
├── 03-gemm-ar-inter.{py,device.tops,-host.cc}   inter（方案 A）
├── 04-ipc-allreduce.{py,device.tops,-host.cc}
└── README.md                                    移植取舍与运行方式
```
