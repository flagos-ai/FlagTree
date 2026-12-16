# PPU TLE-Lite 性能记录

优化迭代记录。基线数据采集于 2026-12-14，优化前。

## 1. 基线（优化前）

### 环境与配置

- 设备：4× PPU-ZW810E（96 GB HBM，64 SM/卡），使用 GPU 4,5,6,7
- 软件：PPU SDK 2.1.0 / Triton 3.6 / `FLAGTREE_BACKEND=ppu` / FlagCX PPU
- FlagCX：`FLAGCX_ADAPTOR=ppu`，`FLAGCX_P2P_TRANSPORT=accl`，
  `FLAGCX_P2P_BUFFER_SIZE=1048576`，`FLAGCX_P2P_CHUNK_SIZE=1048576`，
  `FLAGCX_VMM_ENABLE=0`
- 计时：CUDA event，5 次 warmup + 20 次采样，每个 sample 取 rank 最大值后取中位数
  （不刷 L2，与 tutorial 09 最终 benchmark 一致）
- 拓扑注意：ring 链路带宽对卡序敏感；先前在 1,3,4,5 和 4,5,6,7 上都观察到单条
  half-rate 链路（约 36 vs 72 GB/s）。下文均为 4,5,6,7 的结果。

复现命令（tutorial 09，前台完整流程，收窄候选以适配 10 min 窗口）：

```bash
CUDA_VISIBLE_DEVICES=4,5,6,7 PYTHONPATH=$PWD/python FLAGTREE_BACKEND=ppu \
FLAGCX_ADAPTOR=ppu FLAGCX_P2P_TRANSPORT=accl \
FLAGCX_P2P_BUFFER_SIZE=1048576 FLAGCX_P2P_CHUNK_SIZE=1048576 \
NNODES=1 NPROC_PER_NODE=4 \
TLE_BLOCK_SIZE_M=128 TLE_BLOCK_SIZE_N=256 TLE_BLOCK_SIZE_K=64 \
TLE_NUM_STAGES=3 TLE_NUM_WARPS=8 TLE_EPILOGUE_SUBTILE=0 \
TLE_GEMM_AUTOTUNE=0 TLE_GEMM_TOP_K=1 TLE_SMS_TOP_K=1 TLE_FINAL_TOP_K=1 \
TLE_AUTOTUNE_CANDIDATES=8:2 TLE_AUTOTUNE_WARMUP=1 TLE_AUTOTUNE_ITERS=2 \
TLE_FINAL_WARMUP=3 TLE_FINAL_ITERS=10 \
TLE_AUTOTUNE_CLEAR_L2=0 TLE_FINAL_CLEAR_L2=0 \
bash python/tutorials/tle/09-inter-node-gemm-reduce-scatter.sh \
  --M 2048 --N 4096 --K 16384 --dtype bf16
```

### 1.1 Tutorial 09 端到端（非 TMA 路径）

shape：M=2048, N=4096, K=16384, dtype=bf16, world=4, local_K=4096

| 项目 | 值 |
|---|---|
| GEMM config | `BLOCK_M=128, BLOCK_N=256, BLOCK_K=64, GROUP_M=8, num_warps=8, num_stages=3, epilogue_subtile=False` |
| SMS budget | `gemm=56, scatter=8, reduction=2, p2p=1, sync=0` |
| RS config | `BLOCK_M=128, BLOCK_N=64, num_warps=4` |
| TLE median | **1.543 ms** |
| Torch median | **0.701 ms** |
| speedup | **0.45x** |

所有 correctness 阶段（initial / post-rerank / post-torch）PASSED。

### 1.2 GEMM / RS 拆分（同配置）

| 项目 | TLE | Torch | speedup | 绝对差距 |
|---|---|---|---|---|
| GEMM only | 1.152 ms | 0.600 ms | 0.52x | 0.552 ms |
| RS only | 0.515 ms | 0.152 ms | 0.30x | 0.363 ms |
| GEMM+RS 端到端 | 1.548 ms | 0.714 ms | 0.46x | 0.833 ms |
| GEMM+RS 串行之和 | 1.668 ms | 0.752 ms | — | TLE overlap 节省 0.120 ms |

- GEMM 贡献约 66% 的端到端差距；RS 相对加速比更低（0.30x），贡献约 44%，
  TLE 的 GEMM/RS overlap 抵消约 0.12 ms。
- 联合配置中 RS 只分到 `scatter=8/reduction=2` 个 SM。

### 1.3 Tutorial 08 单独 RS（`SHAPES=2048x4096`, bf16, world=4）

最佳配置：`BLOCK_M=128, BLOCK_N=64, num_warps=4, num_scatter_sms=59, num_reduction_sms=4`

| 项目 | 值 |
|---|---|
| TLE median | 0.423 ms |
| Torch median | 0.139 ms |
| speedup | 0.33x |

### 1.4 TLE-Lite 原语基准（`bench_tle_distributed.py`，4 卡，GPU 4,5,6,7）

| 原语 | 结果（64 MiB 稳态） |
|---|---|
| remote read（device space, ring） | 每卡 71.4 GB/s，各卡之和 250.7 GB/s，wall 聚合 144.4 GB/s |
| remote write（device space, ring + barrier） | 每卡 32.9 GB/s，合计 131.5 GB/s |
| local copy（参考） | 每卡 562 GB/s |
| signal/wait ping-pong | 3.07 us/round |
| device barrier | 1.86 us |
| world barrier（单机 4 rank） | 2.70 us |
| signal payload（1 CTA） | 1 MiB 约 7.2 GB/s/卡（wall 21.6 GB/s） |

关键观察：PPU 上 remote read 带宽约为 remote write 的 2 倍；当前 RS 采用
push（remote write）scatter，可能成为 RS 的主要瓶颈。

## 2. 优化记录（2026-12-14）

### 2.1 算子/配置改动

1. **LDS GEMM 内核**（`09-inter-node-gemm-reduce-scatter.py`）
   - 将 flat persistent loop（`k_tile`/`tile_id` 条件分支混在单循环内）改为嵌套
     `for tile_id ...: for k ...:`，让 Triton 能对 K 循环做 software pipelining。
   - 修正非 TMA 路径的 shared-memory 估算：输出 tile 在寄存器中，不再计入
     shared memory，允许 `stages=4/5/6`。
   - PPU/LDS 默认配置改为 `64×128×32, GROUP_M=4, warps=4, stages=4`。
   - 为 LDS 路径增加独立 autotune 候选集（10 个实测配置）。
   - LDS 默认最小 GEMM SM 比例从 0.80 调到 0.75，给 scatter 留更多 SM。
2. **RS scatter 内核**（`08-inter-node-reduce-scatter.py`）
   - 原实现所有 CTA 依次写同一个目标 rank，3 条远端写链路串行。
   - 改为按 `pid % WORLD_SIZE` 将 CTA 分配到不同目标，实现多目标并行写。
   - 单节点（`nnodes==1`）ring reduce 直接写 `output`，去掉 final copy kernel。
3. **分布式函数级 autotuner 验证**
   - 使用 `flagtree.tune.autotune` + `autotune_pg=dist.group.WORLD` 对 10 个
     LDS GEMM 候选做联合调优（脚本 `/tmp/ppu_gemm_autotune.py`）。
   - 选中 `64×128×32, group_m=4, num_warps=4, num_stages=4`，与手扫一致，
     correctness 通过，结果写入 `/tmp/ppu_autotune_cache`。
   - 注意：autotune wrapper 每次调用仍会做 host 侧全组校验/缓存广播，实测在
     热路径上约 +2.7 ms host 开销；稳态复用时按 tutorial 05 的做法使用
     `tuned_fn.fn(..., **selected_cfg)`。

### 2.2 GEMM 配置扫描（GEMM-only，56 SM，4 卡）

| 配置 | 时间 |
|---|---|
| 基线 `128×256×64, warps=8, stages=3` | 1.152 ms |
| `64×128×64, warps=4, stages=4` | 1.062–1.079 ms |
| `64×128×32, warps=4, stages=4`（最优） | **0.984–0.987 ms** |
| `64×128×32, group_m=4, warps=4, stages=4` | 0.984 ms |
| `128×256×128, warps=8, stages=2` | 1.196 ms |
| `64×128×64, stages=5` | 1.709 ms（回退） |
| constexpr M/N/K 版本 | 1.21 ms（回退，过度展开/寄存器压力） |

### 2.3 RS 拆解（优化前 vs 优化后，4 卡）

| 组件 | 优化前 | 优化后 |
|---|---|---|
| scatter | 0.368 ms | 0.272 ms（8 CTA）/ **0.200 ms**（12 CTA） |
| ring reduce | 0.051 ms | 0.051 ms |
| final copy | 0.050 ms | 0（写入 output） |
| device barrier | 0.044 ms/次 | 0.044 ms/次 |

### 2.4 端到端与拆分（优化后，最终配置）

最终配置：GEMM `64×128×32, GROUP_M=4, warps=4, stages=4`；
SMS `gemm=54, scatter=10, reduction=2`；RS `BLOCK_M=256, BLOCK_N=128, warps=8`。

Tutorial 09 完整 autotune 流程：**TLE 1.202 ms，Torch 0.715 ms，speedup 0.59x**。

| 项目 | 基线 TLE | 优化后 TLE | Torch | speedup 基线→优化 |
|---|---|---|---|---|
| GEMM only | 1.152 ms | 1.030 ms | 0.604 ms | 0.52x → **0.59x** |
| RS only | 0.515 ms | 0.364 ms | 0.166 ms | 0.30x → **0.46x** |
| GEMM+RS 端到端 | 1.548 ms | 1.229 ms（tutorial 1.202） | 0.712 ms | 0.46x → **0.58–0.59x** |
| GEMM+RS 串行之和 | 1.668 ms | 1.393 ms | 0.770 ms | overlap 0.120 → 0.164 ms |

剩余差距：端到端差距 0.517 ms，其中 GEMM 差距 0.426 ms（约 82%），
RS 差距 0.197 ms（约 38%，两者部分被 overlap 抵消）。**GEMM 仍是主要瓶颈**，
下一步可继续做 GEMM 的更大范围函数级 autotune、向量化/对齐提示以及 tile 调度。

## 3. 第二轮优化（2026-12-15）

### 3.1 修复 scatter ready 轮询挂起

第一轮 interleaved scatter 把 `while tl.atomic_add(ready_ptr + target, 0,
sem="acquire", scope="gpu") == 0` 放到了 runtime `if my_step == step` 分支内。
在 4 卡重叠执行时，第 2 次调用会出现部分 rank 的 scatter 卡在等待循环里
（GEMM 已完成、ready flag 已为 1，但 scatter 无法退出），进而卡在
post-scatter device barrier。改用 volatile load 轮询：

- 等待循环：`while tl.load(ready_ptr + target, volatile=True) == 0: pass`
- scatter 读取 `gemm_out` 的 load 增加 `cache_modifier=".cg"`，确保跨 SM
  可见性。

验证：scatter=8 连续 5 次调用 + 每次改变输入值，全部 `correct=True`；
不再挂起，且减少了多线程 atomic 轮询的竞争开销。

### 3.2 scatter SM 预算扫描（`scatter=8..16`，GEMM config 固定）

| scatter SM | gemm SM | E2E | rs_only | speedup |
|---|---|---|---|---|
| 8 | 56 | 1.158 ms | 0.346 ms | 0.62x |
| 10 | 54 | **1.104 ms** | 0.422 ms | **0.65x** |
| 12 | 52 | 1.124 ms | 0.315 ms | 0.64x |
| 14 | 50 | 1.172 ms | 0.342 ms | 0.61x |
| 16 | 48 | 1.213 ms | 0.314 ms | 0.59x |

scatter=10（gemm=54）综合最好；scatter=12 单看 rs_only 更优，但 GEMM 少 2 个 SM
后 E2E 不占优。

### 3.3 E2E GEMM 配置扫描（scatter=10）

| GEMM config (BM,BN,BK,GM,warps,stages) | E2E | speedup |
|---|---|---|
| `64,128,32,4,4,4` | 1.152 ms | 0.63x |
| `64,128,64,4,4,4` | 1.203 ms | 0.60x |
| `64,128,32,8,4,5` | **1.116 ms** | **0.65x** |
| `64,256,64,8,4,3` | 1.359 ms | 0.53x |
| `128,256,64,8,8,3` | 1.474 ms | 0.49x |
| `128,256,128,8,8,2` | 1.405 ms | 0.52x |

### 3.4 E2E RS 配置扫描（GEMM `64,128,32,8,4,5`，scatter=10）

- 内置 5 个配置：`256×128 warps8` 最好（1.104 ms，0.65x）；其余 1.169–1.274 ms。
- 额外尝试：`512×128 warps8` 1.128 ms（与 256×128 基本持平）；
  `256×256` / `128×256` / `512×256` 均退化到 1.289–1.305 ms。

### 3.5 其他尝试（多无明显收益或回退）

| 方法 | 结果 |
|---|---|
| `tl.assume(K % 8 / N % 8 == 0)` 对齐提示 | GEMM 0.983 vs 0.984 ms（基本持平） |
| `tl.range(..., flatten=True)` 展平 tile+k 循环 | 0.977 vs 0.983 ms（小幅改善，保留） |
| M/N/K 改为 `tl.constexpr` | 1.21 ms（回退，已撤销） |
| `loop_unroll_factor=2` | 1.492 ms（回退，已撤销） |
| GEMM A/B load 用 `cache_modifier=".cg"` | 0.998 vs 0.983 ms（略慢，已撤销） |
| `num_warps=2` | 2.198 ms（回退） |
| `GROUP_M=2/4/8/16` | 0.981–0.985 ms（基本持平） |
| Pull-based RS（用 remote read 替代 push） | 1.44–2.3 ms（远慢于 push，放弃） |

### 3.6 第二轮最终结果

- PPU 默认 GEMM 配置更新为 `64×128×32, GROUP_M=8, warps=4, stages=5`。
- 最佳稳定 E2E 组合（warmup 5 / iters 20）：
  **TLE 1.115–1.117 ms vs Torch 0.713 ms，speedup 0.64x**。
- Tutorial 09 完整 autotune 流程实测（多次运行有波动）：
  **TLE 1.154–1.179 ms vs Torch 0.709 ms，speedup 0.60–0.61x**；
  RS search 在低采样数下会在 `128×64 warps4` 与 `256×128 warps8` 间波动。
- 对比基线：综合 speedup **0.46x → 0.60–0.64x**（约 +30–40%），
  其中 GEMM 单算子约 1.0 ms → 0.6x，RS 单算子约 0.32–0.42 ms → 0.4–0.5x。
- 剩余差距仍主要在 GEMM（~1.0 ms vs Torch 0.60 ms）；RS 仍约 2x Torch。

## 4. 第三轮优化（2026-12-16，单机 4 卡）

环境同上（GPU 4,5,6,7，Triton 3.6 / PPU SDK 2.1.0）。本轮仍只验证单机
4 卡；真机双节点 R4 仍无第二台主机，未测试。

### 4.1 GEMM：PPU AIU bulk tensor copy 路径

发现 PPU backend 会把 `tle.load(block_ptr, is_async=True)` 提升为
`ppu.cp.async.aiu.bulk.tensor`（AIU 2D 硬件块拷贝），而此前 GEMM 只走
`cp.async` 普通 load/store 路径（`_kernel_gemm_rs_producer_persistent_lds`）。

- 新增 `_kernel_gemm_rs_producer_aiu`（tutorial 09）：
  - 使用 `tl.make_block_ptr` + `tle.load(..., is_async=True)` 加载 A/B，
    A 为 `[M,K]` row-major，B 用逻辑 `[K,N]`、strides `(1,K)` 视图转置。
  - 改为 **非持久化 grid（每 tile 一个 CTA）**，让硬件调度器在每 SM 上
    同时驻留多个 CTA 隐藏拷贝/MMA 延迟；此前 persistent grid 固定
    `num_gemm_sms` 个 CTA，每 SM 仅约 1 个 CTA，成为主要瓶颈。
  - 输出 store 使用 `cache_modifier=".cg"`；新增 `aiu_available()` /
    `gemm_kernel_kind()` 自动选择路径，`TLE_USE_AIU=0` 可回退 LDS。
  - 默认配置改为 `64×256×64, GROUP_M=8, warps=8, stages=3`；
    `_GEMM_AUTOTUNE_AIU_CONFIGS` 提供 8 个 AIU 候选。
- 单卡 GEMM-only（M=2048, N=4096, local_K=4096, bf16）：
  - AIU 简单 grid 配置 `64×256×64, warps=8, stages=3`：**0.563–0.602 ms**；
    Torch `torch.matmul`：**0.574–0.577 ms**（单卡已基本持平）。
  - 对比 LDS 路径约 0.97–1.07 ms，提升约 1.7x。
  - 其他观察：`128×256/128×128` 等大 tile 偶发寄存器压力退化；
    warps=4 的 64×256 严重变慢；warp=16/stages=4 无明显收益；
    B 直接 load 成 `[BN,BK]` 再 `tl.dot(a, b.T)` 比逻辑转置视图慢约 3x。

### 4.2 RS scatter：远端 store 向量化

检查 scatter kernel LLIR 发现：对 `tle.remote` 返回的远端指针，编译器
不知道对齐信息，远端 `ppu.st.global` 全部退化为 **标量 b16 store**
（本地分支则已向量化），且插入了 `convert_layout` 和 8 KiB shared 暂存。

- 在满足 16B 对齐条件时给 `scatter_ptrs` 添加
  `tl.multiple_of(scatter_ptrs, [1, 16])`（条件：`N % (16/elem_size) == 0`、
  `BLOCK_N % vec == 0` 且通信 buffer 16B 对齐）：
  - 远端 store 全部变为 `ppu.st.global.v4.b32`（每线程 16B 向量写）；
  - 取消 load→store 的 `convert_layout`，scatter CTA shared 从 8 KiB 降为 0；
  - 不满足对齐时保持原标量路径（`VECTORIZE_REMOTE=False`）。
- `KERNEL_CONFIGS` 增加并置顶 `256×64, warps=8`（原 `256×64` 仅 warps4）；
  实测该配置在 E2E 中最稳定优于 `256×128 warps8` 与 `512×64 warps8`。
- Tutorial 08 standalone（4 卡，`SHAPES=2048x4096`, bf16）：
  **TLE 0.285 ms vs Torch 0.127 ms，speedup 0.45x**
  （第二轮约 0.32–0.42 ms / 0.33–0.45x）。

### 4.3 AIU 路径的 SMS/autotune 调整

AIU GEMM 启动完整 tile grid，不再受 `num_gemm_sms` 个 CTA 限制，因此：

- `_get_min_gemm_sms` 默认最小占比：TMA 0.80 / LDS 0.75 / **AIU 0.50**；
- `_get_joint_sms_candidates` 默认 axis 扩展到
  `[1,2,4,6,8,10,12,16,20,24,28,32]`，允许搜索 scatter=12–24、red=6 等
  AIU 下的更优通信预算（TMA/LDS 仍受原预算上限约束，不受影响）。
- 注意：AIU 下 `num_gemm_sms` 仅作为报告的预算标签，实际 GEMM grid
  为 tile 数；后续如需真正限制 GEMM 占用，需要配合 CTA 上限/持久化设计。

### 4.4 Tutorial 09 完整 autotune 结果（4 卡单节点）

运行命令（默认 autotune 配置，仅加 `NNODES=1` 单机）：

```bash
FLAGTREE_BACKEND=ppu PYTHONPATH=$PWD/python \
CUDA_VISIBLE_DEVICES=4,5,6,7 NNODES=1 NPROC_PER_NODE=4 \
  bash python/tutorials/tle/09-inter-node-gemm-reduce-scatter.sh \
  --M 2048 --N 4096 --K 16384 --dtype bf16
```

结果（约 47 s 完成全部 4 阶段 autotune，correctness 全部 PASSED）：

| 项目 | 本轮 |
|---|---|
| GEMM config | `64×256×64, GROUP_M=4, warps=8, stages=3, epilogue_subtile=False` |
| RS config | `256×64, scatter/reduce warps=8` |
| SMS | `scatter=12, reduction=6`（`gemm` 预算标签 52） |
| TLE median | **0.798 ms**（多次独立运行在 0.77–0.83 ms 波动） |
| Torch median | **0.705 ms** |
| speedup | **0.88x** |

对比：
- 第二轮完整 tutorial autotune：**1.154–1.179 ms，0.60–0.61x** → 本轮
  **0.798 ms，0.88x**（延迟约 **-31%**）。
- 相对最初基线 1.543 ms / 0.45x：**约 1.93x 加速，speedup 0.45x → 0.88x**。

补充验证：
- tutorial 09 小 shape `M=1024, N=4096, K=16384, fp16`（`M_per_rank=256`）
  fast autotune：correctness PASSED，TLE 0.555 ms vs Torch 0.396 ms。
- tutorial 08 standalone 4 卡：correctness PASSED，见 §4.2。
- GEMM 与 RS 仍存在资源竞争：单卡 GEMM 0.60 ms + RS-only 0.33 ms，
  E2E 0.80 ms，overlap 节省约 0.13 ms；剩余差距主要来自 overlap 期间
  GEMM 被 scatter 带宽/资源拖慢及 reduce/barrier 尾部。
- 未执行：真机双节点 R4 验证（环境限制）。

### 4.5 上游进展跟踪（2026-12-16 fetch）

已 `git fetch upstream`；`upstream/main` 相比本分支新增约 20 个提交，其中
与 PPU 直接相关的是：

- `19c3e5ba5 [QC][PIPELINE][PPU] Enable the index-prefetch and load-merge
  pipelining options on PPU (#1736)`（2026-12-15）：为 PPU build 打开
  `__FLAGTREE_PIPELINE_ENHANCE__`，启用 `assign_latencies` 的
  index-prefetch 选项与 `MergeDuplicateLoads`，并回填 `spec_cpp` 下
  `AssignLatencies.cpp` / `LowerLoops.cpp`。

本轮已将该提交所在的 `upstream/main`（`310295e32`）rebase 进分支，并解决
`third_party/ppu/backend/compiler.py` 冲突：保留 upstream 的
`pipeline_index_prefetch` / `pipeline_merge_loads` 字段、
`_add_assign_latencies` 与 `add_pipeline(..., pipeline_enhance)` 选项，同时
保留 PPU TLE 的 `lite_dist` / `dist_multi_node` / `tle_gate_version` 字段、
TLE 门控及 lowering passes。现有 `libtriton.so` 尚未重新构建；
`_add_assign_latencies` 带有 `hasattr(passes.ttgpuir, "add_merge_duplicate_loads")`
回退，重建后将自动启用该 pipeline enhance。评估：本次 AIU GEMM 使用直接
block-pointer 访问（无间接 index load / 多 layout 重复 load），预期对该
kernel 收益有限，重建后需要回归验证。其余上游提交主要涉及 CI、
MetaX/Enflame/HCU/MThreads 等后端，与 PPU TLE 无直接冲突。
