# Ascend L2 Cache 控制

[English](tle.dsa.ascend.l2_cache_en.md)

## 1. 概述

Ascend 后端支持为单次 GM 数据搬运请求禁用或绕过 L2 Cache。该能力适用于 Ascend 910B 和 Ascend 910C（`Ascend910_93` 系列），可通过以下两类接口使用：

1. `tl.load` / `tl.store` 的 `cache_modifier`；
2. `tle.dsa.copy` 的 `cache_modifier`。

modifier 写作 `cache_modifier=".l2_disable"`，前面的 `.` 不能省略；未知 modifier 或不支持的目标会在编译阶段报错，不会静默忽略。

## 2. `tl.load` 和 `tl.store`

### 2.1 GM Load

```python
x_gm = x_ptr + offsets
x = tl.load(
    x_gm,
    mask=mask,
    other=0.0,
    cache_modifier=".l2_disable",
)
```

该 modifier 只作用于本次 GM 到片上存储的 load。

### 2.2 GM Store

```python
z_gm = z_ptr + offsets
tl.store(
    z_gm,
    value,
    mask=mask,
    cache_modifier=".l2_disable",
)
```

该 modifier 只作用于本次片上存储到 GM 的 store。load 和 store 的 L2 策略相互独立：为输入 load 设置 `.l2_disable` 不会自动影响输出 store，反之亦然。

## 3. `tle.dsa.copy`

`tle.dsa.copy` 支持恰好包含一个 GM endpoint 的搬运。

### 3.1 GM 到片上存储

```python
x_ub = tle.dsa.alloc(
    [BLOCK_SIZE],
    dtype=tl.float16,
    mem_addr_space=tle.dsa.ascend.UB,
)
tle.dsa.copy(
    x_gm,
    x_ub,
    [BLOCK_SIZE],
    cache_modifier=".l2_disable",
)
```

### 3.2 片上存储到 GM

```python
tle.dsa.copy(
    z_ub,
    z_gm,
    [BLOCK_SIZE],
    cache_modifier=".l2_disable",
)
```

支持的路径包括 GM → UB、GM → L1/CBUF，以及 UB/L1/CC → GM。local → local 和 GM → GM 不支持该 modifier。

## 4. 语义和限制

`.l2_disable` 仅请求改变所选 GM 搬运的 L2 Cache 行为，不会改变：

- 指针地址计算；
- mask、boundary check 或 padding 行为；
- load/store 的数值和数据类型；
- 同步或内存顺序；
- 与本次搬运无关的 Cache 内容。

它不是 volatile 访问、Cache flush、Cache invalidation、全局 Cache 开关或内存序原语，也不保证性能一定提升。

常见错误包括：

- 写成 `"l2_disable"`，遗漏开头的 `.`；
- 认为 input load 的 modifier 会自动应用到 output store；
- 仅凭源码里有 modifier 或编译成功判断硬件行为已经改变；
- baseline 与 bypass 使用不同的 warmup、L2 清理策略或旧的 Triton 编译缓存；
- 默认对 store 做 bypass：在下面的 workload 上 store 的 modifier 会生效，但会让 kernel 变慢（见 5.3）。

## 5. 验证

### 5.1 编译和 IR

编译到 TTIR 后可以检查：

- `tl.load` / `tl.store`：`cacheModifier = l2_disable`；
- `tle.dsa.copy` 生成的 `tile.copy`：`l2_cache_mode = 4 : i32`。

仓内回归分为两部分：

```bash
# 检查 tle.dsa.copy 与 tl.load/tl.store（进程内编译，不需要 NPU）
python -m pytest -q python/test/tle/test_dsa_copy_l2_cache.py

# 在 NPU 上端到端检查两类接口：带 mask 尾块的 tl.load / tl.store（store 旁路或不旁路），以及 tle.dsa.copy
python -m pytest -q python/test/tle/test_vec_add_l2_cache.py
```

### 5.2 正确性

正常模式和 bypass 模式都应与同一个 PyTorch NPU 参考结果比较。L2 控制不应改变数值结果。仓内完整示例见 `python/tutorials/tle/09-tle-set-l2-cache.py`；其默认场景为 FP16 `8192 x 8192` Add、48 个 program、`BLOCK_SIZE=16384`，只对没有数据复用的 x/y 输入 load 请求 L2 bypass，输出 store 保持正常策略。

bypass 特化与普通特化只在两个 load 的 modifier 上不同，计算和 tiling 完全相同：

```python
if DISABLE_L2:
    x = tl.load(x_gm, mask=mask, other=0.0, cache_modifier=".l2_disable")
    y = tl.load(y_gm, mask=mask, other=0.0, cache_modifier=".l2_disable")
else:
    x = tl.load(x_gm, mask=mask, other=0.0)
    y = tl.load(y_gm, mask=mask, other=0.0)
tl.store(output_ptr + gm_offsets, x + y, mask=mask)
```

### 5.3 硬件性能

baseline 和 bypass 应使用新鲜且相互独立的 Triton Cache，例如：

```bash
export TRITON_ALWAYS_COMPILE=1
export TRITON_CACHE_DIR=/tmp/triton_cache_l2_normal
```

切换到 bypass 运行时改用另一个目录，例如 `/tmp/triton_cache_l2_bypass`。

使用 `msprof op` 采集：

```bash
msprof op \
  --kernel-name=<kernel_name> \
  --output=<output_dir> \
  --aic-metrics=BasicInfo,L2Cache,Memory,PipeUtilization,ArithmeticUtilization \
  --warm-up=5 \
  --launch-count=1 \
  python3 <application.py>
```

重点比较 `OpBasicInfo.csv` 的 `Task Duration(us)`、`L2Cache.csv` 的读写 hit/miss/hit rate，以及 `Memory.csv`。源码存在 modifier 或编译成功都不能单独证明硬件行为发生变化，最终应以真实硬件数据为准。

在 Ascend 910B3 上（AI Core 频率 1800 MHz）对上述默认教程场景做 5 组 normal/bypass `msprof op` 配对采集，每次运行使用独立的 Triton Cache，结果如下：

| 指标 | Normal | L2 bypass |
|---|---:|---:|
| Task Duration 中位数 | 297.9 us | 225.2 us |
| x/y L2 read miss allocate | 2,097,154 | 2 |

按配对顺序，各组 Task Duration 的降幅为 24.36%, 24.00%, 24.47%, 24.26%, 24.64%，中位数为 24.36%。单次运行的 Task Duration 取 10 次启动的中位数，表中再取 5 次运行的中位数。该场景的输入只读取一次、没有复用，所以 L2 bypass 有收益；不应把该收益外推到依赖 L2 复用的 workload。

是否对 store 做 bypass 需要单独决策。在同一设备上，用 `tle.dsa.copy` 实现的 Add（输入同为 FP16 `8192 x 8192`，64 个 program，`BLOCK_SIZE=16384`），load 与 store 分别旁路，结果如下。每组 Task Duration 为 10 次启动的中位数，再取各组的中位数，括号内为 L2 bypass 中位数相对 Normal 中位数的百分比变化：

| 旁路的搬运 | 组数 | Normal | L2 bypass | x/y L2 read miss allocate | L2 write miss allocate |
|---|---:|---:|---:|---:|---:|
| 两个输入 load | 5 | 268.1 us | 186.5 us（-30.4%） | 2,097,154 -> 2 | 262,144 |
| 输出 store | 3 | 267.8 us | 317.8 us（+18.7%） | 2,097,154 | 262,144 -> 0 |
| 两个输入 load 和输出 store | 3 | 268.4 us | 317.5 us（+18.3%） | 2,097,154 -> 2 | 262,144 -> 0 |

store 上的 modifier 确实到达了硬件（write allocate 降为 0），但在这个 workload 上 kernel 变慢。除非在目标 workload 上实测有收益，否则 store 保持普通模式。

作为对照，在只包含本系列 FlagTree 部分（上游 flir 和 AscendNPU-IR，CANN 自带的 `bishengir-compile`）的构建里，教程 kernel 的 bypass 版本耗时 299.3 us，L2 read miss allocate 仍为 2,097,154：modifier 被接受但不产生效果。

在 Ascend 910C（`Ascend910_9362`，CANN 9.1.0，AI Core 频率 1650 MHz）上用同样的方法验证，教程 Add 的 Task Duration 中位数从 336.7 us 降到 246.8 us，各组降幅为 27.70%, 25.74%, 28.47%, 26.71%, 25.72%，中位数为 26.71%，x/y L2 read miss allocate 从 2,097,154 -> 2。同一设备上 `tle.dsa.copy` 实现的 Add（输入和分块同上）结果如下：

| 旁路的搬运 | 组数 | Normal | L2 bypass | x/y L2 read miss allocate | L2 write miss allocate |
|---|---:|---:|---:|---:|---:|
| 两个输入 load | 5 | 307.5 us | 224.2 us（-27.1%） | 2,097,154 -> 2 | 262,144 |
| 输出 store | 3 | 306.7 us | 312.9 us（+2.0%） | 2,097,154 | 262,144 -> 0 |
| 两个输入 load 和输出 store | 3 | 308.3 us | 313.8 us（+1.8%） | 2,097,154 -> 2 | 262,144 -> 0 |

各组配对的 Task Duration 变化（正数表示变慢），只列出各组之间相差超过 5 个百分点的行：两个输入 load 和输出 store +14.2%, +1.4%, +2.0%。

只有当构建中的 flir `TritonToLinalg` 转换和 `FlagTree-AscendNPU-IR` 的 lowering 都包含 `l2_cache_mode` 的处理时，modifier 才会生效；使用不包含这些改动的工具链时 kernel 能正确编译运行，但 modifier 被丢弃，硬件行为不会改变。

性能复现还必须确保最终使用的 `bishengir-compile` 包含 `l2_cache_mode` 的编码。后端会优先使用 `PATH` 中的 `bishengir-compile`；如果选中了不包含该编码的 CANN 默认编译器，TTIR 中即使带有 modifier，硬件 L2 read miss 也不会改变。运行前应同时检查 `which bishengir-compile`、使用新 Triton Cache，并通过 `L2Cache.csv` 验证真实硬件效果。
