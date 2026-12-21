# TLE DSA Ascend OP 总表

本文档汇总 `/documents/tle/ascend` 目录下的 Ascend 后端相关 TLE DSA OP 文档。

## 说明

本目录下文档引用自较高版本 `triton-ascend` 社区文档和用例。原社区文档中通常使用如下命名空间：

```python
import triton.language.extra.cann.extension as al
```

在 TLE DSA 文档中，对应接口位于 `tle.dsa.ascend` 命名空间下。除命名空间不同外，接口使用方式保持一致。

例如：

```python
# triton-ascend 社区写法
al.sync_block_all("all", 0)

# TLE DSA 写法
tle.dsa.ascend.sync_block_all("all", 0)
```

地址空间同理：

```python
# triton-ascend 社区写法
al.ascend_address_space.UB

# TLE DSA 写法
tle.dsa.ascend.UB
```

## OP 列表

| OP | 简短描述 | 详细文档 |
|----|----------|----------|
| `tle.dsa.ascend.UB/L1/L0A/L0B/L0C` | Ascend 后端地址空间枚举，用于指定 DSA buffer 所在的硬件内存区域。 | [tle.dsa.ascend.ascend_address_space.md](tle.dsa.ascend.ascend_address_space.md) |
| `tle.dsa.ascend.sub_vec_id` | 获取当前 Vector 子核 ID，用于 AIC/AIV 混合场景下按 sub vector ID 划分数据。 | [tle.dsa.ascend.sub_vec_id.md](tle.dsa.ascend.sub_vec_id.md) |
| `tle.dsa.ascend.sync_block_all` | 插入全局核间同步，支持 cube、vector、all 和 sub vector 等同步模式。 | [tle.dsa.ascend.sync_block_all.md](tle.dsa.ascend.sync_block_all.md) |
| `tle.dsa.ascend.sync_block_set` | 分离式核间同步中的 set 操作，配合 `sync_block_wait` 使用。 | [tle.dsa.ascend.sync_block_set.md](tle.dsa.ascend.sync_block_set.md) |
| `tle.dsa.ascend.sync_block_wait` | 分离式核间同步中的 wait 操作，等待指定同步事件后继续执行。 | [tle.dsa.ascend.sync_block_wait.md](tle.dsa.ascend.sync_block_wait.md) |
| `tle.dsa.ascend.compile_hint` | 向编译器传递优化提示，指导代码生成和性能调优，支持 `bitwise_mask` 等 Hint 类型。 | [tle.dsa.ascend.compile_hint.md](tle.dsa.ascend.compile_hint.md) |
| `tle.dsa.ascend.rint` | 对浮点 tensor 逐元素舍入至最近整数，中点取偶，返回相同浮点 dtype。 | [示例](#tensor-最近偶数舍入) |
| `tle.dsa.ascend.raw` | 通用定制算子（custom op）调用入口，按名字调用编译器内置 `__builtin_*` 模板算子或 TLE 随包 bitcode 算子。 | [tle.dsa.ascend.raw_cn.md](tle.dsa.ascend.raw_cn.md) |
| `tle.dsa.ascend.distribute` | Ascend 后端分布式通信 OP，涵盖通信域初始化、对称内存管理、远端访问、全 rank 同步与 Nz 索引排布。 | [tle.dsa.ascend.distribute.md](tle.dsa.ascend.distribute.md) |

### tensor 最近偶数舍入

`tle.dsa.ascend.rint(x)` 与 `triton.language.extra.cann.libdevice.rint(x)` 共用实现。
在 910B 上，FP16 或 BF16 向量量化为饱和 INT8 的写法如下。

```python
import triton.experimental.tle as tle
import triton.language as tl

# Inside a Triton kernel, x is a floating-point tensor.
q = tle.dsa.ascend.rint(x).to(tl.int8, overflow_mode="saturate")
```

若输入为 UB buffer，可先用 `x = tle.dsa.to_tensor(buf)` 取得 tensor。

### INT8 求和、累加与输出转换

- 在昇腾上，`tl.sum(x, axis=1, dtype=tl.int32)` 会先将 INT8 输入扩展为 INT32。省略 `dtype` 时仍使用 INT8 累加，可能回绕。布尔输入默认使用 INT32 计数。
- 有符号 INT8 的 `tl.dot` 使用 INT32 累加。必须保证初值和每一步部分和均在 [−2147483648, 2147483647] 内。W8A8 的 `tl.dot_scaled` 在每个 K 分组内也有此要求。以零为初值时，K ≤ 131071 可保证任意有符号 INT8 输入不溢出。实际可用长度取决于数据和初值。
- 超出范围时不保证不同分块方式得到相同结果。910B4-1 和 CANN 9.1.0 上，两侧均为 −128、K=131072 时，单个内核按 K64 连续累加得到 2147483647。若最后一组前将部分和写入 GM，下一内核加载后再累加，则得到 −2147483648。
- 910B/910C 上，`int32`、`uint32` 和 `uint64` 直接转 BF16 时按最近偶数舍入。显式先转 FP32 可能导致二次舍入。只有 `int64` 转 BF16 仍经 FP32 中间值，靠近 BF16 中点时可能出现二次舍入。

### 有符号 INT4 打包和解包

将相邻的两个整数限制在 [−8, 7] 内，偶数位置存低 4 位，奇数位置存高 4 位。解包时用有符号右移扩展符号位，再用 `tl.interleave(lo, hi)` 恢复原来的顺序。

```python
packed = ((even & 15) | ((odd & 15) << 4)).to(tl.uint8)
lo = (packed << 4).to(tl.int8, bitcast=True) >> 4
hi = packed.to(tl.int8, bitcast=True) >> 4
```
