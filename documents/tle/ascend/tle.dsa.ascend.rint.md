# tle.dsa.ascend.rint 接口文档

# 1. 背景与说明

在昇腾 NPU 的低精度量化场景中，常需将浮点 tensor 按最近偶数舍入（round to nearest, ties to even）后再转换为饱和整型。`tle.dsa.ascend.rint` 在 `tle.dsa.ascend` 命名空间下直接重导出 `triton.language.extra.cann.libdevice.rint`：

```python
# python/triton/experimental/tle/language/dsa/ascend/__init__.py
from triton.language.extra.cann.libdevice import rint
```

在 Ascend 910B / 910C 上，`fp16` / `bf16` / `fp32` 向量输入会下沉为 `math.roundeven`，配合 `.to(tl.int8, overflow_mode="saturate")` 可融合为单步向量舍入量化指令。

# 2. 接口说明

```python
def rint(arg0: tl.tensor):
```

## 2.1 入参

| 参数名 | 类型 | 必需 | 说明 |
|-------|-----|-----|------|
| `arg0` | `tl.tensor` | 是 | 输入浮点 tensor（支持 `tl.float16`、`tl.bfloat16`、`tl.float32`）。若输入为 UB buffer，可先调用 `tle.dsa.to_tensor(buf)` 转为 tensor。 |

## 2.2 返回值

返回与 `arg0` 形状和 dtype 相同的浮点 `tl.tensor`，逐元素向最近整数舍入，中点取偶，并保留 `-0.0`、`±inf`、`NaN` 语义。

# 3. 约束

- 仅适用于浮点输入；若输入为 `tle.dsa.alloc` 分配的 UB buffer，需先通过 `tle.dsa.to_tensor` 转为 tensor。
- 与 `triton.language.extra.cann.libdevice.rint` 共用实现和语义。

# 4. 示例

```python
import triton
import triton.experimental.tle as tle
import triton.language as tl


@triton.jit
def quantize_kernel(src, out, BLOCK: tl.constexpr, FROM_UB: tl.constexpr):
    offsets = tl.arange(0, BLOCK)
    if FROM_UB:
        tile = tle.dsa.alloc([BLOCK], dtype=tl.bfloat16, mem_addr_space=tle.dsa.ascend.UB)
        tle.dsa.copy(src + offsets, tile, [BLOCK])
        x = tle.dsa.to_tensor(tile)
    else:
        x = tl.load(src + offsets)
    q = tle.dsa.ascend.rint(x).to(tl.int8, overflow_mode="saturate")
    tl.store(out + offsets, q)
```
