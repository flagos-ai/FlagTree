# TLE SIMD `vload` / `vstore` Lowering 设计

## 1. 设计目标

`tle.vload` / `tle.vstore` 是 `tle.scope.simd()` 内 **UB tile 与向量寄存器之间的唯一边界**。

- 默认使用 MLIR `vector` dialect lowering，复用现有 AVE 后端管线。
- 只有 `vector` 难以表达或需要精确保真时才直接生成 `ave.hir.*`：
  - 显式 `dist` hint；
  - scatter；
  - `i1` predicate tile；
  - `VST_VLD` barrier。
- 静态非法输入尽早拒绝，不把问题留给后端。
- 支持 subview、循环、mask、ONEPT、gather/scatter 和 predicate tile。

核心约束：

1. 逻辑 tensor 在 scope 内表示为**寄存器驻留向量**。
2. UB tile 必须有静态 shape、非空且总宽度不超过一个 SIMD 寄存器（2048 bit）。
3. 跨 UB/寄存器边界只能通过 `tile.vload` / `tile.vstore`。
4. UB 地址和 stride 需满足 32-byte 对齐约束。

---

## 2. 总体管线

```text
Python TLE 前端（tle.vload / tle.vstore）
        ↓
TTIR / CommonIR（scope.scope + tile.vload / tile.vstore）
        ↓
flir verifier（类型、shape、rank、dist、index、mask、predicate）
        ↓
CommonIRToHIVM
  tile.alloc   → memref.alloc
  tile.subview → memref.subview
  SIMD scope：
    inlineCallsInScope
    → lowerBody
    → insertStoreLoadBarriers
    → markVectorFunction
        ↓
AVE 管线（vector layout、normalize、AVE intrinsic）
```

### SIMD scope 标识

```mlir
scope.scope {
  ...
} {
  hivm.tcore_type = #hivm.tcore_type<VECTOR>,
  hivm.vf_mode = #hivm.vf_mode<SIMD>
}
```

约束：

- 不允许嵌套 SIMD scope。
- scope 不能 yield 值，也不能在里面 `return`。
- 当前 lowering 主要支持 `scf.for`；复杂控制流只做保守 barrier 处理。

---

## 3. 接口与 IR 契约

```python
tle.vload(src, index=None, *, dist=None) -> tl.tensor

tle.vstore(dst, value, index=None, *, mask=None, dist=None) -> None
```

| 项目 | 规则 |
|---|---|
| `src` / `dst` | UB 中的 `!tile.buf` 或其 subview |
| tile 大小 | 静态、非空、总 bit 数 ≤ 2048 |
| `vload` mask | 不支持；尾部 mask 放在 `vstore` |
| `vstore` mask | 可选，`i1` tensor，shape 与 value 一致 |
| `index` | gather / scatter 的逐 lane 索引，仅 rank-1 tile |
| `dist` | 与 `index` 互斥；两侧都支持，但必须匹配当前操作侧 |
| ONEPT | 允许把 scalar 写入单元素 tile，如 `[1]`、`[1,1]` |
| predicate tile | rank-1 `i1` tile，lane 数决定 `pb8/pb16/pb32` |

### 寄存器形式

- 边界 transfer 保持 tile 的 shape：`vector<tile_shape x T>`。
- 算术和寄存器中间值使用扁平形式：`vector<numel x T>`。
- 两者通过 `vector.shape_cast` 转换。

---

## 4. Verifier 规则

| 规则 | 内容 |
|---|---|
| V1 | UB buffer / subview，rank ≥ 1，静态正维度，拒绝零元素 tile |
| V2 | 不允许 raw GM pointer；GM ↔ UB DMA 使用 `tile.load/store` |
| V3 | tile 总宽度 ≤ 2048 bit |
| V4 | base offset 和非单位 stride 需满足 32-byte 对齐 |
| V4b | sub-register load 必须保证 tile base 后有足够的可读 bit |
| V5 | load 结果是 shape/dtype 匹配的 tensor |
| V6 | load 无 mask；`index` 与 `dist` 互斥；gather/scatter 要求 rank-1 连续 tile 及合法索引 |
| V7 | 只在 SIMD scope 内使用；不允许嵌套 |
| V8 | `dist` 必须属于当前操作侧：`vload` 只接受 load distribution，`vstore` 只接受 store distribution；跨侧、未知或不支持的 hint 被拒绝 |

### 关于 `dist`

`tile.vload` 和 `tile.vstore` **都可以**带 `dist`，但两侧的分布集合不同：

- `vload`：load distribution，如 `NORM`、`BRC_*`、`E2B_*`、`BLK`、`UNPK_*`；
  predicate tile 额外支持 `NORM` / `US` / `DS`。
- `vstore`：store distribution，如 `NORM_B*`、`ONEPT_B*`。

跨侧 hint 会被拒绝，例如：

- `tile.vload {dist = "NORM_B32"}`：store distribution 不能用于 load；
- `tile.vstore {dist = "NORM"}`：load distribution 不能用于 store。

---

## 5. `tile.vload` Lowering

普通入口流程：

1. 解析 tile memref，检查 UB、静态形状、非空、≤ 1 VL。
2. 检查 V4 对齐和 V4b 可读范围。
3. 按类型分派：

### 5.1 普通连续 load

```mlir
%v = vector.transfer_read %base[%c0], %padding
  {in_bounds = [true]}
  : memref<tile_shape x T, ..., ub>, vector<tile_shape x T>

%flat = vector.shape_cast %v
  : vector<tile_shape x T> to vector<numel x T>
```

- 要求 tile 布局连续。
- subview offset 保存在 memref descriptor 中。

### 5.2 `dist` hint 直接路径

```mlir
%v = ave.hir.vload <DIST> %base[%indices...]
  : memref<..., ub> into vector<numel x T>
```

- 仅对当前在 `TileSimdDist` 元数据表中标记为支持的直接 hint 路径生效。
- rank-N tile 支持，每维一个 `c0` index。
- 其他已知但未验证 layout contract 的分布会明确拒绝。

### 5.3 Gather 路径

```mlir
%v = vector.gather %base[%c0] [%index], %all_true, %zero
  : memref<..., ub>, vector<N x idx_ty>, vector<N x i1>
  into vector<N x T>
```

要求：

- rank-1 且连续布局；
- 元素位宽为 16 或 32 bit；
- tile 与 index 都必须填满一个寄存器；
- 16-bit 元素用 `i16` 索引，32-bit 元素用 `i32` 索引；
- 无 mask；passthrough 为 0。

### 5.4 Predicate tile 路径

| lane 数 | 密度 | `functionType` |
|---:|---|---|
| 256 | `pb8` | `pb8` |
| 128 | `pb16` | `pb16` |
| 64 | `pb32` | `pb32` |

```mlir
%p = ave.hir.vload <NORM/US/DS> %base[%c0]
  {functionType = #ave.func_dist_type<pb*>}
  : memref<L x i1, ..., ub> into vector<L x i1>
```

约束：

- rank-1、连续、无 `index`；
- `dist` 只支持 `NORM` / `US` / `DS`；
- 可读范围：`NORM` / `US` 需要 32 B，`DS` 需要 64 B。

### 5.5 Strided load

**当前不支持 strided load。**

即使 V4 对齐检查通过，非连续 load 仍会报错：

```text
strided tile loads are not supported yet; copy the tile contiguously
or express it as an explicit rank-1 gather
```

V4/V4b 只做合法性检查，不表示已有任意 strided load lowering。

---

## 6. `tile.vstore` Lowering

入口流程：

1. 解析 dst memref，检查与 load 相同的基础 tile 约束。
2. 解析 value：
   - tensor：从寄存器映射获取；未映射的常量 / `make_range` 会按需 materialize。
   - scalar：进入 ONEPT 路径。
3. 按类型分派。

### 6.1 普通 store

```mlir
vector.transfer_write %tile_value, %tile[%indices...]
  : vector<tile_shape x T>, memref<..., ub>
```

带 mask 时：

```mlir
vector.transfer_write %tile_value, %tile[%indices...], %mask
  : vector<tile_shape x T>, memref<..., ub>, vector<tile_shape x i1>
```

- mask 直接作为 `transfer_write` operand，不转换成 `select`。
- **plain strided store 支持**：保持 memref stride，后端可生成 `vsstb` / `vscatter`。

### 6.2 Scatter 路径

```mlir
ave.hir.vscatter %tile[%indices...], %index, %predicate, %flat_value
```

条件：

- rank-1、连续 tile；
- 元素位宽 32 bit；
- value 满寄存器；
- index 为同 lane 数 `i32`；
- index 与 dist 互斥；index 可通过常量或 `make_range` materialize。

### 6.3 `dist` store 路径

```mlir
ave.hir.masked_store <DIST> %tile[%indices...], %predicate, %flat_value
```

- 无 mask 时构造全 true predicate；
- 有 mask 时使用用户 mask；
- **strided dist-hinted store 被拒绝**，避免绕过后端 layout 选择。

### 6.4 Predicate tile store

```mlir
%pred = ave.hir.pge <ALL> {functionType = #ave.func_dist_type<pb*>}
  : vector<L x i1>

ave.hir.masked_store <NORM_B8> %tile[%c0], %pred, %value
  {functionType = #ave.func_dist_type<pb*>}
  : memref<L x i1, ..., ub>, vector<L x i1>, vector<L x i1>
```

- `pst` 语义是 unmasked store，所有 lane 都会写入。
- 不接受用户 `mask=`、`index` 或非 `NORM_B8` hint。
- 写入字节数为 `L/8`：256 → 32 B，128 → 16 B，64 → 8 B。

### 6.5 ONEPT / scalar store

- 普通 scalar ONEPT store 只需 tile-shaped broadcast。
- scatter / dist 路径需要 one-lane flat broadcast 时再单独生成。
- 避免生成无用的 `vector.broadcast`。
- 例如：

```mlir
%v = vector.broadcast %scalar : f32 to vector<1xf32>
vector.transfer_write %v, %dst[%c0]
```

带 `dist="ONEPT_B32"` 时走 `ave.hir.masked_store <ONEPT_B32>`。

---

## 7. Subview、对齐和可读范围

### Subview 类型

`tile.subview` 的 offset 保留为 SSA `Value`，结果采用动态 offset layout：

```mlir
memref.subview %root[%offset] [N] [1]
  : memref<..., ub>
  to memref<N x T, strided<[1], offset: ?>, ub>
```

这样不同常量 offset 的 subview 具有相同类型，可作为 `scf.for` 的 loop-carried 值。

### MemRefTrace

`traceMemRef` 追踪以下链路，求根 buffer 和静态 offset：

- `memref.subview`
- `memref.cast`
- `memref.reinterpret_cast`
- `memref.view`

常量 subview offset 通过追踪链计算；`MemRefTraceCache` 在单次 lowering 中复用结果。

### V4b 可读范围

当 tile 小于所需读取宽度时：

```text
remainingBits =
  (root.numElements - tileOffset) * elementBitWidth
```

若不足则报错，提示将 UB buffer 补齐到足够字节数。Predicate load 的需求为 32 B（`NORM`/`US`）或 64 B（`DS`）。

---

## 8. 循环、常量与 Barrier

### Loop lowering

`lowerFor` 重建 `scf.for`：

- tensor init / yield：优先查寄存器映射；hoisted 常量或 `make_range` 通过 `getOrMaterializeRegister` materialize。
- scalar / memref：按 SSA 映射重建。
- 保留循环属性，如 `tt.num_stages`。
- loop-carried memref 采用共同动态 offset 类型，避免 init/yield 类型不一致。

### Barrier 分析

识别 UB 读写操作：

- read：`vector.transfer_read`、`vector.gather`、`ave.hir.vload`
- write：`vector.transfer_write`、`ave.hir.masked_store`、`ave.hir.vscatter`、`ave.hir.store_with_stride`

每个访问计算可能的 root 集合：

- 先通过 `traceMemRef` 回溯 subview/cast；
- 对 `scf.for` 的 iter arg / result，递归合并 init operand 与所有对应 yield operand 的 roots。

维护 `written` 集合：

- write：把全部可能 root 加入 `written`；
- read：只要 root 交集非空，就在 read 前插入 `VST_VLD` membar，并清空 `written`；
- 循环 body writes 参与 back-edge 分析；可能零次执行的循环在循环后保守保留 body writes。

---

## 9. 诊断与测试

### 主要拒绝原因

- 非 UB、动态 shape、零元素 tile、超过 2048 bit。
- V4 对齐失败。
- V4b 可读范围不足。
- 普通 strided load / gather / scatter 不支持。
- gather/scatter 的 rank、宽度、尺寸、索引类型或连续性不满足。
- `dist` 未知、跨侧、位宽不匹配、shape 不合法或被当前 direct-hint 路径拒绝。
- predicate tile 的 lane 数、rank、index、mask、dist、对齐或读范围不合法。
- tensor 未寄存器驻留且无法 materialize。
- 循环 init/yield 类型不一致。

### 验证方式

当前为无 950DT 硬件的 build/IR 级验证：

- `test_scope.py` + `test_simd_scope_lowering.py`：**105 个 IR-level pytest 测试**。
- flir CommonIR verifier 使用 `triton-opt --split-input-file --verify-diagnostics` 做 lit 验证。
- lowering 后统一执行 `module.verify()`。

---

## 10. 已知未完成项

1. **Strided load**：读路径仍不支持非连续 tile；可考虑合成为 rank-1 gather 或补充后端 lowering。
2. **Predicate tile 的 GM ↔ UB 传输**：`i1` UB buffer 为 bit-packed 格式，普通 DMA/copy/to_tensor 路径被禁止；需要显式 byte-level pack/unpack。
3. **Fused `DINTLV` load**：当前通过 `transfer_read + vector.deinterleave` 实现，尚未融合为双结果 `ave.hir.vload <DINTLV_*>`。
4. **更多 distribution hint**：非 predicate 的 `US/DS`、`PK`、`INTLV`、`SPLT*` 等需验证 layout contract 后再开放直接 hint 路径。
5. **复杂控制流**：当前循环 lowering 以 `scf.for` 为主；`scf.if` 等结构化分支尚未完整支持。
