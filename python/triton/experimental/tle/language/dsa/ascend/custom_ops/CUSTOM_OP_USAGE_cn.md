# Ascend Custom Ops 使用说明

## 两种接入机制

本目录的 AscendC 算子有两种接入 Triton 的机制，定位不同：

| | OP扩展框架 | 算子层面混合语言编程 |
| --- | --- | --- |
| 定位 | 给 Triton **扩展 custom-op 算子**的基础设施 | 在 Triton kernel 里**混写 AscendC 算子**的能力 |
| 入口 | `tle_raw.call("ascend_<op>", ..., out=...)`，字符串名分发 | `@dialect(name="cann", file=...)` 装饰 + `tle_raw.call(op, [操作数], output_indices=...)` |
| 算子来源 | 仓库集中注册（`registry.py`），统一编译进预编译 `custom_ops.bc` | 用户自备 AscendC 源码（ccec JIT 编译，缓存在 Triton cache）或 bitcode |
| 视角 | "库"：调用一个已注册的库算子 | "语言"：同一份 kernel 源码里 Triton（Python）与 AscendC（C++）混写 |

两种机制的 ABI 约定和 pipeline 元数据语义一致，最终都 lowering 为 `hivm.custom`。

## 目录结构

```text
custom_ops/
├── CUSTOM_OP_USAGE.md              # 本文档
├── __init__.py                     # 对外导出注册算子和公共常量
├── common.py                       # 存放结构体变量和公共函数
├── registry.py                     # Python custom op 注册表
├── build_custom_ops.sh             # 手动重新编译统一 bitcode
├── custom_ops.bc                   # 所有注册算子共用的 bitcode，编译后生成
├── mem_ops/
│   ├── data_copy_gm2l1_nd2nz.cpp   # AscendC DataCopy GM ND → L1 NZ (Nd2NzParams)
│   ├── duplicate.cpp               # 将一个变量或立即数复制多次并填充到向量中，暂只支持 tensor 高维切分计算中 mask 逐比特模式
│   ├── fixpipe_l0c2gm.cpp          # AscendC Fixpipe L0C → GM (FixpipeParamsV220, CFG_ROW_MAJOR)
│   ├── gather_gm_to_l1.cpp         # GM → L1/CBUF 按索引行 gather
│   ├── gather_gm_to_ub.cpp         # GM → UB 按索引行 gather
│   ├── gather_mask.cpp             # 以内置固定模式对应的二进制或用户自定义输入的 Tensor 数值对应的二进制为 gather mask, 从源操作数中选取元素写入目的操作数中
│   └── load_data_l12l0.cpp         # AscendC LoadData / LoadDataWithTranspose L1 → L0A/L0B
├── mma_ops/
│   └── mmad.cpp                    # AscendC Mmad L0A × L0B → L0C (MmadParams)
├── cast_ops/
│   └── cast_int4_to_fp16.cpp       # packed signed INT4 → FP16
├── mask_ops/
│   └── compare_scalar.cpp          # FP16/FP32 EQ/GT/GE → uint16 位掩码
├── vec_ops/
│   └── flip.cpp                    # 2D UB tile 沿最后一维向量化倒序
├── reduction_ops/
│   └── pair_reduce_sum.cpp         # 相邻两个（奇偶）元素求和, 暂只支持 mask 连续模式
└── sort_ops/
    ├── sort32.cpp                  # 排序函数，一次迭代可以完成32个数的排序
    ├── sort_1d_pack.cpp            # sort_1d_pack ABI 与路径分发
    ├── sort_common.h                # 共享 vmrgsort4 / proposal inline 工具
    ├── sort_base.h                 # 通用排序路径
    ├── sort_s4096_k129_512.h       # 4096 segment、128 < K <= 512 的 4×1024 small-K 排序路径
    ├── sort_s4096_k1_128_k2048.h   # 4096 segment、K <= 128 或 K == 2048 的分层排序路径
    ├── merge_pack_sort.cpp         # proposal 归并与解包
    ├── mrgsort.cpp                 # proposal 归并
    └── unpack_sort.cpp             # proposal 拆包为 value/index
```

`registry.py` 中的所有算子均引用同一个 `custom_ops.bc`。每个算子的 `.cpp` 分别用对应 ccec 架构（`dav-c220-cube` 或 `dav-c220-vec`）编译为自己的 `.bc`，再与 Template bitcode 一起 `llvm-link` 成 `custom_ops.bc`。

## 调用约定（OP扩展框架）

在 Triton kernel 中通过统一入口 `tle_raw.call` 调用，op 名带 `ascend_` 前缀：

```python
import triton.experimental.tle.language.raw as tle_raw

result = tle_raw.call(
    "ascend_op_name",
    input0,
    input1,
    out=result_buffer,
)
```

多输出写成：

```python
output0, output1 = tle_raw.call(
    "ascend_op_name",
    input0,
    out=[output0, output1],
)
```

普通位置参数对应 custom op inputs，`out=` 对应 outputs。纯输出 buffer 只应在 `out=` 中出现一次，不要同时作为普通参数重复传入。

`tle_raw.call` 按第一个下划线前的后缀分发（当前支持 `ascend`），剥前缀后转发到后端
custom op 入口，与旧写法 `tle.dsa.ascend.raw("<op_name>", ...)` 生成的 IR 完全一致；
旧入口仍可使用，便于渐进迁移。

## 已注册算子

| 算子 | Core / Pipe | 功能 | `out=` 含义 | C++ 实现 |
| --- | --- | --- | --- | --- |
| `duplicate_bitwise_mask` | VECTOR / V | 将一个变量或立即数复制多次并填充到向量中 | 需要填充数据的向量，对应 Ascend C `const LocalTensor<T>& dst` | `mem_ops/ duplicate.cpp` |
| `gather_gm_to_l1` | CUBE / MTE2 | 按索引将 GM 连续张量中的 half/bf16 数据行收集到 L1/CBUF，并完成 ND2NZ 搬运 | L1/CBUF half/bf16 目标张量，对应 C++ `dst` | `mem_ops/gather_gm_to_l1.cpp` |
| `gather_gm_to_ub` | VECTOR / MTE2 | 按索引将 GM 连续张量中的 half/bf16 数据行收集到 UB | UB half/bf16 目标张量，对应 C++ `dst` | `mem_ops/gather_gm_to_ub.cpp` |
| `gather_mask_builtin_pattern` | VECTOR / V | 以内置固定模式对应的二进制对应的二进制为 gather mask, 从源操作数中选取元素写入目的操作数中 | 目的操作数，`out[0]` 对应 Ascend C `const LocalTensor<T>& dst`, `out[1]` 对应 Ascend C `uint64_t& rsvdCnt` | `mem_ops/gather_mask.cpp` |
| `gather_mask_custom_pattern` | VECTOR / V | 以用户自定义输入的 Tensor 数值对应的二进制为 gather mask, 从源操作数中选取元素写入目的操作数中 | 目的操作数，`out[0]`对应 Ascend C `const LocalTensor<T>& dst`, `out[1]`对应 Ascend C `uint64_t& rsvdCnt` | `mem_ops/gather_mask.cpp` |
| `pair_reduce_sum_continuous_mask` | VECTOR / V | 以 mask 连续模式进行相邻两个（奇偶）元素的求和 | 规约操作结果，对应 Ascend C `const LocalTensor<T>& dst` | `reduction_ops/pair_reduce_sum.cpp` |
| `sort32` | VECTOR / V | 排序函数，一次迭代可以完成32个数的排序, 输出 proposal | 排序结果，对应 Ascend C `const LocalTensor<T>& dst` | `sort_ops/sort32.cpp` |
| `sort_1d_pack` | VECTOR / V | 对一维 float 数据排序，输出前 `TOPK` 个紧凑 proposal | UB float proposal 输出，对应 C++ `dst_proposals` | `sort_ops/sort_1d_pack.cpp:10-18` |
| `merge_exhaust_sort4` | VECTOR / V | 对最多四路有序 proposal 执行一次 exhaustion merge | `[dst_proposals, consumed_out]` | `sort_ops/merge_pack_sort.cpp:56-63` |
| `mrgsort` | VECTOR / V | 对最多四路有序 proposal 执行归并排序 | 排序结果，对应 Ascend C `const LocalTensor<T>& dst` | `sort_ops/mrgsort.cpp` |
| `unpack_sort` | VECTOR / V | 将 `[value, encoded_index]` proposal 拆分成 value 和 index | `[dst_value, dst_index]` | `sort_ops/unpack_sort.cpp:20-24` |
| `flip` | VECTOR / V | 2D UB tile 沿最后一维整体倒序（向量化） | 倒序结果，对应 C++ `dst` | `vec_ops/flip.cpp` |
| `data_copy_gm2l1_nd2nz` | CUBE / MTE2 | AscendC `DataCopy` GM ND → L1 NZ（完整 `Nd2NzParams`） | 1D..4D L1/CBUF 目标张量 | `mem_ops/data_copy_gm2l1_nd2nz.cpp` |
| `load_data_l12l0a` | CUBE / MTE1 | AscendC `LoadData` L1 → L0A（完整 `LoadData2DParams`） | 无（写入 L0A 字节偏移） | `mem_ops/load_data_l12l0.cpp` |
| `load_data_l12l0b` | CUBE / MTE1 | AscendC `LoadData` L1 → L0B（完整 `LoadData2DParams`） | 无（写入 L0B 字节偏移） | `mem_ops/load_data_l12l0.cpp` |
| `load_data_l12l0b_transpose` | CUBE / MTE1 | AscendC `LoadDataWithTranspose` L1 → L0B（完整 `LoadData2dTransposeParams`） | 无（写入 L0B 字节偏移） | `mem_ops/load_data_l12l0.cpp` |
| `mmad_s8` / `mmad_bf16` | CUBE / M | AscendC `Mmad` L0A × L0B → L0C（完整 `MmadParams`） | 1D..4D L0C 目标张量 | `mma_ops/mmad.cpp` |
| `fixpipe_l0c2gm` | CUBE / FIX | AscendC `Fixpipe` L0C → GM `CFG_ROW_MAJOR`（完整 `FixpipeParamsV220`，支持 NoQuant/DEQF16/F322BF16） | 无（首参传入 GM 指针或 1D/2D block ptr） | `mem_ops/fixpipe_l0c2gm.cpp` |
| `dequant_e4m3_ue8m0_rows` | VECTOR / MTE3 | 把分页 FP8 cache 的若干行反量化成 GM 里的 BF16 tile | 末尾位置参数 `dst`（GM BF16，原地写）与 `scratch`（UB 工作区） | `cast_ops/dequant_e4m3_ue8m0_rows.cpp` |

## 算子使用方法

### `duplicate_bitwise_mask`

```python
dst = tle_raw.call(
    "ascend_duplicate_bitwise_mask",
    scalar_value,
    mask,
    repeat_times,
    dst_block_stride,
    dst_repeat_stride,
    out=dst,
)
```

- `scalar_value`：UB 一维 half/bf16/fp32，tensor 的第一个数据为被复制的源操作数，类型与dst中元素的数据类型保持一致
- `mask`：UB 一维 uint64, tensor 的前两个数据用作 mask，按位控制哪些元素参与计算
- `repeat_times`：表示迭代的次数，每次迭代处理8个 datablock (每个 block 32 Bytes, 共256 Bytes)
- `dst_block_stride`：单次迭代内，目的操作数不同 datablock 间地址步长
- `dst_repeat_stride`：单次迭代内，目的操作数相同 datablock 地址步长
- `dst`：UB 一维 half/bf16/fp32 输出

完整示例见 `python/tutorials/tle/custom/test_custom_ops.py`（`test_duplicate`）。

### `gather_gm_to_l1`

```python
tile_k = tle_raw.call(
    "ascend_gather_gm_to_l1",
    src,
    src_index,
    tile_size,
    D,
    out=tile_k,
)
```

- `src`：GM 二维 half/bf16 源张量，行连续；
- `src_index`：GM 二维 int32 索引张量（形状 `(N, 1)`、stride `(1, 1)`），输出第 i 行的数据取自源张量第 `index[i]` 行（0-based 行号）；索引起始偏移通过 block ptr 的 `offsets` 表达；
- `tile_size`：本次收集的行数；
- `D`：每行元素数；
- `out`：四维 L1/CBUF half/bf16 输出。

相邻索引（`index[i + 1] == index[i] + 1`）会合并为一次两行搬运。

> **重要**：调用本算子的 kernel 必须传编译选项 `enable_legacy_insert_load_store_for_mix_cv=True`（kernel launch kwarg，后端转发为 bishengir-compile 的 `--enable-legacy-insert-load-store-for-mix-cv`，把 `InsertLoadStoreForMixCV` 整个 pass 回退到重构前的老版本）。CANN 9.1.0（bishengir 1.2.0 正式版）重构了 `InsertLoadStoreForMixCV`，重构版对 custom op 的 memscope / coreType 推断仍有 bug：PIPE_MTE2 custom op 的 out 会被规划到 GM workspace（并误插 cbuf→cbuf load），与本算子 `__cbuf__` 的 C++ ABI 冲突；回退到老版本 pass 即可绕开。
>
> **TODO**：用 `enable_legacy_insert_load_store_for_mix_cv=True`，目前用该option规避。等 bishengir 修复重构版 `InsertLoadStoreForMixCV` 对 custom op 的推断 bug 后，可去掉该 kwarg。

完整示例见 `python/tutorials/tle/custom/test_custom_ops.py`（`test_gather_gm_to_l1`）。

### `gather_gm_to_ub`

```python
tile_v = tle_raw.call(
    "ascend_gather_gm_to_ub",
    src,
    src_index,
    tile_size,
    D,
    out=tile_v,
)
```

参数含义与 `gather_gm_to_l1` 相同，区别是结果写入二维 UB half/bf16 张量。输出第一维 stride 不得小于 `D`。

> **重要**：与 `gather_gm_to_l1` 相同，调用本算子的 kernel 必须传 `enable_legacy_insert_load_store_for_mix_cv=True`（PIPE_MTE2 + `__ubuf__` ABI，原因同上）。
>
> **TODO**：去掉条件同 `gather_gm_to_l1`——等 `InsertLoadStoreForMixCV` 重构版对 custom op 的推断 bug 修复后，该 kwarg 可去掉。

完整示例见 `python/tutorials/tle/custom/test_custom_ops.py`（`test_gather_gm_to_ub`）。

### `gather_mask_builtin_pattern`

```python
[dst, rsvd_cnt] = tle_raw.call(
    "ascend_gather_mask_builtin_pattern",
    src0,
    src1_pattern,
    reduce_mode,
    mask,
    src0_block_stride,
    repeat_times,
    src0_repeat_stride,
    src1_repeat_stride,
    out=[dst, rsvd_cnt],
)
```

- `src0`：UB 一维 half/bf16/uint16/int16/uint32/int32/fp32，源操作数
- `src1_pattern`：立即数，取值范围为[1,7]。1: 每个 repeat 取偶数索引元素；2. 每个 repeat 取奇数索引元素，其他各个值对应的 gather 模式参见 https://www.hiascend.com/document/detail/zh/canncommercial/latest/API/ascendcopapi/atlasascendc_api_07_0071.html
- `reduce_mode`：false, Normal 模式，每次 repeat 操作256 Byts 数据；ture, Counter模式，每次repeat操作 mask 个元素
- `mask`：用于控制每次迭代内参与计算的元素，Normal 模式下建议设为0
- `src0_block_stride`：单次迭代内，src0 不同 datablock 间地址步长
- `repeat_times`：迭代的次数
- `src0_repeat_stride`：src0 迭代间的地址步长
- `src1_repeat_stride`：src1 迭代间的地址步长
- `dst`：UB 一维 half/bf16/uint16/int16/uint32/int32/fp32，目的操作数
- `rsvd_cnt`：dst 中有效元素个数

完整示例见 `python/tutorials/tle/custom/test_custom_ops.py`（`test_gather_mask`）。

### `gather_mask_custom_pattern`

```python
[dst, rsvd_cnt] = tle_raw.call(
    "ascend_gather_mask_custom_pattern",
    src0,
    src1_pattern,
    reduce_mode,
    mask,
    src0_block_stride,
    repeat_times,
    src0_repeat_stride,
    src1_repeat_stride,
    out=[dst, rsvd_cnt],
)
```

- `src0`：UB 一维 half/bf16/uint16/int16/uint32/int32/fp32，源操作数
- `src1_pattern`：UB 一维 uint16/uint32，存储用于 gather 的索引，元素类型的数据长度与 src0 的元素类型的数据长度一致，迭代间间隔由 src1RepeatStride 决定， 迭代内 src1Pattern 连续消耗
- `reduce_mode`：false, Normal 模式，每次 repeat 操作256 Byts 数据；ture, Counter模式，每次repeat操作 mask 个元素
- `mask`：用于控制每次迭代内参与计算的元素，Normal 模式下建议设为0
- `src0_block_stride`：单次迭代内，src0 不同 datablock 间地址步长
- `repeat_times`：迭代的次数
- `src0_repeat_stride`：src0 迭代间的地址步长
- `src1_repeat_stride`：src1 迭代间的地址步长
- `dst`：UB 一维 half/bf16/uint16/int16/uint32/int32/fp32，目的操作数
- `rsvd_cnt`：dst 中有效元素个数

完整示例见 `python/tutorials/tle/custom/test_custom_ops.py`（`test_gather_mask`）。

### `pair_reduce_sum_continuous_mask`

```python
dst = tle_raw.call(
    "ascend_pair_reduce_sum_continuous_mask",
    src,
    repeat_times,
    mask,
    dst_rep_stride,
    src_blk_stride,
    src_rep_stride,
    out=dst,
)
```

- `src`：UB 一维 half/fp32，源操作数
- `repeat_times`：迭代次数，取值范围为[0,255]
- `mask`：表示前面连续的多少个元素参与计算
- `dst_rep_stride`：目的操作数相邻迭代间的地址步长
- `src_blk_stride`：单次迭代内 datablock 的地址步长
- `src_rep_stride`：源操作数相邻迭代间的地址步长，即源操作数每次迭代跳过的 datablock 数目
- `dst`：UB 一维 half/fp32，目的操作数

完整示例见 `python/tutorials/tle/custom/test_custom_ops.py`（`test_pair_reduce_sum`）。

### `sort32`

```python
dst = tle_raw.call(
    "ascend_sort32",
    src0,
    src1,
    repeat_times,
    out=dst,
)
```

- `src0`：UB 一维 fp32，源操作数，存 score
- `src1`：UB 一维 uint32，源操作数，存 index
- `repeat_times`：重复迭代次数，取值范围为[0,255]
- `dst`：UB 一维 fp32，目的操作数，存 proposal 形式的输出

完整示例见 `python/tutorials/tle/custom/test_custom_ops.py`（`test_sort32`）。

### `sort_1d_pack`

```python
proposals = tle_raw.call(
    "ascend_sort_1d_pack",
    src,
    tmp_buf,
    descending,
    TOPK,
    index_offset,
    sort_impl,
    out=proposals,
)
```

proposal 使用两个 float 槽位紧凑存储：

```text
[value0, encoded_index0, value1, encoded_index1, ...]
```

`out` 至少需要容纳 `2 * TOPK` 个 float。`tmp_buf` 是 UB workspace，大小应与所选排序路径匹配。

#### 排序路径

| 路径 | 值 | 适用情况 | 实现 |
| --- | ---: | --- | --- |
| `SORT_IMPL_BASE` | 0 | 通用 fallback；非 4096 segment，或不适合特化路径的场景 | `sort_base.h` |
| `SORT_IMPL_S4096_K129_512` | 1 | 固定 4096 输入、较小 K；当前示例用于 `128 < K <= 512` | `sort_s4096_k129_512.h` |
| `SORT_IMPL_S4096_K1_128_K2048` | 2 | 固定 4096 输入；很小 K 可 early-stop，K == 2048 使用固定树归并 | `sort_s4096_k1_128_k2048.h` |

三条路径由调用方通过 `sort_impl` 选择，C++ 只执行 switch 分发；未知值回退到 BASE，见 `sort_ops/sort_1d_pack.cpp:19-36`。

推荐的选择策略（`seg_len` 为每段输入长度，`K` 为本段需要保留的 proposal 数，即 `min(TOPK, seg_len)`）为：

```text
seg_len == 4096 且 0 < K <= 128  → S4096_K1_128_K2048
seg_len == 4096 且 128 < K <= 512 → S4096_K129_512
seg_len == 4096 且 K == 2048      → S4096_K1_128_K2048
其他情况                           → BASE
```

单算子正确性测试见 `python/tutorials/tle/custom/test_custom_ops.py`（`test_sort_1d_pack`，覆盖三条路径）。

三条路径简述：

- **BASE**：生成 index，通过 `vbitsort` 形成初始 proposal，再用 `vmrgsort4` 做通用多级归并；
- **S4096_K129_512**：把 4096 个输入拆成四个 1024 元素 chunk，各自排序后进行四路 exhaustion merge；
- **S4096_K1_128_K2048**：按 `32 → 128 → 512 → 2048` proposal 的层级归并，小 K 可在中间层提前停止，K == 2048 走固定树。

### `merge_exhaust_sort4`

```python
out_buf, consumed = tle_raw.call(
    "ascend_merge_exhaust_sort4",
    src_proposals,
    ways,
    off0, off1, off2, off3,
    len0, len1, len2, len3,
    out=[out_buf, consumed],
)
```

- `off0..off3`：每一路的起始偏移，单位为 proposal；
- `len0..len3`：每一路的 proposal 数量，`0` 表示该路无效；
- `out[0]`：归并后可安全确定的有序 proposal 前缀；
- `out[1]`：至少四个 int32，记录原始四路本次消耗的 proposal 数量。

该算子只执行一次归并。多轮加载、cursor 推进和完整归并由调用方负责。

示例见 `python/tutorials/tle/custom/test_custom_ops.py`（`test_merge_exhaust_sort4`）。

### `mrgsort`

```python
dst = tle_raw.call(
    "ascend_mrgsort",
    src_proposals,
    off0,
    off1,
    off2,
    off3,
    len0,
    len1,
    len2,
    len3,
    if_exhausted_suspension,
    valid_bit,
    repeat_times,
    out=dst,
)
```

- `src_proposals`：UB 一维 fp32，proposal 形式的源操作数，src_proposals[off0..off3]即各路输入，通常是sort32的输出。
- `off0..off3`：各路输入在 src_proposals 上的偏移
- `len0..len3`：各路输入的前面多少个元素参与归并排序
- `if_exhausted_suspension`：是否在任意一路输入的数据耗尽后提前退出排序
- `valid_bit`：有效队列个数，只能是3、7、15。3：前两路输入有效，7：前三路输入有效，15：四路输入全部有效
- `repeat_times`；迭代次数，每一次源操作数和目的操作数跳过四个队列总长度。参数生效条件参见https://www.hiascend.com/document/detail/zh/canncommercial/latest/API/ascendcopapi/atlasascendc_api_07_0232.html
- `dst`：UB 一维 fp32，目的操作数，存 proposal 形式的输出

完整示例见 `python/tutorials/tle/custom/test_custom_ops.py`（`test_mrgsort`）。

### `unpack_sort`

```python
values, indices = tle_raw.call(
    "ascend_unpack_sort",
    src_proposals,
    topk,
    out=[values, indices],
)
```

输出顺序固定：

```text
out[0] = UB float dst_value
out[1] = UB int32 dst_index
```

`src_proposals` 的有效 view 应覆盖 `2 * topk` 个 float 槽位。示例见 `python/tutorials/tle/custom/test_custom_ops.py`（`test_unpack_sort`）。


## 编译方法

### 默认自动编译

正常构建工程时，CMake 会直接调用 `ccec` / `llvm-link` 生成或更新 `custom_ops.bc`。规则位于 `third_party/tle/dsa/dialect/lib/CMakeLists.txt`：每个算子的 `.cpp` 按各自 aicore 架构编译为独立 `.bc`（中间产物在构建目录 `ascend_custom_ops/` 下），4 个 Template 源码编译后一起 `llvm-link` 成 `custom_ops.bc`。

```bash
rm -rf build
FLAGTREE_BACKEND=ascend MAX_JOBS=32 \
  python3 -m pip install -e . --no-build-isolation -v
```

当 `custom_ops.bc` 不存在，或某个算子声明的 C++ 源码依赖发生变化时，CMake 只重新编译受影响的算子并重新 link。

### 修改 C++ 实现后手动编译

如果只修改了 custom op 的 C++ 实现，并且 Python 注册和 C++ ABI 没有变化，可以直接运行：

```bash
cd /root/xcs_flagtree/python/triton/experimental/tle/language/dsa/ascend/custom_ops
./build_custom_ops.sh
```


## compare_scalar

`compare_scalar(src, scalar, cmpMode, count, out=mask)` 生成 packed 掩码。
接口暴露 AscendC `CompareScalar` API 的全部参数：`cmpMode` 为编译期整数，
取 CANN CMPMODE 枚举值（`utils/kernel_utils_mode.h`，0=LT、1=GT、2=EQ、
3=LE、4=GE、5=NE）；`count` 为参与比较的元素个数，必须等于 src 的元素数。
scalar 以 FP32 传入，比较前转换为源类型。src 为一维连续 UB FP16/FP32[N]，
mask 为 uint16[N/16]，FP32 还支持直接输出 uint32[N/32] 以匹配
`gather_mask_custom_pattern`，低位对应较早的元素。
所有缓冲区 32 字节对齐且互不重叠。
FP32 N 为 256..4096 的 2 的幂；FP16 为 256..32768 的 2 的幂。
比较遵循 ordered 语义：涉及 NaN 的判定结果一律为 false（包括 NE），与
vcmpvs_* 硬件行为一致；这与 NumPy 的 `not_equal(NaN, s) == True` 不同。

实现参考 CANN 9.1 `dav_c220/kernel_operator_vec_cmp_impl.h` 中的
`CompareScalarCompute`（Level 2）和 `VcmpvsIntrinsicsImpl`，直接使用
`vcmpvs_lt/gt/eq/le/ge/ne` intrinsic，按 252 个 repeat 分段保持掩码对齐，
默认 repeat 参数 {1, 1, 8, 8}。不调用 AscendC 高层 API，也不在 op 内插入
pipeline barrier；前后序由调用方保证。

```python
# CMPMODE::GE = 4
mask = tle_raw.call("ascend_compare_scalar", values, scalar, 4, N,
                    out=tl.full((N // 16,), 0, tl.uint16))
```

测试：`python3 python/tutorials/tle/custom/test_compare_scalar.py`。

GatherMask、Sort32 和 MrgSort 复用 [PR #1159](https://github.com/flagos-ai/FlagTree/pull/1159)，
本 PR 不重复实现或注册。原 `gather_mask` 调用需迁移为 `gather_mask_custom_pattern`：
FP16 掩码为 uint16，FP32 调用 CompareScalar 时直接分配 uint32[N/32] 输出；
不对 packed 掩码做数值归约或数值转换。数量输出改为 int64。
原 `sort32` 需提供 repeat_times，索引接口使用 int32 位模式。
原 `merge_sort4` 改为 `mrgsort`，显式传入 proposal 偏移、各路长度、valid_bit 和 repeat_times。
这些是调用接口迁移，不是新增算法。#1159 合并前，组合算子验证需同时包含两个 PR。

## cast_int4_to_fp16

`cast_int4_to_fp16(src, roundMode, count, out=values)` 将 UB 中的 packed
signed INT4 解包为 FP16。接口暴露 AscendC `Cast` API（Level 2）的全部参数：
`roundMode` 为编译期整数，但当前设备 int4b_t→half 只支持 `CAST_NONE`（0）；
`count` 为输出元素个数，必须等于 `2*N`。实现参考 CANN 9.1
`dav_c220/kernel_operator_vec_vconv_impl.h` 的 `CastImpl`（Level 2）及其
int4b_t→half 特化，直接使用 `vconv_s42f16` intrinsic，并设置 count mask、
步长及恢复 mask 状态。不调用 AscendC 高层 API，也不在 op 内插入
pipeline barrier；前后序由调用方保证。

输入 `src` 是一维 `uint8[N]`，N 为 32 至 8192 的 2 的幂；输出 `out`
必须是一维 `float16[2*N]`。输入、输出连续、32 字节对齐且互不重叠。
每个字节先输出低 4 位，再输出高 4 位，均按二进制补码解释为 [-8, 7]。
例如 `0x78` 输出 `[-8, 7]`，`0xF0` 输出 `[0, -1]`。

```python
packed = tl.load(X + tl.arange(0, N))  # uint8[N]
values = tl.full((2 * N,), 0, tl.float16)
values = tle_raw.call("ascend_cast_int4_to_fp16", packed, 0, 2 * N, out=values)  # CAST_NONE
```

该接口不处理 uint4b8 的零点、不乘 scale、不进行 GM 访问或 MoE 调度。
若源格式是 uint4b8，需要调用方先转换成这里约定的 signed INT4 编码。
普通类型转换、广播与乘法可以继续由 Triton 表达。

普通及 mix 两套入口均构建到现有 `custom_ops.bc`。测试入口为
`python python/tutorials/tle/custom/test_cast_ops.py`，也已接入
`test_custom_ops.py`。测试包含全部字节编码、不同块大小和参数校验，以及
4096 字节 tile 与 Triton `tl.interleave` 拆 nibble 再 `.to(tl.float16)` 的耗时对比。

## flip

`flip(src, tmp, out=dst)` 将 2D UB tile 沿最后一维整体倒序。CANN 内置 flip 走
`hivm::VFlipOp` 库函数 `flip_1d`，为逐元素标量循环，在大规格下性能不理想，故设计该算子。

- `src`：2D UB 张量，最后一维须被一个 tile 完整覆盖；行字节数为 512 的倍数时走
  向量化路径（int8/uint8 ≥ 512 元素走 `scatter_vnchwconv_b8`，fp16/bf16 ≥ 256 元素
  及 fp32/int32 ≥ 128 走 b16），否则回退与库 `flip_1d` 相同的标量循环
- `tmp`：同 dtype 的 2D UB scratch，至少 512 字节（如 fp16 用 `(1, 256)`），仅作
  逐 chunk 中转，标量路径不触碰
- `out`：与 src 同 shape/dtype 的 2D UB 目的张量

```python
t = tl.full((1, 256), 0, tl.float16)
y = tl.full((BLOCK_M, N), 0, tl.float16)
y = tle_raw.call("ascend_flip", x, t, out=y)
```

完整示例见 `python/tutorials/tle/custom/test_flip_ops.py`

## CANN 9.1 / 9.2 原生 Cube 原语与分页 FP8 反量化（`data_copy_gm2l1_nd2nz` / `load_data_*` / `mmad_*` / `fixpipe_l0c2gm` / `dequant_e4m3_ue8m0_rows`）

本组 Cube 算子 1:1 对齐 CANN 9.1/9.2 `dav_c220` `basic_api` 实现，结构体参数均按 `basic_api/kernel_struct_*.h` 中的**结构体成员声明顺序**展开为位置参数（注意部分结构体如 `LoadData2DParams` 的成员声明顺序与 C++ 构造函数参数顺序不同），保留原字段名、整数位宽与硬件单位：

- `data_copy_gm2l1_nd2nz(src, ndNum, nValue, dValue, srcNdMatrixStride, srcDValue, dstNzC0Stride, dstNzNStride, dstNzMatrixStride, out=dst_l1)`：对应 `DataCopyGM2L1ND2NZImplBase`（`Nd2NzParams`），声明为 `CUBE / PIPE_MTE2`。`src` 为 GM Triton 指针（如 `ptr + off`）或 1D/2D `tl.make_block_ptr`（C++ 侧通过 `memref_t<__gm__ T, 1|2> *` 传入），元素类型须与 `out` 一致；`out` 支持 1D..4D L1（`#cbuf`）张量及 `tle.dsa.subview`，支持 B8/B16 类型。算子内部不插入同步，调用方自行管理 `MTE2_MTE1` 同步。
- `load_data_l12l0a(dst, src, startIndex, dstGap, srcStride, ifTranspose, repeatTimes, sid, addrMode)` 与 `load_data_l12l0b(...)`：对应 `LoadData2DL12L0ACal` / `LoadData2DL12L0BCal`（`LoadData2DParams` 成员声明顺序），支持 INT8/BF16。因 BiShengIR 仅支持 `UB | L1 | L0C` 内存空间的 `memref.alloc`（尚不支持 L0A/L0B 分配），`dst` 使用 32 位 L0A/L0B 字节偏移；`addrMode` 须为编译期 0。
- `load_data_l12l0b_transpose(dst, src, startIndex, repeatTimes, srcStride, dstGap, dstFracGap, addrMode)`：对应 `LoadData2DL12L0BTransposeCal`（`LoadData2dTransposeParams` 成员声明顺序），支持 INT8/BF16，`dst` 为 32 位 L0B 字节偏移，`addrMode` 须为编译期 0。
- `mmad_s8` / `mmad_bf16(fm, filter, m, n, k, isBias, fmOffset, enSsparse, enWinogradA, enWinogradB, unitFlag, kDirectionAlign, cmatrixSource, cmatrixInitVal, out=dst_l0c)`：对应 `MmadCal`（`MmadParams` 成员声明顺序），`fm`/`filter` 为 32 位 L0A/L0B 字节偏移，`dst_l0c` 为编译器分配的 1D..4D L0C（`#cc`）张量（`fmOffset=0` 及 `enSsparse/enWinogradA/enWinogradB=False` 须为编译期常量）。由于 L0A/L0B 字节偏移不携带输入元素类型信息，拆分为 `mmad_s8` 与 `mmad_bf16` 两个算子。
- `fixpipe_l0c2gm(dst, src, nSize, mSize, srcStride, dstStride, quantPre, deqScalar, ndNum, srcNdStride, dstNdStride, reluEn, unitFlag, isChannelSplit)`：对应 `FixpipeL0C2GMImpl`（`FixpipeParamsV220` 成员声明顺序，`CFG_ROW_MAJOR`）。`dst` 为 GM Triton 指针（如 `ptr + off`）或 1D/2D `tl.make_block_ptr`（C++ 侧通过 `memref_t<__gm__ DstT, 1|2> *` 传入），按 `__builtin_index_put` / `__builtin_scatter_store` 约定作为首参传入（因 `hivm.hir.custom` 的 `outs` 仅接受 tensor/memref），且元素类型须与模式输出类型匹配（`int32` / `float16` / `float32` / `bfloat16`）；`src` 为 1D..4D L0C 张量；`quantPre` 使用 `common.py` 中导出的编译期常量 `QUANT_MODE_NO_QUANT`（0）/ `QUANT_MODE_DEQF16`（11）/ `QUANT_MODE_F322BF16`（16）；`isChannelSplit` 须为编译期 `False`。每次调用会按参数设置 `ND_PARA` / `DEQSCALE`，但不插入 `pipe_barrier(PIPE_FIX)` 以允许双缓冲 L0C 连续流水搬出（与 AscendNPU-IR `Fixpipe.cpp` 及 `FixpipeL0C2L1Impl` 一致）；若调用方需要显式排空 `PIPE_FIX`，可调用 `tle.dsa.tile_pipe_barrier(5)`（CommonIR `PIPE_FIX`）。注意：对编译器分配的 L0C（`#cc`）张量，BiShengIR 会自动插入 `PIPE_M <-> PIPE_FIX` 同步，调用方无需再对同一缓冲手动发送 `M → FIX` / `FIX → M` 事件（避免与编译器自动分配的 `EVENT_ID0` 冲突）。
- `dequant_e4m3_ue8m0_rows(win_pool, cmp_pool, ori_table, cmp_table, cmp_indices, first_row, win_start, win_count, count, ori_cols, cmp_cols, max_cmp, has_indices, page_stride, record_bytes, scale_offset, page_slots, dst, scratch)`：在 VECTOR 核上直接读取实时块表（`ori_table`/`cmp_table`）及可选稀疏索引（`has_indices != 0` 时的 `cmp_indices`），按同页连续 run 合并 GM → UB DMA，将固定 576 字节记录（448 个 E4M3FN 值 + 64 个 BF16 RoPE 尾列）结合每 token 8 字节 UE8M0 分组 scale（每 64 列 1 字节）反量化并原位写入 GM BF16 `[rows, 512]`；越界行、非法索引（`< 0` 或 `>= max_cmp`）或无效页号（`< 0`）安全跳过并输出 `+0.0` BF16；`scratch` 为调用方分配的 `[rows, 832]` UB BF16 工作区（`rows` 为 8 的正整数倍且总大小不超过 192 KiB）。E4M3FN 解码保留正负零、次正规数和 NaN，并在 FP32 域应用 `2**(s-127)` 后最近偶数舍入至 BF16。
- 流水事件使用已有的 `tle.dsa.tile_set_flag(producer, consumer, event_id)` 和 `tile_wait_flag`。流水线和事件号须在编译期确定，流水线编号遵循 CommonIR 的 `tile.Pipe` 枚举。

> **重要**：与 `gather_gm_to_l1` 相同，在 CANN 9.1.0 / 9.2.1（bishengir 1.2.0 / 2.0.0）上调用 `data_copy_gm2l1_nd2nz`（`PIPE_MTE2` + `__gm__`→`__cbuf__`）、`fixpipe_l0c2gm`（`PIPE_FIX` + `__cc__`→`__gm__`）或 `dequant_e4m3_ue8m0_rows` 的 kernel 必须在 launch 时传 `enable_legacy_insert_load_store_for_mix_cv=True`，以规避新版 `InsertLoadStoreForMixCV` 对跨 GM/片上自定义算子单一 `pipe` 推断 memscope 的缺陷；待 BiShengIR 修复后可去掉该 kwarg。

完整测试见 `python/tutorials/tle/custom/test_cube_native_ops.py`（亦已接入 `test_custom_ops.py`）。

## @dialect(name="cann")：算子层面混合语言编程

除上面的 OP扩展框架 字符串注册表入口外，用户自备的 AscendC 源码/bitcode 可通过
TLE Raw 抽象（`triton.experimental.tle.raw.dialect`）接入，实现算子层面的混合
语言编程。调用形态与 GPU 侧 `@dialect(name="cuda"/"mlir")` 一致，但混写粒度
不同：GPU 上可做到 kernel 级混写（如 MLIR EDSL 整段内联为 kernel 的计算
region）；Ascend 上 ccec 产物是私有 aicore target 的 bitcode，无法走
`tle.dsl_region` 内联路径，只能在单个算子粒度上以 extern function 形式混入：

```python
from triton.experimental.tle.raw import dialect
import triton.experimental.tle.language.raw as tle_raw

# 方式一：format="bitcode"，直接引用预编译 bc 文件
@dialect(
    name="cann",
    format="bitcode",                                    # 省略则默认输入为源码
    file=CUSTOM_OPS_DIR / "custom_add.bc",               # 假设已手动编译出目标算子的 bc 文件
    extern_func_name="custom_gather_gm_to_ub_half",      # .bc 内的导出符号名
    pipeline={"core": "vector", "pipe": "PIPE_MTE2"},    # 结构化 pipeline 元数据
)
def gather_gm_to_ub_bc(*args, **kwargs):
    ...

# 方式二：省略 format，输入为用户自备的 AscendC 源码
# 首次调用时由 ccec JIT 编译为 bitcode 并缓存在 ~/.triton/cache 下；
# 完整示例见 python/tutorials/tle/custom/test_dialect_custom_ops.py
@dialect(
    name="cann",
    file="add.cpp",
    extern_func_name="custom_add_int32",
    pipeline={"core": "vector", "pipe": "PIPE_V"},
)
def add_int32(*args, **kwargs):
    ...

@triton.jit
def custom_add_kernel(a, b, out, N_ELEMENTS: tl.constexpr):
    ...

    out_t = tle_raw.call(add_int32,
                         [tle.dsa.to_tensor(a_ub), tle.dsa.to_tensor(b_ub), out_t],
                         output_indices=[2])
```

## Toolchain requirement

These primitives use the native Ascend custom-op compilation path and the
prebuilt `custom_ops.bc`. The selected toolchain must support that path,
including `hivm.hir.custom` lowering and its calling convention. This package
does not provide CANN 9.0 ABI adapters or IR rewriting.
