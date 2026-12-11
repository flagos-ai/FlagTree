# Flagtree 第三方后端 - RPU 加速器支持

## 概述

Flagtree 第三方后端针对 **Rhino RPU** 加速器，提供 Triton 编译器后端以及测试套件，用于在 RPU 硬件平台上开发和部署 Triton kernel。

Rhino RPU 是**辉羲智能**（Huixi Intelligence，[rhino.auto](https://www.rhino.auto/)）的 AI 加速器；辉羲智能是一家面向具身智能和自动驾驶、研发高性能低功耗智能计算平台与芯片的公司。

> English: [README.md](./README.md)

## 前提条件

- aarch64 Linux 板上具备 RPU 设备节点 (`/dev/rpu`) 与内核驱动
- Hxcc 工具链（提供 `bin/hxcc`）
- RPU 启动运行时**库** `rhino-launch-kernel`（提供 `librhino_launch.so`），以及基于它构建的 `launch_kernel_runner` CLI（见「板上 launch_kernel 验证」）
- 最小 24 GB 内存、60 GB 可用磁盘（24 核板上首次干净构建约 18-25 分钟）
- Python 3.10+，`cmake >= 3.20`，`ninja`，较新的 `pip`

## 环境准备

### 1. 拉取源代码

```bash
cd ~
git clone https://github.com/flagos-ai/FlagTree.git
cd FlagTree
git checkout main
```

### 2. 安装 RPU 驱动与运行时

按厂商说明安装 RPU 内核驱动（提供 `/dev/rpu`）与 `rhino-launch-kernel` 运行时**库**（`librhino_launch.so`，板上 launch_kernel 测试要用）。验证设备节点：

```bash
ls /dev/rpu
```

### 3. 准备 Hxcc 工具链

RPU 后端使用官方 Hxcc 1.1.0编译器及配套头文件，将生成的 RPU-C 编译为可执行 REF。将 `HXCC_ROOT` 指向包含 `bin/hxcc` 的工具链安装目录：

```bash
# 工具链目录布局：
#   $HXCC_ROOT/bin/hxcc
#   $HXCC_ROOT/lib/...
export HXCC_ROOT=/opt/rpu/hxcc
```

联系厂商获取工具链。

## 构建与安装

### 1. 配置构建环境

```bash
export FLAGTREE_BACKEND=rpu
export MAX_JOBS=8                # 按可用内存调整
```

### 2. 安装 Python 依赖

```bash
cd ~/FlagTree/python
pip3 install -r requirements.txt
```

### 3. 构建并安装

```bash
cd ~/FlagTree

# 首次构建
pip3 install . --no-build-isolation -v

# 源码修改后重新构建
pip3 install . --no-build-isolation --force-reinstall -v
```

Triton 支持库在首次 setup 时自动从公共 oaitriton blob 下载，无需手动操作。

## 编译算子配置

每个配置声明算子族的数据布局、计算精度与启动网格。按前文设置
`HXCC_ROOT`，并在编译主机执行 `export TRITON_RPU_ACTIVE=1` 启用
RPU AOT 驱动。

```python
from triton.backends.rpu.profile import (
    compile_profile, get_fa_profile, get_pl_profile,
)

attention = compile_profile(get_fa_profile("packed_a"), board=True)
linear = compile_profile(get_pl_profile("PL-PACKED-C-O"), board=True)

print(attention.asm["ttir"], attention.asm["rpuplan"])
print(linear.asm["rpurc"], linear.asm["rpuelf"])
```

| 算子族 | packed 预设 | 计算精度与布局 |
| --- | --- | --- |
| FlashAttention | `packed_a`、`packed_b`、`packed_c` | 各预设指定注意力形状、打包布局与标量参数。 |
| ParallelLinear | `PL_PROFILES` 中的 16 个配置 | FP16 输入、打包权重与输出；完整局部 K 上以 FP32 累加，随后加可选偏置并舍入为 FP16。 |

`FA_PROFILES` 与 `PL_PROFILES` 列出 [backend/presets.py](./backend/presets.py)
中的可选模型预设；原有 `triton.backends.rpu.profile` 导入方式保持兼容。`fa_profile()` 和
`pl_profile()` 可在支持的契约范围内构造自定义配置；`pl_profile()` 还支持
K128 分块间 FP16 进位。两类算子统一使用 `RPUProfileContract.validate()`
与 `compile_profile()`。packed FA 预设使用八核及其推导的启动网格；PL 的核数与
分块可在契约的对齐及 SPM 容量限制内配置。

### 自定义 kernel 与支持布局

`compile_profile()` 是构造 Triton kernel 的便利入口。标准后端也接受
`triton.compile(ASTSource(...), target=GPUTarget("rpu", "rpu-v1", 1))`
编译用户自行编写的 kernel；其计算图及布局/ABI 属性须满足相同的 matcher
和 Plan 校验。标准入口参考[独立 kernel 编译测试](./python/test/unit/test_rpu_compile_independent_kernels.py)，
FA/PL 属性构造参考[算子族编译适配器](./backend/compile.py)。

| 布局／算子族 | 执行契约 |
| --- | --- |
| FA packed KV cache | 1–8 核，packed KV heads 整除核数，Q/KV tile 为 16–128 的二次幂，FP16 存储维度 D16–D256；mask 与逻辑尾部由 `FAConfig.validate()` 检查。 |
| FA image minibatch | 八核；Q/KV tile 大小均为不小于 16 的二次幂，且须整除单图跨度，且每图至少包含两个 Q tile。 |
| packed FA 布局 | 三种固定的形状、布局及 ABI 契约；新 workload 的语义满足通用布局时使用通用配置。 |
| FP16 PL | 行／列切分及可选 bias；`full_f32` 与 `panel_half_carry` 分别规定累加和舍入方式。 |

FA 和 PL profile 均使用 FP16 输入输出张量，FP32 输入输出留待后续支持。

通用 FA 的查询长度和每核 Q 行步长上限为 32767。packed KV 与加性 mask 的字节偏移须落在 32 位有符号寻址范围内。启动网格各维上限为 65535。

模型形状与调优参数位于可选预设模块。固定 packed 布局的约束仍由 matcher
和 verifier 检查，用于保证生成图与外部 ABI 一致。

例如，将以下独立 add kernel 保存为 Python 文件后执行：

```python
import triton
import triton.language as tl
from triton.compiler import ASTSource
from triton.backends.compiler import GPUTarget

@triton.jit
def add(out, x, y, N: tl.constexpr):
    i = tl.arange(0, N)
    tl.store(out + i, tl.load(x + i) + tl.load(y + i))

source = ASTSource(add, signature={"out": "*fp16", "x": "*fp16", "y": "*fp16"},
                   constexprs={(3,): 256})
kernel = triton.compile(source, target=GPUTarget("rpu", "rpu-v1", 1),
                        options={"num_warps": 1})
print(kernel.asm["rpurc"])
```

### Lowering 与执行

编译路径为 Triton → TTIR → Plan → RPU-C → 指令 → 二进制。
`kernel.asm` 提供 `ttir`、`rpuplan`、`rpuexec`、`rpurc`，以及 `rpuelf` 中的可执行 REF 字节。实现入口为 [backend/compile.py](./backend/compile.py) 和
[backend/kernel_source.py](./backend/kernel_source.py)；
[RPUProfileMatcher](./lib/RPUTransforms/RPUProfileMatcher.cpp) 检查支持的图模式，
再进行 Plan 校验与 RPU-C 生成。

当前采用 AOT 编译后由外部 runtime 启动，尚未实现 Triton JIT launcher。
`board=True` 选择板卡 ABI。仓库内的 `profile_runner` 与算子族板测负责
准备 DDR/SPM 打包缓冲区，并通过厂商启动运行时执行 FA/PL。`contract.cores` 指定物理核数，`contract.launch_grid`
指定每核网格。派发前调用 `contract.validate_launch(cores=cores, grid=grid)`。
PL 的 `contract.grid[2]` 是逻辑核索引；行切分产生各核部分和，由调用方归约，
列切分产生各核对应的输出列。完整 K 累加的 PL 签名为 `(y, x, w[, bias])`。

SPM [启动工具](./tools/launch_runner/README.md) 提供 `--cores`、`--grid`
以及必填的 ELF 绑定元数据 `--metadata`。自动 `block_split` 对支持的 add 图
进行切分；FA/PL 使用各自配置定义的分片与启动网格。

### 新增算子族

在公共[契约](./backend/contract.py)、[kernel 构造器](./backend/kernel_source.py)
和[编译入口](./backend/compile.py)中扩展实现，然后补充
[RPUProfileContract.h](./lib/RPUTransforms/RPUProfileContract.h) 的 C++ 校验、
[RPUProfileMatcher.cpp](./lib/RPUTransforms/RPUProfileMatcher.cpp) 的图识别及
相应 Plan verifier/emitter，并在 [python/test/unit](./python/test/unit) 增加算子族测试。

## 测试验证

### 单元测试

编译测试会调用真实工具链，因此先设好 `HXCC_ROOT`（即包含 `bin/hxcc` 的目录）。未设或路径不存在时，测试会以明确信息中止并指出缺哪个变量。

```bash
cd ~/FlagTree
export HXCC_ROOT=/opt/rpu/hxcc
unset TRITON_RPU_ACTIVE
pytest -s third_party/rpu/python/test/unit
```

测试套件覆盖编译流水线与各类算子。

单元测试与板上启动测试使用官方 Hxcc 1.1.0编译器及配套头文件。生成算子与原生 RPU-C 性能对照使用同版编译器与编译选项。单独检查公共配置入口可执行
`pytest -q third_party/rpu/python/test/unit/test_rpu_profile_contract.py`。

### 板上数值验证

从与后端相同的 checkout 构建启动工具。已安装的厂商运行时须提供 CMake
包、头文件与设备库。

```bash
cmake -S third_party/rpu/tools/launch_runner -B build/rpu-launch-runner \
    -DCMAKE_PREFIX_PATH=/path/to/rhino-launch-kernel/install
cmake --build build/rpu-launch-runner --parallel 2
export RPU_LK_RUNNER=$PWD/build/rpu-launch-runner/launch_kernel_runner
export RPU_PROFILE_RUNNER=$PWD/build/rpu-launch-runner/profile_runner
python3 third_party/rpu/python/test/board/lk_board_smoke.py --require-board --cores 1 2 4 8
python3 third_party/rpu/python/test/board/test_rpu_flashattention.py --require-board
python3 third_party/rpu/python/test/board/test_rpu_parallel_linear.py --require-board
```

在空闲板卡上执行，需具备 `/dev/rpu`、NumPy 及上述编译器环境。
SPM smoke 检查各选定物理核的输出与保护区。FA/PL 测试通过
`compile_profile()` 编译，按配置的启动几何运行实际生成的 ELF，并以
确定输入对照 NumPy 参考值。FA/PL 要求每个元素满足
`abs(actual - reference) <= 0.005 + 0.01 * abs(reference)`，
同时各 head/各核的余弦相似度不低于 0.9999，输出保护区保持完整。
FA 覆盖原控制输入及非均匀 attention 输入；CPU 回归要求输出减半和
以 masked V 均值替代 attention 的错误结果均被拒绝。
`--require-board` 将执行环境缺失作为失败处理。

编译与执行位于不同主机时，在编译机使用 `--prepare-only --output DIR`，
在板卡设置 `RPU_PROFILE_RUNNER` 并对准备好的 case 目录执行
`python3 third_party/rpu/python/test/board/_profile_board.py DIR/CASE`，
再在编译机使用 `--check-only --output DIR`。保留准备的文件、输出及执行
回执；checker 在比较数值前会核对已记录的产物身份。

ABI 说明及随后端包构建的可选方式见[启动工具](./tools/launch_runner/README.md)。
