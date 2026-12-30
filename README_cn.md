[<img width="2182" height="602" alt="github+banner-20260130" src=".github/assets/banner-20260130.png" />](https://flagos.io/)
[中文版|[English](./README.md)]

<div align="right">
  <a href="https://www.linkedin.com/company/flagos-community" target="_blank">
    <img src=".github/assets/Linkedin.png" alt="LinkIn" width="32" height="32" />
  </a>

  <a href="https://www.youtube.com/@FlagOS_Official" target="_blank">
    <img src=".github/assets/youtube.png" alt="YouTube" width="32" height="32" />
  </a>

  <a href="https://x.com/FlagOS_Official" target="_blank">
    <img src=".github/assets/x.png" alt="X" width="32" height="32" />
  </a>

  <a href="https://www.facebook.com/flagosglobalcommunity" target="_blank">
    <img src=".github/assets/Facebook.png" alt="Facebook" width="32" height="32" />
  </a>

  <a href="https://discord.com/invite/ubqGuFMTNE" target="_blank">
    <img src=".github/assets/discord.png" alt="Discord" width="32" height="32" />
  </a>
</div>

<img width="90" height="514" alt="FlagTree" src=".github/assets/FlagTree.png" />

FlagTree 是 [FlagOS](https://flagos.io/) 的一部分。
FlagOS 是一个面向多元AI芯片的开源、统一系统软件栈，旨在打通模型、系统与芯片层，培育开放协作的生态系统。
它支持 “一次开发，多芯运行” 的工作流，兼容多样化的 AI 加速芯片。
它释放硬件性能潜力，消除各类 AI 芯片专用软件栈之间的碎片化问题，并大幅降低大模型在多种 AI 硬件移植与维护的成本。

FlagTree 是面向多种 AI 芯片的开源、统一编译器。
FlagTree 致力于打造多元 AI 芯片编译器及相关工具平台，发展和壮大 Triton 上下游生态。
项目当前处于初期，目标是兼容现有适配方案，统一代码仓库，快速实现单仓库多后端支持。
对于上游模型用户，提供多后端的统一编译能力；
对于下游芯片厂商，提供 Triton 生态接入范例。

## 多后端支持

各后端基于不同版本的 Triton 适配，因此位于不同的主干分支。
各主干分支均为保护分支且地位相等，表格中所有后端均搭建了 CI/CD Runner。
有些后端适配了多个 Triton 版本，表格中仅展示最新版本。

|主干分支|厂商  |后端   |Triton 版本      |用户指引    |
|:-------|:-----|:------|:----------------|:-----------|
|[main](https://github.com/flagos-ai/flagtree/tree/main)|NVIDIA<br>NVIDIA TileIR<br>AMD<br>Enflame（燧原）<br>ILUVATAR（天数智芯）<br>HYGON（海光信息）<br>Moore Threads（摩尔线程）<br>DAMO ACADEMY（阿里达摩院）<br>Huawei Ascend（华为昇腾）<br>Huixi（辉羲智能）<br>MetaX（沐曦股份）<br>Sunrise（曦望芯科）<br>KLX<br>T-Head（平头哥）<br>SpacemiT（进迭时空）<br>Tsingmicro（清微智能）<br>EVAS Intelligence（奕行智能）|[nvidia](/third_party/nvidia/)<br>[tileir](/third_party/tileir/)<br>[amd](/third_party/amd/)<br>[enflame](/third_party/enflame/)<br>[iluvatar](/third_party/iluvatar/)<br>[hcu](/third_party/hcu/)<br>[mthreads](/third_party/mthreads/)<br>[damoacademy](/third_party/thrive/)<br>[ascend](/third_party/ascend/)<br>[rpu](/third_party/rpu/)<br>[metax](/third_party/metax/)<br>[sunrise](/third_party/sunrise/)<br>[xpu](/third_party/xpu/)<br>[ppu](/third_party/ppu/)<br>[spacemit](/third_party/spacemit/)<br>[tsingmicro](/third_party/tsingmicro/)<br>[evas](/third_party/evas/)|3.6|[nvidia guide](https://github.com/flagos-ai/FlagTree/wiki/User-manual-for-nvidia)<br>[tileir guide](https://github.com/flagos-ai/FlagTree/wiki/User-manual-for-tileir)<br>[amd guide](https://github.com/flagos-ai/FlagTree/wiki/User-manual-for-amd)<br>[enflame guide](https://github.com/flagos-ai/FlagTree/wiki/User-manual-for-enflame)<br>[iluvatar guide](https://github.com/flagos-ai/FlagTree/wiki/User-manual-for-iluvatar)<br>[hcu guide](https://github.com/flagos-ai/FlagTree/wiki/User-manual-for-hcu)<br>[mthreads guide](https://github.com/flagos-ai/FlagTree/wiki/User-manual-for-mthreads)<br>-<br>[ascend guide](https://github.com/flagos-ai/FlagTree/wiki/User-manual-for-ascend)<br>[rpu guide](https://github.com/flagos-ai/FlagTree/wiki/User-manual-for-rpu)<br>[metax guide](https://github.com/flagos-ai/FlagTree/wiki/User-manual-for-metax)<br>[sunrise guide](https://github.com/flagos-ai/FlagTree/wiki/User-manual-for-sunrise)<br>[xpu guide](https://github.com/flagos-ai/FlagTree/wiki/User-manual-for-xpu)<br>[ppu guide](https://github.com/flagos-ai/FlagTree/wiki/User-manual-for-ppu)<br>[spacemit guide](https://github.com/flagos-ai/FlagTree/wiki/User-manual-for-spacemit)<br>[tsingmicro guide](https://github.com/flagos-ai/FlagTree/wiki/User-manual-for-tsingmicro)<br>[evas guide](https://github.com/flagos-ai/FlagTree/wiki/User-manual-for-evas)|
|[triton_v3.8.x](https://github.com/flagos-ai/flagtree/tree/triton_v3.8.x)|Intellifusion（云天励飞）|[intellifusion](https://github.com/flagos-ai/FlagTree/blob/triton_v3.8.x/third_party/intellifusion/)|3.8|-|
|[triton_v3.7.x](https://github.com/flagos-ai/flagtree/tree/triton_v3.7.x)|Tsingmicro（清微智能）|[tsingmicro](https://github.com/flagos-ai/FlagTree/blob/triton_v3.7.x/third_party/tsingmicro/)|3.7|[tsingmicro guide](https://github.com/flagos-ai/FlagTree/wiki/User-manual-for-tsingmicro)|
|[triton_v3.5.x](https://github.com/flagos-ai/flagtree/tree/triton_v3.5.x)|Huawei Ascend（华为昇腾）|[ascend](https://github.com/flagos-ai/FlagTree/blob/triton_v3.5.x/third_party/ascend/)|3.5|[ascend guide](https://github.com/flagos-ai/FlagTree/wiki/User-manual-for-ascend)|
|[triton_v3.3.x](https://github.com/flagos-ai/flagtree/tree/triton_v3.3.x)|ARM China（安谋科技）<br>ARM64 cpu<br>x86_64 cpu|[aipu](https://github.com/flagos-ai/FlagTree/tree/triton_v3.3.x/third_party/aipu/)<br>[cpu](https://github.com/flagos-ai/FlagTree/tree/triton_v3.3.x/third_party/cpu/)<br>[triton-shared](https://github.com/microsoft/triton-shared)|3.3|[aipu guide](https://github.com/flagos-ai/FlagTree/wiki/User-manual-for-aipu)<br>[cpu guide](https://github.com/flagos-ai/FlagTree/wiki/User-manual-for-cpu)<br>-|
|[triton_v3.2.x](https://github.com/flagos-ai/flagtree/tree/triton_v3.2.x)|Cambricon（寒武纪）|[cambricon](https://github.com/flagos-ai/FlagTree/tree/triton_v3.2.x/third_party/cambricon/)|3.2|-|

FlagTree 的扩展组件当前在部分后端可用：

|后端|Triton<br>版本|[TLE<br>Lite](https://github.com/flagos-ai/FlagTree/wiki/TLE#32-tle-lite)|[TLE<br>Struct](https://github.com/flagos-ai/FlagTree/wiki/TLE#33-tle-struct)|[TLE<br>Raw](https://github.com/flagos-ai/FlagTree/wiki/TLE-Raw)|CommonIR|
|:------|:------|:------|:------|:------|:------|
|[nvidia](/third_party/nvidia/)|3.6|✅|✅|✅|✅|
|[amd](/third_party/amd/)|3.6|✅|✅|||
|[enflame](/third_party/enflame/)|3.6|✅|✅|✅|✅|
|[iluvatar](/third_party/iluvatar/)|3.6|✅|✅|✅|✅|
|[hcu](/third_party/hcu/)|3.6|✅|✅|✅|✅|
|[mthreads](/third_party/mthreads/)|3.6|✅|✅||✅|
|[thrive](/third_party/thrive/)|3.6|✅|✅|||
|[metax](/third_party/metax/)|3.6|✅|✅||✅|
|[sunrise](/third_party/sunrise/)|3.6|✅|✅|||
|[xpu](/third_party/xpu/)|3.6||✅|✅||
|[ppu](/third_party/ppu/)|3.6|✅|✅|✅||
|[spacemit](/third_party/spacemit/)|3.6|✅||||
|[tsingmicro](/third_party/tsingmicro/)|3.7|✅|✅|||
|[ascend](/third_party/ascend/)|3.5||✅|✅|✅|

## TLE（Triton Language Extensions）简介

Triton 在算子开发效率方面表现突出，但在多元 AI 芯片适配和更深层性能调优场景下，往往需要对分布式执行、内存访问模式和硬件相关原语提供更显式的控制。
TLE 以分层方式扩展 Triton，在保持现有 Triton 工作流兼容性的同时补齐这部分能力。

<img alt="tle-speedup-20260626" src=".github/assets/tle-speedup-20260626.jpg" />

TLE 的主要优势包括：

* 从可移植到硬件导向调优的渐进式抽象（`Lite` / `Struct` / `Raw`）。
* 更好覆盖多设备、架构特化与后端 lowering 场景。
* 在保留优化空间的同时，降低现有 Triton kernel 的迁移改造成本。

详细设计、API 与示例请参考 [TLE Wiki](https://github.com/flagos-ai/FlagTree/wiki/TLE) 和 [TLE-Raw Wiki](https://github.com/flagos-ai/FlagTree/wiki/TLE-Raw)。

## 性能改进

无需修改任何 Triton 算子代码，FlagTree 可在实际模型中的某些形状上获得性能增益。
下面以 Qwen 模型中调用的一些形状下的 mm 算子为例，展示 FlagTree 在不同芯片上的性能增益。

<img width="200" height="184" alt="nv_h100_bf16_mm_1a" src=".github/assets/nv_h100_bf16_mm_1a.png" />  <img width="200" height="184" alt="nv_h100_fp32_mm_1a" src=".github/assets/nv_h100_fp32_mm_1a.png" />
<img width="200" height="184" alt="hcu_bf16_mm_1a" src=".github/assets/hcu_bf16_mm_1a.png" />  <img width="200" height="184" alt="hcu_fp32_mm_1a" src=".github/assets/hcu_fp32_mm_1a.png" />
<img width="200" height="184" alt="hcu_bf16_mm_3d" src=".github/assets/hcu_bf16_mm_3d.png" />  <img width="200" height="184" alt="hcu_fp32_mm_3d" src=".github/assets/hcu_fp32_mm_3d.png" />
<img width="200" height="184" alt="mthreads_bf16_mm_1a_3c" src=".github/assets/mthreads_bf16_mm_1a_3c.png" />  <img width="200" height="184" alt="mthreads_fp32_mm_1a" src=".github/assets/mthreads_fp32_mm_1a.png" />
<img width="200" height="184" alt="mthreads_bf16_mm_1c" src=".github/assets/mthreads_bf16_mm_1c.png" />  <img width="200" height="184" alt="mthreads_fp32_mm_1c" src=".github/assets/mthreads_fp32_mm_1c.png" />
<img width="200" height="184" alt="enflame_bf16_mm_3d" src=".github/assets/enflame_bf16_mm_3d.png" />  <img width="200" height="184" alt="enflame_fp32_mm_3d" src=".github/assets/enflame_fp32_mm_3d.png" />

## 新特性

* 2026/12/09 新增接入 [evas](/third_party/evas/) 后端（对应 Triton 3.6），加入 CI/CD。
* 2026/11/12 新增接入 [intellifusion](https://github.com/flagos-ai/FlagTree/tree/triton_v3.8.x/third_party/intellifusion/) 后端（对应 Triton 3.8），加入 CI/CD。
* 2026/09/10 [tsingmicro](/third_party/tsingmicro/) 后端升级到 Triton 3.6，加入 CI/CD。
* 2026/08/21 [amd](/third_party/amd/) 后端支持 TLE，加入 CI/CD。
* 2026/08/18 新增接入 [spacemit](/third_party/spacemit/) 后端（对应 Triton 3.6），加入 CI/CD。
* 2026/08/04 新增接入 [ppu](/third_party/ppu/) 后端（对应 Triton 3.6），加入 CI/CD。
* 2026/07/07 新增接入 NVIDIA [tileir](/third_party/tileir/) 后端（对应 Triton 3.6），加入 CI/CD。
* 2026/07/03 [iluvatar](/third_party/iluvatar/) 后端升级到 Triton 3.6，加入 CI/CD。
* 2026/07/02 [xpu](/third_party/xpu/) 后端升级到 Triton 3.6，加入 CI/CD。
* 2026/06/30 [sunrise](/third_party/sunrise/) 后端升级到 Triton 3.6，加入 CI/CD。
* 2026/06/26 [metax](/third_party/metax/) 后端升级到 Triton 3.6，加入 CI/CD。
* 2026/06/10 新增接入 [rpu](/third_party/rpu/) 后端（对应 Triton 3.6），加入 CI/CD。
* 2026/06/08 [ascend](https://github.com/flagos-ai/FlagTree/tree/triton_v3.5.x/third_party/ascend/) 后端升级到 Triton 3.5，加入 CI/CD。
* 2026/06/03 新增接入 ARM64 [cpu](https://github.com/flagos-ai/FlagTree/tree/triton_v3.3.x/third_party/cpu/) 后端（对应 Triton 3.3）。
* 2026/06/01 新增接入 [damoacademy](/third_party/thrive/) 后端（对应 Triton 3.6），加入 CI/CD。
* 2026/05/12 [mthreads](/third_party/mthreads/) 后端升级到 Triton 3.6，加入 CI/CD。
* 2026/05/07 [hcu](/third_party/hcu/) 后端升级到 Triton 3.6，加入 CI/CD。
* 2026/04/24 [mthreads](https://github.com/flagos-ai/FlagTree/tree/triton_v3.2.x/third_party/mthreads/) 后端升级到 Triton 3.2，加入 CI/CD。
* 2026/04/17 [enflame](/third_party/enflame/) 后端升级到 Triton 3.6，加入 CI/CD。
* 2026/03/13 [enflame](https://github.com/flagos-ai/FlagTree/tree/triton_v3.5.x/third_party/enflame/) 后端升级到 Triton 3.5，加入 CI/CD。
* 2026/01/23 新增接入 [sunrise](https://github.com/flagos-ai/FlagTree/tree/triton_v3.4.x/third_party/sunrise/) 后端（对应 Triton 3.4），加入 CI/CD。
* 2026/01/08 添加 [HINTS](https://github.com/flagos-ai/FlagTree/wiki/HINTS)、[TLE](https://github.com/flagos-ai/FlagTree/wiki/TLE)、[TLE-Raw](https://github.com/flagos-ai/FlagTree/wiki/TLE-Raw) 等新功能 WIKI。
* 2025/12/08 新增接入 [enflame](https://github.com/flagos-ai/FlagTree/tree/triton_v3.3.x/third_party/enflame/) 后端（对应 Triton 3.3），加入 CI/CD。
* 2025/11/26 添加 FlagTree 后端特化统一设计文档 [FlagTree-Backend-Specialization](https://github.com/flagos-ai/FlagTree/wiki/FlagTree-Backend-Specialization)。
* 2025/10/28 提供离线构建支持（预下载依赖包），改善网络环境受限时的构建体验，使用方法见后文。
* 2025/09/30 在 GPGPU 上支持编译指导 shared memory。
* 2025/09/29 SDK 存储迁移至金山云，大幅提升下载稳定性。
* 2025/09/25 支持编译指导 ascend 的后端编译能力。
* 2025/09/16 新增接入 [hcu](https://github.com/flagos-ai/flagtree/tree/triton_v3.1.x/third_party/hcu/) 后端（对应 Triton 3.0），加入 CI/CD。
* 2025/09/09 Fork 并修改 [llvm-project](https://github.com/FlagTree/llvm-project)，承接 [FLIR](https://github.com/flagos-ai/flir) 的功能。
* 2025/09/01 新增适配 Paddle 框架，加入 CI/CD。
* 2025/08/16 新增适配北京超级云计算中心 AI 智算云。
* 2025/08/04 新增接入 T*** 后端（对应 Triton 3.1）。
* 2025/08/01 [FLIR](https://github.com/flagos-ai/flir) 支持编译指导 shared memory loading。
* 2025/07/30 更新 [cambricon](https://github.com/flagos-ai/FlagTree/tree/triton_v3.2.x/third_party/cambricon/) 后端（对应 Triton 3.2）。
* 2025/07/25 浪潮团队新增适配 OpenAnolis 龙蜥操作系统。
* 2025/07/09 [FLIR](https://github.com/flagos-ai/flir) 支持编译指导 Async DMA。
* 2025/07/08 新增多后端编译统一管理模块。
* 2025/07/02 新增接入 S*** 后端（对应 Triton 3.3）。
* 2025/06/20 [FLIR](https://github.com/flagos-ai/flir) 开始承接 MLIR 扩展功能。
* 2025/06/06 新增接入 [tsingmicro](https://github.com/flagos-ai/FlagTree/tree/triton_v3.3.x/third_party/tsingmicro/) 后端（对应 Triton 3.3），加入 CI/CD。
* 2025/06/04 新增接入 [ascend](https://github.com/flagos-ai/FlagTree/blob/triton_v3.2.x/third_party/ascend) 后端（对应 Triton 3.2），加入 CI/CD。
* 2025/06/03 新增接入 [metax](https://github.com/flagos-ai/flagtree/tree/triton_v3.1.x/third_party/metax/) 后端（对应 Triton 3.1），加入 CI/CD。
* 2025/05/21 [FLIR](https://github.com/flagos-ai/flir) 开始承接到中间层的转换功能。
* 2025/04/09 新增接入 [aipu](https://github.com/flagos-ai/FlagTree/tree/triton_v3.3.x/third_party/aipu/) 后端（对应 Triton 3.3），提供 torch 标准扩展[范例](https://github.com/flagos-ai/flagtree/blob/triton_v3.3.x/third_party/aipu/backend/aipu_torch_dev.cpp)，加入 CI/CD。
* 2025/03/26 接入安全合规扫描。
* 2025/03/19 新增接入 [xpu](https://github.com/flagos-ai/flagtree/tree/triton_v3.1.x/third_party/xpu/) 后端（对应 Triton 3.0），加入 CI/CD。
* 2025/03/19 新增接入 [mthreads](https://github.com/flagos-ai/flagtree/tree/triton_v3.1.x/third_party/mthreads/) 后端（对应 Triton 3.1），加入 CI/CD。
* 2025/03/12 新增接入 [iluvatar](https://github.com/flagos-ai/flagtree/tree/triton_v3.1.x/third_party/iluvatar/) 后端（对应 Triton 3.1），加入 CI/CD。

## 环境准备

避免环境匹配问题的最佳实践是使用 [用户手册](https://github.com/flagos-ai/FlagTree/wiki/User-Manual) 中推荐的镜像。

## 从源码安装

安装依赖（注意使用正确的 python3.x 执行）：

```shell
apt update; apt install zlib1g zlib1g-dev libxml2 libxml2-dev nlohmann-json3-dev
python3 -m pip install -r python/requirements.txt
```

通用的构建安装方式（网络畅通环境下推荐使用）：

```shell
# Set FLAGTREE_BACKEND using the backend name from the table above
export FLAGTREE_BACKEND=${backend_name}  # Do not set it on nvidia
python3 -m pip install . --no-build-isolation -v
```

安装 `flagtree` 后，可通过下列命令查看：

```shell
python3 -m pip show flagtree
python3 -c 'import triton; print(triton.__path__)'
```

FlagTree 提供 `triton` 这个导入包，因此不能和其他提供 `triton` 的发行包（上游 `triton`、
`pytorch-triton-rocm` 等）装在同一个环境里。检测到混装时，`import triton` 会报错，列出冲突的
发行包和修复命令；设置 `FLAGTREE_ALLOW_MIXED_TRITON=1` 可把报错降为警告。源码构建不会替你
卸载上游 Triton，请先手动卸载。

### 安装发布的 wheel

发布的 wheel 在 FlagOS 包索引上，同时还有一个只含元数据、不安装任何文件的 `triton` wheel：
每个 Triton 版本一个，所有后端共用，版本号就是 torch 要求的那个版本，如
`triton-3.6.0+flagtree`。`flagtree` 依赖它，所以 pip 会在安装 FlagTree 之前卸载已有的上游
Triton；之后 torch、vLLM 要求 `triton==3.6.0` 时会认为依赖已满足，不会再把上游 Triton 装回来。
发布时也可以不带占位包（delivery 输入 `TRITON_SHIM=false`），这样的 `flagtree` 不声明任何
Triton 依赖，下文描述的行为都不适用。
`python3 -m pip show flagtree` 的 `Requires` 里出现 `triton`，说明用的是带占位包的版本。

```shell
python3 -m pip install flagtree==0.8.0+iluvatar3.6 \
    --index-url https://resource.flagos.net/repository/flagos-pypi-hosted/simple
```

**卸载时要两个一起卸。** pip 不会自动移除不再需要的依赖，只卸 `flagtree` 会留下孤立的占位包：
这时 `pip check` 仍然认为环境正常，但 `import triton` 已经失败，torch 会误以为 Triton 可用。

```shell
python3 -m pip uninstall -y flagtree triton
```

这个 `triton` 占位包只发布在上述索引上。从其他索引（PyPI 或镜像）安装下载好的 `flagtree`
wheel 文件时，会因为解析不到 `triton==...+flagtree...` 而失败。离线机器请在能访问索引的机器上
下载两个 wheel，再从目录安装：

```shell
# 在能访问索引的机器上；如果和目标机器的 Python/平台不同，加 --python-version/--platform --only-binary=:all:
python3 -m pip download flagtree==0.8.0+iluvatar3.6 -d ./flagtree-wheels \
    --index-url https://resource.flagos.net/repository/flagos-pypi-hosted/simple
# 在目标机器上
python3 -m pip install --no-index --find-links ./flagtree-wheels flagtree==0.8.0+iluvatar3.6
```

#### 与 torch、vLLM 一起使用

每个 FlagTree 发布版只对应**一个** Triton 版本，即占位包名字里的版本，例如
`triton-3.6.0+flagtree` 对应 `3.6.0`。它适用于恰好要求这个版本的 torch；vLLM 钉住
torch 的版本，所以同样适用。安装 torch 前可以先查看它要求的 Triton：

```shell
python3 -m pip install torch==<版本> --dry-run --report /tmp/torch.json \
    --index-url https://download.pytorch.org/whl/cu128
python3 -c "import json; r = json.load(open('/tmp/torch.json')); \
print([d for i in r['install'] if i['metadata']['name'] == 'torch' \
for d in i['metadata'].get('requires_dist', []) if 'triton' in d])"
```

- **torch 要求相同版本**（`triton==3.6.0`）：在 FlagTree 之前或之后安装都可以。pip 认为依赖已由
  占位包满足，不会碰 FlagTree；之后执行 `pip install -U torch`、安装依赖 torch 的库也一样。
- **torch 要求其他版本**（`triton==3.7.0`、`triton==3.5.0`）：不支持这种组合。在 FlagTree 之后
  安装时，pip 会把占位包换成上游 Triton，并把它的文件写到 FlagTree 的目录上，只给出警告。请改用
  对应 Triton 线的 FlagTree（`main` 对应 Triton 3.6，`triton_v3.5.x` 对应 Triton 3.5……）。
- **torch 要求的包名不同**（官方 ROCm 版 torch 要求 `pytorch-triton-rocm`；CPU 版和源码构建的
  torch 不要求任何 Triton）：占位包覆盖不到。没有要求时不会冲突；要求 `pytorch-triton-rocm` 时，
  `import triton` 会报告混装。

不要在只提供上游 Triton 的索引上执行 `pip install --force-reinstall torch`：它会重装所有依赖，
把上游 Triton 装回来。确实需要时，请把 FlagOS 索引也加上。

安装 torch 或 vLLM 后请执行 `python3 -m pip check`。如果它报告 `flagtree` 需要
`triton==...+flagtree...` 但装的是另一个 Triton，说明 FlagTree 已被覆盖。恢复方法：

```shell
python3 -m pip uninstall -y torch triton
python3 -m pip install --force-reinstall flagtree==0.8.0+iluvatar3.6 \
    --index-url https://resource.flagos.net/repository/flagos-pypi-hosted/simple
# 然后安装一个要求占位包所对应 Triton 版本的 torch
```

如需在构建 FlagTree 时下载指定版本的 [FlagMega](https://github.com/flagos-ai/FlagMega) 源码，并将其作为独立的包安装，请执行：

```shell
USE_FLAGMEGA=ON python3 -m pip install . --no-build-isolation -v
python3 -m pip install ./third_party/flagmega
```

## 免源码安装

参见 [用户手册](https://github.com/flagos-ai/FlagTree/wiki/User-Manual)。

## 关于贡献

欢迎参与 FlagTree 的开发并贡献代码，详情参见 [CONTRIBUTING.md](/CONTRIBUTING_cn.md)。

## 许可证

FlagTree 使用 [MIT license](/LICENSE)。
