中文版 | `English <README.rst>`_

EVAS 后端
=========

EVAS 后端将 epoch100 SDK 集成至 FlagTree 仓库内的 Triton 编译器。普通 ``@triton.jit``
核函数经由 FLIR 降级为 Linalg、SDK ``kernel`` 算子及 memref，再由 EvoFC 与 ``evcc``
编译为可执行文件。后端同时提供同步启动器（launcher）、张量缓冲区规划以及面向双 die
的可选只读数据预准备能力。

Python 分发包名为 ``flagtree``，导入名为 ``triton``。后端标识符为 ``evas``，PyTorch
设备名仍为 ``lpu``；外部 SDK 包名（如 ``epu``、``jax_plugins.epu``）保持其原始命名。

本文档描述当前源码树的实现。除非另有说明，所有 Shell 命令均使用 Bash 并在 FlagTree
根目录下执行。源码构建不依赖 SDK；可执行代码编译与设备运行需要单独安装的 SDK。

支持的环境
----------

FlagTree EVAS 面向随版本组合打包发布的 Linux x86_64 EVAS SDK 环境（包含 HGSS、
VISA、``evcc``、``jax_plugins/epu`` 编译工具、启用 C++11 ABI 的 ``torch`` 与
``torch-lpu``）。源码/可编辑构建支持 CPython 3.10–3.14，发布 wheel 需与打包 SDK
中的 Python 运行时 ABI 一致。在 glibc 版本更低的 Linux 发行版上部署时，需要使用对应
的 SDK 以及针对该宿主系统 ABI 构建的 wheel；在较新 glibc 上构建的 wheel 可能无法在
旧运行时加载。当宿主机使用非默认 GCC 安装路径时，需显式设置 ``EVAS_GCC_INSTALL_DIR``；
FlagTree 不执行自动 GCC 探测。

.. list-table::
   :header-rows: 1
   :widths: 25 40 35

   * - 组件
     - 版本或来源
     - 用途
   * - Python
     - CPython 3.10–3.14（需匹配打包 SDK 运行时 ABI）
     - 发布 wheel ABI 必须与目标 SDK Python 运行时一致
   * - LLVM/MLIR
     - ``f6ded0be897e2878612dd903f7e8bb85448269e5``
     - 原生前端编译，记录于 ``cmake/llvm-hash.txt``
   * - FLIR
     - ``4ad96efad2f890c2b1d6135674775787d6c7f363``
     - 指针分析与可复用降级，在构建钩子中为 EVAS 固定版本
   * - EVAS SDK
     - 配套打包发布的 EVAS SDK
     - HGSS（``hpe.h``）、VISA、``evcc``、``npurt.h`` 与设备运行时
   * - EPU 包
     - 配套打包发布的 ``epu`` wheel
     - 提供 ``jax_plugins/epu``（``fc-opt``、``fc-translate``）编译工具
   * - PyTorch
     - 配套打包发布的 ``torch`` wheel（启用 C++11 ABI）
     - 框架运行时依赖
   * - torch-lpu
     - 配套打包发布的 ``torch-lpu`` wheel
     - 框架侧内存分配、拷贝、流及设备 API

每个虚拟环境中只应安装一个提供 ``triton`` 模块的分发包。将独立的 ``triton`` 与
``flagtree`` 并存安装会互相覆盖导入路径。原生扩展与 wheel 必须与 Python 解释器 ABI
匹配。EVAS 运行时与缓冲区规划器本身不导入 NumPy；Triton 解释器、部分可选测试和 SDK
包有各自的依赖。

构建 FlagTree
-------------

在 Ubuntu 22.04 上准备宿主机编译工具及专用构建虚拟环境::

   sudo apt-get update
   sudo apt-get install -y build-essential git python3.10-dev python3.10-venv \
     zlib1g-dev libzstd-dev libtinfo5 libuuid1
   python3.10 -m venv .venv
   source .venv/bin/activate
   python -m pip install -r python/requirements.txt 'pybind11-stubgen>=0.16.1'

构建启用 EVAS 后端的 FlagTree wheel::

   PYTHON="$VIRTUAL_ENV/bin/python" MAX_JOBS=8 \
     bash third_party/evas/scripts/build_flagtree_evas.sh --wheel

默认输出目录为 ``dist/``，可通过 ``WHEEL_DIR`` 修改（相对路径基于 FlagTree 根目录解析）。
该脚本不会安装 SDK 或其 Python 包、不会应用外部补丁，也不会编译 EvoFC。

wheel 构建默认采用 Release 模式，关闭 TLE 与 NVIDIA/AMD 代码生成后端，移除 Triton
诊断插件，并对 wheel 内的共享库副本执行调试符号裁剪（strip）。原构建目录保留完整符号，
并在 ``<build-dir>/bin`` 下产出独立的 ``triton-opt`` CLI 及 EVAS 编译器回归测试目标。
打出的 wheel 包含 ``libtriton.so``、``triton/FLAGTREE_BACKEND``（内容为 ``evas``）、
EVAS Python 模块、语言扩展与许可证声明（含 ``LICENSE.FLIR``）；不包含 NVIDIA/AMD
Python 后端、SDK 二进制、开发期 LLVM/FLIR 源码及 ``triton-opt``。发布前会重算
``RECORD`` 并重新打包。

本地开发请使用可编辑构建::

   PYTHON="$VIRTUAL_ENV/bin/python" \
     bash third_party/evas/scripts/build_flagtree_evas.sh --editable

使用构建目录中的 ``triton-opt`` CLI::

   export PATH=/absolute/path/to/flagtree-build/bin:$PATH

修改 C++ 或 TableGen 源码后需重新编译原生扩展；旧的 ``libtriton.so`` 不会反映新改动。

依赖获取与离线构建
~~~~~~~~~~~~~~~~~~

FlagTree 公共 setup 逻辑负责获取 LLVM 及固定版本的公开 FLIR 源码。EVAS 不下载私有
LLVM，也不需要单独检出 triton-shared（FLIR 内部仍保留部分 ``triton-shared``
头文件与目标名）。

已存在的 ``third_party/flir`` 目录会被直接复用，不会自动重置或校验提交号；除非有意
验证其他版本，请保持其处于固定提交。``USE_FLIR=OFF`` 仅跳过下载：CMake 仍需要本地
已就绪的 FLIR 源码（含其 ``CMakeLists.txt`` 与 ``LICENSE``）。

针对固定的 FLIR 版本，EVAS 会在构建目录中生成一份带保护的指针分析源码副本，使非矩形
lane mask 保留为带掩码的 Triton load/store 交由非结构化路径降级，而非生成非法矩形
维度，同时不改动外部依赖检出目录。CMake 配置阶段会校验两处保护插桩点；若升级 FLIR
导致源码变化，配置阶段将报错提示人工复核。

复用本地兼容的 LLVM/MLIR 安装目录::

   export LLVM_SYSPATH=/absolute/path/to/llvm-install

该目录需包含 ``bin/mlir-tblgen``、``lib/cmake/llvm/LLVMConfig.cmake`` 与
``lib/cmake/mlir/MLIRConfig.cmake``。公共 setup 也支持已安装的兼容 ``mlir`` wheel，
但请只选择一种来源，不要混用 ``mlir`` wheel 与显式 LLVM 路径。

离线构建需预先准备好 Python 构建依赖、固定版本 FLIR 源码和 LLVM/MLIR，然后设置
``TRITON_OFFLINE_BUILD=ON``（同时兼容公共 ``FLAGTREE_OFFLINE_BUILD_DIR`` 机制）。
源码就绪后，可在不下载不编译的前提下检查构建前提::

   PYTHON="$VIRTUAL_ENV/bin/python" \
     bash third_party/evas/scripts/build_flagtree_evas.sh --check

该检查要求 FLIR 已存在。在线模式下检查通过后仍会在后续构建阶段获取 LLVM；该检查本身
不执行编译。``MAX_JOBS`` 控制并行度，``TRITON_BUILD_DIR`` 指定构建目录，
``TRITON_APPEND_CMAKE_ARGS`` 透传额外 CMake 参数。EVAS 默认关闭 ``TRITON_BUILD_PROTON``。

配置并部署 SDK 环境
-------------------

SDK 根目录必须通过 ``EVAS_SDK_ROOT`` 显式指定，不做自动路径探测。解压后的目录结构应为::

   <SDK_ROOT>/
     base_env/hgss/
       bin/evcc
       bin/ev-clang
       include/
       dev/include/devrt/
       misc/include/
       lib/
     application/visa/include/

创建与打包 SDK 匹配的虚拟环境并安装配套 SDK Python 包（``torch``、``torch-lpu``、
``epu``，例如从本地 SDK wheel 目录安装）::

   python3 -m venv /absolute/path/to/sdk-venv
   /absolute/path/to/sdk-venv/bin/python -m pip install --no-index \
     --find-links /absolute/path/to/sdk-python-wheels \
     torch torch-lpu epu

通过源码树中的环境脚本激活已有 venv 并选择匹配的 SDK/工具链（需在 Bash 中 ``source``）::

   source third_party/evas/scripts/env_evas.sh \
     /absolute/path/to/sdk-root /absolute/path/to/sdk-venv

可选的第三个参数用于指定同时包含 ``fc-opt`` 与 ``fc-translate`` 的目录；未传入时默认
选用 ``<venv>/lib/python*/site-packages/jax_plugins/epu``。未传入第二个参数时，
默认虚拟环境为 ``$PWD/.flagtree/sdk/venv``。

该脚本在激活前会校验 SDK 目录结构、Python 虚拟环境以及编译器配对完整性，随后导出
``EVAS_SDK_ROOT``、``FLAGTREE_BACKEND=evas``、``TRITON_BUILD_PROTON=OFF`` 和
``PYTHONNOUSERSITE=1``，并配置 ``PATH``、SDK 与 ``torch-lpu`` 动态库路径及静态 TLS
预留。已有 TLS 配置和用户显式设置的 ``EVAS_GCC_INSTALL_DIR`` 会原样保留。

将 FlagTree wheel 安装到已准备好的 SDK 环境中::

   bash third_party/evas/scripts/deploy_evas.sh \
     --sdk-root /absolute/path/to/sdk-root \
     --venv /absolute/path/to/sdk-venv \
     --wheel /absolute/path/to/flagtree-wheel.whl

若使用显式 EvoFC 工具目录，可附加 ``--fc-bin /absolute/path/to/fc-tools``
（此时不再要求安装 ``epu`` 包）。脚本在隔离 Python 调用中仅以
``--no-index --no-deps --force-reinstall`` 安装指定 FlagTree wheel，并依次校验
wheel 内容（含 ``FLAGTREE_BACKEND`` 与 ``LICENSE.FLIR``）、必备 SDK 包存在性、冲突的
独立 ``triton`` 包、导入与 ``GPUTarget("evaca", "epoch100", 0)`` 路由、PyTorch C++11 ABI、
EvoFC 流水线注册、Python 头文件以及宿主启动器链接探针。

仅检查现有安装而不重新安装 wheel::

   bash third_party/evas/scripts/deploy_evas.sh \
     --sdk-root /absolute/path/to/sdk-root \
     --venv /absolute/path/to/sdk-venv --check

两种模式都会编译临时宿主机共享库以验证链接，但不会在设备上执行核函数，也不代表设备数值
正确性验证。

纯 wheel 手动环境配置
~~~~~~~~~~~~~~~~~~~~~

已安装的 wheel 不依赖 FlagTree 源码树即可定位 SDK。启动 Python 前手动配置相同环境变量::

   source /absolute/path/to/sdk-venv/bin/activate
   export EVAS_SDK_ROOT=/absolute/path/to/sdk-root
   export FLAGTREE_BACKEND=evas
   export PYTHONNOUSERSITE=1
   site_dir="$(python -c 'import sysconfig; print(sysconfig.get_path("platlib"))')"
   export PATH="$site_dir/jax_plugins/epu:$VIRTUAL_ENV/bin:$EVAS_SDK_ROOT/base_env/hgss/bin:$PATH"
   export LD_LIBRARY_PATH="$site_dir/torch_lpu/lib:$EVAS_SDK_ROOT/base_env/hgss/lib${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}"
   case ":${GLIBC_TUNABLES:-}:" in
     *:glibc.rtld.optional_static_tls=*:*) ;;
     *) export GLIBC_TUNABLES="${GLIBC_TUNABLES:+${GLIBC_TUNABLES}:}glibc.rtld.optional_static_tls=262144" ;;
   esac

后端统一从 ``EVAS_SDK_ROOT`` 解析 ``evcc``、VISA 与 HGSS 头文件，并将其子工具限制在
同一 SDK 内。EvoFC 工具成对解析：若 ``PATH`` 上找到任意一个工具，则 ``fc-opt`` 与
``fc-translate`` 必须均可执行且解析到同一目录；若均不在 ``PATH`` 上，则回退到已安装的
``jax_plugins.epu``。缺失一半或混用不同安装目录的工具对会被拒绝。

运行普通 JIT 核函数
-------------------

完成环境配置后，将以下示例保存为 Python 文件并运行::

   import torch
   import torch_lpu
   import triton
   import triton.language as tl

   @triton.jit
   def add(x, y, out, n, BLOCK: tl.constexpr):
       offsets = tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)
       mask = offsets < n
       a = tl.load(x + offsets, mask, other=0)
       b = tl.load(y + offsets, mask, other=0)
       tl.store(out + offsets, a + b, mask)

   n, block = 1000, 128
   x = torch.ones(n, device="lpu", dtype=torch.float32)
   y = torch.ones_like(x)
   out = torch.empty_like(x)
   grid = (triton.cdiv(n, block),)
   add[grid](x, y, out, n, BLOCK=block)
   torch.testing.assert_close(out.cpu(), torch.full((n,), 2.0))

核函数无需任何 die 相关内建原语。普通启动自动启用双 die 调度与内置局部窗口规划（当无法
证明局部访问范围时自动回退到共享全缓冲区桥接路径）。CPU 张量参数会按底层存储自动暂存，
支持 CPU/LPU 混合传参；别名偏移会被保留，可能被写入的数据会自动拷回。

对于稠密且完整的 dtype 视图，``torch-lpu`` 可能以原始分配的元素单位暴露物理分片形状。
仅当两侧分片几何、所有权、指针及精确或填充后的存储范围均能证明底层分配的字节宽度时，
桥接层才会恢复 1、2 或 4 字节整数视图，从而保留奇数切分边界及跨双 die 的逻辑单元素视图。
元素宽度相同的等价根布局共享同一临时缓冲，同时每个核函数参数保持各自的 dtype。无法证明
分配范围的情况会被拒绝；混合位宽局部访问回退至共享全缓冲路径。

核函数执行为同步模式：启动器先等待 ``torch-lpu`` 生产者流，再在 SDK 默认流上执行并完成
输出处理后返回。Triton 的 stream 参数不会启用异步 SDK 执行，因此基准测试耗时包含宿主
准备/暂存及已完成的 SDK 计算时间。

双 die 调度与数据预准备
-----------------------

普通核函数默认始终启用自动双 die 调度与局部窗口规划，保持全局指针与 ``program_id``
接口，无需额外启动参数::

   add[grid](x, y, out, n, BLOCK=block)

C++ 适配层将 SDK 按 die 展开的 PID 循环划分为两段连续的全局范围，保留原始 grid 坐标；
当局部访问证明成立时，会为导出包装函数增加按 die 的基指针与元素起始偏移，无需额外的
``fc-opt`` 流水线标志。无法识别的 SDK 调度器模板会被直接拒绝。编译器导出张量读写角色与
地址表达式，运行时结合实际形状、标量参数与 grid 进行求值，但不会读取张量内容来预测
数据依赖索引。

规划器保留精确的访问集合以执行依赖检查与回写；输入分配窗口允许包含空洞。兼容的既有存储
会被直接借用，新分配的窗口按需拷贝，仅将必要写入回写到目标位置。别名（含 detached 视图）
需要经过验证的公共根坐标。不支持的地址/布局证明会自动回退至共享全缓冲路径；已证明的越界
访问或跨 die 读写依赖会直接报错，避免静默执行不安全的局部方案。共享回退路径仍可能涉及
全缓冲拷贝，且不隐式保证核函数级并行安全。

在 Eager 启动前预准备只读输入
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

``ReadonlyDataCache`` 可在多次核函数启动之间将只读完整根张量常驻在消费 die 上，适用于
已定型的连续 LPU 权重或查表数据。模型加载、CPU 到 LPU 传输、dtype/布局转换及输出分配仍
由上层应用负责。

沿用上文的 ``add``、参数及 ``grid``::

   from triton.backends.evas.eager import prepare_for_kernel
   from triton.backends.evas.readonly_data import ReadonlyDataCache

   compiled = add.warmup(x, y, out, n, BLOCK=block, grid=grid)
   cache = ReadonlyDataCache(max_bytes=4 * n * x.element_size())
   try:
       cache.register(x, immutable=True)
       cache.register(y, immutable=True)
       report = prepare_for_kernel(compiled, (x, y, out, n),
                                   grid=grid, cache=cache)
       print(report["mode"], report["prepared_arguments"])
       with cache.activate():
           add[grid](x, y, out, n, BLOCK=block)
   finally:
       cache.close()

``warmup`` 仅编译特化产物，``prepare_for_kernel`` 不触发编译或启动；它会同步在已证明的
消费 die 上准备好已注册输入，并返回 ``local``、``shared`` 或 ``empty`` 模式（``shared``
回退不执行预准备）。后续启动时应激活同一个缓存实例，每次启动仍会校验实际参数与 grid，
报告对象本身不是可复用的启动计划。

仅调用 ``register`` 不会分配内存或拷贝数据；若未显式预准备，首次符合条件的启动会按需
准备缺失副本。目标 die 上已完整的源数据会被直接借用，另一消费 die 需要一份完整根副本；
分片源张量则需为每个请求的完整副本执行拷贝。已就绪的副本可在不同核函数和 grid 间直接
复用，以初始传输和 DDR 容量换取跨启动复用。

也可不依赖已编译核函数，通过 ``cache.prepare(tensor, immutable=True, dies=(0, 1))``
显式准备指定 die，或通过 ``cache.acquire(tensor, dies=...)`` 获取/补齐已注册副本（未注册
根返回 ``None``）。经验证共享基址的连续视图会共享注册记录与副本存储；注册视图即保护并
计入其完整逻辑根的内存预算。独立创建的底层存储别名不会自动合并。

``immutable=True`` 禁止在注册期间通过任意别名写入该存储；版本计数器只是额外校验，并非
一致性协议。缓存激活时的启动检查会拒绝可能写入已注册存储的调用。更新数据前必须先调用
``cache.invalidate(tensor)``，更新后再重新注册/准备。可变的训练权重或 KV-cache 更新需要
其他一致性策略。缓存不做隐式淘汰或异步预取；``max_bytes`` 仅限制缓存自有副本有效载荷
（不含借用源存储与 SDK 工作区），``cache.stats`` 统计逻辑拷贝量与常驻字节数。

编译器与运行时组织结构
----------------------

编译边界如下::

   @triton.jit
     -> TTIR 优化与描述符转指针规范化
     -> FLIR 结构化/非结构化指针分析
     -> EVAS Linalg / kernel / memref IR
     -> fc-opt --evofc-flagtree-evas-codegen-pipeline=...
     -> fc-translate -mlir-to-cpp
     -> 生成的 C++ 适配器
     -> evcc 设备 ELF
     -> SDK 启动器与缓冲区规划

前端运行在 ``triton._C.libtriton.evas`` 内部，JIT 无需外部优化器进程。开发工具
``triton-opt`` CLI 调用同一套原生流水线。通过 ``IRSource`` 直接输入的 TTIR 会跳过 AST
阶段优化，必须已满足前端输入契约。

更多设计细节见 `降级分析 <docs/lowering-analysis.rst>`_（Pass 顺序、内存安全与 SDK 交接）、
`Dialect 契约 <docs/dialect-analysis.rst>`_（算子校验、可执行区域与 SDK 索引约束）、
`实现与边界说明 <docs/implementation-boundaries.rst>`_（索引、FMA、SDK 兼容、缓冲布局与
热路径不变量及验证边界）以及 `脚本使用指南 <scripts/README.rst>`_（构建、环境、CI 测试、
发版校验与部署脚本）。

.. list-table::
   :header-rows: 1
   :widths: 30 70

   * - 源码目录/文件
     - 职责
   * - ``include/evas`` 与 ``lib``
     - Dialect 定义与校验器、FLIR 集成、访存与计算降级
   * - ``triton_evas.cc`` 与 ``bin``
     - Python 原生绑定与独立 ``triton-opt`` CLI 注册
   * - ``backend/compiler.py``
     - 编译阶段调度、访存元数据、SDK 交接与工具链缓存标识
   * - ``backend/driver.py`` 与 ``launcher.py``
     - Triton 运行时接口、同步执行与 SDK 资源生命周期管理
   * - ``backend/arg_access.py`` 与 ``access_regions.py``
     - 参数读写效应与紧凑算术访问集合
   * - ``backend/buffer_bridge.py`` 与 ``local_shards.py``
     - 存储/别名描述、共享缓冲、局部窗口与按需回写
   * - ``backend/readonly_data.py`` 与 ``eager.py``
     - 作用域只读副本缓存与显式预启动数据准备
   * - ``backend/hardware.py`` 与 ``utils.py``
     - 硬件规格配置、SDK 定位与共享宿主/设备编译辅助函数
   * - ``language/evas``
     - TopK 语言扩展与 libdevice 数学库实现
   * - ``cmake`` 与 ``scripts``
     - FLIR 构建集成、wheel 打包、CI 测试、发版校验与 SDK 部署

``evas.topk`` 保留前端 TopK 语义；``kernel`` dialect 用于描述 SDK 兼容的命名算子，而非
完整的本地设备编译器。结构化 load/store 降级为 memref；非规则访存使用带掩码处理的
gather/scatter 降级。标量 DDR 访存通过 TE/片上局部内存桥接与完成栅栏实现，避免 MCU
直接解引用 DDR。硬件调度、片上内存分配与最终设备代码生成由 EvoFC/SDK 负责。

EVAS 语言扩展为 ``from triton.language.extra.evas import topk``，返回数值与 i32 索引；
``k`` 必须是所选轴范围内的编译期正 2 的幂。RoPE 直接使用标准 Triton 数学算子即可，双 die
调度自动生效。EVAS libdevice 覆盖通过后端模块映射自动选择。

硬件规格与支持边界
~~~~~~~~~~~~~~~~~~

编译目标为 ``GPUTarget("evaca", "epoch100", 0)``。其中 backend 名标识 EVACA 软件栈，
arch 字段表示当前 ``EPOCH100`` 编译器契约，不执行动态硬件探测。不暴露 Triton warp
布局 ABI；框架设备序号表示逻辑 LPU 设备，而非物理 die。

``hardware.py`` 当前仅启用 ``EPOCH100``：2 个 die、每 die 4 个 cluster、每 cluster 4 个
worker 及 1024-bit 向量宽度。SDK/缓冲区 ABI 固定要求双物理 die。仅新增硬件配置记录不足以
支持新架构，还需同步对齐目标选择、SDK 调度与指针/索引 ABI。

Grid 支持 1 到 3 维非负尺寸；SDK 使用有符号 i32 调度，最大 grid 乘积为 ``INT32_MAX - 16``。
空 grid 不执行任何数据准备或核函数启动。软件/数值上限集中定义在
``include/evas/Support/CompilerLimits.h``：地址张量超过 65,536 元素时关闭局部窗口分析；
精确 i32 分块 cumsum 当前最多支持 65,536 元素并拒绝更长扫描。

当前并非完整覆盖所有 TTIR 或 SDK 特性。原子操作、标量 i64 访存值、标量 i1 指针存储及
不支持的残留指针形态均会在编译期诊断报错。对于仅通过标量强转为字节指针使用的 FP16/BF16/
FP32/i16/i32 公共指针参数，前端会将其规范化为字节存储参数，支持字节读写且不改变启动指针
ABI；强转前的类型化指针算术或混合类型/字节访存不在该规范化覆盖范围内。AST 描述符操作会
规范化为普通指针，暂不暴露原生 tensor-map 启动 ABI。FP8 前端/调试选项不代表完整 FP8
降级支持，也不暴露 Triton 管理的动态共享内存分配。实际 dtype、形状、精度与性能支持还
取决于所选 SDK；设备编译默认启用 fast-math 路径，具体负载需在设备上实测验证。

当 SDK 调用失败导致部分缓冲/模块完成状态不确定时，恢复运行时后可显式调用对应恢复接口：
``readonly_data.recover_pending_copies()``、``buffer_bridge.recover_buffer_temporaries()``、
``local_shards.recover_local_temporaries()`` 或 ``launcher.recover_launcher_modules()``。
这些接口仅等待并释放残留资源，不会重放核函数或回滚已生效的写入。

检查编译阶段与中间 IR
---------------------

编译产物暴露 ``ttir``、``ttsharedir``、``cc`` 与 ``elf`` 四个阶段（``ttsharedir`` 表示基于
FLIR 的 EVAS 前端输出，而非独立的 triton-shared 依赖）。导出完整编译产物示例::

   from pathlib import Path

   Path("add.ttir").write_text(compiled.asm["ttir"])
   Path("add.linalg.mlir").write_text(compiled.asm["ttsharedir"])
   Path("add.cc").write_text(compiled.asm["cc"])
   Path("add.elf").write_bytes(compiled.asm["elf"])

无 SDK / 无设备时仅执行前端编译::

   from pathlib import Path
   import triton
   from triton.backends.compiler import GPUTarget

   source = "third_party/evas/test/Inputs/add.ttir"
   frontend = triton.compile(source, target=GPUTarget("evaca", "epoch100", 0),
                             options={"to_ttsharedir": True})
   Path("add.linalg.mlir").write_bytes(frontend.asm["elf"])

``to_ttsharedir=True`` 仅用于调试，会将前端文本 IR 字节写入最终 ``elf`` 槽位，它不是
可执行 ELF，不能用于启动或数据预准备契约。

CLI 支持以下两种流水线写法::

   triton-opt third_party/evas/test/Inputs/add.ttir --triton-to-evas -o add.linalg.mlir
   triton-opt third_party/evas/test/Inputs/add.ttir \
     '--pass-pipeline=builtin.module(triton-to-evas)' -o add.linalg.mlir

运行测试时捕获各阶段与逐 Pass IR，可在启动 Python 前设置::

   export TRITON_CACHE_DIR="$PWD/.evas-artifacts/cache"
   export TRITON_DUMP_DIR="$PWD/.evas-artifacts/dump"
   export TRITON_KERNEL_DUMP=1
   export TRITON_ALWAYS_COMPILE=1
   export TRITON_STORE_BINARY_ONLY=0
   export TMPDIR="$PWD/.evas-artifacts/tmp"
   mkdir -p "$TRITON_CACHE_DIR" "$TRITON_DUMP_DIR" "$TMPDIR"
   python -m pytest -q third_party/evas/test/python/compiler/test_jit.py

阶段 dump 按源码哈希组织；EVAS 逐 Pass dump 按编译哈希组织，包含 ``ttir_ir`` 与
``ttshared_ir`` 子目录。完整 SDK 编译还会在 dump 目录下生成 ``evopt_ir``（含 AutoBlockify
等 EvoFC Pass）。仅前端测试不调用 EvoFC。``TRITON_ALWAYS_COMPILE`` 用于绕过磁盘持久化
编译缓存；同一 Python 进程内已缓存的核函数仍可能命中进程内缓存。

生成的 C++ 与 ELF 属于阶段缓存/dump 产物；SDK incbin 辅助文件使用独立的按编译键组织的
持久化缓存目录。原始临时 SDK 输入、EmitC 与宿主扩展中间文件默认在编译后清理；设置
``TMPDIR`` 仅改变临时目录位置，不会保留其内容，排查请使用逐 Pass IR dump。SDK 工具路径、
内容哈希及硬件配置均参与编译缓存标识；Python/原生前端标识由 Triton 公共缓存处理。

测试
----

测试按执行依赖分层组织，可脱离下游算子库独立运行（更多说明见 `test/README.rst <test/README.rst>`_）：

.. list-table::
   :header-rows: 1
   :widths: 30 40 30

   * - ``third_party/evas/test`` 下路径
     - 覆盖内容
     - 所需环境
   * - ``python/runtime``
     - 访问集合、缓冲、别名、eager 副本、driver 与 launcher
     - Python/pytest；原生 launcher 测试另需 g++ 与 Python 头文件
   * - ``python/compiler``
     - 绑定、参数效应、JIT、语言扩展、工具链与缓存契约
     - 与当前 Python ABI 匹配的 EVAS 原生扩展
   * - ``python/cli``
     - 算术语义、Dialect、标量访存与独立流水线
     - EVAS ``triton-opt`` CLI；宿主执行用例另需 LLVM 工具与 cc
   * - ``packaging``
     - wheel 内容、许可证、strip 及环境/部署/CI 脚本
     - 打包工具与 Python 3.10–3.14
   * - ``lit/Dialect``、``lit/Conversion``、``lit/Transform``、``lit/FLIR``
     - 校验器、降级、单 Pass 与保留的 FLIR 兼容用例
     - lit、EVAS CLI 与 FileCheck

推荐使用 CI 测试入口运行完整主机端或真实 SDK 回归（全部参数、JUnit XML 与发布 wheel
校验详见 `scripts/README.rst <scripts/README.rst>`_）::

   # 轻量独立运行时 + 打包脚本检查（无需编译 Triton 或 SDK）
   bash third_party/evas/scripts/test_evas.sh --standalone

   # 完整主机端回归（MLIR lit + 全量主机 pytest）
   bash third_party/evas/scripts/test_evas.sh --host

   # 真实 EVAS SDK ELF 编译门禁
   bash third_party/evas/scripts/test_evas.sh --sdk --sdk-root /absolute/path/to/sdk-root

   # 发布 wheel 看护（静态审计 + 隔离 venv 安装与前端冒烟）
   bash third_party/evas/scripts/verify_release_evas.sh --wheel dist/flagtree-*.whl

对应的直接调用命令::

   build_dir=/absolute/path/to/flagtree-build
   llvm_dir=/absolute/path/to/llvm-install
   export PATH="$build_dir/bin:$llvm_dir/bin:$PATH"
   TORCH_DEVICE_BACKEND_AUTOLOAD=0 TRITON_KERNEL_DUMP=0 \
     python -m pytest -q third_party/evas/test
   lit -sv "$build_dir/third_party/evas/test"
   cmake --build "$build_dir" --target check-evas

后两条命令为等价的 ``lit`` 入口。独立运行时与打包测试套件可在不安装 Triton 或 SDK
的环境下直接运行::

   PYTEST_DISABLE_PLUGIN_AUTOLOAD=1 python3.10 -I -m pytest -q \
     third_party/evas/test/python/runtime third_party/evas/test/packaging

按文件、关键字或精确参数化节点筛选用例::

   python -m pytest -q third_party/evas/test/python/runtime/test_local_shards.py
   python -m pytest -q third_party/evas/test/python/compiler/test_jit.py -k cache
   python -m pytest --collect-only -q third_party/evas/test/python/compiler/test_jit.py

运行精确节点时请为 ``file.py::test_name[parameters]`` 加引号。可选的 LLVM 工具、NumPy
或 CPU PyTorch 会启用额外用例，缺失时对应测试会跳过。编译器测试套件要求可用的原生前端，
不会将任意导入错误静默跳过。5 个已知 FLIR 限制标记为 XFAIL 并保留了上游溯源与许可证。

仿真、宿主载荷执行与前端编译均不能证明设备侧数值正确性或性能；可执行核函数需在匹配的
SDK/设备或仿真器上单独验证。可复用 IR 输入与断言位于测试树内，设计文档直接引用这些输入。

常见问题排查
------------

``cannot allocate memory in static TLS block``
   按前文在启动 Python 前配置 ``GLIBC_TUNABLES``。在旧版 glibc 宿主机上，可能还需要在
   启动 Python 前预加载 ``torch-lpu`` 运行时共享库。

   可通过 ``TORCH_DEVICE_BACKEND_AUTOLOAD=0 python -c 'import torch; import torch_lpu'``
   排查被包装的后端导入错误；单独关闭自动加载无法修复设备执行问题。

找不到 ``crtbeginS.o``、``-lstdc++`` 或 ``-lgcc``
   SDK 宿主驱动可能选错了 GCC 安装目录。使用 ``gcc -print-file-name=crtbeginS.o`` 与
   ``g++ -print-file-name=libstdc++.so`` 定位匹配的开发目录后显式指定::

      export EVAS_GCC_INSTALL_DIR=/path/to/gcc-install-dir

   该变量应指向包含 ``crtbeginS.o`` 的目录，而非动态库搜索路径。后端仅在宿主编译时将其
   传给 ``--gcc-install-dir``，不做自动探测，且需与部署宿主机匹配。

缺失 SDK 或 ``fc-opt`` 不兼容
   确认 ``EVAS_SDK_ROOT`` 指向完整解压后的 SDK 根目录、两个 EvoFC 工具来自同一安装目录，
   并运行 ``deploy_evas.sh --check``。所选 ``fc-opt`` 必须注册
   ``--evofc-flagtree-evas-codegen-pipeline``；不支持在 ``PATH`` / ``jax_plugins.epu``
   之外通过额外环境变量覆盖优化器路径。

LLVM 触发下载或头文件不兼容
   按 ``cmake/llvm-hash.txt`` 记录的提交准备完整 LLVM/MLIR 安装目录并设置
   ``LLVM_SYSPATH``。指向 SDK 的 ``evcc`` 并不能替代 FlagTree 的 LLVM/MLIR 开发依赖；
   同时请确保 ``third_party/flir`` 处于固定提交版本。

许可证说明
----------

再分发源码或 wheel 时请保留仓库及第三方许可证声明。EVAS 打包钩子会将所选 FLIR 目录下的
``LICENSE`` 复制为 ``triton/backends/evas/LICENSE.FLIR``。保留的 FLIR 测试夹具各自维持
原有许可证与溯源记录。EVAS SDK 单独分发并遵循其自身许可协议。
