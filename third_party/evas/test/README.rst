EVAS 测试组织与覆盖说明
=======================

测试按运行依赖归类，文件名再说明具体职责。pytest 与 lit 使用不同的发现入口，
公共 kernel、模拟 runtime 和输入 IR 只有一份定义。运行命令从 FlagTree 根目录执行。
这里的测试主要验证前端和宿主侧契约；没有把模拟 SDK、宿主数值执行或 XFAIL
计为真实 EVAS 设备支持。
索引、FMA、SDK 交接、缓冲区与热路径实现的详细约束见
`实现与回归边界说明 <../docs/implementation-boundaries.rst>`_。

分类与入口
----------

.. list-table::
   :header-rows: 1
   :widths: 25 45 30

   * - 路径
     - 覆盖范围
     - 运行依赖
   * - ``python/runtime``
     - 地址集合、局部窗口、缓冲区、只读副本、eager、driver、launcher
     - Python 3.10+、pytest；直接加载源码，无需安装 Triton 或 SDK
   * - ``python/runtime/test_launcher_native.py``
     - 编译并执行真实生成的宿主 launcher；SDK 为可记录排队操作的桩
     - 另需 g++ 与当前 Python 的开发头文件
   * - ``python/compiler``
     - 原生绑定、TTIR 访存效果、JIT、语言扩展、自动双 die 适配、SDK 选择与缓存
     - 匹配当前 Python ABI 的 EVAS libtriton；SDK 联编用例另见下方
   * - ``python/compiler/test_cli_parity.py``
     - JIT 与 CLI 管线、地址元数据及错误诊断的一致性
     - 原生前端与 EVAS triton-opt
   * - ``python/compiler/test_libdevice_math.py``
     - libdevice 算法的 CPU interpreter 数值结果
     - 原生 Triton 与 NumPy；不验证 SDK 数值精度
   * - ``python/compiler/test_sdk_*.py``，``test_sdk_compat.py`` 除外；以及 ``test_compiler.py`` 的 incbin 用例
     - 真实 SDK 联编并检查 RISC-V ELF、常量字节与对齐；不启动设备
     - 原生前端、``EVAS_SDK_ROOT`` 及匹配的 fc-opt、fc-translate、evcc
   * - ``python/compiler/test_sdk_compat.py``
     - 自动调度、局部窗口与引擎同步的可执行宿主模拟
     - 原生前端、宿主 C++ 编译器与 UBSan；不启动设备
   * - ``python/cli``
     - 命名算子的数值语义、方言契约、标量 DDR 降低、独立 CLI 管线
     - EVAS triton-opt；宿主 payload 执行另需 mlir-opt、mlir-translate、llc、cc
   * - ``packaging``
     - wheel 内容、许可证、调试符号处理、环境配置和部署脚本
     - setuptools、wheel、packaging 与 Python 3.10–3.14
   * - ``lit/Dialect``
     - TableGen/verifier 的正反例及命名操作泛化
     - lit、EVAS triton-opt、FileCheck
   * - ``lit/Conversion``、``lit/Transform``
     - 完整降低、单个 pass、访存 mask、指针类型与控制流回归
     - 同上
   * - ``lit/FLIR``
     - 九份保留的上游兼容输入与五项已知限制
     - 同上；LICENSE 和 provenance.json 保留来源与原始哈希

``pytest.ini`` 为 pytest 设置公共辅助包路径，统一发现 ``python`` 与
``packaging``。``lit.cfg.py`` 只发现 ``lit`` 下的 MLIR；CMake 的
``check-evas`` 仍使用现有构建目录入口。``Inputs/add.ttir`` 是独立 CLI 输入，
不是额外的测试套件。``python/evas_test_support`` 只包含共享源码路径、JIT kernel、
编译辅助函数、标准库 tensor/copy 模拟器和 SDK 桩头文件，各测试模块直接复用这里的公共实现。

运行方法
--------

推荐直接使用 CI 测试与发布看护脚本（完整参数与全部 5 个脚本说明见
`脚本使用说明 <../scripts/README.rst>`_）::

   # 无需编译与 SDK 的轻量看护（runtime + packaging）
   bash third_party/evas/scripts/test_evas.sh --standalone

   # 完整宿主前端回归（自动发现 build/cmake.* 与 LLVM，依次运行 lit 与全量 pytest）
   bash third_party/evas/scripts/test_evas.sh --host

   # 真实 EVAS SDK ELF 编译看护（默认禁止静默跳过）
   bash third_party/evas/scripts/test_evas.sh --sdk --sdk-root /path/to/evas-sdk

   # 发版 wheel 静态审计 + 隔离安装与前端冒烟看护
   bash third_party/evas/scripts/verify_release_evas.sh --wheel dist/flagtree-*.whl

也可手动调用底层命令（需要匹配 ABI 的 EVAS 安装，以及构建出的 CLI 和 LLVM 工具）::

   build_dir=/absolute/path/to/flagtree-build
   llvm_dir=/absolute/path/to/llvm-install
   TORCH_DEVICE_BACKEND_AUTOLOAD=0 TRITON_KERNEL_DUMP=0 \
     PATH="$build_dir/bin:$llvm_dir/bin:$PATH" \
     python -m pytest -q third_party/evas/test
   lit -sv "$build_dir/third_party/evas/test"

主机核验关闭设备后端自动注册和 IR dump。直接调用 lowering 的部分单元测试
使用最小 metadata，不提供 dump 所需的编译 hash；IR dump 的专门用例会自行
设置所需上下文。真实 SDK 联编用例还需先按主 README 配置 SDK。

安装了 Python 3.10、pytest 和打包测试依赖后，可单独运行无需 Triton 安装的部分::

   PYTEST_DISABLE_PLUGIN_AUTOLOAD=1 python3.10 -I -m pytest -q \
     third_party/evas/test/python/runtime third_party/evas/test/packaging

单独验证某个职责或用例::

   python -m pytest -q third_party/evas/test/python/runtime/test_local_shards.py
   python -m pytest -q third_party/evas/test/python/compiler/test_jit.py -k cache
   python -m pytest -q third_party/evas/test/python/cli/test_arithmetic_semantics.py -k truncates

缺少可选宿主编译器、LLVM 工具、NumPy 或真实 CPU PyTorch 时，对应测试报告 skip。
需要原生前端的 ``compiler`` 套件应在正确安装 EVAS 后运行；导入失败不会被统一
转换成 skip。五项既有 FLIR XFAIL 保留原因，意外通过时要求复核标记。

覆盖边界
--------

* ``runtime`` 的排队 copy 模拟器检查源/目标数据、别名偏移、实际搬移次数、完成
  顺序及失败后的存储保留。只读数据冷启动/热复用、跨 die 借用和局部窗口写回均
  保留了独立断言；相同算子在不同层次的测试不因名称相似而删除。
* ``test_launcher.py`` 检查 Python 路由、按设备隔离的模块 LRU 缓存与并发锁释放、
  热路径扩展缓存失效、输入 stream 完成与 hook 顺序；``test_launcher_native.py``
  检查生成的 C++ 参数解析、动态 CPU staging 复用、多线程并发与失败回收。
  ``compiler/test_runtime_protocol.py`` 专门检查真实 CompiledKernel 初始化。
  这三种测试覆盖不同边界，分别保留。
* ``compiler`` 通过真实 TTIR 和 libtriton 进行 lowering，SDK 选择测试使用临时
  工具和安装目录。完整 JIT 算子矩阵保留；CLI 一致性测试选择结构化 add、不规则
  gather、整数 scan、matmul、TopK 和标量控制流六类代表用例。
* 数值探针共享一套命名操作求值器，模拟 SDK 的 FP32 比较规则。整数比较覆盖
  1/8/16/32 位、符号位和 2^24 相邻值；浮点比较覆盖全部 16 个谓词、NaN、
  无穷和有符号零。比较后 select 的预期来自独立 IEEE 谓词逻辑，而不是另一次
  编译输出。浮点转整数按 IR 中的实际 rounding_mode 求值，覆盖向零截断。
* 方言的宿主执行测试验证泛化后的 Linalg payload；它们与 SDK 命名算子数值探针
  分别检查两个实现边界，不等同于真实设备执行。
* 打包测试使用临时 venv、合成 SDK metadata 和替代的 pip 构建步骤，真实执行
  wheel 拆包/重打包和宿主共享库 strip。它们不构建完整 FlagTree，也不安装 SDK。

设计文档直接引用 ``Inputs``、``lit`` 和 pytest 中的输入与断言，避免另存手工
探针。编译与访存契约见 `lowering 设计 <../docs/lowering-analysis.rst>`_，
操作结构和接口见 `方言契约 <../docs/dialect-analysis.rst>`_。
