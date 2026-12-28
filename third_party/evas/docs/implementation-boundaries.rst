EVAS 实现与回归边界说明
========================

本文汇总 FlagTree EVAS 后端在索引合法化、掩码访存、FMA/归约、SDK 输入适配、
自动双 die 调度、缓冲区桥接以及热路径优化方面的关键实现与验证边界。
管线细节见 `lowering 设计 <lowering-analysis.rst>`_，环境与运行入口见
`EVAS README <../README.rst>`_。

关键实现与约束
--------------

索引与字节指针
~~~~~~~~~~~~~~

SDK 对部分 i64 张量算术的类型转换不完整。EVAS 实现上下文相关的 signed-word
范围证明：对于来自 i32 或常量、且结果可表示为 signed i32 的表达式，在 i32 上
执行选择、比较、min/max 和受支持的算术，再按需要扩展回 i64。除法和余数还要求
输入有界、除数为正的 i32 常量。可能溢出的算术、未知 i64 输入和不能证明安全的
unsigned 扩展保留原类型，不按分配大小猜测值域。展开 remainder 后的等价算术
保留同一范围证明。

单个 i32 字节偏移换算为元素偏移时保留原宽度；多个 addptr 的和仍使用 i64。
仅通过 scalar byte-pointer cast 使用的 FP16/BF16/FP32/i16/i32 公开参数会
规范为 byte-storage 参数，启动指针 ABI 不变；混合 typed/byte 访问和先做
typed 指针算术的情形触发显式诊断边界。

对应测试包括 ``normalize-triton-patterns`` 下的 signed/bounded selection、
extended division、expanded remainder，以及 ``normalize-pointer-types``
下的 single-offset-width 和 typed-byte-storage 正反例。SDK 联编测试通过
内置自动双 die 与局部窗口路径验证实际 RISC-V ELF。

掩码与 gather
~~~~~~~~~~~~

signed i32 扩展得到的 gather 索引可在原始 word 类型中选择安全 lane；
多维索引展平保留同一证明。byte-buffer 包络分析同时识别 ``arith.select``
和 ``kernel.where``，并在字节视图转换前执行索引规范化。any-active 直接归约
0/1 mask，避免通过单元素 MM gather 获取控制标志；全禁用路径不读取源。

针对固定版本 FLIR 的 lane mask 处理，构建系统在构建目录生成受保护的公共指针
分析副本，将非矩形 mask 留给后续 unstructured lowering。CMake 校验预期的两个
插入位置，不修改依赖源码树。覆盖用例包括 loaded-lane-mask、
masked-gather-word-shapes、byte-buffer-views 和真实 SDK shaped-gather 测试。

FMA 与归约
~~~~~~~~~~

显式 FMA 保持融合，转换为 accumulator-first 的 ``kernel.macc``，其
payload 保留 ``math.fma``。支持 FP16/BF16/FP32、scalar/tensor 和 scalar
提升到 FP32 的路径；标量结果经真实 MM 缓冲区回读。前期 legalization 同时提升
三个操作数并保留属性，避免混合 scalar/tensor 类型。

argmin/argmax 接受长度为 1 的归约轴上由 canonicalize 折叠出的零索引；
长轴上的全零索引和非零 singleton 索引仍拒绝。对应测试为 FMA lowering、
scalar-promotion 和 arg-index-validation。

SDK 输入与同步
~~~~~~~~~~~~~~

``ev-prepare-sdk-input`` 在 SDK 边界前维护以下语义：

* 非单位 stride 的一维动态传输使用二维单列 view 保存行步长和有效长度。
* 布尔张量运算使用 0/1 byte-mask 桥接；where 的标量 payload 用按位选择
  保留 NaN、signed zero 和整数位模式。
* 静态 tensor-valued 分支结果写入分支外分配的缓冲区，避免返回不支持的
  MM memref。
* 静态、无 encoding、K 不满 64 分组的二维 F16/BF16 ``linalg.matmul`` 显式补零，
  并在 FP32 窄化 ``kernel.cast`` 场景下保持先补齐后转换。

生成的 TE 传输前后设置引擎完成边界，保证生产者完成、传输完成和 MM 复用的顺序。
本地标量读取先捕获值，再允许后续引擎复用 scratch。该保守同步策略优先保证
正确性，不以正确性测试推导性能结论。

通过 SDK 的 ``ev_comm.h`` 嵌入常量并提供对应 ``EXTERN`` 声明；测试检查
包含空格的路径、多个常量、64 字节对齐和 ELF 中的原始字节。
宿主头文件统一包含 ``hpe.h``，设备运行时统一包含 ``npurt.h``；针对 EvoFC
发射的 5 参数 ``gather_scatter_pingpong_masked(..., free_mm)``，``adapt_sdk_cpp``
内置自然对齐的 MCU 压缩实现，确保在小 ``H`` 场景下严格不越界 ``free_mm``。
``prepare-sdk-input.mlir`` 与宿主 C++ 执行测试分别检查 IR、掩码压缩和同步契约。

半精度矩阵的 K 维补齐与类型转换
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

EVAS SDK 的 FP16 K=32 矩阵运算在先前执行过 NaN 矩阵运算后，
可能对有限输入返回 NaN。``PrepareSDKInput`` 对静态、无 encoding、
K 不满 64 分组的 F16/BF16 ``linalg.matmul`` 显式补零，保留原始
accumulator 和逻辑输出。

补零输入若来自 FP32 到半精度的 ``kernel.cast``，SDK 优化会把转换
融合到带步长的复制中并导致半精度矩阵输入丢失。
变换先补齐 FP32 输入，再对连续结果执行对应的数值转换，并保留
``rounding_mode``；无其他使用者的未补齐 ``kernel.cast`` 及其临时分配
同步清理。相同元素类型的零常量在每个矩阵运算内复用。

对应测试包括 ``lit/Transform/half-matmul-padding.mlir``、
``lit/Transform/half-matmul-padding-cast.mlir``、
``test_sdk_half_matmul_padding.py`` 与
``test_sdk_half_matmul_padding_cast.py``，覆盖左右及双侧操作数转换、
共享 cast 多使用者、RNE/RTZ 舍入模式、已对齐与动态 K 的对照，以及
自动双 die 路径下的实际 SDK 联编。配套设备验证需覆盖常规矩阵/注意力算子
以及有限值与 NaN 前置运算对照。

自动双 die 调度
~~~~~~~~~~~~~~

EVAS 后端始终启用自动双 die 调度与内置局部窗口规划（无法证明局部访问时
自动回退 shared full-buffer 路径），无需额外的双 die 启动选项。
自动调度在 C++ 适配层验证当前 SDK 的每 die 16-worker 循环，按两个连续
全局 PID 区间分工，保留三维 grid 坐标。局部窗口 wrapper 绑定对应 die
的指针，以 64 位整数地址扣除元素 origin，不依赖 SDK 侧调度管线扩展选项。

纯地址描述符及其依赖链移入 PID 循环，避免无任务 die 形成局部地址。
未知调度形式、循环外访存或残留描述符消费者明确拒绝。
``test_sdk_compat.py`` 以可执行宿主 C++、UBSan 和生产 planner 绑定检查
空网格、奇数 PID、三维网格、别名写回及较大的 origin；这些模拟不替代
物理双 die 验证。

缓冲区与编译缓存
~~~~~~~~~~~~~~~~

torch-lpu 的完整 dtype view 可能沿用原分配的 shard 几何。桥接层仅在
两个 shard 的形状、placement、指针和精确或 padded storage extent 一致
时恢复分配元素单位，支持奇数 split 和跨两 die 的逻辑 singleton view。
等宽 dtype 别名共享临时存储，各参数保留自身 dtype。owning strided 分配
使用两个完整 shard 的几何确认物理 split 轴；未知 extent 或 placement
明确拒绝，不借用无法证明连续的本地窗口。
在 ``torch.inference_mode()`` 下由 vLLM 切片产生的逻辑连续分片 detached 视图
（``is_inference() == True`` 且 ``_base is None``）通过 ``detached_view`` 走保守的
共享全缓冲暂存路径，禁止借用局部窗口或作为局部根，并在存在写入时仍严格执行物理
存储重叠拒绝；同时桥接层通过无包名依赖的协议校验（验证 ``_base``、``dtype``、
``device``、``shape``、``stride()``、``offset``、``element_size()``、``data_ptr()``
及 ``untyped_storage()`` 一致性）兼容各类符合协议的 ``StridedBuffer`` 包装对象。

工具缓存身份每次读取编译器内容摘要，避免相同大小、相同文件时间戳的
原地替换误复用缓存 ELF 或 launcher。测试覆盖 dtype-view、strided allocation
及保留 stat 信息的宿主编译器替换场景。

正确性加固、热路径优化与 IR 快路径
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

FlagTree EVAS 后端在 MLIR 正确性、宿主启动热路径与 IR 精简方面实施了以下机制：

* **MLIR 正确性边界**：``NormalizePointerTypes`` 仅删除目标类型确为 ``i8`` 的
  冗余布尔指针 bitcast 且不改写外部/内部 helper 签名，并以类型化
  ``replaceOpWithNewOp<triton::LoadOp>`` 改写 ``broadcast(addptr(...))`` 保留
  全部 MLIR Properties；``PrepareSDKInput`` 支持混合 tensor/scalar 的 ``scf.if`` 并在无法展开的非连续
  1D DMA 上显式报错；``ExportLocalAccessGraph`` 拒绝调用与原子操作；
  ``LegalizeTritonOps`` 支持 ``arith.remui`` 指针展开、``FixupForOp`` 标量回提
  与 ``LiftBitcast`` 空类型守卫；``TritonComputeToNamedOps`` 放行 Linalg/Kernel
  区域内标量 ``arith.bitcast``。
* **C++ 同步与数学语义**：``_fence_sdk_transfers`` 使用 ``{ FENCE_ALL(); ...;
  FENCE_ALL(); }`` 保护单语句控制流分支，并折叠同块内前置重复 ``FENCE_ALL``；
  ``libdevice`` 的 ``finitef``/``isfinited``/``isinf``/``isnan`` 使用无符号整数
  位模式判定，免疫设备端 ``-ffast-math``；``ReadonlyDataCache`` 支持逻辑连续的
  分片张量并采用独立的 ``complex32``/``complex64`` 逐字安全拷贝；``utils.run_command``
  将成功执行日志记录在 debug 级别。
* **宿主 Launch 与 Planner 热路径**：``_Launcher`` 按实例缓存热路径扩展元数据，
  避免重复哈希 ``evcc``/ELF；CPU staging 在运行时动态查询存储基址与字节长度，
  不同尺寸/偏移复用单份宿主 ``.so``；模块 LRU 缓存按设备隔离，且在
  ``module.launch`` 期间释放全局缓存锁、在 ``evDeviceSynchronize`` 期间释放 GIL，
  原生扩展使用栈局部 ``LaunchState`` 与 ``pending_mutex`` 保障并发与重入安全；
  ``local_shards.access_footprints`` 按访问图、标量参数与 grid 做有界 LRU 记忆化。
* **IR 瘦身与快路径**：公共 ``SignedIndexBounds`` 复用于
  ``TritonComputeToNamedOps``，为 ``[-2^24, 2^24]`` 有界 i32 比较、全 i32 域
  ``0``/``-1`` 符号位比较、有界 i32 ``cumsum``、2 的幂常量整除/取模及常量浮点
  ``maximumf``/``minimumf``/``maxnumf``/``minnumf`` 提供精确快路径；同块共享
  mask 的 masked gather / byte-buffer gather 复用 ``argmax`` 与控制读取；
  ``EliminateInverseTransposes`` 执行不动点多源子图消除。

对应测试包括 ``lit/Conversion/fast-path-lowering.mlir``、
``lit/Transform/rewrite-broadcast-pointers.mlir``、
``lit/Transform/normalize-pointer-types/boolean-pointer.mlir``、
``lit/Transform/legalize-triton-ops.mlir``、
``lit/Transform/prepare-sdk-input-invalid.mlir``，以及 ``masked-gather.mlir``、
``byte-buffer-views/lower.mlir``、``eliminate-transpose.mlir``、
``prepare-sdk-input.mlir`` 和 ``test_launcher*.py``、``test_local_shards.py``、
``test_readonly_data.py``、``test_compiler.py``、``test_libdevice_math.py``、
``test_arithmetic_semantics.py`` 中的边界用例。

验证与边界
----------

测试入口 ``test/pytest.ini`` 明确发现 ``python`` 和 ``packaging``，并提供
公共辅助包路径；根目录 ignore 为该配置保留例外。详细测试组织与运行命令见
`测试说明 <../test/README.rst>`_。

主机回归命令应显式设置 ``TORCH_DEVICE_BACKEND_AUTOLOAD=0`` 和
``TRITON_KERNEL_DUMP=0``；涉及真实 SDK 联编的用例另需显式配置
``EVAS_SDK_ROOT``。前端编译、宿主模拟、ELF 生成及打包测试仅验证对应主机阶段
契约，不等同于真实设备的数值精度或性能验证；FP64/Complex128 及具体算子的
设备侧数值与性能需在目标硬件及对应 SDK 上单独验收。
