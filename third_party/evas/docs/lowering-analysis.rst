EVAS lowering 设计
==================

本文说明当前 TTIR 到 SDK 交接的实现、必须保留的语义以及扩展边界。
环境、构建和部署命令见 `EVAS README <../README.rst>`_；方言结构与接口约束见
`方言契约 <dialect-analysis.rst>`_。本文中的源码和测试路径相对
``third_party/evas``，公共 FLIR 路径相对 FlagTree 根目录。

前端复用公共 FLIR，不直接依赖另一个 triton-shared checkout。FLIR 版本由
``python/setup_tools/utils/__init__.py`` 固定，源码位于 ``third_party/flir``。
其中的 ``triton-shared`` 头文件路径和 CMake 目标是上游内部名称。

.. contents:: 目录
   :local:
   :depth: 2

编译边界与分析元数据
--------------------

当前编译过程为::

   @triton.jit
     -> 通用 TTIR 优化
     -> 实际 TTIR 的参数访问分析、可选地址图导出
     -> EVAS/FLIR 形状、指针与计算 lowering
     -> Linalg / kernel / tensor / memref / SCF / EmitC
     -> fc-opt / fc-translate
     -> C++ 适配与 evcc
     -> ELF / launcher / 数据准备

``backend/compiler.py`` 中的 ``_optimize_ttir`` 执行内联、tensor-pointer 和
descriptor-to-pointer 改写、canonicalize、combine、broadcast reorder、CSE、
LICM、symbol DCE 和 loop unroll。直接传入的 TTIR 文件跳过这一阶段，不能假定
它已经内联或完成 descriptor-to-pointer 规范化。

``_lower_ttir_to_linalg`` 重新解析实际输入，更新入口名、``buffer_access`` 和
可选 ``local_access``，再调用 ``libtriton.evas``。因此 IR override 使用其自身的
访问契约，而不会沿用原始 kernel 的参数角色。

* ``buffer_access`` 记录参数读写角色，供缓冲区准备、别名检查和写回使用。
  无法验证的效果必须保守处理。
* ``local_access`` 记录与张量内容无关的地址、mask 和控制域，用于启动时计算
  局部窗口。加载得到的索引或无法表示的地址图会禁用该分析。
* ``local_access.abi`` 表示可以使用扩展指针/原点调用约定。实际布局、边界和
  别名是否允许局部窗口，仍由运行时判断。导出成功不等于运行时一定走 local。

原生入口 ``triton_evas.cc`` 和开发 CLI ``bin/triton-opt.cpp`` 共用
``buildTritonToEvasPipeline``。CLI 单独运行 lowering 不会替代 Python 的
参数分析、数据准备和启动过程。

原生 Pass 的组织与顺序
----------------------

完整顺序由 ``lib/Conversion/TritonToEvas/TritonToEvasPipeline.cpp`` 定义。
下表按实际执行顺序分组；清理 Pass 也保留在其所属阶段。

.. list-table::
   :header-rows: 1
   :widths: 20 45 35

   * - 阶段
     - 实现或 Pass
     - 目的
   * - 输入与形状
     - VerifyEvasFLIRInput、LegalizeTritonOps、NormalizePointerTypes
     - 拒绝不支持的语义，准备 scalar/tensor 形式及可分析指针（含布尔存储、字节视图与广播指针）
   * - 规则指针
     - FLIR TritonToStructured、CSE、canonicalize
     - 保留规则访存的 offset、shape、stride 和矩形 mask
   * - 不规则指针准备
     - NormalizeTritonPatterns、IsolateEvasPtrToInt、FLIR TritonToUnstructured、NormalizeTritonPatterns
     - 适配控制流与数值操作，拆出剩余访存基址、索引和 mask 并重新证明索引范围
   * - 字节视图与计算
     - LowerByteBufferViews、TritonComputeToNamedOps
     - 先推导字节视图包络，再执行命名算子转换（含 EVAS TopK）
   * - 局部优化
     - EliminateInverseTransposes、canonicalize
     - 删除已证明安全的逆转置子图与死操作
   * - 访存与指针收尾
     - LowerUnstructuredMemory、EvasStructuredToMemref、empty-tensor-to-alloc-tensor、FLIR TritonPtrToMemref、reconcile-unrealized-casts
     - gather/scatter、标量 TE/MM 桥接、规则 memref 访问与指针/cast 收尾
   * - 末端检查
     - lift-cf-to-scf、CSE、canonicalize、PrepareSDKInput、VerifyEvasPointerBoundary
     - 保留 SDK 传输、选择与分支语义，拒绝残留 Triton/FLIR 指针和操作

顺序中有三项不能随意交换：

* 字节视图包络分析依赖原始整数比较，必须在比较分解前执行。
* ptr-to-int 隔离紧邻 FLIR 不规则转换；中间插入 CSE/canonicalize 会合并临时
  别名，重新触发固定 FLIR 版本的 use-list 改写问题。
* 标量 masked memory 必须在 FLIR 的通用标量转换前由 EVAS 处理，避免丢失 mask。

内部文件和工厂函数按功能命名；已有 CLI 参数仍保留，例如
``--expand-tt-ops``、``--ev-fix-bitcast-ptr-analysis``、
``--evas-triton-arith-to-linalg`` 和 ``--evas-unstructured-to-linalg``。
这些保留的 CLI 参数名不改变当前实现的职责。

形状、控制流与函数 ABI
----------------------

``lib/Transform/Triton/LegalizeTritonOps.cpp`` 传播单元素张量形式，并同步改写
producer、consumer、循环 iter_args/yield 和分支结果。归约结果用于 if/while
条件、for 边界或标量返回时，必须保留 scalar extract；张量用户通过 splat 衔接。
普通向量的元素提取不能作为单元素冗余操作删除。

``NormalizePointerTypes.cpp`` 将受支持的布尔存储表示规范为字节，处理受限
i8 byte-buffer 重解释，并将 ``tt.load(tt.broadcast(tt.addptr(...)))`` 改写为
``addptr`` 在外侧的形式，使 FLIR 能分析 stride。字节到元素偏移的换算必须证明
对齐和整除，不能向下取整猜测地址，也不覆盖任意指针使用形式。

单个 signed i32 字节偏移换算为元素偏移时保留 i32。除数是正的元素字节
宽度，换算不会扩大数值范围，也无需引入 SDK 尚不能处理的 i64 张量除法。
多个 addptr 偏移仍先以 i64 求和再统一换算，保留超出 i32 范围的字节位移；
原始 i64 偏移和 unsigned 扩展也不缩窄。

对于由 signed i32 直接扩展得到的 i64 索引，若除数是正的、可表示为 signed
i32 的常量，则先在 i32 上执行截断除法，再将商扩展回 i64。商仍可表示为
i32，这个变换对负数和 INT32_MIN/MAX 也保持精确，避开 SDK 对 i64 向量
除法的不一致类型转换。

对于形如 ``splat(base_i64) + extsi(lane_i32)`` 的仿射 i64 网格偏移（如
``pid.to(tl.int64) * BLOCK + arange(0, BLOCK)``），在证明无 i64 溢出且
``base >= 0``、``0 <= lane <= INT32_MAX`` 时：

* 与标量 i64 边界的有符号/相等比较在标量侧将 ``limit - base`` 钳制至
  ``[L - 1, H + 1]``，再降为等价的 i32 向量比较（保持全 64 位语义并命中
  fp32 有界比较快路径）；
* 以标量 i32 范围除数（含运行时 ``n_cols`` 与负除数）作整除或取模（含展开
  形式 ``x - (x / d) * d``）时，分解为标量 i64 商/余数 ``q0, r0`` 与无符号
  32 位向量除法 ``(r0 + lane) /u |d|``（满足 ``r0 + lane < 2^32``、商增量在
  ``[0, H]`` 且非负、余数在 ``[0, |d| - 1]``）；
* 常量非负步长乘法、形状展开/广播（如 2D 线性化索引
  ``rm[:, None] * N + rn[None, :]``）、仿射求和、``trunci`` 及
  ``tts.gather``/``tts.scatter`` 保持该仿射结构，并在进入计算转换前将 64 位
  标量基址偏移提升至 ``tt.addptr``（最终降为 ``memref.reinterpret_cast`` 的
  64 位偏移），使 TE gather/scatter 的向量索引保持非负 i32 且无残留 i64 张量
  算子；对运行时步长的线性仿射偏移（含 ``row * a_s0 + col * a_s1`` 与有界
  减法项 ``row * s0 - arange * s1``），在标量侧检查全部运行时步长满足非负
  残差条件后同样提升 64 位基址，既避免超过 ``2^31`` 时的 32 位截断溢出，
  又不在负步长时引入负偏移。

实际任意 i64 输入、unsigned 扩展、非 splat 张量除数、潜在溢出的未知基址
及超出 i32 范围的除数不使用这些规则。张量 ``i64`` 访存（``*i64``）与
``f64 <-> i64`` ``kernel.bitcast`` 在前端直接给出显式诊断，避免被 SDK
``ev-rewrite-data-type`` 静默窄化为 4 字节步长或破坏位宽不变式。当剩余的
宽位宽张量进入带 region 的 ``kernel.*`` 算子（``kernel.where``、
``kernel.bitwise_*``、``kernel.shift_*``、``kernel.truncdiv``、
``kernel.mod``、``kernel.range``）时，``PrepareSDKInput`` 在 SDK 边界以
``unrealized_conversion_cast`` 桥接至 ``i8``/``i32``（并对 ``f64`` 等其它
宽负载补齐 ``i1``→``i8`` 条件桥接），避免 SDK ``ev-rewrite-data-type``
改写外层类型和块参数却跳过 ``kernel.*`` region 内部算子导致的校验错误；
``LegalizeTritonOps`` 与 ``PrepareSDKInput`` 同时通过 ``FixupWhileOp`` 与
``materializeWhileTensorArgs`` 支持 ``scf.while`` 内的标量归约累加，使
``scf.condition`` 仅携带标量操作数。

索引选择、比较及 min/max 也保留相同的 signed-word 证明。范围推导仅使用
整数类型、常量、``make_range``、程序 ID、循环边界及支配使用点的分支条件；
不从分配大小猜测加载值。可能回绕的算术退回完整类型范围。仅在整数输入
来自 word 值或常量、结果可表示为 signed i32 时，才在 i32 上计算并扩展回
i64；除法还要求操作数也可表示为 i32。未知 i64 加载/参数、可能超出 i32
的和以及不满足证明的 unsigned 扩展继续保留宽类型。
unstructured 指针转换组合新的偏移后，会在字节视图与 named-op 转换前重新执行
该证明。masked-gather
仅在偏移是 signed i32→i64 的精确扩展时使用其原始 i32 索引选择安全 lane，
展平多维偏移的 ``tensor.collapse_shape`` 也保留这个证明，并在原始 i32
张量上执行相同的形状变换。字节视图同时识别较早阶段的 ``arith.extsi``，
索引临时缓冲区采用选择后的类型。不截断任意 i64 数据或完整 unsigned i32
零扩展。这些规则不提供通用 i64 张量算术或数据路径支持。

影响指针的张量 remainder 在前期展开为除法、乘法和减法，规避当前 FLIR 对
跨周期 modulo 的结构化误判。因此默认 TTIR 的 modulo 访问通常进入 gather，
不能用后端保留的特殊重复 copy 路径推断其实际行为。

计算转换向有定义的函数追加 ``grid_x/y/z`` 和 ``pid_x/y/z`` 六个 i32 参数。
外部声明保留声明 ABI；函数调用需保持对应参数约定。未内联的指针 helper
仍可能受到 FLIR 限制，声明转换成功不代表任意外部设备函数都可调用。

规则访存与计算 tile
-------------------

``StructuredToMemref.cpp`` 结合 EVAS 规则和 FLIR 转换，将规则 tensor pointer
变为包含 offset、size 和 stride 的 memref view。矩形 masked load 先初始化
完整 tile，再只复制有效 subview；store 只写有效范围。

``test/Inputs/add.ttir`` 是一份完整的 128 元素加法输入。它的前端输出仍包含
``linalg.add`` 的 ``tensor<128xf32>`` 输入和输出；mask 限制的是实际访存范围，
并不要求改变计算 tile shape。

前端 ``memref.alloc`` 不等于框架 DDR 分配，``memref.copy`` 也不等于一次
主机到设备传输。位置、复用和最终指令由 SDK 决定。仅观察 shape 或统计前端
copy，不能判断双 die 是否切分、实际 DDR 搬移次数或性能。

不规则读取与写入
----------------

``UnstructuredMemory.cpp`` 处理普通 gather/scatter 及受支持的间接 tensor
pointer。直接 gather 将索引展平、执行 ``kernel.take``，再恢复结果 shape。
tensor-pointer 路径需要静态 shape/stride，并受 rank 和结构化 offset 约束。
不能证明适用时保留失败诊断，不猜测地址。

``MaskedGather.cpp`` 的安全路径是：

1. 将 mask 转为 0/1 标志，选择一个启用 lane；只有 mask 标志经过浮点转换。
2. 取得该 lane 的真实整数 offset，将禁用 lane 的索引重定向到此安全位置。
3. 直接归约 0/1 mask 得到 any-active 标量条件，避开单元素 MM gather
   在重复执行时的控制值问题。全禁用时不读取源，仅初始化结果。
4. 恢复 ``other``；未提供 other 的禁用 lane 可取允许的未定义值零。
5. 同一基本块内共享同一原始 mask（含经 ``tensor.collapse_shape`` 展平的多维
   mask）的多条 masked gather 或 byte-buffer gather 通过 ``MaskedGatherMaskCache``
   在显式支配检查后复用 ``kernel.argmax`` 与 ``__evas_read_mask_predicate``，
   减少重复归约与跨引擎同步。``LowerByteBufferViewsPass`` 亦跳过 0 元素 gather
   并将 ``kernel.where`` 收拢至 ``scf.if`` 的 ``then`` 分支。

重定向发生在 take 之前，结果 select 不能替代访问保护。不能无条件改用索引
零：基址和偏移组合不保证零就是合法地址。占位源 view 的 shape 也不是实际
allocation 容量证明。原始启用 lane 的地址合法性仍属于 kernel 的输入契约。

结果缓冲区放在 if 外部，分支内写入，以适配当前 SDK 对 tensor-valued
``scf.if`` 的限制。通用 masked gather 需要额外选择、scratch、局部传输和等待；
常量或可证明的规则 mask 应优先保持较便宜的规则路径。

scatter 使用 ``kernel.ev_scatter``、ui8 mask 和 SDK scratch。当前 SDK 对带 mask
的多列更新有 W == 1 限制；EVAS 将完整元素 offsets、values、mask 一起展平，
保留原始 stride 和禁用写语义。不带 mask 的路径保留原结构。
普通 scatter 不提供原子归约或重复地址冲突消解。

标量 DDR 访问与缓存一致性
-------------------------

MCU 对 DDR 的直接解引用存在缓存一致性问题；volatile 或引擎 fence 本身不能
替代 DDR cache clean/invalidate。当前实现由 TE 访问 DDR，MCU 只读写显式分配
的本地 MM，桥接接口位于 ``include/evas/Support/LocalScalarBridge.h``。

* 读取：在 mask 的 true 分支创建单元素 DDR view 和 MM，等待生产者，copy
  DDR→MM，helper 等待完成并将本地位值捕获到标量，再建立 MCU 顺序和引擎
  完成边界，之后才允许复用 MM。控制值即使在后续向量操作后才消费，也不能
  延后到 MM 被覆盖后再读取。false 分支返回 other，不读取源。
* 写入：helper 等待 MM scratch 的旧使用者，写 MM 并建立 MCU 内存顺序，
  再 copy MM→DDR，最后 ``FENCE_TE`` 等待写回。false 分支不写入。
* 归约和 masked-gather 控制值：先显式 materialize 到真实 MM，再读标量。
  仅指定 buffer 的 memory space 不代表已经完成实际复制。

MM space 3、rank-1 三个 i64 的描述符和 ``EVAMIND_MM_BASE`` 是当前 SDK 约定，
并非可通用套用的硬件属性。更换 SDK/架构时必须重新验证。

该路径支持的标量内存元素为 i8/i16/i32/f16/bf16/f32/f64。标量 i64 和 i1
在前置检查中拒绝，避免 SDK 截窄或 FLIR 存储类型不一致。能够证明的地址
扩展、常量和算术转成 index，并保留 signed/unsigned 解释；未知运行时 i64
来源给出诊断。它不表示任意张量 i64 运算均受支持。

桥接不增加 DDR scratch 或跨 die 广播，也不实现程序间同步。源数据就绪和
双 die 数据放置还需要 launcher/运行时契约。设备缓存行为必须在目标环境
验证，宿主 helper 测试不能模拟硬件缓存。

计算语义与 SDK 能力
-------------------

``TritonComputeToNamedOps.cpp`` 优先使用 EVAS 语义适配，再复用 FLIR 的命名
操作、形状、矩阵、归约和通用 fallback。不能因某个 pattern 返回 failure 就
判断整体不支持，也不能因最终没有 Triton op 就判断 SDK 一定支持。

需要保留的计算契约包括：

* cast 显式保存整数 signedness；float-to-integer 使用 RTZ。signed i1 的置位
  值是 -1，不能套用 unsigned 0/1 语义。
* i32 比较默认通过分段整数逻辑避免 SDK fp32 比较丢失大整数差异；当公共
  ``SignedIndexBounds`` 证明两操作数均落在 fp32 精确整数区间
  ``[-2^24, 2^24]``（无符号为 ``[0, 2^24]``）内时，直接降级为单条
  ``kernel.less`` / ``kernel.less_equal``。对全 i32 域内与 ``0`` / ``-1``
  的有符号比较（``x < 0``、``x <= -1``、``x >= 0``、``x > -1``），使用位精确
  符号位提取（``x >>u 31``）加相等/不等判定（2 条 op 替代 12 条）。浮点比较
  保留全部 ordered/unordered 谓词。整数 extrema 复用精确比较（同样享受有界与
  符号位快路径），浮点 extrema 区分 NaN 传播及正负零，并在常量操作数可证
  非 NaN、非零或自然在 ``±0.0`` 平局胜出时省略冗余守卫。
* 2 的幂常量 i32 除法与取模在无符号（覆盖至 ``2^31``）或已证非负有符号输入下
  强度削减为 ``kernel.shift_right_logical`` / ``kernel.bitwise_and``；未知符号
  的有符号输入保留 ``kernel.truncdiv`` / ``kernel.mod``。
* tensor bitcast 保持位模式；标量 f32/i32 bitcast 走专用 helper，但位于
  Linalg/Kernel payload 区域内的标量 bitcast 保持合法。
* 显式 ``math.fma`` 转换为 accumulator-first 的 ``kernel.macc``，其可执行
  payload 保留一次舍入的 ``lhs * rhs + accumulator``。它不依赖普通乘加的
  自动融合选项。FP16、BF16 和 FP32 标量通过单元素张量及真实 MM 缓冲区
  回读，避免半精度 ``tensor.extract`` 的 SDK 限制；已位于 Linalg/Kernel
  payload 内的标量 FMA 不重复张量化。
* 带 ``evas.reduce_kind`` 的 arg-index 归约验证索引来源、combiner 和未使用的
  value 结果，不能仅靠标签把任意归约改成 argmax/min。
  单元素轴的零基索引可被 canonicalize 折叠为 ``dense<0>``；仅在轴长为 1
  时接受该形式，长轴的全零索引和单元素轴的非零索引仍拒绝。
* 精确 i32 cumsum 默认分四个字节执行 scan 并组合进位（轴长最多 65,536，这是
  fp32 精确累加的数值边界，不是性能参数）；当 ``SignedIndexBounds`` 证明
  ``extent * max(|lo|, |hi|) <= 2^24``（如 0/1 mask 扫描）时，直接发射单条
  ``kernel.cumsum``。

dot、普通 reduce、数学函数及 generic fallback 的实际 dtype、累加精度和
执行能力仍取决于 SDK。设备编译使用 fast-math；本地 payload 语义测试不能
替代 SDK 数值测试。原子操作、残留指针以及部分宽整数/FP8 能力仍有限制。

SDK、双 die 与性能空间
----------------------

阶段名保持 ``ttir -> ttsharedir -> cc -> elf``。
``to_ttsharedir=True`` 只编译前端，在最终 elf 槽保存 IR 文本；它不是可执行文件。

交接 SDK 前运行 ``ev-prepare-sdk-input``，保留当前 SDK 转换易丢失的语义：
一维非单位步长的传输改用二维单列 view，以 DMA 行步长保存原 stride（无法展开
时显式报错而不是静默丢失步长）；动态 mask 仍限制实际复制长度。``kernel.where``
的低于或等于 32 位标量 payload 使用等价的按位选择，避免 SDK 将 i1 区域参数拓宽
为 i8 后产生非法 ``arith.select``，同时保存浮点位模式。布尔与、或、异或及选择
的张量结果沿用比较算子的 0/1 byte mask 约定，保存 payload 参数和结果类型的一
致性。静态张量的 ``scf.if`` 结果（含与标量混用的多结果分支）将静态张量写入分支
外独立缓冲区，同时保留非张量结果由 ``scf.if`` 直接 yield。静态、无 encoding、
K 不满 64 分组的二维 F16/BF16 ``linalg.matmul`` 显式补零；当输入来自 FP32 窄化
``kernel.cast`` 时先补齐 FP32 再执行连续转换并保留 ``rounding_mode``，同时清理
无其他使用者的原未补齐转换。

当前 SDK 还可能在 TE 初始化与 VE 消费之间，或 VE 结果与 TE 写回之间缺少
引擎等待。C++ 适配层在生成的 ``line_copy``、``constant_fill``、``broadcast``
和 gather/scatter TE 传输前后插入 ``FENCE_ALL`` 并封装为独立 ``{ ... }`` 语句块
（保证单语句 ``if``/``else``/``for`` 分支结构安全），并在同块内折叠相邻重复的
``FENCE_ALL``。该策略保守地串行化传输边界，后续性能优化需要保留这些依赖。

``EliminateInverseTransposes`` 从每个汇聚 ``linalg.transpose`` 逆向收集同基本块
的封闭元素级子图并迭代至不动点，支持交错转置、多源逆转置融合、splat 常量、
``linalg.fill`` 与常见同形 ``linalg``/``kernel`` 元素级算子；跨块或存在逃逸
用户的转置仍保持不变。

交接前将入口通过符号表改名为 ``kernel``，保留外部 wrapper 的原始名字。
``fc_opt_command`` 选择 ``evofc-flagtree-evas-codegen-pipeline``，只传当前 SDK
已支持的选项。自动双 die 调度和局部窗口 ABI 由 C++ 适配层实现，不向 SDK
请求 ``auto-dual-die`` 或 ``local-shards`` 管线扩展。
``fc-translate`` 产生 C++，``adapt_sdk_cpp`` 补充 SDK helper 和入口适配，
随后由 evcc 生成 ELF。

SDK 常量二进制通过 ``ev_comm.h`` 提供的 ``INCBIN`` 嵌入，保留路径引用和
对齐约定；配套 ``EXTERN`` 将生成代码中的符号声明为对应类型和长度的
外部数组。编译验证同时检查 ELF 中多个常量的符号、64 字节对齐和原始字节。

byte-buffer 访问包络在 compute 转换前推导，同时识别 ``arith.select`` 和
``kernel.where``。访问 mask 蕴含选择条件时仅推导启用分支；否则两个分支
都必须有界，并取它们的包络。未知分支不会用结果形状或假定容量代替。
固定版本 FLIR 的公共指针分析由 EVAS 构建生成受保护副本：逐 lane 的布尔
mask 交由后续 unstructured 转换处理，保留原始加载、存储和 inactive 语义。
依赖源码 checkout 不会被修改。

适配层验证 SDK 现有的每 die 16-worker 网格循环，将其改为两段互不重叠的
全局线性 PID 区间：die 0 为 ``[0, ceil(total/2))``，die 1 为其余区间。
原始三维 grid 和 program ID 坐标不变，与运行时访问规划的区间一致。
未知的调度形式、已有 die 映射或不匹配的 worker 几何会明确报错。
SDK 提前生成的纯地址描述符初始化按依赖顺序移入 PID 循环，包括多字段
reinterpret 描述符、常量下标的本地字段读取和由此构成的 view 地址链。
循环外的实际访存、动态下标、未知调用或残留描述符消费者仍拒绝自动调度。
局部地址 ABI 在导出 wrapper 中选择对应 die 的指针，并按元素宽度用 64 位
整数地址减去窗口 origin；SDK 内部 kernel 仍接收原来的全局坐标参数。

前端不逐个缩小 Linalg tile 来实现双 die。SDK 保留每 die 的 worker 调度，
FlagTree 适配层分配 PID 区间，运行时结合访问图、实际参数和 grid 准备共享
缓冲区、局部窗口或只读副本。
``eager.prepare_for_kernel`` 可将已注册不可变数据的首次准备提前；编译本身
不持有模型权重，也不发起 DDR 搬移。

可继续优化的是重复 mask/range 分析、已证明位置的 MM 描述符复用、较窄作用域
的引擎等待，以及减少保守 gather 和逆转置遗漏。每项优化都应保留地址保护、
精确整数和 alias 契约，再比较 SDK IR、实际传输及端到端延迟。
仅增加 ``HardwareConfig`` 不能完成新硬件支持：MM 描述符、索引约束、调度 ABI
和 torch-lpu 数据布局也必须匹配。

回归入口与 IR 观察
------------------

回归输入保留在测试树，文档不维护第二份可执行 IR。

.. list-table::
   :header-rows: 1
   :widths: 30 70

   * - 契约
     - 当前回归入口
   * - 规则 masked add
     - ``test/Inputs/add.ttir``、``test/python/cli/test_pipeline.py``
   * - 动态 mask 与不规则读取
     - ``test/lit/Conversion/dynamic-load-mask.mlir``、``masked-gather.mlir``
   * - 标量 mask 与 MM 顺序
     - ``test/lit/Conversion/scalar-masked-access.mlir``、``test/python/cli/test_scalar_memory.py``
   * - 数值、signedness 与比较选择
     - ``test/python/cli/test_arithmetic_semantics.py``、``test/lit/Conversion/comparison-semantics.mlir``
   * - 归约标签与外部声明
     - ``test/lit/Conversion/arg-index-validation.mlir``、``external-function.mlir``
   * - 归约后标量控制流与无符号指针取模
     - ``test/lit/Transform/legalize-triton-ops/reduce-loop-bounds.mlir``、``test/lit/Transform/legalize-triton-ops.mlir``
   * - 广播指针属性保留与布尔指针规范化
     - ``test/lit/Transform/rewrite-broadcast-pointers.mlir``、``test/lit/Transform/normalize-pointer-types/boolean-pointer.mlir``
   * - 算子快路径、逆转置融合与 SDK 输入保护
     - ``test/lit/Conversion/fast-path-lowering.mlir``、``test/lit/Transform/eliminate-transpose.mlir``、``prepare-sdk-input.mlir``、``prepare-sdk-input-invalid.mlir``、``half-matmul-padding.mlir``、``half-matmul-padding-cast.mlir``
   * - 实际 JIT 和 CLI 一致性
     - ``test/python/compiler/test_jit.py``、``test_cli_parity.py``

从 FlagTree 根目录执行，CLI 和 LLVM 工具应来自匹配的构建：

.. code-block:: bash

   build_dir=/absolute/path/to/flagtree-build
   llvm_dir=/absolute/path/to/llvm-install
   export PATH="$build_dir/bin:$llvm_dir/bin:$PATH"
   out_dir="$PWD/.evas-ir"
   mkdir -p "$out_dir"
   triton-opt third_party/evas/test/Inputs/add.ttir      --triton-to-evas --dump-pass-pipeline -o "$out_dir/add.mlir"
   triton-opt third_party/evas/test/Inputs/add.ttir      --triton-to-evas --mlir-print-ir-before-all --mlir-print-ir-after-all      --mlir-print-ir-tree-dir="$out_dir/passes" -o "$out_dir/add.mlir"
   python -m pytest -q third_party/evas/test/python/cli      third_party/evas/test/python/compiler
   lit -sv "$build_dir/third_party/evas/test"

JIT 各阶段与 SDK AutoBlockify 的 dump 开关见主 README。
``VerifyEvasPointerBoundary`` 只检查残余操作/指针，不是完整 SDK 子集验证器。
验收应分别记录前端、SDK 联编、设备数值、单双 die 一致性和性能结果；
skip、FLIR XFAIL、宿主执行或 ELF 生成都不能记作设备用例通过。
