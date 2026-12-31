EVAS 方言契约
=============

本文说明 EVAS 前端方言的职责、可验证接口和 SDK 边界。
`lowering 设计 <lowering-analysis.rst>`_ 描述转换顺序；
`EVAS README <../README.rst>`_ 描述环境和用法。
源码及测试路径均相对 ``third_party/evas``。

方言分工
--------

``evas`` 保存无法直接用当前普通 TTIR 表达的前端语义，目前仅有
``evas.topk``。它采用 tensor 值语义，不表达 die 放置或实际数据搬移。
RoPE 由普通 Triton 算术表达，双 die 调度由后端自动完成，无需额外语言内建操作。

``kernel`` 是与 EvoFC 对接的命名操作集合，不是完整设备 IR。当前定义分两组：

* ``KernelOps.td`` 定义 take、ev_scatter、cast、argmax、argmin、topk、cumsum。
  这些 SDK 专用操作使用 destination-style 接口，不宣称通用 Linalg、tiling
  或完整 bufferization 能力；内存效果保持保守。
* ``KernelElementwiseOps.td`` 定义 macc、where、exp2、位运算、logical_or、mod、range、
  比较、gelu、truncdiv、bitcast、移位和部分三角/对数函数。
  这些逐元素操作提供实际 scalar region、indexing maps 和内存效果。

注册集合仅覆盖当前前端使用的语义。本地仅声明前端实际生成的 schema，不影响
SDK 在独立进程中注册的完整操作集，也不承诺解析所有外部 kernel IR。

源码职责与命名
--------------

.. list-table::
   :header-rows: 1
   :widths: 40 60

   * - 位置
     - 职责
   * - ``include/evas/Dialect/Evas/IR/EvasDialect.td``、``EvasOps.td``
     - EVAS 方言和 TopK schema
   * - ``lib/Dialect/Evas/IR/EvasDialect.cpp``、``EvasOps.cpp``
     - 注册、构造与 TopK 验证
   * - ``include/evas/Dialect/Kernel/IR/KernelDialect.td``、``KernelOps.td``、``KernelElementwiseOps.td``
     - kernel 操作分组与接口声明
   * - ``lib/Dialect/Kernel/IR/KernelOps.cpp``
     - SDK 专用操作的局部结构验证
   * - ``lib/Dialect/Kernel/IR/KernelElementwiseBuilders.cpp``、``KernelElementwiseOps.cpp``
     - 统一 region 构造、可执行 payload、broadcast、类型和效果契约
   * - ``lib/Conversion/TritonToEvas/RegisterEvasDialects.cpp``
     - JIT/CLI 共用的方言和接口注册
   * - ``lib/Conversion/TritonToEvas/TritonComputeToNamedOps.cpp``
     - 计算与前端 TopK 到 SDK 命名算子的转换及索引合法化

EVAS 转换代码使用 ``mlir::triton::evas``，SDK kernel 操作使用
``mlir::kernel``，避免把前端操作和 SDK 操作混成一个命名空间。
外部 ``kernel.*`` 名称、属性和 enum 数值属于 SDK 文本交接协议，调整它们
需要同步消费者；内部文件重命名不能作为改变协议的理由。

逐元素结构、region 与效果
-------------------------

逐元素操作先验证 operand segment、输入数量、恰好一个 DPS 输出及 ranked
类型，再交给 Linalg 接口检查结果绑定。这样无效 IR 会返回诊断，而不是在
读取不存在的 init 或维度时崩溃。

构造器生成实际 arith/math payload。泛化为 ``linalg.generic`` 后必须继续
执行原计算，不能仅 yield 输出 init。例如 XOR 的 region 必须包含
``arith.xori``，可通过 ``test/lit/Dialect/xor-generic.mlir`` 观察。

* 整数除法、取余和比较保留 signed/unsigned 解释。arith 内部使用 signless
  类型时，表示桥接只改变类型解释，不改变位模式。
* equal、not_equal、less、less_equal 的浮点 region 分别使用 OEQ、UNE、OLT、
  OLE。完整 TTIR 浮点谓词由 lowering 组合表达，不可将这些基本操作直接
  当作所有 ordered/unordered 比较的替代。
* where 将非零整数解释为 true；logical_or 输出 0/1。
* macc 的三个输入依次为 accumulator、lhs、rhs；payload 使用
  ``math.fma(lhs, rhs, accumulator)``，保持融合乘加的一次舍入语义。
* range 通过循环索引生成值，并声明 index semantics。
* bitcast 要求输入/输出 shape 和元素位宽完全一致，不能使用通用 broadcast
  或数值 cast 代替。
* sigmoid 的前端入口默认仅提供 f32 签名，可通过重载扩展到 f16、bf16。
  窄浮点输入在标量 region 中先提升为 f32，计算后再转回原类型。
* GELU 的 NONE、TANH、QUICK 分别表达 erf、tanh 和 sigmoid 公式；窄浮点
  先提升为 f32。SDK 近似实现的精度仍需单独验证。

broadcast 按右对齐维度生成 map，只有静态 size-1 输入维使用常量零，输出
使用 identity map。静态不匹配直接报错；动态维有运行时相等契约，不表示
任意动态 broadcast 已被自动检查或支持。

tensor 形式没有外部缓冲区读写效果；memref 输入声明读，输出声明写，region
使用输出初值时还声明读。递归效果继续覆盖嵌套操作。只有接口和 payload
都能兑现时才允许通用变换消费，不能笼统添加 Pure/可推测执行声明。

SDK 专用操作的验证边界
----------------------

.. list-table::
   :header-rows: 1
   :widths: 20 80

   * - 操作
     - 当前局部 verifier 的主要约束
   * - take
     - 合法 axis、rank-1 整数 indices、indices_dim=1、输出替换对应轴、数据 dtype 一致；索引 scratch 同 shape/dtype
   * - ev_scatter
     - update/output rank 与各轴匹配；mask 与 free_mm 配对，mask 为与 indices 同 shape 的 ui8；scratch 大小计算检查溢出
   * - cast
     - 数字元素类型，输入输出 shape 一致
   * - argmax / argmin
     - 非空、不重复的合法归约轴；静态正归约范围及乘积不溢出；足够宽的 unsigned 索引；允许 keepdims 或 dropdims
   * - topk
     - 合法 axis/k、values/indices shape、值 dtype，以及覆盖输入轴范围的 unsigned 索引
   * - cumsum
     - 合法 axis，输入输出 shape 和 dtype 一致

带 mask 的 scatter 需要至少 ``16 * index_count + 4`` 字节 free_mm。
该数量是当前 SDK primitive 的工作区协议。多列 masked update 在 lowering
中展平以满足当前模板限制，方言 verifier 接受一种结构不代表 SDK 有对应模板。

cast 的结构验证不选择语义舍入模式；TTIR float-to-integer lowering 必须显式
设置 RTZ，不能依赖 kernel.cast 的默认 RMM。类似地，signless MLIR 整数
类型本身不携带源 cast/比较的 signedness，转换必须在丢弃源 opcode 前保留它。

不规则 take 的源 view 可能仅用占位 shape 表示基址，其 shape 不是 allocation
容量。verifier 不证明动态索引安全；安全索引、全禁用保护和原始有效地址契约
由访存 lowering 维护。结果 where 不能撤销已经发生的越界读取。

TopK 的两层索引契约
-------------------

Python ``triton.language.extra.evas.topk``、原生 builder 与 ``evas.topk`` verifier
保持同一前端约束：静态输入、合法 axis、正的二次幂 k、正确结果 shape、相同
values dtype，以及 signless i32 索引。Python 入口会规范化负 axis。
索引必须覆盖输入轴的范围；相同值和 NaN 的排序及稳定性没有额外保证。

SDK TopK 的内部索引位宽等于 values 元素位宽，且为 unsigned。
``TritonComputeToNamedOps.cpp`` 中的 ``TopkToKernelConverter`` 先检查容量，
直接构造合法 kernel.topk，再 cast 回前端 i32。
例如 f16 values 的 ui16 索引可覆盖 65,536 个位置，不能覆盖 131,072 个位置。
后续扩大索引类型不能恢复更早被截断的位置，因此超范围必须在转换时失败。

当前没有宽轴分块 TopK/合并实现。多轴 argmax/min、keepdims 或非默认 dtype
能通过结构验证，也不代表相同 SDK 版本能够生成并正确执行全部组合。

数据位置与后续架构扩展
----------------------

方言和现有 Linalg/memref 已足以表达当前 SDK 交接，无需为了形式完整复制 SDK
的 tiling、bufferization 和硬件调度。双 die 的数据副本和就绪状态通过编译
访问元数据与运行时协议处理，不能只靠 tensor shape 或 memory_space 表达。

当前标量桥接依赖真实 MM 分配、显式 copy 和 EmitC fence/helper。
``memory_space=3`` 是 SDK 地址空间，不是 cache-control 标志；赋予该空间
不等于数据已经复制。``emitc.call_opaque`` 的保守效果保证顺序，但不能向
通用优化器精确表达各 TE/VE 资源和地址范围。

如果今后由 FlagTree 承担内存放置或异步流水，应先定义源/目的空间、访问资源、
完成依赖和等待作用域，再在 SDK 边界降低成 helper。仅新增 die_count 或地址
空间编号不足以表达两个 DDR 副本何时可读。若调度继续由 SDK 负责，应保持
前端语义与交接验证明确，并将 SDK 特定能力限制留在适配层。

验证入口与验收范围
------------------

``test/lit/Dialect`` 保存方言正反例，覆盖 axis、shape、rank、DPS arity、
broadcast、TopK 索引容量和 XOR 泛化。``test/python/cli/test_dialect_contracts.py``
补充参数化 verifier、payload 和内存效果测试；其中宿主执行将真实 region
泛化、bufferize、降低至 LLVM，再通过 cc 执行。

从 FlagTree 根目录运行，使用匹配的 EVAS CLI 和 LLVM 工具：

.. code-block:: bash

   build_dir=/absolute/path/to/flagtree-build
   llvm_dir=/absolute/path/to/llvm-install
   export PATH="$build_dir/bin:$llvm_dir/bin:$PATH"
   triton-opt third_party/evas/test/lit/Dialect/xor-generic.mlir      --triton-to-evas --linalg-generalize-named-ops
   python -m pytest -q third_party/evas/test/python/cli/test_dialect_contracts.py
   lit -sv "$build_dir/third_party/evas/test" --filter ':: Dialect/'

宿主 payload 测试缺少 mlir-opt、mlir-translate、llc 或 cc 时会跳过。
验证结论应区分本地方言结构、泛化后计算语义、SDK 联编以及设备正确性/性能。
解析、verifier、宿主执行或 ELF 生成成功，分别只证明其对应的阶段。
