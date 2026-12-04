中文版 | `English <README.rst>`_

FLIR 兼容性测试夹具
===================

本目录中的 9 个小型上游回归输入用于验证 FLIR 与 FlagTree ``triton-opt`` 的兼容性。
``provenance.json`` 记录了上游提交号、原始路径及 SHA-256 校验值；``LICENSE`` 保留其
原始开源许可证。它们是独立的测试夹具，不构成对该上游仓库的构建依赖。

lane-mask 用例使用 FLIR 命令接口且不传 ``enable-make-gather-scatter=false``，保留原始
输入与 FileCheck 断言。5 个已知限制标记为 XFAIL 并附有明确原因；若后续升级 FLIR 后
出现意外通过（XPASS），测试套件会报错以提醒复核标记。XFAIL 不代表后端支持该特性。

pointer-use 夹具刻意在无 EVAS 规范化的情况下直接运行原始 FLIR；
``Transform/normalize-pointer-types`` 中的 EVAS 回归测试则独立验证规范化在任意使用
顺序下均能正确保留字节与 BF16 加载，且完整字节缓冲流水线回归保持必须通过。
