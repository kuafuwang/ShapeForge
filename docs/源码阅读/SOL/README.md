# SOL 源码专题：SOLAR、SOL-ExecBench 与 KDA

这个专题回答三个不同的问题：

- **SOLAR 怎样“造尺子”**：从参考程序、workload shape、硬件与精度模型推导条件化的 `t_sol`；
- **SOL-ExecBench 怎样“量候选”**：加载并检查候选，测量 `t_k`，保存正确性与计时证据；
- **KDA 怎样“改候选”**：在任务合同中组织实现、验证、测量、留证和晋级。

它们可以按冻结身份组合，但当前公开仓库**不是一个三合一可执行程序**。本专题不表示 ShapeForge 已接入这套外部流水线，也不把论文、博客或排行榜中的数字写成本仓复现结果。

## 阅读顺序

| 顺序 | 文档 | 重点问题 |
| ---: | --- | --- |
| 1 | [SOL-ExecBench、KDA 与 SOLAR 如何组合](SOL-ExecBench-KDA-SOLAR组合机制.md) | 先建立角色图，分清 `t_sol`、`t_b`、`t_k` 与 SOL Score；这是包含论文和公开记录的组合总览 |
| 2 | [SOL-ExecBench 评测与计时](01-SOL-ExecBench评测与计时.md) | 当前公开 harness 真正怎样加载、检查、计时并写 trace；为什么本地 harness 不自动给出完整评分三元组 |
| 3 | [SOLAR 解析下界与当前主流程](02-SOLAR解析下界与当前主流程.md) | 当前 master 的 adapter、DSL、einsum（爱因斯坦求和表达）、analysis 和 perf prediction 怎样逐步产生解析下界 |
| 4 | [历史组合分支与 SOL Score](03-历史组合分支与SOL-Score.md) | 历史分支怎样把 SOLAR fused runtime 与外部 `t_k/t_b` 汇合，以及它为什么仍不是 KDA 的在线自动循环 |
| 5 | [KDA 优化合同与证据接口](04-KDA优化合同与证据接口.md) | KDA 的通用任务合同怎样容纳外部评测，不误解为已有 SOLAR adapter |

总览最长，适合建立全局图；需要核对实现时，不要只读总览，应进入相应源码分篇。

## 本机源码快照

| 项目 | 本机路径 | 固定提交 |
| --- | --- | --- |
| SOL-ExecBench | `/Users/kuafu/CLionProjects/SOL-ExecBench` | `a9fa0804c793d438e70850c33fe34426e66d53dd` |
| SOLAR 当前 master | `/Users/kuafu/CLionProjects/SOLAR` | `1a1bbecac3683541e1ca5081a825ffed2191ced8` |
| SOLAR 历史组合分支 | 同上，只读 `git show` | `71750b07952baccea499efd4e08bbd90d025e03f` |
| KDA / Kernel Design Agents | `/Users/kuafu/CLionProjects/kda` | `acdd79343c5e9d0c7cb96289f26fd3f1051ce785` |

各分篇页首说明引用基准。通常 `src/...:行号` 相对对应源码仓根目录；历史分支会额外标明提交，不能把历史文件当成当前 master 的内容。

## 三个时间与一个分数

| 量 | 谁产生 | 不能误认为 |
| --- | --- | --- |
| `t_sol` | SOLAR 在冻结的参考语义、原始 shape、硬件和建模假设下推导 | 某颗候选的实测时间 |
| `t_k` | SOL-ExecBench 或另一套明确评测器对候选的实际测量 | SOLAR 的解析结果 |
| `t_b` | benchmark release 指定的优化 scoring baseline | 原始 `reference_latency_ms` |
| SOL Score | 在身份匹配的 `t_sol/t_b/t_k` 汇合后计算 | 单纯 `t_sol/t_k`，或任意一次本地加速比 |

候选快于 `t_sol` 时先审计模型、身份、计时和作弊可能，不直接宣布突破物理极限。错误候选没有性能信用。

## 证据纪律

1. 当前源码、历史分支、论文/README、公开排行榜记录分别标注，不互相替代。
2. 技能或 Agent 的 Markdown 指令不是 Python 实现；会按指令执行和“已有自动程序”不是一回事。
3. 本文及分篇只做静态源码阅读，没有运行 GPU、模型生成、完整 Hugging Face 数据下载或付费流程。
4. 本地公开仓缺少的数据、私有排行榜服务和未公开编排实现，不从角色图反推出来。
5. B200 上的外部分数不能搬到 Apple M4 Max；ShapeForge 的 Metal 迁移还需要自己的硬件模型、计时边界与 fresh evidence。

## 与 ShapeForge 的关系

- [ShapeForge SOL 主链路升级计划](../../架构/SOL标尺与证据驱动搜索升级计划.md)：本仓自己的规划，不表示已实现外部组合。
- [KDA 源码专题](../KDA/README.md)：另一组 KDA/CuTe/TIRx/PTX 源码阅读，不与本专题的通用 KDA 合同重复。
- [昇腾 CAKE2 源码专题](../CAKE2/README.md)：昇腾原生算子生成路径，不是 SOLAR 或 SOL-ExecBench 的一部分。
- [Harness 论文专题](../Harness/README.md)：论文证据与 harness 方法论；论文结论仍不等于本仓实测。
