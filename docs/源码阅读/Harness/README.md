# Harness 论文专题

这里的 **harness** 指模型外部的执行框架：它组织提示、工具、状态、验证与停止规则，决定一次任务怎样运行和验收。

这个专题逐篇阅读 `docs/可信harness/papers/` 中的 **67 篇英文论文原文**，每篇论文对应一篇独立中文笔记。按本地 `pdfinfo` 统计，原文合计 **1945 个 PDF 页面**（含附录）。内容覆盖 Agent harness 的工程结构、测量、验收器抗作弊、权限与安全、多模型评审、递归自我改进，以及 GPU/NPU 内核生成。

它与 ShapeForge 的 [可信 harness 工程计划](../../可信harness/README.md) 分开：这里保存论文内容和迁移思考，不把论文中的机制自动写成本项目已经具备的能力。

## 阅读约定

每篇笔记都记录原论文的 PDF 页数和 SHA-256，并用 PDF 页码、章节、表格或图号回指原文。阅读时请分开三层：

1. **论文内容**：作者提出的问题、方法和系统设计。
2. **作者证据**：实验设置、划分、基线、指标、数字、消融和作者承认的限制；这些不是 ShapeForge 的复现结果。
3. **对本工程的启发**：笔记作者给出的迁移建议或核对方向，不代表已经实施，也不构成付费搜索或 GPU 实验授权。

本次没有运行论文实验、模型评测或 GPU 内核。英文 PDF 是数值与措辞的权威版本；已有中译和旧导读只作辅助。

## 先按问题选一条阅读路径

| 你关心的问题 | 建议先读 |
| --- | --- |
| 怎样知道 harness 改动真的有效 | [AI Agents That Matter](02-2407.01502-AI-Agents-That-Matter.md) → [Harness-Bench](22-2605.27922-Harness-Bench.md) → [Beyond Prompts](39-2609.05736-Beyond-Prompts.md) |
| 怎样防止错误内核骗过验收器 | [Hacker-Fixer Loops](23-2606.08960-Hacker-Fixer-Loops.md) → [Robust-KBench](09-2509.14279-Robust-KBench.md) → [The Correctness Illusion](26-2606.20128-Correctness-Illusion.md) |
| 怎样限制工具权限和提示注入 | [AgentDojo](01-2406.13352-AgentDojo.md) → [AgentSpec](05-2503.18666-AgentSpec.md) → [Progent](06-2504.11703-Progent.md) → [HarnessAudit](20-2605.14271-HarnessAudit.md) |
| 怎样利用轨迹改进 harness | [Agentic Harness Engineering](18-2604.25850-Agentic-Harness-Engineering.md) → [Self-Harness](24-2606.09498-Self-Harness.md) → [Ecdysis](40-2609.11677-Ecdysis.md) |
| 怎样理解递归自我改进 | [RSI 综述](28-2607.07663-RSI-Survey.md) → [Darwin Gödel Machine](08-2505.22954-Darwin-Godel-Machine.md) → [RRSI](43-2609.24972-RRSI.md) |
| 怎样审计内核生成系统 | [CUDA Agent](13-2602.24286-CUDA-Agent.md) → [Dr. Kernel](12-2602.05885-Dr-Kernel.md) → [KernelBench-Verified](31-2607.16241-KernelBench-Verified.md) → [MKEvolve](32-2607.20501-MKEvolve.md) |
| 怎样学习内核系统的交付与演化 | [CAKE](36-2608.12629-CAKE-Compiler-Agent-CoDesign.md) → [CANNBot-CAKE](48-2610.31034-CANNBot-CAKE.md) → [ForgeKernel](49-ForgeKernel.md) |
| 2026-12 新增的可信验收与测量 | [KernelQuest](52-2611.38125-KernelQuest.md) → [Correct but Unsafe](53-2612.06798-Correct-but-Unsafe.md) → [Harness Sensitivity Audit](57-2612.06911-Harness-Sensitivity-Audit.md) → [Self-Improvement Memory](59-2611.18856-Self-Improvement-Memory.md) |
| 真实 NPU 工作负载与成本 | [AscendGYM](63-2611.17621-AscendGYM.md) |
| 迁移与低成本自我改进 | [TransHarness](64-2611.33757-TransHarness.md) → [Elite](65-2611.21056-Elite.md) |
| 形式化安全与数值验证 | [KernelArmor](66-2611.18754-KernelArmor.md) → [TensorLean](67-2612.05654-TensorLean.md) |

## 全部论文

文件名的两位数只是稳定编号，不是推荐度或论文质量排名。

### A. Harness 工程、自然语言策略与合同

| 论文 | 主要问题 |
| --- | --- |
| [Natural-Language Agent Harnesses](16-2603.25723-Natural-Language-Agent-Harnesses.md) | 能否用可执行自然语言文档表达并比较 harness 策略？ |
| [Agentic Harness Engineering](18-2604.25850-Agentic-Harness-Engineering.md) | 怎样让 harness 的组件、经验和编辑决策可观测、可归因？ |
| [From Prompts to Contracts](29-2607.08028-From-Prompts-to-Contracts.md) | 哪些行为应从提示词搬进代码、合同和校验器？ |
| [Harness Engineering: Anatomy](37-2609.00006-Harness-Engineering-Anatomy.md) | 生产级 coding harness 的源码中有哪些共同子系统与模式？ |

### B. Harness 测量、审计与成本

| 论文 | 主要问题 |
| --- | --- |
| [Holistic Agent Leaderboard](10-2510.11977-Holistic-Agent-Leaderboard.md) | 怎样同时检查模型、scaffold、成本与完整运行轨迹？ |
| [HarnessAudit](20-2605.14271-HarnessAudit.md) | 为什么最终答案正确仍不能证明执行过程安全？ |
| [Harness-Bench](22-2605.27922-Harness-Bench.md) | 怎样在共享环境与预算下比较配置级 harness？ |
| [Beyond Prompts](39-2609.05736-Beyond-Prompts.md) | 资源受限时怎样选择 harness，并保守估计收益？ |

### C. Agent 评测、多模型评审与裁决

| 论文 | 主要问题 |
| --- | --- |
| [AI Agents That Matter](02-2407.01502-AI-Agents-That-Matter.md) | 为什么只看准确率会误导 agent 评测？ |
| [RuVerBench](27-2606.29920-RuVerBench.md) | LLM 评委在长输出和 agentic 任务上有多可靠？ |
| [Judging with Many Minds](50-acl2025-Judging-with-Many-Minds.md) | 辩论和 meta-judge 会怎样放大或缓解评委偏差？ |
| [AgentAuditor](51-acl2026-AgentAuditor.md) | 为什么应在推理树的分歧点核验证据，而不是只数票？ |

### D. 权限、提示注入与运行时安全

| 论文 | 主要问题 |
| --- | --- |
| [AgentDojo](01-2406.13352-AgentDojo.md) | 怎样构造任务、攻击和防御组合来评估间接提示注入？ |
| [AgentSpec](05-2503.18666-AgentSpec.md) | 怎样用运行时规则约束 agent 行为？ |
| [Progent](06-2504.11703-Progent.md) | 怎样让权限收窄可以自动进行、扩大必须显式批准？ |
| [Toward Secure LLM Agents](25-2606.10749-Secure-LLM-Agents.md) | agent 的威胁面、信任边界、持久状态和防线应怎样分类？ |

### E. 验收器、作弊监控与正确性边界

| 论文 | 主要问题 |
| --- | --- |
| [Monitoring Reasoning Models for Misbehavior](04-2503.11926-CoT-Monitoring.md) | 推理过程监控能否发现作弊，惩罚坏想法又有什么副作用？ |
| [Robust-KBench](09-2509.14279-Robust-KBench.md) | 怎样加强内核正确性和性能验证，减少基准漏洞？ |
| [Hacker-Fixer Loops](23-2606.08960-Hacker-Fixer-Loops.md) | 怎样用攻击者、修复者和合法解题者共同加固验收器？ |
| [The Correctness Illusion](26-2606.20128-Correctness-Illusion.md) | 为什么规整输入和不足的差分覆盖会制造“正确”的错觉？ |

### F. 自我修改与开放式自我改进基础

| 论文 | 主要问题 |
| --- | --- |
| [Gödel Agent](03-2410.04444-Godel-Agent.md) | agent 能否超越固定流程，修改自己的逻辑与行为？ |
| [A Self-Improving Coding Agent](07-2504.15228-Self-Improving-Coding-Agent.md) | coding agent 能否通过直接修改自身代码提高基准表现？ |
| [Darwin Gödel Machine](08-2505.22954-Darwin-Godel-Machine.md) | 档案、开放式分支、沙箱和实证验证怎样支持持续自我改进？ |
| [Huxley-Gödel Machine](11-2510.21614-Huxley-Godel-Machine.md) | 为什么当前任务表现不一定代表继续自我改进的潜力？ |

### G. Harness 的递归改进、正则化与无 verifier 场景

| 论文 | 主要问题 |
| --- | --- |
| [Self-Harness](24-2606.09498-Self-Harness.md) | 怎样从失败挖掘、最小提议到验收形成自我改进循环？ |
| [Recursive Harness Self-Improvement](30-2607.15524-Recursive-Harness-Self-Improvement.md) | harness 修订历史与轨迹可以怎样反哺后续改进？ |
| [RRSI](43-2609.24972-RRSI.md) | 怎样减少 harness 搜索对训练任务的过拟合？ |
| [Harness²](46-2610.14224-Harness-Squared.md) | 没有 ground-truth verifier 的开放任务怎样引导递归编辑？ |

### H. 模块、插件、评审与多目标演化

| 论文 | 主要问题 |
| --- | --- |
| [Ouroboros](34-2608.08311-Ouroboros.md) | 经评审的自改提交怎样成为后续工作的运行时？ |
| [ModularRSI](41-2609.14857-ModularRSI.md) | 限制修改模块、保留对比轨迹和回滚能怎样约束演化？ |
| [PluginRSI](44-2609.32423-PluginRSI.md) | 可复用插件库和重组怎样影响 harness 搜索与迁移？ |
| [Harmony Harness](47-2610.15150-Harmony-Harness.md) | 多目标、组合式演化怎样处理功能、安全和环境特定适配？ |

### I. 失败归因、创建能力与跨域迁移

| 论文 | 主要问题 |
| --- | --- |
| [Recursive Self-Improvement in AI](28-2607.07663-RSI-Survey.md) | 如何区分有界自我改进与开放式 RSI，以及不同程度的自动循环？ |
| [One Recipe, Many Harnesses](35-2608.10178-One-Recipe-Many-Harnesses.md) | 同一演化配方跨语言和模型时到底学到了什么？ |
| [HarnessDev](38-2609.01437-HarnessDev.md) | 模型能不能创建并演化自己的 harness，而不只是使用它？ |
| [Ecdysis](40-2609.11677-Ecdysis.md) | 为什么孤立失败甚至重复失败都不必然说明 harness 有缺陷？ |

### J. 内核基准、去污染与容差

| 论文 | 主要问题 |
| --- | --- |
| [CUDA Agent](13-2602.24286-CUDA-Agent.md) | 内核生成中的权限隔离、框架回退和数据去污染怎样处理？ |
| [KernelBenchX](19-2605.04956-KernelBenchX.md) | 为什么“正确但更慢”、跨机基线和效率归一化必须单独报告？ |
| [KernelBench-Verified](31-2607.16241-KernelBench-Verified.md) | 怎样审计退化题、容差、显存和基准自身的有效性？ |
| [MKEvolve](32-2607.20501-MKEvolve.md) | 怎样用 bug 注入和可行性间隙校准内核容差？ |

### K. 内核诊断、回退识别与测量路径安全

| 论文 | 主要问题 |
| --- | --- |
| [Dr. Kernel](12-2602.05885-Dr-Kernel.md) | 怎样把作弊率和计时环境纳入内核 agent 的评估？ |
| [DRTriton](14-2603.21465-DRTriton.md) | 怎样识别“调用了正确库回退”以及选择效应对加速比的影响？ |
| [Xe-Forge](21-2605.26118-Xe-Forge.md) | 为什么测量路径必须留在优化者控制之外？ |
| [Compiler-Grounded Hierarchical Diagnosis](33-2607.23089-Compiler-Grounded-Diagnosis.md) | 轮合同、编译诊断和分层审计怎样指导经验积累？ |

### L. 经验、技能、指标与评审治理

| 论文 | 主要问题 |
| --- | --- |
| [AscendOptimizer](15-2603.23566-AscendOptimizer.md) | 一条经验被移除后导致实测回退，能否作为其价值证据？ |
| [SKILL0](17-2604.02268-SKILL0.md) | 技能怎样筛选、排序和分配预算，训练与推理边界在哪里？ |
| [SoL-Pi](42-2609.20519-SoL-Pi.md) | 怎样把指标冻结、双门、留出验收和证据保留结合起来？ |
| [Humanize: Judgement Engineering](45-2610.08900-Humanize-Judgement-Engineering.md) | 接收者路由、fresh review 和机械门的能力边界怎样设计？ |

### M. 编译器协同、NPU 交付与架构决策

| 论文 | 主要问题 |
| --- | --- |
| [CAKE: Compiler–Agent Co-Design](36-2608.12629-CAKE-Compiler-Agent-CoDesign.md) | 编译器、IR、诊断、verifier 和 agent 怎样共同演化？ |
| [CANNBot-CAKE](48-2610.31034-CANNBot-CAKE.md) | Ascend 上怎样组织多 DSL 路由、部署级交付和经验升格？ |
| [ForgeKernel](49-ForgeKernel.md) | 只看输入输出的参考实现、架构里程碑、测量认证与决策记忆怎样组成内核优化流程？ |

### N. 2026-12-08 新增：可信验收、测量、记忆、迁移与形式验证（16 篇）

| 论文 | 主要问题 |
| --- | --- |
| [KernelQuest / Red-Teaming the Reward](52-2611.38125-KernelQuest.md) | 怎样分别检查答案、速度来源、计时条件和奖励路径，并测量合法解误拒？ |
| [Correct but Unsafe](53-2612.06798-Correct-but-Unsafe.md) | 为什么通过数值测试的内核仍可能存在内存或线程安全问题？ |
| [KernelAudit](54-2611.15506-KernelAudit.md) | 怎样从语义、实现和测量三个合同维度独立审计验证器？ |
| [KernelMutate](55-2611.15441-KernelMutate.md) | 受控故障和替换义务测试能暴露哪些验证缺口？ |
| [Tolerance Threshold](56-2611.40607-Tolerance-Threshold.md) | 通过容差检查的内核进入真实模型后，会怎样改变输出与行为？ |
| [Harness Sensitivity Audit](57-2612.06911-Harness-Sensitivity-Audit.md) | 怎样一次只改一个设置，并把效果与未改基线的重跑噪声比较？ |
| [AHE-Beta](58-2611.24924-AHE-Beta.md) | 怎样把显式和隐式用户需求转成可验证、可评审的 harness 修改？ |
| [Self-Improvement Memory](59-2611.18856-Self-Improvement-Memory.md) | 为什么持续自我改进需要保存编辑理由、预测、实测结果和上下文？ |
| [CANN Bench 2](60-2612.04382-CANN-Bench-2.md) | 版本化题目、硬件锚定评分、隐藏评测和反作弊合同怎样共同演进？ |
| [Evaluating Permission Control](61-2612.08592-Permission-Control-Evaluation.md) | 怎样统一权限定义、测量有效性和 PermProbe 协议？ |
| [Auditable Authorization](62-2611.19237-Auditable-Authorization.md) | 怎样分别验证拒绝后的停止与批准后的完成，并定位第一处分歧？ |
| [AscendGYM](63-2611.17621-AscendGYM.md) | 怎样在真实 NPU 工作负载上分别评价模型与 harness，并联合观察加速和 token 成本？ |
| [TransHarness](64-2611.33757-TransHarness.md) | 怎样用成功/失败对比和选择性干预提高 harness 的跨任务迁移？ |
| [Elite](65-2611.21056-Elite.md) | 不在演化环里评候选任务时，怎样通过结构检查和机制整合改进 coding agent？ |
| [KernelArmor](66-2611.18754-KernelArmor.md) | 怎样用合同注解和 VerCors 检查 CUDA 内存与线程安全？ |
| [TensorLean](67-2612.05654-TensorLean.md) | 怎样对生产 GPU 内核的并发结构与浮点 PTX 给出形式化保证？ |

## 与现有资料的关系

- 原始 PDF 仍在 `docs/可信harness/papers/`，本专题不复制或改写原文。
- [原有 Harness 论文导读](../../可信harness/papers/导读.md) 是书目与历史调研索引；本专题的每篇笔记以重新阅读英文原文为基础。
- 两篇博客、只有摘要而没有全文的《Trustworthy LLM Harnesses》笔记不列入这 67 篇论文精读。
- 若要把某条启发转成工程改动，应回到对应代码、当前计划和独立验证，不以学习笔记代替证据。
