# 昇腾 CAKE2 源码学习导读

这套文档从真实源码解释 **CANNBot-CAKE / CAKE2** 的插件结构、算子生成、评测、演化、技能和调试机制。目标是让读者能沿着文件和行号回到代码，而不是只记住论文或二手架构图。

## 先分清几个对象

| 名字 | 本专题所指 | 不要混淆为 |
| --- | --- | --- |
| CAKE2 / CANNBot-CAKE | 昇腾原生算子生成、演化与交付路径；本机主体是 `plugins-community/collaborative-agent-kernel-evolution` | NVIDIA 的 CAKE（Compiler–Agent Co-Design）或 ShapeForge 自己的 Track |
| `cake` | 标准算子生成 Agent | `cake-evo` 的并行变体优化 |
| `cake-evo` | 多变体、多轮进化 Agent | 多种 DSL 平等竞速的 Track |
| `cake-partial` | 从后续生成与评测阶段执行的子 Agent | 独立的完整产品或另一条后端 |
| cannbot 仓群 | 应用入口、技能、知识、DSL、基准等相互协作的多个仓库 | 一个巨大的单一 CAKE2 程序 |

## 阅读顺序

| 文档 | 主要回答的问题 |
| --- | --- |
| [总体架构与安装分发](01-总体架构与安装分发.md) | 仓库和插件怎样组织、安装、软链、拉取依赖并进入 Agent？ |
| [算子生成主流程](02-算子生成主流程.md) | 算子描述怎样经过 reference、functional、DSL、lowering 和代码审查变成工程？ |
| [评测验证与证据](03-评测验证与证据.md) | 编译、安装、PyBind、正确性、性能和报告如何衔接？ |
| [Evo 演化与 Advisor](04-Evo演化与Advisor.md) | 多变体怎样并行、分层、选择灵感，Advisor 怎样介入？ |
| [技能知识与调试体系](05-技能知识与调试体系.md) | 假设库、审查、文档检索、远程开发、进度与复盘怎样把经验记录下来并用于后续排查？ |
| [实例追踪与工程边界](06-实例追踪与工程边界.md) | 一个具体算子在源码里怎样对应到各个文件？哪些是模板、生成物和真实验证？ |

只想建立整体认识，先读第 1、2、3 篇；准备研究演化，再读第 4 篇；需要排查错误或理解知识治理，读第 5 篇；希望按实例看代码，读第 6 篇。

## 固定源码快照

| 项目 | 值 |
| --- | --- |
| 本机源码 | `/Users/kuafu/CLionProjects/dsl_for_llm/cannbot` |
| 上游仓库 | `https://gitcode.com/cann/cannbot.git` |
| 提交 | `b699c3247241dbe0884f0ea95c619d0cc85d30f4` |
| 主插件 | `plugins-community/collaborative-agent-kernel-evolution` |

文中引用采用 `相对源码路径:行号`。行号只对上述提交负责；不同版本的文件需要重新核对。

## 证据与阅读边界

- **代码事实**：来自实际阅读的 Agent 配置、Python/Shell/JavaScript、JSON、测试和项目模板，并附源码位置。
- **结构性归纳**：为便于理解整理的调用图和数据流，不把多个真实组件合成一个虚构类或服务。
- **文档自述**：README、架构文档和技能说明只作为辅助；与当前代码不一致时会明确标出。
- **未执行结果**：本次没有运行 NPU、编译、模型生成、性能测试或付费搜索，不报告新的算子加速比。
- **ShapeForge 对照**：只用于帮助理解机制迁移，不把 CANN/AscendC、`TilingData`、`TilingKey`、msopgen 或 msprof 写成 ShapeForge 现有能力。
