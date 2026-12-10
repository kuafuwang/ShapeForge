# KDA 优化合同与证据接口

几个缩写先按职责理解：ABI 是候选与评测器之间关于调用方式和数据布局的约定；typed config 指程序直接解析的强类型配置；orchestration 指把多个步骤组织起来的编排逻辑；fresh 指独立复测；blocker 指阻止继续推进的障碍；reward hacking 指钻评测漏洞获取分数。

> 本文阅读的是 **Kernel Design Agents**，不是 Kimi Delta Attention 算子。
> KDA 源码固定为 `/Users/kuafu/CLionProjects/kda`，提交 `acdd79343c5e9d0c7cb96289f26fd3f1051ce785`；已先核对 HEAD。
> 除非特别注明，文中的 `路径:行号` 都相对于这棵 KDA 源码根目录；以 `SOL-ExecBench/` 开头的引用则相对于 `/Users/kuafu/CLionProjects/SOL-ExecBench`，例如 `SOL-ExecBench/README.md:48-55`。
> 本文只做静态源码阅读，没有联网，没有运行模型、GPU、付费搜索、SOL-ExecBench 或排行榜提交，也没有复现任何论文、博客或公开记录中的结果。
> “接入示例”和“建议增加的字段”均为基于公开接口的推导，不是 KDA 已有配置或已完成集成。

## 0. 先读什么，本文不重复什么

[组合机制总览](SOL-ExecBench-KDA-SOLAR组合机制.md)已经解释 SOLAR、SOL-ExecBench、KDA 的分工，以及 `t_sol`、`t_b`、`t_k` 和 SOL Score 怎样汇合。
本文把镜头收窄到一个问题：**KDA 的任务合同留出了哪些接口，外部评测器怎样进入优化循环，证据又能说到哪里。**

[KDA 源码学习导读](../KDA/README.md)和 [Agent 工作流与辅助工具](../KDA/02-Agent工作流与辅助工具.md)已经介绍主仓结构、计划草稿、知识检索、profile 和 Hugging Face 导出。
KDA² 的内核实现另见 [CuTe 前向](../KDA/03-CuTe前向实现.md)、[静态 PTX 前向](../KDA/04-静态PTX前向实现.md)、[TIRx 前向](../KDA/05-TIRx前向实现.md)、[TIRx 反向](../KDA/06-TIRx反向实现.md)及[评测、正确性与失败案例](../KDA/07-评测正确性与失败案例.md)，本文不重复这些细节。

特别注意：KDA² 专题使用另一棵 `/Users/kuafu/CLionProjects/kda-260927-kda` checkout、另一提交和另一套 FlashKDA/CUPTI（NVIDIA GPU 硬件活动追踪接口）评测。
那套 benchmark 的 ABI、误差、加速比和失败案例不能回填成本文 `main` 快照的 SOL-ExecBench 接口。

## 1. 通用任务合同是什么

KDA 的可复用部分是一条“探索—验证—测量—决策”循环，不是一个绑定某套 benchmark 的统一执行器。
仓库明确把通用流程与任务工作区分开：代码、测试、数据集、benchmark 脚本、私有规则和生成物属于任务工作区（`docs/agent-flow.md:5-9`）。
README 也说流程有意不依赖单一 benchmark harness 或硬件目标，下游任务可以自带 evaluator、数据集、profile 工具和领域资料（`README.md:64-75`）。

这里的“合同”首先是**写给人和 Agent 的 Markdown 约定**，不是一个由 KDA 主程序反序列化的 typed config。
完整字段列在 `docs/agent-flow.md:23-33`，可填写的起始模板在 `prompts/basic-flow.md:5-14`。
模板要求先读任务结构、现有实现和测试，确认基线与验证路径，再写计划（`prompts/basic-flow.md:18-22`）。

可以用下面这句话概括：

```text
KDA 合同 = 优化任务的边界 + 两条可执行证据入口 + 采纳规则
          算什么 / 能改什么     对不对 / 指标怎样     何时留下
```

它不是候选可以自行改口的建议书。
任务所有者先定义合同，Agent 在合同内提出和实现候选；外部 harness 再按合同判卷。

## 2. 八类合同字段各管什么

| 字段 | 在 KDA 循环里的职责 | 不应误解成什么 |
| --- | --- | --- |
| `Objective` | 说明面向用户的目标；模板另留可测的性能或质量目标（`prompts/basic-flow.md:8-10`） | 不天然等于“提高 SOL Score”，也不预设某种 kernel 算法 |
| `Inputs / outputs` | 固定任务数据、调用产物和实现应交付什么（`docs/agent-flow.md:27-29`） | 不只是 Python 函数形参；还包括 source、solution、报告等任务制品 |
| `Correctness requirements` | 写行为、容差和不变量；模板明确要求这些可验证条件（`prompts/basic-flow.md:9`） | 不是“能编译”或“Agent 自认为结果合理” |
| `Constraints` | 限定实现语言、依赖、API 和部署方式（`docs/agent-flow.md:30`；`prompts/basic-flow.md:11`） | 不是让候选放宽正确性、计时或安全边界 |
| `Validation command` | 给出证明正确性的准确命令（`prompts/basic-flow.md:12`） | 不是 build 命令的别名，除非任务合同本身把相关检查都包含进去 |
| `Evaluation command` | 在与 validation 不同时测量目标指标（`docs/agent-flow.md:31-33`） | 不保证输出官方分数，也不必然是另一套程序 |
| `Promotion criteria` | 事先定义候选被接受前必须满足什么（`prompts/basic-flow.md:14`） | 不是看到一次较低延迟后临时改变门槛 |
| 性能或质量目标 | 把 Objective 落到可测目标，供比较和晋级使用（`prompts/basic-flow.md:10`） | 不是理论下界，也不是公开排行榜名次 |

### 2.1 validation 与 evaluation：两种问题，不是两次编译

validation 回答“这份候选是否满足功能与约束”，evaluation 回答“合法候选的目标指标是多少”。
二者可以调用同一命令：例如一次外部 harness 运行同时输出正确性与延迟，调用者分别消费两类字段。
`Evaluation command, if different from validation` 中的 “if different” 正说明 KDA 没要求人为拆成两个程序（`docs/agent-flow.md:31-33`）。

计划草稿必须写出两条命令的准确形式，以及保留、修订或拒绝各需要什么证据（`prompts/basic-flow.md:30-39`）。
因此，接入新 benchmark 的核心工作不是让 Agent 背下它的内部实现，而是把命令、输入身份、输出位置和判读规则写清。

### 2.2 promotion：合同内的决定，不自动等于发布

KDA 的通用晋级规则是：候选满足任务合同，并有证据证明目标指标改善或保持；拒绝候选也必须记录原因（`docs/agent-flow.md:48-50`）。
这里的 promote 是任务所有者定义的“采纳”，不是自动上传、发布或进入官方排行榜。
具体任务完全可以增加 fresh 复测、噪声门、身份核对或人工审查；通用规则没有替它们规定统一数值阈值。

## 3. 从工作区到保留或拒绝：证据怎样流转

KDA 的最小循环依次是：定义合同、检查工作区、写 `docs/draft.md`、形成可执行计划、实现、验证、按需测量、记录并决定 keep/revise/reject，最后重复到晋级或 blocker 明确（`docs/agent-flow.md:11-21`）。
这是一段文档化流程，不应解读成仓库里存在同名状态机类。

```mermaid
flowchart TD
  A["冻结任务合同与基线"] --> B["检查独立任务工作区"]
  B --> C["draft.md：风险、方向、准确命令、所需证据"]
  C --> D["plan.md：可执行计划"]
  D --> E["一次实现一个候选"]
  E --> F["validation：正确性与约束"]
  F -->|失败| H["保存失败证据，修订或拒绝"]
  F -->|通过| G["evaluation：测量目标指标"]
  G --> I["绑定候选、父关系、原始测量和 profile"]
  H --> I
  I --> J{"keep / revise / reject"}
  J -->|revise| E
  J -->|keep，继续迭代| E
  J -->|reject| K["保留拒绝原因，不静默删除"]
  J -->|满足完整晋级条件| L["采纳候选；发布仍是另一层决定"]
```

实现纪律也很具体：一次一个候选，每个有意义的候选之后运行 validation，记录结果、父关系和证据，最终改动不得越出合同（`prompts/basic-flow.md:23-26`）。
README 同样要求小步实现、每次有意义修改后验证，并记录候选、评测、profile 和最终晋级决定（`README.md:66-73`）。

### 3.1 工作区为什么属于任务，而不是通用仓库

README 建议把 KDA 仓库当参考资料，在别处建立实现工作区（`README.md:79-95`）。
仓库规则也明确排除任务专属提示、数据、验证器、生成实现、benchmark 日志和候选制品，把生成物放到 `runs/`、`outputs/` 或 `profile/`（`CLAUDE.md:5-11`）。

这层分离带来两个接口好处：

1. 更换 evaluator 不必改写通用优化原则；
2. 任务的私有验收阈值、数据与候选证据不会混进通用流程仓。

但“分离”不是降低可追溯性。
README 要求后来者仍能知道尝试过什么、什么通过验证、为什么选中最终候选（`README.md:83-95`）。

### 3.2 每轮证据放在哪里

KDA 给出的最小布局很简单：`benchmark.csv` 保存表格测量，`candidates.jsonl` 保存候选名、父链接和状态，`profile/` 保存剖析输出，`runs/` 或 `outputs/` 保存生成物（`docs/agent-flow.md:35-46`）。
文件名不是协议核心；能重建“改了什么、测了什么、为什么晋级”才是核心（`docs/agent-flow.md:46`）。

对 SOL-ExecBench 接入，**建议额外**保存候选源码摘要、solution 文件摘要、definition/workload 身份、评测配置、原始 JSONL trace、命令退出状态和决策理由。
这些是为跨工具复盘推导出的字段，不是 `candidates.jsonl` 在 KDA 源码中已有的强制 schema。

还要分清三个决定：

- **keep**：保留为可继续研究的候选，不自动等于最终晋级；
- **revise**：沿父候选修改，重新走完整 validation/evaluation；
- **reject**：不接受它，但留下失败或落后原因，避免下轮重复同一路线。

## 4. 为什么 evaluation command 可以是 SOL-ExecBench

SOL-ExecBench 公开 CLI 已接收 problem directory 或 definition/workload 文件及 solution，并可写出 JSONL trace（`SOL-ExecBench/README.md:48-55`、`SOL-ExecBench/README.md:72-82`）。
这正好能落入 KDA 的两个外部命令入口：validation 读取状态和正确性，evaluation 读取合法候选的延迟。

KDA 侧只需要知道以下稳定边界：

```text
冻结的 definition + workload + solution + evaluator 配置
                    │
                    ▼
             evaluation command
                    │
                    ▼
状态 / correctness / latency / environment / 原始 trace
```

它不需要理解 SOLAR 的 Graph、Einsum（爱因斯坦求和表达）DSL、roofline（按硬件算力与内存带宽算出的理想耗时下限模型）或 bytes 推导。
若目标只是降低同一冻结 workload 上的实测延迟，SOLAR 根本不必进入每轮优化。
若外部还要计算 SOL Score，也应由独立 join/score 层组合身份匹配的 `t_k`、`t_b`、`t_sol`，再把结果作为合同指标；这不是让 KDA 改写或推导下界。

所以，合理的依赖方向是：

```text
KDA ──调用──> SOL-ExecBench ──产生──> 候选评测证据
KDA ──无需调用──> SOLAR
外部评分层（如需）──组合──> 同合同的时间与理论下界
```

理论下界、优化 scoring baseline 和 reference latency 的差别见[组合机制总览](SOL-ExecBench-KDA-SOLAR组合机制.md)，这里不重复评分公式。
最重要的一点是：**把 SOL-ExecBench 当评测命令，不等于把 SOLAR 变成 KDA 的在线奖励器。**

## 5. 这个公开快照没有提供什么

截至固定提交，对主仓跟踪文件和第一方 `README.md`、`CLAUDE.md`、`docs/`、`prompts/`、`scripts/`、`tests/` 的只读检索，没有找到 `SOL-ExecBench`、`sol_execbench`、`solexecbench`、`SOLAR` 或 `sol_score` 的专用引用。
`git ls-tree` 显示第一方可执行 Python 主线只有 Hugging Face 导出器及对应测试，而不是 benchmark runner。

因此，不能把下列能力说成公开 KDA 已有实现：

- SOL-ExecBench definition/workload/solution 的专用 adapter 或 solution 生成器；
- 自动调用 `sol-execbench`、收集 stdout、解析 trace 的 runner；
- 按 problem、workload UUID、solution 和 evaluator 版本连接本地 trace 与 SOLAR 结果的 join 工具；
- 对 `sol_score()` 的调用，或 KDA 自己实现的等价评分；
- 官方排行榜提交、回读名次、把官方分数回灌 Agent 的编排；
- KDA 每轮直接调用 SOLAR 重新计算 bound 的路径。

主仓确实有 `scripts/export_huggingface.py`，但函数 docstring 明说“打包选定候选；任务验证和上传是分开的”（`scripts/export_huggingface.py:222-229`）。
CLI 参数也只围绕源目录、入口、导出配置和输出目录（`scripts/export_huggingface.py:295-321`），不能拿它冒充评测适配器。
两个技能是固定版本的第三方子模块（`README.md:46-55`），其资料检索或 profile 能力也不能证明上述专用集成存在。

这些否定只约束**这份公开源码快照随附了什么**。
公开使用记录或私有 orchestration 是否另做了连接，需要各自证据；不能由私有结果反推主仓已有代码。

## 6. 本地 harness 与官方排行榜是两类不同来源的证据

本地运行可以产生真实、可检查的候选证据，但它不是官方排行榜凭证。
SOL-ExecBench 文档说明官方评测使用锁定 SM 时钟的 B200，并报告了运行间差异（`SOL-ExecBench/README.md:98`）；这说明连环境都属于结果语义的一部分。

| 问题 | 本地 harness 证据 | 官方排行榜证据 |
| --- | --- | --- |
| 谁执行 | 用户准备的本地容器、GPU 与公开代码 | 官方提交流程及其受控 evaluator |
| 能证明 | 该候选在这份本地配置下的状态、正确性和测量 | 官方流程接受并公布的结果 |
| 不能单独证明 | 官方名次、官方 SOL Score 或不同硬件上的表现 | 本地另一提交、另一配置也能得到同值 |
| 回灌优化时 | 可作为合同约定的本地指标 | 应按官方返回的独立身份保存，不能伪装成独立本地 trace |

至少不要混用下面三种做法：

1. 用本地 `latency_ms` 配上另一版本、另一硬件的 `t_b/t_sol`，然后称为官方分；
2. 用 `reference_latency_ms / latency_ms` 代替排行榜 SOL Score；
3. 把公开排行榜条目当作本次源码复现或本地候选已经晋级的证据。

**推导建议：**本地 A/B 比较至少冻结 evaluator 与数据版本、problem、workload UUID、solution/source 摘要、硬件和计时配置。
跨版本结果可以并列展示，但不能静默拼接成一个分数。
需要官方结果时，应另走官方提交流程并保存其返回证据，而不是给本地 JSONL 添加一个 `official=true` 字段。

## 7. 给 KDA 接 SOL-ExecBench 的最小合同示例

> **以下全部是推导建议。**它展示怎样填写 KDA 的通用合同，不是 KDA 仓库已有 YAML/JSON，也不是本次实际执行过的命令。
> CLI 形式取自 SOL-ExecBench 公开 README；路径变量、冻结配置、证据命名和晋级门槛需要任务所有者实现。

```text
Task name:
  local-solexec/<problem>@<frozen-release>

Objective:
  在冻结 problem、全部指定 workload 和本地评测配置下，
  降低正确候选的 latency_ms；这是本地优化，不声称官方上榜。

Inputs / outputs:
  输入：只读 definition.json、workload.jsonl、bench.json，
        已选基线候选，以及允许修改的候选源码。
  输出：候选源码、引用这些源码的 solution.json，
        runs/<candidate-id>/{check,recheck}.jsonl、候选记录和决策理由。

Correctness requirements:
  每个要求的 workload 都为 PASSED；
  编译、shape、dtype、数值、超时和 reward-hacking 检查均按原题合同；
  失败候选不消费 latency，也不获得性能信用。

Constraints:
  只使用 solution schema 与题目允许的语言、依赖和 API；
  不修改 definition、workload、reference、评测配置或原始证据；
  不提交排行榜，不把本地 speedup_factor 称为 SOL Score。

Validation command:
  sol-execbench "$PROBLEM_DIR" --solution "$SOLUTION_JSON" \
    --config configs/bench.json -o "runs/$CANDIDATE_ID/check.jsonl"

Evaluation command:
  sol-execbench "$PROBLEM_DIR" --solution "$SOLUTION_JSON" \
    --config configs/bench.json -o "runs/$CANDIDATE_ID/recheck.jsonl"

Promotion criteria:
  check 与 recheck 绑定同一候选源码及 solution 摘要；
  两次全部指定 workload 均 PASSED，身份和配置未漂移；
  recheck 延迟相对冻结基线达到预先声明的本地改善/噪声门；
  不满足则 revise 或 reject 并记录原因；
  此处的 promote 仅表示本地采纳，不表示官方发布。
```

示例让 validation 和独立 recheck 分别运行，是为了避免把同一次观察同时当作发现与复核证据。
同一 CLI 本身仍会执行完整评测；validation 消费正确性，evaluation 消费合法候选的性能。
这里的 recheck 只是同一冻结合同下的独立复测，不自动等于 ShapeForge 使用新输入种子的 fresh confirmation。
若任务决定复用一次运行，就应把 evaluation 明写为“与 validation 相同”，不能虚构一次独立复测。

这个最小例还没有计算 SOL Score，因而不需要 SOLAR。
若之后要加离线分数，必须在 harness 外新增有身份的 `t_b/t_sol` 数据和 join/score 工具，并扩大合同与证据记录；那将是新集成工作，不是补一个命令参数就自然获得的能力。

## 8. 与 ShapeForge 的接口映射

以下是**概念映射**，不是说 ShapeForge 已集成 KDA 或 SOL-ExecBench。
ShapeForge 当前生产后端是 Apple GPU / Metal；清微 NPU 仍是离线模拟，不能接入这条 CUDA/B200 证据链后就声称跨硬件等价。

| KDA 通用概念 | ShapeForge 中较接近的接口 | 映射时必须保留的区别 |
| --- | --- | --- |
| Objective / inputs / outputs / correctness | OpSpec v2 的任务语义、张量、shape、reference 和容差；见[协议参考](../../架构/v2协议参考.md) | 搜索目标、baseline 与发布口径还有各自配置，不能全塞进一个 Objective 字符串 |
| Constraints | Track、候选提交格式、ABI、安全与部署约束 | 候选仍拥有算法、融合、Tiling、Host Tiling 和 ExecutionGeometry，不能借“合同”恢复中央 per-task 算法注册表 |
| Validation command | harness 的编译、ABI、安全与 correctness 阶段 | harness 拥有验收权，不能由 Agent 自己声明通过 |
| Evaluation command | 与登记 baseline 使用规定边界的 timed evaluation | 计时包含项、输入用途和 fallback 处理按 ShapeForge 规则，不套用 SOL trace 字段 |
| 独立任务工作区 | 任务包、候选交付和运行制品各有明确边界 | 不应照搬“到别处工作”而移动 ShapeForge 标准任务目录；借鉴的是职责分离 |
| `benchmark.csv` / `candidates.jsonl` | schema-4 EvalReport、候选关系和运行记录 | 简单表格不足以替代 candidate/artifact/evaluation 身份及原始证据 |
| keep / revise / reject | 搜索中的候选保留、继续修改和拒绝 | 拒绝历史要可复盘，但保留不等于确认，更不等于发布 |
| promotion | 搜索替换、fresh confirmation 和唯一发布谓词；见[搜索与发布](../../架构/搜索.md) | search best 不能直接发布，也不能用通用“指标保持”覆盖更严格的现行门槛 |
| 外部 evaluator 可替换思想 | harness 与候选生成分离 | ShapeForge 不能把官方 B200 时间直接当 Metal 时间，也不能把 SOLAR B200 bound 当 Apple GPU bound |

对 ShapeForge 最值得借鉴的是“**命令是接口，原始证据是接口，候选身份也是接口**”。
候选生成器不必理解每个 evaluator 的内部算法，但必须交付可定位的候选；harness 不必接受候选自报结论，而必须保存可重建的验证与计时结果。

不应照搬的部分同样明确：

- 不把 KDA 的轻量文本合同当成 ShapeForge 已有的强身份、形状组合和证据模型；
- 不把一次较好 latency 当成 ShapeForge 可发布 speedup；
- 不让候选修改 reference、baseline、评测配置或理论下界来“改善指标”；
- 不把 KDA² 的 CuTe/TIRx/PTX 路线或 FlashKDA 数字移植成 Metal 结论；
- 不把本地 SOL-ExecBench、SOLAR 推导值和官方排行榜混成一个无版本的分数。

若只保留一条原则，就是：**KDA 提供优化循环的插槽，SOL-ExecBench 可以提供一种评测证据，ShapeForge 则必须继续由自己的任务合同、硬件边界、身份链和确认/发布门决定证据能支持什么结论。**
