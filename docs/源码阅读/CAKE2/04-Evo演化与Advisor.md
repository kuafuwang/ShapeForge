# CAKE2 Evo 演化与 Advisor：并行候选、轮间诊断与证据边界

> 阅读基线：`/Users/kuafu/CLionProjects/dsl_for_llm/cannbot`，提交 `b699c3247241dbe0884f0ea95c619d0cc85d30f4`。
>
> 路径约定：下文引用均相对于 `plugins-community/collaborative-agent-kernel-evolution/`。例如 `agents/cake-evo.md:63-71` 指该插件目录下的文件，而不是 ShapeForge 自身文件。
>
> 本文只做静态源码与 agent 指令阅读。**未运行 NPU/GPU，未联网，未执行付费流程；源码和旧文档中的耗时、speedup、提升百分比、规则得分均未复现，不能当作实测结果。**

## 0. 先理清几层分工

CAKE2 的“演化”与“Advisor”不是同一种软件实体：

- **Evo 主要是 agent 提示词编排**。`agents/cake-evo.md` 告诉主 agent 如何准备共享文件、创建 worktree、并行调用 `cake-partial`、读取结果、选择灵感、咨询 Advisor 和收尾。它没有对应的 Python `EvoOrchestrator` 实现。
- **`cake-partial` 是每个变体的工作指令**。它从 DSL baseline 开始，依次做 lowering、代码审查和评估，并在自己的 worktree 分支上提交阶段成果（`agents/cake-partial.md:53-116`）。
- **Advisor 才有真实的 Python 状态机**。入口是 `WorkflowEngine`，阶段为 `INIT → TAG → SCORE → ROUTE → SUGGEST → APPLY → BUILD → EVALUATE → COMPARE → UPDATE → DONE`，另有 `ERROR`（`skills/code-performance-advisor/scripts/analysis_engine/workflow.py:49-62,357-365,504-520`）。其中 TAG、SUGGEST 等阶段会暂停，等待 agent 调子技能，并不是一条命令内的全自动 LLM 流程。
- **AIC 是 Evo 对 Advisor 的“只咨询、不应用”用法**。设计上每轮取 top-1，运行到产生建议，再把建议作为下一轮 prompt 的非强制提示；它不让 Advisor 在 Evo 主循环里直接 APPLY/BUILD（`agents/cake-evo.md:386-542`）。
- **PMR 是进化后的 agent 复盘规程**，目标是把有依据的模式整理为规则文档、标签和索引；它不是一个已经封装好的自动因果分析器（`agents/cake-evo.md:585-684`）。

下文几个阅读词先说明白：**worktree** 是同一 Git 仓库签出的独立工作目录，可各自承载一个分支；**top-1** 是本轮精度通过且 speedup 最高的候选；**fresh** 强调对固定下来的最终实现另做独立确认，不是把本轮选择阶段的测量再读一遍。

一句话概括：**Evo 负责探索候选，Advisor 负责给 top-1 提供诊断线索，评测文件负责本轮选择；三者都没有单独构成“fresh 发布证明”。**

## 1. Mermaid 演化总图

下图描述的是 **agent 指令所定义的编排意图**，不是 Python 类调用图；其中 AIC 的实际接口缺口见第 5.6 节。

```mermaid
flowchart TD
    A[用户输入] --> B{启动模式}
    B -->|描述模式| C[op_desc 到 reference 到 functional 到 ascend-call]
    B -->|基线内核模式| D[读取并评估基线<br/>严格保留接口]
    C --> E[shared 与 main shared commit]
    D --> E
    E --> F[初始化 advisor_state 与 skill trace]

    F --> G[为每个 round_r/parallel_p<br/>从 main 创建独立 worktree<br/>并复制 shared]
    G --> H0[cake-partial p0<br/>DSL 到 lowering 到 review 到 evaluation]
    G --> H1[cake-partial p1<br/>选择不同策略组合]
    G --> HN[cake-partial pN<br/>独立分支与阶段提交]
    H0 --> I[读取各变体 evaluation_results.json]
    H1 --> I
    HN --> I
    I --> J[仅精度通过者参与排序<br/>好 30% / 中 40% / 差 30%]
    J --> K{本轮有精度通过实现}
    K -->|是| L[AIC 刷新 top-1 代码与 profiling<br/>Advisor 诊断并生成建议]
    K -->|否| M[常规灵感或终止判断]
    L -->|成功| N[Advisor 建议加好中差代码片段]
    L -->|跳过或失败| M
    N --> O[组装下一轮 inspirations<br/>建议非强制并保持多样性]
    M --> P{达到目标或无成功实现<br/>或达到最大轮数}
    O --> P
    P -->|继续| G
    P -->|停止| Q[记录 final_best_path 与 speedup<br/>按版本管理指令合并最优分支]
    Q --> R{PMR 三个触发条件均满足}
    R -->|是| S[复盘代码 建议 profiling<br/>rule_update 校验并更新索引]
    R -->|否| T[记录 skipped 原因]
    S --> U[输出演化最优与轮次报告]
    T --> U
    U --> V[仍需独立 fresh 复核<br/>才能用于更高等级发布结论]
```

## 2. 两种启动模式与共享产物

### 2.1 描述模式：先生成一次公共前置文件

描述模式从自然语言、shape 和 dtype 等信息开始，由主 agent 自己依次执行：

1. `op-desc-generation`；
2. `reference-generation`；
3. `functional-conversion`；
4. `ascend-call-generation`。

产物写入 `output/{op_name}_evo_{timestamp}/shared/`，之后所有变体复用，不让每个子 agent 重做这些步骤（`agents/cake-evo.md:172-183,241-246`）。公共文件包括：

- `{op_name}_op_desc.json`；
- `{op_name}_reference.py`；
- `{op_name}_functional.py`；
- `{op_name}_custom.py` 与 `{op_name}.cpp`；
- `{op_name}Custom/` 工程。

子 agent 收到的是这些文件的**副本**。提示词列出 wrapper 和 PyBind（把 C++ 算子调用桥暴露给 Python 的绑定层）不重新生成，但同段又把 `Custom/` 工程也列入“不要修改”；另一方面，lowering 必须逐 pass 覆盖副本中的 Host/Device 文件（`agents/cake-evo.md:324-356`，`skills/dsl-lowering/SKILL.md:64-76,533-535`）。因此实际只能将“不要修改”理解为“不要重建公共 wrapper 和桥接接口，在副本内修改 Custom 工程”，这是上游指令自身的字面冲突，不能把三者全部当成只读。

主 agent 的默认值是目标 `2.0x`、最多 2 轮、每轮 3 个并行变体（`agents/cake-evo.md:61-71`）。

还有一处 shared commit 的路径缺口：Git skill 要求在 `EVO_DIR` 根执行 `git add "{op_name}Custom/" ...`，没有给 `shared/` 前缀（`skills/git-version-management/SKILL.md:183-193`）。按当前 `shared/` 布局，这个 pathspec 可能无匹配。因此 **shared commit 是指令要求，但当前路径规则存在缺口**，应按实际布局适配为 `shared/{op_name}Custom/` 等路径，不能预先假定提交成功。`skills/cake-evo/SKILL.md:63-71` 的目标默认值却写成 `3x`，所以实际使用应以显式用户配置为先，不应把两个入口的默认值混为一谈。

### 2.2 基线内核模式：先建立参照，再进化

基线模式接收已有 AscendC 工程，主 agent 读取 kernel、host 以及已有的描述/reference/functional 文件，然后：

1. 推导或复用算子描述，严格保持输入、输出、参数数量、类型和维度；
2. 先评估基线，设计产物为 `baseline_evaluation.json`；
3. 将基线工程复制进 `shared/`，只补齐缺失文件；
4. 第一轮把基线代码摘要和性能作为灵感来源。

对应指令见 `agents/cake-evo.md:186-238`。基线模式的接口保留约束在 `skills/cake-evo/SKILL.md:55-60` 也写得很明确：优化计算、分块、内存布局和双缓冲等实现，不能借优化之名改算子签名。

注意一个证据细节：描述模式没有单独的原内核基线评估。若首轮后 `baseline_speedup == 0.0`，主 agent 会把**首轮精度通过实现中的最高 speedup**填进这个字段（`agents/cake-evo.md:368-375`）。因此后续展示的 `baseline_speedup → final_best_speedup` 在描述模式下通常是“首轮最好到全局最好”，不能解读为“原始基线内核到最终内核”的同一份对照实验。

## 3. shared、round、parallel 与 worktree 的真实布局

### 3.1 主 agent 当前指令：每个 parallel 是独立 worktree

`EVO_DIR` 自身被初始化为一个 Git 仓库，main 保存 shared 阶段提交。每个 `round_{r}/parallel_{p}` 通过以下方式创建：

```bash
REPO_ROOT=$(realpath output/{op_name}_evo_{timestamp})
git -C ${REPO_ROOT} worktree add ${REPO_ROOT}/round_{r}/parallel_{p} \
    -b evo/{op_name}/r{r}-p{p} main
cp -r ${REPO_ROOT}/shared/* ${REPO_ROOT}/round_{r}/parallel_{p}/
```

见 `agents/cake-evo.md:283-300` 和更完整的 `skills/git-version-management/SKILL.md:181-212`。关键点不是“多了几条 Git 命令”，而是：

- 每个 parallel 有独立分支和独立工作目录；
- worktree 内的 `.git` 是指向 Git 元数据的文件，不是普通子仓库目录；
- main 的 `.gitignore` 排除 `round_*/`，避免把嵌套 worktree 当普通文件提交；
- 子 agent 必须在自己的 worktree 根做根目录校验、按阶段选择文件提交，禁止在外层 `EVO_DIR` 用 `git add -A` 代提交（`skills/git-version-management/SKILL.md:214-228`）；
- stage 9 的指令还把 commit hash 写回 `evaluation_results.json`，再做一次 hash 绑定提交（`skills/git-version-management/SKILL.md:142-166`）。这提供的是代码与结果文件的追溯线索，不等于独立重测。

远程 CANN 场景也先在本地创建 worktree；同步时通过 `npu.py -w <worktree_path>` 指定变体，远程侧按 `{repo}.worktrees/{worktree_name}/` 隔离，commit 仍在本地做（`skills/git-version-management/SKILL.md:256-274`）。这只是指令中的路径约定，本次未做远程验证。

主 agent 在终止后写 `final_best_path/final_best_speedup` 并要求合并最优变体（`agents/cake-evo.md:565-581`）；Git skill 的模块 3.4 则写成“每轮结束合并最优变体”（`skills/git-version-management/SKILL.md:230-243`）。两者时机不完全一致，审计时应看实际分支和 merge 记录，不能只凭文档假定某轮已经合并。无论采用哪种时机，保留所有 worktree/branch 是为了追溯和采样，不是性能证据本身。

### 3.2 一套便于核对的目录树

```text
output/{op_name}_evo_{timestamp}/          # Evo 主 Git 仓库
├── shared/                               # 只生成一次的公共前置文件
│   ├── {op_name}_op_desc.json
│   ├── {op_name}_reference.py
│   ├── {op_name}_functional.py
│   ├── {op_name}_custom.py
│   ├── {op_name}.cpp
│   └── {op_name}Custom/
├── baseline_evaluation.json              # 仅基线模式的设计产物
├── advisor_state.json                    # Evo 侧 AIC/PMR 状态
├── skill_trace.json
├── skill_trace_aggregate.json
├── round_1/
│   ├── parallel_0/                       # 独立 worktree + evo/.../r1-p0 分支
│   │   ├── {op_name}_dsl.py
│   │   ├── {op_name}Custom/              # kernel 在变体副本内演化
│   │   ├── profiling/
│   │   ├── evaluation_results.json
│   │   └── skill_trace.json
│   ├── parallel_1/
│   └── round_1_results.json
├── round_2/
└── evolution_log.txt

output/{op_name}_adv_ws/                  # Evo 给 Advisor 准备的原始 top-1 输入
├── {op_name}Custom/
└── profiling/op_summary_*.csv

skills/code-performance-advisor/workspace/
├── inputs/{op_name}_adv_ws/
│   ├── code/op_host/ + code/op_kernel/    # init_workspace.py 归一化后的输入
│   └── profiling/op_summary.csv
├── cache/tags/
└── sessions/{SESSION_ID}/
    ├── baseline_snapshot/                 # 创建 session 时的代码和 profiling 快照
    ├── working_code/
    ├── suggestions/
    ├── iterations/
    ├── reports/
    ├── scored_results.json
    ├── workflow_state.json
    └── session.json
```

Evo 目录和 Advisor session 目录可在 `agents/cake-evo.md:845-878` 对照；Advisor 输入归一化结构见 `skills/code-performance-advisor/scripts/analysis_engine/init_workspace.py:20-28`。这三套位置——Evo 变体、`output/*_adv_ws` 原始输入、Advisor `workspace/`——不能互相替代。

### 3.3 同名 skill 仍是简化流程，不能据此删除 worktree 语义

`skills/cake-evo/SKILL.md:174-183` 仍使用 `mkdir + cp` 创建 parallel 目录，没有主 agent 中的 worktree、AIC、PMR 细节；它还在灵感示例中只明确列好层和中层（`skills/cake-evo/SKILL.md:278-292`）。主 agent 则要求 worktree，并从好、中、差三层取样（`agents/cake-evo.md:530-542`）。

所以本文将 `agents/cake-evo.md` 作为当前 Evo 编排主指令，将同名 SKILL 当作较简化的另一入口和交叉检查材料；不会把两者的差异静默拼成一套“更强的实现”。

## 4. 并行 `cake-partial`、分层、灵感与 meta prompt

### 4.1 一轮里真正并行的是什么

主 agent 对每个 p 启动一个 `cake-partial`，要求所有 Task 调用在**同一条消息**中发出、`run_in_background=true`，随后用 TaskOutput 收集；单个子任务等待上限为 20 分钟，超时则停止该子任务并继续其他候选（`agents/cake-evo.md:301-310,357-366`）。

每个子 agent 的变体内流程为：

1. `dsl-baseline-generation`；
2. `dsl-lowering`，写 AscendC 前选择策略并应用到 tiling/init/process 等 pass；
3. `cake-code-review`；
4. `ascendc-evaluation`。

共享文件缺失时立即停止；阶段提交在各自 worktree 内完成。一般失败步骤写“最多重试 3 次”，精度不匹配另有更具体的“最多两次修复”限制，且只能改自己的 output 目录（`agents/cake-partial.md:24-51,103-116,140-149`）。

这里并行的是**完整候选生成与评估**，不是把一个 kernel 的 pass 拆成多机流水线。主 agent 也不重新生成每个变体的 reference 或 wrapper。

### 4.2 好、中、差分层：是提示词规则，不是可调用算法库

主规则只允许精度通过的实现参与 speedup 排序，再按前 30%、中间 40%、后 30% 分层；top-1 是其中精度通过且 speedup 最高者（`agents/cake-evo.md:377-384`）。同名 skill 进一步要求：即使子 agent 返回文本被截断，也要直接读 `evaluation_results.json`，不能把自然语言自述当权威结果（`skills/cake-evo/SKILL.md:242-250`）。

`agents/cake-evo.md:774-789` 给了一段 `classify_implementations()` 的 **Markdown 伪代码**，它只筛 `speedup > 0`，与正文“必须精度通过”并不完全相同；而且 `max(1, int(...))` 在候选很少时可能令差层为空。例如两个有效候选时，好层和中层各占一个，差层没有对象可抽。固定提交的 `skills/cake-evo/scripts/` 中没有对应 Python 编排实现，因此应遵守正文的安全约束，并把分层理解为 agent 决策指导，而不是带稳定边界、随机种子和 tie-break 的算法库。

### 4.3 灵感采样如何利用差层

按主 agent 指令：

- 描述模式第一轮不送上轮灵感；基线模式第一轮送基线代码摘要与性能；
- 第二轮起，好层取 top-1，中层和差层各选一个代码片段；
- AIC 成功时，好层代码前再放 `advisor_elite_text`；
- 建议明确是非强制的，各变体不应全部采取同一策略。

见 `agents/cake-evo.md:310-318,530-542`。好层负责利用已有优势，中层提供替代路径，差层保留非常规探索；但源码没有规定随机采样分布或“差层一定更可能产生突破”的统计结论，不能过度解释成经过验证的遗传算法。

### 4.4 meta prompt 是静态策略库，不是上轮结果本身

写 AscendC 前，各子 agent 要读取 `strategy_index.md`，按算子类型和 shape 选择相关策略，再读取对应 `strategies/*.md`，应用到 `tiling_pass`、`init_pass`、`process_pass`、`process_nonaligned_pass`；不同子 agent 应选择不同组合（`agents/cake-evo.md:792-801`）。

固定提交的索引实际有 **26 个策略**：D1–D5、P1–P13、A1–A8，主表见 `skills/cake-evo/references/meta_prompts/strategy_index.md:5-44`。`meta_prompts/README.md` 的快速参考仍出现不存在的 P14/P16，并写“P1–P16”（`skills/cake-evo/references/meta_prompts/README.md:58-59,77`），因此应以实际索引和详情文件为准。

策略索引生成器做的是离线的语料整理：

- 从 `IdeaPool/*/expert_ideas.json` 收集条目（`skills/cake-evo/scripts/build_strategy_index.py:828-843`）；
- 按顺序做关键词首命中分类，实际跨 D/P/A 全部策略匹配（`skills/cake-evo/scripts/build_strategy_index.py:498-511`）；
- 抽取代码标识符，以 Jaccard 相似度 `> 0.50` 做并查集聚类（`skills/cake-evo/scripts/build_strategy_index.py:475-488,517-555`）；
- 生成策略详情、未匹配清单和主索引（`skills/cake-evo/scripts/build_strategy_index.py:701-724,794-820`）。

该提交没有签入脚本所期待的 `skills/cake-evo/scripts/IdeaPool/`，所以不能在缺少语料时把“重新生成索引”当成无损可复现操作。索引中的 “N ops” 是来源语料计数，也不是本次演化的实测支持度。

## 5. AIC：轮间 Advisor 如何初始化、诊断和注入

### 5.1 Evo 侧先持久化什么

`advisor_state.json` 保存 `op_name`、Advisor 工作区名、`session_id`、`baseline_speedup`、每轮 AIC 记录、`final_best_*` 和 PMR 状态（`agents/cake-evo.md:248-269`）。它属于 Evo 主目录；Advisor 自己另有 session 内的 `workflow_state.json` 和 `session.json`。三个文件职责不同：

| 文件 | 主要回答的问题 |
|---|---|
| Evo `advisor_state.json` | 哪轮 top-1 被咨询、建议如何注入、最终 best 和 PMR 到哪一步 |
| Advisor `workflow_state.json` | 当前 phase、context、阶段 history、暂停/错误位置 |
| Advisor `session.json` | session 元数据、输入基线引用、资源引用和展示用性能字段 |

### 5.2 AIC-0/AIC-1：只给 Advisor 看本轮 top-1

本轮没有精度通过实现就跳过 AIC。否则：

- 首轮删除并重建 `output/{ADV_WS_OP}/`，复制 top-1 的 `{op_name}Custom/` 和 `profiling/`，再运行 `init_workspace.py`；
- 后续轮复制新的 top-1，并用 `init_workspace.py --overwrite` 刷新；
- 必须验证原始 Advisor 输入中存在 `profiling/op_summary*.csv`，缺失则跳过本轮 AIC。

见 `agents/cake-evo.md:386-440`。

`init_workspace.py` 的真实工作比简单复制多一步：递归定位 `op_host/op_kernel`，优先按 `results.json` 中较差 case 定向寻找 custom profiling，否则按 custom/ref、origin_data、时间戳和路径深度选择 CSV，然后归一化复制到 `workspace/inputs/{op}/code/` 与 `profiling/op_summary.csv`（`skills/code-performance-advisor/scripts/analysis_engine/init_workspace.py:170-194,213-323,464-540`）。覆盖规则要分开看：代码文件走 `_copy_one()`，已有目标文件默认跳过，`--overwrite` 才覆盖（同文件 `403-418`）；profiling 的 `op_summary.csv` 走 `copy_file()`，其中直接 `shutil.copy2()`，**默认也会覆盖已有文件**（同文件 `372-390,503-510`）。因此后续轮是否真正刷新输入，既要看 Evo 的 cp，也要按代码/profiling 分别核对初始化器的覆盖结果。

### 5.3 AIC-2：首轮建 session，后续轮复用 session

设计指令是首轮 `workflow.py run`，随后记录新 session ID；后续轮对同一 session 执行 `resume --session-id ... --force-retag`，重新标注、评分、路由并生成建议（`agents/cake-evo.md:442-478`）。

真实 session 创建会生成带 UTC 时间、算子、模式和短 UUID 的 ID，建立 `working_code/`、`baseline_snapshot/`、`suggestions/` 等目录，复制输入代码，并保存代码 hash 与 profiling 时间戳（`skills/code-performance-advisor/scripts/analysis_engine/session_manager.py:116-135,188-271`）。`baseline_snapshot` 保存创建时的代码和 profiling，`working_code` 是可变副本（同文件 `155-185`）。

这里必须区分两种“续”：

- Evo 希望跨轮保留同一 Advisor session，以维持诊断上下文；
- 不带 session ID 的普通 `resume --op` 会在最新 session 跨天或已经 DONE 时另建 session；显式 `--session-id` 才直接恢复指定 session（`skills/code-performance-advisor/scripts/analysis_engine/workflow.py:1417-1483`）。

### 5.4 TAG → SCORE → ROUTE：诊断是怎么算出来的

1. **TAG**：优先找缓存标签；代码 hash 改变只告警并继续复用，除非传 `--force-retag`。没有可用标签时必须暂停，由 agent 执行 `code_tag` 子技能；旧的启发式 `auto_tag.py` 不再作为回退方案（fallback）（`skills/code-performance-advisor/scripts/analysis_engine/workflow.py:615-715`）。
2. **SCORE**：缓存键是规则 `index.json` 与 tag 文件内容的 SHA-256 前 20 位，任一变化都重评分（同文件 `75-88,717-770`）。评分使用带标签权重的 Jaccard 和 required-tag coverage；已应用模式会将有效分数乘 0.05，但保留 `raw_score`（`skills/code-performance-advisor/scripts/analysis_engine/cli.py:274-292,501-535`）。已应用检测是有限的高置信度正则签名，不是完整语义证明（`skills/code-performance-advisor/scripts/analysis_engine/applied_pattern_detector.py:20-36,44-137`）。
3. **ROUTE**：先过滤 coverage 冲突和零有效分规则，再按 `raw_score` 选 top rule。`raw_score >= 0.7` 走 fast；`>= 0.55` 且 coverage `>= 0.8` 也可走 fast；`>= 0.3` 走 moderate；其余走 deep（`skills/code-performance-advisor/scripts/analysis_engine/workflow.py:130-167,772-790`）。Scalar-Locked 是额外升级路径，但至少要求一次完整 APPLY→EVALUATE 循环，所以纯 AIC 咨询的首轮不会因为一个 scalar 比例就直接进入该路径（同文件 `1237-1290`）。
4. **SUGGEST**：没有建议文件时，状态机打印路由、profiling 和代码上下文，然后暂停，等待 agent 按路由调用 `suggest`、`deep_research` 或 `algorithm_redesign`，写入 `suggestions/*.md` 后 resume（同文件 `332-354,809-856`）。

所以“规则引擎”严格来说只覆盖标签、评分、路由和证据组织；高质量标签、深度分析和最终修改方案仍依赖 agent 子技能。

### 5.5 AIC-3：建议如何进入下一轮

主 agent 设计上从建议 Markdown 和评分结果整理 `route`、`max_score`、最多三个非冗余规则，生成 `advisor_elite_text`，写入本轮 `suggestions_summary`，下一轮把它与好/中/差代码一起注入（`agents/cake-evo.md:481-542`）。提示词明确写着：建议来自规则库、不是强制要求、保持变体多样性。这是软约束，不是 harness 自动改代码。

规则索引在固定提交中并未签入 `assets/manifests/index.json`；Evo 要求缺失时运行 `bootstrap.sh`（`agents/cake-evo.md:146-153`）。bootstrap 会备份旧索引、删除后逐条调用 `update-index` 重建，并检查索引非空（`skills/code-performance-advisor/bootstrap.sh:37-56,73-91`）。因此“已有规则库文档”不等于“当前运行环境已经具备可评分索引”。

### 5.6 固定提交中必须正视的 AIC 接口缺口

以下不是运行体验猜测，而是静态参数和接口字段对照结果：

| AIC 指令的设想 | 该提交的真实代码 | 阅读结论 |
|---|---|---|
| `workflow.py run --mode auto`（`agents/cake-evo.md:443-452`） | `--mode` 的 `choices` 只有 `interactive`（`skills/code-performance-advisor/scripts/analysis_engine/workflow.py:1562-1571`） | 示例命令不能原样视为可执行集成；需显式修复/适配后才能这么写 |
| 一次 run/resume 自动走到 SUGGEST 完成并停在 APPLY | TAG 缺标签会暂停，SUGGEST 缺文件也会暂停（同文件 `702-715,809-856`） | 外层 agent 必须实际执行子技能并 resume；不存在“一条命令自动完成 LLM 诊断” |
| 直接从 `scored_results.json` 读取 `route/max_score/top_rules`（`agents/cake-evo.md:486-495`） | 评分 payload 主要是 `query_tags/applied_patterns/results`；route 写入 `workflow_state.context`（`skills/code-performance-advisor/scripts/analysis_engine/cli.py:602-614`，`skills/code-performance-advisor/scripts/analysis_engine/workflow.py:772-790`） | AIC 需要联接 workflow 状态并从 `results` 推导规则列表，不能假定字段已经存在 |
| 后续轮 `--force-retag` 就会得到全新建议 | 有两层问题：SUGGEST 看到任一已有 `*.md` 就直接转 APPLY；而显式 session `resume` 又只恢复原阶段，若已经是 APPLY，`--force-retag` 不会把阶段改回 TAG。因此后续轮可能连 TAG→SCORE→ROUTE 都不再执行（`skills/code-performance-advisor/scripts/analysis_engine/workflow.py:464-484,814-822,1417-1433,1580-1581`） | 不仅要防旧建议复用，还要防止恢复阶段停在 APPLY；代码不保证轮轮重新标注、评分、路由并生成新建议 |

这些缺口意味着：**AIC 是很有价值的编排设计，但在固定提交中不能仅凭 agent 文档宣称已经端到端自动化。** 本次没有运行流程，也没有修改这些接口。

## 6. PMR 与“规则固化”实际做什么

### 6.1 PMR 不是每轮必做，也不是有提升就自动写规则

只有同时满足以下条件才进入复盘：

1. `final_best_speedup > baseline_speedup`；
2. 至少一轮 `aic_status == success`；
3. `rule_update_done == false`。

否则记录跳过原因并直接输出结果（`agents/cake-evo.md:585-603`）。这里的 `>` 只是两个 speedup 数值的比较，不含置信区间、同机复测或独立种子要求。

PMR-1 试图从每轮 `top_rules/top1_speedup` 和最终代码识别：

- `effective_rules`：建议中出现、最终代码检测到、该轮后 speedup 上升；
- `new_patterns`：不在现有规则 ID 列表、但出现在 Advisor 摘要中的模式描述。

随后准备第一轮最优与最终最优的 kernel、前后 profiling 和算子描述，交给 `rule_update`（`agents/cake-evo.md:604-659`）。这些条件最多构成**经验相关性线索**，不能证明提升完全由某条规则造成；源码也没有实现控制变量归因。

### 6.2 `rule_update` 的真实产物和限制

`rule_update` 是另一份 agent 子技能指令。它先做输入/Gap 分析，再生成或更新：

- 规则 Markdown；
- `{rule_id}_tags.json`；
- 可选的 base/good code snippets；
- 通过 CLI 维护的 `assets/manifests/index.json`。

标签必须经受控词表（taxonomy）校验；缺证据的部分要询问、留空或标待补，而不是编造（`skills/code-performance-advisor/subskills/rule_update.md:36-55,117-177,208-223`）。规则模板要求写需求场景、模式、性能因果链、触发信号、动作、约束和验证逻辑，并建议多 representative shapes 做前后趋势验证（`skills/code-performance-advisor/assets/templates/rule_template.md:8-53`）。

还有一个重要边界：本地规则被定位为经过筛选、可跨多个算子复用的专家知识；新发现若只是算子特有、现有规则未覆盖，`rule_update` 指令反而是“记 session notes，跳过本地新增”（`skills/code-performance-advisor/subskills/rule_update.md:20-32`）。这比 Evo PMR-3 的“自动产出新规则”表述更严格。实际执行必须同时满足两者，不能把一次成功候选直接晋升成通用规则。

规则更新后，CLI 将路径、标签、required tags 和来源元数据写入索引（`skills/code-performance-advisor/scripts/analysis_engine/cli.py:330-376`）；下一轮 SCORE 会因索引内容 hash 改变而重算缓存。这是知识库更新机制，不是新规则已经泛化成功的证明。

## 7. 评测、选择与最终 best：能证明什么，不能证明什么

### 7.1 当前评测代码的基本证据链

在当前 `ascendc-evaluation` 实现中：

- 每个 case 依次执行 NPU reference、NPU custom，再将浮点输入提升为 fp64 后在 CPU 上生成 golden，并做三方输出比较；所有 case 的状态再汇总为 `all_passed`（`skills/ascendc-evaluation/scripts/evaluate.py:341-359,516-560,670-687`）。这里的 fp64 直接约束浮点输入与误差计算，reference 的参数及内部计算是否全为 fp64 取决于具体实现，不能一概而论。
- 浮点 pass/fail 的实际参考口径是没有新增 NaN/Inf 且在 dtype 对应 `atol/rtol` 下 `ans_vs_golden.mismatch_rate == 0`；ratio 仍记录但不决定 pass/fail，整数默认精确匹配（`skills/ascendc-evaluation/references/precision.md:30-47`）。
- 性能函数分别测量 reference 与 custom，`speedup = ref_time_us / custom_time_us`，默认 `num_trials=10`，并把 custom 的 `op_summary*.csv` 平铺复制到当前 `work_dir/profiling/` 供 AIC/PMR 查找；只有正确传入变体 work dir 时，它才位于该变体目录（`skills/ascendc-evaluation/scripts/performance.py:167-240`）。
- 多 case 输出包含 `passed_cases`、`geometric_mean_speedup` 和逐 case `results`；几何均值只由实际返回测量值的 case 列表计算（`skills/ascendc-evaluation/scripts/evaluate.py:563-570,663-687`）。

因此审计一个“精度通过且 speedup 最高”的候选，至少应打开逐 case 结果、总 case 数、实际计时和 profiling，不能只看子 agent 返回的一个浮点数。还要排除建议模板中的宣传式占位数字：`SuggestionGenerator` 在规则分数大于 0.6 时会把 `expected_improvement` 写成固定字符串 `30-50% based on similar patterns`，它不是本次测量（`skills/code-performance-advisor/scripts/analysis_engine/suggest_template.py:445-489`）。

### 7.2 `eval_op.sh` 是四阶段包装器，但固定提交存在明显漂移

脚本设计的四阶段是：在变体 `{op_name}Custom/` 中 build、安装 `.run`、生成 PyBind、调用 `evaluate.py`（`skills/cake-evo/scripts/eval_op.sh:118-176`）。但按同一提交的 `evaluate.py` 参数定义：

- 脚本传 `--test-cases`，当前 parser 没有该参数；
- 脚本传 `-o`，当前 parser 使用 `--json-output`；
- 脚本没有把变体路径传给 `--work-dir`，而当前 evaluate 默认使用 `output/<op_name>`；
- 安装目录也固定为 `output/{OP_NAME}`，不是 `round/parallel` 目录。

对照 `skills/cake-evo/scripts/eval_op.sh:88-103,150-176` 与 `skills/ascendc-evaluation/scripts/evaluate.py:693-710,719-737`。因此不能把这个脚本描述成固定提交中已经无缝工作的变体隔离评测入口；若并行写同一 base 安装目录，还会引入额外的覆盖风险。这里只作静态结论，未实际运行脚本。

此外，Evo 主 agent 期待的 `evaluation_results.json` 顶层字段是 `compilation_success/precision_passed/speedup/base_time_ms/gen_time_ms`（`agents/cake-evo.md:368-375`），而当前 `evaluate.py --json-output` 的主结构是 `total_cases/passed_cases/geometric_mean_speedup/results`。这意味着中间需要 agent 或适配层生成 Evo 约定文件；阅读实际 run 时必须核对它如何从原始结果映射，不能把任何同名 JSON 都当作原生评测器直接产物。

### 7.3 最终 best 是“本次演化选择”，不是 fresh 发布

主流程终止条件只有：达到目标、没有成功实现、达到最大轮数（`agents/cake-evo.md:565-571`）。终止后记录最优路径/speedup、合并最优变体、展示 top-3 和 Advisor 轨迹，再做 PMR 与 skill trace 聚合（`agents/cake-evo.md:573-581,687-756`）。跨轮汇总、平分处理和最终 best 的重新读取也没有独立 Python 实现，实际复核应回到各轮原始 JSON 与 `advisor_state.json`，不能只接受摘要文本。

这套指令没有定义以下发布级步骤：

- 用全新种子或独立输入重新确认最终 best；
- 在与搜索隔离的安静环境中重新计时；
- 将最终源代码、构建产物、评测环境和原始观测绑定为一套独立确认身份；
- 对最终 best 再做一次与选择过程相分离的验收。

Advisor COMPARE 中的 “fresh profiling” 也不是上述 fresh confirmation：它只是挑选 `mtime > baseline_mtime + 1` 的 CSV，再比较 Task Duration（`skills/code-performance-advisor/scripts/analysis_engine/workflow.py:1012-1058`）。文件较新可以支持“本轮可能产生了新测量”，但不能证明独立重测、代码同源或环境稳定。

`scripts/utils/compare_sessions.py` 同样不是重测器。它读取 `session.json` 的 `performance` 字段，优先按 current duration 判断两个 session 的 winner，多 session 列表则按 improvement 排序（`skills/code-performance-advisor/scripts/utils/compare_sessions.py:88-107,149-194`）。这些字段创建时默认是 0（`skills/code-performance-advisor/scripts/analysis_engine/session_manager.py:224-251`），而本提交的 WorkflowEngine 没有调用 `update_session_status()` 回填它们；因此 compare 输出不能替代 Evo 原始逐 case 证据，更不能替代 fresh 验收。

**对 ShapeForge 的直接启示**：CAKE2 的 `final_best` 只能类比为 search best。若要形成 ShapeForge 的发布结论，仍须走匹配最终实现的 fresh confirmation、安静计时和唯一发布谓词；不能把演化排行榜、Advisor 路由分数、merge 成功或 PMR 成功当作发布许可。

## 8. Advisor 完整 INIT 到 DONE：状态机、人工边界与回滚

### 8.1 实际状态转移

```mermaid
stateDiagram-v2
    [*] --> INIT
    INIT --> TAG: 输入可用，profiling 可缺失并退化 code-only
    TAG --> TAG: 暂停，Agent 执行 code_tag 后 resume
    TAG --> SCORE: 标签通过格式检查
    SCORE --> ROUTE: 规则评分与已应用模式降权
    ROUTE --> SUGGEST: fast / moderate / deep / scalar_locked
    SUGGEST --> SUGGEST: 暂停，Agent 执行路由子技能后 resume
    SUGGEST --> APPLY: 找到 suggestions/*.md
    APPLY --> BUILD: 人工确认已修改，并检查代码 hash
    BUILD --> EVALUATE: build.sh 成功，按需安装 run 包
    EVALUATE --> COMPARE: Agent 完成外部评估
    COMPARE --> UPDATE: 达到改善目标
    COMPARE --> TAG: 未达标且小于 5 轮，清建议并 force retag
    COMPARE --> DONE: 未达标但达到 5 轮
    UPDATE --> DONE: 当前实现仅记录需人工更新 baseline
    DONE --> [*]
```

AIC 只借用这条链的 INIT/TAG/SCORE/ROUTE/SUGGEST 部分并提取建议；完整 Advisor 才进入 APPLY 之后。状态持久化、暂停记录和每阶段 history 由 `WorkflowEngine.run/_transition_to` 完成（`skills/code-performance-advisor/scripts/analysis_engine/workflow.py:423-443,486-520,1108-1153`）。

各阶段的真实自动化程度如下：

| 阶段 | 该提交实际行为 |
|---|---|
| INIT | 输入目录不存在时可调用初始化器；代码目录必须存在。profiling 缺失或解析失败会退化 code-only，而非必然报错（`skills/code-performance-advisor/scripts/analysis_engine/workflow.py:522-612`） |
| TAG | 缓存/强制重标与格式检查；需要 LLM 标签时暂停给 agent |
| SCORE | Python 自动评分；缓存绑定 index 与 tag 内容 |
| ROUTE | Python 确定性阈值路由，可加 Scalar-Locked override |
| SUGGEST | 暂停等待 agent 子技能；发现已有建议文件才继续 |
| APPLY | 人工输入确认；比较 SUGGEST 前后的 `.cpp/.h` hash，未改可拒绝继续（`skills/code-performance-advisor/scripts/analysis_engine/workflow.py:859-897,1317-1335`） |
| BUILD | WorkflowEngine 自己直接运行 `build.sh` 和 `.run`，不是调用 `build_operator.py`（`skills/code-performance-advisor/scripts/analysis_engine/workflow.py:899-958`） |
| EVALUATE | 日志明确要求外部调用评测 skill，等待人工完成后才转 COMPARE（`skills/code-performance-advisor/scripts/analysis_engine/workflow.py:960-974`） |
| COMPARE | 优先自动比较新 CSV；无法判断则人工回答。目标默认相对改善 20%，未达标可回 TAG（`skills/code-performance-advisor/scripts/analysis_engine/workflow.py:976-1094`） |
| UPDATE/DONE | UPDATE 只打印“需要手动更新 baseline”，随后 DONE；未达标到 5 轮也会 DONE（`skills/code-performance-advisor/scripts/analysis_engine/workflow.py:1066-1075,1096-1106`） |

所以 **DONE 只是状态机终态，不必然代表性能达标，更不必然代表规则已固化或 baseline 已更新。** 同理，评分输出里的 `performance_goal` 不会自动等于 COMPARE 已采用目标：SCORE 把结果放入 `context[scored_results]`，COMPARE 却从另一 `context[performance_goal]` 读取，未读到时回退 20%；循环上限还固定写为 5（`skills/code-performance-advisor/scripts/analysis_engine/cli.py:602-614`，`skills/code-performance-advisor/scripts/analysis_engine/workflow.py:759-770,976-985,1034-1046`）。

### 8.2 暂停、错误恢复与回滚不是一回事

- **暂停恢复**：TAG/SUGGEST 通过 `WorkflowPaused` 保存当前 phase；agent 做完子技能后 resume。
- **错误恢复**：异常会记录 traceback 和出错 phase，phase 置为 ERROR；下次恢复优先回到出错阶段，无法识别才回 INIT（`skills/code-performance-advisor/scripts/analysis_engine/workflow.py:446-463,1349-1391`）。
- **代码回溯**：Evo 的 worktree/阶段 commit 保留历史，Advisor session 创建时也保存 baseline 快照。
- **自动回滚**：以上机制并不意味着 COMPARE 发现退化后会自动恢复旧二进制或旧代码。

`build_operator.py` 确实提供独立的 `--rollback` 命令：将代码复制回 build 目录、重新 build/install/pybind（`skills/code-performance-advisor/scripts/analysis_engine/build_operator.py:292-326`）。但它读取的是 `workspace/inputs/{op}/code`，不是 session 的 `baseline_snapshot`（同文件 `292-299`）。而 AIC 后续轮会用 `--overwrite` 刷新 inputs，完整 Advisor 的 APPLY 也直接改 inputs/code。因此这个 rollback 更接近“从当前 inputs 重建”，**不是可靠的 session 初始快照恢复**。WorkflowEngine 自身 BUILD 也没有调用这个辅助脚本。

可回滚性应分层评价：

| 层 | 已有能力 | 不应夸大的部分 |
|---|---|---|
| Evo 变体 | 每变体独立 worktree、分支和阶段提交，失败候选可不合并 | merge 不是 fresh 验证，退化时没有自动择优回滚实现 |
| Advisor 状态 | phase/history/context 持久化，支持暂停与 ERROR 重试 | 状态可恢复不等于代码和测量可回滚 |
| Advisor 代码 | 有 baseline_snapshot、working_code 和独立 rollback 辅助命令 | rollback 没读 snapshot，主状态机也未自动调用；inputs 被覆盖后尤其要谨慎 |
| Advisor 测量 | COMPARE 检查较新的 CSV 并比较 duration | mtime 新旧不是代码身份绑定，也不是独立复测 |

## 9. 旧文档中的类名与流程：逐项验真

### 9.1 `EvoOrchestrator` 等名字没有对应实现

`docs/ARCHITECTURE.md:159-177` 声称存在：

- `EvoOrchestrator`，含 `run_evolution()`、`_run_round()`、`_classify_implementations()`、`_select_inspirations()`；
- `SubagentExecutor`，含 `execute_parallel()`、`_execute_single()`；
- `EvoData`，含 `ImplementationResult`、`RoundResult`、`EvolutionResult`。

对固定提交插件目录检索后，这些名字只出现在该旧文档中，Python 源码没有对应类或函数。不能把旧文档的 ASCII 图和类名进一步扩写成“工厂注入 EvoOrchestrator，再由 SubagentExecutor 建线程池”之类的架构；源码没有这些事实。

真实可点名的实现是：

| 实际名字 | 真实职责 |
|---|---|
| `agents/cake-evo.md` 主 agent | Evo 多轮与 Task 并行编排指令 |
| `agents/cake-partial.md` 子 agent | 单变体 DSL 到评估指令 |
| `WorkflowEngine` / `WorkflowState` / `Phase` | Advisor 状态机与持久化（`skills/code-performance-advisor/scripts/analysis_engine/workflow.py:49-62,91-109,357-365`） |
| `SessionManager` / `SessionInfo` | session 创建、快照、查询和清理（`skills/code-performance-advisor/scripts/analysis_engine/session_manager.py:39-72,188-271`） |
| `WorkspaceInitializer` / `SourceDetector` / `FileCopier` | Advisor 输入检测、归一化复制和验证（`skills/code-performance-advisor/scripts/analysis_engine/init_workspace.py:170-194,327-372,454-540`） |
| `SuggestionGenerator` | 独立的模板化建议生成辅助实现，不是 WorkflowEngine 内自动 LLM（`skills/code-performance-advisor/scripts/analysis_engine/suggest_template.py:101-126,199-238`） |
| `ProfilingExtractor` | 从 CSV 匹配目标算子、提取指标与瓶颈提示（`skills/code-performance-advisor/scripts/analysis_engine/profiling_extractor.py:84-129,352-423`） |
| `AppliedPatternDetectorV2` | 有限正则签名检测已应用优化（`skills/code-performance-advisor/scripts/analysis_engine/applied_pattern_detector.py:38-137`） |

`classify_implementations` 也只是 `agents/cake-evo.md:774-789` 中的示例代码，不是上述脚本里的可导入实现。

### 9.2 其他旧口径也不能直接沿用

| 旧材料说法 | 固定提交应以什么为准 |
|---|---|
| 旧 EVO 文档称按 `general.txt/elementwise.txt` 轮换 meta prompt（`docs/EVO.md:115-118`） | 当前是读取 26 项策略索引、选不同 ID 组合并读详情文件 |
| 旧 EVO 文档称“99%+ match”并给编译/运行/精度/性能分数桶（`docs/EVO.md:306-328`） | 当前评测按逐输出容差 mismatch、NaN/Inf 和 case 状态判断； Evo 正文只让精度通过者参与排序 |
| 旧 EVO 文档只明确好层和中层各取一个（`docs/EVO.md:130-135`） | 当前主 agent 还明确差层取一个；同名 SKILL 示例仍只列好/中，存在文档层差异 |
| 同名 SKILL 用普通 mkdir/cp，且没有 AIC/PMR | 主 agent 与 Git skill 已定义 worktree、AIC 和 PMR，但不能因此假定其接口已经完整衔接 |
| 旧 ARCHITECTURE 描述本地单管线与虚构 Evo 类 | 当前主 agent 还描述本地/远程环境分支；代码与 agent 指令优先于旧文档 |

## 10. 推荐阅读地图

按下面顺序读，能尽量少受旧架构图干扰：

| 顺序 | 要回答的问题 | 源码入口 |
|---|---|---|
| 1 | Evo 总体阶段、默认值、两种输入是什么 | `agents/cake-evo.md:31-121,123-153` |
| 2 | shared 如何生成，基线模式保留什么 | `agents/cake-evo.md:155-246` |
| 3 | worktree 如何建、提交和保留 | `agents/cake-evo.md:283-300`；`skills/git-version-management/SKILL.md:181-274` |
| 4 | 每个 parallel 实际做什么、失败怎么办 | `agents/cake-partial.md:24-116,140-155` |
| 5 | 结果如何分层、采样、停止和选 best | `agents/cake-evo.md:301-384,530-581`；同名 SKILL 的权威 JSON 提醒见 `skills/cake-evo/SKILL.md:242-250` |
| 6 | 策略库有哪些、如何生成 | `skills/cake-evo/references/meta_prompts/strategy_index.md:1-65`；`skills/cake-evo/scripts/build_strategy_index.py:475-555,794-873` |
| 7 | AIC 怎样刷新 top-1、保存建议、注入下轮 | `agents/cake-evo.md:386-542` |
| 8 | Advisor 状态机的真实代码在哪里 | `skills/code-performance-advisor/scripts/analysis_engine/workflow.py:49-167,357-520,522-897` |
| 9 | 工作区与 session 怎样初始化 | `skills/code-performance-advisor/scripts/analysis_engine/init_workspace.py:170-323,454-540`；`skills/code-performance-advisor/scripts/analysis_engine/session_manager.py:116-271` |
| 10 | 构建、回滚、session 对比工具能做什么 | `skills/code-performance-advisor/scripts/analysis_engine/build_operator.py:102-204,228-326`；`skills/code-performance-advisor/scripts/utils/compare_sessions.py:88-194` |
| 11 | PMR 和本地规则边界是什么 | `agents/cake-evo.md:585-684`；`skills/code-performance-advisor/subskills/rule_update.md:20-55,117-177` |
| 12 | 哪些只是历史叙述 | 最后才读 `docs/EVO.md` 与 `docs/ARCHITECTURE.md:103-177`，按第 9 节复核 |

## 11. 复核清单与结论

读完或接手实际 run 时，建议按以下清单复核：

- [ ] 当前 commit 确为 `b699c3247241dbe0884f0ea95c619d0cc85d30f4`，没有把后续版本行为倒填进本文。
- [ ] 每个候选确有独立 worktree/分支；公共文件来自 shared 副本，没有并发共写同一 kernel 目录。
- [ ] 排名只采用精度通过候选，并直接核对原始逐 case 结果，而非子 agent 自述。
- [ ] `evaluation_results.json` 的字段如何由当前评测器原始输出映射而来，有明确生成步骤。
- [ ] 若启用 AIC，先解决 `--mode auto`、暂停/resume、route 字段位置和旧建议复用问题；否则 AIC 成功状态不可信。
- [ ] Advisor 的 profiling 属于本轮 top-1，代码与 CSV 来自同一变体、同一轮；不要只看文件 mtime。
- [ ] PMR 区分“有效旧规则”“算子特有新发现”“可泛化的新本地规则”，tag 校验和索引更新不等于泛化验证。
- [ ] `DONE` 的退出来源是达标还是 5 轮未改善；UPDATE 是否只是日志提示。
- [ ] rollback 使用前核对其输入是不是想恢复的 snapshot；不要默认 `workspace/inputs` 仍是初始基线。
- [ ] 最终 best 只记为演化搜索结果。若进入 ShapeForge 发布口径，另做绑定最终实现的 fresh confirmation，不复用选择阶段的数字。

总体而言，CAKE2 值得借鉴的是：**公共前置只生成一次、候选独立 worktree、并行策略多样性、好中差灵感保留探索、Advisor 以非强制建议辅助下一轮、session/阶段状态可追踪**。需要保持克制的是：这些机制目前主要是 agent 编排与若干辅助脚本的组合，接口间仍有漂移；演化最优、Advisor DONE、merge 和规则入库分别回答不同问题，任何一个都不能单独替代独立性能验收。
