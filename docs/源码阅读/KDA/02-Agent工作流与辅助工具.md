# KDA 源码阅读 02：Agent 工作流与辅助工具

## 阅读口径

本文只阅读 KDA `main` 分支的指定快照 `acdd79343c5e9d0c7cb96289f26fd3f1051ce785`。文中的路径和行号均相对于 KDA 仓库根目录。

为避免把说明书误当成程序行为，下文区分三类信息：

- **文档约定**：README、提示模板和技能文档规定人或 Agent 应该怎样做，不代表存在自动执行这些步骤的程序。
- **代码事实**：直接来自 Python 实现或测试源码。
- **本次核对**：只读 Git 命令得到的快照信息；不代表运行过测试、GPU 或导出流程。

这里的 **Agent** 可以先通俗地理解为“能读取任务、修改代码、运行命令并留下记录的编程助手”；**candidate（候选）**是某一版实现；**promotion（晋级、采纳）**是按任务事先约定的标准，把候选选为最终结果，不是自动发布到网上。

---

## 1. 这个 `main` 分支到底是什么

### 1.1 一句话定位

**文档约定**：KDA 是一套以 Agent 为中心的工作流，用来研究、实现、验证并迭代对性能敏感的 CUDA kernel（在 GPU 上执行的一段计算函数）。README 同时明确称它为仍在开发中的早期研究原型，而不是已经定型的平台（`README.md:3-5`）。

这个快照主要包含四组内容：

| 内容 | 位置 | 在流程中的作用 |
| --- | --- | --- |
| 通用工作流与使用说明 | `README.md`、`docs/agent-flow.md`、`CLAUDE.md` | 规定任务合同、迭代、证据和采纳原则 |
| 提示模板 | `prompts/README.md`、`prompts/basic-flow.md` | 给人或 Agent 填写任务信息，并先写计划草稿 |
| 可选的 Hugging Face 导出器及测试 | `scripts/export_huggingface.py`、`tests/test_export_huggingface.py` | 把一个已经选定的 CuTe-DSL 候选打包；不负责优化候选 |
| 两个第三方 Git 子模块 | `skills/KernelWiki`、`skills/ncu-report-skill` | 分别提供领域知识检索和 Nsight Compute 性能分析辅助 |

本次 Git 树核对中，主仓库的 `scripts/` 只有上述导出脚本，`tests/` 只有对应测试；`skills/` 下两项在主仓库树里是 gitlink，也就是指向独立仓库固定提交的引用，而不是把对方历史并入 KDA。README 也明确把二者列为第三方子模块，并给出固定版本（`README.md:46-54`）。因此，KernelWiki 的 PR 摘要、竞赛材料和 ncu-report-skill 的辅助脚本都不能笼统称为“KDA 自研代码”；第三方制品还保留各自来源和许可条件（`THIRD_PARTY_NOTICES.md:3-5`、`THIRD_PARTY_NOTICES.md:13-31`）。

### 1.2 它不是一个隐藏的统一 CUDA 调度器

这个结论来自目录和实际入口，而不是从项目名字猜测：

1. 主流程由人、Agent 和任务自己的命令共同推动。README 的步骤是“创建工作区、填提示、写草稿、转计划、实现、验证、记录”，没有启动一个 KDA 调度进程的步骤（`README.md:64-73`）。
2. 主仓库唯一面向打包的 CLI 是 `export_huggingface.py`，它只接收导出参数并调用打包函数（`scripts/export_huggingface.py:295-321`）。它不会读取 `candidates.jsonl` 来选择候选，也不会自动运行任务的正确性或 benchmark 命令。
3. **文档明确声明工作流不绑定某个 benchmark harness 或硬件目标**。下游任务自行添加评测器、数据集、性能分析工具和领域资料（`README.md:75`）。这里的 benchmark harness 可以白话理解为“负责生成输入、运行实现、检查结果和计时的一整套任务评测程序”。
4. 主仓库规则反而要求把任务专属提示、数据集、验证器、生成的实现、benchmark 日志和候选制品留在外面；MLSys 一类竞赛只是下游应用（`CLAUDE.md:5-11`）。

所以，更准确的心智模型是：**KDA 主仓库是一套可复用的工作方法，加上一个真实但边界很窄的导出工具；真正的 CUDA 实现、调度和评测属于各任务工作区。** 两个技能子模块含有自己的检索或分析工具，但也不是一个统一接管所有任务的内核调度器。

### 1.3 Humanize、硬件与竞赛的边界

- **Humanize 是可选外部插件，不是本仓库内置的规划器。** README 要求通过 Claude Code 插件界面另行安装（`README.md:57-61`）；草稿可以人工转为计划，也可以借助 Humanize（`README.md:70-71`）。`CLAUDE.md` 也只把它列为可选技能（`CLAUDE.md:27-33`）。
- **ncu-report-skill 的 B200 定位不等于整个 KDA 只支持 B200。** 该技能把自己的目标环境写为 B200 / sm_100（`skills/ncu-report-skill/SKILL.md:10`），而通用流程明确不绑定硬件。类似地，README 中“B200/B300 only”修饰的是社区 kernel wishlist，不是通用 Agent 流程（`README.md:21`、`README.md:75`）。
- **具体竞赛复现不在这个快照里。** README 把 MLSys 竞赛方案的性能评测与复现指向另一个仓库（`README.md:5`）。不能据 KernelWiki 收录了竞赛资料，就推断 KDA 主仓库已经包含那套评测器。

---

## 2. 从任务合同到采纳：完整执行闭环

### 2.1 先定义“怎样才算完成”

**文档约定**：任务合同至少应写清目标、输入输出、正确性要求、实现语言/依赖/API/部署约束、验证命令、必要时单独的评测命令，以及晋级标准（`docs/agent-flow.md:23-33`）。提示模板还留出性能或质量目标，并要求填写允许使用的实现方式（`prompts/basic-flow.md:5-14`）。

这里有两个容易混淆的命令：

- **验证命令**回答“结果对不对、要求是否满足”。
- **评测命令**回答“速度、质量或其他目标指标怎样”。二者可以相同，也可以不同，不能用一次成功的编译代替其中任何一个。

随后，Agent 先读本地结构、现有实现、测试和任务文档，确认基线及其验证路径，再写 `docs/draft.md`（`prompts/basic-flow.md:18-22`）。草稿要列出基线、风险与未知项、按预期价值和风险排序的候选方向、首批具体步骤、准确命令，以及保留/修订/拒绝候选所需证据；**草稿存在之前不应开始实现**（`prompts/basic-flow.md:28-39`）。

`draft` 是调查后的计划草案，`docs/plan.md` 才是可执行计划。后者可以由人整理，也可用 Humanize 一类工具辅助；这一步不是某个 KDA 内部程序自动完成的。

### 2.2 闭环图

下图是上述文档约定的执行顺序，不是仓库中某个状态机的代码结构。

```mermaid
flowchart TD
    A["填写任务合同<br/>目标、输入输出、约束、验证/评测命令、晋级标准"] --> B["Agent 检查独立实现工作区<br/>识别基线与验证路径"]
    B --> C["写 docs/draft.md<br/>风险、候选方向、步骤、所需证据"]
    C --> D["人工或 Humanize 等辅助<br/>形成可执行 docs/plan.md"]
    D --> E["一次实现一个候选<br/>小步修改"]
    E --> F{"正确性验证通过？"}
    F -- "通过" --> G["按合同测量目标指标<br/>需要时做 Nsight Compute profile"]
    F -- "未通过" --> H["记录本次候选和失败证据"]
    G --> H2["记录候选、父关系、状态<br/>测量、profile 与生成物"]
    H --> I{"保留、修订或拒绝？"}
    H2 --> I
    I -- "修订" --> E
    I -- "拒绝" --> J["记录拒绝原因<br/>不静默抹掉历史"]
    I -- "保留" --> P{"满足完整任务合同<br/>且目标指标改善或保持？"}
    P -- "尚未达到晋级标准" --> K{"继续迭代，还是阻塞已明确？"}
    J --> K
    K -- "继续" --> E
    K -- "结束并说明阻塞" --> L["留下最终状态与证据"]
    P -- "满足" --> Q["promotion：记录最终采纳及理由"]
    Q --> S["可选且独立：CuTe 导出<br/>目标环境复验后才发布"]
```

流程中的几个关键点是：

1. **一次一个候选，小步验证。** 每次有意义的修改后都运行验证，而不是攒一大批变化后才知道哪一处出错（`prompts/basic-flow.md:23-26`）。
2. **正确性先于性能解释。** 正确性未通过时也可以留下失败记录，但不能因为它看起来更快就晋级。
3. **profile 是按需使用的证据，不是每个任务的固定替代品。** 通用循环说的是“适用时测量目标指标”（`docs/agent-flow.md:17-21`）；具体任务仍由自己的评测命令定义指标。
4. **结束有两种正常理由：达到晋级标准，或把剩余阻塞写清楚。** 不是无限生成候选，也不是把最后一次修改自动当作最好结果（`docs/agent-flow.md:20-21`）。
5. **晋级与发布分离。** Hugging Face 导出发生在选定且验证过的 CuTe 候选之后，发布又是导出之后的独立步骤（`docs/huggingface-export.md:3-6`、`docs/huggingface-export.md:83-88`）。

---

## 3. 为什么任务仓库与实现工作区要分开

### 3.1 两边各自负责什么

**文档约定**：KDA 仓库解释可复用流程；任务工作区拥有代码、测试、数据集、benchmark 脚本、私有规则和生成物（`docs/agent-flow.md:5-9`）。README 的直接建议是“把这个仓库当参考资料，到别处做实现”（`README.md:79-95`）。

| KDA 参考仓库 | 独立任务实现工作区 |
| --- | --- |
| 通用流程、提示模板、可选技能、导出器 | 实际实现、测试、数据、验证器、评测器、任务约束 |
| 不保存某个任务的私有验收表和候选产物 | 保存每版候选、测量结果、profile、最终决策 |
| 不决定某任务的性能阈值 | 用任务合同中的验证与晋级标准作决定 |

推荐布局如下，但文档明确说文件名可以随领域变化，重要的是能复盘，而不是强求一个统一格式（`README.md:83-95`）：

```text
task-workspace/
  docs/
    draft.md
    plan.md
  runs/
  outputs/
  profile/
  benchmark.csv
  candidates.jsonl
```

这种分离避免把某个竞赛的数据、私有规则或大量生成物塞进通用流程仓库，也使另一个任务可以复用流程而更换语言、评测器和硬件。

### 3.2 候选证据应该能回答什么

`docs/agent-flow.md` 给出的最小记录方式是：`benchmark.csv` 或其他表格保存测量，`candidates.jsonl` 保存候选名、父链接和状态，`profile/` 保存分析输出或报告摘要，`runs/`、`outputs/` 保存生成物（`docs/agent-flow.md:35-44`）。

“父链接”就是记录这版从哪一版改来。它和测量、状态放在一起，才能让后来者回答：

- 改了哪一版，改动属于哪个候选；
- 跑过什么验证，在哪些输入或工作负载上测过；
- 结果是保留、继续修订还是拒绝；
- 最终为什么选择这一版，而不是只看到最后幸存的文件。

**保留并不等于晋级，拒绝也不等于删除历史。** 文档要求只有在满足任务合同，并有证据表明目标指标改善或保持时才晋级；候选被拒绝时要记录原因，不能静默丢弃（`docs/agent-flow.md:48-50`）。这里没有规定统一的性能数字门槛，阈值必须来自具体任务合同。

同理，KernelWiki 中别人的性能数字、NCU 规则给出的估计收益，都不能替代本地候选的验证与测量。它们可以帮助提出假设，最终采纳仍要回到这个任务的证据。

---

## 4. 两个辅助技能怎样嵌入流程

### 4.1 KernelWiki：研究与候选方向的资料导航

> 以下是第三方子模块的**文档自述与导航结构**，不是对其中两千多个页面逐篇验证后的结论。

#### 在闭环中的位置

KernelWiki 面向 NVIDIA Blackwell / SM100 和 Hopper / SM90 的内核优化资料，覆盖硬件特性、优化技术、内核案例、症状模式、DSL（面向特定领域的编程语言）和上游 PR；它明确排除了与这些主题无关的通用 CUDA 问答、宿主框架集成和分布式系统主题（`skills/KernelWiki/SKILL.md:14-29`）。

它主要服务两处：

1. **draft/plan 之前**：围绕当前任务检索少量相关资料，了解已有实现和风险，形成候选方向。
2. **profile 之后**：把已观察到的症状与模式页、技术页交叉参考，帮助提出下一次修改。

`index.md` 已按“性能问题、技术、硬件特性、上游仓库、内核类型、语言/DSL”提供导航（`skills/KernelWiki/index.md:17-26`）。例如 `queries/by-problem.md` 把症状链接到模式页和候选技术，但“候选技术”这个名称本身就说明它不是本地采纳结论（`skills/KernelWiki/queries/by-problem.md:1-13`）。

#### 输入、输出与目录

| 使用方式 | 输入 | 预期输出 |
| --- | --- | --- |
| `scripts/query.py` | 自然语言问题，或标签、类型、仓库、架构、症状等过滤条件 | 相关页面及其定位信息 |
| `scripts/get_page.py` | 页面 ID 或路径；可选跟随 `sources` | 指定页面，必要时连同引用来源 |
| `scripts/grep_wiki.py` | 一个或多个正则表达式 | wiki 正文和 PR 页面中的文本匹配 |
| 直接阅读导航 | `index.md`、`references/primer.md`、`queries/` | 从主题或症状进入具体页面 |

这些查询入口和过滤条件见 `skills/KernelWiki/SKILL.md:32-84`。目录不要逐篇背诵，只需理解三层结构（`skills/KernelWiki/README.md:69-85`）：

- `sources/`：PR、博客、官方文档和竞赛的资料层；
- `wiki/`：按 ID 交叉引用、带 YAML 元数据的综合页面；
- `queries/`：自动生成的索引，不应手改。

此外，`artifacts/` 保存带来源记录的上游制品，`data/` 保存词表、模式和知识截止日期，`references/` 提供导航与字段说明，`scripts/` 提供查询和维护工具。它们仍是资料库及其工具，不是当前任务的验证器。

#### 人工判断边界

- 子模块文档自述的知识截止日期是 **2026-04-27**，过期或版本敏感内容需要重新核查（`skills/KernelWiki/SKILL.md:10`）。
- 回答应引用具体页面，沿 `sources` 追溯，并保留 `verified`、`source-reported`、`inferred`、`experimental` 的可信度差异（`skills/KernelWiki/SKILL.md:86-94`）。这些级别的定义见 `skills/KernelWiki/references/schema.md:82-87`。
- 技术、内核和语言页要求的最低可复现级别只是 `snippet`，即“可编译片段”；它低于可独立运行示例，更低于带环境和性能数据的 `benchmarked`（`skills/KernelWiki/references/schema.md:89-99`）。因此“页面有代码”不等于“当前任务已正确且更快”。
- 转述性能结论时，要同时保留 GPU、数据类型、形状、指标、数值和来源 ID 六项（`skills/KernelWiki/SKILL.md:90-94`），不能只留下一个吸睛的倍数。

简言之，**KernelWiki 帮助 Agent 少盲目搜索，但本地验证、测量和采纳仍由任务合同决定。**

### 4.2 ncu-report-skill：把“为什么慢”变成可追溯的证据

> 以下也是第三方子模块的**文档约定**。本文没有执行其中的 GPU 命令或辅助脚本。

#### 输入与采集顺序

**profile（性能剖析）**可以通俗地理解为“采集内核运行时的硬件计数器、停顿和时间线，寻找慢在哪里”。Nsight Compute（命令名 `ncu`）是这里使用的 NVIDIA 工具。该技能的核心顺序是 **Profile → Diagnose → Plan**：先采集，再诊断，最后提修改计划，不先猜答案（`skills/ncu-report-skill/SKILL.md:14-16`）。

开始前必须明确：准确的 kernel 名称或匹配表达式、真实且有代表性的输入形状、实际经过的 dispatch 路径（按输入形状等条件选择具体实现或配置的分支）、要回答的问题，以及用于对比的基线。前四项不清楚时应先问用户，而不是随便构造一个输入开始测（`skills/ncu-report-skill/reference/01-workflow.md:25-35`）。

采集目标有两种：优先可建立一个独立的 profile harness，也可以沿用已有二进制；两者都要确保编译带 `-lineinfo`，否则无法做源码行级分析（`skills/ncu-report-skill/reference/01-workflow.md:73-86`）。这个独立 harness 只是让 NCU 能启动指定内核的驱动程序，**不会自动变成任务合同中的正确性验证器或 benchmark 评测器**。

技能建议分别采集一次完整概览和一次源码级停顿数据，并针对每个“内核、dispatch 路径、代表性工作负载”组合执行（`skills/ncu-report-skill/reference/01-workflow.md:90-115`）。

#### 输出目录与证据隔离

所有 profiling 产物放在任务仓库根目录的 `profile/` 下，不写入 `solution/` 或源码目录；每次运行建立新子目录，不能复用旧目录（`skills/ncu-report-skill/reference/00-directory-layout.md:7-32`）。标准布局是（`skills/ncu-report-skill/reference/00-directory-layout.md:61-88`）：

```text
profile/<run_name>/
  REPORT.md                 # 给人看的最终报告
  harness/                  # 实际编译的驱动源码、二进制、可选构建命令
  reports/                  # full_*.ncu-rep、source_*.ncu-rep
  analysis/                 # 指标、对比、源码热点、时间线及分析脚本副本
```

这样设计不是单纯追求整齐：harness 固定了当时编译的代码、参数和工作负载，分析文件又依赖具体的 `.ncu-rep`；分开的 run 才能避免把 v1 与 v2 的数字混在一起。A/B 对比目录只引用两次已有运行并生成对比，不重新采集、也不复制原始报告（`skills/ncu-report-skill/reference/00-directory-layout.md:99-119`）。

#### 人工判断边界

技能要求用 Python 解析报告并保存结构化结果，而不是凭肉眼扫一遍 CLI 输出。最小产物包括关键/完整指标、版本或工作负载对比、源码行停顿热点、PM 时间线和 NCU 自带规则建议（`skills/ncu-report-skill/reference/01-workflow.md:117-130`）。

诊断时要逐项检查占用率与成批调度（wave）、负载不均和尾部、指令停顿、Tensor Core 是否真正参与计算、SM（GPU 流式多处理器）时间线、内存访问，并写下具体指标值；“内存受限”四个字本身不算诊断（`skills/ncu-report-skill/reference/01-workflow.md:136-149`）。最终 `REPORT.md` 还应包含复现设置、主要数字、逐维证据、按预期收益排序的建议，以及置信度和限制（`skills/ncu-report-skill/reference/01-workflow.md:153-163`）。

NCU 的 `Est. Speedup` 是规则引擎给出的估计，不是当前候选已经实现的加速。它可以帮人和 Agent 排优先级，但修改后的候选仍须重新通过任务验证和评测，才能进入保留或晋级判断。

---

## 5. Hugging Face 导出脚本：逐段看真实实现

### 5.1 它做什么、不做什么

**代码事实**：`scripts/export_huggingface.py` 是一个“把指定 CuTe kernel 目录打成 Hugging Face kernel 包”的工具。CuTe-DSL 按仓库文档的解释，是 NVIDIA 用于编写 CUDA kernel 的 Python 语言（`docs/huggingface-export.md:3-6`）。

它**不做**以下事情：

- 不发现“最佳候选”：`--solution-dir` 和 `--entrypoint` 都由调用者明确给出；
- 不读取候选状态或晋级记录；
- 不执行任务自己的正确性验证和性能评测；
- 不上传或发布；
- 不支持把 `.cu` 等原生源文件一起交给这个 Python-only 流程。

函数 docstring 直接写着“任务验证和上传是分开的”（`scripts/export_huggingface.py:222-229`），成功提示也要求发布前验证导出包（`scripts/export_huggingface.py:320-321`）。文档另要求 Python 3.11+、外部 `kernel-builder`、`setuptools`，以及加载验证环境中的 `kernels` 包（`docs/huggingface-export.md:8-11`）。

### 5.2 CLI 参数与发布配置

CLI 只有以下参数（`scripts/export_huggingface.py:295-302`）：

| 参数 | 是否必需 | 实际含义 |
| --- | --- | --- |
| `--solution-dir` | 是 | 已选候选的源目录 |
| `--entrypoint` | 是 | 相对源目录的 Python 入口文件，可在嵌套包中 |
| `--config` | 是 | TOML 发布配置 |
| `--output` | 是 | 新输出目录；已存在则拒绝 |
| `--kernel-builder` | 否 | 外部构建器可执行文件，默认 `kernel-builder` |

`ExportConfig` 定义了 `repo_id`、`version`、`license`、`license_file`、`cuda_capabilities`、可选 `python_depends` 和 `readme_file`；依赖默认只有 `nvidia-cutlass-dsl`（`scripts/export_huggingface.py:24-31`）。

读取配置时，代码用 `tomllib` 解析；`license_file` 和 `readme_file` 按配置文件所在目录解析为绝对路径。Capabilities 和依赖若出现，必须是非空字符串组成的列表（`scripts/export_huggingface.py:38-52`）。之后还有这些实际校验（`scripts/export_huggingface.py:53-67`）：

- `repo_id` 必须匹配 `owner/name`，名称能转成合法 Python 模块名，且不能是 `class` 之类关键字；
- `version` 必须是正整数，并用 `type(...) is int` 排除了布尔值；
- 每项 CUDA capability 必须匹配数字版本形式，可带 `a` 或 `f` 后缀，列表不能为空；
- license 字符串不能为空，许可证文件必须能读取且有非空白文本。

### 5.3 源目录发现、快照与路径检查

`export_huggingface()` 先解析源目录和输出目录，检查源目录存在、输出目录尚不存在、输出不能位于源目录内部；入口不能是绝对路径，不能含 `..`，后缀必须是 `.py`（`scripts/export_huggingface.py:222-243`）。

随后在输出目录的父目录创建临时目录，再对源目录做快照。这里的“发现”就是 `rglob("*")` 递归枚举文件，并非搜索候选台账（`scripts/export_huggingface.py:244-249`）：

1. 跳过任何路径中含 `__pycache__` 的项和 `.pyc` 文件；
2. 对未被缓存规则跳过、进入快照检查的源项，拒绝符号链接；
3. 普通文件只允许 `.py` 和 `.json`，其他后缀直接报错；
4. 按相对路径排序，把原始字节写入临时快照；
5. 同时用“相对路径 + 分隔字节 + 文件内容 + 分隔字节”更新 SHA-256（`scripts/export_huggingface.py:70-90`）。

拍完快照才检查入口文件确实存在。因此源目录里的 `.cu`、`.cpp`、任意数据文件或 README 都不会被静默忽略；除明确跳过的 Python 缓存外，它们会使该导出器失败。原生 CUDA/C++ 候选需要另一套构建方式。

### 5.4 如何改造 Python 包，而不改原候选

代码把快照复制到包内的 `_solution/`，所有后续导入改写都发生在这个导出副本上（`scripts/export_huggingface.py:166-185`）。具体规则是：

- 以入口文件所在目录为本地导入根，识别该目录下的 Python 模块和子目录（`scripts/export_huggingface.py:166-172`）。
- 用 Python AST（代码语法树）找到导入语句，把指向本地模块的绝对导入改成包内相对导入；已有相对导入和非本地第三方导入保持原样。改写后再次 `ast.parse`，确认仍是合法 Python（`scripts/export_huggingface.py:104-162`）。
- `import helper.child` 这种未起别名的点分本地导入会报错；`import helper.child as local` 可以转换。`__import__(...)`、属性名为 `import_module` 或 `spec_from_file_location` 的调用也被保守拒绝，需要人工打包（`scripts/export_huggingface.py:115-153`）。
- 每个 Python 文件相对路径中的模块名都必须是合法标识符且不能是关键字；缺失的 `__init__.py` 会补建，已有文件不覆盖（`scripts/export_huggingface.py:174-191`）。
- 顶层生成的 `__init__.py` 导入入口模块，公开必需的 `run`，并通过 `hasattr` 在存在时公开 `prepare`（`scripts/export_huggingface.py:192-202`）。

许可证文件被复制为包内 `LICENSE.txt`。包目录名会把仓库名称中的 `-` 转成 `_`（`scripts/export_huggingface.py:250-255`）。原候选不是这个副本，所以不会被这些改写触碰；测试也专门比较了导出前后的源文件字节，见后文。

### 5.5 构建配置、身份摘要与外部构建器

导出器直接生成 `source/build.toml`，内容包括（`scripts/export_huggingface.py:256-270`）：

- 名称、版本、固定 `edition = 5`、license 和 `backends = ["cuda"]`；
- 普通 Python 依赖放在 `[general]`，唯独 `nvidia-cutlass-dsl` 拆到 `[general.cuda]`；
- Hugging Face `repo-id` 放在 `[general.hub]`；
- 显式 CUDA capabilities 放在 `[torch-noarch]`。

接着，代码把固定标签 `kda-export-1`、源快照 SHA-256 和这段 build 配置文本拼接，再取 SHA-256 的前 16 个十六进制字符作为 `unique_id`（`scripts/export_huggingface.py:271-274`）。这个值只绑定上述显式输入，**不是整个最终输出目录的摘要**；自定义 README 内容和许可证文件正文没有单独出现在这个公式里。

`_build()` 顺序执行三个外部命令，全部使用参数数组并设置 `check=True`，没有 shell 字符串拼接（`scripts/export_huggingface.py:205-219`）：

1. `kernel-builder create-pyproject --unique-id ... <source_dir>`；
2. 在 `source_dir` 中运行当前 Python 的 `-B setup.py build_kernel --backends=cuda`；
3. `kernel-builder hash <source_dir>`。

第一步之后、正式 build 之前，脚本读取生成项目中的 `metadata-cuda.json`，删除来源元数据中的 `provenance.kernel`，再写回；其他 provenance 字段保留（`scripts/export_huggingface.py:205-219`）。对应测试表明这是为了避免把无关的父仓库 kernel 来源带入包中，而不是自动写入 KDA 候选的父链接或验证证据（`tests/test_export_huggingface.py:268-290`）。

### 5.6 最终生成哪些文件

构建成功后，脚本把整个 `source/build/` 复制为 `hub/build/`，然后生成卡片（`scripts/export_huggingface.py:275-290`）：

- 配置了 `readme_file`：原样读取该文件；
- 未配置：生成带 `library_name: kernels`、license 和 `cuda, cute-dsl` 标签的短 README，并说明公开 `run` 与可选 `prepare`；
- 同一份文本写到 `hub/README.md` 和 `hub/build/CARD.md`。

最后把临时目录中的 `export/` 重命名为用户指定的输出目录，并返回 `<output>/hub`（`scripts/export_huggingface.py:291-292`）。按代码可直接确认的结构是：

```text
<output>/
  source/
    build.toml
    torch-ext/<包名>/
      __init__.py
      LICENSE.txt
      _solution/             # 快照、导入改写及补建的 __init__.py
    ...                      # create-pyproject / setup.py / hash 的生成物
  hub/
    README.md
    build/
      CARD.md
      ...                    # 从 source/build 整体复制
```

文档和测试中的实际构建变体路径是 `hub/build/torch-cuda/`，并包含 `metadata.json`（`docs/huggingface-export.md:52-58`）。但要分清责任：**KDA 脚本负责复制 `build/`，具体 `metadata.json` 和构建变体由外部 builder 生成，不是这段 Python 自己手写的。**

### 5.7 安全约束与仍未覆盖的边界

已经实现的防护和限制包括：

- 入口路径、配置格式、模块路径、源文件类型和符号链接检查；
- 不覆盖已有输出，输出不能放在源目录里；
- 在同级临时目录中构建，失败时由 `TemporaryDirectory` 清理，最终重命名前不暴露半成品输出（`scripts/export_huggingface.py:232-249`、`scripts/export_huggingface.py:291-292`）；
- CLI 捕获文件/值/类型/键/语法错误及外部命令失败，以状态 1 退出（`scripts/export_huggingface.py:303-321`）。

这些不等于完整安全沙箱。脚本会调用外部可执行文件和生成的 `setup.py`，没有实现资源配额或隔离环境；候选是否安全、正确、适合发布仍需另行审查。文档中的本地及远程加载示例还显式使用 `trust_remote_code=True`，不能把“成功导出”理解为“无需信任审查”（`docs/huggingface-export.md:66-80`、`docs/huggingface-export.md:91-99`）。

即使包构建成功，也仍要在目标 GPU 环境通过 `kernel.run` 跑任务的正确性用例，包括任务需要的 stream、重复调用和 graph capture 行为。`torch-cuda` 包首次使用时仍会编译 CuTe kernel，也不承诺兼容未列出的架构；测 `prepare` 返回的启动函数不等于测完整 `run`（`docs/huggingface-export.md:66-81`）。发布由单独的上传命令完成，不属于此脚本（`docs/huggingface-export.md:83-96`）。

### 5.8 测试源码实际覆盖了什么

这里说的是**测试代码写了哪些断言**，不是本文已经运行并通过这些测试。

多数导出测试使用 `fake_builder`：它不调用真实构建器，只把生成的 Python 包复制成 `build/torch-cuda` 并写一份简化元数据（`tests/test_export_huggingface.py:35-45`）。所以这些测试主要验证 KDA 的快照、打包和改写逻辑，不能单独证明与真实 `kernel-builder` 的兼容性。

| 覆盖区域 | 测试源码中的实际行为 |
| --- | --- |
| 原输入不变、同名模块隔离 | 连续导出两个都含 `helper.py` 的候选，比较源文件字节；加载后分别得到 1、2，检查 `run`、`prepare`，并确认 `sys.path` 未变（`tests/test_export_huggingface.py:58-86`） |
| 三种入口与导入根 | 覆盖 `kernel.py`、`package/kernel.py`、`package/__init__.py`（`tests/test_export_huggingface.py:89-107`） |
| 导入改写 | 覆盖混合第三方/本地导入、嵌套模块、带别名的点分导入、单行 `if` 和含中文的源码，检查绑定及周围代码（`tests/test_export_huggingface.py:110-141`） |
| 不支持的导入 | 覆盖未起别名的 `import helper.child`、`__import__`、`importlib.import_module`；没有为代码中另外检查的 `spec_from_file_location` 写参数用例（`tests/test_export_huggingface.py:144-155`） |
| 路径与源文件拒绝 | 覆盖入口缺失、`..`、绝对路径、JSON 入口、输出位于源目录、文件/目录符号链接，以及 `.cu` 源文件（`tests/test_export_huggingface.py:157-182`、`tests/test_export_huggingface.py:215-218`） |
| 缓存与 JSON | 检查 JSON 字节保留、`__pycache__` 不进入导出包（`tests/test_export_huggingface.py:185-195`） |
| 部分配置错误 | 覆盖布尔/零版本、空 capabilities、带路径穿越的 repo 名称和 Python 关键字名称（`tests/test_export_huggingface.py:198-213`） |
| 失败清理与防覆盖 | 模拟 `_build` 抛错，检查无输出和临时目录；检查已有输出不会被覆盖（`tests/test_export_huggingface.py:221-239`） |
| 卡片与依赖 | 覆盖默认/自定义卡片的一致性，以及普通依赖和 `nvidia-cutlass-dsl` 的分区（`tests/test_export_huggingface.py:241-265`） |
| 元数据来源字段 | 模拟三条构建命令，确认只删除 `provenance.kernel`，保留 builder 信息（`tests/test_export_huggingface.py:268-290`） |

最后一个 `test_real_kernel_builder_round_trip` 只有在系统找到 `kernel-builder` 时才运行，否则显式 `pytest.skip`。它检查真实构建后的加载与 `run`、CUDA 架构和依赖元数据、来源字段移除，以及每个文件摘要是否为对应文件 SHA-256 的 Base64（`tests/test_export_huggingface.py:293-314`）。

测试没有直接调用 CLI 的 `main()`，也没有测试实际上传、NCU、真实 GPU 正确性或性能。即使完整跑完测试，也仍需执行导出文档要求的目标环境复验。

---

## 6. 源码快照与本次未执行事项

### 6.1 固定快照

本次只读核对结果：

```text
KDA branch: main
KDA commit: acdd79343c5e9d0c7cb96289f26fd3f1051ce785
KernelWiki submodule: 76d27b56f804e7e7295d4c570e1e5d7eef4b0a75
ncu-report-skill submodule: d1887948c7d53690cfe6605f59c1329b8a1c6bb5
```

所读主仓库跟踪文件与指定提交一致，两个子模块工作区也未显示修改。除题目指定的核心文件外，还阅读了 `docs/huggingface-export.md`、KernelWiki 的 `README.md`、`index.md`、`CLAUDE.md`、`references/primer.md`、`references/schema.md`、`queries/by-problem.md`，以及 `THIRD_PARTY_NOTICES.md` 来核对导航和第三方边界；没有逐篇展开 KernelWiki 的内核、PR 或竞赛材料。

### 6.2 没有执行、因此不能宣称已验证的事项

- 没有运行 `pytest`，所以本文不报告测试通过率；上节只描述测试源码覆盖。
- 没有运行 Hugging Face 导出、真实 `kernel-builder`、加载、上传或发布。
- 没有运行 CUDA、NCU、benchmark 或任何 GPU 命令，也没有复现 KernelWiki 中的性能数字。
- 没有安装依赖、刷新子模块或联网核查上游资料；知识库的数量、质量门禁和截止日期均按文档自述处理。
- 没有修改 KDA 仓库；本文只新增当前中文阅读文档。

因此，最稳妥的总结是：**这个快照给出了一套“先合同与计划、再逐候选验证测量、用证据决定保留或拒绝”的通用方法；KernelWiki 和 ncu-report-skill 分别辅助查资料与看性能证据；真正可执行的第一方主线代码是边界清晰的 CuTe-DSL 导出器，而不是一个自动完成所有优化、验收和发布的统一 CUDA 调度系统。**
