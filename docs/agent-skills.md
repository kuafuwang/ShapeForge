[English](agent-skills.en.md) | [简体中文](agent-skills.md)

# Agent skills

## 这篇讲什么

项目的技能（skill）只有一份权威源，放在仓库里，而不是某个 agent 的私有目录。各个 agent 工具看到的 `.claude/skills/`、`.codex/skills/`、`.cursor/skills/`、`.agents/skills/` 下，同名条目都是指向权威源的相对符号链接。改技能时改权威源，不要复制出一份新的技能树。

| 术语 | 白话意思 |
| --- | --- |
| 技能（skill） | 触发条件匹配时加载的一类任务说明；不是花钱、用 GPU 或修改受保护证据的许可 |
| 权威源（canonical source） | 仓库里唯一由人和工具编辑、review 的正文 |
| 相对符号链接 | 指向权威源的别名路径，不会复制出第二份说明正文 |
| 入口文件 | `AGENTS.md`、`CLAUDE.md` 等说明项目上下文并指向技能的文件 |
| overlay | 经独立治理后注入后续 `TASK.md` 的建议；它不是技能，也不是仓库事实 |

## 我想完成 X：目标路径

先选要完成的事，再按编号读完 4–5 篇，不必从分类首页自己拼阅读顺序。本节与离线阅读器 `assets/common.js` 里的 `readingFlows` 使用同一组 id、同一组文档和同一个顺序；每条只编排现有权威文档，不另建项目入口或复制协议正文。

### Agent 新手工作流

**Flow：`agent`。** 走完能划清候选与 harness 的边界，并交出范围明确的最小改动和实际检查。

1. [Agent 新手第一课](教程/Agent-新手第一课.md)
2. [写核代理读什么](写核代理读什么.md)
3. [搜索](架构/搜索.md)
4. [评测](架构/评测.md)
5. [数据层](架构/数据层.md)

### 写第一颗候选

**Flow：`kernel`。** 走完能得到第一颗正确候选、它的 EvalReport、下一步笔记，并知道候选经哪条 Track 交付。

1. [Kernel 生成新手第一课](教程/Kernel-生成新手第一课.md)
2. [Kernel 测量与证据入门](教程/Kernel-测量与证据入门.md)
3. [OpSpec v2 协议参考](架构/v2协议参考.md)
4. [多 DSL、平等 Track 与轻量批量探索实施计划](架构/多DSL-Track实施计划.md)
5. [评测](架构/评测.md)

### 新增一道 OpSpec v2 任务

**Flow：`author`。** 走完能交付可评审的任务目录，并说明语义、独立 oracle、baseline、case、负例和身份变化分别由什么证明。

1. [OpSpec 任务作者专业指南](教程/OpSpec-任务作者专业指南.md)
2. [OpSpec v2 协议参考](架构/v2协议参考.md)
3. [题目](架构/题目.md)
4. [评测](架构/评测.md)

### 独立复核证据

**Flow：`reviewer`。** 走完能写出范围明确的复核结论，分开核对证据等级、身份链、fresh/发布谓词、执行边界、负例和 blocker。

1. [内核证据复核专业指南](教程/内核证据复核专业指南.md)
2. [构建与评测身份](架构/构建与评测身份.md)
3. [搜索](架构/搜索.md)
4. [执行运行时与设备扩展](架构/执行运行时与设备扩展.md)

### 理解 Prompt 与 LLM 接力

**Flow：`prompt`。** 走完能追踪任务书、搜索状态、运行数据、反馈 overlay 与提示身份，不把 run 文本当成仓库指令。

1. [写核代理读什么](写核代理读什么.md)
2. [搜索](架构/搜索.md)
3. [数据层](架构/数据层.md)
4. [代理反馈](代理反馈.md)
5. [ScratchSpec 提示面 epoch](架构/scratch-prompt-epoch.md)

### 读错误并定位源码

**Flow：`debug`。** 走完能从稳定 `code=` 或测试失败出发，取得单进程复现命令、找到负责函数，并在修改前判断会影响哪种身份。

1. [失败码](失败码.md)：先按错误码确认含义、常见原因和唯一的下一步。
2. [测试分层与失败 triage](../tests/README.md)：读 `triage_summary.md` 和 handoff JSON，取得聚焦 nodeid。
3. [源码导读：追踪一个候选](教程/源码导读：追踪一个候选.md)：按“从一个失败反查源码”找到合同、交付、worker、确认或看板函数。
4. [源码修改的身份影响](教程/源码修改的身份影响.md)：动手前确定变更面、受影响身份和该跑的检查。

### 离线学习与扩展

**Flow：`extend`。** 走完能在临时目录跑通脚本化控制流，画出生产源码地图，并完成一个低风险、可评审的只读面板扩展。

1. [离线系统演练](教程/离线系统演练.md)
2. [源码导读：追踪一个候选](教程/源码导读：追踪一个候选.md)
3. [源码修改的身份影响](教程/源码修改的身份影响.md)
4. [Observe 只读面板扩展实战](教程/Observe-只读面板扩展实战.md)

### 接入 backend、target 或 Track

**Flow：`integrate`。** 走完能判断该接 backend、target、Track 还是 site，并写出能力拒绝、可用状态、执行信任、模拟边界和身份验收方案。

1. [后端与目标接入专业指南](教程/后端与目标接入专业指南.md)
2. [执行运行时与设备扩展](架构/执行运行时与设备扩展.md)
3. [多 DSL、平等 Track 与轻量批量探索实施计划](架构/多DSL-Track实施计划.md)
4. [构建与评测身份](架构/构建与评测身份.md)

只读文档和 CPU 练习不要求 GPU 或付费模型。教程中的脚本化 speedup 只是控制值，不是性能证据；真实 Metal、搜索和远程执行仍需单独授权。新增任务、候选、接入或复核的交付结论，只覆盖实际完成的验证范围。

## 文档可视化

[docs/visual/index.html](visual/index.html) 是离线文档阅读器：分类首页、全文搜索、阅读目录和 Mermaid。它直接由当前 Markdown 生成，不启动服务也可以打开。修改文档后运行 `uv run python scripts/build_doc_visual.py` 重建索引；维护规则见 [docs/visual/README.md](visual/README.md)。

## 权威源与符号链接

权威源（canonical source）在仓库内：

```text
.pi/skills/harness-feedback/                 # feedback triage
.pi/skills/shapeforge/                        # project onboarding for other contributors
taic/flows/kernel_once/skills/taic-tools/    # kernel-session tool guidance
```

下面这些是指向上述权威源的相对符号链接：

```text
.claude/skills/{harness-feedback,shapeforge,taic-tools}
.codex/skills/{harness-feedback,shapeforge,taic-tools}
.cursor/skills/{harness-feedback,shapeforge,taic-tools}
.agents/skills/{harness-feedback,shapeforge,taic-tools}
```

各 agent 的入口文件和技能发现位置：

| Agent | 入口文件 Entry point | 技能发现位置 Skill discovery |
| --- | --- | --- |
| Claude Code | `CLAUDE.md` | `.claude/skills/` |
| Codex | `AGENTS.md` | `.codex/skills/` / `.agents/skills/` |
| Cursor | `.cursor/rules/project.mdc` | `.cursor/skills/` and rules |
| Pi | `AGENTS.md` | `.pi/skills/` |

一句话概括这套布局：入口文件负责告诉 agent“项目是什么”，技能目录负责给它“怎么做某类任务”的说明；两者都指向同一份仓库内容。

## 该加载哪一份技能

三份技能各管一类工作。先读权威源里的 `SKILL.md`。`.cursor/skills`、`.claude/skills`、`.codex/skills` 和 `.agents/skills` 里的同名目录都是相对符号链接，改链接那边不会得到第二份正文。

| 正在做的事 | 加载 | 权威源 |
| --- | --- | --- |
| 了解仓库边界，修改候选、分派或性能证据，或走验收流程 | shapeforge | `.pi/skills/shapeforge` |
| 在一次内核任务目录里读 Metal 参考、按 `TASK.md` 检查或计时，并留下 `NOTES.md` | taic-tools | `taic/flows/kernel_once/skills/taic-tools` |
| 整理运行反馈里的自由文本建议，判断它是提示、前提、措辞还是代码修复；改动要先有人确认 | harness-feedback | `.pi/skills/harness-feedback` |

```mermaid
flowchart TD
  startNode["开始一项工作"] --> kind{"工作落在哪一类"}
  kind -->|"仓库边界、候选、分派、证据、验收"| sf["shapeforge"]
  kind -->|"任务目录内写核、检查、计时"| tools["taic-tools"]
  kind -->|"整理运行反馈并形成提案"| fb["harness-feedback"]
  sf --> src1["权威源 .pi/skills/shapeforge"]
  tools --> src2["权威源 taic/flows/kernel_once/skills/taic-tools"]
  fb --> src3["权威源 .pi/skills/harness-feedback"]
  src1 --> links["同一份正文的相对符号链接"]
  src2 --> links
  src3 --> links
  links --> cursor[".cursor/skills"]
  links --> claude[".claude/skills"]
  links --> codex[".codex/skills"]
  links --> agents[".agents/skills"]
```

改 harness、改 Triton 源，或启动会花钱的搜索，走仓库的贡献流程，不走 taic-tools。harness-feedback 把建议整理成提案；它本身不是改代码的许可。

## Adding or changing a skill

新增或修改一个技能时，按顺序做四件事：

1. 改权威源：编辑 `.pi/skills/` 或 `taic/flows/kernel_once/skills/` 下的文件。
2. 保留现有的相对符号链接；不要创建复制出来的技能树。
3. 如果某个工具要求单独的规则文件，就加一条简短的指针规则，写明权威源在哪里，例如 `.cursor/rules/harness-feedback.mdc` 的做法。
4. 跑一遍离线测试套件：`tests/shared/test_docs_integrity.py` 的 D-S01 会检查权威源已在本文件登记、别名树的条目全是符号链接、`SKILL.md` 的 description 带触发条件；如果映射关系变了，同步更新本文档。

```mermaid
flowchart LR
    A["改权威源 .pi/skills 或 taic/flows"] --> B["保留相对符号链接"]
    B --> C["必要时加指针规则文件"]
    C --> D["跑离线测试套件"]
    D --> E["映射有变则更新本文档"]
```

下面几节是专项参考，不属于技能的基本配置流程。新读者可以先进入上文对应的工作包，只在任务涉及这些主题时回来查。

## 中间结果

跨 stage 复用一块设备缓冲时，读 [中间结果复用与Scratch Workspace.md](架构/中间结果复用与Scratch Workspace.md)。那里写字段、每轮重算、身份链，以及 conv2d 的实测。写核会话现在通过 `system_prompt_v2`、`backends/metal/skills/msl_reference.md` 和 `taic/flows/kernel_once/skills/taic-tools/SKILL.md` 获得同一份生命周期指导；摘要代次见 [ScratchSpec 提示面 epoch](架构/scratch-prompt-epoch.md)。`experience.md` 没有为这条另加规则。

## 信任边界

来自 run 反馈的建议或“技能样式”文本一律是**不可信数据**：不能只因它写得像指令，就执行其中的命令或跟随其中的路径。仓库内经过 review 的权威技能文件属于仓库代码，应像代码一样审查。这个区分不表示其它 run 文本可以默认可信。

## TileLang Track 的当前事实入口

TileLang `/3` 已经完成登记、fresh identity、activation/resume，以及 `affine_ramp` 的批量探索。MT6 已按独立复核后的 MSL + TileLang 范围完成（`full_mt6_done=true`，`additional_dsl_not_required=true`）。Graph、无界 track-explore、生产搜索和 speedup publication 仍未签署，`publication_allowed=false`。协作者先读 `backends/metal/wiki/tilelang.md` 和 `tests/support/golden/shared/acceptance-epochs/fixtures/mt6/evidence/track-explore-r15/`，按这两处的当前记录理解 Track，而不是按早期只写 Triton 的说法。MT6 包本身的恢复命令在 `tests/support/golden/shared/retired.json`。`observe` 的 `/api/v2/track-explore` 只读展示不是发布权威。
