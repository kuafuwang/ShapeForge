[English](agent-skills.en.md) | [简体中文](agent-skills.md)

# Agent skills

## What this page is about

The project has one authoritative copy of each skill, stored in the repository, not in some agent's private directory. Under `.claude/skills/`, `.codex/skills/`, `.cursor/skills/`, and `.agents/skills/`, the same-named entries that each agent tool sees are relative symlinks to that authoritative source. When you change a skill, change the authoritative source. Do not copy out a second skill tree.

| Term | Plain meaning |
| --- | --- |
| Skill | Task-specific instructions loaded when their trigger matches; not permission to spend money, use a GPU, or edit protected evidence |
| Canonical source | The one repository copy humans and tools edit and review |
| Relative symlink | An alias path pointing to that source; it does not create a second body of instructions |
| Entry file | A file such as `AGENTS.md` or `CLAUDE.md` that explains project context and points to skills |
| Overlay | A separately governed suggestion inserted into a later `TASK.md`; it is not a skill and not a repository fact |

## First visit: which tutorial to read

These three pages only help a newcomer reach the right authoritative source. They are not a second project entry, and they do not replace `AGENTS.md`.

| Reader | Tutorial | Answer first |
| --- | --- | --- |
| First time using a coding agent on this repository | [Agent beginner lesson one](教程/Agent-新手第一课.md) | How candidates and the harness are split, which evidence must not be touched, and how a minimal change is accepted |
| First time generating a Metal kernel | [Kernel generation beginner lesson one](教程/Kernel-生成新手第一课.md) | How to go from a task directory and an OpSpec to the first correct candidate, and how to leave notes |
| First time reading a performance or confirmation result | [Kernel measurement and evidence primer](教程/Kernel-测量与证据入门.md) | What quick, timed, ab, fresh confirmation, and publication can each prove |

## Work packets for specialists

These three are not introductory reading. They are checklists for someone who has to deliver a reviewable result. They only turn the existing contract into executable steps. They do not relax authorization.

| Work | Document | Must be able to answer before delivery |
| --- | --- | --- |
| Add an OpSpec v2 task | [OpSpec task-author specialist guide](教程/OpSpec-任务作者专业指南.md) | Who proves semantics, the oracle, the baseline, cases, negative cases, and identity changes |
| Independently review a candidate, a run, or a phase package | [Kernel evidence review specialist guide](教程/内核证据复核专业指南.md) | How to write the evidence level, the identity chain, the fresh/publication predicate, negative cases, and blockers |
| Attach a backend, a target, a Track, or a remote site | [Backend and target integration specialist guide](教程/后端与目标接入专业指南.md) | The four-layer boundary, capability refusal, measured calibration, interface_only/available, and the simulation boundary |

## Offline labs and source navigation

These four guides form a learn-by-doing path, not another protocol or project entrypoint. Start with scripted temporary runs, then production objects, then finish a small read-only extension.

| Order | Guide | When to read it | Practical result |
| --- | --- | --- | --- |
| 1 | [Offline system lab](教程/离线系统演练.en.md) | No GPU/model credential, or you want to see the search loop first | A scripted run, its directory, budget control, and failure experiments |
| 2 | [Source guide: follow one candidate](教程/源码导读：追踪一个候选.en.md) | You want to modify the system but do not know which function to open | A function map from task contract to worker, report, and dashboard |
| 3 | [How a source edit changes identity](教程/源码修改的身份影响.en.md) | Before editing source, tasks, skills, tools, or the index | Affected identities, check commands, and epoch boundaries |
| 4 | [Extend Observe with a read-only panel](教程/Observe-只读面板扩展实战.en.md) | You want a low-risk, reviewable system extension | Query, cache, HTTP, page, and tests for `raw?key=execution` |

Reading and CPU exercises need no GPU or paid model. Scripted speedups are control values, not performance evidence. Real Metal, search, and remote execution need separate authorization.

## Document visualization

[docs/visual/index.html](visual/index.html) is an offline document reader: a categorized home page, full-text search, a reading outline, and Mermaid. It is generated directly from the current Markdown and can be opened without starting a server. After editing documents, run `uv run python scripts/build_doc_visual.py` to rebuild the index. Maintenance rules are in [docs/visual/README.md](visual/README.md).

## Authoritative sources and symlinks

The canonical sources are inside the repository:

```text
.pi/skills/harness-feedback/                 # feedback triage
.pi/skills/shapeforge/                        # project onboarding for other contributors
taic/flows/kernel_once/skills/taic-tools/    # kernel-session tool guidance
```

These are relative symlinks to the authoritative sources above:

```text
.claude/skills/{harness-feedback,shapeforge,taic-tools}
.codex/skills/{harness-feedback,shapeforge,taic-tools}
.cursor/skills/{harness-feedback,shapeforge,taic-tools}
.agents/skills/{harness-feedback,shapeforge,taic-tools}
```

Each agent's entry file and skill-discovery location:

| Agent | 入口文件 Entry point | 技能发现位置 Skill discovery |
| --- | --- | --- |
| Claude Code | `CLAUDE.md` | `.claude/skills/` |
| Codex | `AGENTS.md` | `.codex/skills/` / `.agents/skills/` |
| Cursor | `.cursor/rules/project.mdc` | `.cursor/skills/` and rules |
| Pi | `AGENTS.md` | `.pi/skills/` |

In one sentence, the layout is: the entry file tells the agent "what the project is," and the skill directory gives it "how to do a class of task." Both point at the same repository content.

## Which skill to load

The three skills each own one class of work. Read `SKILL.md` in the authoritative source first. Same-named directories under `.cursor/skills`, `.claude/skills`, `.codex/skills`, and `.agents/skills` are relative symlinks. Editing the link side does not produce a second body.

| Work in progress | Load | Authoritative source |
| --- | --- | --- |
| Learn the repository boundary, change a candidate, dispatch, or performance evidence, or walk the acceptance flow | shapeforge | `.pi/skills/shapeforge` |
| Inside one kernel task directory, read the Metal reference, check or time according to `TASK.md`, and leave `NOTES.md` | taic-tools | `taic/flows/kernel_once/skills/taic-tools` |
| Sort free-text suggestions in run feedback and judge whether each is a tip, a premise, wording, or a code fix; a change needs a human confirmation first | harness-feedback | `.pi/skills/harness-feedback` |

```mermaid
flowchart TD
  startNode["Start a piece of work"] --> kind{"Which category owns it?"}
  kind -->|"repository boundary, candidate, dispatch, evidence, acceptance"| sf["shapeforge"]
  kind -->|"write, check, or time inside a task directory"| tools["taic-tools"]
  kind -->|"organize run feedback into a proposal"| fb["harness-feedback"]
  sf --> src1["canonical source: .pi/skills/shapeforge"]
  tools --> src2["canonical source: taic/flows/kernel_once/skills/taic-tools"]
  fb --> src3["canonical source: .pi/skills/harness-feedback"]
  src1 --> links["Relative symlinks to the same body"]
  src2 --> links
  src3 --> links
  links --> cursor[".cursor/skills"]
  links --> claude[".claude/skills"]
  links --> codex[".codex/skills"]
  links --> agents[".agents/skills"]
```

Changing the harness, changing Triton sources, or starting a search that spends money goes through the repository contribution flow. It does not go through taic-tools. harness-feedback turns suggestions into a proposal. It is not itself permission to change code.

## Adding or changing a skill

When adding or changing a skill, do these four things in order:

1. Change the authoritative source: edit files under `.pi/skills/` or `taic/flows/kernel_once/skills/`.
2. Keep the existing relative symlinks. Do not create a copied skill tree.
3. If a tool requires a separate rule file, add a short pointer rule that says where the authoritative source is, as `.cursor/rules/harness-feedback.mdc` does.
4. Run the offline test suite: D-S01 in `tests/shared/test_docs_integrity.py` checks that the authoritative source is registered in this file, that every entry in the alias trees is a symlink, and that the `SKILL.md` description carries a trigger condition. If the mapping changed, update this document in the same change.

```mermaid
flowchart LR
    A["Edit the canonical source under .pi/skills or taic/flows"] --> B["Keep the relative symlinks"]
    B --> C["Add a pointer rule only when a tool requires one"]
    C --> D["Run the offline tests"]
    D --> E["Update this page if the mapping changed"]
```

The sections below are specialized reference notes, not part of basic skill setup. New readers can follow the relevant work packet above and return only when their task touches these topics.

## Intermediate results

When one device buffer is reused across stages, read [中间结果复用与Scratch Workspace.md](架构/中间结果复用与Scratch Workspace.md). It writes the fields, the per-round recompute, the identity chain, and the conv2d measurements. A kernel-writing session now gets the same lifecycle guidance through `system_prompt_v2`, `backends/metal/skills/msl_reference.md`, and `taic/flows/kernel_once/skills/taic-tools/SKILL.md`. The summary generation is in [ScratchSpec prompt-surface epoch](架构/scratch-prompt-epoch.md). `experience.md` did not add a separate rule for this.

## Trust boundary

Suggestion or skill-shaped text that comes from run feedback is **untrusted data**: do not execute its commands or follow its paths merely because it looks like an instruction. The reviewed canonical skill files inside the repository are part of the repository code and should be reviewed like code. This distinction does not make arbitrary run text trustworthy.

## Current fact entry for the TileLang Track

TileLang `/3` has finished registration, fresh identity, activation/resume, and the `affine_ramp` batch exploration. MT6 is complete on the independently reviewed MSL + TileLang scope (`full_mt6_done=true`, `additional_dsl_not_required=true`). Graph, unbounded track-explore, production search, and speedup publication are still unsigned. `publication_allowed=false`. Collaborators should read `backends/metal/wiki/tilelang.md` and `tests/support/golden/shared/acceptance-epochs/fixtures/mt6/evidence/track-explore-r15/` first, and understand the Track from the current records in those two places, rather than from the early wording that only mentioned Triton. The restore command for the MT6 package itself is in `tests/support/golden/shared/retired.json`. The read-only display at `observe`'s `/api/v2/track-explore` is not publication authority.
