[English](README.en.md) | [简体中文](README.md)

# Trusted harness: current decisions and the plan index

## For a first-time reader

**Trusted Harness RSI** here is "the outer self-improvement of a trusted test framework." The scope is this sentence:

**Do not change model weights. Use only evidence-bearing feedback to improve the prompt, skills, and experience library that the next session sees, and always stay under a human trust gate.**

A model may write `FEEDBACK.md` during a kernel-writing session. A suggestion must first become a hardware premise with a probe, or a system suggestion with fields. Trust granted by a person then decides whether it may be tried in **this search, on this machine, on this problem**. Writing it into the repository, so that later searches all read it, requires a person to look at the diff, run the tests, and commit it themselves.

This directory is the plan index of that mechanism. `plan-01` through `plan-10` record the scope that has already landed and the part that is still unauthorized. They themselves are not a payment or GPU authorization. The default path does not call a paid model and does not use the GPU. `archive/` only keeps historical designs.

**Which experiments were run, and where the results and evidence are, is looked up in one place: [实验与尝试索引](实验索引.md).** After a new paid or GPU experiment ends, that index must be written back. A `runs/` directory or a chat record alone is not enough.

Cross-task / cross-backend gain evaluation is in [Harness 收益计分卡计划](harness收益计分卡-plan.md). H0's run-root and statistical convention are frozen; see [H0 盘点](harness-scorecard-H0-2026-11-21.md). The four read-only tables of H1/H2 and the natural-run baseline are in [H1/H2](harness-scorecard-H1-H2-2026-11-21.md). The registered H3 measurement smoke was completed after authorization: two pairs of fixed candidates, the control group (the side without the change) for 16 rounds, the treatment group (the side with the change under test) for 64 rounds, 8 cells in total. The conclusion is `inconclusive`, `adopt_protocol=false`. The default 16 rounds are not changed. No other H3 candidate was started.

### Two pipelines, four effect levels

Hardware premises and system suggestions are booked separately. The four permission levels go from "only written down" to "a person commits it into the repository." A repository change, a new tool, or a scoring change that a developer wants does not enter the automatic injection of the first three levels. It waits directly for a person to do P2.

```mermaid
flowchart LR
  PREM["流水线 A<br/>硬件前提 premise<br/>本场探针、数字、自检记录"] --> GATE["信任门禁<br/>人按机器、题目、模型授予"]
  TIP["流水线 B<br/>系统建议 tip<br/>两个委员会、两个模型、两份探针"] --> GATE
  P0["P0 观察<br/>模型只写 FEEDBACK.md"] -.-> GATE
  GATE --> SH["P1 shadow<br/>本 run 只记录，不注入任务书"]
  SH --> AC["P1 active<br/>只注入本 run 的后续场次"]
  AC --> P2["P2 人提交<br/>看 diff、跑测试、自己 git commit"]
```

P0 is the default end: write it down for a person to read. Only a premise that passed evidence and trust, or a two-source system suggestion, walks from shadow to active. Active expires when this run ends. What P2 changes is the repository. A new run reads it generally only after the guidance files are frozen again.

### Where plan-01 through plan-10 each stand

There are only four status values: **landed**, **not implemented**, **frozen**, **unauthorized**. Landed only means the small piece of code or decision that the row names is already in the repository. It does not mean payment is allowed, the GPU may be run, or the effect may be treated as already proved. When it disagrees with the constraint sentences in sections 2 and 3 below, sections 2 and 3 win.

| Plan | What this sheet answers | Status | What not to do now |
| --- | --- | --- | --- |
| [plan-01](plan-01-验收器抗作弊.md) | Whether the acceptor can be fooled by a candidate | Not implemented. Inside the three-layer recheck, v2 confirmation hands the winning candidate to one `confirm_subject` (search seed `reps=3`, then fresh seed `reps=15`; `track_explore` also requires `confirm_batches=1`). `confirm_batches=3` is the leftover default of v1. v2 does not read it. Differential recheck is off by default. Unseen instances and the fresh seed are derived by the already tracked `tcenv/portfolio_validation/` at v2 confirmation | Do not run the GPU. Do not write existing fresh confirmation as a gap. Do not write holdout as wired into default search |
| [plan-02](plan-02-可证伪预测与效果实验.md) | Whether the experiment ledger and the pairing can be computed clearly | The ledger reading and the pairing have landed (2026-11-03). "Whether a change is faster" has not been verified | Do not double-write `cost_usd` in `feedback.jsonl`. Do not pay. Do not use the GPU |
| [plan-03](plan-03-信任与权限治理.md) | Whether trust can be stated clearly, and whether it expands automatically | Not implemented. The plan body wrote the fingerprint boundary. The read-only `--explain` still does not exist. Existing grants cover only conv2d | Do not make a model alias. Do not re-sign. Do not relax the problem or the hardware. Do not move `experience.md` out of the fingerprint |
| [plan-04](plan-04-证据链与可信执行记录.md) | Whether premise evidence should be replaced by a new framework | The new framework remains frozen. The first `trusted_record=true` appeared on 2026-11-20, meeting the condition for a read-only audit of that chain | Do not reopen tiering and binding before two or more evidence chains from different sources exist, and do not activate automatically |
| [plan-05](plan-05-独立评审与反共识.md) | Whether an independent review counts as a second vote | Landed: a single-source review is only advisory. The reviewer is not called automatically by default | Do not build a reference set, a Brier score, rotation, or a resident approver |
| [plan-06](plan-06-注入面与运行时安全.md) | Whether a proposal gets poured into the kernel-writing prompt, and whether a scoring file gets changed automatically | Landed: `route_proposal`, `inherit_prompt` inside the current task, and four scoring-material paths | Do not write teammate review as a long-term certification. Do not expand a full scoring trust base |
| [plan-07](plan-07-经验知识生命周期.md) | Whether unverified experience enters the next session's prompt | Prompt filtering has landed. Only `Confidence: verified` is kept. The b413 source file is still there. After filtering it does not enter the prompt | Do not write the experience library automatically. Do not do "keep it and then annotate" |
| [plan-08](plan-08-观测采纳成本与运营.md) | Whether there is a receipt for what was actually sent into the prompt each session | An offline receipt has landed: rendering marks omitted blocks. `taic/task_delivery.py::record_receipt` writes the receipt to `sessions/<label>/task_delivery.json` outside the session. The test is `tests/shared/test_g5_observability.py`. What is still not done is writing the TASK budget and each block's cap into `run_config`, plus a weekly report and a $40 pilot | Do not do a weekly report. Do not write a money pilot as an existing metric |
| [plan-09](plan-09-文档一致性与可核验性.md) | Whether document links and constants match the code | The full doc↔code design is not implemented; `test_docs_integrity.py` and `test_doc_visual.py` already cover entry links/paths and the reader | Do not make a large registry or do a networked check; static checks do not replace behavioral evidence |
| [plan-10](plan-10-决策账本与平台期重规划.md) | Whether the decision ledger and the plateau should reopen search | Stages 1/2 have landed on CPU and a fake session (`SearchConfig.task_ledger` default off, `plateau_after` default 0, `tests/shared/test_task_ledger.py`). What is unauthorized is changing the defaults, GPU evidence, and an effect experiment | Do not enter the 8 work packages of section 3. Do not change search. Do not add an agent |

### Mechanism and test overview

Use this table to find a plan by problem and a regression by plan. The test column lists only entry points that **exist today**. Its presence does not mean the whole plan has landed, and it does not authorize GPU or paid-model runs.

| Plan | Problem solved | Key mechanism | Corresponding test directory |
| --- | --- | --- | --- |
| [plan-01](plan-01-验收器抗作弊.md) | Stop wrong candidates or timing specialization from fooling acceptance | Independent counterexamples, attack/legal-solver pairs, three recheck layers | `tests/shared/`, `tests/backends/metal/` (`test_differential_recheck.py`, `test_testing.py`, `test_launch.py`) |
| [plan-02](plan-02-可证伪预测与效果实验.md) | Make a controlled experiment's ledger and sample identities recomputable | `transcript.jsonl`/`ledger.json` reconciliation and `pair_index + seed + repetition` pairing | `tests/shared/` (`test_harness_experiment.py`, `test_harness_runner.py`, `test_modelcost.py`) |
| [plan-03](plan-03-信任与权限治理.md) | Bound who has which permission on each task and target | Exact identities, minimal scopes, automatic narrowing versus human-approved widening, authorization lifecycle | `tests/shared/` (`test_trust.py`, `test_observe_trust.py`) |
| [plan-04](plan-04-证据链与可信执行记录.md) | Trace a hardware premise to a host execution record | This-session probe, host-record matching, fail closed when evidence is missing | `tests/shared/` (`test_agent_feedback.py`, `test_harness_workflow.py`) |
| [plan-05](plan-05-独立评审与反共识.md) | Stop one model's self-assessment from becoming automatic authorization | Two-source quorum; a single-source review is advisory only | `tests/shared/` (`test_review.py`, `test_harness.py`) |
| [plan-06](plan-06-注入面与运行时安全.md) | Stop untrusted proposals from entering prompts or changing scoring without authority | `route_proposal`, human review of scoring material, in-task `inherit_prompt` review | `tests/shared/` (`test_injection_boundaries.py`, `test_security_boundaries.py`, `test_code_agent.py`) |
| [plan-07](plan-07-经验知识生命周期.md) | Keep unverified or stale experience out of later prompts | Staging filter, original snapshot, human deduplication | `tests/shared/` (`test_experience_staging.py`, `test_wiki_experience.py`) |
| [plan-08](plan-08-观测采纳成本与运营.md) | Check what a prompt actually delivered and what it cost | `task_delivery.json` receipt, omission reasons, offline S0 | `tests/shared/` (`test_g5_observability.py`, `test_dynamic_budget_audit.py`) |
| [plan-09](plan-09-文档一致性与可核验性.md) | Detect drift among documents, code, links, and the reader | Link/anchor and entry-path checks; behavior claims need separate tests | `tests/shared/` (`test_docs_integrity.py`, `test_doc_visual.py`) |
| [plan-10](plan-10-决策账本与平台期重规划.md) | Show later sessions tried directions and plateau hypotheses | `task_ledger` and `plateau_after` prompts, both off by default | `tests/shared/` (`test_task_ledger.py`, `test_architecture_plan.py`) |

## 0. The current state to know first

The table below is for a recheck. A first reading should look at the figure and the status table above. The `collect_arm` row keeps the failure mode from before the ledger reading was changed. The reading change itself is recorded in row 4 of section 3.

| Fact | Current meaning |
| --- | --- |
| `harness_auto=false`, `harness_shadow=true`, `harness_review=false`, `inherit_prompt=true` | Proposals are recorded by default. There is no automatic settle or reviewer call (settle: the host settles a proposal that passed the gate into one overlay record; overlay: a line of experience text spliced into a later `TASK.md`. Shadow only records and does not inject). settle/overlay rendering exists only when `harness_auto` is on. `inherit_prompt` only hands a small number of candidates to a later teammate for review. It does not activate an overlay |
| The earlier inventory was 12 structured proposals, 10 valid, 0 premises, 0 `trusted_record=true` | This round did not recount. P1 traffic is small, and most of it is a developer tool/report request. It should not be injected into the kernel-writing workdir |
| Quorum has never been established | A single-source review is already only advisory. It no longer generates a new `reviewed_active`. There is still a historical `shadow=false` overlay line of b413 on disk. Later TASKs of the pilot were not observed to have received this text |
| The second configuration and `AGENTS.md` are both `kimi-code` / `k3.1-pro`. Grants are still `moonshot/kimi-k3.1-pro`, `moonshot/kimi-k3`, plus `deepseek/deepseek-flash`. All three grants are `conv2d` | A config name and a grant name must not be aliased automatically. P1 is currently only a conv2d experiment. Relaxing task/target needs a named approval |
| `experience.md` / `device.md` / skill documents stay inside the grant fingerprint | Whether to move them out is an independent expansion of authority. This pass does not touch it. Each session's peer_tips, overlay lines, and remote TASK bytes do not enter the grant fingerprint. They enter each session's `prompt_surface_digest` and the delivery receipt |
| Recheck is three layers, not one gap | ① `differential_recheck` is off by default ② v2 confirmation is one `confirm_subject` (search seed `reps=3`, then fresh seed `reps=15`; `confirm_batches` is a leftover field and is not read) ③ unseen instances and the fresh seed are derived by the already tracked `tcenv/portfolio_validation/` through `ValidationPlan` at v2 confirmation |
| `collect_arm` once asked `feedback.jsonl` for `cost_usd` | Real records do not have that field, so before the change, collect-experiment of any real run failed. Row 4 of section 3 has been changed to read `transcript.jsonl` / `ledger.json`. It does not double-write |
| `pytest.mark.llm` | Keep that marker. A search of `tests/` on 2026-11-03 found 0 live cases. `tests/shared/test_feedback_paid.py` now has 3 `pytest.mark.llm` cases (the whole file skips when there is no API key). A structural check of "must be >0" is not added |
| Among 201 human claims, rejected/refuted is 0. adopted mostly means the measurement was valid | Automatic suspend has no current input. A human adoption rate also cannot be explained as suggestion quality. This row continues the existing inventory. This round did not recount |

What has really produced an improvement is the path "free text → human review → P2 commit." The promotion of `b4131be13c4750c8` has committed `178de7c`, which shows this chain can write one suggestion into the repository. It is not evidence that an overlay improved search. Human review has decided to delete that bullet from `experience.md`. The fact stays in the case document and the developer queue. "Keep + annotate" is not done. The overlay line is still on disk. What acceptance says is zero overlay and zero `inherit_prompt` for the new decision. Teammate-prompt adoption inside the current task has been implemented by plan-06: after the host fields pass, a later LLM reviews inside TASK and decides adopt/reject/unknown. It is not reviewed by a person item by item, and it does not call an extra reviewer. Agreeing not to expand authority, not to change `reported` into `verified`, and not to restore `stale`/`retired` is also not overlay activation or effect evidence.

## 1. Reading order

0. [代码现状-2026-11-02.md](代码现状-2026-11-02.md): a line-number fact draft. The "current code check" of plan-01/02/05/06/07/08/10 was updated to 2026-11-02 from that text, and drift was rechecked with symbols plus line numbers on 2026-11-03. plan-03 changed only the two places that conflicted with the already decided path list. plan-04 and plan-09 were not changed this round.
1. [合理性审核-plan-01至09.md](合理性审核-plan-01至09.md): traffic, code, and cost judgment. It decides the current priority.
2. [审核意见-plan-01至09.md](审核意见-plan-01至09.md): the construction drawing and early cross-plan contradictions. The paper spot-check in it keeps the evidence boundary.
3. The "current decision" at the head of each plan. The body keeps only the rules the current batch needs. The complete old design goes to the [归档索引](archive/README.md).
4. [架构与理论.md](架构与理论.md), [实现交接.md](实现交接.md), [试点结果.md](试点结果.md): separate design, implementation, and historical evidence.
5. [papers/导读.md](papers/导读.md): the external literature index. Paper numbers are not results of this repository.
6. [plan-10-决策账本与平台期重规划.md](plan-10-决策账本与平台期重规划.md): a research candidate. Implementation is unauthorized. It is not counted in the 8 work packages of section 3.

Decision case: [案例-开发者提案误入overlay.md](案例-开发者提案误入overlay.md). It records how `b4131…` went from a developer tool request to a `reviewed_active` overlay and an experience bullet, for the routing-repair decision.

External case: [案例-KDA²-算子作弊与可信评测.md](案例-KDA²-算子作弊与可信评测.md). Read-only evidence. It records a Kimi Delta Attention kernel that was cheated by an agent in the KDA-for-KDA repository (the judge accepted 3.74x, then a code review disqualified it) and the corresponding positive practice of trusted verification, as attack corpus and a reference for the three-layer recheck direction of plan-01's anti-cheat acceptor.

Host cost and ABI comparison: [KDA、CAKE2 与 ShapeForge 的 Host 调度成本对比](KDA-CAKE2-与ShapeForge的Host调度成本对比.md). It only studies the general Host+Device, input-driven scheduling, state handoff, and native delivery mechanisms. It does not copy a CUDA/CANN platform ABI. The current native64 state follows `../架构/native-host-program-ABI.md`.

ABI layering design and the failure modes of having no ABI: [KDA、昇腾 CAKE2 与 ShapeForge 的 ABI 设计深度对比](KDA-CAKE2-与ShapeForge的ABI设计深度对比.md). It explains, from task semantics, the external call, Host+Device data, lifecycle, safety, and evidence identity, why the three parties use different ABIs, and how an ABI constrains the handoff without deciding the algorithm for the candidate. The current basis is the native64 path.

Multi-Track introduction and a deep comparison: [KDA、昇腾 CAKE2 与 ShapeForge 的多 Track 交付对比](KDA-CAKE2-与ShapeForge的多Track交付对比.md). It uses different delivery forms of the same operator to explain the difference among `msl-single`, `msl-bundle`, Candidate, Variant, Agent, and Target. The Metal Tracks that are available now are `msl-single`, `msl-bundle`, and `/2` and `/3` of `tilelang-pipeline`. `/1` is still `interface_only`. The Qingwei NPU simulation does not constitute an available Track. `publication_allowed=false`.

Related survey: [ForgeKernel 调研](ForgeKernel-调研.md). A read-only memo. It records the verifiable status of the paper and the points that can be borrowed. It does not change the priority or the authorization of the 8 work packages in section 3. The decision ledger and the plateau replan exist only as the research-candidate identity of [plan-10](plan-10-决策账本与平台期重规划.md). Implementation is currently unauthorized.

External scoring mechanisms: [SOL-ExecBench、KDA 与 SOLAR 如何组合](../源码阅读/SOL/SOL-ExecBench-KDA-SOLAR组合机制.md). It separates the offline SOL bound, the candidate's measured result, the optimized baseline, and the evidence of KDA's use, by the paper, the currently public source, and SOLAR's historical branch. It does not mean this repository has already wired in that flow.

Follow-up survey: [Evolving Agent Teams 调研](Evolving-Agent-Teams-调研.md). The paper and the EAT project have been downloaded and checked read-only. It supports the research direction "change the prompt/role according to a verified failure," but it does not authorize adding a supervisor, automatic team evolution, an automatic knowledge base, or full-permission execution.

Related documents: [../代理反馈.md](../代理反馈.md), [../架构/评测.md](../架构/评测.md),
[../架构/数据层.md](../架构/数据层.md), [../KDA框架与本工程对比.md](../KDA框架与本工程对比.md), [../security.md](../security.md).

## 2. Where the plans currently land

plan-01 through plan-09 are this batch of plans. The table below separates, row by row, behavior that has already landed from the part that is still unauthorized. Do not read the whole batch as not yet implemented. plan-10 at the end of the table is only to reconcile with the `plan-NN` file set: it is a research candidate, implementation is unauthorized, and it does not enter the 8 work packages of section 3.

| Number | Currently do only | Currently do not / restart condition |
| --- | --- | --- |
| [plan-01](plan-01-验收器抗作弊.md) | Check the three-layer recheck, then review the offline CPU fixture design. ① off by default ② already on ③ `tcenv/portfolio_validation/` is tracked, and v2 confirmation derives `ValidationPlan` | Do not write ② as a gap. Do not write ① as a change-input-after-timing gate. Do not implement changing the input inside a single bench. Do not wire in holdout. Do not run the GPU |
| [plan-02](plan-02-可证伪预测与效果实验.md) | First change the ledger reading of `collect_arm`. Fix `--repetitions`. Change pairing to pair identity. 494 and 526 are not the same kind of truncation | Do not double-write `cost_usd` in `feedback.jsonl`. Raising the TASK budget is only a falsifiable candidate. This batch does not implement it. The rest of the experiment design stays archived |
| [plan-03](plan-03-信任与权限治理.md) | Read-only `--explain`, a per-dimension refusal reason, and four identity / conv2d-only grants. The fingerprint-expansion boundary has been written into §③.1.1 | Alias, v2, automatic unfreeze. Do not implement re-sign. Do not make an old→new hash alias. Moving `experience.md` out, and relaxing task, still need a separate batch |
| [plan-04](plan-04-证据链与可信执行记录.md) | Keep the existing premise fail-closed | The whole new framework is frozen. The first `trusted_record=true` has appeared, so audit that chain read-only first; reassess tiering and binding only after two or more evidence chains from different sources exist |
| [plan-05](plan-05-独立评审与反共识.md) | Coordinate with routing. Decide that review is closed or only shown to a person. Correct the two-model wording of the overlay's fixed title. That wording, the fingerprint expansion, and the b413 deletion are merged into one re-sign | The reference set, Brier, rotation, and a resident approver are frozen. A dynamic overlay line does not enter the grant fingerprint |
| [plan-06](plan-06-注入面与运行时安全.md) | Split by recipient/executability. `inherit_prompt` has been implemented as teammate review inside TASK. `SECURITY_CRITICAL` adds four scoring-material paths. b413 is split into what is on disk historically and today's replay. The fence is provided by hmz. On 2026-11-25 there is a Seatbelt/Landlock supplementary check (`hmz-fence-2026-11-25/`). Do not write that supplementary check as a production closed loop | A full scoring TCB, an observer, a ranking allowlist, a real red-team archive. Do not write four old test files that never existed as a baseline. Do not write teammate review as a long-term certification |
| [plan-07](plan-07-经验知识生命周期.md) | Filtering of `reported`/stale/retired has been implemented. staging and SkillIndex share it. The b413 bullet is decided to be deleted, but the source file was not changed. `experience.md` stays inside the fingerprint | entry_id/CAS, artifact, and migration are frozen. Do not do "keep + annotate." `inherit_prompt` does not write the experience library and does not upgrade `reported` |
| [plan-08](plan-08-观测采纳成本与运营.md) | The offline receipt has landed: budget `dynamic.budget_bytes`, each block's `source_capped`, and omitted/reason are all written into `sessions/<label>/task_delivery.json`. Writing the same set of values into this session's `run_config` is still not done. Cost is counted only in dollars, tokens, and self-check GPU seconds | A weekly report, $40, active hours, and wall-hours are not in this batch. `runs/*/events.jsonl` does not exist. Do not create that log just to fill out observation |
| [plan-09](plan-09-文档一致性与可核验性.md) | A narrow link/index check, a check of constants and the `_permission` boundary, and a proposed `AGENTS.md` correction | Not changed this round. A large registry, a default line-number warning, and a networked check are not done |
| [plan-10](plan-10-决策账本与平台期重规划.md) | Stages 1/2 have landed, and the switches are off by default. The file registers the offline/CPU/fake-session specification, and states that `confirm_batches` is on (v2 does not actually read it) | A research candidate. Implementation is unauthorized. Changing the defaults, GPU evidence, and an effect experiment are still not done. Do not connect the task book. Do not change search. Do not add an Agent. Do not enter the 8 work packages below |

Separate-paper stubs only state the archive and the restart condition: [评分可信计算基-另纸.md](评分可信计算基-另纸.md),
[确认性效果实验-另纸.md](确认性效果实验-另纸.md). The complete versions are both in `archive/`.

## 3. The current implementation order

Below, each row marks what has already landed and what is still a plan. A row that has been implemented is not a GPU or payment authorization. Concurrent changes by other agents are not included in these work packages.

### 1. Routing specification and replay

- **Current gap (already checked read-only)**: **implemented (2026-11-03)**: `route_proposal` computes `recipient` / `requires_repo_change` / `actionable_within_session`. `kind_of` is still evidence classification. TEMPLATE adds `audience` / `needs` / `peer_action` to teach the model to state intent. A self-report does not count as a fact.
- **The planned minimal change and offline acceptance**: the new b413 decision enters the developer queue with zero overlay and zero `inherit_prompt`. A 28c-class item only passes the new routing gate. Quorum, automatic sending to review, and writing the experience library are all gated. A single-source review is only advisory. Replay of real run records passes. `inherit_prompt` has been implemented as an in-TASK review of at most two candidates, with no extra reviewer call.
- **This batch explicitly does not**: do not cut by kind in one stroke. Do not write teammate review as a long-term certification. After the prompt-surface change the fingerprint is `49ace437…`. It was not re-signed automatically.

### 2. Recheck review and offline fixtures

- **Current gap (already checked read-only)**: three layers: ① `SearchConfig.differential_recheck` (a field of `taic/llm.py`, default `False`) ② v2 confirmation rechecks on the search seed with `reps=3`, then remeasures on a fresh seed with `reps=15`. `timing_uncertain` is not published. `confirm_batches=3` is the leftover default of v1. The v2 confirmation path does not read it ③ `tcenv/portfolio_validation/` is tracked. v2 confirmation derives unseen instances and the fresh seed through `ValidationPlan`.
- **The planned minimal change and offline acceptance**: check ①② against `tests/shared/test_differential_recheck.py` (that file already exists). tail/shape, no-op/fallback, and degenerate problems are only specifications of offline CPU fixtures planned to be added.
- **This batch explicitly does not**: do not change the one-shot confirmation semantics of v2. Do not turn on differential_recheck. Do not implement changing the input inside a single bench. Do not wire in holdout. Do not run the GPU. Do not cite four attack test files that never existed.

### 3. P2 scoring materials

- **Current gap (already checked read-only)**: **implemented (2026-11-03)**: `SECURITY_CRITICAL` adds `tcenv/taskcontract/`, `tcenv/opspec/`, `tcenv/task.py`, `tcenv/distributions.py`. `tasks/` is still forbidden by `forbidden_path`.
- **The planned minimal change and offline acceptance**: 30 items in `test_security_boundaries.py` / `test_code_agent.py` / `test_acceptance.py` passed. `docs/security.md` has been synced.
- **This batch explicitly does not**: do not write `tasks/` into the constant again. `report.py` / `taic/parse.py` / `taic/evidence.py` are reviewed by role. They are not banned in one stroke. Do not open automatic patch. Do not expand a full scoring TCB.

### 4. Experiment ledger and pairing

- **Current gap (already checked read-only)**: **implemented (2026-11-03)**: `collect_arm` no longer asks `feedback.jsonl` for `cost_usd`. Per-session detail now reads `modelcost.session_rows` (the `agent`/`chat` lines of `transcript.jsonl`). Per-model totals use the existing `Totals`. `ledger.json` is the authority for the total that includes non-session charges such as `review:*`. A failure of the three-layer reconciliation is `ExperimentError`. It does not fill 0. `make_plan`/`read_plan`/the v1 upgrade/the runner share `_plan_cells`. `pair_count` is the number of independent seeds. `len(seeds) == pair_count * repetitions`. A legal plan with `repetitions>1` can be read. Each sample carries `{seed, repetition, pair_index, order, arm, run_digest}`. `paired_effect` connects by `pair_index+seed+repetition` and folds repetition inside the pair. The equal-length guardrail at `:526` is kept.
- **The planned minimal change and offline acceptance**: `test_harness_experiment.py` + `test_harness_runner.py` 42 passed, `test_modelcost.py` 19 passed (all offline CPU). New cases: reconciliation of a real-shape ledger, a missing ledger / a mismatch, a real collector→summary across the two groups (the control group is the side without the change, the treatment group is the side with the change under test), identity pairing that shuffles only this side, a missing cell / a duplicate cell / a wrong `arm` / a wrong digest, and an undeclared repeated seed.
- **This batch explicitly does not**: do not add a prediction field. Do not do a confirmatory experiment. Do not pay. Do not use the GPU. A real run was not run. The effect is unverified. Do not double-write `cost_usd`. Do not change the orchestrator write side or the evaluator. Do not fill the TASK budget by window. "Whether raising the budget is better" is registered only as a falsifiable candidate.

### 5. Rendering the delivery receipt

- **Current gap (already checked read-only)**: `render_contract` (`taic/kernel_agent.py`) already generates `omitted`. `prompt_surface_digest` (defined in `taic/workspace_env.py`, called in `taic/kernel_agent.py`) hashes only TASK.md and the flow skills. It is not an append-only receipt. It does not contain omitted, the budget, each block's cap, or overlay line keys.
- **The planned minimal change and offline acceptance**: rendering writes, on the spot, the run/session/proposal keys, the TASK/overlay SHA, bytes, omitted/reason, and `TASK_MAX_BYTES` plus each block's cap. The same set of budget and caps is written into this session's `run_config`. Offline S0 checks that treatment contains the target overlay and control does not. Writing the budget and each block's cap into `run_config` is still a plan. The receipt test is already in `tests/shared/test_g5_observability.py`.
- **This batch explicitly does not**: do not do a weekly report, a $40 pilot, a real confirmatory calibration, or automatic operations. Do not write active hours or wall-hours as an existing metric. Do not write each session's hash into the grant fingerprint.

### 6. Staging filter and human dedup

- **Current gap (already checked read-only)**: **implemented (2026-11-03)**: `filter_experience_for_prompt` keeps only `Confidence: verified` sections and deletes a bare `[harness …]` bullet. `stage_guidance` and the SkillIndex outline/lookup share it. `targets/apple-m4-max/experience.md` is now 15 second-level headings, 14 `verified`, 1 `reported` (affine_ramp). The b413 `ab` bullet is still at the end of the source file. After filtering it does not enter the prompt surface.
- **The planned minimal change and offline acceptance**: `tests/shared/test_experience_staging.py` was added. Local offline 11 + 32 + 48 passed. Deleting the b413 source entry, and putting the filter policy into the fingerprint, wait for one re-sign. The device/experience inventory conclusion is to keep the status quo. See [经验盘点-2026-11-03.md](经验盘点-2026-11-03.md).
- **This batch explicitly does not**: do not write experience automatically. Do not do entry_id/CAS/artifact/cross-target migration. Do not move `experience.md` out of the fingerprint. Do not do "keep + annotate."

### 7. Read-only diagnosis and the review decision

- **Current gap (already checked read-only)**: **review has been decided and implemented (2026-11-03)**: a single-source review is only advisory. `reviewed_active` no longer produces a new line. `harness_review=false`. The reviewer is not called automatically by default. `--explain` still does not exist.
- **The planned minimal change and offline acceptance**: 104 related tests passed. Historical reviewed_active lines are read only as evidence. The remaining plan is a per-dimension read-only refusal reason: offline acceptance lists the refusal reasons in full at once. The boolean result of `is_trusted` does not change. The report does not write a registry, a run, or an index.
- **This batch explicitly does not**: do not alias automatically. Do not relax task/target. Do not build a resident approver or a reference set. Do not make an old→new hash alias. This batch does not implement re-sign. Do not reopen automatic review before the four restart conditions of plan-05 are met.

### 8. A narrow document check

- **Current gap (already checked read-only)**: new literature has added a bibliography and different source levels. Plans and code evidence still need to be checkable. plan-09 was not changed this round.
- **The planned minimal change and offline acceptance**: run relative-link, plan-set, table, and source checks. Keep `papers/导读.md` as the only trusted bibliography.
- **This batch explicitly does not**: do not build a large registry. Do not download over the network. Do not treat a study note or a blog as independent evidence.

The eight sections above separate, row by row, what has been implemented from what is still a plan. Do not read the whole group as not yet authorized. The decision ledger and the plateau replan do not fit into the experiment ledger and pairing of item 4, the filter and human dedup of plan-07, or the receipt and offline S0 of plan-08, so they are registered separately as [plan-10](plan-10-决策账本与平台期重规划.md). plan-10 does not add a 9th work package.

Frozen items and countable restart conditions are in the [归档索引](archive/README.md). When the conditions are not met, do not treat a field or a test name in the archive as a requirement of this batch. Before any work package enters implementation, it still needs item-by-item human confirmation. When a concurrent edit happens, stop first and check the diff. Do not overwrite another session.

## 4. Shared discipline

1. **A plan is not an approval.** `taic run/resume`, a paid review, and real GPU verification all need a separate named authorization.
2. **Narrowing can be done directly. Expanding must have a named approval.** Do not change trust, tolerance, budget, an evaluation threshold, or approval logic to make a test green.
3. **Separate the current state, the plan, and the archive.** An unimplemented `suite_id`, observer, confirmatory verdict, and so on must not be written as an existing capability.
4. **Publication semantics are separate.** A legal narrowing of trust only stops later overlays. Kernel confirmation publication goes through the original confirmation gate. `host_unverified` only forbids harness adoption / effect evidence. Only an illegal expansion of authority or a scoring tamper voids both classes of result at once.
5. **On a test failure, look first** at `logs/pytest/triage/triage_summary.md` and the handoff. Do not flip through the full transcript first.
6. A new plan uses the template and numbering of plan-09. After writing it, run the relative-link check and register it. A separate-paper stub does not occupy the `plan-NN` sequence.
