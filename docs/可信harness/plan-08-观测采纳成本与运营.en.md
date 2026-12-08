[English](plan-08-观测采纳成本与运营.en.md) | [简体中文](plan-08-观测采纳成本与运营.md)

# plan-08: observation, adoption cost, and operating cadence

Status: **this batch only does a receipt at render time and offline S0. The weekly report and the $40 pilot are frozen.** By default it does not call a model and does not use a GPU.

## Flow at a glance

A **delivery receipt** records what the assembled task brief actually contains and omits. It proves delivery, not that a model understood the content, and certainly not search gain by itself. **S0** is a deterministic render check with no model or GPU call.

```mermaid
flowchart TD
  R["render_contract assembles TASK"] --> C["_cap_task / omitted / reason"]
  C --> W["task_delivery.record_receipt"]
  W --> O["sessions/&lt;label&gt;/task_delivery.json<br/>budget, bytes, SHA, and omission reasons"]
  O --> S{"Offline S0<br/>treatment contains the target and control does not?"}
  S -->|"No"| F["Check fails<br/>do not invent events.jsonl"]
  S -->|"Yes"| D["Proves delivery only<br/>not understanding or gain"]
```

## Current decision

- **Inputs**: the actual TASK/overlay assembly result of `render_contract`, `TASK_MAX_BYTES` and each block cap, the run configuration, the proposal key, and the `omitted` list. `_cap_task` only truncates. The omission list is produced by `render_contract`.
- **This batch only does**: write a host delivery receipt at the moment of rendering. The receipt contains run/session/proposal keys, TASK/overlay SHA, bytes, omitted, reason, plus the budget and each block cap. The TASK budget that actually takes effect (`TASK_MAX_BYTES`) and each block cap are also written into this session's `run_config`. The delivery receipt records the same set of values. Each session's dynamic `prompt_surface_digest` is also written in the receipt. It is not written into the grant fingerprint. Offline, with a constructed run state, verify that the treatment contains the target overlay and the control does not.
- **Cost definition**: record only numbers the repository actually has: dollars, tokens, and self-check GPU seconds. Do not write active hours, wall-hours, or a GPU-hour rollup as if they were existing metrics. `first_eligible_*` is the cumulative amount up to the first eligible candidate. The authoritative source of dollars is `transcript.jsonl` / `ledger.json`. Do not read `cost_usd` from `feedback.jsonl`, because that field does not exist, and do not write it twice here.
- **This batch does not do**: a weekly report, S1's 3 pairs of paid search, a $40 authorization ticket, Brier/ROI, or an automatic operating action. Do not create `runs/*/events.jsonl`. Do not fill the TASK budget up to the window. The full old design is in the [archive](archive/plan-08-观测采纳成本与运营.md).
- **Completed artifacts**: the receipt specification above and offline S0. The render receipt is already written by `record_receipt` in `taic/task_delivery.py` as `task_delivery.json` outside the session. The offline test is `tests/shared/test_g5_observability.py`. The receipt's `dynamic.budget_bytes` records the byte budget of the whole `TASK.md`. `TASK_MAX_BYTES` and the per-block caps have not been written separately into this session's `run_config` (`taic/orchestrator.py::_write_run_config` only carries `budget_usd` through `search`). That part is not done yet. The weekly report, the $40 pilot, and S1 are still unexecuted and must not be written as passed. On failure, read `logs/pytest/triage/triage_summary.md` and the handoff first.

## Current code check (facts as of 2026-11-02, rechecked 2026-11-03, for review, not implemented)

- `render_contract` (`taic/kernel_agent.py:614`) generates `omitted` at `:763-793` and writes a Chinese omission note at `:790-793`. `TASK_MAX_BYTES` is at `:56` and is 12000. The block caps are at `:734` (scorecard 1000), `:736` (bound 300), `:739` (failures 1000), `:743` (NOTES 1800), `:746` (peer 1500), `:748` (history 400), `:750` (evidence 600), and `:757` (self-test 400). The reserve is 200 or 420 at `:767`. These numbers are not written into an append-only host receipt and are not written into `run_config`.
- Locally, `taic/kernel_agent.py:1097-1099` writes `TASK.md` into the session directory and at `:1100-1115` calls `prompt_surface_digest` (`taic/workspace_env.py:1079`), producing `PreparedSession.prompt_surface_sha256`. This hash covers TASK.md and the flow's `skills/`. It is not an append-only receipt, and it does not record omitted, the budget, the block caps, or overlay row keys. The remote `WorkspaceReceipt.prompt_surface_sha256` (`taic/workspace_env.py:497-537`; this round did not reread it field by field) likewise does not contain these fields in the 2026-11-02 state. What this batch's receipt adds is the budget, the block caps, omitted/reason, and overlay row keys. The per-session hash still does not enter the grant fingerprint.
- `runs/*/events.jsonl` does not exist. The real event streams are `transcript.jsonl`, `budget_events.json`, `ledger.json`, and `harness_proposals.jsonl`, `harness_overlay.jsonl`, `harness_decisions.jsonl`, `harness_reviews.jsonl`, `harness_adoption.jsonl`. Do not invent an `events.jsonl` for observation. The machine-global `gpu_events.jsonl` and `data/review_events.jsonl` are different ledgers. They are not the run event stream.
- Cost is only dollars and tokens, plus self-check GPU seconds: the cap is 120 seconds at `kernel_agent.py:115`, accumulated at `:1294`. `first_eligible_cost_usd` and `first_eligible_elapsed_s` (`taic/harness_experiment.py:21`) are the cumulative amounts up to the first eligible candidate. There is no active-hour rollup and no wall-hours rollup. The full text of `taic/brief.py` has no `cost_may_be_incomplete`. `taic/orchestrator.py:1099` writes that field as `True`.
- `feedback.jsonl` has no `cost_usd` (the write is at `taic/orchestrator.py:2846-2881`). The receipt and S0 do not take dollars from there. Switching the read to transcript/ledger is plan-02's work.
- `brief.harness_overlay` and historical active events can only be observation inputs. They cannot be treated as evidence that an overlay improved search. `shadow=false` also does not mean it was delivered.

## Why the receipt comes before the weekly report and the paid pilot

`render_contract` already generates the `omitted` list while assembling. Writing the budget, the block caps, the actual bytes, and the omission reason at render time is more direct than parsing TASK.md afterwards, and it can distinguish `delivered / omitted / no_subsequent_session / disabled / scope_mismatch / unknown`. An active event itself is not delivery. `runs/*/events.jsonl` does not exist. The receipt does not prove delivery by creating that file.

S0 is a deterministic render check: a frozen run state can be verified locally. It does not need a model or a GPU. Under the current rules S1 can only get
`inconclusive`, and no decision can legally hang on the result, so $30 should not be spent to run it. The rest of the $40 also cannot be packaged as
a confirmatory calibration budget.

Current P1 traffic is small. A weekly report would mostly be empty. The improvement that actually exists is the path from free text, through human review, into P2. Later, a receipt can observe whether that chain was really delivered to the next session. This batch does not build a separate usage tracker, and it does not treat overlay event counts as an effect.

## Shadow evaluation metrics and the restart bar (discussion conclusion of 2026-10-26)

The metrics below do not enter this batch's implementation. This batch still has only the render receipt and offline S0. It does not write a weekly report and does not spend $40. If a routing replay is to be done, it belongs to plan-06's offline split. This note does not open a separate implementation.

Before deciding whether to grade models or introduce a resident reviewer, an inactive offline routing replay and human labeling can be done. `false overlay` is a **counterfactual metric**: in a frozen replay/activation simulation, the share of items that a person labeled developer/unknown/not executable in this session and that the system judged “would take effect.” The denominator contains only that class of items. Actual shadow injection is constantly 0. An actual 0 cannot prove that routing works.

The other metrics are recipient/actionability accuracy, missed effective tips, the human override rate (denominator: every shadow judgment that already has a final human label), human minutes, and cost per effective P2. Each comes with a small-sample interval. κ against deterministic routing is diagnostic only. It cannot be a hard correctness gate. Human labels and real traffic are counted separately. The current 12 proposals cannot support a ranking of model ability.

A shadow comparison must use the same frozen bundle: deterministic routing, a fresh reviewer (no memory), a resident classifier's blind judgment before looking up precedent, and the resident classifier's judgment after looking up precedent. Isolate the item under test and the override conclusion. State clearly whether each group (the control group is the side without the change, and the treatment group is the side with the change under test) shares context, and set a control for order anchors. Every current proposal comes from deepseek-flash, so shadow has no model factor. Grading models needs a separate role-stratified multi-model blind comparison and a separate authorization.

This batch's weekly report stays frozen. Restarting the weekly report first needs a stable render receipt and real P1 traffic. Restarting automatic review additionally needs the four conditions of plan-05. Putting model grading or a resident reviewer into production requires a separately named approval. It cannot be promoted directly from a replay.

## Fields the new literature adds to the receipt (2026-10-27)

The **design** of this batch's minimum receipt is `run/session/proposal keys + task/overlay SHA + bytes + omitted + reason + TASK_MAX_BYTES + each block cap`. Per-session dynamic content goes only into `prompt_surface_digest`. It does not go into the grant fingerprint. The table below is candidate fields for a later review of the receipt schema. **Do not expand the weekly report, S1, or automatic operating actions now**, and do not write the papers' active hours as columns the repository already has.

| Later candidate field | Reference | Problem it can address, and the limit |
| --- | --- | --- |
| `track/skill_version`, device/compiler/resource fingerprint | [CANNBot-CAKE](papers/2610.31034_cannbot-cake.pdf) | Judge whether an old observation still applies. After a version change it should be down-weighted or remeasured, and the old gain should not be reused |
| `validation_stage`, `fallback`, `abstain` | [CANNBot-CAKE](papers/2610.31034_cannbot-cake.pdf), [AgentCompile](../paper/2606.07665_agentcompile-an-llm-guided-compiler-for-direct-cuda-inference.pdf) | Separate a generated kernel, a library fallback, and an inability to choose. A fallback cannot be recorded as the gain of a generated kernel |
| `predicted_effect` and the next round's `observed_effect` | [AHE](papers/2604.25850_agentic-harness-engineering.pdf) | Judge whether a suggestion worked as predicted, and avoid counting only active/overlay quantity |
| Per-target correctness, performance, and cross-machine max/min speedup difference | [KernelBenchX](papers/2605.04956_kernelbenchx.pdf) | Keep a cross-machine average from hiding a failure. That ratio is not the statistical variance of repeated measurements. It is only a bookkeeping suggestion. Do not treat the paper's result as a measurement of this repository |
| Cost, capability fallback, infra/unknown, and unjudgeable | [SoL-Pi](papers/2609.20519_sol-pi.pdf), [CANNBot-CAKE](papers/2610.31034_cannbot-cake.pdf) | Cost cannot be recorded as tokens only. Infra failures and model failures are booked separately. unknown does not enter the numerator of the success rate |
| `search_best` and `confirmed` bound to kernel/target | [AgentCompile](../paper/2606.07665_agentcompile-an-llm-guided-compiler-for-direct-cuda-inference.pdf), [CANNBot-CAKE](papers/2610.31034_cannbot-cake.pdf) | Borrow only the analogy of generation/run admission and local/official bookkeeping. This repository still separates search best from the published value by the existing confirmation gate. Do not import the paper's thresholds |
| An explicit denominator, forbidden-effect, and collateral damage in normal scenes | [ContextOS protocol notes](papers/articles/contextos_agent-harness-benchmark-protocol.md), [evals and harness engineering notes](papers/articles/hugobowne_how-evals-are-central-to-harness-engineering.md) | The blogs only suggest how to write a metric. They are not independent effect evidence |
| Separate columns for tokens, GPU hours, active hours, and wall hours; record reference strength separately from the selection effect of “taking the best campaign in each group” | [ForgeKernel](papers/59558_ForgeKernel_Self_Evolvin.pdf) | **Paper definition / not reproduced in this repository.** Author examples: DSA score recompute, 3.1 active hours; recurrent KDA prefill, 97.8 active hours / 34 GPU hours; 2D convolution forward, 19 architecture interventions. These units cannot be converted into each other, and they cannot be converted into CAKE's token ledger. The paper calls +0.4% against CAKE persistent KDA parity. The same DSA fp8 indexer differs by 18% between kernels obtained against a strong reference and a weak reference. Beating a weak baseline cannot be written as being close to a strong implementation. Taking the best campaign in each group is a selection effect. It cannot be an effect size. The receipt still only proves delivery. Cost, reuse counts, and architecture-intervention counts are not an effect. Do not build a weekly report, a $40 spend, or a real effect calibration from them. The geometric-mean +33.1% of eight level-4 operators on Ascend can be reproduced only on the CANN-Bench hosted service. It cannot be a calibration value for this repository's receipt |

## Restart conditions

Have a stable render receipt and real P1 traffic first, then consider a weekly report. Re-evaluate a paid search only when a new decision really needs an exploratory paired result
and that result has a legal use. Real confirmatory calibration is in [确认性效果实验-另纸.md](确认性效果实验-另纸.md).
This note does not authorize it.
