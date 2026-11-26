[English](plan-08-观测采纳成本与运营.en.md) | [简体中文](plan-08-观测采纳成本与运营.md)

# plan-08: observation, adoption cost, and the operating cadence

> Status: a design plan, not an experimental result or a payment authorization. The default is read-only reports, offline replay, and dry-run only. Any paid model, GPU, apply/commit, or grant needs a separate named approval.
## Current decision

- **This batch only:** a first read-only weekly report, containing only delivery (including omitted / no follow-up), cost unknown, the raw counts of the five axes, and `as_of`. The denominator keeps only one example table of 2 legal rows + 2 bad rows.
- **Inputs:** a run's TASK, proposals/reviews/decisions/overlay, experiment records, the ledger, and existing adoption files.
- **This batch does not:** full quality statistics, Brier/ROI, an automatic operational action, or a paid pilot. If $40 is authorized separately, it only proves delivery and a complete bill. It cannot produce confirmatory evidence that it is "worth continuing."
- **Done looks like:** a read-only weekly report that can drill into a run, a proposal, and a TASK. When the exploration window ends, new paid work pauses by default. A later confirmation opens a separate authorization.
- **Where a failure goes:** read `logs/pytest/triage/triage_summary.md` and the handoff first. The weekly report must not implicitly refresh the index or append adoption.

## ① Angle and question

This direction can now answer "which proposals, reviews, overlays, and promotions happened," but it cannot stably answer "whether it is worth continuing to invest this week." A process record is not actual delivery. Actual delivery is not a search effect. A search effect is not "still worth adopting after implementation and human operating cost are deducted." This plan builds only one operating loop: **look at output, process, quality, effect, and full cost, stratified by target/task; each week a person decides to keep watching, authorize a small pilot, or pause.** The default decision the current evidence supports is to keep P0/shadow and the offline build, and not to expand active. This is not a conclusion that "the direction has failed," because there has not yet been one verifiable complete active run.

## ② Goals / non-goals

### Goals

- Produce a weekly report with `as_of`, data coverage, and unknown, with raw counts and rates side by side, able to drill into a run, a proposal, an experiment, and a TASK.
- For each proposal, record separately schema validity, shadow/active/reviewed_active, actual injection, human adoption, solidification, the effect conclusion, and staged cost.
- Use a minimal board change to expose "decided but not delivered into TASK," failures, a missing bill, human minutes, and TASK bytes, rather than making another total score.
- Form a per-run / per-week review checklist, a trust and evidence backlog, and a draft paid-pilot authorization that defaults to dry-run and unlocks in stages.

### Non-goals

- Do not redo plan-02's paired statistics, effect thresholds, or power analysis. This document only cites its verdict and cost semantics.
- Do not set plan-03's grant/revocation policy, plan-05's review rubric, plan-04's evidence signature, or plan-09's document governance.
- Do not automatically re-sign, adopt, solidify, commit, or restore an overlay. Do not stitch historical runs into a control. Do not force a speedup into dollars. Do not check a vendor bill online by default (that needs a separate authorization). When ledger coverage is insufficient, report only the known part and unknown.

## ③ Evidence of the state when the archive was written

- The defaults of that snapshot are `harness_auto=false`, `harness_shadow=true`, and `harness_review=true` (`taic.toml:22-24` as recorded then; the current defaults follow the code). Even when auto is off, a structured proposal is still recorded. It settles and reviews only after it is turned on (`taic/orchestrator.py:2483,2491,2497`). So the default is "observable, not settled automatically," not an existing active online effect.
- A single-session `board()` already aggregates proposals/reviews/decisions/overlay, acceptance milestones, adoption, and free-text suggestions (`taic/harness.py:1654-1691`). `GET /api/v2/harness/<run>` only forwards this file fact (`observe/query.py:757-769`, `observe/app.py:363-374,722`).
- `taic harness status|shortlist` can read existing facts. `harness adoption` does not call a model or a GPU, but it appends `harness_adoption.jsonl` (`taic/cli.py:925-930,1395-1398`, `taic/adoption.py:154-160`). It cannot be passed off as a strictly read-only weekly-report command.
- `taic/adoption.py` already has review, implementation, and experiment cost, five independent milestones, and stage durations. A stage that did not happen is 0. A stage that happened but has no bill is unknown (`taic/adoption.py:55-108`). `known_adoption_cost_usd` is only the known part, not the full total cost. The shortlist's evidence score and known cost are also only suitable for queueing (`taic/adoption.py:133-150`).
- `observe/trust.py` already gives human-review counts and a Wilson lower bound by target/task/provider/model, and separates the reasonable rate of system suggestions from the measured rate of premises (`observe/trust.py:27-103`). `brief` already has compact facts such as search spend, a model summary, and publication status, but it does not yet have a harness summary (`taic/brief.py:104-154`).
- The model-cost page already has `sessions_with_cost/sessions` coverage. A non-empty KPI does not prove the bill is complete (`docs/架构/可观测.md:127-129`, `docs/架构/数据层.md:215-231`). There are currently no human minutes, per-session TASK/overlay bytes, or a host delivery receipt. Search did not find these fields. That is a **checked absence**, not 0.

| run | Recorded cost (snapshot accounting) | What it can show |
| --- | --- | --- |
| `harness-pilot-shadow-20261022` | $2.6658, 4 sessions | 0 structured proposals. It only shows that shadow did not misfire. It does not show active (`docs/可信harness/试点结果.md:11,21,37-44`). |
| `harness-pilot-shadow-20261022b` | search $0.7584, review $0.1063, 2 sessions | There is 1 valid tip. `reviewed_active` was generated after the run had ended, and there is no later TASK (`docs/可信harness/试点结果.md:65-91`). |
| `harness-pilot-active-20261022` | the first stop $0.7996, then a snapshot of $2.4661; the continued run's current `result.json` is $7.1034873 | There is a review/promotion chain, but no active quality conclusion (`docs/可信harness/实现交接.md:116-132`; `runs/apple-m4-max/harness-pilot-active-20261022/result.json:7-13`). |

The only relatively complete end-to-end example is `b4131be13c4750c8`: a tip that adds the alternating timing command `tcenv.cli ab`, which became `reviewed_active` after an independent review marked it useful (actual $0.118), then a local promotion, and finally a recorded `commit:178de7c`. It is currently one bullet of target experience (`runs/apple-m4-max/harness-pilot-active-20261022/harness_reviews.jsonl:1`, `runs/apple-m4-max/harness-pilot-active-20261022/harness_decisions.jsonl:1-4`, `targets/apple-m4-max/experience.md:99`). This proves "a suggestion can be solidified by a person." It does not prove the tool has been implemented, and it does not prove the overlay improved search.

The key counterexample is on disk: that key has an overlay with `shadow=false` (`runs/apple-m4-max/harness-pilot-active-20261022/harness_overlay.jsonl:1`), but the TASK of r2/r3 explicitly lists "this run's harness overlay" as omitted (`runs/apple-m4-max/harness-pilot-active-20261022/agent_work/r2.p0/TASK.md:155-157`, `runs/apple-m4-max/harness-pilot-active-20261022/agent_work/r3.p0/TASK.md:155-157`). The continued r4–r6 omit it the same way (`runs/apple-m4-max/harness-pilot-active-20261022/agent_work/r4.p0/TASK.md:146-148`, `runs/apple-m4-max/harness-pilot-active-20261022/agent_work/r5.p0/TASK.md:146-148`, `runs/apple-m4-max/harness-pilot-active-20261022/agent_work/r6.p0/TASK.md:146-148`). The old summary text nevertheless writes "Only active entries reached TASK.md" (`experiments/harness_pilot.py:121`), so an active event must never be treated as proof of delivery. The current renderer does prefer to keep the overlay, and it has a full-contract synthetic regression (`taic/kernel_agent.py:720-798`, `tests/shared/test_kernel_agent.py:452-482`). That still cannot rewrite an old TASK after the fact as delivered, and it cannot replace a per-session receipt of a new run.

## ④ The metric system: five axes, no composite score

One accounting: the weekly report gives both `proposal_records` and deduplicated `proposal_key`. A version change is bound by `proposal_key + spec_sha256 + change_sha256`. Every rate shows numerator/denominator, target/task, provider/model, protocol epoch, the time window, and the missing count. An empty denominator shows `—`, not 0.

To avoid "fixing the denominator," every rate also reports `universe_n / eligible_n / observed_n / excluded_n` and `exclusion_reason_counts`, and satisfies two invariants: **`universe_n = eligible_n + not_applicable_n`** and **`eligible_n = observed_n + excluded_n`**. **Only that metric's own `observed_n` enters its denominator.** `not_applicable_n` enters neither. Classification is a function of **metric × record**: the same batch of files falls into different cells under `schema_valid_rate` and `parse_ok_rate`, so the three rules below are read as "for which metric." The enter/leave rules must be frozen:

### A record is not applicable to this metric

A record is not applicable to **this metric** (example: a proposal with no review is not counted in `review_useful_rate`; a non-experiment run is not counted in an effect-cell metric) → it enters `not_applicable_n`, and it never enters `eligible_n`.

The same record can be N/A for metric A and eligible for metric B, so N/A is a property of "metric × record," not a record-level property.

### This metric's eligibility is not yet satisfied

This metric's eligibility is **not yet** satisfied (the metric window is not closed, or the artifact is not supposed to exist yet) → record `not_yet_observed`. It is a **subcount** of `not_applicable_n` (it belongs to "not applicable yet"). It does not enter `eligible_n` / `observed_n` / `excluded_n`, and the denominator is explicitly marked "not ready."

If it is still missing after the window closes → leave N/A, enter `excluded_n` with a reason (such as `missing`). It is not allowed to hang in `not_yet_observed` indefinitely. Then `eligible_n = observed_n + excluded_n` always holds, and a third term does not need to be introduced.

### Eligibility is satisfied, but the record is unusable

Under the premise that **this metric's eligibility is already satisfied**, and that this metric treats this kind of row as "unusable," `missing` / `parse_error` / `infrastructure_failure` enter this metric's `excluded_n`, and count as failure or unknown under the frozen policy (the exception for `parse_ok_rate` is below: a bad row is "a parse failure that was observed" for it, and enters `observed_n`). When eligibility is not satisfied, it must not be counted into `excluded_n` early. It can only be handled as `not_yet_observed` / N/A.

`not_applicable` (including the subcount `not_yet_observed`) is counted separately from these three. They must not absorb each other, and they must not overlap `eligible_n`. The reason enumeration is fixed as three: `missing` (it should exist, but the file or field is absent), `parse_error` (the row cannot be parsed), and `infrastructure_failure`. A fourth file-absence reason is not added.

A missing required output or trace, and an infrastructure failure, must not be deleted silently. Whether they count as failure or unknown must follow the frozen metric definition. An invalid effect cell still belongs to plan-02.

**This is one of four optional policies, not the only correct practice:** Harmony App. C (p.18) excludes an infrastructure-failed task from that run. RRSI App. B.3 (p.17) makes every criterion that task should satisfy fail when a deliverable is missing. RRSI App. B.6 (p.18) uses the full 480 denominator and counts an infrastructure failure as a failure. The weekly report must state which one it uses, why, and whether the accounting is consistent when runs are compared.

### 4.1 Output

- `schema_valid_rate = number of valid records / number of successfully parsed proposal records`. The denominator is this metric's `observed_n`. `parse_ok_rate = number of successfully parsed lines / total lines` (including empty lines and bad lines) is a different metric. A bad row enters `excluded_n` in the former, and is an observed failure in the latter. The two denominators must not be swapped. The numbers are checked only against the single example table below. The source is `harness_proposals.jsonl`. The parser currently skips bad rows (`taic/adoption.py:13-24`), so "0 proposals" must first separate "no record" from "unreadable."

**Classification of the same batch of data under the two metrics (numeric acceptance, 2 legal rows + 2 bad rows, no empty lines):**

| Metric | universe_n | eligible_n | observed_n | excluded_n | N/A | Rate |
| --- | --- | --- | --- | --- | --- | --- |
| `schema_valid_rate` | 4 | 4 | 2 | 2 (`parse_error`) | 0 | 2/2 = 100% |
| `parse_ok_rate` | 4 | 4 | 4 | 0 | 0 | 2/4 = 50% |

How to read it: `schema_valid_rate` counts only proposal records that **parsed successfully**. A bad row is unusable for it and enters `excluded_n`. `parse_ok_rate` counts **the parse result itself**. A bad row is "a parse failure that was observed" and enters `observed_n`, not `excluded_n`. Each metric satisfies `eligible_n = observed_n + excluded_n` and `universe_n = eligible_n + not_applicable_n`, but **the denominators must not be swapped**.

Boundary classifications added (`schema_valid_rate`'s `universe_n` base is proposal-record rows, that is legal rows + bad JSON rows, excluding empty lines, consistent with the table above):

1. **An empty line:** it is not a proposal record, and it does not enter `schema_valid_rate`'s `universe_n`. It is an observed line of `parse_ok_rate` (the parse result is empty or a failure). So when the same data adds 1 empty line, the parse metric becomes `universe=eligible=observed=5, excluded=0`, rate `2/5=40%`, and the schema metric stays `4/4/2/2`, `2/2`.
2. **The whole file is `missing`:** both metrics enter `excluded_n` + `missing`.
3. **`infrastructure_failure`:** count it as failure or unknown under the frozen policy, and it still stays in that metric's `excluded_n`.

Note: this table is only an **accounting example**. It is not a measurement of some real run. Numeric acceptance should be frozen as a fixture (§⑨).
- Deduplicated proposals per session are stratified by surface/kind. The denominator comes from `feedback.jsonl` / observe sessions. A valid structured rate, review useful, and human adoption must not be mixed under the name "valid rate." It cannot answer whether a suggestion is valuable, and it cannot answer why the model wrote no proposal.
- `review_useful_rate = independent reviews with useful=true / reviews that already have a binary verdict`. The source is `harness_reviews.jsonl`. The existing `adoption_summary.useful_rate` is milestones/valid records that "reached a useful review and have a known bill" (`taic/harness_experiment.py:595-603`, `taic/adoption.py:113-128`). The two denominators must not be swapped.

### 4.2 Process

- Report, by key, `shadow_only`, `active_quorum`, `active_reviewed`, `converted`, `implemented`, `experiment_validated`, `local`, and `committed`. The sources are `harness_decisions.jsonl`, `harness_overlay.jsonl`, `harness_proposals.jsonl`, `harness_reviews.jsonl`, `code_promotions/*.json`, `harness_promotions/`, and `harness_control.json`.
- shadow/active/reviewed_active are decision states. converted is a human conversion with `origin=conversion`. local/commit are different solidification facts. The existing `adoption_rate` is actually committed/valid records (`taic/adoption.py:113-128`), not a full-funnel conversion rate. Legacy can show committed=true while local=false. Stages must not be filled in by force (`taic/harness_experiment.py:595-603`).
- A new `delivery` axis: per `(proposal_key, session_label)`, report `delivered / no_subsequent_session / omitted / disabled / scope_mismatch / unknown`. The source is the actual `agent_work/<label>/TASK.md` and a host receipt still to be added. It can answer whether the text arrived. It cannot prove the model read it, understood it, or followed it.
- Each key also reports `origin_target`, `origin_task`, `declared_scope`, `delivered_scopes`, `scope_evidence=origin_only|cross_scope_observed|unknown`, and `out_of_scope_delivery_count`. Missing scope evidence is written as unknown. `cross_scope_observed` means only that it was delivered. It does not mean generalization is effective. When there is only `origin_only`, it must not be called general.

### 4.3 Quality (the first version reports raw counts only; the other metrics come later)

- The human adoption rate of a free-text claim continues to use `reasonable/reviewed`, where reasonable is adopted/done. The overturn rate uses `refuted/reviewed`. System suggestions use the same accounting with `system_*`. The source is SQLite after the `feedback_review.json` projection (`observe/feedback.py:14-15,1603-1663`, `observe/trust.py:45-96`). pending does not enter the denominator. A Wilson lower bound only indicates small-sample uncertainty. It is not a quality score.
- `measured_rate=verified_premise/premise` means only that premises were measured. It is not a suggestion-effectiveness rate or a search benefit (`observe/trust.py:97-103`). A proposal-level human adoption rate consumes only plan-02's named adopt/reject/defer/rollback adoption verdict. Before it lands, it is unknown. The existing `harness_adoption.jsonl` is an aggregate snapshot. It cannot be inverted into a human-review conclusion.
- Agreement between review and a human consumes only plan-05's `review_quality_observation`: report the dataset/rubric version, exact agreement, selective agreement and coverage, and matched_n/unlinked_n. uncertain is not forced into a binary class. defer, pending, and an inconclusive effect also do not count as "disagreement." A human adopt/reject is an adoption decision. It is not passed off as the ground truth of reviewer quality. Before that observation lands, this item is unknown (`docs/可信harness/plan-05-独立评审与反共识.md:45-59,92`).
- Also report "the number overturned or rolled back after adoption ÷ the number of proposals that were once adopted by a person and already have a pre-defined later observation window." `effect_validation.validated=false` does not automatically equal the proposition being refuted. The quality axes above cannot answer long-term correctness, whether a reviewer is really independent, or cross-task generalization.
- A trace audit reports, by issue type, `frame_n / sampled_n / audited_n / unavailable_n / pending_n`, `sampled_n/frame_n`, `audited_n/sampled_n`, and `confirmed_issue_trace_n/audited_n`. An empty denominator is `—`. unavailable does not count as "no problem." These coverage rates and problem rates are not combined into a quality score, and they do not mean the trace can be used for training.

### 4.4 Effect (connect only to plan-02)

- The weekly report cites the experiment id, the primary metric, the complete pair count, `supports_effect / refuted / inconclusive / invalid`, the guardrails, and the independent effect review. The sources are the authorization plan, `harness_experiments/*.result.json`, `harness_decisions.jsonl`, and the publication gate's `result.json/confirm_report.json`. The judgment, the pairing, and the thresholds are owned by plan-02 (`taic/harness_experiment.py:483-577`; `docs/可信harness/plan-02-可证伪预测与效果实验.md:65-117`).
- Do not treat before and after activation in the same run, a search best, a single confirmed value, or a convenient historical sample as a treatment effect. When there is no matching experiment, write "not measured." It is not 0, and effectiveness is not inferred from adoption committed.

### 4.5 Cost and context overhead

- One-time adoption cost is split into `C_review`, `C_implementation`, and `C_experiment`: read `harness_reviews.jsonl`, `code_promotions/*.json`, and the deduplicated effect/experiment records, respectively. The implementation rule follows `taic/adoption.py:55-108`. If any stage that has happened lacks a bill, the full cost is unknown. A known subtotal can be labeled only as a "known lower bound."
- `C_experiment` is the total `spent_usd` of both groups. Additional review inside it is a breakdown or a guardrail. It must not be added again. Search total spend and adoption cost are also separate rows, so the same ledger is not added twice. After an effect holds, a cost-adoption judgment is still required separately. The accounting follows plan-02 (`docs/可信harness/plan-02-可证伪预测与效果实验.md:109-117`).
- Run search cost is read from `result.json/state.json`, `ledger.json`, the agent rows of `transcript.jsonl`, and `budget_events.json`. The last two answer different questions. A budget event is not a complete bill. `run_config.cost_note` states explicitly that the budget is not a hard invoice cap (`runs/apple-m4-max/harness-pilot-active-20261022/run_config.json:83-84`).
- Human minutes are listed separately for review, diff/implementation, experiment review, and weekly operations: review time consumes plan-05's observation, and the rest comes from a named adoption record, filled in by a person rather than self-reported by a model. The same person and the same interval are not double-counted. Unfilled is unknown. The existing `elapsed_s/stage_times_s` is wall clock. It cannot be used as human labor time (`taic/adoption.py:38-52,99-108`).
- TASK cost reports per-session UTF-8 `task_bytes`, `overlay_bytes`, truncated/omitted blocks, and their share. The source is the TASK and the host receipt. The task/overlay SHA is saved. The body is not placed in the weekly report. Bytes are not tokens, and they cannot be used to infer quality or dollars directly.
- Give a known cost "per deduplicated proposal / per human adoption / per effect validation" only when the cost is fully known and the denominator is non-zero. Present dollars and human minutes on two axes. When any item is unknown, or the effect was not measured, do not report ROI, a payback period, or "cheap."

**Why not combine them:** a proposal count rewards JSON spam. A useful/adoption rate rewards trivial safe suggestions and a loose review. A commit count rewards easy documentation. A low cost rewards a missing bill and less review. Looking only at speedup misses search cost and an abnormal trace. A weighted total also turns unknown into an implicit 0, and compresses a small sample and different units into a gameable target. Keep the raw five-axis vector, the denominators, and the exception list. The shortlist is only for queueing. Wilson only indicates uncertainty. Neither triggers an authorization (`docs/可信harness/架构与理论.md:411-419`).

## ⑤ The smallest suggested changes to the board and the report

1. **Add a read-only weekly-report command first.** Suggested: `taic harness weekly --since ISO_TIME --target TARGET --task TASK --format md|json` (proposed, and it does not exist now). It defaults to stdout, does not append adoption, and does not change trust/control/run. Run files are the source of fact. It records `as_of`, the source fingerprint, and coverage. If SQLite is used, an explicit refresh and generating the report are two steps, and the index revision is recorded. `taic query` and trust metrics may already update the derived index (`docs/架构/数据层.md:413-415`).
2. **The weekly report has seven fixed blocks:** the person's continue/pause decision (including a per-axis `continue|hold|stop|unknown` and a reason), counts stratified by target/task, proposal stage and delivery/scope, the quality matched set, the plan-02 effect link, dollars / human minutes / TASK bytes, and exceptions and a trace sample. A running run and a finished run are separated. They cannot be mixed into one denominator.
3. **Reuse the existing single-session endpoint.** `board()` already carries adoption. First add columns on the panel for "decision / actually delivered / reason not delivered," "known cost / unknown," and "human verdict / local / commit / effect." Do not add a write button. After the delivery data is filled in, it enters the same JSON (`observe/app.py:363-374`).
4. **brief adds only a compact exception summary.** It may add counts of proposals, active, delivered, cost_unknown, and pending_human, and the harness file path. It does not stuff suggestion bodies in, and it does not replace `harness status`. Keep the existing no-model/no-GPU semantics (`taic/brief.py:86-104`).
5. **Present bad data explicitly.** missing, parse_error, cost_unknown, minutes_unknown, delivery_unknown, index_stale, and a failed cell each get their own row. Do not flatten them with `or 0.0`. The review summary of the old pilot has exactly this gap (`experiments/harness_pilot.py:81`).
6. **Sample traces, not only winners.** Each run fully checks active, review/human disagreements, missing bills, and failures. The rest are stratified inside the sampling frame frozen at `as_of` by `target×task×arm×run_outcome` (a non-experiment is recorded as `arm=non_experiment`). The weekly seed, the human-review budget, and each stratum's `sample_n` are fixed in advance. A successful run and a run with 0 proposals may also enter the sample. Report frame/sampled/audited/unavailable per stratum. Sampling 0 from a non-empty stratum, or not finishing, means only that it is not covered. It does not mean there is no anomaly.

   A person opens the corresponding TASK, transcript/session, candidate, and review evidence locally, and checks `TASK/overlay SHA → tool commands and results → candidate/evaluation evidence → the final claim`. Record `evidence_chain=complete|incomplete|not_applicable|unknown`, the issue type, and the disposition. Also check tool misuse, looking up a benchmark answer, a credential or payment anomaly, and "the score is good but the process is wrong." The aggregate JSON does not copy bodies or secrets. incomplete is listed first as an audit anomaly. It does not automatically change the effect verdict.

## ⑥ Operating cadence

### After each run ends

- First `taic brief RUN`: look at stop_reason, spent/budget, cost coverage, and the difference between published and search_best. Then `harness status RUN`: look at proposals, review, decision, overlay, and adoption. Do not append adoption in order to "generate a weekly report."
- For each active key, construct the expected overlay first, then check the normalized text or SHA of each later TASK. A session with no later session, and a session that was actually omitted, are recorded separately. As long as delivery is not confirmed, that run does not enter the active-effect sample.
- A person reviews every new proposal, conversion, and review disagreement, and records the verdict, the evidence, and the human minutes. An incorrect or harmful item is disabled immediately with the existing `harness disable`. A trust pause or revocation goes through plan-03 separately.
- Align the search ledger with the review, implementation, and experiment bills. Failures and unknown are kept. Do not fill 0 in order to "close the books" for the weekly report. A published number still goes only through the existing confirmation gate (`docs/架构/可观测.md:3-8`).

### Once a week (suggested: a fixed weekday, the specific date set by the operator)

- After freezing `as_of`, generate the weekly report. Handle unknown, failures, and items awaiting review first, then look at the five axes and Wilson. Do not look at the best run first and then choose the stratum or the denominator.
- Before the person decides, fill `continue|hold|stop|unknown`, the evidence, and the tradeoff on each axis. An improvement on one axis must not cancel an explicit stop on another axis, or an authorization gate that is not met. Do not vote, and do not take a mean. Evidence still waiting to be collected by a pilot may stay at P0/dry-run, but it cannot be treated as having passed the paid gate.
- Finish the trace sample in section ⑤. Register the findings, the disposition, and the uncovered part. A repeated already-done suggestion, local but not committed, and committed but not effect-reviewed each enter the backlog. They are not promoted automatically.
- For a key whose `declared_scope` exceeds origin, check `scope_evidence` and `out_of_scope_delivery_count`. Delivery proves only arrival. `transfer` with no matching effect evidence is `not_measured`. `origin_only` must not be called general. An out-of-scope delivery enters the pause process.
- Run `trust status` / `trust audit`. Check, item by item, target/task, provider/model/effort, scope, prompt/protocol, expires, and evidence_run. `trust metrics` needs an index refresh and is listed as its own operations step. A reminder to re-sign or update evidence is not an automatic re-sign. Identity and recovery rules belong to plan-03 (`taic/trust.py:540-625`).
- An evidence reminder looks only at a checkable difference: a change in the prompt, protocol, or target document, a lost artifact, an old spec/patch, and a later counter-proof. Lifecycle impact reports and retirement belong to plan-07. Time itself not being new does not refute. Age must not automatically void or renew (`docs/可信harness/plan-07-经验知识生命周期.md:76-85`).
- A person writes next week's decision and cap: continue P0, which dry-run to authorize, whether to apply for paid work, and when to reassess. There is no "automatically continue once some total score is exceeded."

### When to pause

- **Stop active immediately:** a wrong or harmful overlay, an out-of-scope delivery, a contract or safety/correctness regression, or a suspected credential or benchmark cheat. Disable the related run first, then pause the authorization under plan-03, and keep all the evidence.
- **Stop later paid cells:** any treatment missing proof of delivery, a contaminated control, configuration/patch/protocol drift, a missing required bill or a trace the authorization requires, `out_of_scope_delivery_count>0`, exceeding the authorization's promise, or no person available for an independent review. Do not continue the run before it is fixed and dry-run again.
- **Pause a cross-scope expansion under the original authorization:** if, at the preset reassessment point, there is still only `origin_only`, or the scope/effect evidence is unknown, keep `transfer=not_measured`. Do not extend the original authorization to a new target/task. If it needs to be measured, that can only be a new named grant, dry-run first. This is not the same as refuted, and it does not stop P0/shadow of the original scope.
- **Long-term value evidence is separate from this exploration window.** The long-term value evidence of `offline_only` is host acceptance and a practical human adoption. `paired_required` is plan-02's `supports_effect`, which requires a confirmatory calibration to be finished separately and to reach `confirmatory_min_pairs`. This $40 exploration window **was not designed to produce that evidence**: do not declare the direction refuted because the window contains no `supports_effect`, and do not declare it worth continuing because the window finished. After the window ends, new paid cells pause by default. If it is to continue later, a named authorization for a real calibration/confirmation experiment must be opened separately. This $40 cannot be treated as that sheet's budget or evidence. If the full dollars or human minutes exceed the authorized cap, or exploratory inconclusive reaches the pre-set cap, later paid work also stops, and that is likewise not `refuted`. Keep P0/shadow and read-only analysis. A very low small-sample Wilson is not itself "proof of no effect."

## ⑦ Design of the next paid pilot (not executed by default)

**Every real execution in this section is "needs a human authorization: paid model + GPU." This document does not authorize execution. The default is offline replay and an `execute-experiment` dry-run only. The existing runner mainly materializes `treatment.patch`. run-overlay delivery still needs to be filled in and accepted under plan-02 first (`experiments/harness_runner.py:23-83`, `docs/可信harness/plan-02-可证伪预测与效果实验.md:37-40`).**

### Preconditions and assumptions

- Pick a **new** `paired_required` proposal with a clear scope: reproduction/expected is complete, the independent useful-review bill is known, the implementation has passed host acceptance, the patch/overlay is fixed, and trust is currently valid. Do not reuse `b4131be13c4750c8` directly: it has already entered the experience file and may contaminate the control at the same time. An old run also cannot be the control.
- H0 (delivery): from the first applicable session, the treatment contains the same overlay SHA, and the control does not. No overlay is omitted, the required contract blocks are kept, the TASK does not exceed the existing byte budget, and the per-session bill is complete. If H0 has not passed, H1 is not discussed.
- H1 (exploratory observation): with target/task/dtype/protocol, base/config, committee/effort, and seeds frozen, change only that overlay, and report the raw paired points and a descriptive interval under the primary metric, direction/minimum effect, and guardrails that plan-02 froze in advance. The metric and the threshold are only to prevent picking after the fact. **They are not this window's success line.** This document invents no numbers, and it does not require 3 pairs to reach a confirmatory conclusion.
- Before the first live cell, the authorization must also freeze `permitted_target`, `permitted_task`, the required TASK/receipt/transcript/ledger artifacts, the trace sampling frame and seed, the auditor, and the independent effect reviewer. Any gap can only be a dry-run. Audit is done locally by a person by default and counts toward the human-minute cap. No new paid judge is added. Every S0/S1 live cell is "needs a human authorization: paid model + GPU."

### Sample, control, and budget (all suggested caps, unauthorized, and not a cost forecast)

- **S0 delivery smoke:** 1 pair of fresh seeds, 2 cells, verifying only H0 and the ledger, with no effect conclusion. The seed is not used again in S1. Suggested ledger cap per cell $5 (only reusing the initial authorization scale of the earlier small trial, not a spend forecast, `docs/可信harness/试点结果.md:12-13,65,95`). S0 cap $10.
- **S1 exploratory effect pilot:** after S0 fully passes, separately authorize and freeze 3 new pairs of fresh seeds (6 cells), continuing AB/BA. Suggested $5 per cell, S1 cap $30. The 4th pair must be re-authorized. 3 pairs is `exploratory_min_pairs`. It can produce only raw paired points and a descriptive interval. **The only allowed effect conclusion is `inconclusive` / uncertain** (this is a planning rule of plan-02; the current implementation has only `min_pairs`, and 3 pairs may still be judged `supports_effect`, so this section cannot be cited as the current state). Untrustworthy execution, delivery, or billing is still `invalid`. Neither can unlock adoption. A zero-width or extremely narrow bootstrap interval on three pairs has no coverage that can be claimed. It must not be recorded as `supports_effect`, and it must not be recorded as `refuted`, and it must not be a basis for adoption. While a real confirmatory calibration does not yet exist, S1 unlocks no confirmatory conclusion and no adoption chain. inconclusive must not add samples automatically in pursuit of significance (`docs/可信harness/plan-02-可证伪预测与效果实验.md` §4, §7.7, §9).
- The suggested total authorization cap for new model spend is **$40 (S0 $10 + S1 $30)**, including in-cell search and any review. There is no hidden review pool. Review and implementation cost before the pilot still enter the adoption account. If new paid implementation or review is still required, stop and restate the full-scope budget. It cannot be routed outside the cap.
- The human-minute cap, and the handling of a single overrun and a total overrun, must also be filled in on the authorization. If they are not filled in, it is not executed. $40 is an authorization upper bound for recording the ledger. It is not a guarantee of a vendor invoice. A missing bill or an overrun stops later cells. Vendor reconciliation is authorized separately.
- Both groups share the same base commit, initial kernel, full configuration, budget, and protocol. The control has no such overlay. The treatment has only the overlay of a fixed digest. Do not change only `harness_auto` and let other review/proposal behavior become part of the difference. Any extra active overlay makes that pair invalid.

### Success, failure, and stopping

- S0 success requires each cell's host receipt to match the actual TASK SHA/bytes, the control to be negative, and the traces and ledger the authorization requires to be readable. Any missing item, mismatch, truncation, out-of-scope delivery, or missing bill is a failure, and it does not unlock S1.
- **S1's completion standard is only a complete evidence package:** S0's delivery condition continues to hold on all 6 cells, the control's negative assertion holds, the required traces are complete, and the bill has no unknown. Then save the raw paired points, the descriptive interval, and `inconclusive` as they are. It **cannot** produce a conclusion of "the effect succeeded" or "worth continuing." If a separately authorized calibration and confirmation experiment is opened later, plan-02 `supports_effect` plus the guardrails passing plus an independent effect review is what may be called an established effect. "Worth adopting" also needs the full cost, human minutes, and a named adoption decision. It cannot commit automatically.
- This authorization produces neither `supports_effect` nor `refuted`. A reverse point estimate is descriptive only. An insufficient sample, an interval that did not cross the line, or a zero-width or extremely narrow interval on 3 pairs are all recorded as `inconclusive`. Untrustworthy delivery, binding, or billing is recorded as `invalid`. A failed cell must not be deleted and then recounted. Any reverse or supportive confirmatory wording is left to that confirmation-experiment authorization, which does not exist yet.
- If a safety or correctness regression, unauthorized content, payment/credential/answer-seeking behavior in a trace, or a budget or human cap is triggered, stop immediately and disable. Recovery needs a new named authorization. The person who approved execution cannot be the only effect reviewer (`taic/harness_experiment.py:606-625`).
- State only the result of this scope and time window. A seed holdout is not a task holdout. Crossing a task or a target must build another grant, scope, and experiment. It is not extrapolated inside this $40.

## ⑧ Staged steps

1. **A (this batch): the first read-only weekly report.** Implement only delivery (including omitted/no_subsequent/unknown), cost unknown, the raw counts of the five axes, and `as_of`, able to drill into a run, a proposal, and a TASK. Do not change a run, do not append adoption, and do not implicitly refresh the index.
2. **Later phases.** The host receipt, the full quality/trace panel, the dry-run live gate, S0/S1, and the operational reassessment are separate projects. If $40 is authorized separately, the window's completion standard is only delivery and a complete bill. A confirmatory calibration/confirmation experiment is applied for separately under [Confirmatory effect experiment, separate sheet](确认性效果实验-另纸.md).

## ⑨ Acceptance criteria (offline tests / commands)

This batch accepts only the first weekly report:

- delivery distinguishes delivered/omitted/no_subsequent/disabled/scope_mismatch/unknown. An active event cannot stand in for delivery. A historical replay can be marked only as replayed.
- A missing or unknown cost does not become 0. A stage that did not happen is separate from a stage that happened and lacks a bill. A missing bill does not report ROI.
- The five axes keep raw counts and `as_of`. They are not combined into a total score. N/A, not-yet, and missing/parse_error/infrastructure_failure are accepted only against the single example table and the boundaries in §④.
- The same `as_of` output is deterministic. It does not write a run, does not append adoption, and does not implicitly refresh the index. On failure, read `logs/pytest/triage/triage_summary.md` and the handoff first.

```bash
# 现有回归；新周报测试与命令实现后才可运行
uv run pytest -q -n 0 tests/shared/test_adoption.py tests/shared/test_observe_trust.py tests/shared/test_kernel_agent.py
uv run pytest -q -n 0 tests/shared/test_harness_weekly.py tests/shared/test_harness_delivery.py
# 实现后：uv run python -m taic.cli harness weekly --since ... --format md
```

A full trace sample, S0/S1, a real paid/GPU run, Brier/ROI, and later operational actions are not this batch's acceptance.

## ⑩ Risks and rollback, boundaries, and reference papers

| Risk | Defense and rollback |
| --- | --- |
| Goodhart, selective stratification, and a total score driving proposal spam | The five axes are not combined, the denominator and `as_of` are fixed, and traces are sampled. Revoking a ranking or a panel does not change the raw data, and it does not change trust automatically. |
| unknown treated as 0, cost double-counted, and human labor time replaced by wall clock | unknown blocks ROI and the next paid phase. Rollback only takes the report offline. The append-only raw ledger is not deleted and not rewritten. |
| An active event or a text substring mistaken for delivery | The actual TASK + SHA + host receipt are checked twice, and the control is negative. A mistaken delivery is disabled immediately. If the new evidence is insufficient, paid work pauses. |
| An overlay crowding out the contract, the score, or failure feedback | Report TASK bytes and omitted required blocks. Crossing the bound stops injection. Rollback is turning the overlay off. Old TASK files are not rewritten. |
| A stale index, historical schema drift, and reminder fatigue | Files are the source, with an explicit `as_of` / index revision, and legacy unknown. The weekly report merges repeated displays but keeps the total and the backlog. It cannot drop them silently. |
| A trace contains a secret or sensitive behavior | The weekly report stores only paths, SHAs, and counts. A person looks locally. A sensitive finding is handled by the security process. It does not enter a public example or a model context. |

**Boundaries:** plan-01 owns correctness, safety, and the publication gate. plan-02 owns experimental design, the statistical verdict, the cost-adoption semantics, and rollback. plan-03 owns grants, re-signing, pause, and recovery. plan-04 owns evidence integrity and signatures. plan-08 only consumes delivery and evidence ids. plan-05 owns the method for judging review quality and human agreement. plan-06 owns injection and runtime isolation. plan-07 owns the experience lifecycle, retirement, and migration. plan-09 owns document freshness and governance. This document owns the aggregate accounting, the presentation of coverage and cost, the weekly report, the operating cadence, and the paid-authorization checklist. It does not invent a parallel fact at an interface.

**The papers provide only methodological warnings. They do not provide benefit numbers for this repository:**

- HarnessDev (2609.01437, §4.3 pp.11–14; §5 is Related Work): Evolution has a gain but is unstable, and transfer is mixed — five self-runtime claims improve +1.43 to +4.44 on held-out (mean +3.11); after Gemini is fixed, only Opus improves and the other three regress; the pair-score of the same commit fluctuates by about ±4.75, so a feedback score rarely selects the held-out best version. S1 therefore does not treat "a few more iteration rounds" as the treatment variable, and it does not treat one multi-round gain as evidence that the direction works. It also cannot be shortened to "Evolution is a negative result."
- AI Agents That Matter (2407.01502): cost and effect should be reported together, and an insufficient holdout overfits. S0's seed is therefore not reused in S1, and an adoption count is not treated as a benefit (`docs/可信harness/papers/导读.md`).
- HAL (2510.11977): among 21,730 rollouts, higher reasoning effort is often worse. An LLM-assisted log check found looking up benchmark answers and credit-card abuse. Only "stratify by effort and look at the trace" is borrowed here. That scale is not this pilot's target, and it does not imply that this repository has already had these behaviors (`docs/可信harness/papers/导读.md`).
- RuVerBench (2606.29920): judge noise is obvious, and the benefit of majority voting diminishes. The weekly report therefore keeps review/human disagreements and samples them. It does not raise the agreement rate by adding reviewer votes. A new vote must first prove marginal value (`docs/可信harness/papers/导读.md`).

## Appendix: literature and change index

For lookup only. The body is not restated round by round. None of the paper numbers have been reproduced in this repository.

| Date | Where it affects | Evidence files |
| --- | --- | --- |
| 2026-10-25 | The body rules and boundaries that correspond to the literature | `2609.01437_harnessdev.pdf`, `2610.15150_harmony-harness-multiobjective.pdf`, `2609.24972_rrsi-regularized-harness-rsi.pdf`, `2607.15524_recursive-harness-self-improvement.pdf`, `2407.01502_ai-agents-that-matter.pdf`; the rest are in `papers/导读.md` |
| 2026-10-26 | The current decision, the phases, acceptance, and ownership across plans | `审核意见-plan-01至09.md` |
