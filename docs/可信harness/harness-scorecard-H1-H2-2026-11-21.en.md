[English](harness-scorecard-H1-H2-2026-11-21.en.md) | [简体中文](harness-scorecard-H1-H2-2026-11-21.md)

# Harness benefit scorecard H1/H2: four read-only tables and a natural-run baseline

Date: 2026-11-21. Plan: [Harness benefit scorecard implementation plan](harness收益计分卡-plan.md). Predecessor: [H0 data inventory and frozen accounting](harness-scorecard-H0-2026-11-21.md).

## Parent task and boundary

The parent task is to judge whether a ShapeForge harness change can bring a reviewable benefit across multiple tasks and multiple backends. H1 changes only the **observation mechanism**: it adds `taic/harness_scorecard.py`, reuses H0's run-root, cohort, cost, and identity accounting and the existing read-only audits, and emits four tables that do not share denominators. H2 changes only **data quality and evidence arrangement**: it analyzes the existing natural runs, saves a snapshot, and writes this human summary.

This phase called no model, ran no GPU, started no paid search, and did not start H3. `publication_allowed=false`. A before/after difference on a natural run is written only as an association, not as a cause. Qingwei NPU still has only offline simulation. It is not device correctness or performance evidence.

`h3_started=false` on the scorecard describes only that **this read-only audit itself** does not start H3 (there is also a clearer `h3_started_by_this_audit=false`). It does not mean the repository has never done H3. The paired-window measurement smoke of 2026-11-22 is an independent experiment the user authorized separately. See candidate 1 below and the [pre-registration](h3-measurement-window-plan-2026-11-22.json) / [result](h3-measurement-window-result-2026-11-22.json). This audit does not rewrite or extend that evidence.

## Reproducible entry and snapshot

```bash
uv run python -m taic.cli harness audit-scorecard
uv run python -m taic.cli harness audit-scorecard --json
```

Implementation: `taic/harness_scorecard.py`. Tests: `tests/shared/test_harness_scorecard.py`. The schema is `shapeforge.harness-scorecard.1`. The full snapshot: [harness-scorecard-2026-11-21.json](harness-scorecard-2026-11-21.json).

The command reads only `runs/` and `targets/`. It does not call `observe.index.borrow()`, `observe.health.collect()`, or `overlay_activity()`, and it does not write a derived database. Sessions and candidates are recomputed from files. It may reuse the status constants in `observe/health.py` and the layer names and thresholds of the existing audits.

**Recomputation of 2026-11-22 (the same command, not new data):** this round changes only missing-value and denominator accounting. The run/inventory counts, the ledger `$106.804398`, and the known `model_totals` total `$95.398035` are unchanged. Four concrete items:

1. When no report has `benchmark.control`, `control_field_coverage_rate` stays `null`. The old output wrote `0.0`. Only when the field exists but coverage is partial is the judgment made by `reports_total`, H0's minimum unit, and 0.8 coverage.
2. `cost_usd=0.0` in `model_totals` is no longer a known cost when `sessions_with_cost=0` (two unknown `gemm_silu` groups change from `0.0` to `null`). Partial coverage where `sessions_with_cost < sessions` is no longer marked complete. The numerator of the exact ratio uses `model_totals_cost_usd_fully_covered`, which contains only fully covered runs.
3. The unit of `evaluated_rate` / `no_submission_rate` is every logical session in that group. An unknown outcome only lowers coverage.
4. Experience rates apply H0's claim-level minimum unit of 5.

The text summary also changes: a missing or zero receipt prints `null`. Only a real, complete zero omission prints `0`. The numbers below have been updated to the new accounting, and they match `harness-scorecard-2026-11-21.json`.

## This inventory

| Dimension | Measured |
| --- | ---: |
| Legal run roots | 148 |
| finalized / incomplete_or_aborted | 104 / 44 |
| dry_run / unclassified | 0 / 0 |
| natural / controlled / recovery / unknown | 66 / 8 / 0 / 74 |
| evidence_kind real / simulated / unavailable | 63 / 0 / 85 |
| experiment_kind paid / smoke / paid_smoke / unknown | 7 / 0 / 0 / 141 |
| Experiment parent containers (not counted as runs) | 3 |

These numbers equal the lifecycle and cohort counts of the H0 inventory item by item. `finalized` only means `result.json` has been written. It does not mean the search succeeded. `stop_reason`, candidate status, and confirmation status are kept separately.

## 1. run_efficiency (unit: run)

The read-only baseline of natural runs:

- 66 natural run roots: 39 finalized, 27 incomplete_or_aborted. The 27 interrupted runs have no `result.json`. Their candidate counts are `null`. They are not filled with 0.
- 48 runs have `feedback.jsonl`, 288 logical sessions in all. 18 natural runs have no feedback file, so the natural session total is a **known part**, and `sessions_complete=false`.
- Among the 39 finalized runs that have a trace, the candidate statuses are: 248 `ok`, 2 `incorrect`, 20 `unchanged`, 6 `duplicate`. `unchanged` / `duplicate` were not sent to evaluation and do not enter the ok-rate denominator. The ok rate is **248/250 = 99.2%**.
- Time to the first model ok: all 39/39 finalized natural runs have a model ok that is not `prior`. A `prior`-only first-ok is 0. first-ok is at run level. It is not computed once per committee after a split.
- `confirmed_status=ok` has 39 runs. There are only 35 confirmation-record files. All 35 are **partial identity**. None has all six fields of candidate, geometry, bundle, artifact, native, and evaluation at once. `identity.kind=match` in an old record is counted separately as a legacy match. It is not passed off as a full match.
- Natural pairs: 12 not applied, 27 applied; **1** decidable, **26** `too_noisy` (the `too_noisy` rate is 26/27 = 96.3%; the denominator is homogeneous, so it can be reported as a whole; the decidable 1 is only a count, and is not used alone as a stable rate). The conclusion grades treat `diff` / `no_diff` / `regressed` as decidable, `too_noisy` as known but not decidable, and missing/unknown as not known. All conclusions of the 27 natural applied items are recognizable (`paired_conclusion_known=27`, unknown=0). `metric_status` grouped by run is `measured` for conv2d small (19 paired conclusions, 0 decidable) and conv2d paper (7, 1 decidable), and `insufficient` for gemm_silu (1), so 1/27 cannot be treated as a sufficiency mark of a single metric. An ordinary pair with no `timed_by` is recorded as `unavailable`. 27/27 are unavailable. An old `gpu=true` is not passed off as a GPU timestamp.
- Exact-SHA remeasurement is a separate column: 27 items, 13 diff, 4 no_diff, 10 too_noisy. Under the seed-decision accounting, 13/27 = 48.1% are decidable (only `diff` plus a direction can support or oppose replace; `no_diff` is a known conclusion but does not by itself support replace), and all have `timed_by=gpu_timestamp`. Remeasurement is not mixed with natural pairs, and the seed-decision decidable count here is not mixed with the measurement decidable rate of applied pairs.
- A/A control: field coverage is judged by grouping on **independent report units**. Actual control runs are counted separately. Of 289 natural candidate reports, **0** have a `benchmark.control` field. Coverage is `unavailable` and the rate is `null` (not `0.0`). It cannot be written as "0 mismatches." Repository-wide, 16 reports have the field but the value is null, spread across 3 unknown groups: 10/10 reach 5 independent units and coverage is `measured`; 2/2 and 4/4 are short of 5 units and coverage is `insufficient`. Actual A/A control runs are still 0. One report having the field no longer writes the whole group as `measured`.
- Cost: all 66 natural runs have `spent_usd`. The 39 finalized total **$99.179895**, the 27 interrupted total **$7.624504**, and all natural runs total **$106.804398**. 65 have `cost_may_be_incomplete=true`, and 1 has unknown completeness. `exact_cost_per_ok` of every natural group is `null`. 9 natural groups have no model-ok candidate. They report only `ledger_spent_without_ok_usd` (total $7.624504) and do not produce a per-ok ratio. The denominator of known cost per ok comes only from runs whose cost is known: repository-wide, 5 runs lack `spent_usd` (all in the unknown cohort, 0 model ok). They enter neither the numerator nor the denominator, so the natural-run numbers are unchanged. The same holds for `model_totals`: 31 runs that have sessions lack the matching model's `model_totals` / `cost_usd` (14 natural), and 58 completed-ok sessions sit outside the known-cost denominator (17 natural). Every `model_totals_cost_per_ok` is still `null`. The known ledger cannot be divided by every session ok.
- A ledger per-ok value is only a single-row reference. It is not averaged across task or shape: conv2d small (the 32-run group) 0.329, the three single conv2d paper runs 0.379/1.322/1.868, flash_attention paper 0.791, gemm small 0.360, gemm_silu small 0.168, relu paper 0.009 (dollars per model ok). These are ledger valuations. They are not a provider statement, and they are not an exact cost.
- 27 natural runs' speedup rows carry a `missing_confirmation` mark. 1 carries `mixed_measurement_boundary`. Every speedup is listed only as a single-run value, with `included_in_average=false`, and enters no aggregate.

Controlled and unknown cohorts are not merged with natural runs: 8 controlled runs (7 paid) keep experiment_id/fingerprint, cell_id, and recovery_of. The 74 unknown remain unknown. A directory name is not used to pass them off as a natural search or a recovery run. Recovery cost is attributed by `recovery_of` to the group of the target run/cell: the target group's ledger and known-cost per-ok denominator receive that cost, and the recovery's own group keeps only the original description and is not counted again. When the target is missing or ambiguous, only `unattributed_recovery_cost_usd` is recorded, and it enters no group ledger. This snapshot has no recovery run. Those fields are all 0 / `null`.

## 2. model_session_efficiency (unit: session)

The 288 logical sessions of natural runs, aggregated by provider/model/committee. The underlying 19 natural groups are also split by keys such as task/dtype/size/lifecycle. The table below aggregates session counts only. It does not merge ok rates across groups:

| provider / model | committee | sessions | evaluated | unchanged | agent_failed | unknown | ok sessions | known `model_totals` cost |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| deepseek / deepseek-flash | first | 174 | 162 | 9 | 1 | 2 | 157 | $44.030415 |
| deepseek / deepseek-flash | second | 94 | 82 | 11 | 0 | 1 | 80 | $27.486571 |
| moonshot / kimi-k3.1-pro | second | 13 | 12 | 0 | 1 | 0 | 11 | $20.339772 |
| kimi-code / k3.1-pro | second | 6 | 6 | 0 | 0 | 0 | 6 | $3.541277 |
| moonshot / kimi-k3 | second | 1 | 0 | 0 | 1 | 0 | 0 | none |

- Session outcomes total: 262 evaluated, 20 unchanged, 3 agent_failed, 3 unknown; **0** explicit `agent_no_submission`. `agent_failed` is not the same as no kernel submitted. Even if a failed session carries `candidate_status=ok`, it is counted only in `failed_outcome_with_ok_status`, not in `completed_ok_sessions`. `unknown` is not a failure: it stays in the unit denominator and only lowers coverage. The units of the repository-wide `evaluated_rate` therefore change in 6 groups: the natural deepseek/first conv2d paper interrupted group 2→3, deepseek/second conv2d small finalized 84→85, the relu interrupted group 0→1, and 3 pure-unknown groups in controlled/unknown 0→1. Status is unchanged (the three groups whose known units are still ≥5 and whose coverage is ≥0.8 are still `measured`; the rest were already insufficient). Coverage shortfalls of the form "5 known, 2 unknown" are pinned by a synthetic regression. Table 1's `no_submission_rate` uses the same denominator rule, so the units of 5 groups change with it.
- Candidate families on the session table: 254 ok, 2 non_ok, 26 not_evaluated, 6 unavailable. This is **not the same unit** as the candidate denominator of table 1: some feedback rows have no corresponding outer trace. The ok counts of the two tables are not forced into alignment.
- `feedback.candidate_status` conflicts with the outer report 0 times. `.retryN` deduplication is 0 rows. When a candidate `report.json` exists, it takes priority over the trace in `result.json`, and then falls back to feedback. If a conflict appears, the outer report takes priority and the conflict count is kept.
- The known aggregate cost of `model_totals` totals **$95.398035**, covering 269 sessions and 11 model groups. It comes only from `result.json.model_totals`. It is a different unit from the ledger of all natural runs, $106.804398 (the finalized part is $99.179895), and **they cannot be added**. Every group that has `model_totals` carries an incomplete mark or unknown completeness. Every `model_totals_cost_per_ok` is `null`. The known-cost denominator covers only runs whose cost is known: 14 natural runs that have sessions lack the matching model's `model_totals` / `cost_usd` (1 of them is a run whose bill sample covers only part of the sessions), and 17 completed-ok natural sessions sit outside the denominator (repository-wide, 31 runs and 58 completed-ok sessions). The 269 `model_totals` sessions and the 288 logical sessions are not the same denominator. Completeness is judged by whether each run that has sessions obtained a matching **finite** `cost_usd`: a matching entry that lacks `cost_usd` also counts as missing cost, and it is not let through because that run has only failed sessions. `cost_usd=0.0` with `sessions_with_cost=0` is a missing sample. `sessions_with_cost < sessions` is partial coverage. Neither counts as a complete cost. The known total `$95.398035` still includes billed amounts from partially covered rows. The numerator of the exact ratio uses a separate `model_totals_cost_usd_fully_covered` (natural **$94.730156**, repository-wide $125.645637), which contains only fully covered runs, the same set as the completed-ok denominator. In the real snapshot, `runs_with_model_total_without_cost=2` (repository-wide, both p2u recovery rows with `sessions_with_cost=0`) and `runs_with_partial_model_cost=3` (1 natural, 2 unknown). Missing entries in natural groups are still 0. All three branches are pinned by synthetic regressions. The completed-ok known-cost denominator of the natural deepseek/second conv2d small group therefore drops from 74 to 71, and its fully covered cost is $24.769156 (billed $25.437035).

## 3. delivery_and_feedback (three record types, denominators not shared)

### delivery_receipt (unit: session)

233 natural `sessions/*/task_delivery.json`:

Omitted bytes in the text summary are summed only when every group carries a real integer. If any group is `null` because a field is missing, print `null` and do not fill 0. Only an omission that is complete and really 0 prints `0`. `None` in the underlying table was not rewritten as 0.

- Static contract: delivered **3,726,732 B**, omitted **0 B**, 0 violations. Static omission remains a hard condition that must be 0. It was not rewritten as a rate.
- Dynamic region: delivered **1,022,772 B**, omitted **292,213 B (22.22%)**; 145/233 receipts have a dynamic omission; `over_budget=0`; the byte account fails to close 0 times.
- Unified situation block: 177 delivered, 56 empty; delivered **597,683 B**, omitted **0 B**.
- The three situation layers (the layer names of `dynamic_budget_audit`): `overlay` 0 B, `host_ledger` 0 B, `peer_unverified` delivered 588,656 B / omitted 0. Delivery of the situation block does not mean the model understood it, and it does not mean the information is effective. No fourth layer was opened here.
- Other blocks count omissions separately: previous NOTES **176,304/353,521 B (49.87%)**, the current scene 5,386/228,855 B (2.35%), the most recent history 24,135/26,196 B (92.13%), on-site evidence 35,460/44,461 B (79.76%), and the self-check control 50,928/64,269 B (79.24%).
- Natural runs have no pre-registered specified retention items. `specified_retention=not_applicable`. If a controlled record in `runs/` carries a retention list, it is restated read-only; otherwise `unavailable`.
- Repository-wide, `render-check/` receipts are counted separately as 1 and do not enter the session denominator. An overlay under `agent_work/` is not dry-run evidence.

### claim_evidence (unit: proposal/claim)

- 250 natural structured proposals; 208 have an explicit evidence_level. After normalization by the frozen rule: 202 `model_claim` (42 of them unlabeled, using the default of `summarize_levels`), 46 `model_script`, 2 `host_process`; 0 `human_confirmed`, 0 `simulated`. Explicit `host_process` is 2/208 = 0.96% of explicit labels.
- 1,586 natural feedback claims: premise `verified` 500, `unverified` 82, `downgraded` 13, blank 991. A blank stays `null`. It is not written as 0% verified. Among the 595 explicit premises, verified is 84.0%, unverified 13.8%, and downgraded 2.2%.
- All 13 rejected premises still carry their body text in the original record (13/13). Numbers were not deleted because the status changed.
- Cross-run duplicates use only an exact `proposal_key` / `claim_digest`, and are isolated by cohort and experiment group (structured / distinct keys / repeated keys / occurrence count): natural 250/244/6/12; the three controlled experiment groups are 12/10/1/3, 5/5/0/0, and 2/2/0/0; unknown 18/16/1/3; 0 unstructured free-text items with no key. `0445afadadc5ca4d` is in 1 natural run and 1 unknown run. `9a10fcbfdca2b3ec` is in 3 controlled runs and 1 unknown run. They are not counted across cohorts. When free text has no such key, the item is `unavailable`. This snapshot has no such row.
- evidence_level hangs on a single proposal. It does not hang on a whole run.

### route_m_trace (unit: trace)

- Real `harness_route_m.jsonl` of natural runs is **0 rows**. Natural coverage is `unavailable`, not a success rate of 0%.
- Repository-wide there is only 1 real gate trace, from a route-M shadow run in the unknown cohort: conclusion `too_noisy`, all five gates `not_run`, `shadow_written=false`, and 0 B injected. It is mechanism evidence. It is not a route-M effect, and it is not a deliverable shadow.

## 4. experience_and_governance (experience pointers / trust per grant)

### Experience pointers

- 2 `targets/*/experience.md` (including an empty template), 15 sections: 14 verified, 1 reported.
- All 16 pointers are well formed and present; 0 missing, 0 invalid, 0 warning, 0 simulated sections.
- Rates are also judged by H0's claim-level minimum independent unit of 5: gemm and gemm_silu each have only 1 section / 1 pointer, so `pointer_valid_rate`, `pointer_existing_rate`, and `verified_rate` are all `insufficient`. Only the unknown-task group (13 sections / 14 pointers) is still `measured`. A small number of pointers is no longer sufficient evidence.
- 13 sections are legacy (missing the problem, the chip, or the landing point), and the task scope is unknown. Only gemm and gemm_silu have 1 section each that lands on a concrete task. 2 sections enter the input of a human promotion review, but this phase does not promote, does not change Confidence, and does not propagate across targets.

### Trust

Each grant is compared with the current `current_prompt_sha1(target_id)`, `current_protocol_version()`, `status`, and `expires_at`:

| target / backend | task | provider / model | effort | status | scopes |
| --- | --- | --- | --- | --- | --- |
| apple-m4-max / metal | conv2d | deepseek / deepseek-flash | high | active | overlay:premise, overlay:tip |
| apple-m4-max / metal | conv2d | moonshot / kimi-k3 | high | stale_prompt | overlay:premise, overlay:tip |
| apple-m4-max / metal | conv2d | moonshot / kimi-k3.1-pro | high | stale_prompt | overlay:premise, overlay:tip |

- 0 expired, 0 suspended, 0 revoked. The two stale_prompt rows only say the prompt-surface fingerprint has changed. They do not stop authority automatically, and they do not re-sign automatically.
- There is no target-level `authorized=true/false`. One active grant does not mean the other models of the same target are authorized.
- `run_config.system_prompt_sha1` is the orchestrator's SHA-1 of that session's `self.system`. It is not the same value as trust's `prompt_sha1` (the prompt-surface SHA-256). This scorecard does not compare them with each other.

## Backend boundary and items that cannot be judged

- The only real backend is Metal: 63 runs declare real, 50 Metal runs do not declare it, and 35 runs are missing the backend entirely (unknown). There is only **1** real backend across them, and `cross_backend_status=insufficient`.
- `runs/` has no natural NPU run. `simulated` runs are 0. NPU device metrics are `unavailable`. Simulated rows are not filled in from a test fixture. Metal-specific functions (GPU timestamps, A/A control, a fallback provider) and general harness functions (delivered bytes, trust, the experience audit) are in separate columns.
- `effect_assessment=insufficient`: natural runs have a decidable ok rate for 5 tasks (conv2d, flash_attention, gemm, gemm_silu, relu), but only 1 real backend. `effect_claim_allowed=false`.
- Explicitly not decidable or missing: `exact_cost_per_ok=null` for every natural group; natural A/A coverage `unavailable`; natural-pair timed_by `unavailable`; 35/35 confirmation records are partial identity; 0 natural route-M rows; NPU device metrics `unavailable`; 13/15 experience sections are legacy/unknown task; 18/66 natural runs lack a feedback file; 27/66 natural runs are interrupted.
- Speedup, latency, and cost per ok are not averaged across task, shape, dtype, or measurement boundary. A before/after difference on a natural run is not a cause.

## Later candidates (0–2, none executed as part of this phase)

**Candidate 1 (measurement coverage, not a speedup effect): a paired window / round-count A/B.** The same task, the same candidate, the same seed, and the same model, one AB/BA group each on `conv2d/fp16/paper` and `gemm/fp16/small`: the control group (the side without the change) uses the existing natural-pair protocol, and the treatment group (the side with the change under test) only widens the round count / buffer-group count of the same window. The primary metrics are the **decidable pair ratio** and the interval half-width. `too_noisy` does not count as success, and no speedup is published. It only checks "whether the current pairing can produce a decidable conclusion." It does not check whether the harness raises search speed. It needs a separate approval. The budget, the stopping condition, and the sample size are pre-registered. This phase does not design it and does not execute it.

**Candidate 1 was executed on 2026-11-22 after the user's H3 authorization:** existing candidates, no model call, control 16 rounds, treatment 64 rounds, AB/BA on each of two fixed SHAs, 8 cells in all. All finished, and both groups are diff. The conv2d interval widens on AB and narrows on BA. gemm narrows in both orders. But both control pairs were already fully decidable. The result is therefore only a single-pair smoke `inconclusive`, `adopt_protocol=false`. The default of 16 rounds is not changed, and there is no speedup or cross-task effect conclusion. See the [H3 pre-registration](h3-measurement-window-plan-2026-11-22.json) and the [H3 result](h3-measurement-window-result-2026-11-22.json).

**No speedup-effect candidate is listed.** The existing natural runs have only one real backend, and NPU is simulation only. Any cross-backend harness-benefit conclusion is not decidable. Natural observation on a second real backend (or a real NPU device) should be filled in first, and new confirmation records should carry the six identity fields. Otherwise H3 can only repeat a single-operator conclusion on a single Metal task, and it cannot answer the parent task.

## Tests and the next step

- `tests/shared/test_harness_scorecard.py`: **52 passed**. Coverage includes with and without ok, no kernel submitted, a prior-only first-ok, unknown and incomplete cost, the per-ok denominator when known and missing cost are mixed, a missing `model_totals` entry, an entry present but missing `cost_usd`, `cost_usd=0.0` with `sessions_with_cost=0`, partial coverage where `sessions_with_cost < sessions`, the exact numerator and denominator being the same set when full coverage and partial coverage are mixed, too_noisy, a missing pair conclusion, a decidable no_diff, fallback, a missing receipt, two committees, interruption, render-only, a simulated NPU, agent_work not mistaken for a dry-run, parent containers / cells / recovery not double-counted, resolved and unresolved recovery attribution, an agent_failure not counting as success, a retry not double-counted, a conflict between feedback and the outer report, a candidate report taking priority over the trace, partial identity, static-contract omission, a controlled retention list, cross-cohort proposal duplicates not counted against each other, control-field coverage missing / 1/5 and 5/5, an unknown outcome not leaving the denominator, the minimum unit of experience rates, null and a real zero in the text summary (including unavailable when the receipt is zero), the CLI, real runs read-only, and overlap with the existing audits.
- Related focused regressions (H0 inventory, N1, dynamic budget, omission impact/content, experience scope, seed decision/remeasurement, route M, the harness CLI, structure, document integrity): **86 passed**. The theory record (`test_feedback_evolution.py`): **50 passed**.
- Order regression of `prepare_session`: `tests/shared/test_experience_overlay_injection.py` adds 3 nodes — when a non-seedless experience summary is rejected, the working directory has no seed kernel, report.json, experience.md, or device.md; on a normal render, the seed, report.json, the files list, and the summary are the original bytes; seedless keeps an existing report.json (the old rule) and does not receive a seed. Under the old order the first node failed (reproduced independently). The other two are guard tests that preserve bytes and preserve seedless.
- The full safe CPU suite was run once: **5,677 passed, 13 skipped, 38 failed**. 2 of the failures were introduced by this work and have been fixed: the scorecard's real-run overlap assertion assumed a fixed file set when a parallel test temporarily produced an extra receipt; the theory-record reviewer used a new session and did not follow the self-review lineage the test requires. The other 36 are pre-existing or environment failures, classified below. No test was deleted, no GPU node was skipped or xfailed, and no assertion was loosened.
- Accounting note: the records left by the implementation session are focused 33, related regressions 95, and the full suite 5,677/13/38. After the previous independent review added 2 regressions (scorecard + H0 inventory), that was 41 passed. This round made a minimal fix for 4 reproducible blockers and added 7 regressions (a mixed-cost run, a partial missing `model_totals`, an entry present but missing `cost_usd`, mixed recovery attribution, a missing pair conclusion, a decidable no_diff, and control 1/5 and 5/5). Scorecard + H0 inventory is **48 passed**. N1, dynamic budget, omission, experience, seed, route M, and the harness CLI were rerun separately (**45 passed**), as were structure, document integrity, and the theory record (**71 passed**). The full safe suite was not rerun. The 36 pre-existing or environment failures therefore stay under the implementation session's classification, and are not written as an independent re-verification.
- Recomputation check: after regenerating the snapshot from the current absolute paths `runs/` and `targets/`, the natural-run counts, candidate counts, pairs, ledger, and `model_totals` numbers are unchanged, except for `generated_at_unix`, new metric fields and notes, and `control_field_coverage` of two unknown groups (2/2 and 4/4 corrected from `measured` to `insufficient` because they are short of 5 independent units). Wrong numbers were not kept in order to "expect no change."
- The last recovery-coverage item was fixed directly by the parent session: the units of a cost ratio now follow `cost_owner_root`. ok units of a resolved recovery enter only the target group. An unresolved recovery enters no cost units. The original `model_ok_candidates` is unchanged. A synthetic regression asserts directly that the target group's ledger and exact coverage are both `{units:2,known_units:2}` and that the recovery group's are both `{units:0,known_units:0}`. The parent session's rerun of the scorecard plus H0 is **48 passed** (48 is the count of the rerun in the round that finished these four blockers; regressions were added after that, so the latest count for the scorecard file alone is the `tests/shared/test_harness_scorecard.py` line at the start of this section, and the H0 inventory is counted separately). The real snapshot only adds the `cost_units_model_ok` audit field. After that field is removed, it matches the pre-fix snapshot field by field.
- Classification of pre-existing or environment failures: acceptance governance's `worktree_head` is not registered (HEAD 33c9c01 has no corresponding epoch); the trust.toml anchors of bitdelta/gemm_silu have drifted (trust was not modified); numeric markers in the observe template, and the kernel_agent self-check summary, are pre-existing failures; AF_UNIX, process permissions, and host-environment failures of selfcheck/selfcheck_bridge; process permissions of children/run_detached/triton_baseline; track_mt1b is missing the `hmz` module; remote_job_engine times out in the parallel suite but passes alone. They are not this scorecard's code path.
- `git diff --check` passed. There was no GPU, model, paid search, or H3. `tasks/`, the `tcenv` task pack, the prompt, trust, historical runs, historical acceptance evidence, and the H0 frozen thresholds were not modified.
- Candidate 1 has been executed within the boundary above. No further samples are added. The next step is to fill in natural observation on a second real backend or NPU. No other H3 candidate has been approved or started.
