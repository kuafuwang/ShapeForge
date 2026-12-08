[English](harness收益计分卡-plan.en.md) | [简体中文](harness收益计分卡-plan.md)

# Harness benefit scorecard implementation plan

## Parent task

The goal is not to optimize one operator. It is to judge whether a ShapeForge harness change can bring a recheckable benefit across multiple tasks and multiple backends. Metal uses real-device evidence. The Qingwei NPU currently allows only offline simulation, and device correctness or a performance gain cannot be claimed from that.

This plan does not call a paid model, does not run a GPU, and does not start a search. Whether a later controlled experiment is run must be authorized separately, according to the result of this scorecard.

**Current status (2026-11-21)**: H0 is complete. See [H0 data inventory and frozen conventions](harness-scorecard-H0-2026-11-21.md) and [that inventory](harness-scorecard-inventory-2026-11-21.json). H1/H2 have completed the read-only implementation and the natural-run baseline. See [H1/H2 four tables and the baseline](harness-scorecard-H1-H2-2026-11-21.md) and [the scorecard snapshot](harness-scorecard-2026-11-21.json). `publication_allowed=false`. A before/after difference on natural runs is not causal. The only registered measurement candidate of H3 was completed after user authorization: 16 versus 64 rounds, two pairs of fixed SHAs, AB/BA, 8 cells in all, conclusion `inconclusive`, `adopt_protocol=false`. See [the H3 result](h3-measurement-window-result-2026-11-22.json). No other H3 candidate or speedup-effect experiment has been started.

## Scoring flow at a glance

H0–H3 are four consecutive phases: freeze the statistical conventions, implement the read-only tables, describe the natural-run baseline, and only then consider a separately authorized controlled experiment. A **run root** is the root directory of one independent run; a **cohort** is its group, such as natural or controlled.

```mermaid
flowchart LR
  R["Raw files under runs/<br/>current grants under targets/"] --> H0["H0: identify run roots<br/>freeze cohorts, denominators, and missing-value rules"]
  H0 --> H1["H1: generate four read-only tables<br/>never rewrite historical runs"]
  H1 --> H2["H2: describe the natural-run baseline<br/>association is not causation"]
  H2 --> Q{"Is there a candidate worth testing?"}
  Q -->|"No"| N["Stop or gather natural observations<br/>do not invent an experiment for a number"]
  Q -->|"Yes"| H3["H3: separately authorized controlled experiment<br/>this plan itself grants nothing"]
  H1 --> M["Missing values are null / unavailable<br/>never average speedup across tasks"]
```

## Non-goals

- Do not let the result of conv2d, or of any single operator, stand for the harness benefit.
- Do not average speedups or latencies that sit under different tasks, shapes, dtypes, or measurement boundaries.
- Do not treat an NPU simulation as real NPU evidence.
- Do not treat search best as a published speedup. Fresh confirmation and the search-phase number stay separate.
- Do not adjust the denominator, drop failed runs, remove an interrupted run from the denominator, or write a missing value as 0 in order to obtain an "improvement".
- Do not treat `delivered` as the model having understood it, or as that information being effective.
- Do not open the `observe` index, do not write a derived database, do not create a new phase acceptance package, and do not change the 78-file task-pack closure (`tests/support/live_anchors.json`, `99acb3a6…`).

## Data entry

Read-only use of existing material:

- `runs/**/result.json`, `state.json`, `run_config.json`, `transcript.jsonl`, `ledger.json`
- `candidates/*/report.json`
- `sessions/*/task_delivery.json`
- `paired_comparison.json`, `paired_comparison_recheck.json`, `paired_host_selection.json`
- `harness_proposals.jsonl`, `harness_overlay.jsonl`, `harness_route_m.jsonl`
- `feedback.jsonl`, the self-check ledger, and host-authority reports
- `targets/*/experience.md`, `targets/*/trust.toml`
- Existing read-only audits: `audit-n1`, `audit-seed-decisions`, `audit-seed-recheck`, `audit-route-m`, `audit-dynamic-budget`, `audit-omission-impact`, `audit-omission-content`, `audit-experience`

Do not rebuild or modify a historical run. A missing field on a raw run must be `null` / `unavailable`. It must not be written as 0.

H0 first defines the **run root**, then buckets. An arbitrary subdirectory that contains a marker file cannot be treated as a run. The rules are written into synthetic tests. Directory counts appear only in that inventory. They are not frozen as acceptance numbers:

- Only a `result.json`, `run_config.json`, `state.json`, `transcript.jsonl`, `ledger.json`, or `candidates/` that belongs directly to the run root is a run marker. A root-level `experience_overlay.json` / `render-check/` is only a preparation marker. A file whose path sits inside `agent_work/`, `sessions/`, `candidates/`, `.selfcheck/`, or `__pycache__` does not manufacture a run root upward.
- An experiment parent container with no run marker of its own is not a run. Nested cells are each a run. The parent container's summary, plan, and cost cannot be counted again with the child cells. A recovery cell writes `recovery_of` only when there is an explicit record. Its cost is attributed to the cell the record names. When the attribution is unclear it is marked `unavailable`. It is not guessed, and it is not double-counted.
- `finalized`: the run root has a parseable `result.json`, and it contains `trace` or `task`. This only means the result has landed on disk. **It does not mean the search succeeded.** `stop_reason`, candidate status, and confirmation status are listed separately. `agent_failure` must not be written as `completed_ok`. This is the set that `taic/n1_metrics_audit.py` actually counts today.
- `incomplete_or_aborted`: the run root has no `result.json`, but it has `state.json`, `transcript.jsonl`, or `candidates/`. If there is a ledger it is counted in known cost and interruption. It is not removed from the search denominator.
- `dry_run`: the run root has a root-level `--render-only` record or an equivalent preparation receipt, and it has no `result.json`, `state.json`, `transcript.jsonl`, or `candidates/`. It does not enter the search denominator. It is counted separately. An `experience_overlay.json` inside `agent_work/` is not dry-run evidence.
- A layout that matches no rule enters `unclassified`. The path is listed. It is not forced into a bucket.

Every run root must also have a `cohort`: `natural`, `controlled`, `recovery`, or `unknown`, and `experiment_kind=paid|smoke|paid_smoke|unknown` (paid and smoke may both hold). They are decided by an explicit record in `run_config.json` / `harness_experiment` / the experiment plan. A directory name is only for lookup. It is not classification evidence. A run root is recorded as `natural` only when it was generated under an ordinary target in the orchestrator's standard timestamp layout and has no experiment metadata. A custom, nested, or unclear attribution is recorded as `unknown`. Paid is proved only by an explicit approval or experiment record. Smoke is proved only by an explicit smoke mark. Cost or a name is not used to guess. When an old plan has no `experiment_id`, keep `experiment_id=null`, and separately record `experiment_fingerprint=SHA-256 of the plan bytes` as the grouping key. Do not forge the original experiment id. A controlled experiment, a paired smoke, a recovery, and a nested cell stay separate from natural search. The same file cannot count both as a natural run and as an experiment cell.

## Score dimensions

All five dimensions are kept. A number is emitted only when it can be recomputed from existing files. What cannot be recomputed is marked `unavailable`. A proxy metric is not invented.

### A. Search efficiency

- Session count, candidate count, the count and proportion of candidates that are explicitly `ok`. The denominator follows the candidate statuses in `observe/health.py`: `ok` enters the numerator; `rejected`, `compile_error`, `abi_error`, `unsafe`, `incorrect`, `runtime_error`, `timeout`, and `crash` are listed separately. `old_format` / `unreadable` / `missing` are read states. `unchanged` / `duplicate` were not sent to evaluation. None of them enter the ok-rate denominator.
- The round of the first explicit ok. An ok with `label == "prior"` does not count as a model first-ok. A session with no model ok is `null`. first-ok is run-level. It is not computed once per committee after the run is split.
- A kernel that was not handed in is recognized only by the explicit `agent_no_submission`. `agent_failed`, `provider_failed`, `delivery_rejected`, and `cost_incomplete` are listed separately. They are not folded into "not handed in".
- Run-level cost takes only `result.json.spent_usd`. Model-level cost takes only `model_totals`. The two enter their own tables. They cannot be added, and an experiment parent container and a cell cannot be double-counted. Known ledger divided by the number of non-`prior` model ok candidates is `ledger_cost_per_ok`. When the ok count is 0 the ratio is `null`, and `ledger_spent_without_ok_usd` is given beside it. If any run included in a group's statistical units lacks `spent_usd`, both the ledger numerator and the known-cost-per-ok denominator take only the runs whose cost is known. The ok of a missing run does not enter that denominator, and `cost_complete` must not be true. `model_totals` likewise judges completeness by whether each run that has sessions obtained a matching **finite** `cost_usd` (a matching entry that lacks `cost_usd` also counts as missing cost; a missing completed-ok cannot stand in indirectly). The known-ledger valuation uses only the completed-ok denominator of runs whose cost is known. As soon as any taken run carries `cost_may_be_incomplete=true`, `exact_cost_per_ok` is `null`, and the ledger mean must carry an `incomplete` mark. It is allowed that every current run lacks an exact cost. They must not be dropped in order to emit a number. A recovery cell's cost is attributed, by the explicit `recovery_of`, to the group of the target run/cell. When the attribution is unclear it is not merged into any group's ledger. An attributed recovery cost is not counted again in the recovery's own group, neither in the ledger nor in the per-ok denominator. `elapsed_s` of `report.json` is evaluation time, not model wall clock. The two times stay separate. Whichever is missing is marked `unavailable`.
- The number of decidable pairs and undecidable pairs in the same window. `too_noisy` is undecidable. It is not an error. The known conclusions of an applied pair include only a `diff` / `no_diff` / `regressed` / `too_noisy` that really exists and can be recognized. The first three count as decidable. `too_noisy` counts as known and undecidable. A missing conclusion or an unknown value counts as missing, does not enter `known_units`, and is not treated as known-undecidable. `paired_comparison_recheck.json` and the natural `paired_comparison.json` stay separate. The decidable count of a remeasured seed-decision does not reuse the measurement decidable rate of an applied pair. An ordinary pair has only `elapsed_s`. It must not be labeled `gpu_seconds`. GPU seconds come only from `paired_host_selection.json`, and the session original takes priority over the candidate copy.

### B. Measurement trustworthiness

- The distribution of `timed_by`. `gpu=true` in an old report must not impersonate a GPU timestamp. No `timed_by` is `unavailable`.
- A/A `--control`, the paired ratio interval, `too_noisy`, and undecidable coverage. When a historical `report.json` has no `benchmark.control`, coverage is recorded as `unavailable`. It is not recorded as 0 mismatches. Field coverage uses the **report** as the independent unit: `control_field_reports / reports_total`. All missing is `unavailable`. Partial coverage below H0's 0.8 coverage rate, or below the minimum unit count, is `insufficient`. Only reaching the threshold is `measured`. Actual control runs (`control_runs`, whether the interval contains 1) are counted separately. Coverage must not be written `measured` just because an arbitrary report has the field.
- An identity mismatch is counted only when both sides of the same field really exist and conflict. Single-kernel confirmation looks at `result.json`'s `confirmations[*].identity`. The six-part identity (candidate / geometry / bundle / artifact / native / evaluation) is checked only when the report or the confirmation record really has those fields. `identity_scope=full` and every field the protocol requires agreeing is called `match`. When only some fields are present it is recorded as `partial`. An old report that is missing fields or has no `build` is recorded as `unavailable`. Partial field agreement must not impersonate a full match.
- Fallback, an incomparable speedup, a cross-window ratio, and a mixed measurement boundary are marked separately. When these marks are present, that row's speedup does not enter any summary.

### C. Feedback and knowledge value

- Evidence rank uses `taic/evidence_level.py`: `model_claim`, `model_script`, `host_tool_in_fence`, `host_process`, `human_confirmed`, `simulated`. The rank hangs on a single claim, proposal, or measurement. It does not hang on the whole run.
- Premises are split into `verified` / `unverified` / `downgraded`. A blank premise is `null`. It cannot be written as 0%.
- Whether a refuted premise and its number are still in the original record is counted by whether the record is there. Across runs, "the same claim appeared again" is counted only for a structured proposal that has an exact `proposal_key` or an exact digest. When free text has no such key, the item is `unavailable`. A repeat must not be defined on the spot by clustering.
- `verified` experience follows `audit-experience`: a valid pointer, a missing pointer, a simulation declaration, a target/task mismatch. This is a scope audit of `targets/*/experience.md` in the repository, summarized by target and task. It is not split by model or size.

### D. Information delivery

- Static contract omission must be 0. If that cannot be done, it fails. It is not changed into a proportion.
- Dynamic actual bytes, omitted bytes, and the distribution are read directly from `task_delivery.json`. Situation-layer names follow `overlay`, `host_ledger`, and `peer_unverified` in `taic/dynamic_budget_audit.py`. The peer-tips wording in the prompt corresponds to that third layer. A fourth layer is not opened.
- Other blocks such as NOTES, evidence, and history count omissions separately. `situation delivered` cannot stand in for those blocks.
- A natural run has no preregistered "specified retained item". This item only restates, read-only, an already archived conclusion on a controlled record that carries a retention list. A natural run is marked `not_applicable`. Byte delivery is not "already understood", and it is not "that information is effective".

### E. Governance and backend boundaries

- Whether an authorization has expired audits only the current workspace's `targets/*/trust.toml`: each grant is checked against `taic.trust.current_prompt_sha1(target_id)`, `current_protocol_version()`, `status`, and `expires_at`, and target/task/provider/model/effort/scope are kept. A historical run's `run_config.json` has only `system_prompt_sha1`. That is the orchestrator's SHA-1 of that time's `self.system`. It is not the same value as the SHA-256 prompt-surface fingerprint named `prompt_sha1` inside trust. The two must not be compared with each other. When a historical run has no authorization trace, record `unavailable`. A target-level `authorized=true/false` must not be generated. One model's active grant cannot represent the whole target.
- Metal-only features and general harness features are in separate columns. Only when the input file itself explicitly declares simulation does NPU emit a protocol or simulation metric with `simulated=true` and `publication_allowed=false`. When `runs/` has no natural NPU run, this scorecard's NPU device metrics are `unavailable`. A simulation row is not filled in from a test fixture, and it is not filled in as a device number.
- This scorecard does not revoke automatically, does not promote automatically, and does not propagate one piece of experience to another target.

## Output and grouping

Add a read-only entry, aligned with the existing `taic harness audit-*`. The word `scorecard` is already used for the "outer scorecard" in `tcenv/report.py` and for `tests/shared/test_scorecard.py`. This command is not called `harness scorecard`.

```bash
uv run python -m taic.cli harness audit-scorecard
uv run python -m taic.cli harness audit-scorecard --json
```

The module is `taic/harness_scorecard.py`. The test is `tests/shared/test_harness_scorecard.py`. The output schema is `shapeforge.harness-scorecard.1`. The implementation only parses files under `runs/` and `targets/`. It does not call `observe.index.borrow()`, and it does not call `observe.health.collect()` / `overlay_activity()`, which would borrow that write connection. Status constants in `observe/health.py` may be reused. Session and candidate counts are recomputed from files inside `taic/`.

The four tables below must not be pressed into one Cartesian product. `evidence_level` appears only in the claim table. `protocol_version` and `system_prompt_sha1` are recorded when present and are `null` when absent. They are not called `prompt_sha1`.

1. `run_efficiency`: the key is `target_id / backend / task / dtype / size / committee_signature / cohort / experiment_kind / experiment_id / simulated / lifecycle`. When `experiment_id` is empty, `experiment_fingerprint` is used as the grouping key. The raw row keeps `cell_id` and `recovery_of`. It holds first-ok, finalized and interrupted, `stop_reason`, confirmation status, and the separate coverage of search best and confirmed speedup. `committee_signature` comes from first and second in `run_config.json`. The whole run is not attributed to the one model in `result.json["model"]`.
2. `model_session_efficiency`: the key is `target_id / backend / task / dtype / size / provider / model / committee / cohort / experiment_kind / experiment_id / simulated`, likewise falling back to `experiment_fingerprint` for grouping. The raw row keeps `cell_id`. The session outcome comes from `label / outcome / candidate_status / provider / model / committee` in `feedback.jsonl`. `sessions/` provides only the delivery receipt. `model_totals` provides only that model's aggregate cost. The join of `feedback.label` with the candidate/result trace, the `.retryN` rule, and the recovered-session dedup rule must be frozen in H0. When `candidate_status` conflicts with the outer `report.json`, the outer report wins and the conflict is recorded. A two-committee run may have sessions in two model rows, but the `runs` count stays in table 1.
3. `delivery_and_feedback`: three logical record types are kept, and they do not share a denominator. The unit of `delivery_receipt` is the session, the unit of `claim_evidence` is the proposal/claim, and the unit of `route_m_trace` is the trace. The shared grouping key has at least target/backend/task/cohort/experiment_id. The session label, the proposal key, and the trace id are each row's own identity. Delivered bytes, claim evidence rank, and the route-M gate trace each enter their own counts/ratios. They cannot be spliced into one mixed-denominator table.
4. `experience_and_governance`: experience pointers are summarized by target/task. Trust must list each grant separately, then roll up the counts of active/stale/revoked and similar statuses by target/backend. A target-level authorization boolean must not be emitted.

Each group has `coverage`, `counts`, `ratios`, `notes`, plus the raw path and the generation time. `evidence_kind=real|simulated` and `metric_status=measured|unavailable|undecidable|not_applicable|insufficient` are two independent dimensions. They cannot be written as a mutually exclusive choice of four. H0 freezes a named insufficient threshold and a minimum coverage condition **per metric and per independent statistical unit**, and hands them to the synthetic tests. The thresholds are not changed after the natural runs have been seen. When the run count reaches the threshold but the corresponding field coverage is short, it is still insufficient.

The only quantities that may be rolled upward are run proportions of the same record type, the same cohort, and a homogeneous denominator: the omission rate, the `too_noisy` rate, the `host_process` share, and the not-handed-in rate, and the rollup keeps the lower layer's `insufficient` mark. Speedup, latency, and cost per ok are not merged across task, shape, dtype, or measurement boundary.

## Implementation steps

### H0: data inventory and frozen conventions

- First fix run-root discovery, subdirectory exclusion, the experiment parent container/cell, recovery attribution, and cohort judgment, then list the current `runs/` as finalized / incomplete_or_aborted / dry_run / unclassified.
- Write out missing fields, protocol versions, and real or simulated backends. Finalized is not success. `stop_reason` and confirmation status are kept independently.
- Freeze ok, not-handed-in, first-ok, cost coverage, pair decidability, evidence rank, the identity full/partial field paths, feedback join/retry dedup, and each `insufficient` threshold into tests. Frozen values: run/session/claim/delivery-receipt/paired-conclusion each need at least 5 independent known units, and known-field coverage of at least 0.8. Across tasks, at least 2 tasks. Across backends, at least 2 real backends. Static contract omission still requires 0. The 0.8 rate cannot be applied to it.
- H0's reproducible read-only command is `uv run python -m taic.cli harness audit-scorecard-inventory [--json]`. The modules are `taic/scorecard_contract.py` and `taic/scorecard_inventory.py`. That inventory is saved as `docs/可信harness/harness-scorecard-inventory-YYYY-MM-DD.json`. It outputs only run root/lifecycle/cohort/field coverage. It does not generate the four H1 score tables.
- Check that `system_prompt_sha1` and the trust `prompt_sha1` are not written into the same column. Trust is output per grant, not as a target boolean.
- When a metric cannot be recomputed from existing files, mark `unavailable`. Every current cost being incomplete, or there being no natural NPU run, is a legal result.

### H1: read-only scorecard implementation

- The module lives only in `taic/harness_scorecard.py`. Shared tests do not import a Metal or NPU backend.
- Reuse, do not rewrite: run coverage and pair isolation from `n1_metrics_audit`, layer names and bytes from `dynamic_budget_audit`, omitted body text from `omission_content_audit`, pointer audit from `experience_scope`, and decidability and gate traces from `seed_decision_audit` and `route_m_recheck_audit`. Candidate outcomes and blank premises follow the existing constants in `observe/health.py`. They are not computed again from the index.
- Both the JSON and the human summary show `evidence_kind=real|simulated` and `metric_status=measured|unavailable|undecidable|not_applicable|insufficient` separately. Combinations such as real+unavailable and simulated+insufficient are allowed. They are not pressed into four mutually exclusive columns.

### H2: natural-run analysis

- Describe the current baseline with the four tables. Write only associations. Do not write a before/after difference of natural runs as causal.
- List 0–2 harness changes that are suitable for a later controlled experiment. Zero is a legal result: in that case state which tasks' natural observations should be filled in first, instead of designating an experiment in order to fill a quota.
- The scorecard command prints only to stdout. That snapshot is saved separately as `docs/可信harness/harness-scorecard-YYYY-MM-DD.json`. The human summary is written into `docs/可信harness/实验索引.md`, the "theory and practice comparison" of `docs/可信harness/架构与理论.md`, and `docs/代理反馈.md`. The N5 named in the blueprint is this comparison. A same-named file is not created separately.
- Do not create a phase acceptance package under `tests/support/golden/shared/`. Do not change the task-pack closure.

### H3: a later controlled experiment (not authorized by this plan)

Design it only after H2 has written at least 1 cross-task candidate: the same task, the same candidate, the same seed, the same model, AB/BA stratified by model. Metal and NPU stay separate. NPU still needs real-device authorization before a device effect can be discussed. The budget, the stop condition, and the primary metric are registered in advance.

## Tests and acceptance

- Synthetic runs cover: with ok, without ok, not handed in, first-ok that is only `prior`, unknown cost, every run `cost_may_be_incomplete`, `too_noisy`, fallback, a missing receipt, two committees, an interrupted directory with no `result.json`, a root-level `--render-only`, a simulated NPU declaration, and no natural NPU run.
- Add regressions: an overlay inside `agent_work/` must not become a dry-run; an experiment parent container/cell and a recovery cost must not be double-counted; `agent_failure` must not be written as completed_ok; `.retryN` must not double-count a session; a conflict between feedback and the outer report must be recorded explicitly; partial identity agreement must not be written as a full match.
- Proportion denominators, missing values, the four tables, and the three record types delivery/claim/route-M do not cross wires. Speedup is not averaged. `system_prompt_sha1` is not compared with the trust fingerprint. `peer_unverified` is not counted again as peer tips. When there is no natural NPU run, a row must not be filled in from a fixture.
- Trust must distinguish task/model/scope/prompt/protocol/status per grant. One active grant of the same target must not write the other models as authorized.
- Real `runs/` are read-only, and the overlapping counts agree with `audit-n1`, `audit-dynamic-budget`, and `audit-experience`. The current run count is not pinned.
- Shared tests do not import a backend, and they do not produce an `observe` database write.
- Document integrity, structure, and the related audit tests pass.
- The final delivery includes: the implementation commit, the test numbers, the real scorecard summary, the items that are still undecidable, and whether the next step needs to be paid, with the reason.

## Parent-task report requirement

At the end of each phase, state at the same time: the parent task's overall goal, the related items already done, the remaining items, whether this phase changed the mechanism, the data quality, the evidence, or the effect, and the next step and where the evidence is. Do not report only which functions changed.
