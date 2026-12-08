[English](plan-02-可证伪预测与效果实验.en.md) | [简体中文](plan-02-可证伪预测与效果实验.md)

# plan-02: falsifiable predictions and effect experiments

Status: **this batch's cost ledger, repetitions, and pair identity are implemented (2026-11-03), and the offline tests pass. No real experiment was run, and the effect is not verified.** The rest of the design is archived. By default no model is called and no GPU is used. Raising the TASK budget is registered only as a falsifiable candidate. This batch does not implement it.

## Flow at a glance

A **paired experiment** compares the control and treatment on the same pre-frozen seeds. `repetitions` repeat measurement of the same seed pair; they do not increase the number of independent pairs.

```mermaid
flowchart TD
  A["Freeze the change, configuration, and<br/>pair_index + seed + repetition"] --> B["Control and treatment"]
  B --> C["Collect each side's<br/>transcript.jsonl / ledger.json"]
  C --> D{"Ledger reconciliation and pair identities complete?"}
  D -->|"No"| X["ExperimentError or inconclusive<br/>never fill zero or pair by array position"]
  D -->|"Yes"| E["Fold repetitions inside each pair<br/>then compute the paired effect"]
  E --> F["A named person reviews the effect<br/>this is not kernel publication"]
```

What is complete now is the ledger and identity rules plus offline tests, not a real effect result from this figure.

## Review repair (2026-11-03)

The two reconciliation holes found by the independent review are fixed. When `ledger.json` is missing or `requests` is empty, an unvouchered difference is no longer recorded as a non-session review cost. When `transcript.jsonl` has no billed session, `ExperimentError` is raised even if `spent=0`. Two regressions were added. The original error order of "transcript total greater than ledger" and "ledger has an extra session" is kept. `unaccounted` produced by a historical resume is still treated fail-closed. The old ledger was not loosened for compatibility.

## Current decision

- **Input**: `taic/harness_experiment.py`, `taic/modelcost.py`, `transcript.jsonl` / `ledger.json`, the existing mock runs, and the overlay-render switch of `_session_brief`.
- **This batch first does the cost ledger**: `collect_arm` is changed to reuse the session aggregation in `taic/modelcost.py`, reading the `agent` rows of `transcript.jsonl` and `ledger.json`. **`cost_usd` is not double-written into `feedback.jsonl`.** This is a hard block on a real run, not an optional optimization.
- **This batch next fixes `--repetitions`**: unify `len(seeds) == pair_count * repetitions`. The v1 upgrade recomputes `pair_count` from repetitions. It is no longer written as `len(seeds)`. The offline tests for out-of-order, missing, and duplicate are already passing in §1.6. When the plan was first added they did not exist yet.
- **Pair identity**: control/treatment are joined by `pair_index + seed + repetition`. `:494` and `:526` are not the same kind of truncation, but both currently pair by position. They are changed together. A third kind of experiment is not opened.
- **This batch does not**: new prediction fields, a `paired_required` experiment, a real calibration, a confirmatory verdict, paid calls, or a GPU. `TASK_MAX_BYTES` is not filled up according to the window. "Whether a higher budget is better" is only a later falsifiable candidate. The confirmatory design is in [确认性效果实验-另纸.md](确认性效果实验-另纸.md). The full old design is in the [archive](archive/plan-02-可证伪预测与效果实验.md).
- **Finished artifacts**: the offline reconciliation after the ledger reading change, and the offline records joined by pair identity. On failure, read `logs/pytest/triage/triage_summary.md` and the handoff first. Before the tests have landed, they must not be written as already passing.

## Current code check (facts of 2026-11-02, the **before-the-change** state rechecked on 2026-11-03; the repair result is in §1.6)

- **Hard block**: `collect_arm` (`taic/harness_experiment.py:362`) reads `_experiment_feedback_records` at `:399` (`:347`; the file is `feedback.jsonl`). When there are records, `:406-411` requires a finite `cost_usd` on every row and reconciles it with `result.spent_usd`. When there are no records but `spent > 0` or there is a trace, `:402` raises `an experiment needs a complete per-session cost ledger`. The feedback records written at `taic/orchestrator.py:2846-2881` have no `cost_usd`. Therefore any real run fails. Only synthetic test data can pass.
- **Authoritative ledger**: `Totals` at `taic/modelcost.py:45` aggregates only `event=agent` rows (`:61`). `from_events` is at `:105`, `from_path` at `:117`. `docs/架构/数据层.md:87` makes `ledger.json` the summary authority. Non-session charges such as review are also in `ledger.json`. This batch reuses that aggregation. It does not write another copy of dollars into `feedback.jsonl`.
- **Convention**: only dollars and tokens, plus self-check GPU seconds (the cap at `taic/kernel_agent.py:115` is 120 seconds, accumulated at `:1294`). `first_eligible_cost_usd` / `first_eligible_elapsed_s` (`harness_experiment.py:21`, taken around `:436`) are the cumulative amounts up to the first qualifying candidate. They are not the cost of a single kernel. There are no active hours, and there is no wall-hours summary.
- **`:494` and `:526` are not the same shape.** `paired_effect` at `:494` is a bare `zip(left["samples"], right["samples"])`. When the lengths differ, `:506-509` uses `max_missing_fraction` (default `0.0`, `:186`) to judge inconclusive. The guard at `:523` first requires the two sides' samples to be the same length. If they are not, it records them in `guards` and `continue`s, so the zip at `:526` no longer truncates silently. Both places still pair by position. `pair_index` appears only in the cell record at `experiments/harness_runner.py:76`. `collect_arm` and `paired_effect` do not read it. samples are still a bare list of numbers.
- **`--repetitions>1` is unusable.** `make_plan` (`:232`) writes `pair_count = len(seeds) // repetitions`. The v1 upgrade (`:260`) writes `pair_count` as `len(seeds)`. `read_plan` at `:276` requires `pair_count == len(seeds)`, and at `:300` requires `len(seeds) == pair_count * repetitions`. The latter two can hold at the same time only when `repetitions == 1`. Therefore `repetitions>1` is necessarily refused at `:276`. `tests/shared/test_harness_experiment.py:25` constructs only `repetitions: 1`. There is no case for out-of-order, missing, duplicate, or `>1`. Those cases are planned additions. They do not exist yet, and they must not be written as already passing.

## 1. Fix the existing errors first. Do not enlarge the experiment framework

### 1.1 Cost ledger

`collect_arm` stops reading `cost_usd` row by row from `feedback.jsonl`. Session dollars and tokens are aggregated by `modelcost.Totals` from the `agent` rows of `transcript.jsonl`. Non-session charges such as review are read from `ledger.json`, consistent with the authority in `docs/架构/数据层.md:87`. A `cost_usd` field is not added to `feedback.jsonl`, and a parallel bill is not backfilled for an old run.

When reconciliation fails, the transcript is missing, or `spent_usd` does not match, the result is `invalid/inconclusive`. It must not be filled with 0. `first_eligible_cost_usd` continues to mean the cumulative dollars up to the first qualifying candidate. It is not changed into a single-kernel cost, and active hours or wall-hours are not introduced.

### 1.2 Pair identity

Both `:494` of `paired_effect` and `:526` of the guard still pair by array position, but the guard already has an equal-length pre-check and the primary metric does not. What is fixed is the identity. The two places are not described as the same silent truncation.

The planned record shape is `{seed, repetition, pair_index, order, arm, run_digest}`. Today's samples do not have these fields. `pair_index` exists only in the runner's cell record.

- control/treatment must be joined by the same `pair_index + seed + repetition`. An array index is not an identity.
- An entry that is missing, duplicated, unmatchable, or whose digest does not match must be an explicit `invalid/inconclusive`. It must not be silently dropped and then recomputed. `:494` no longer relies only on `max_missing_fraction` to absorb a misalignment.
- The `order` of AB/BA is used only to report a time trend. It cannot be used for pairing.

### 1.3 `pair_count`, seeds, and repetitions

Freeze one self-consistent definition: `len(seeds) == pair_count * repetitions`, and `pair_count` is the number of independent seed pairs.
A repeated seed can come only from a repetition declared in advance. It cannot increase the independent pair count. When `repetitions=1`, seeds must be unique.
When `repetitions>1`, only the frozen repeat pattern is allowed. `make_plan`, `read_plan`, and the v1 upgrade use the same constraint.
The v1 upgrade recomputes `pair_count` from repetitions. It no longer writes `pair_count` as `len(seeds)` and then refuses `repetitions>1` at `:276`.

### 1.4 Offline acceptance

The tests below are planned additions. They do not exist yet, and they must not be written as already passing:
- A feedback record of the real shape (no `cost_usd`) no longer makes `collect_arm` fail. Dollars come from a synthetic fixture of transcript/ledger, and the record counts as complete only when it reconciles with `spent_usd`.
- Out-of-order records can still be paired by pair identity. A missing cell, a duplicate cell, a wrong arm, and a wrong digest do not become a favorable zero.
- A legal repetition does not increase the independent pair count. An undeclared repeated seed and a length that does not match are both refused. A plan with `repetitions>1` and `len(seeds) == pair_count * repetitions` can be accepted by `read_plan`.
- The unit tests live in the existing `tests/shared/test_harness_experiment.py` and `tests/shared/test_harness_runner.py` (those two files already exist; what is added is cases, not a new path). No real search, model, or GPU is needed.

### 1.5 TASK budget: registered only as a falsifiable candidate

Human review has decided: do not dynamically fill `TASK_MAX_BYTES` (`taic/kernel_agent.py:56`, 12000 bytes) up to the model window. The budget and each block cap are written into `run_config` and the plan-08 delivery receipt. This batch does not change the renderer.

If "whether a higher budget is better" is tested later, the control group fixes the current 12000 bytes, and the treatment group fixes one higher budget declared in advance. Each group (the control group is the side without the change, and the treatment group is the side with the change under test) writes its own budget and each block cap into its own `run_config` and delivery receipt. The rest of the configuration is the same. Filling up to the window on the spot is not allowed. That is a separate batch of experiments. It is not this batch's ledger or pairing repair. This batch does not implement it, and it does not authorize paid calls or a GPU.

### 1.6 Implementation record (2026-11-03)

This batch only changes the ledger reading and the pair identity. The following are completed code and offline-test facts. **They include no real experiment effect.**

**Cost ledger**

- `collect_arm` no longer demands `cost_usd` row by row from `feedback.jsonl`. The per-session detail comes from the new read-only helper `taic.modelcost.session_rows` (each `event=agent` / `chat` row, not merged, not filled with 0). The per-model summary still uses the existing `Totals` of `modelcost.from_path`.
- `summary.total_usd` of `ledger.json` is the authoritative total, including non-session charges (`review:*`). Reconciliation has three layers: the ledger total against `result.spent_usd`; the ledger request sum against its summary; every request that is not `review:` must match one transcript session, row by row, on `label` plus the charge.
- All of the following raise `ExperimentError`. They are not filled with 0 or a default: the transcript is missing or has no billed session, the ledger is missing or has no summary, `cost_incomplete=true`, a charge is not finite, a request does not match, or either the transcript or the ledger has one extra session. `cost_incomplete=false` and no charge is a zero bill declared by the writer (consistent with `taic/orchestrator.py:2638`), and it is accepted as 0.
- Only a read-only sample was checked. No run was written: 3 real runs (`conv2d-flame-20261020`, `20261024-065432_…` as `agent` rows, `plan_cover/relu_recheck` as `chat` rows) reconciled row by row, and the non-session charge was 0.
- The meaning of `first_eligible_cost_usd` is unchanged: it is still the cumulative dollars up to the first qualifying candidate. One new guard was added: the charge of the first qualifying trace must not exceed the whole session's spend.
- The `change_sha256` recorded on this side takes the spelling in the plan: a real control writes an empty string in result/config (the `SearchConfig` default in `taic/llm.py`), and the plan has `None`. `collect_arm` first checks that the recorded value matches the plan's expectation (control empty string, treatment hash), then returns the plan value. The strict check of `summarize_result` was not loosened.

**Pair identity**

- Each sample carries `{seed, repetition, pair_index, order, arm, run_digest}`. Both `paired_effect` and the guardrail comparison join by `pair_index + seed + repetition`. `order` is written only into the report. It does not take part in pairing.
- Repetitions of the same pair are averaged inside the pair first. The independent pair count is counted only by `pair_index`, so a legal repetition does not lift 3 pairs into 6 pairs.
- A duplicate cell, a wrong arm, a wrong digest, an identity outside the plan, and a missing `cells` record are explicit errors. A cell that is inside the plan but missing is still judged inconclusive by `max_missing_fraction` (default `0.0`). The equal-length guard at `:526` is kept. The identity-coverage check is stricter.
- An old result document has no `cells`. `summarize_result` now refuses it directly. There is currently no `harness_experiments/*.result.json` under `runs/`, so no migration is needed.

**repetitions and pair_count**

- `_plan_cells` / `plan_cells` were added: `pair_index` is assigned in the order a seed first appears, and `repetition` is which occurrence of the same seed this is. Each seed must appear exactly `repetitions` times, so `len(seeds) == pair_count * repetitions`.
- `make_plan`, `read_plan`, the v1 upgrade, and `experiments/harness_runner.build_cells` share this one derivation. `pair_count` is the number of independent seeds (equal to `len(seeds)//repetitions`, and divisibility and the repeat pattern are checked first). The v1 upgrade recomputes from repetitions. `read_plan` checks with the same constraint.
- One extra repetition, one missing repetition, the same seed appearing more times than repetitions, and a length that does not match `pair_count * repetitions` are all refused. A legal plan with `repetitions>1` and a self-consistent length can now be accepted by `read_plan`.

**runner**

- `build_cells` uses `plan_cells` to write `pair_index` / `repetition` / `order`. Cell directories are still numbered in plan order. When `repetitions>1` they no longer overwrite each other.
- `execute_plan` passes the cell identity to `collect_arm`, merges `cells` / `run_digests` while merging samples, and rolls `model_totals`, `session_cost_usd`, and `non_session_cost_usd` into this side's record.

**Measured test numbers** (all offline CPU, no model, no GPU)

| Command | Result |
| --- | --- |
| `uv run pytest -q -n 0 tests/shared/test_harness_experiment.py tests/shared/test_harness_runner.py` | 42 passed |
| `uv run pytest -q -n 0 tests/shared/test_modelcost.py` (`modelcost` was touched) | 19 passed |
| `uv run pytest -q -n 0 tests/shared/test_structure.py` | 6 passed |

The new cases cover: reconciliation of a real-shaped transcript/ledger; missing transcript / missing ledger / totals that do not match / request sums that do not match / an unknown bill / one extra session on one side all fail; a real `collect_arm` output (the control's empty digest normalized to `None`) can enter `summarize_result` directly; a legal `repetitions>1` plan is accepted by `read_plan`, and the v1 upgrade recomputes `pair_count`; shuffling only this side, with a different number in every cell, still yields a degenerate interval paired by identity (a positional zip would yield a non-degenerate interval); a missing cell, a duplicate cell, a wrong arm, a wrong digest, and an identity outside the plan do not become a favorable zero; an undeclared repeated seed and a length mismatch are refused; 12 cells on the runner side merge into 3 pairs.

**Not done**

- No real `taic run/resume` was run, no paid model, no GPU/NPU. No real experiment, calibration, or confirmatory verdict was done. **Offline tests passing is not the effect being verified.**
- `cost_usd` was not double-written into `feedback.jsonl`. The writer in `taic/orchestrator.py` was not changed. The evaluator was not changed.
- `taic harness collect-experiment --plan … --control … --treatment …` still accepts only two run directories. When `repetitions>1` there is no CLI argument to pass the cell identity. That command reports an explicit error for such a plan (`this run seed is repeated in the plan; collecting it needs pair_index and repetition`). The runner path is normal.
- The budget semantics were not repriced: the caps of `max_total_budget_usd` and `summarize_result` are still `len(seeds)` (that is, the total cell count) times the per-group budget.

## 2. Only when it is decided to test an overlay: freeze the render mode

Today `_session_brief` renders the overlay only when `harness_auto=true`. settle, automatic review, and `sync_trust_status`
are also behind the same switch. If both groups are off, a preset overlay is not shown. If both groups are on, each produces new proposals and reviews, and the difference is no longer a single factor.
Therefore it is not enough to prewrite an overlay file inside the runner.

If it is truly necessary to test an overlay in the future, what is added is **a frozen render mode of the orchestrator**, not the runner quietly flipping the switch:

- The host renders only an overlay that was frozen in advance and whose digest is explicit. The control is empty in the same position.
- That mode does not settle, does not review automatically, does not trigger `sync_trust_status`, and does not allow a new active overlay inside the run.
- The rest of the two groups' configuration is the same field by field, including the frozen `TASK_MAX_BYTES` and each block cap. At render time the plan-08 receipt is written (TASK/overlay SHA, bytes, omitted, budget and cap). The TASK is not guessed afterwards. This batch does not implement that receipt.
- When the mode does not exist, an overlay experiment can only dry-run. Whether it is worth testing depends first on how many real tips remain after plan-06's routing correction.

## 3. The evaluation unit is not settled yet

Pairing by seed cannot share LLM sampling and the search path, and every cell is a full search. The cost does not match the small effect of a single tip.
"Compare N with N−1 by harness version on a fixed small task set" is an alternative still to be evaluated, but it also has a time trend, remote model drift, and
version-selection bias. It cannot be taken directly as a new truth. Do the offline near-end acceptance and the version-level observation first. A confirmatory experiment or a sample size is not promised yet.

## 4. Archive and restart

The full prediction contract, the confirmatory statistics, and the operating design are kept in the [archive](archive/plan-02-可证伪预测与效果实验.md).
Restart only when the ledger reading, repetitions, and pair identity are all fixed, there really is a tip that can be used directly in the kernel-writing working directory after routing, and the evaluation unit and the budget are approved separately.
A real calibration and a confirmatory experiment are still authorized separately under [确认性效果实验-另纸.md](确认性效果实验-另纸.md).

## 5. Newly added literature is only a restart reference (2026-10-27)

The following is only for consultation later, once the restart conditions are met. **No prediction field is added, no new experiment is built, and no model or GPU is called.** The ledger reading, repetitions, and pair identity have already landed under §1.6. Raising the TASK budget is not in this list.

| Paper | Design that can be borrowed if it is restarted later | Restriction that must be kept now |
| --- | --- | --- |
| [AHE](papers/2604.25850_agentic-harness-engineering.pdf) | Write a falsifiable prediction before an edit, check it on the next round, and roll back by file; components, experience, and decisions are observable | Attribution of a single edit cannot be treated as solved; no schema is added now |
| [SoL-Pi](papers/2609.20519_sol-pi.pdf) | Metrics are frozen outside the optimizer's control, two gates, Pareto, and a held-out one-way acceptance | Kernel evidence includes simulated cycles and has a capability regression; that cannot be used to turn on a paid S1 |
| [ModularRSI](papers/2609.14857_modularrsi.pdf) | benchmark-disjoint, module-limited edits, three verification gates, and a per-diff rollback after failure | Only some evolution instances are used. Self-evaluation and self-review still need an independent recheck. Automatic overlay is not restarted |
| [Meta-Harness](../paper/2603.28052_meta-harness-end-to-end-optimization-of-model-harnesses.pdf) | Searching and evaluating on the same set can overfit. A confirmatory set for the prompt has to be independent | Only a warning. No harness search or real calibration is added because of it |
| [AscendOptimizer](papers/2603.23566_ascendoptimizer.pdf) | A removal test of experience, and a measured regression, can become a falsifiable prediction | Its setting is transductive autotuning, and the code has not been released. The effect is not extrapolated to a new task |
| [KernelBenchX](papers/2605.04956_kernelbenchx.pdf) | Report correctness and performance per machine, and list the cross-machine max/min speedup difference separately, so that only a cross-machine average is not reported | That ratio is not the statistical variance of a repeated measurement. This repository's sample is still small. The paper's result is not treated as a local measurement |

What these materials strengthen is the judgment of "how to design the comparison when restarting". They do not change the completion definition of the current ledger, repetitions, pair identity, and offline acceptance. The ledger reading, repetitions, and pair identity have landed under §1.6 and passed offline acceptance. A restart still needs a separate named approval.
