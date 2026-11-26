[English](plan-02-可证伪预测与效果实验.en.md) | [简体中文](plan-02-可证伪预测与效果实验.md)

# plan-02: Falsifiable predictions and effect experiments

> Status: a design plan, not an experimental result. The default is offline work and dry-run only. Any real model call or GPU cell is marked "needs human authorization" and never becomes a default step.

## Current decision

- **This batch only**: the prediction contract, dry-run/mock, collection by pair ID, the host delivery function for `run_overlay`, and an offline protection test that a zero-width or narrow interval must not emit a confirmation word.
- **Input**: the acceptance spec, the existing runner, `treatment.patch`, mock cells, and TASK/overlay fixtures.
- **Not in this batch**: confirmatory `supports_effect`/`refuted`, a real unchanged-control calibration, and paid or GPU experiments. Until a valid calibration authorization appears, `confirmatory_min_pairs` **does not exist**. It is not a parameter waiting to be filled in.
- **Completion artifacts**: a plan that can dry-run, a host delivery receipt and a negative receipt, exploratory raw points, and `inconclusive`. No adoption conclusion is produced.
- **Where failure goes**: read `logs/pytest/triage/triage_summary.md` and the handoff first. When the injection path is not implemented, an overlay plan can only dry-run.

## 1. Angle and question: a useful review is not a harness that works

This plan answers only one question: **whether one definite change that corresponds to one proposal can, under frozen conditions, produce a task-level effect that was declared in advance, is large enough to cover the cost, and can be remeasured.**

- `useful=true` is the reviewer's judgment of a suggestion's value. It can be a prior for entering implementation or an experiment. It is not a task result. The existing acceptance module also keeps the two apart (`taic/acceptance.py:1-6`).
- `reviewed_active` only means that, after an independent review, a single-source tip is allowed to take effect in later sessions of this run. It does not mean the effect has been verified, and it is not a P2 promotion (`taic/harness.py:947-991`).
- "Before/after activation" inside the same run cannot be attributed naturally: the incumbent, NOTE/FEEDBACK, the remaining budget, committee rotation, and the failure history all change at once. An overlay event also does not prove that TASK actually injected the text.
- Three small pilots did not fill this gap: the first did not verify an active effect (`docs/可信harness/试点结果.md:37-44`); the second had no later session when `reviewed_active` was generated (`docs/可信harness/试点结果.md:87-91`); the third's r2/r3 TASK had no overlay (`docs/可信harness/试点结果.md:106-119`). A target experience patch applied by a person is also "not a measurement conclusion" (`docs/可信harness/试点结果.md:122`).

So "the suggestion is useful" has to be rewritten as a prediction that can be frozen before execution and judged afterward as supported, refuted, or uncertain, rather than treating review confidence as the size of the effect.

## 2. Goals / non-goals

**Goals**

1. Reuse the acceptance spec and experiment v2, and form, for each proposal, a unique prediction object, a control, a direction, a minimum effect, guardrails, and invalidation conditions.
2. Build collection and inference paired by seed/pair identity, and distinguish a P1 run overlay from a P2 repository patch.
3. Let the risk level decide the evidence required, and let the effect, the adoption cost, and the ongoing run cost together decide adopt/defer/reject/rollback.
4. Close the loop first with templates, dry-run, mock, and statistical unit tests, and only then allow a small named-authorization real paired experiment.

**Non-goals**

- Do not rewrite scoring, correctness, tolerance, or the safety acceptor. Do not design a reviewer rubric. Do not build a board UI.
- Do not treat search best as a confirmed speedup. Do not promise generalization across tasks, models, or hardware.
- Do not apply/commit automatically. Do not retroactively treat a legacy human adoption as experimental verification. Do not change the trust-grant logic.

## 3. Evidence of the current state, and the real gap

| Existing layer | Fact already present | Gap this plan fills |
| --- | --- | --- |
| Acceptance contract | The spec already binds proposal/review/scope, and it has `effect_metric_id`, `guardrail_metrics`, `control`, and `rollback` (`taic/acceptance.py:82-128`). The implementation record also binds the patch (`taic/acceptance.py::implementation_report`, currently `:225-232`). | A missing metric falls through to cost (`taic/acceptance.py:109`). It is not yet a falsifiable prediction that every proposal declares explicitly. |
| Host acceptance | A host check can cite only a registered ID. A skip does not count as a pass (`taic/acceptance_checks.py:27-31,62-85`). | Implementation acceptance only proves "the change was made." It cannot replace a task-level effect. |
| Experiment plan v2 | The base commit, configuration, committees, protocol, seeds, budget, direction, minimum effect, and guardrails are already frozen. The default is dry_run (`taic/harness_experiment.py:198-249`). | `direction=lower` and `min_effect=0` are still CLI defaults (`taic/cli.py:1400-1413`). They should be confirmed explicitly before authorization, not picked afterward. |
| Execution | Two worktrees of the same commit, the control group and the treatment group, ordered AB/BA by seed. A real execution also needs dual authorization and a named person (`experiments/harness_runner.py:23-83,123-159`). | The treatment is currently just `treatment.patch` (`experiments/harness_runner.py:40-43`). There is no direct expression of delivery and injection evidence for a run overlay, and there is no host path that installs a fixed overlay into the treatment group only. |
| Collection | config/protocol/change/base/seed have been checked, and five classes of metrics, guardrails, and the bill are read (`taic/harness_experiment.py:362-466`). | An independent `collect-experiment` connects only one control-group directory and one treatment-group directory (`taic/cli.py:994-1001`). Plan-driven recovery collection of many cells still needs to be filled in. |
| Inference | Cost/time use a log ratio. The rest use a difference. Fewer than `min_pairs` is uncertain. After bootstrap a person still reviews (`taic/harness_experiment.py:483-529,606-625`). | Pairing is currently `zip` by array position (`taic/harness_experiment.py:493-505`), and a reversed effect or a guardrail overrun is also folded into `inconclusive`. There is no explicit refuted. Another gap: the existing single `min_pairs` threshold lets 3 pairs with a zero-width or extremely narrow interval clear the "support" criterion. This batch delivers only the exploratory protection. Real confirmation and calibration are in [确认性效果实验-另纸.md](确认性效果实验-另纸.md). Confirmation parameters are not written as items to fill in soon. |
| Repetition and history | `repetitions` has a plan field. The latest verdict is deduplicated by experiment (`taic/harness_experiment.py:581-600`). | `pair_count=len(seeds)//repetitions` disagrees with `pair_count==len(seeds)` at read time and with the unique-seeds constraint (`taic/harness_experiment.py:232,276,296-300`). A repeated seed also cannot be an independent pair. An old true from another experiment can still make a milestone true. |
| Adoption cost | Review/implementation/experiment are billed by stage. What has happened but has no bill is unknown (`taic/adoption.py:55-108`). | The benefit of the effect relative to cost is not yet computed. The shortlist is sorted by evidence score and known cost (`taic/adoption.py:133-150`). unknown must not look "cheap" because of that. |

## 4. A proposal-level falsifiable prediction: reuse the contract, do not invent a parallel field

Treat the **ExperimentPlan as the frozen envelope of the prediction**. The prediction text is generated from it. Do not build a second set of `prediction.metric` and `prediction.baseline` fields that can drift from the spec/plan.

All three plans have a "two-way prediction," but the levels differ and they cannot stand in for each other: plan-01's `should_reject / should_still_pass / at_risk_solvers` is **fixture-level** (the candidate should be rejected, a legal solution should pass), plan-04's `should_fix / at_risk` is **evidence/revision-level**, and this plan's `predicted_observables` is **experiment-level**. An experiment-level confirmation cannot serve as fixture-level or evidence-level verification.

Read the following ten items in the same order: first confirm the unique source of fact, then look at the rule this batch needs to tighten.

1. **Prediction object**
   - Unique source of fact: `proposal_key + spec_sha256 + change_sha256 + scope`.
   - Tightening needed: the treatment description adds `delivery=run_overlay/repo_patch`. The canonical content of an overlay is still bound by the change digest. `delivery=run_overlay` must also freeze the injection method: before the first applicable session, the host writes one settled overlay of a fixed digest into the treatment-group run, and does not write it into the control group. Apart from that one item, the configuration of the two groups is field-for-field the same.
2. **Evidence and the change unit**
   - Unique source of fact: the spec adds `evidence_refs`, and the treatment adds `change_atoms`.
   - Tightening needed: both are plan fields and enter the experiment binding. A failed proposal records at least the raw trace and the deduplicated task/kernel ID. Other proposals link the raw artifact. Each atom records `component/patch_hunks/regression_watch`. A summary diagnosis does not replace raw evidence.
3. **Two-way prediction (AHE §3.3/App. B.2, One Recipe A.7)**
   - Unique source of fact: the plan adds `predicted_observables.host_facts` and `predicted_observables.directional`.
   - Tightening needed: the two classes have **different weight**:
     - `host_facts` are definite facts the host can check: the treatment group's per-session delivery receipt (TASK/overlay SHA, bytes, the `omitted` list) exists and agrees with the frozen digest, the **runtime** config digests of the two groups are equal, and the per-session byte/turn records are complete. The static `config_sha256` is already checked by the existing plan. What is new here is the runtime receipt. It proves "the change was actually delivered." It does not prove an effect.
     - `directional` is an expected direction of the mechanism (for example, the number of rejected kernels goes down). **It is only reported. It does not change the judgment** — one task and three pairs are not enough to treat a directional expectation as a hypothesis test. AHE §4.4.2 itself only reached fix-precision 33.7% and regression-precision 11.8% (the 89-task definition; regression is about twice chance), so "expected harm" could not have been a hard gate in the first place.
   - Only an extended plan of many tasks/cases names concrete units. **Do not pass a seed number off as an item-by-item prediction.** When the host injection path for `run_overlay` (§5 stage B) does not exist, `host_facts` cannot be generated. That plan can only dry-run. It cannot be marked authorized.
4. **Baseline**
   - Unique source of fact: the spec's `control`, and the plan's `base_commit/config_sha256/protocol_version/seeds`.
   - Tightening needed: the control can only be "the same conditions without this change." A conveniently available historical run cannot stand in.
5. **Primary metric**
   - Unique source of fact: the spec's `effect_metric_id`, and the plan's `primary_metric`.
   - Tightening needed: one plan has only one primary metric. Other metrics are only guardrails or exploratory results.
6. **Direction and minimum effect**
   - Unique source of fact: `evaluation_rules.direction/min_effect` (`taic/harness_experiment.py:186-195`).
   - Tightening needed: freeze them explicitly before authorization. Cost/time/invalid rate are lower. Tool success/confirmed speedup are higher. Check that the metric and the direction are compatible.
7. **Sample and missingness**
   - Unique source of fact: this batch uses only `min_pairs/max_missing_fraction/bootstrap_samples` and `resampling_unit=seed`.
   - Tightening needed: after freezing, resample in pairs clustered by seed. If complete pairs are short, do not switch to unpaired. An interval represents only between-seed run variability inside one task (a mixture of input/search/execution). It is not pure measurement noise, and it is not task-level generalization. `confirmatory_min_pairs` and real calibration are in [确认性效果实验-另纸.md](确认性效果实验-另纸.md). They do not enter this batch's schema.
8. **Guardrails**
   - Unique source of fact: the spec's `guardrail_metrics` and the rules' `guardrail_limits`.
   - Tightening needed: canonicalize the former as controlled IDs that correspond directly to `GUARDRAILS` (`taic/harness_experiment.py:21-22`). Old free text is read-only compatible. `regression_watch` only adds observation. It does not shrink the guardrail set. An unforeseen regression is also judged negative.
9. **Cost/benefit criterion**
   - Unique source of fact: an independent `adoption_terms`, frozen in the same plan as the evaluation rules.
   - Tightening needed: state the cost definition, and an acceptable one-time cost or a payback scenario. It is not a second effect metric. If cost is unknown, do not give a positive ROI.
10. **Invalidation and rollback**
    - Unique source of fact: this batch uses only `invalid` and `inconclusive`.
    - Tightening needed: binding, delivery, configuration, a guardrail record, or an untrustworthy bill is recorded as `invalid`. An insufficient sample, an interval that crosses the threshold, or the absence of a valid calibration is recorded as `inconclusive`. `supports_effect`/`refuted` and their confirmatory rollback conditions are in [确认性效果实验-另纸.md](确认性效果实验-另纸.md). This batch does not generate them.

The prediction sentence of this batch is fixed as:

> Under `{base_commit, config_sha256, protocol_version, seeds}`, relative to `{control}`, changing only `{delivery, change_sha256}`, the primary metric `{effect_metric_id}` is reported by the direction and `{min_effect}` frozen in advance. The delivery fact `{predicted_observables.host_facts}` must hold. The mechanism direction `{predicted_observables.directional}` is only an after-the-fact report. After the exploratory sample requirement is met, output only the raw paired points, a descriptive interval, and `inconclusive`. Do not output a confirmatory effect word or an automatic adoption. Any field change generates a new experiment. It cannot overwrite the original prediction.

Confirmatory support, refutation, and calibration are in [确认性效果实验-另纸.md](确认性效果实验-另纸.md). This phase does not implement them. `invalid` means the execution or the evidence is untrustworthy. `inconclusive` means the effect evidence is insufficient. Neither can be written as success.

## 5. Phased plan

**Stage A: an offline prediction template and contract checks**

1. Generate the prediction above from the existing spec/plan. Do not execute a model or a GPU. Before authorization, force a confirmation of the primary metric, the direction, the minimum effect, the sample, the interval definition, and the guardrails.
2. Fix the transform and the legal direction for the five metric classes, and build different treatment descriptions for `run_overlay/repo_patch`. Check that the plan fields `evidence_refs/change_atoms/regression_watch/predicted_observables` are bound to the raw evidence and the patch. An old plan stays a read-only upgrade, or is refused explicitly.
3. This batch makes only `invalid/inconclusive` explicit. Changing a prediction must generate a new ID, and must keep the original plan and every attempt. `supports_effect`/`refuted` and the confirmatory state machine are on another sheet. They are not implemented in this batch.

**Stage B: dry-run, mock collection, and statistical unit tests**

1. Use a temporary repository and at least three mock seeds to verify AB/BA, the configuration of each group, the budget cap, and "the runner makes zero calls when unauthorized." A dry-run materializes worktrees. Do not write it as a read-only operation.
2. Add multi-cell collection that takes `cells.json` as input, and output pair records with `{seed, repetition, pair_index, order, run_digest}`. Independent collect and the summary after execute share one implementation.
3. The mock covers a missing cell, a scrambled order, a repeated seed, configuration/effort drift, a missing bill, a missing primary metric, and a missing or overrun guardrail. Connect by pair ID. Position zip is forbidden.
4. Unit tests cover log ratio/difference, a descriptive interval, fewer than three pairs reporting only a direction, three pairs and an uncalibrated case yielding only `inconclusive`, counterexamples of false support and false refutation from a zero-width or extremely narrow interval, a deterministic bootstrap clustered by seed, repeated measurements not increasing the number of independent pairs, multiple comparisons, a later negation across experiments, and unknown cost. A confirmatory positive control is on another sheet. It is not implemented in this batch.
5. **Fill in the overlay delivery path. Otherwise a `delivery=run_overlay` plan is uniformly `invalid`.** The existing runner only materializes `treatment.patch`: `build_cells` requires the patch to exist and to match the hash when `change_sha256` is non-empty (`experiments/harness_runner.py:40-43`). There is no overlay injection entry. Plan a host path: before the first session of the treatment-group run starts, write the overlay entry whose digest is already bound into that run's overlay file and freeze the run-level configuration. The same place in the control group stays empty. `harness_auto/harness_shadow/harness_review`, the committees, and the budget are the same in both groups. **Do not** manufacture the difference by turning `--harness-auto` on for the treatment group only — that also changes settle/review behavior, and the difference is no longer single. When that path does not exist, an overlay-class plan in this stage can only dry-run. It cannot be marked authorized.

**Stage C: real calibration and a confirmatory experiment (another sheet; this phase does not implement it)**

This batch does not enter stage C. Real calibration, confirmatory `supports_effect`/`refuted`, paid cells, and GPU are applied for separately under [确认性效果实验-另纸.md](确认性效果实验-另纸.md). The current $40 exploratory window also cannot stand in for that authorization form.

## 6. Risk level decides the strength of evidence

| Risk level | Evidence required | Can a search A/B promote it |
| --- | --- | --- |
| `offline_only` | The actual patch is still an attached, read-only path covered by a host check. An isolated offline regression passes, and a human apply confirmation is kept. | Not needed, and a task-level effect must not be claimed. Feedback in `tcenv/report.py`, or a missing host check, upgrades it (`taic/acceptance.py:218-222`). |
| `paired_required` | Host acceptance + a frozen paired experiment + an independent effect review + a cost/benefit adoption decision. | Yes, but `supports_effect` is only one of the necessary conditions. |
| `human_gated` | A named person, domain-specific offline/probe/adversarial evidence, and an explicit rollback. The actual patch may raise the risk. A model's self-report cannot lower it (`taic/acceptance.py:196-222`). | An A/B cannot replace the person and the domain evidence. A hardware premise continues on the probe/premise path (`taic/harness_experiment.py:219-222`). |

Failure evidence only decides diagnostic priority. It does not automatically prove a harness root cause: a single task/kernel failure can be auxiliary evidence, and recurrence across tasks also needs the raw trace kept and the change scope reviewed. When a local failure is used to derive a global disable, an action gate, or a constraint that is general across models, raise it at least to `human_gated`, and add domain evidence of legal behavior and of existing successful cases. Recurrence cannot replace that evidence or lower the risk level.

The existing adoption route also has to be straightened out: `apply-code` by default requires effect verification for every non-offline patch (`taic/code_agent.py:1047-1051`), while the plan only accepts `paired_required`. The implementation should split explicitly by tier. A human-gated change must not borrow one A/B, or a compatibility bypass, and acquire the wrong evidence meaning. `--legacy-unvalidated` keeps only the fact of human compatibility (`taic/cli.py:1093-1096,1489-1496`).

**Changes that should never be "proved" by an A/B**: scoring and correctness semantics, tolerance, safety/anti-cheat rules, trust/permissions, protocol and budget bookkeeping, and the acceptance/experiment statistics rules themselves. They rely on human review, golden/property/adversarial tests, and an independent probe. "The treatment group is not worse" cannot prove that a new ruler is correct, and the scale and the object under test cannot be changed at the same time inside an experiment.

## 7. Attribution and confounding control

1. **Pairing on the same seed is not pairing on the same array index.** Each pair binds the seed/repetition, the run digests of both groups, and the execution order. A failure or a missing value keeps its reason. Do not delete an unfavorable pair and recompute. The prohibition here is against picking by good or bad **after seeing the result**. It is not the same thing as the symmetric contamination exclusion declared in advance in item 10.
2. **AB/BA only reduces a time trend.** Keep the existing interleaving (`experiments/harness_runner.py:50-52`), and report order at the same time. Interleaving cannot be treated as evidence that remote model drift has disappeared.
3. **Freeze the model/effort before comparing.** The existing config digest can find drift inside the record, but whether a same-named provider's model backend changed is unverified. If the response has no reliable generation information, the conclusion must be limited to that time window.
4. **Attribute P1 and P2 separately.** P2 applies or does not apply the same patch to the same base commit. P1 uses new paired runs that inject or do not inject the same overlay from the start, and checks the TASK content summary. A mid-run before/after comparison of a single run can only count as exploration. More precisely, it is not "a noisy version of the global effect" but **a different estimand** — RHI §3.1 defines its own target as a trajectory-local relaxation, and says explicitly that it is "not an unbiased estimate under the original μ." A before/after difference inside the same run answers only "whether after this session is better than before this session." It cannot be extrapolated into "this overlay is better than no overlay." The latter must use a new paired run.
5. **Separate tuning from confirmation, and transfer from confirmation.** Seeds that were used to produce the proposal and to trial-run are not the unique confirmation set. A seed holdout is also not a task holdout. If a supported conclusion is to be extrapolated to another task/model/effort/timeout/step budget, a new prediction must be opened, the same patch frozen, and a same-window comparison made under the target conditions. If the operating point tuned on the source model was not separately cross-designed, the conclusion must keep the harness × operating-point coupling. It cannot claim pure transferability. A real transfer experiment needs human authorization.
6. **Multiple comparisons do not pick the best result.** One primary metric is frozen before looking at the result. Several proposals in the same batch, repeated looks, or a metric change are reported only as exploratory. If a confirmatory family conclusion is wanted, the family and the interval correction must be implemented and frozen first. Otherwise it must not be automatically validated.
7. **A small sample is not upgraded.** Fewer than three pairs report only a direction. At three pairs, and when the valid confirmation threshold has not been reached, report only the raw points, a descriptive interval, and `inconclusive`. A zero-width or extremely narrow bootstrap interval has no nominal coverage that can be claimed. It cannot produce `supports_effect`/`refuted` or an adoption. A synthetic null can only test the implementation. Real calibration, coverage/power derivation, and `confirmatory_min_pairs` are in [确认性效果实验-另纸.md](确认性效果实验-另纸.md). This phase does not implement them. Repeating the same seed does not increase the number of independent pairs.
8. **A bundle produces only a whole-package attribution.** Several `change_atoms` of the same candidate share one measurement. The main effect or the adoption result cannot be apportioned into single-atom evidence. An interaction/ablation must be a separately frozen experiment.
9. **Separate evaluation uncertainty from search uncertainty.** The paired/bootstrap of a fixed patch supports only a task-level conclusion about that change. If the claim is that the proposal's mechanism is repeatable, a separate protocol is required: rerun the search independently from the same start and evaluate each frozen product. A same-seed repeat or a single hill-climb history cannot stand in. A real search repeat needs human authorization. The current design measures each seed only once, so it can estimate only **between-seed run variability** (a mixture of input/search/execution). It cannot estimate repeated-measurement noise inside the same cell. Separating the latter needs extra repeated cells, which doubles the cost, and is a separate calibration decision.
10. **Contamination must be symmetric across the groups.** "Contamination" means either group can read this experiment's scoring materials, or a same-task product that has already been proved faster (expected outputs/tests, a cached report, a winner of a historical run, an optimized kernel already in the store). A seed shared by both groups is not itself differential contamination, but scoring materials derived from a shared seed or from a historical run still have to be judged as contamination on their own. They cannot be exempted as a class. When contamination appears, that instance is void. Ouroboros §6's practice is **if either group touches reference material, exclude that instance symmetrically**, and report "the interpretation of the paired comparison reversed after exclusion" (the original text does not give a numeric sign flip).
    **The three extra rules this repository adds are a local design, not a paper rule**: the rule is written before looking at the result, both the unexcluded and the excluded results are reported, and when the two conclusions disagree the record is `invalid`. The reason for adding them is to prevent after-the-fact picking. They must not be written as Ouroboros's practice.
11. **An effect measured only on the proposals that were selected is not evidence about the search itself.** The adoption sample is a subset after selection. The report must also give the number of proposals in the same batch that were not selected or were refuted. Otherwise "the harness search works" must not be inferred from `supports_effect`. Both papers' publication rules carry **best-on-evolve selection bias**: line 3 of AHE's Algorithm 1 evaluates `H(t−1)`, while line 14 may assign `Ht` to `Hbest`, and there is no non-negative guarantee. One Recipe App. A.4's non-regression gate only guarantees "if it does not beat H0, return to H0" on the **evolution split**. Its `Dtest` is disjoint and is evaluated last. So those gains cannot independently confirm an effect or generalization, but they can still show that in-distribution optimization happened — the reverse claim "the search is ineffective" also cannot be made.

## 8. Adoption, rollback, and the cost conclusion

- The effect review continues to answer only "whether the prediction holds." Extend `adoption_review` to record adopt/defer/reject/rollback, the evidence digest, cost completeness, the named person, and the reason. Do not stuff the cost judgment into the `validated` boolean.
- An adopt candidate of `paired_required` must satisfy all of these at once: supports_effect of the same spec/patch, no measured guardrail regression, cost that is not unknown, the pre-declared benefit condition holds, and an independent effect review plus a human adoption review.
- The main-effect threshold and the guardrails are non-compensatory gates: structural novelty, fewer atoms, or a token/dollar saving cannot make up for a main effect that did not clear the bar. Cost effect is judged only when cost was set as `primary_metric` in advance.
- `refuted`, or a harmful guardrail overrun: if it was not adopted, reject; if it was already enabled, roll back by the spec. `inconclusive/invalid` defer by default. "Not proved harmful" must not be written as effective, and historical evidence is not automatically erased.
- A later counter-proof of the same scope must block automatic adoption of an old true. Different config/scope cannot simply overwrite each other. A new adoption decision should state the applicable range explicitly. A rollback appends an event and keeps the original prediction/result.
- P1 uses the existing human disable channel. Re-enabling can only open a new run (`taic/harness.py:1006-1019`). P2 is a person applying the already-bound patch in reverse. It does not commit automatically.

Cost is listed at least as: a one-time `C_adopt = C_review + C_implementation + C_experiment` (where `C_experiment` is the actual bill of every pre-registered confirmatory experiment that supports the decision, including both groups, failed/invalid cells, and independent repeats that were executed, not only the last successful experiment), plus the per-run cost difference after adoption. The total cost and its parts must not be added again, and the same review event must not be counted in both the one-time cost and the recurring cost. Report `break_even_runs = C_adopt / savings per run`, with an uncertainty/scenario range, only when the benefit and the cost are in the same units, fully known, and the ongoing dollar saving is positive. Otherwise give a two-axis cost–effect conclusion. Do not force time or speedup into dollars. An effect that holds but is not worth its cost is `reject_cost`. It is not the opposite of supports_effect.

## 9. Acceptance criteria (all offline first)

1. Contract: the prediction round-trip/digest is stable. A missing metric, an incompatible direction, a threshold or interval definition changed after the fact, a failed proposal missing trace/task IDs, an atom-patch that is not bound, no guardrail, or an old schema upgraded unclearly are all refused. `paired_required` additionally requires both classes of `predicted_observables` to be complete. `offline_only` does not require them (it does not run an experiment).
2. Collection: a scrambled order is still paired by pair ID. A missing cell/bill/injection proof does not become a favorable zero. Independent multi-cell collection agrees with the execute summary. Contamination exclusion can be executed only by the symmetric rule frozen in advance, and the raw and filtered results both exist.
3. Statistics: two pairs can only give a direction. Three pairs, and an uncalibrated case, report only a descriptive interval + `inconclusive`. They must not give `supports_effect`/`refuted` or an adoption. The planned counterexamples cover only the false support of `[1,1,1]` and `[1,1,0.9]`, and the false refutation of `[0.2,0.2,0.2]`. A synthetic null must not unlock confirmation. A calibration record that lacks coverage or power/MDE is invalid. A real confirmatory positive control is in [确认性效果实验-另纸.md](确认性效果实验-另纸.md). It is not this batch's acceptance. A repeated seed does not add an independent sample. A pair whose `host_facts` do not hold must not enter the statistics. When `directional` disagrees with the primary interval, the text must say "the mechanism was not supported."
4. Adoption: an old experiment's true cannot cover a new counter-proof of the same scope. Unknown cost does not report a positive ROI. Novelty/savings do not make up for the main effect or a guardrail. reject/rollback can be traced and will not apply/commit automatically.
5. Scope and the ledger: a bundle is not split into single-atom effects. supports of a fixed patch is not upgraded into a proposal mechanism, a CMP, or a transfer conclusion. Across scopes, there is no adopt without a new experiment. A missing bill for a failure/invalid, or for an executed repeat, is cost unknown.
6. Tests go in `tests/shared/test_acceptance.py`, `test_harness_experiment.py`, `test_harness_runner.py`, and `test_adoption.py`. A shared mock helper goes in `tests/support/` only then, and follows `tests/README.md:71-116`. These are all backend-independent logic. Do not add a GPU/LLM marker.
7. Delivery: a dry-run plan with `delivery=run_overlay` must be able to list the digest of the overlay preset for the treatment group, the write location, and the negative assertion for the control group. A plan that relies only on a `harness_auto` difference, or only on settling inside the run itself, is refused. Before the injection path is implemented, an overlay-class `execute-experiment` can still only dry-run.

```bash
uv run pytest -q -n 0 -m 'not gpu and not llm and not slow' \
  tests/shared/test_acceptance.py tests/shared/test_harness_experiment.py \
  tests/shared/test_harness_runner.py tests/shared/test_adoption.py
uv run pytest -q -m 'not gpu and not llm and not slow'
```

A real paid/GPU smoke test is not part of the default acceptance. If one is added later, it must be marked `llm` and `gpu` (and `slow` when needed), and run separately under "needs human authorization." When this document was written, the tests above, a paid experiment, and a GPU were not executed.

## 10. Risks, boundaries, and methodological references

**Main risks**: a small-sample bootstrap gives a false certainty; remote model drift breaks configuration identity; repeated trials of many proposals cause selective reporting; an overlay that was not delivered is recorded as the treatment group; search cost, confirmed speedup, and human time are mixed into one ROI. The corresponding defenses are a conservative uncertain conclusion, interleaving and a stated scope, a frozen family, an injection summary, and a ledger split into columns.

**Boundaries**: plan-01 owns the logic that produces scoring/tolerance/anti-cheat and the safety guardrails. This plan only consumes the results. plan-05 owns review quality and calibration. This plan only treats useful as a hypothesis to be falsified. plan-08 owns the board, aggregate display, cost alerts, and the staged authorization of pilots. This plan only defines the judgment and the cost semantics. The S0/H0 delivery smoke of plan-08 §7 is the operational execution of `predicted_observables.host_facts`. It is not a second delivery semantics. When the two conflict, this plan's field definitions win, and plan-08 is responsible only for authorization and execution. Evidence signatures, trust grants, the knowledge lifecycle, and document governance still belong to their own plans.

**Papers are methodological references only, not a promise of benefit**: AHE (`docs/可信harness/papers/2604.25850_agentic-harness-engineering.pdf`) provides decision observability. Its 69.7%→77.0% over 10 rounds of Terminal-Bench 2 is a result of the original paper's setting (`docs/可信harness/papers/导读.md`), not a prediction of this repository. AI Agents That Matter (`docs/可信harness/papers/2407.01502_ai-agents-that-matter.pdf`) reminds us to look at cost and effect together and to avoid overfitting with no holdout (`docs/可信harness/papers/导读.md`). HAL (`docs/可信harness/papers/2510.11977_holistic-agent-leaderboard.pdf`) provides a methodological reference for a standardized harness and large-scale rollout. Its scale is not this plan's sample target (`docs/可信harness/papers/导读.md`).

## Appendix: literature and change index

For lookup only. The body is not restated round by round. None of the paper numbers have been reproduced in this repository.

| Date | Where it lands | Evidence file |
| --- | --- | --- |
| 2026-10-25 | Body rules and boundaries that correspond to the literature | `2604.25850_agentic-harness-engineering.pdf`, `2609.24972_rrsi-regularized-harness-rsi.pdf`, `2608.10178_one-recipe-many-harnesses.pdf`, `2608.08311_ouroboros-reviewed-core-evolution.pdf`, `2504.15228_self-improving-coding-agent.pdf`; the rest are in `papers/导读.md` |
| 2026-10-26 | The current decision, the stages, acceptance, and ownership across plans | `审核意见-plan-01至09.md` |
