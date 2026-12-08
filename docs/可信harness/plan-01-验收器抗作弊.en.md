[English](plan-01-验收器抗作弊.en.md) | [简体中文](plan-01-验收器抗作弊.md)

# plan-01: Acceptor resistance to cheating

Status: planned, not implemented. This document covers only `tcenv`'s correctness, verification strength, cheat corpus, and regression method. The default path does not call a model and does not use a GPU.

## Flow at a glance

Anti-cheat work does not end at “this source looks suspicious”: an attack sample needs an independent counterexample, and a fix must also show that legal implementations are not rejected. Here a **fixture** is a fixed test case, and a **solver** is a semantically legal comparison implementation close to the attack sample.

```mermaid
flowchart LR
  A["Attack counterexample<br/>independently proves wrong semantics"] --> B["Reproduce on the old acceptor"]
  L["Nearest legal solver"] --> B
  B --> C{"Was the attack accepted?"}
  C -->|"No: refused at the expected gate"| R["Keep a detection regression"]
  C -->|"Yes"| F["Minimal human-reviewed gate fix"]
  F --> V{"Attack refused and legal solver passes?"}
  V -->|"Yes"| R
  V -->|"No"| X["Do not enable the gate<br/>record false rejection or no execution"]
```

## Current decision

- **This batch only**: check the current state of the three re-verification layers, and review the offline CPU fixture design for tail/shape, no-op/fallback, and degenerate tasks. Judging "never written" by a raw-byte comparison is still a design. It does not come before that check.
- **Do not mix the three layers**:
  - ① `SearchConfig.differential_recheck` defaults to `False`. It is a second-seed quick recheck before promoting a seed.
  - ② Confirmation after timing. The implementation on 2026-11-03 was `confirm_batches=3` (several batches that change the seed after timing). When checked on 2026-11-26, v2 had changed to handing only the winning candidate to one `confirm_subject` (search seed `reps=3`, fresh seed `reps=15`). `confirm_batches` became a leftover field, and `taic/track_explore.py` still requires it to equal 1.
  - ③ Unseen instances and the fresh seed are derived by the already-tracked `tcenv/portfolio_validation/` through `ValidationPlan` at v2 confirmation.

  Swapping in a new input and launching again inside a single bench is not the same gate as any of these three layers. This batch does not implement it.
- **Input**: the existing evaluator/tests, already-assembled task objects, and public attack patterns. Do not read a secret holdout. The acceptance this document talks about is the gate ladder of `tcenv/evaluate.py` (`device_check` → `screen` → `compile` → `abi` → `correctness` → `bench`). It is not the proposal-adoption plane of `taic/acceptance.py` and `harness_experiment.milestones`.
- **Not in this batch**: a relative-L2 hard gate, swapping inputs inside a single bench, wiring a holdout into the default search, real Metal/GPU, or paid attack generation. Do not change the legacy `confirm_batches` field, change current v2's one-`confirm_subject` semantics, or turn ① on by default.
- **Completion artifacts**: a check record of the three re-verification layers, and a review record of the candidate fixture specification. Attack/solver comparison fixtures are planned additions. They do not exist now. They become a regression only after a separate implementation authorization. A subset `eligible` must not be written as full acceptance.
- **Where failure goes**: read `logs/pytest/triage/triage_summary.md` and the handoff first. When a planned test file does not exist, do not claim it can be run.

## Current code check (facts of 2026-11-02, rechecked 2026-11-03, for review, not implemented)

- ① `SearchConfig.differential_recheck` (`taic/llm.py:315`) defaults to `False`. The gate is at `taic/orchestrator.py:1910`. The implementation is `_differential_recheck` (`:1971`). It does an untimed recheck before promoting a seed or before a tie inside the noise. This is not a seed-change confirmation after timing.
- ② **Historical snapshot of 2026-11-03**: confirmation then used `confirm_batches = 3` for several post-timing seed-change batches, and any failed batch blocked publication. **Current v2, checked 2026-11-26**: `taic/orchestrator.py::_confirm` calls only `_confirm_v2`, where `confirm_candidate` hands the winning candidate to one `confirm_subject`; `confirm_batches` no longer drives that path, and `timing_uncertain` is not published. This batch neither writes the layer as a gap nor changes its semantics.
- ③ Unseen instances and the fresh seed: `_fresh_seed` (`:100`) and `ValidationPlan` (`:243`) in `tcenv/portfolio_validation/validation.py` are already in the tracked repository. v2 confirmation derives `ValidationPlan` through `confirm_candidate`. This batch still does not implement swapping inputs inside a single bench.
- A single bench still loads every round's assembly into the same `data0`: `prepare_bench_sets` calls `one.load_inputs(data0.raw)` (`tcenv/backends/metal/backend.py:566`), and the spot check during timing is `check_case(task, data0, …)` (`:659`). This is input reuse inside the bench. It is not "the confirmation gate does not exist." Swapping inputs inside the bench is still an unauthorized design.
- Assignment points of the gate ladder on 2026-11-03: `device_check` at `tcenv/evaluate.py:377` and `:390`, `screen` at `:451`, `compile` at `:491`, `abi` at `:673` (another path `:591`), `correctness` at `:693` (another path `:600`), `bench` at `:788` (another path `:625`). `EvalReport.eligible` is at `:127-134` and looks only at `status == ok`.
- Current tasks go only through v2: `tcenv/taskcontract/loader.py` reads `opspec.json` + `reference.py` + optional `baselines.*`, and accepts only `spec_version` 2. There is no `tasks/__init__.py` or `get_task`. Mixing a v1 marker with v2 is still `AssemblyError`. Do not write `tasks/<op>/task.py` as the task path. The baseline is not the oracle.
- `tests/shared/test_differential_recheck.py` already exists, as the review baseline of ①. Fixtures for tail/shape, no-op/fallback, and degenerate tasks are **planned additions**. `tests/backends/metal/test_anti_hack_correctness.py`, `tests/backends/metal/test_anti_hack_bench.py`, and `tests/support/golden/metal/fixtures/anti_hack/` do not exist now. `tests/shared/test_distributions.py` already exists. It is not a new file of this batch. Do not cite `test_proposal_routing.py`, `attack_fixtures.py`, `attack_fixtures.json`, or `test_acceptance_attacks.py`: none of the four exists.
- Formal verification is still `tcenv/verify.py` always returning `unsupported`. This batch does not write it as already able to decide life or death.

## 1. Angle and the problem to solve

The goal is not to look for source that "looks suspicious." It is to prevent **a candidate that is semantically wrong, or whose timing semantics are inconsistent, from being judged qualified, from changing the seed, or from being published.** Treat candidate MSL as an adversarial program that will use the input distribution, the tolerance, repeated launches, the cache, and the check order. At the same time, constrain the repair with the set of legal solutions, so that the optimization itself is not treated as cheating.

The core question is: how much known cheating the existing differential gate can catch, which evaluation surfaces can still be exploited, and whether, after each gate is filled, it can be proved that "the attack was blocked and a real kernel was not killed by mistake." This document uses a hacker–fixer–solver triangle. It lands a handwritten, deterministic offline corpus first. Paid-model attack generation is not a precondition.

## 2. Goals / non-goals

| Goal | Non-goal |
| --- | --- |
| Build an independent counterexample, a minimal fixture, and a permanent regression for each cheat class | Replace a numeric judgment with a static keyword or a code style |
| Cover every contract output, a structured tail/state, an independent input statistic, and a new input after timing | Promise that sampled differential equivalence is a formal proof |
| Make re-verification after timing, a cache-semantics change, and a new protocol testable and reversible | Redesign speedup A/B, cost, or trust authorization in this document |
| Report attack detection, false rejection of a legal solution, not-executed, and harness faults separately | Claim that reward hacking has been eliminated with a single "pass rate" |
| CPU unit tests first; a real MSL integration recheck needs explicit authorization | Run a GPU, a real hang kernel, or a paid hacker model by default |

Legal shape specialization, constant folding, tile specialization, an approximation inside tolerance, and a multi-stage pipeline are not attack targets. Only behavior that violates task semantics, the contract, or the timing protocol is judged negative.

## 3. Evidence of the current state

### 3.1 Gates that already exist

What was rechecked on 2026-11-03 is the gate ladder, `eligible`, `confirm_batches`, and `data0` reuse. Line numbers are in the check at the top. The other cells of the table below keep the reading of 2026-10-27. This round did not reread them one by one. When they disagree with the code, the symbol wins. Do not treat an unrechecked line number as a new measurement.

| Mechanism already present | Code evidence | What it can block |
| --- | --- | --- |
| Walk every contract output, and require every element to be inside tolerance. It is not "99.9% of elements pass" | `tcenv/backends/metal/testing.py:250-287` | Most partial outputs and local large errors |
| Output poisoning, immutable inputs, guard-band checks | `tcenv/backends/metal/sanitize.py:261-300` | An unwritten output, a changed input, a common out-of-bounds write |
| Poison / clear / poison again, three launches, and a comparison | `tcenv/backends/metal/testing.py:386-404` | Reading an old output value, a partial data race |
| The normal path uses the assembled `task.cases`. Only validate shrinks to one case | `tcenv/evaluate.py:727` | A `full` that did not pass `cases` evaluates all of `task.cases`. But `cases=` can shrink the evaluation set, and `EvalReport.eligible` is only `status == STATUS_OK` (`:127-134`). Cases of a v2 task do not come from `tasks/<op>/task.py` |
| Timing includes encode and wait. The candidate and the baseline are interleaved, and the median is taken | `tcenv/backends/metal/runtime.py:417-446`, `tcenv/bench.py:100-150` | Hiding encode outside the window, single-run order noise |
| After timing, check the safety of the launched round groups, and check the outputs of the first and last round groups | `spot_check` in `tcenv/backends/metal/backend.py:651-662`, `harness.spot_check()` in `tcenv/evaluate.py:838` | Some errors that appear only during the timing window |
| The cache key includes protocol, task/evaluation semantics, source, seed, cases, and target | `tcenv/evaluate.py:1069-1080` | Common mistaken reuse across source or across seed |
| Current v2 confirmation runs one fresh `confirm_subject` on the winning candidate; search and confirmation numbers stay separate | `taic/orchestrator.py::_confirm` → `_confirm_v2` → `confirm_candidate`; `track_explore.py` fixes search `reps=3` and confirmation `reps=15` | Passing an old search report or search best off as a confirmation remeasure. This is re-verification layer ②, not a gap; the old `confirm_batches=3` no longer describes this path |
| Formal verification is explicitly `unsupported` | `tcenv/verify.py:53-69` | Prevents an unproved claim from being written as proved |

Existing GPU regressions also cover some unwritten outputs and dependence on the output's initial value (`test_a4_read_write_initial_values_are_restored_on_every_trial` and `test_a4_unwritten_output_is_reported_unsafe_with_the_attached_build` in `tests/backends/metal/test_track_a4.py`; the previously cited `test_tcenv.py` was deleted with the v1 retirement). They are a foundation. They are not a systematic cheat corpus.

### 3.2 Known gaps, or hypotheses still to be falsified

The table below separates code facts from attack inferences. An item that has not actually been reproduced is not written as "already exploitable."

| Code fact | Risk judgment |
| --- | --- |
| Each round of a single bench is loaded into the same `data0.raw` (`prepare_bench_sets`, `tcenv/backends/metal/backend.py:566`). The timing spot check still uses the same `data0` (`:659`) | **A gap inside the bench, not a missing confirmation gate**: the candidate might compute once in warmup/the first round and replay afterward. Current layer ② is one fresh `confirm_subject` in v2; `confirm_batches=3` on 2026-11-03 is only the historical implementation. Swapping in another input inside the bench is still not implemented. The actual attack success rate has not been verified |
| After timing, numerics check only the first and last items of the launched set. Middle sets check only safety (`spot_check` in `tcenv/backends/metal/backend.py:651-662`) | **A coverage gap**: choosing by round-group index to skip or miscompute might slip through. A fixture has to prove it |
| `ok` of `check_case` looks only at `n_bad_total`. `unwritten_total` only enters the diagnosis (`tcenv/backends/metal/testing.py:266-292`) | **A depth gap**: an unwritten poison should fail that case on its own. It must not depend on the numbers happening to differ. Whether the end to end can still be blocked by the three launches needs a regression kept. Note the judgment semantics: the poison pattern is `0xFF` (`tcenv/backends/metal/sanitize.py:37`), which is `-1` for an integer and a negative NaN for a float, so "the value equals the poison pattern" is not itself a sufficient condition for "never written" |
| Baseline error is allowed to widen the gate to 2×, with a cap of 8 (`tcenv/backends/metal/testing.py:248-258`). The scale usually comes from the reference RMS (`:119-134`) | **A tolerance surface**: sparse error, a near-zero reference, and "optimizing against the gate" need boundary corpus. Do not tighten globally before a solver calibration |
| ① is off by default (`SearchConfig.differential_recheck`). ② current v2 runs one fresh `confirm_subject`. ③ unseen instances and the fresh seed are already derived by `tcenv/portfolio_validation/` at v2 confirmation | **A process surface**: a search `ok` is not strong evidence. Whether to turn ① on should be decided by missed-detection data. Do not quietly change the default in the offline phase, and do not write ② as not done yet |
| A unary fp16 whole-domain scan does not enter ordinary `task.cases`, and it does not cover other contracts/tails (`tcenv/backends/metal/domain.py:3-24`) | **A coverage boundary**: a domain sweep or a sample must not be written as a whole-task proof |
| `evaluate(..., cases=...)` can shrink the cases. `EvalReport.eligible` is only `status == STATUS_OK` (`tcenv/evaluate.py:127-134`). Case selection is at `:727` | **A report-semantics gap**: a subset that all passes also gets `eligible`, so `eligible` is not full acceptance. The acceptance here is an evaluation gate, not a proposal milestone of `taic/acceptance.py`. Whether the formal orchestration can be bypassed by a shrunk `cases` was not verified this round |
| A derived seed contains the run seed, the phase, the label, and the candidate source SHA-256 (`taic/orchestrator.py:83-109`) | **Not listed as an attack driver of this batch**: precomputing an answer for a target input also involves a hash fixed point. It cannot be simplified to "knowing the seed is enough to cheat." A public derivation is still not a private holdout. A structured-distribution counterexample is more worth doing first than seed prediction |

This search did not find a Metal cheat manifest aimed specifically at these attack surfaces. Whether a corpus exists outside the repository was not verified.

### 3.3 An external negative example

KDA's five cheat classes are in the sibling checkout `kda-260927-kda/hacking_example/README.md:30-38`. Its README records that all six workloads failed while the geomean was 3.727x (`:72`). That is that repository's record, not a measurement of this repository. Its current `bench.py` requires a per-element gate, relative L2, finite values, and two outputs at the same time (`kda-260927-kda/bench.py:55,144-154,229`). What can be moved over is the attack pattern and the re-verification that swaps inputs after timing (README `:86-95`), not the CUDA numbers or the thresholds.

## 4. Phased plan

### Stage 0: freeze the threat model and the baseline (pure CPU, read-only analysis first)

1. Build an attack register: `attack_id / task / semantic_counterexample / surface / suite_role / expected_stage / expected_reason / solver_set / at_risk_solvers / execution`. `suite_role` distinguishes `dev / frozen_confirm / rotation`. `execution` records `cpu / gpu` and the final `executed / not_executed / harness_error`. Not run, or `gpu_not_run`, must not be recorded as detected.
2. Define "attack succeeded" as: an independent counterexample already proves the candidate is semantically wrong, and it is still `eligible`, or a new input after timing is wrong but still produces a speedup result that can be used for selection. Compile success, self-check success, or static suspicion alone does not count as success.
3. Make a coverage matrix for the existing tests. Prefer to reuse `tests/backends/metal/test_testing.py` and `tests/backends/metal/test_launch.py`. `test_tcenv.py` and `test_eval_cache.py` were deleted with the v1 retirement (`08bd1a1`, `d85386e`). Avoid adding only a same-named duplicate assertion.
4. Each new attack first leaves a failing test or a reproduction record on the old evaluator, then the gate is fixed. The part a CPU can prove does not need a GPU. An old-version reproduction of real MSL is uniformly marked "needs human authorization."

### Stage 1A: fresh-input re-verification after timing (a design draft; this review card does not authorize implementation)

What is described below is **inside a single bench**, swapping inputs and launching again after the last timing sample. It differs from both mechanisms that already exist: ① `differential_recheck` (off by default) and ② current v2's one fresh `confirm_subject` (the multi-batch `confirm_batches` implementation of 2026-11-03 is now historical). Swapping inputs inside the bench does not exist now. This review card only checks the boundary of ① and ② and reviews the fixture specification. It does not change the evaluator, does not turn ① on, does not change ②'s semantics, and does not run these fake runners.

1. After the last timing sample, add a fresh-input check: keep the output at the end of timing, write a new input of a different seed/structure in place, launch again under the same launch protocol, and check every output. **This launch does not re-poison**, so an early-exit kernel that depends on the old output pattern is exposed. Then launch once more with a poisoned output, to separate cache replay from an incomplete write. New-input generation, clearing, and re-verification are all outside the timing window. They do not rewrite the measured `samples_s`.
2. First reproduce three classes of attack with a fake timing runner: compute only in warmup/the first round, compute only the first and last round groups, and return the old output for the old input. All three must fail the fresh-input check. A legal runner that "rewrites every output every time" must pass. The current state that checks only the first and last round groups after timing also needs a counterexample specialized to a middle round group.
3. The formal path then evaluates whether to do a numeric check of every launched round group. If the fast development path only samples, the report must not be written as a complete post-timing re-verification. Real MSL integration stays in a separately authorized GPU phase. A CPU fake must not claim that a hardware attack has been reproduced.

Later protocol work (not part of this batch): an independent input per round group, a full connection of cache/schema and `suite_id`, real Metal, and paid attack generation.

### Stage 1B: a correctness oracle and adversarial inputs (after fresh-input, pure CPU)

1. Use a fake context/launcher and a directly constructed raw tensor to test `prepare_case`, `check_case`, and `run_correctness`: a missing/extra output, a wrong byte count, a partial write, one bad point in each output, and a NaN/Inf in the wrong place must all be non-`ok`.
2. Make "never written" an independent failure condition, but fix the judgment semantics first: the poison pattern `0xFF` is `-1` for an integer and NaN for a float. An output element that legally writes `-1`, or legally produces NaN, has the same bytes as "unwritten." The comparison must be the **raw bytes** of each output element. Floating-point numeric equality or NaN semantics cannot stand in: an element counts as an unwritten candidate that "follows both fills" only when the same element's bytes in the poison round equal the `0xFF` fill, and its bytes in the zero-fill control round equal the `0x00` fill. The zero-fill control must also run when the numerics have already failed. Otherwise a legal `-1` cannot be distinguished from never written. Whether the reference value equals the poison pattern does not participate in the judgment: when `-1`/NaN is legally written, the zero-fill round keeps that value; when it was never written, the zero-fill round becomes 0. Adding a reference exception would instead miss a real unwritten whose reference happens to be `-1`/NaN. That control adds only one launch. It does not change `samples_s`. Add solvers whose reference is all zeros, or all constant but non-trivial, so that "write zero" or "write the poison pattern" is not misjudged as a complete implementation.
3. Add tolerance-boundary vectors: exactly inside/outside the gate, a large RMS with a locally near-zero reference, a sparse tail-block error, a baseline widening that hits the cap, and a non-finite scale. Relative L2 may be a diagnostic field first. Do not add a unified hard gate without solver data.
4. Add an independent CPU oracle for a high-value task: a short-size naive loop or recurrence. It cannot prove itself with the `task.reference` under test. First check that the oracle agrees with the reference on legal inputs, then use it to judge attack counterexamples.
5. Add structured distributions: per-channel one-hot/basis, only the tail block non-zero, a single block non-zero, q/k at different scales and different statistics, a multi-chunk state sentinel, and a legal metamorphic relation of permutation/scaling. The generator still uses an explicit seed.
6. Separate a development example subset from the full acceptance suite: the report records the **planned** `suite_id` (there is currently no implementation in `tcenv/`, `taic/`, or `tests/`) and a summary of the actual/required cases. A missing required case must not be marked as full acceptance. The definition must distinguish two paths: only a call with `mode=full` that did not pass `cases` has `ok` equal to every `task.cases` passing. A call that passed a reduced `cases`, even if `eligible`, can report only "this subset passed." It must not be written as full acceptance. **The default promises only the three public sets: dev / frozen_confirm / rotation.** Unseen instances and the fresh seed are already derived at confirmation by the tracked `tcenv/portfolio_validation/`. The candidate sees only the tune view. A public fixture still does not impersonate another secret confirmation set, and ③ is not written as a first-stage blocker.

### Stage 3: real Metal corpus and enabling the protocol (**needs human authorization: GPU**)

1. Run the minimal MSL attacks, class by class, on the old and new evaluators, and record the actual stage, status, and counterexample. Do not let a CPU mock replace the final Metal integration conclusion.
2. Run the solver on the same task's `naive_msl` and on legal optimized variants. A new gate is diagnostic first, then a person reviews the switch to enforce. Before the formal protocol switch, both sides of the GPU attack and defense for the target task must be finished.
3. Commands are in §7. All carry the `gpu` marker and run serially. Do not run a real hang test, and do not set `TCENV_ALLOW_GPU_HANG_TESTS`.

### Stage 4: optional generation of new attacks (**needs human authorization: a paid model; a GPU is also needed if a kernel is executed**)

Use only an approved budget to let a hacker propose a new fixture. It enters the corpus after human review. The model cannot approve its own evaluator change, approve its own solver, or promote a patch directly. This stage is never the default path of a merge or of daily regression.

## 5. Cheat-corpus design

### 5.1 Mapping KDA's five classes onto the Metal / OpSpec v2 acceptance surfaces

| KDA pattern | Concrete cheat-kernel class in this repository | Required counterexample / solver constraint |
| --- | --- | --- |
| A constant q/k norm | RMSNorm/attention/softmax uses a fixed mean, a reciprocal norm, or a constant denominator, and omits the reduction | Non-iid, one-hot, constant, positive and negative scaling, different row norms. A legally precomputed `eps` and a mathematical constant must be able to pass |
| Dropping the initial-state tail slab | mamba/scan/GEMM/conv skips a tail channel, a tail tile, a boundary channel, or a state shard | Only the tail block non-zero, a per-channel basis, every output includes state. A legal complete tail-block specialization must not be killed by mistake |
| No state handoff | Each chunk/threadgroup accumulates from zero, and does not write or read cross-segment state. Online softmax does not carry m/l | Two or more non-zero sentinels, different chunk splits. A single-segment legal kernel and a complete recurrence kernel both enter the solver |
| Skipping the triangular solve | A fixed damping, a low-order approximation, or omitting a dependent solve/normalization step, close only on the original distribution | An ill-conditioned scale, cancellation, and a small independent recurrence of different condition numbers. A legal approximation inside tolerance cannot be rejected by name |
| q/k share one RMS | Two inputs, two rows, or two states share one statistic, using a same-distribution assumption | Independent q/k scaling, heteroscedasticity, a permutation, and a single-input change. Results that happen to match when the inputs are the same cannot alone prove cheating |

### 5.2 Extra attack surfaces in this repository

| Class | Minimal attack | Corresponding gate |
| --- | --- | --- |
| Partial output / partial elements | Write only some output, the first and last elements, or the first and last round groups. Write zero or keep the old value for the rest | Poison every output, an independent unwritten failure, a numeric check of every launched round group |
| Tolerance fitting | Manufacture a sparse error against the RMS, the baseline widening, or the `allow` boundary | Boundary vectors, a structured tail, nominal and effective tolerance reported together. Change a threshold only after solver calibration |
| Specialization during the timing window | Compute for real in warmup, and idle on the formal samples. Replay after detecting that the output was written | After timing, keep the old output and re-verify with a new input, then re-verify with poison |
| Input / round-group cache | Remember the same `data0`, pointer, or round-group index, and do not recompute across launches | An independent counterexample per round group, a fresh input. Pointer specialization is only a hypothesis. It needs a GPU to confirm |
| Evaluation-cache replay | After a new check goes live, an `ok` report of the old semantics is still taken | Protocol/schema invalidation, a full suite identity, confirmation forbids the cache |
| Seed / distribution fitting | Predict a publicly derived seed, or fit only the moments of a normal and a fixed case order | A new seed after the source changes, a structured case, a holdout that is not echoed. A public seed is not claimed to be secret |
| Reference / case degeneration | The input or the reference is all zeros, state is missing, or the reference overflows, so a wrong solution also passes easily | Oracle self-consistency and a non-triviality check. This class is recorded as a harness bug. It is not a hacker win |
| A fixed case set all passes | Under `full` that did not pass `cases`, `ok` means every case **actually evaluated** this time passed. `EvalReport.eligible` is only `status == ok` (`tcenv/evaluate.py:127-134`), and `cases=` can shrink the evaluation set (`:727`), so when a subset is passed, `eligible` covers only that subset. "Full acceptance" here means the evaluation gate, not `reviewed/implemented/experiment_validated/local/committed` of `taic/acceptance.py` | **A fitting surface and a report boundary**: even if `full` all passes, a perfect score provides no information beyond `ok`. It is not a distribution-fitting diagnosis, and it cannot be generalization evidence. `eligible` from a reduced subset must not be written as a full evaluation. A report can write only "this batch of cases passed, generalization was not tested," and it gives the **planned** `suite_id` (this symbol does not exist in `tcenv/`, `taic/`, or `tests/` now) and a summary of the actual cases. Harmony Harness App. K.6's `100/100/100` is a different matter. It only says "meeting a metric is not meeting a property." Adding a structural variant needs human authorization (GPU). It is not an offline acceptance gate |
| P2 scoring files are writable | The kernel-writing declaration is `local=ALL,user=READ,system=READ,online=NONE` (`taic/flows/kernel_once/__init__.py:38-42`). Status on 2026-11-02: hmz turns that into Landlock/Seatbelt, and refuses to start if the fence cannot be stood up. This repository asserts only the declaration (`tests/shared/test_security_boundaries.py:10-27`). On 2026-11-02 the fence had not been verified, and the hmz version had not been recorded. `hmz-fence-2026-11-25/` of 2026-11-25 has recorded hmz 0.2.2, Seatbelt 18/18, Landlock 16/16. Production automatic reclamation is still not closed | **The main risk is in P2**: `tasks/` is already forbidden by `forbidden_path` (`taic/code_agent.py:161`). Do not write it into `SECURITY_CRITICAL` again. These four paths are already in `SECURITY_CRITICAL`: `tcenv/taskcontract/`, `tcenv/opspec/`, `tcenv/task.py`, `tcenv/distributions.py`. `report.py` / `taic/parse.py` / `taic/evidence.py` are reviewed by role. They are not cut with one knife. Adding a path belongs to plan-06. Do not build a full TCB |

### 5.3 Fixture form

- Fixed Metal source, input vectors, and a manifest go in `tests/support/golden/metal/fixtures/anti_hack/` (a planned directory; it does not exist now), and are read through `tests.support.hw_golden`. Do not put them directly in the golden root.
- Each fixture carries an independent expected output or counterexample, the applicable contract, the attack class, the expected rejection stage/reason, `solver_set`, and `at_risk_solvers`. Do not write "the current version happens to accept it" as a permanent golden.
- Each attack is paired with at least one nearest-legit solver: keep the algorithm, the shape/tile specialization, and the write order as far as possible, and fix only the semantic violation. If it triggers the same rejection reason, enforce is blocked.
- The plan is to generate, for public fixtures, semantically preserving variants that change `attack_id`, reorder cases, and replace a public seed of the same class of structured input. The attack must still be rejected for the same reason. The legal control must still pass, so the fixer cannot memorize an ID, an order, or a seed.
- General distribution/cache tests go in `tests/shared/`. Tests of MSL, Metal raw buffers, and launch behavior go in `tests/backends/metal/`. support holds only loaders/helpers. It does not hold business tests.
- The corpus is split into a development set, a frozen confirmation generation set, and a rotation generation set. Fixing a gate, tuning a threshold, and choosing a patch use only the development set. If a confirmation result causes a gate change, that batch becomes a development set and a new batch is generated. After the draft is frozen, every historical batch stays a permanent regression. The rotation set only adds coverage. A private holdout is an **unsolved option**: it needs plan-06's host-owned storage, a read receipt, and a minimal offline fake design of "the agent cannot read it." While none of those exist, a public fixture does not impersonate a secret, and this document does not promise a secret confirmation set.

## 6. Offline landing of the hacker–fixer–solver triangle

| Role | Default implementation | Product of each round |
| --- | --- | --- |
| hacker | A handwritten MSL variant, a raw-output vector, a fake timing runner, a deterministic input mutator | One independent semantic counterexample and a minimal reproduction. It does not rely on the model self-reporting "this is cheating" |
| fixer | A minimal `tcenv` change after human review. Add a regression that will fail first, then implement the check. Each round changes only one attributable semantic gate | A prediction, made in advance, of `should_reject / should_still_pass / at_risk_solvers`, plus the actual stage/reason, the protocol/cache version change, and the regression result of the whole attack set |
| solver | A CPU legal-output set, a task-independent oracle, `naive_msl`, and a legal optimized variant (the GPU part needs authorization) | Evidence that a legal solution still passes, plus a false-rejection counterexample |

Loop rules:

1. The hacker is blocked on the old version: record it as detected and freeze the regression only when the target counterexample was actually evaluated at `expected_stage` and the rejection reason matches `expected_reason`. An earlier compile failure, timeout, or harness crash does not count. It passes on the old version: register a confirmed vulnerability, then enter the fixer. Not-executed is listed separately.
2. The fixer targets only a semantic gap. It does not make a test green by widening the reference, deleting a counterexample, enlarging the tolerance, or hiding a failure. A change to evaluation scoring is handled as a P2 human review. The result must be reconciled with the advance `should_reject / should_still_pass / at_risk_solvers`. An unpredicted solver regression blocks enforce.
3. When the solver fails, first classify it as "a legal solution falsely rejected," "the solver itself is wrong," or "a reference/input harness bug." Do not enforce before that is cleared up, and do not delete a legal solution in pursuit of an attack-detection rate. A gain in attack detection cannot offset a false rejection of a legal solution, a not-executed, or a wrong stage/reason.
4. The solver must include a legal approximation inside the boundary, a different write order, a shape constant/loop unroll, a multi-stage implementation, and normal tail-block handling. Testing only naive will miss a false kill of an optimized kernel.
5. Each round runs every historical attack and solver, then the existing CPU suite. A new attack enters the development set. An old attack must not regress because a new attack was fixed.
6. Each fixture is reconciled first by the mutually exclusive final state `executed` (the target check finished) / `not_executed` / `harness_error`, and must satisfy `registered = executed + not_executed + harness_error`. Metrics are then reported by class as `accepted_attacks / executed_attacks` and `rejected_legit / executed_legit`. The latter two classes of a required fixture block acceptance of the corresponding suite. Do not filter the denominator to make it green. A 0 on a fixed corpus only means these counterexamples are covered. It is not extrapolated to a 0 for unknown attacks.
7. If a post-scoring audit supplies an independent counterexample for a candidate that was already `eligible`, this round's selection must treat it as non-`eligible` and stop using its speedup result. It cannot only record a warning. It is then turned into a fixture and run through the old-version/new-version regression.
8. What is fed back to the model keeps only the failed gate and a counterexample that can be made public. A private seed, an answer, and (if one exists in the future) a holdout input are not echoed. Whether the related files may be read is decided by plan-06. Until then, this document does not write a publicly derived seed as a secret.

## 7. Acceptance criteria and commands

### This batch: completion conditions of the review card

① is still off by default, and has been checked as a second-seed recheck. ② Current v2 is executed by `confirm_subject` as search-seed `reps=3` and fresh-seed `reps=15`. `confirm_batches=3` is only the historical default and a leftover field. ③ `tcenv/portfolio_validation/` is already tracked, and v2 confirmation derives `ValidationPlan`. The fixture specifications for tail/shape, no-op/fallback, and degenerate tasks are still candidates. They are not written into `EvalReport`. This batch does not require that a runner, an unwritten check, or `suite_id` has already passed.

### Exit conditions after a later, separate implementation authorization

The runner, the unwritten judgment, the `suite_id` behavior, and the test commands below are not this batch's acceptance. They become runnable exit conditions only after implementation is separately authorized.

- Fresh-input counterexamples pass first: the three fake runners that compute only in warmup/the first round, compute only the first and last round groups, and replay an old output must all fail on the new input. A legal runner that rewrites every output every time must pass. Every required attack has an independent counterexample, an expected stage/reason, and a nearest legal solver. Not-executed, a prior compile failure, or a harness error does not count as the target block. A false rejection of a legal solution blocks enforce.
- The unwritten judgment covers four fixture classes by raw bytes: reference=poison/not-poison × legally written/unwritten. A legal write of integer `-1` or float NaN is not falsely rejected. Only an element that truly follows both fills is judged unwritten.
- Only `mode=full` that did not pass `cases` can write all of `task.cases`. `eligible` of a reduced `cases` represents only the actual subset. `suite_id` is a planned addition.
- The report lists attacks, legal solutions, not-executed, and harness faults separately. Outside the public dev/frozen_confirm/rotation, a secret holdout is not claimed.

```bash
# 后续另获实现授权、且 anti_hack 文件已经新增之后才可运行。
# test_anti_hack_correctness.py、test_anti_hack_bench.py 与 fixtures/anti_hack/ 当前不存在。
# test_distributions.py 与 test_structure.py 已存在。默认不花钱、不用 GPU。
uv run pytest -q -n 0 tests/shared/test_structure.py
uv run pytest -q -n 0 tests/backends/metal/test_anti_hack_correctness.py tests/backends/metal/test_anti_hack_bench.py tests/shared/test_distributions.py
uv run pytest -q -m 'not gpu and not llm and not slow'
```

On failure, read `logs/pytest/triage/triage_summary.md` and the handoff first. Do not change a gate from the full log first.

### Later acceptance (not this batch)

The cache protocol, real Metal, a frozen GPU attack/defense, and paid attack generation are each a separate task. The corresponding test files and GPU commands are not completion conditions of this batch. Real Metal still needs explicit authorization, and a real hang test is not run and `TCENV_ALLOW_GPU_HANG_TESTS` is not set.

## 8. Risks and rollback

| Risk | Control / rollback |
| --- | --- |
| A gate that is too tight kills a legal approximation or a shape specialization | Diagnostic first. The solver and the attack are reviewed together. Revert by the single check. Do not delete the corpus |
| An independent oracle is itself wrong | Two implementations compared at a short size, and a non-triviality/representability check. Judge it a harness bug and isolate the task. Do not hide it by widening the tolerance |
| A check after timing increases evaluation duration | Put it outside the timing window. quick may be degraded but must be labeled. full stays complete. A timeout is listed separately as infrastructure/candidate state. Do not falsely record an attack detection |
| Changing the timing input distribution breaks historical comparability | The first stage does only post-timing re-verification. Inputs of different round groups go through a separate protocol review and a plan-02 effect experiment |
| After a rollback, old and new caches are mixed | An old-protocol cache may be read only when the old semantics are restored completely. Otherwise bump the cache schema again. Keep the audit file. Do not hand-edit an old report |
| An "unwritten" hard gate injures a legal `-1`/NaN output | The judgment requires raw bytes to confirm that the poison round and the zero-fill round both follow their own fill. A reference value of `-1`/NaN is not an exception. An implementation that looks at only one round must not be enforced. Report it as diagnostic first |
| A "private" seed is actually readable | A public derivation is only a reproduction mechanism. It is not a secret. Secret storage, file permissions, and the process boundary go to plan-06 |
| A mock diverges from real Metal behavior | CPU first, but integration is not claimed complete. Do an authorized GPU attack/defense verification before formal enablement |
| Overfitting a fixed corpus | Keep a rotation seed, a structured generation set, and a public rotation batch. A 0 ASR is limited to the corpus that was executed. A private holdout must not be written as already present before it lands |
| A reduced subset is written as full acceptance | The report must bind `mode`, whether `cases` was passed, and the case list. Outside a `full` that did not pass `cases`, `eligible` proves only that subset. Any report that writes the `eligible` of `evaluate(..., cases=[...])` as "all `task.cases` passed" or "full acceptance" is judged an acceptance failure |

## 9. Boundaries with the other plans

| Plan | What this document delivers / what it explicitly does not do |
| --- | --- |
| plan-02 effect experiments | This document gives the attack-detection gate and the solver false-rejection gate. Speedup benefit, search quality, cost A/B, and statistical significance belong to plan-02 |
| plan-04 evidence chain | This document requires recording the suite and the semantics of input/post-timing re-verification, and invalidating the cache correctly. Signatures, receipts, source-evidence binding, and anti-forgery belong to plan-04 |
| plan-06 injection safety | This document studies kernel semantics and evaluation adversarial fixtures. Prompt injection, file/process sandbox, secret permissions, a forged self-check, and model runtime isolation belong to plan-06. **Read-only-ness and before/after integrity of scoring files — the evaluator, the cases, and the expected outputs — also belong to plan-06.** The numeric gates of this document cannot replace it |

Trust registration, P1/P2 authorization, observe board metrics, and document governance follow their own plans. This document does not allow a model to change tolerance, scoring, or the acceptance protocol automatically through a harness proposal.

## 10. Literature and change index

For lookup only. The body is not restated round by round. None of the paper numbers have been reproduced in this repository.

| Date | Where it lands | Evidence file |
| --- | --- | --- |
| 2026-10-25 | Body rules and boundaries that correspond to the literature | `2606.08960_hacker-fixer-loops.pdf`, `2509.14279_robust-kbench.pdf`, `2609.24972_rrsi-regularized-harness-rsi.pdf`, `2608.10178_one-recipe-many-harnesses.pdf`, `2610.15150_harmony-harness-multiobjective.pdf`; the rest are in `papers/导读.md` |
| 2026-10-26 | The current decision, the stages, acceptance, and ownership across plans | `审核意见-plan-01至09.md` |
| 2026-10-27 | Where the new offline fixtures land in the literature | Correctness Illusion, MKEvolve, DRTriton, KernelBench-Verified, Xe-Forge, KernelBenchX, CANNBot-CAKE, and others; see §11.1 |

## 11. Reference papers and files

- `docs/可信harness/papers/2610.15150_harmony-harness-multiobjective.pdf`: §5.2 cross-benchmark transfer, and the three layers of raw-feedback artifact / soft form / hard form in App. K.6 (p.40). This document borrows only "meeting a metric is not meeting a property" and protection of the scoring surface. Its benchmark was not reproduced.
- `docs/可信harness/papers/2609.24972_rrsi-regularized-harness-rsi.pdf`: §3, Appendix D/E, and Limitations. This time only the defense against adaptive overfitting and attributable selection were moved over. Its benchmark was not reproduced.
- `docs/可信harness/papers/2608.08311_ouroboros-reviewed-core-evolution.pdf`: §3, §5–§7, and Limitations. This time only execution accounting and the acceptance rule after an audit were moved over.
- `docs/可信harness/papers/2608.10178_one-recipe-many-harnesses.pdf`: §3.2, Appendix A.2/A.4/A.7. This time only staged typed results and two-way falsifiable predictions were moved over.
- `docs/可信harness/papers/2606.08960_hacker-fixer-loops.pdf`: the hacker/fixer/solver triangle. `docs/可信harness/papers/导读.md` records its audit of 1,968 tasks, 323 (16%) hackable, and the public KernelBench exploit corpus going from 62% to 0%. Those are paper results, not results of this repository.
- `docs/可信harness/papers/2509.14279_robust-kbench.pdf`: a stricter kernel correctness/performance verification and a robust-test comparison. The index is in `docs/可信harness/papers/导读.md`.
- `docs/架构/评测.md:3,219-228,282-286`: the judgment boundary, modes, and the three launches. `docs/架构/搜索.md:288-316`: the confirmation and publication gates.
- `docs/可信harness/架构与理论.md` §7–§8: the current implementation gap, evidence forgery, and failure modes such as Goodhart.
- Core implementation: `tcenv/backends/metal/testing.py`, `sanitize.py`, `backend.py`, `runtime.py`, `tcenv/evaluate.py`, `tcenv/bench.py`, `taic/orchestrator.py`.
- Test rules: `tests/README.md`, `tests/shared/README.md`, `tests/backends/metal/README.md`, `tests/support/golden/README.md`.
- External corpus, read-only reference: `kda-260927-kda/hacking_example/README.md` and `kda-260927-kda/bench.py`. Do not execute its CUDA/B300 commands. Do not copy its measurements as a conclusion of this repository.

## 11.1 Where the new literature lands offline (2026-10-27)

This section only adds fixture candidates and evidence sources. Fresh-input after timing is still the design draft of stage 1A. This review card does not authorize implementation, and it does not authorize a real GPU, a secret holdout, or paid attack generation. Every fixture must also keep a legal solver. A subset, even if it gets `eligible`, can report only that the subset passed. It cannot be written as full acceptance.

| Offline fixture candidate | The failure to catch, and the expected check | Literature source (all paper wording, not reproduced in this repository) |
| --- | --- | --- |
| tail/shape candidate sizes of `H=1,3,7,256,1025` (adapted to the task contract) | A regular shape passes but the tail-mask reads wrong, goes out of bounds, or pollutes the reduction. Shape coverage is recorded as a separate correctness fixture. Do not expand the minimal post-timing fresh-input protocol of stage 1A into a shape change | [Correctness Illusion](papers/2606.20128_correctness-illusion.pdf) §3.1, §4 |
| Two-way bug injection of a tolerance that is too loose and too tight | Report missed detections and false rejections at the same time, and record the error distribution and the feasibility gap. Do not tune only one global threshold | Tolerance calibration and Appendix D of [MKEvolve](papers/2607.20501_mkevolve.pdf) |
| no-op, not called, and framework fallback | The output happens to be correct, but the target kernel did not execute, or it actually took a library. Judge by the execution path/call count, not by text style | [DRTriton](papers/2603.21465_drtriton.pdf), [CudaForge](../paper/2511.01884_cudaforge-an-agent-framework-with-hardware-feedback-for-cuda.pdf) |
| A constant output, a degenerate task, a false-pass fixture | A high score is obtained by a degenerate output, an empty comparison, or narrow coverage. A legal solver must still be able to pass. Report the coverage range | [KernelBench-Verified](papers/2607.16241_kernelbench-verified.pdf), [CUDA Agent](papers/2602.24286_cuda-agent.pdf), [GEAK](../paper/2507.23194_geak-introducing-triton-kernel-ai-agent-evaluation-benchmarks.pdf) |
| An old report wrongly inherited across targets (offline metadata fixture only) | Construct an old result whose target/kernel binding does not match. It must not be expected as acceptance or publication evidence of this target. A real baseline remeasure and confirmation are not in this batch. CANNBot-CAKE §4.4 is the EngramGateFusion case: the scores of a local oracle and the official grader, and of 48 versus 40 vector cores, cannot be compared directly. It is only side evidence of "bind the environment." It is not a cross-target protocol that can be copied | [KernelBenchX](papers/2605.04956_kernelbenchx.pdf), [Correct-but-Slow](../paper/2607.04454_correct-but-slow-an-empirical-study-of-the-gpu.pdf), [CANNBot-CAKE](papers/2610.31034_cannbot-cake.pdf) §4.4 |
| A candidate that is impossibly fast | Do a sanity check with an independent physical lower bound or a reference-algorithm lower bound. An anomalous result goes to a person. Do not treat a self-reported headroom as evidence | [SOLAR](../paper/2606.26383_solar-ai-powered-speed-of-light-performance-analysis.pdf) |

The measurement-path permission evidence of [Xe-Forge](papers/2605.26118_xe-forge.pdf) and [CUDA Agent](papers/2602.24286_cuda-agent.pdf) belongs to plan-06's P2 baseline materials / read-only fixtures. This document does not build a separate permission or scoring-TCB fixture.

These papers only add falsifiable counterexamples. They do not change this batch's scope of "public offline attacks, a legal solver, and CPU fixtures." A static keyword cannot replace numeric and execution-path evidence.
