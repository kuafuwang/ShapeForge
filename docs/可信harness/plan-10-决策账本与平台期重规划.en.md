[English](plan-10-决策账本与平台期重规划.en.md) | [简体中文](plan-10-决策账本与平台期重规划.md)

# plan-10: decision ledger and plateau replanning

Status: **phases 1 and 2 have landed on CPU and fake sessions, and the switches default to off** (those two pieces were authorized on 2026-11-10. `task_ledger` defaults to off, and `plateau_after` defaults to 0. This is not evidence that search got faster, and there is no GPU evidence. It does not occupy the 8 work packages in section 3 of the README). Check date: the specification is from 2026-10-29; on 2026-11-03 two sentences, the recheck and the ledger hookup, were revised against the code of that day; on 2026-11-10 phases 1 and 2 landed. Offline by default. No model is called, no GPU/NPU is used, and `taic` is not run.

## Flow at a glance

The **decision ledger** compresses tried directions, evidence, and failure reasons into a brief the next session can read. A **plateau** means several consecutive rounds without a new best. Both currently change only task-brief text; neither changes search policy automatically.

```mermaid
flowchart TD
  H["Historical candidates and classifications"] --> L{"Is task_ledger on?"}
  L -->|"No: default"| N["Latest 5 rows, 400 bytes"]
  L -->|"Yes"| F["format_ledger_for_planner<br/>keep the brief within 900 bytes"]
  F --> P{"plateau_after is above 0<br/>and the stall reaches its threshold?"}
  P -->|"No"| T["Ledger brief only"]
  P -->|"Yes"| A["Append an architecture hypothesis and falsifier"]
  N --> E["Only task-brief text changes<br/>no speed proof and no new Agent"]
  T --> E
  A --> E
```

## Current decision (this batch does / does not / finished artifacts / where failures go)

- **This batch does**: the CPU and fake-session implementation and tests of phases 1 and 2. `task_ledger` defaults to off, and `plateau_after` defaults to 0.
- **This batch does not**: it does not turn these two switches on by default, does not change `patience`, does not turn on `diversity_archive`, does not add a resident Agent or a third committee, does not automatically rewrite the architecture, does not build a knowledge base, does not add an NCU/msprof gate, does not overlay automatically, does not widen trust, does not run a GPU, and does not call a model. A ledger appearing in the task brief is not search getting faster.
- **Finished artifacts**: `nodes_from_candidates`, `SearchConfig.task_ledger`, `SearchConfig.plateau_after`, and `tests/shared/test_task_ledger.py`.
- **Where failures go**: when an offline test fails, read `logs/pytest/triage/triage_summary.md` and the handoff first.

## 1. Goals and non-goals

| Goals (phases 1 and 2 have landed on CPU / fake session, default off) | Non-goals |
| --- | --- |
| On a fake session, check whether the existing ledger text appears in the next task brief | Do not write "the text appeared" as search getting better, the GPU getting faster, or the architecture having been rewritten |
| Check that a `falsified` hint says not to repeat, and that an `untested_impl_fail` hint may retry with a hint | Do not add classification rules, and do not rename a compile failure as a direction that has been falsified |
| A plateau only plans one architecture-hypothesis hint; the trigger is given explicitly by the fixture | Do not add a resident architecture Agent; do not change `patience`; do not call `select_diverse_parent` |

## 2. Evidence of the current state

On 2026-11-03 the items below were rechecked read-only. No search was run. The branch order of `classify_outcome` follows the 2026-10-29 reading. This round did not reread that function line by line. If it disagrees with the code, recheck against the symbol. Do not treat the classification order below as a new measurement.

- `SearchConfig.plan_ledger` defaults to `True`. The task brief seen on 2026-11-03 is the most recent 5 lines of history. The dashboard reads `plan_ledger`. That is not the next task brief. On 2026-11-10 a `task_ledger` that defaults to off was added separately: while it is off, a seeded task brief is still those 5 lines and 400 bytes; only after it is turned on does the text become `format_ledger_for_planner`. The field table in `docs/架构/搜索.md` records this default. A direction line does not depend on multiple first drafts: it is recorded whenever `init_samples` is greater than 1 or `task_ledger` is on. When only the ledger is on and the first draft is still 1, the relay session's title uses the recorded direction. When both are off, the task brief does not require that line. Within the 900-byte budget the latest complete node and the closing retry sentence are kept. An unresolved recheck stays untimed and does not advance the parent seed.
- `tests/shared/test_architecture_plan.py` asserts implementation failure, `falsified` when `within_noise=False` and the result is slower, and `validated_win`. On 2026-11-10 that file and `tests/shared/test_task_ledger.py` added `status=ok`, `improved=False`, `within_noise=True` → `validated_tie`. This covers classification. It is not a claim that all four classes have already been timed in a real search.
- `diversity_archive` defaults to `False` (`taic/llm.py:317`). `select_diverse_parent` is defined at `taic/policy.py:292`. This round did not see the search loop in `taic/` call it. Call sites are still whatever the tests show. `patience` is only responsible for stopping. Neither of these is yet a plateau reopening the architecture.
- Do not write the recheck as "there is no post-timing input-swap gate". (1) `differential_recheck` defaults to off (`taic/llm.py:315`). (2) Post-timing confirmation. The implementation on 2026-11-03 had `confirm_batches=3` on by default (the v1 confirmation batches in `taic.toml`, `taic/llm.py`, and `taic/orchestrator.py`). Rechecked on 2026-11-26: v2 `_confirm` goes only through `_confirm_v2` and hands the winning candidate to one `confirm_subject` with `reps=15`. `confirm_batches` is a legacy field, and `taic/track_explore.py` still requires it to equal 1. (3) Derivation of the secret holdout lives in the tracked `tcenv/portfolio_validation/`. The default search loop does not call it. This page does not change those three layers.
- The list above is the state of this repository. ForgeKernel's outer-loop replanning, self-promoted goals, and speedups are **paper claims / not reproduced in this repository**, and they are not written into acceptance. Numbers follow only [guide §2J](papers/导读.md). This page does not copy them again.

## 3. Phased steps

Phases 1 and 2 were written into CPU and fake sessions under the 2026-11-10 authorization. `task_ledger` defaults to off, and `plateau_after` defaults to 0. While they are off, a seeded task brief is still the most recent 5 lines and 400 bytes. This only proves classification and prompt text. It is not search getting faster, and there is no GPU evidence.

0. **Specification.** The input is a preset trace and history rows. It does not read a real `runs/`. Exit condition: a person confirms that this page does not write a paper speedup as a fact. The specification stays here. Phases 1 and 2 have already been done below them, and they default to off.
1. **Three deterministic checks (landed, switches default off).**
   - Classification: do not change the decision order of `classify_outcome`. `improved` is `validated_win`. `within_noise=True` is `validated_tie`. A tie inside the noise is not recorded as `falsified`. The CPU fixture is `status=ok`, `improved=False`, `within_noise=True` → `validated_tie`, in `tests/shared/test_architecture_plan.py` and `tests/shared/test_task_ledger.py`.
   - Task brief: the same fake history. The control group (the side without the change) has only the most recent 5 lines of history. The treatment group (the side with the change under test) turns on `task_ledger` and switches to the text of `format_ledger_for_planner`. Assert that the treatment group contains the ledger and the control group does not. This only proves whether the text is present.
   - Retry discipline: in the treatment group, `falsified` carries "do not repeat", and `untested_impl_fail` carries "may retry". Twelve long directions must still leave the last round and this sentence inside 900 bytes. No model is called to see whether it really changed direction.
2. **A plateau only changes the prompt (landed, default off).** `plateau_after` defaults to 0. When it is greater than 0 and the number of stalled rounds reaches it, a seeded task brief gains one extra paragraph. The paper's "three consecutive times with no new best" is the authors' engineering choice. It has not been reproduced in this repository, and it is not adopted as the default threshold. That paragraph only states: what the hypothesis is, which records it depends on, and which observation would refute it. The committee count, `harness_auto`, `diversity_archive`, and `patience` keep their original values. A second process is not started.

## 4. Offline acceptance

The runnable item is `tests/shared/test_task_ledger.py`, plus the `validated_tie` assertion in `tests/shared/test_architecture_plan.py`. Passing only means classification and text. The "explicitly does not count as passing" column in the table below still applies.

| Check | Input | Pass condition | Explicitly does not count as passing |
| --- | --- | --- | --- |
| Classification regression | The original three assertions, plus a CPU fixture with `within_noise=True` | `improved` is still `validated_win`; slower with `within_noise=False` is still `falsified`; the new fixture requires `within_noise=True` → `validated_tie` | Writing a within-noise tie as `falsified`, or writing that these fixtures already prove a real search covered all four classes |
| Task brief contains the ledger | Fake history, no GPU | The treatment group contains a ledger section; the control group has only the most recent 5 lines of history | A real search getting faster, or a confirmed speedup |
| Retry hint | The same fake ledger | The two kinds of hint match the last sentence of `format_ledger_for_planner` | The model in fact did not repeat some direction |
| Plateau hint | A fake plan with `plateau=true` | Only one extra hypothesis paragraph; no new Agent, no widened configuration | Automatically changing the kernel architecture, or turning on `diversity_archive` |

## 5. Risks, rollback, and boundaries with the other plans

- If the ledger is read as a source of fact, one `ok` will be treated as a direction already confirmed. Ledger text can only be a planning hint. It cannot replace a `tcenv` report or the confirmation gate.
- Making the plateau into a second Agent would widen the execution surface. Rollback is to turn off `task_ledger` and set `plateau_after` back to 0. The default is already that, and a seeded task brief still uses the most recent 5 lines of history.
- This batch of plan-02 changes the cost-ledger reading, fixes repetitions, and pairs by pair identity. It does not take in the experiment of this page, and it does not implement "raise the TASK budget".
- plan-05 continues to forbid treating two Agents as an independent review. This page does not add a review role.
- This batch of plan-07 only does filtering and manual deduplication. Recipe fields are not given a database here.
- A plan-08 receipt only proves delivery. Ledger row counts and architecture-intervention counts are not an effect.
- The three-layer recheck of plan-01 stays as it is: `differential_recheck` defaults to off; current v2 confirmation is one `confirm_subject` with fresh `reps=15`, and `confirm_batches` is only a legacy field; holdout is not wired into the default search. (1) is not a post-timing seed-swap confirmation. Classification already has a branch for "a wrong result on the second seed is not `falsified`". This page does not change that gate.
- The existing interleaved A/B, `required_gain` / `noise_z` / confirmation batches, and `stop_at_roofline` stay as they are. They are not written as new requirements.

## Appendix: literature and change index

| Date | Content | Source |
| --- | --- | --- |
| 2026-10-29 | Registered as a research candidate; not authorized, not run | [ForgeKernel survey](ForgeKernel-调研.md) §4.2, §7.4; numbers follow [guide §2J](papers/导读.md) |
| 2026-11-10 | Phases 1 and 2 landed under the CPU and fake-session authorization. `task_ledger` defaults to off, and `plateau_after` defaults to 0. Tests are in `tests/shared/test_task_ledger.py`. This is not search getting faster, and there is no GPU evidence | Plan to raise LLM kernel speedup |

ForgeKernel ([papers/59558_ForgeKernel_Self_Evolvin.pdf](papers/59558_ForgeKernel_Self_Evolvin.pdf), ICLR 2027 double-blind submission, anonymous, no official code/artifact) describes an outer loop: reopen architecture analysis when there is a run of no new best, the curriculum is finished, or a gate is stuck. **Paper claims / not reproduced in this repository.** The abstract says 18 of 22 expert-library units. The body separately says 25 of 29 cells. Seven generated system kernels separately report a geometric-mean +39.4%. These are three sets of claims. They cannot be mixed, and they cannot be this page's acceptance. K-Search has public high-level/low-level division-of-labor code. Its results cannot stand in for ForgeKernel, and this page also does not import its difficulty gate or utility function.
