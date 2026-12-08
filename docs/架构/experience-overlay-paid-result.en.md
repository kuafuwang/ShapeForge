[English](experience-overlay-paid-result.en.md) | [简体中文](experience-overlay-paid-result.md)

# Result of the live paired experience-overlay run

P2-U records the experience-overlay pairing that has already been run. The task is `gemm_silu`, fp16, small, two pairs, frozen protocol. The primary metric is the median, over the complete pairs, of `treatment.confirmed_speedup - control.confirmed_speedup`. δ = 0.01, `allowed_regression=0`. The two pair differences are -0.10295850321802247 and -0.19655229305915878. The median difference is -0.14975539813859062, `excluded_pairs=[]`. `experiment_complete=true`, `complete_pairs=2`, `verdict=no_gain`, `adopt_overlay=false`, `publication_allowed=false`.

Under this gemm_silu/fp16/small, two-pair, frozen protocol, there was no gain. This is not a general proof that "experience is never useful." The treatment group (the side with the change under test) has a higher `lift_median`. The primary metric still failed. A secondary metric cannot rewrite `verdict=no_gain`. This Plan 3 experiment has been executed and did not pass. Plan 4 has not started. The NPU is still simulation-only.

## Read first: how this negative result enters the lifecycle

> This is the historical result snapshot of the **2026-11-14 live pairing**, checked against the archive on 2026-11-26. It is neither the current default policy nor a production publication. For current status see [AGENTS.md](../../AGENTS.md).

| Term | Plain-language meaning | Role in this note |
| --- | --- | --- |
| overlay | Frozen experience text appended to the treatment group | It is model input, **not hardware evidence**; evidence comes from the real runs it cites and from this remeasurement |
| pair | One control / treatment pair with the same task, seed, and protocol | Compares confirmed differences rather than subtracting unrelated runs |
| δ | The minimum meaningful gain approved before the run | The primary metric must cross it; it cannot be lowered afterward |
| `lift_median` | Median improvement of each group relative to its own init | A secondary metric that cannot overturn the paired confirmed difference |
| `no_gain` | No sufficient gain was measured under this frozen protocol | Implies only `adopt_overlay=false`, not that every lesson is always useless |
| retirement | Stop an obsolete lesson from entering new sessions | `stale`/`retired` entries are filtered; rejecting this overlay does not rewrite the source lesson's state |

```mermaid
flowchart TD
  frozen["reviewed and frozen overlay"] --> inject["control 0 copies / treatment exactly 1"]
  inject --> run["2026-11-14: two controlled live pairs"]
  run --> fresh["four fresh confirmations<br/>identity match"]
  fresh --> metric["primary metric: median paired confirmed difference<br/>-0.14975539813859062"]
  metric --> verdict["verdict=no_gain<br/>δ=0.01, allowed_regression=0"]
  verdict --> adopt["adopt_overlay=false<br/>do not install as default experience"]
  adopt --> retain["retain cell, cost, and recovery-chain evidence<br/>publication_allowed=false"]
  verdict -->|a secondary metric cannot overturn it| secondary["a higher lift_median still does not pass"]
```

In the lifecycle this is “reviewed for effect and not adopted,” not automatic `retired` status for the original lesson. If a global lesson later becomes obsolete, human review marks it `stale`/`retired` so the new-session filter excludes it. The old overlay and this run remain unchanged; deleting history is not retirement.

Acceptance is recomputed from the run files in `runs/p2u-experience-overlay-paid-20261114`. `summary.json` is only a cross-check. It cannot stand as the conclusion by itself. The P2-I through P2-T manifests keep their original bytes. This document does not change the historical documents of P2-S or P2-T.

## Four-cell subject

| Cell | confirmed | Source SHA-256 | identity | run_seed | Spend |
| --- | --- | --- | --- | --- | --- |
| control rep1 | 1.8415238580482542 | `e890effe3df919c67aa23858dc2a28327eb4edc2387c3d3c803ceada4b37b910` | match | 7 | 2.92720628 |
| treatment rep1 | 1.7385653548302318 | `b9b34b66f7eb3e3e56fe2bab82668a68d335f24fce63d831c09f61d10debacd6` | match | 7 | 3.665203884 |
| treatment rep2 | 1.564200200680351 | `d40fbf255f3cded6d75393ca1024131ddf3a2134a80fd8d9b3abe75032aa7f45` | match | 7 | 4.5453007240000005 |
| control rep2 | 1.7607524937395098 | `ea555f09478262f05d85700cbcc9efe8523e930058d2eda1013548f7d5595c17` | match | 7 | 2.9565494880000003 |

All four cells have `confirmed_status=ok`. The source SHA-256 equals that cell's `best.metal`, and also equals `candidate_sha256` in `confirmations/fp16_small_benchmark.json`. The subject is `identity.kind=match`, `differences=[]`, `provider=candidate`, `credits_variant=true`, `fallback_id=null`, `status=confirmed`. The winners are control rep1 `r3.p0`, treatment rep1 `r1.p0`, treatment rep2 `r1.p0`, and control rep2 `init`. Search-time `best_speedup` and the fresh confirmation's `confirmed_speedup` are not the same number. The pairing uses only the latter.

Each cell has 5 ledger requests. Scratch holds five session archives from init through `r4.p0`. The `rounds` field in `result.json` is 5 for both control cells and 4 for both treatment cells. That field is not the request count, and it is not the archive count.

## Seeds

`seed` and `run_seed` in both groups' `run_config.json`, and `run_seed` in `result.json`, are all 7. In the trace, every `eval_seed` whose `eval_seed_from=search` is the literal 7. The four subject `confirmation_seed` values are 4035910615072932, 8117866098860839, 4608897102258473, and 5487670343179405. These are derived seeds of the fresh confirmation. The return value of `eval_seed(run_seed, phase, label, source)` is also not this search literal. The confirmation seed is not used to impersonate `run_seed`.

## Overlay

Session bodies stay in each cell's `experience.md` inside `scratch/*.tar.gz`. All five archives of the control group (the side without the change) are 13415 bytes, mark 0 copies, SHA-256 `e972450e333550739378afe9362e17470bc9f59fba089a849835e28402a8fea2`, and contain no `experience_overlay.json`. All five archives of the treatment group are 25469 bytes, mark exactly 1 copy, SHA-256 `8e5adbecd3f764904ceab72c2e35fc7534d08931fde0a24210292cdf23513304`, and the in-package sidecar matches that run's `experience_overlay.json` and the top-level record in `run_config.json`.

The four cells share the same system prompt, 36031 bytes, SHA-256 `b8446c3bfcececdd708561bc8d3e34365044320c9c291efed3812b0da8965f35`, with no marker. `agent_guidance/experience.md` is identical to the global `targets/apple-m4-max/experience.md`, and also contains no marker. The frozen overlay file is still SHA-256 `8e3b9f975cb3988e03af09a12e131bfdb8a699631c8780d544d3836f4bdb97cc`. The search switches are `init_samples=1`, `task_ledger=false`, `plateau_after=0`, `sweep_tool=false` in all four cells. The committee is still first `deepseek-flash` and second `k3.1-pro`.

## Secondary metrics

| Group | lift_median | unchanged_fraction | spend_after_best_median | self_checks_median |
| --- | --- | --- | --- | --- |
| control | 0.03607214678631787 | 0.0 | 0.7204149125972352 | 2.0 |
| treatment | 0.1331584579867846 | 0.0 | 0.9120297976368839 | 2.5 |

The treatment group's higher `lift_median` only says that it rose more relative to its own init. Both pair confirmed differences are negative. The median difference is below δ. `verdict=no_gain`.

## Cost

Each cell's `spent_usd` in `result.json` equals `total_usd` in its own `ledger.json`. Adding the decimal text of the JSON numbers gives 14.0942603760000008. The difference from the bill figure 14.094260376 is less than 1e-12. The `0000005` and `0000003` in the text of the latter two cells are the raw literals of those two floats. `experiment_commitment` reads the official root and gets 14.094260376000001. The difference from the sum of these four cells is less than 1e-9.

The commitment of the interrupted root `runs/p2u-experience-overlay-paid-20261114-interrupted` is 0. `spent_usd` of `recovery-failed-1` is 0. Its ledger requests are empty, which is also 0. These two places are not counted again into 14.094260376. The recovery cost of treatment rep1, 0.21717865199999994, is the init line of that cell's ledger. It is already included in 3.665203884 and is not added again.

## Recovery chain

The parent orchestrator of treatment rep1 was interrupted by a tool during init. The original directory was moved in full to the interrupted root. `state.json` there is `spent_usd=0`, `evaluations=0`, `best_label=null`, `trace=[]`, with no `result.json`. The init directory has a self-check log and a candidate. The candidate SHA-256 is `1a3056224676f7fbc3208ba98349781bc0974d3465a68338d9bd0c3a18833cb4`. A self-check is not an official result.

`recover_init.py` calls `prepare_session` and `collect_session` on those same candidate bytes, with `new_model_call_for_init=false`. The rebuilt bill is cost `0.21717865199999994`, input 99045, output 96468, cache_read 11950592, cache_write 0. That call produced the official evaluation and the fresh confirmation, then stopped because the budget was exhausted. The stopped snapshot is `result.before_topup_1.json`: the search `best_speedup` of init is 1.4571061913744205, the fresh `confirmed_speedup` is 1.429754492820249, the source SHA is still `1a305622…`, and identity matches. This is an intermediate confirmation after recovery. It is not the final subject used by the pairing.

`resume --add-budget 2.782821348` then restored that cell from 0.21717865199999994 back to the original $3. The final subject is `r1.p0`, confirmed 1.7385653548302318, source `b9b34b66…`.

The first recovery script's `copytree` collided with an already existing `.selfcheck`. The scene is in `recovery-failed-1`. The transcript records `File exists`. The second committee was then rejected by "only the first init is accepted." That directory has `stop_reason=agent_failure`, `evaluations=0`, `confirmed_speedup=null`, spend 0. There was no GPU evaluation and no charge.

This recovery is a non-standard orphan-init replay. The pairing still holds: the candidate bytes are the same in the orphan, the failed attempt, and the official init submission; each treatment-group session archive has exactly one overlay, and the control group has zero; the recovery bill appears once, on the init line of treatment rep1; the pairing numbers are the fresh confirmation after resume; the unrecovered rep2 difference is also negative. `recovery.breaks_pairing=false`.

## Commitment cap

The originally approved commitment cap was $12, the per-cell soft budget was $3, δ = 0.01, `allowed_regression=0`, and the approver was kuafu. `plan.before-cap-increase.json` is still $12. The actual commitment of the first three cells was 11.137710888. Starting control rep2 at a full cell of $3 would have reached 14.137710888. `fits_cap(..., 12)` rejected it. That was the `over_cap` at the time.

The user approved raising the commitment cap only to $15, to finish the remaining control rep2. `approval-cap-increase.json` states `previous_cells_topped_up=false` and `no_additional_cells=true`. The current `plan.json` and `cap.json` are $15. `fits_cap(..., 15)` allows the last cell to start. The actual total bill is below $15. The first three cells did not receive extra budget because of this cap increase. The earlier add-budget on treatment rep1 only restored a cell whose budget had been truncated by recovery back to the original $3.

In-flight overspend on both treatment cells happened at `r4.p0`: rep1 went from 2.3429444839999998 to 3.665203884, and rep2 went from 2.092686724 to 4.5453007240000005. Both control cells stopped within $3. This is in-flight overspend that the original soft-budget rule already allowed. It remains in the files.

`plan.json` still says `executed=false`, `paid_search=未授权/未执行`, `delta=null`. The original `approval.json` still says `executed=false`, and it still keeps δ = 0.01 and $12. The execution record is the four `result.json` files with `confirmed_status=ok`. The summary uses δ = 0.01 from the approval form. It does not read the empty δ in the plan.

## Limits that still apply

- `publication_allowed=false`. The confirmed numbers are the primary metric of this pairing. They are not a published speed.
- This Plan 3 experiment has been executed and did not pass. Plan 4 has not started.
- The NPU is still simulation-only.
- The scope of the negative result is only this task, these two pairs, and this frozen protocol.
- The recovery path is not an ordinary orchestrator finish. The candidate, overlay, bill, and official evaluation can be traced, so this pair is kept. It still has to be read separately from the final subject.
- The prompt surface was not changed. `current_prompt_sha1` is still `e9d28ff61819a041610d763f5c1464ea860265be2d414f78c15a1f8aea1fdbcf`. The task pack is still 79 files, `b5b74185710e5c64cf55ed20cc472f3258e0fe2b1c631bb7f850eeb8dcbb069e`.

The recomputed full subject, file SHA-256 values, and recovery judgment are in `tests/support/golden/shared/acceptance-epochs/fixtures/p2u/conclusion.json`.
