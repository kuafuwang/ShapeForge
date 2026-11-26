[English](p2w-compact-overlay-partial-2026-11-15.en.md) | [简体中文](p2w-compact-overlay-partial-2026-11-15.md)

# Partial evidence from the P2-W compact-overlay live run

This record registers a real execution that already exists on disk but had not previously entered the experiment index. **This pass did not start a new search, GPU job, or paid call.** The P2-V document describes the stage that was render-only at the time; those bytes stay as they were. What is recorded here is the separately approved P2-W that followed. `executed=false` in the frozen plan cannot be treated as the current execution state, and it cannot be rewritten as a completed experiment.

## Frozen configuration

- Task: `gemm_silu` / fp16 / small / `apple-m4-max`; both `run_seed` and the search-evaluation literal are 7.
- Committees: first = DeepSeek `deepseek-flash`, second = `kimi-code/k3.1-pro`, effort=high.
- Two AB/BA pairs (terms: AB means, within a pair, control runs before treatment, and BA means the reverse; the four cells together are ABBA order). Control has no overlay. Treatment uses the compact overlay, SHA-256 `fd72abf078d9d5a7cd2118ee5263a3c83e5695c044c0bc0cc6ca86758a0aa3d1`.
- The two groups (control group (the side without the change) and treatment group (the side with the change under test)) share the remaining switches: `init_samples=1`, `plateau_after=0`, `sweep_tool=false`, `task_ledger=false`.
- Soft budget $3 per cell. The committed cap for whether later cells start is $12. A soft budget is not a hard bill cap.
- P2-W has its own approval record, `shapeforge.p2w-compact-search-approval.1`. It does not reuse the P2-U approval. `publication_allowed=false`.
- Original plan: `runs/p2w-compact-overlay-paid-20261115/plan.json`, parent HEAD `d3388497aabaf2a687f3f1d65801c87edd9fdd9c`.

## Actual results on disk

| cell | candidate / confirmation SHA | actual cost | search best | fresh confirmation |
| --- | --- | ---: | ---: | --- |
| control rep1 | `1e5c530a172a7b05f07db14194f91d0574d14b7ddf08652e6318370767c058dd` | $2.874923508 | 1.75681080343184 | ok / 1.6097813118723656 |
| treatment rep1 | no bound confirmation was formed | $3.2983582480000004 | 1.6748727233980327 | **timing_uncertain**, value unavailable |
| treatment rep2 | `1bcd12044baa7f47aec2947b3c9008c28997f7174a21b579cf05d66a874a118c` | $2.986434316 | 1.8454684805290096 | ok / 1.899193482812056 |
| control rep2 | missing | did not occur / unavailable | unavailable | unavailable |

The three cells that have ledger costs sum to **$9.159716072**. The original runs are under `runs/p2w-compact-overlay-paid-20261115/`. The numbers above are copied into this document and do not depend only on the gitignored run directory.

## Conclusion and stop boundary

- Only one and a half pairs of cells exist. Control rep2 is missing, and treatment rep1 is `timing_uncertain`, so **there is no complete pairing, no lift is computed, and no effect verdict is given**.
- The status is fixed as `partial / inconclusive`, with `adopt_compact_overlay=false` and `publication_allowed=false`. Treatment rep2's single-cell confirmed value cannot be paired directly with control rep1, and search best cannot stand in for fresh confirmation.
- This pass only registers the evidence. It does not resume the run, fill in a confirmation, or add paid work. Completing the experiment later requires a new approval of the remaining cells, the budget, and the stop rules.
