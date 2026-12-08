[English](conv2d-small-mma-headroom.en.md) | [简体中文](conv2d-small-mma-headroom.md)

# conv2d small: single-stage F(4×4) MMA and the headroom decision

> **Snapshot scope**: this is the P2-J measurement snapshot checked against the archive on 2026-11-26, not a new measurement taken that day. Historical numbers stay unchanged. For current status see [AGENTS.md](../../AGENTS.md).

## Read first: why a single stage was chosen

| Term | Plain-language meaning | Role in this note |
| --- | --- | --- |
| `F(4×4)` | One Winograd convolution-transform configuration | A candidate algorithm that reduces multiplies on a small group of outputs |
| MMA | A matrix multiply-accumulate instruction, here `simdgroup_float8x8` | Uses the matrix unit instead of per-thread scalar computation |
| headroom | Room still available under the baseline and launch-floor constraints | Chooses the single-stage route first; not a guaranteed speedup |
| launch floor | The time lower bound from launching one or two stages | The two-stage floor already crosses the 1.10 latency gate |
| fresh | An independent remeasurement with a fresh seed | Reported separately from the search-side 3.4349 µs |
| `1.10` latency gate | The regression constraint `candidate / baseline <= 1.10` | Passing neither beats the best baseline nor permits publication |

```mermaid
flowchart TD
  base["small fastest baseline: MLX 3.1786 µs"] --> gate["1.10 gate at about 3.4964 µs"]
  gate --> floor["measure the launch floor first"]
  floor --> two["two stages without fill: 6.1287 µs<br/>stop the global-U route"]
  floor --> one["one stage without fill: 1.6904 µs<br/>continue implementation and tuning"]
  one --> fresh["final fresh: 3.2373 µs<br/>identity match"]
  fresh --> limit["passes the 1.10 gate but does not beat the best baseline<br/>no production publication"]
```

This note records the small-only variant from P2-J. The P2-I candidate tree, documents, and 71-file manifest stay unchanged. The new candidate tree is `tests/support/golden/metal/conv2d_small_mma/`. It contains MMA variants with exact guards for small and paper, plus an independent general fallback.

## Measure the launch floor before writing a large kernel

The fastest registered baseline for small is MLX, archived by P2-I at 3.1786 µs. The 1.10 latency gate requires the candidate to stay at or below about 3.4964 µs. The incomplete probe kernel in `/tmp` measures only the launch floor. It has no correctness or performance-publication meaning. The raw JSON is archived in P2-J `evidence/launch-floor.json`:

| Path | Wall-clock median | Conclusion |
| --- | ---: | --- |
| Single stage, no fill | 1.6904 µs | Limited room to optimize |
| Two stages, no fill | 6.1287 µs | Already past the 1.10 gate; a global-U two-stage route is not worth the investment |

The two-stage number does not even include zero-fill, so it is an optimistic floor, not a deliverable candidate. small must stay single-stage and recompute U inside each threadgroup. It cannot copy the paper producer/consumer global-U structure.

## Correct implementation and the tuning trail

The first correct direct convolution with `simdgroup_float8x8` was 15.3339 µs. All six cases passed. Relative to Torch-MPS it was 1.3051×, but relative to MLX it was only 0.2071×. The structure of the historical F(4×4) generator was then parameterized into a C32/OC64 single-stage Winograd, keeping the full 6×6 input checks and every weight check. The IEEE path is an ordered fp32 direct convolution. Intermediate results all keep a formal report:

| Version | Wall clock | Notes |
| --- | ---: | --- |
| Initial single-stage recompute-U | 4.2248 µs | Six cases passed; already ahead of Torch-MPS, but not past the MLX gate |
| Merged input checks; each U checked once | 3.9662 µs | Check coverage is not reduced |
| `UGRP=4` | 3.5937 µs | Better K-block scheduling |
| `LDV=32` | 3.5236 µs | Smaller V-row stride |
| `FUSE=1, MF=0` | **3.2373 µs fresh** | Final candidate, identity `match` |

Variants such as T/OCG, TS, CGRAN8, and NOC2 were slower. No incorrect or unsafe implementation was chosen in order to turn the result green. The final configuration is NFA=2, TS=1, OS=8, NOC=1, CGRAN=4, UGRP=4, LDV=32, FUSE=1, MF=0, a single stage, grid `(4,1,1)`, threads `(256,1,1)`. The candidate SHA-256 is `50ac29d1bc5c0ebcb983f16d5faedeaa0869324b10a979613900b29a640486f2`.

## Fresh and portfolio evidence

`evidence/small-confirmation.json` is a complete `confirm_candidate` subject: 3.4349 µs on the search side, **3.2373 µs** on the fresh side, fresh seed `1431016671809190`, different from search seed 7, identity `match`, and `confirmed` on the first confirmation. Fresh versus Torch-MPS is **5.8795×**. Fresh versus MLX is **0.9858×**, still about 1.4% slower than the best baseline, but the latency ratio is 1.0144 and it meets the 1.10 gate.

The two real portfolio runs from P2-J, search seed, reps 15, are `small-run.json` and `paper-run.json`: the small candidate is 3.3004 µs and the paper candidate is 608.736 µs. Both tiers have `provider=candidate` and `outcome=resolved`. small no longer takes the fallback. `full-eval.json` is derived only from these two runs. It does not stand in for a second fresh measurement. The old paper fresh numbers, 617.29 µs / 1.2461×, are left as they were.

The independent general fallback remains registered and stays in the candidate tree. P2-I already verified its small and paper correctness. New CPU tests cover exact dispatch, guard cross-equality, weak-guard overlap, a one-byte identity change, and archive replay. Real Metal tests cover both tiers and six cases, the partial tail, out1/out2/out3, and the stable identity plus the 1.10 gate of the two full evals.

This phase has `publication_allowed=false`: small is not yet faster than 1× against the best baseline, and the conclusion covers only the registered small/paper fp16 points. It is not a full-shape or production speedup publication.
