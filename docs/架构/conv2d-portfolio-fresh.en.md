[English](conv2d-portfolio-fresh.en.md) | [简体中文](conv2d-portfolio-fresh.md)

# conv2d small+paper: portfolio-level fresh confirmation

> **Snapshot scope**: this is the P2-K measurement snapshot checked against the archive on 2026-11-26, not a new measurement taken that day. Historical numbers stay unchanged. For current status see [AGENTS.md](../../AGENTS.md).

## Read first: one tree is confirmed, not two stitched reports

| Term | Plain-language meaning | Role in this note |
| --- | --- | --- |
| portfolio | Dedicated variants, exact selection, and an independent fallback in one candidate tree | Confirms identity and execution paths for the whole tree on small/paper |
| fresh confirmation | Independently rebuild and remeasure with a fresh seed | Kept separate from search-side results; search best cannot replace it |
| `DispatchManifest` | A controlled selection list from shapes to variants or fallback | This note reaches only `validated`, not activation |
| benchmark / golden | Performance measurement versus correctness-only checking | Their fresh wall-clock meanings differ |
| `1.10` latency gate | A per-tier regression constraint against the baseline | Passing neither proves a stable win over the fastest baseline nor permits publication |

```mermaid
flowchart TD
  tree["the same small+paper candidate tree submitted by P2-J"] --> freeze["freeze coverage, source, and task-pack identity"]
  freeze --> subjects["four independent confirm_subject runs<br/>small/paper × benchmark/golden"]
  subjects --> manifest["rebuild the validated DispatchManifest"]
  manifest --> noactive["generation=0, with no active pointer"]
  manifest --> decision["small still does not stably beat the best baseline<br/>no production publication"]
```

P2-K confirms the **same** small+paper candidate tree that P2-J submitted, rather than stitching two independent single-kernel reports into a portfolio conclusion. The historical manifests of P2-I and P2-J remain byte-for-byte unchanged.

Frozen identity:

- portfolio freeze: `db264da7e7a4c389e120f740ea1e71806c7655e0d70c820453afe0d1cc2f2bb0`
- validation plan: `8ceace0e53013cdf7d2c06b32db1225e3f766dfa7a565cd9bea854d5d8ea6d64`
- validated DispatchManifest: `f31ebdc787783b0ff7d1cff138b22f52992b2ff53666acf1ac3d755169fd88a6`, generation=0, not activated.

`P2-K/record.py`, which has been removed from the working tree (restore with `git checkout 8b648df70cda1d46e725fc0c19f03f31103e2880 -- tests/support/golden/shared/shape-portfolio-阶段验收/P2-K`), rebuilds the freeze/validation from the same coverage, small/paper/fallback bytes, task-pack digest, and public master key. Each of the four subjects is built independently for real by `confirm_subject` on the search side and on the fresh side:

| Domain point | fresh seed | Result | Fresh wall clock |
| --- | ---: | --- | ---: |
| small / benchmark | 2213214225460092 | confirmed, identity match | 3.4935 µs |
| paper / benchmark | 3017626063546626 | confirmed, identity match | 611.2739 µs |
| small / golden | 2983258450447635 | confirmed, identity match | correctness-only |
| paper / golden | 8939627534293646 | confirmed, identity match | correctness-only |

The small benchmark is 5.7140× versus Torch-MPS and 0.9111× versus MLX; the paper benchmark is 1.2739× versus Torch-MPS and 1.5940× versus MLX. Both benchmark tiers meet the 1.10 latency gate. small still does not stably beat the best baseline, so this is not a best-baseline speedup claim or a production publication claim.

`validated-manifest.json` is rebuilt from the four subjects and the per-point `activation_expectation`. Coverage is complete and the status is `validated`. The real Metal replay node runs the four fresh subjects again and requires the rebuilt manifest to match the archive field by field; timings are not compared for microsecond equality. That manifest has no active pointer and no activation generation 1.

The packed-half exponent-bit check was the last small micro-optimization experiment. Across three alternating fresh-seed A/B runs, the new version's median is 3.3685 µs and the old version's is 3.4220 µs; the new version's median versus MLX is only 0.9483×, and it does not beat 1.0× on every round. That variant was therefore not adopted, and P2-J's small source keeps its original SHA-256. The original three-round report and `adopt_candidate=false` are kept in `packed-half-probe.json`. The first single-shot 1.013× was not treated as a stable conclusion.
