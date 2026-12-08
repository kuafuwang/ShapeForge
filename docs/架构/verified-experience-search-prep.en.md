[English](verified-experience-search-prep.en.md) | [简体中文](verified-experience-search-prep.md)

# Verified experience and paired-search preparation

P2-S does only the preparation for Plan 3A (term: this means the preparation stage of the paid paired-search plan, Plan 3; `docs/可信harness/plan-03-信任与权限治理.md` is a different plan about trust and permissions, and is unrelated to this stage): it collects the experience checked in P2-I through P2-R into reviewable search input, and leaves a dry-run of a small paired experiment. It did not start `taic run`, `taic resume`, or `taic track-explore --config`. A live search was not authorized and was not executed. Plan 3 is not complete. `publication_allowed=false`. A real NPU is still forbidden.

`docs/架构/shape-portfolio实施计划.md` is pinned by the P2-I manifest. This stage does not change that file; the status is written in `AGENTS.md` and in this document. This is the P2-S phase snapshot, checked against the archive on 2026-11-26; current status follows [AGENTS.md](../../AGENTS.md).

## Read first: where a lesson comes from and how it leaves

An **experience overlay** is frozen prompt text appended to the treatment group. It may cite real measurements, but it is only model input. **It is not hardware evidence and cannot replace correctness checks, fresh confirmation, or the publication gate.**

| Stage | Who does what | Actual status in this phase |
| --- | --- | --- |
| Source | Extract an observation from a complete fresh subject or a probe report explicitly marked as a non-candidate | Source, applicable shapes, counterexamples, and boundaries must be traceable |
| Curation and review | A person prepares reviewable text; the filter admits only `Confidence: verified` sections to the prompt | P2-S freezes the overlay; `reported`, `stale`, `retired`, and unmarked sections are filtered out |
| Injection | `prepare_session` renders exactly one copy for the treatment group; control and default search receive none | P2-S only prepares it; wiring is in [experience-overlay-injection.en.md](experience-overlay-injection.en.md) |
| Effect experiment | A named approver authorizes GPU, spend, and δ; acceptance recomputes paired metrics from run files | This page has only a dry-run and cannot start the run itself |
| Adopt or reject | Freeze the primary metric in advance; a secondary metric cannot reverse `no_gain` | Rejection keeps `adopt_overlay=false` and does not write global experience |
| Expiry and retirement | A prompt or protocol change makes an old grant stale; an obsolete lesson is marked `stale` / `retired` | Frozen history stays unchanged; stop new bindings, exclude it from new sessions through the filter, and keep old runs as evidence |

```mermaid
flowchart TD
  source["source: fresh subject or an explicit non-candidate probe"] --> review["human curation and review<br/>source, scope, counterexample, boundary"]
  review --> freeze["freeze overlay bytes and digest"]
  freeze --> render["render-only / binding and filter checks"]
  render --> approval{"named approval for GPU, spend, and δ?"}
  approval -->|no| dry["dry-run only<br/>no model call or GPU"]
  approval -->|yes| pair["controlled paired search<br/>control and treatment differ only by overlay"]
  pair --> metric["recompute the preregistered primary metric"]
  metric -->|no gain| reject["do not adopt<br/>keep the negative result out of global experience"]
  metric -->|gain| later["adoption still needs a separate phase<br/>never automatic publication"]
  review -->|obsolete| retire["mark stale / retired<br/>filter it out and stop new bindings"]
  freeze -->|historical evidence| archive["keep old runs and frozen bytes<br/>do not rewrite them into a new conclusion"]
```

The adoption branch is a lifecycle boundary, not a claim that P2-S implemented default installation or publication. Writing into `targets/apple-m4-max/experience.md` changes `current_prompt_sha1()` and requires a separate prompt epoch; old authorization cannot carry over automatically.

## Why the live prompt is not changed

`targets/apple-m4-max/experience.md` is inside `current_prompt_sha1()`. After P2-M connected it to the prompt surface, the current value at the time was `e9d28ff61819a041610d763f5c1464ea860265be2d414f78c15a1f8aea1fdbcf`. Acceptance of P2-N through P2-R all required the live fingerprint to equal this value.

If new experience were written into this file, the control group (the side without the change) and the existing anchors would move together, and the pair would no longer be "only this one piece of experience differs." So P2-S does not create a prompt epoch that rewrites the fingerprint. The record is:

| Item | Value |
| --- | --- |
| previous_prompt_sha1 | `e9d28ff61819a041610d763f5c1464ea860265be2d414f78c15a1f8aea1fdbcf` |
| current_prompt_sha1 | the same, `prompt_changed=false` |
| experience.md | `3bc1760a4373329dc633a5193286ca41dbee82f8930ecccab959017675b81dba`, unchanged |
| Filtered control experience | 13415 bytes, `e972450e333550739378afe9362e17470bc9f59fba089a849835e28402a8fea2` |
| Filtered treatment experience | 25469 bytes, `8e5adbecd3f764904ceab72c2e35fc7534d08931fde0a24210292cdf23513304` |

The treatment text is the counterfactual of "the existing filtered result + the frozen overlay", and exists only in `P2-S/evidence/experience-overlay.md`. The live `system_prompt_v2` is byte-identical between the two groups and does not contain the overlay marker. The `gemm` fp16 small render archived by P2-M (msl-single 35927 bytes, msl-bundle 41218 bytes) still matches after re-rendering. The render of the experiment task `gemm_silu` fp16 small is a different task text (36031 / 41322 bytes); the two groups are the same, and its length cannot be compared with the P2-M gemm golden.

`tests/shared/test_scratch_prompt.py` checks that the live `current_prompt_sha1()` equals `prompt_sha1` in `tests/support/live_anchors.json`, which is not the `e9d28ff61819a041610d763f5c1464ea860265be2d414f78c15a1f8aea1fdbcf` recorded by the P2-M epoch. The historical manifests from P2-M through P2-R were not changed in this stage.

## Six teachable lessons

Every teachable lesson must be able to return to a complete fresh subject, or to a report explicitly marked as not a candidate. The scalar trio, and numbers in the overlay marked as a probe lower bound or a paired probe, are kept as counterexample context, but they are not an independent teachable lesson and they are not a confirmed speedup. The decision measurement of `kda tail`, the N=1 self-check of `kda single`, and the P2-R harness fix are written in the overlay as boundaries: the numbers are not adopted and are not independent experience. Occupied-retry wall time and the search-best multiple do not enter the overlay.

1. **conv2d paper, global U.** Two fresh subjects in `P2-I/evidence/conv2d-mma-f4-confirmation.json`: global U 617.29 µs, recomputed per threadgroup 1474.42 µs, exact ratio 2.388525, recorded to four digits as 2.3885×. confirmed, identity match, and the confirmation seed is not search seed 7. This is reuse of the same F(4×4) simdgroup MMA, not a published speedup. The earlier scalar trio (17622.82 / 19480.31 / 17473.25 µs) is also fresh, and is written in the overlay to show that it cannot be taken as "scratch is always faster."
2. **conv2d small stays single-stage.** The fresh result in `P2-J/evidence/small-confirmation.json` is 3.2373 µs, 0.9858 relative to the fastest baseline. The two-stage no-fill lower bound in `launch-floor.json` is 6.1287 µs, `not_a_candidate=true`, and it is a probe. The P2-N weight-cache candidate is 4.0056 µs, 23.7% slower than this fresh result, and the decision is to stop.
3. **gemm_silu keeps SiLU in the fragment.** Fresh results come from `P2-O/evidence/reg-small-confirmation.json` (1.8252 µs, 1.6721× relative to the fastest baseline) and `reg-paper-confirmation.json` (1160.87 µs, 1.0071×). paper must not be written as a stable production speedup. The GLOBAL candidate was not implemented. The small two-stage lower bound of 8.7713 µs (about 4.8056× REG) is a probe; paper being 4.4% high is the stage-2 traffic lower bound, not the fresh time of a GLOBAL kernel. Occupied retry does not enter the overlay.
4. **bitdelta unpacks inside the tile.** Fresh results come from `P2-P/evidence/reg-small-confirmation.json` (2.1044 µs) and `reg-paper-confirmation.json` (1219.06 µs). The same-round paired median ratio of 1.0259 on paper can be kept. The two cheapest shapes on small flipped between archive, replay, and review rerun, so they can teach only about one order of magnitude, not an exact multiple or an ordering. This is a paired probe. On paper, REG is about 4.6% above the hardware lower bound; that is not an upper bound of another algorithm. The search-best multiple does not enter the overlay.
5. **GEMM Split-K is not done.** The small two-stage lower bound in `P2-L/evidence/launch-floor.json` is 7.0390 µs, about 3.7514× the archived anchor, `not_a_candidate=true`. paper already has 1024 output threadgroups. 10.98% is not a byte-traffic ratio; it is the peak-bandwidth time equivalent of `split2_partial_write_read_us_at_peak` / `existing_candidate_us`. The existing candidate microseconds are the archived anchor, not a new fresh subject from this stage. No new source was added.
6. **SEQ does not split the chain for concurrency.** Controlled variables are separated by path.
   - All six KDA fresh subjects have `device/host_piece_handoff.metal` equal to `124c7485cbf2feb073e6a245042e09e7f7b9400ee1fd1b17c7543ced5e347b54`.
   - The chain split is in Host Program `host/tiling.c`: three pieces is `369e3b44c4fde94a3c3110b40d78df1f4e2d5722ac15dad22940d29d44bf1d17`, and the two single-piece groups are `e66406d7ef14ac14c98e41af5c7c124af755558c0233f4ef927d03ee8db7f8a9`.
   - The stage count is in `host/execution_geometry.json`: three stages is `686ce257cdab5e13f217cec008beb143a11fc6f3cf4a68974660979547be5cf4`, and a single stage is `0b8cfe071fb7ea77c7e15ef0941018c6be016d295b9feb520fa56fd83ff0ca96`.
   - The two varlen fresh subjects have no Host Program. `device/candidate.metal` is pieces_three `0d214416afa02296691b66083898c1e158b17c4d3b818c8104151006e59631e5` and pieces_one `aaa42e0ae1ddfb3a6563c3b3cbcbe783ee7d4f92dbba934a3fc4da3670036f58`.
   - The only text difference in `varlen_source` is inside `kernel void varlen_plan`, replacing `uint pieces = min(MAX_SPLIT, len);` with `uint pieces = 1u;`.
   - P2-Q contract §3.1 also writes varlen into the sentence that device source is byte-identical; that file is pinned by the P2-Q manifest and is not changed here. The sentence holds for KDA and does not hold for varlen.
   - All eight fresh subjects were read through confirmation. kda small and paper each have groups A, B, and C, and the three confirmation seeds differ. A−C changes both the piece count and the stage count; it is total overhead across confirmations, and cannot be interpreted as an isolated handoff cost, nor as a paired run of the same input.
   - Fresh A/B/C on small are 246.64 / 224.81 / 205.51 µs, A−C is 20.0%; paper is 188422.04 / 187407.45 / 187275.13 µs, A−C is 0.6%. This 0.6% cannot be extrapolated into "SEQ is cheap."
   - varlen mixed covers only L1; the two groups are 54.9266 µs versus 33.9083 µs (62.0%), the stage count is the same, the device bytes differ, and L2 capacity is not included.
   - The decision measurement is a different sample: small 23.0% (handoff field 26.0449 µs, stage floor 20.2645 µs), paper 0.5%, varlen 56.4%.
   - `kda tail` is in decision.sizes; the numbers are not adopted and are not independent experience. `kda single` is not in decision.sizes; it appears only in the N=1 self-check of state_algebra and the measurement file (A−B about 0.8%), and those numbers are likewise not adopted.
   - The scope is Apple M4 Max, fp16. The P2-R harness fix is written in the overlay as a boundary, `evaluation_device_verdict=false`, and is not independent experience. `handoff_states` remains in the OpSpec workspace.

Every section in the overlay writes `publication_allowed=false`.

## Pairing plan

This is not the four-switch table in `docs/实验批准单-搜索产出.md`. The δ on that table is still blank, and the nominal $36 conv2d + flash_attention plan was not approved. The only variable in P2-S is the experience overlay.

| Item | Control | Treatment |
| --- | --- | --- |
| Task / dtype / size | gemm_silu / fp16 / small | the same |
| Search seed | 7 | the same |
| Committees | first in taic.toml (deepseek / deepseek-flash) and second (kimi-code / k3.1-pro) | the same |
| init_samples / task_ledger / plateau_after / sweep_tool | 1 / off / 0 / off | the same |
| Experience text | the live filtered experience.md | the same filtered result plus the frozen overlay |

This task was chosen because the REG fresh result is already faster than the fastest registered baseline (1.6721×), a single evaluation is only a few microseconds, and the current prompt already teaches ScratchSpec syntax but does not have the sentence "do not write an elementwise epilogue into global scratch." The positive example of conv2d paper is real, but one confirmation takes hundreds of microseconds to tens of milliseconds. The fresh result of conv2d small is not faster than the baseline. The single-stage fresh result of kda paper is about 187 ms. The baseline gap of bitdelta small is larger, but a short search is less likely to reach in-tile unpacking on its own.

The plan was generated by this command, without `--execute`:

```bash
uv run python -m experiments.search_yield_ab --dry-run \
  --factor experience-overlay \
  --overlay tests/support/golden/shared/acceptance-epochs/fixtures/p2s/evidence/experience-overlay.md \
  --tasks gemm_silu --dtype fp16 --size small \
  --pairs 2 --budget-usd 3 --max-total-usd 12 \
  --out runs/p2s-experience-overlay-dry-run
```

The archived plan is in `P2-S/evidence/dry-run-plan.json`. 2 pairs, AB then BA, 4 cells. Soft budget $3 per cell. `max_total_usd` and `hard_cap_usd` are both $12; this is the commitment ceiling for whether later cells start. Requests already sent can exceed the per-call soft budget, and the actual bill can also exceed $12. This is not a ceiling the bill can never cross. Tolerable overspend is still not approved. The nominal total is still $12.

Primary metric: the median of `treatment.confirmed_speedup - control.confirmed_speedup` on complete pairs. `best_speedup` cannot fill a gap. Secondary metrics follow `lift_median`, `unchanged_fraction`, `spend_after_best_median`, and `self_checks_median` from `experiments/search_yield.py`. A quantity written in advance but not measured by the dry-run is "the fraction of evaluated candidates that declared scratch."

Stop conditions: if δ is blank, or complete pairs are fewer than 2, the conclusion is inconclusive. The aggregator's default `allowed_regression=0.0` is not owner approval; `allowed_regression_approved` stays null. In `P2-S/evidence/approval.json` the approver, δ, experiment ID, GPU window, and execution record are all null. `paid_search` is "unauthorized / not executed."

This stage did not add an injection path that bypasses the fingerprint. The current `experiments.search_yield_ab --execute --factor experience-overlay` no longer returns 2 for that reason once all four human gates are present: the treatment group (the side with the change under test) receives the frozen overlay, and the control group is not injected.

## What still cannot be done

- This dry-run cannot be described as a search that has already been spent, and the cost of the review itself cannot be counted into the experiment.
- The δ of the four-switch approval form cannot be filled in, and that $36 table cannot replace this protocol.
- This file cannot be written directly into `experience.md` and then started. The verified sections of the overlay already carry `本机实测:`, boundaries, and `docs/` sources, and the counterfactual merge can pass the existing verified-entry contract. Loading it into the live prompt would still move `current_prompt_sha1`; the control group must continue to see the current filtered experience. Session injection does not change this live prompt; the current `--execute` no longer refuses for lack of installation once the four gates are complete.
- Trust is not re-signed, the six RPCs / HMAC / BlobChannel are not changed, and the correctness, safety, or 1.10 performance gates are not relaxed.
