[English](Kernel-测量与证据入门.en.md) | [简体中文](Kernel-测量与证据入门.md)

# Kernel measurement and evidence primer

This article is for someone reading a ShapeForge scorecard for the first time. It answers a common question: is a number "what this self-check saw," "what search currently adopts," or "a confirmation conclusion that can be said externally."

Remember one sentence first: **measurement, search selection, confirmation, and publication are four different things.** A number from an earlier gate does not automatically upgrade into evidence for a later gate.

### Reading vocabulary

The object being read is normally a schema-4 EvalReport, often saved as `report.json`, or a search/confirmation document derived from it. It records one evaluation; it is not a publication certificate.

| Term | Plain meaning |
| --- | --- |
| `status` / `stage` | The verdict for this mode and the last stage reached. Read these before any speed field |
| SHA | The content identity of exact candidate bytes. It tells you what was measured, not whether the measurement is publishable |
| `reps` | Repeated timing rounds in the stated protocol, not the number of independent machines or fresh inputs |
| `cv` | Coefficient of variation, a spread measure for repeated timings; lower does not repair incorrect output |
| `cache_hit` | A previously recorded result was reused. It is not a fresh execution |
| Quiet timing | A measurement window whose noise and environment checks are good enough for the stated decision; it is not merely a small-looking median |
| Ablation | Change or remove one mechanism while holding the rest fixed, then compare in the same window |
| Roofline | A model based on declared work and measured device limits; it is not proof that a candidate is optimal |
| Shard | One portfolio slice judged independently. An average cannot hide its local regression |
| `publication_allowed` | The external publication boundary. `false` means a search or confirmation number still must not be presented as published |

## What each of the four numbers can say

| Number | Where it comes from | How it may be used | What it cannot say |
| --- | --- | --- | --- |
| quick result | One evaluation through compile, ABI, safety, and correctness, stopping before benchmark timing | Decide whether this version is worth continuing | It cannot be treated as performance |
| timed self-check | Correctness and timing inside this session's window | Decide how to change the next version | It cannot be said to have been published |
| ab comparison | Two or more candidates timed by interleaving inside the same GPU window | Do an ablation or pick the next version | It cannot be treated as publication evidence |
| fresh confirmation | A recheck on the search seed, then a remeasurement on a fresh seed | Necessary evidence for entering a confirmation conclusion | It still does not mean unconditional production authorization |

Search-period `best_speedup` is the best observation picked from many noisy measurements. It is naturally optimistic. It can help the next round of kernel writing. It cannot be treated as an external speedup.

## The order in which to read a report

Do not look for the largest speedup first. Read in this order:

1. **Identity**: whether the candidate SHA, task, dtype, size, target, backend, and protocol agree.
2. **Correctness**: whether every case, the final `read_write` state, and the workspace passed.
3. **Timing boundary**: reps, cv, whether the cache hit, and whether timing is uncertain.
4. **Baseline**: which registered baseline it is compared with. A strong baseline and a weak baseline cannot be written as the same comparison.
5. **Coverage**: whether this is small, paper, some variant, or the whole declared domain.
6. **Conclusion grade**: a search observation, a same-window comparison, a fresh confirmation, or no publishable conclusion.

```mermaid
flowchart TD
  A["One measurement"] --> B{"Do the candidate and report identities match?"}
  B -->|no| C["Do not quote it"]
  B -->|yes| D{"Same window or otherwise directly comparable?"}
  D -->|no| E["Use only as a clue for the next experiment"]
  D -->|yes| F{"Quiet timing, no cache reuse, sufficient coverage?"}
  F -->|no| G["Mark uncertain or unknown"]
  F -->|yes| H{"Does fresh confirmation bind the same candidate?"}
  H -->|no| I["Keep as a search or ablation observation"]
  H -->|yes| J["Candidate for a confirmation conclusion; still check the publication predicate"]
```

## Correctness before timing

Correctness is not "the output is roughly the same." This repository judges by the task's `tolerances + scaled_error`, and it also checks the final `read_write` state and the declared workspace clearing rules. None of the following can be offset by a performance number:

- writing one fewer output or final state;
- an out-of-bounds write into a guard band;
- modifying a read-only input;
- using old scratch as if it were this round's new result;
- counting a fallback's result and time as the variant's when the candidate did not cover the case;
- passing only on the search seed.

So when reading performance, first confirm that correctness is `ok`, then read the time.

## Why the same window matters

The same kernel can differ by a few percent across two independent runs. Other programs on the machine, cache state, and the input data all change the time. Therefore, when comparing two versions:

1. use two complete candidates whose SHAs are clearly different;
2. launch them alternately in the same process and the same GPU window;
3. read the median and the per-round paired ratio, which is separate from dividing two independent medians;
4. add a same-byte control (terminology: start the same candidate once more) to estimate the smallest difference this window can resolve;
5. if the A/B difference is smaller than what this window can resolve, mark it "not enough to decide." Do not force a claim that A is faster.

`tcenv ab` is read-only **with respect to candidate bytes, the self-check ledger, and promotion state**: it still launches work on the real Metal GPU. It does not write the self-check ledger, does not spend the timed quota, and does not produce a `promotable` result. GPU authorization is still required.

## A roofline is not a slogan about "how many times short of peak"

A roofline first uses the task's `work_accounting` to ask how many FLOPs and bytes the **declared reference algorithm** assigns to this work. Those are model assumptions, not an algorithm-independent mathematical minimum over every possible implementation.

- When it is compute-bound, look at how close it is to the measured matrix or FMA peak;
- when it is memory-bound, look at how close it is to the measured bandwidth;
- there is only a model lower bound, and there is no true optimum. `roofline.bound_kind=reference_algorithm` is not a hardware promise.

A candidate at 80% of peak is not necessarily good: it may be numerically wrong, cover a narrow domain, have fallback doing most of the work, or be compared with a weak baseline. A candidate far from peak is not necessarily bad: the current shape may be too small, and launch and synchronization overhead may already dominate.

## Do not mix search, confirmation, and publication

### What you can say at most right now

Write the conclusion according to the furthest stage the evidence has actually reached, not according to the size of the number:

| Stage | What you can say at most now | What remains unsaid / the next step |
| --- | --- | --- |
| Build evidence | `build` / `BuildProvenance` fixes the candidate bytes, artifacts, and toolchain identity | **Build evidence is not evaluation evidence**. Actual execution is still required before claiming correctness or speed |
| `quick` self-check | Compile, ABI, safety, and differential checks required by this mode passed; there was no timing | There is no performance number. It only decides whether the version is worth continuing |
| `timed` self-check | Correctness and timing observations for this SHA in this window | They guide only the next version. They are not search best, fresh confirmation, or publication |
| Best ratio during search (search best) | After a full outer reevaluation passes the internal promotion check, `best_speedup` may select the seed the next round continues from | It has selection bias and is not a confirmed or published value. Search/exploration records without publication rights keep `publication_allowed=false` |
| Confirmation, first stage | The current winner was rebuilt, executed, and rechecked on the search seed 7, repeated 3 times | Passing only admits it to the new-seed second stage. The first stage is not complete confirmation |
| `confirm_subject`, fresh stage | Remeasure with a fresh seed different from 7 and `reps=15`. Only when both reports, expected, identity, and quiet timing pass does the sidecar become `status=confirmed`; the confirmed value comes only from the fresh report | **Fresh confirmation is not automatically publication**. `best_speedup` cannot substitute |
| Unique publication predicate | Only after `conclusion_of_run → conclusion_verdict` (`_v2_conclusion_verdict` for v2) fully passes may a published speedup recomputed from the fresh report be formed | Any sidecar, source/Track, recomputation, or result-value reconciliation failure refuses publication. This does not claim that any existing run is published |
| Stopped / not publishable | State only the stop, failure, unknown, or non-publication outcome and its reason | With no baseline, no winner, unavailable evaluation, an ultimately rejected confirmation, or a failed predicate, the published value is empty and the external position remains `publication_allowed=false`. Never fall back to `best_speedup` |
| Separate shape-portfolio decisions | Each shard independently satisfies `latency_ratio <= 1.10`; only then describe `specialized_hit_speedup` and `effective_end_to_end_speedup`, which includes real fallback work, within their respective scopes | Fallback earns no variant credit, and an aggregate cannot hide a local regression. `PerformanceReport.publishable` is not external publication permission |

Current v2 confirmation targets only the winning candidate: first a recheck on the search seed with `reps=3`, then a remeasurement on a fresh seed with `reps=15`. The old `confirm_batches` and `confirm_top` are legacy fields. Do not read them as a v1 challenger pool. The lifecycle flowchart is in [Evaluation architecture](../架构/评测.en.md); its publishable branch does not mean a publishable result currently exists.

## These six phrasings need to change

| Wrong phrasing | Why it is wrong | Correct writing |
| --- | --- | --- |
| Search saw 1.57×, so confirmation is 1.57× | The search best has selection bias | Write the search best. List the confirmation value separately |
| A is faster in `ab`, so publish A | `ab` is a read-only ablation | Write the same-window median, the control, and the boundary where it does not apply |
| This kernel is fast | There is no identity, shape, baseline, or timing window | Write the task, dtype, size, SHA, baseline, median, and cv |
| A cached report equals a remeasurement | A cache hit is not a new execution | Write `cache_hit`. Rerun when fresh is required |
| A simulated NPU is the same as the real device | Simulation cannot prove real-device correctness or performance | Write `simulated=true` |
| A geometric-mean `latency_ratio` of 1.05 means the whole domain passed | An average can hide one shard above the frozen 1.10 limit | Check every shard's `latency_ratio <= 1.10` independently, then describe the aggregate |

## Ten questions before reading a conclusion

1. Is the candidate source SHA written down?
2. Are the task, dtype, size, target, and backend written down?
3. Which registered baseline is the comparison?
4. Does correctness cover the cases the task declares?
5. Is the final `read_write` state also correct?
6. Does the time come from wall clock, a GPU timestamp, or a fused command buffer?
7. Are reps, cv, and whether the cache hit written down?
8. Is this search-period, ab, or fresh confirmation?
9. Did a fallback or an out-of-domain instance get mixed into the variant score?
10. Is publication currently allowed?

If one of these cannot be answered, downgrade the conclusion. Do not fill in a story.

## The minimum format of one recheckable piece of evidence

```text
Claim: <one sentence only>
Candidate: <task/dtype/size/track/SHA>
Baseline/control: <comparison target and SHA>
Measurement: <command, reps, window, cache_hit, timing_uncertain>
Result: <median, cv, per-round ratios, or identity state>
Counterexample: <failing case, error, or unknown>
Boundary: <shapes, targets, tasks, and backends to which this does not generalize>
```

If one item is missing, mark unknown. `unknown` is not a failure. Forging a complete evidence chain is the failure.

## Read next

- Have not written a first candidate yet: [Kernel 生成新手第一课](Kernel-生成新手第一课.md).
- First time collaborating in the repository: [Agent 新手第一课](Agent-新手第一课.md).
- The full rules for search selection, confirmation, and publication: [架构/搜索.md](../架构/搜索.md).
- Correctness, the timing boundary, and report fields: [架构/评测.md](../架构/评测.md).
- Results, the index, and publication reason codes: [架构/数据层.md](../架构/数据层.md).
