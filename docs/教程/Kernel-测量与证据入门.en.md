[English](Kernel-测量与证据入门.en.md) | [简体中文](Kernel-测量与证据入门.md)

# Kernel measurement and evidence primer

This article is for someone reading a ShapeForge scorecard for the first time. It answers a common question: is a number "what this self-check saw," "what search currently adopts," or "a confirmation conclusion that can be said externally."

Remember one sentence first: **measurement, search selection, confirmation, and publication are four different things.** A number from an earlier gate does not automatically upgrade into evidence for a later gate.

## What each of the four numbers can say

| Number | Where it comes from | How it may be used | What it cannot say |
| --- | --- | --- | --- |
| quick result | One correctness check | Decide whether this version is worth continuing | It cannot be treated as performance |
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
  A["一次测量"] --> B{"候选与报告身份一致?"}
  B -->|否| C["不能引用"]
  B -->|是| D{"同一窗口或可直接比较?"}
  D -->|否| E["只作下一次实验线索"]
  D -->|是| F{"计时安静、非缓存、覆盖足够?"}
  F -->|否| G["标不确定或 unknown"]
  F -->|是| H{"fresh confirmation 绑定同一候选?"}
  H -->|否| I["只作搜索/消融观察"]
  H -->|是| J["进入确认结论候选；仍看发布谓词"]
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

`tcenv ab` is the read-only tool for this kind of ablation. It does not write the self-check ledger, does not spend the timed quota, and does not produce a `promotable` result.

## A roofline is not a slogan about "how many times short of peak"

A roofline first asks: how many FLOPs does this work theoretically have to compute at minimum, and how many bytes does it have to move at minimum.

- When it is compute-bound, look at how close it is to the measured matrix or FMA peak;
- when it is memory-bound, look at how close it is to the measured bandwidth;
- there is only a model lower bound, and there is no true optimum. `roofline.bound_kind=reference_algorithm` is not a hardware promise.

A candidate at 80% of peak is not necessarily good: it may be numerically wrong, cover a narrow domain, have fallback doing most of the work, or be compared with a weak baseline. A candidate far from peak is not necessarily bad: the current shape may be too small, and launch and synchronization overhead may already dominate.

## Do not mix search, confirmation, and publication

| Layer | What to look at | One-sentence boundary |
| --- | --- | --- |
| Search selection | Whether the current window is worth changing the seed | It affects only the next round. It is not an external conclusion |
| Same-window ablation | Whether a change produces a net gain | It proves this change. It does not prove the whole domain |
| fresh confirmation | Search-seed recheck + fresh-seed remeasurement, with identity bound field by field | A necessary condition before publication |
| publication | The publication predicate, quiet timing, identity, and authorization | When `publication_allowed=false`, do not publish |

Current v2 confirmation targets only the winning candidate: first a recheck on the search seed with `reps=3`, then a remeasurement on a fresh seed with `reps=15`. The old `confirm_batches` and `confirm_top` are legacy fields. Do not read them as a v1 challenger pool.

## These six phrasings need to change

| Wrong phrasing | Why it is wrong | Correct writing |
| --- | --- | --- |
| Search saw 1.57×, so confirmation is 1.57× | The search best has selection bias | Write the search best. List the confirmation value separately |
| A is faster in `ab`, so publish A | `ab` is a read-only ablation | Write the same-window median, the control, and the boundary where it does not apply |
| This kernel is fast | There is no identity, shape, baseline, or timing window | Write the task, dtype, size, SHA, baseline, median, and cv |
| A cached report equals a remeasurement | A cache hit is not a new execution | Write `cache_hit`. Rerun when fresh is required |
| A simulated NPU is the same as the real device | Simulation cannot prove real-device correctness or performance | Write `simulated=true` |
| A geometric mean of 1.10× means the whole domain passed | A geometric mean can hide a regression on one shard | Each shard passes the gate on its own, then talk about the aggregate |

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
Claim: <只写一句话命题>
Candidate: <任务/dtype/size/track/SHA>
Baseline/control: <比较对象与 SHA>
Measurement: <命令、reps、窗口、cache_hit、timing_uncertain>
Result: <中位数、cv、逐轮比或身份状态>
Counterexample: <失败 case、误差或 unknown>
Boundary: <不能外推到什么 shape、target、task、backend>
```

If one item is missing, mark unknown. `unknown` is not a failure. Forging a complete evidence chain is the failure.

## Read next

- Have not written a first candidate yet: [Kernel 生成新手第一课](Kernel-生成新手第一课.md).
- First time collaborating in the repository: [Agent 新手第一课](Agent-新手第一课.md).
- The full rules for search selection, confirmation, and publication: [架构/搜索.md](../架构/搜索.md).
- Correctness, the timing boundary, and report fields: [架构/评测.md](../架构/评测.md).
- Results, the index, and publication reason codes: [架构/数据层.md](../架构/数据层.md).
