[English](performance-attribution-2026-11-25.en.md) | [简体中文](performance-attribution-2026-11-25.md)

# per-launch and shape-portfolio performance attribution (2026-11-25)

## Conclusion first

Two earlier intuitive explanations need to be corrected:

- **per-launch is not an increase in fixed Host cost.** Its submit / encode / wait cost outside the GPU is actually lower. The real problem is that the GPU busy sum of concurrent CommandBuffers rises by about **68.18%**. Resource contention from overlap eats most of the gain.
- **shape-portfolio is not simply Host jitter.** The candidate GPU timestamps themselves have a higher CV than the wall CV. The Host/outside portion is only **0.18–0.34 µs**, so it is not the main noise source.

Both conclusions come from real `RunTiming` matched sample by sample, not from guessing at medians. The lower-level GPU-limited resource (compute, memory, scheduler, clock) is not separated by these timestamps, so one of them cannot be named as the root cause.

## Measurement method

There were no model calls, paid searches, or production code changes, and the full test suite was not rerun for a pass.

### per-launch

For the same candidate SHA-256 `205c44412be8d6251822fce922fe8f32d6c2edb798be7cd0dd84392f57ec72b6` of `softmax/fp16/paper`, under three established seeds, each wall sample selected by the report is matched one-to-one back to `RunTiming`:

- `wall`: end-to-end time of each launch;
- `gpu_busy`: sum of per-CommandBuffer `GPUEnd-GPUStart`;
- `gpu_span`: `max(GPUEnd)-min(GPUStart)`, which includes overlap but does not count the overlapping interval twice;
- `wall-span`: encode, submit, and wait cost outside the GPU span;
- `busy-span`: the part of GPU busy cancelled by end-to-end overlap.

### shape-portfolio

For seven pointwise shards, the 15 selected candidate wall samples are matched back to the GPU time of the fused single CommandBuffer, and wall CV, GPU CV, and outside CV are recomputed separately. MLX CV comes from the same interleaved window.

## per-launch: concurrency exists, but contention is larger

Median breakdown of the three seeds:

| Metric | single buffer | per-launch SharedEvent |
| --- | ---: | ---: |
| wall / launch | 147.292 µs | 141.986 µs |
| GPU busy / launch | 140.039 µs | 235.515 µs |
| GPU span / launch | 140.039 µs | 136.421 µs |
| wall − span / launch | 7.253 µs | 5.279 µs |
| Median speedup versus MLX | 0.9534× | 0.9965× |

Therefore:

1. per-launch does overlap: `busy-span` per launch is about **99.1–102.1 µs**.
2. wall falls by about **3.60%** relative to the single buffer. The mechanism is not without any gain.
3. GPU busy rises by about **68.18%**. The same number of kernels each run slower when they overlap, so the concurrency cost is large. The timestamps cannot further name which hardware resource it is.
4. GPU span only falls from about 140.039 to 136.421 µs. After adding about 5.279 µs of outside cost, candidate wall is still slightly slower than MLX wall, so `new_median > 1.0` still fails.

This rejects the explanation that “the miss is mainly a fixed Host cost of SharedEvent/CommandBuffer.” The direct cause now is: **the overlap gain is real, but GPU execution inflation cancels most of it, and the result only reaches a level close to MLX and slightly slower.**

## shape-portfolio: the GPU itself is unstable

This diagnosis marks six shards as `timing_uncertain`:

| Metric | Range |
| --- | --- |
| candidate wall median | 0.415–0.943 µs |
| candidate GPU median | 0.232–0.581 µs |
| wall − GPU median | 0.178–0.343 µs |
| wall CV of unstable shards | 7.28%–18.60% |
| GPU CV of unstable shards | **11.70%–28.84%** |
| MLX CV | about 1.78%–3.07% |
| latency ratio | 0.334–0.875 |

The quiet gate requires CV not to exceed **5%**. What trips `noise_cv` is the candidate wall CV, and the GPU CV of the same samples is higher. The failure therefore cannot be attributed to Host submit jitter. The absolute fluctuation of a sub-microsecond kernel is small, but the relative CV easily exceeds 5%.

Correctness, dispatch, and the latency-ratio numbers of every shard still satisfy their functional / 1.10 checks. What failed is **measurement credibility**. The candidate is not already slower than the baseline.

This data does not separate GPU clock, system scheduling, or a specific execution resource. Following the cause down to the hardware needs a separate counter/trace experiment. A trace disturbs timing, so a profile window cannot be used in place of this batch of fresh numbers.

## Decision boundary

- Do not adopt per-launch as the default submission method. This diagnosis does not cover failures in the full GPU suite.
- Do not change the 5% CV gate, the 1.10 latency ratio, the >1.0 gate, or the extra 3% gate.
- Do not treat a repeated diagnostic window as an independent effect sample, and do not add samples in order to turn the result green.
- `publication_allowed=false`. No speedup is published.

Row-level data is in [performance-attribution-2026-11-25.json](performance-attribution-2026-11-25.json).
