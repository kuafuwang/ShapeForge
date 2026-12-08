[English](gemm-silu-scratch-headroom.en.md) | [简体中文](gemm-silu-scratch-headroom.md)

# gemm_silu: stop conclusion for REG fusion versus global scratch

> **Snapshot scope**: this is the P2-O measurement snapshot checked against the archive on 2026-11-26, not a new measurement taken that day. Historical numbers stay unchanged. For current status see [AGENTS.md](../../AGENTS.md); for performance semantics see [评测.md](评测.md).

## Read first: why using scratch is not inherently better

| Term | Plain-language meaning | Role in this note |
| --- | --- | --- |
| `REG` | Apply SiLU directly on the register fragments after GEMM accumulation | The single-stage route retained |
| `GLOBAL` | Write an fp32 global intermediate, then read it back and activate in a second kernel | The two-stage route rejected by floor and traffic analysis |
| headroom | Time that could theoretically still be recovered relative to a bound | Not a guaranteed gain and not a ban on studying a different algorithm |
| probe | An incomplete diagnostic kernel for a local cost such as launch or data movement | `not_a_candidate=true`; not correctness or candidate-performance evidence |
| roofline | A model that estimates a performance boundary from work and hardware capability | This note considers compute, memory, and launch floors together |
| fresh | The independent confirmation side using a newly derived seed | Prevents a search-time best from standing in for remeasurement |

```mermaid
flowchart TD
  task["C = silu(A @ B)"] --> reg["REG: activate on accumulator fragments"]
  task --> glob["GLOBAL: write and read fp32 scratch"]
  reg --> compare["compare full cost"]
  glob --> compare
  compare --> small["small: the two-stage launch floor is already higher"]
  compare --> paper["paper: required stage-2 traffic exceeds the fusion saving"]
  small --> stop["stop GLOBAL implementation and keep REG"]
  paper --> stop
  stop --> boundary["the negative result covers only this snapshot's algorithms and shapes"]
```

P2-O answers one question: should the multiply-add and the activation intermediate of `C = silu(A @ B)` stay in registers/fragments, or be written to a global fp32 scratch and, after a barrier, read back and activated by a second kernel? This stage measured the full cost on real Metal. The conclusion is **keep REG**. The GLOBAL two-stage path has no compensable compute saving. On small it cannot even clear the two-stage launch floor. On paper, the required traffic of stage 2 alone exceeds the whole fusion cost by more than an order of magnitude. Therefore no GLOBAL candidate was implemented, and no known-slower kernel was written in order to use `ScratchSpec`.

`publication_allowed=false`. Every microsecond number below is evidence from this stage, not a production speedup publication.

## Shapes and roofline

`tasks/gemm_silu/opspec.json` declares two fp16 tiers and six cases (including `ieee`):

| Tier | M | N | K | declared flops | minimum bytes | compute lower bound | memory lower bound |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `small` | 256 | 256 | 128 | 17,104,896 | 262,144 B | 1.158 µs | 0.584 µs |
| `paper` | 2048 | 2048 | 2048 | 17,200,840,704 | 25,165,824 B | 1,164.9 µs | 52.97 µs |

`paper` is compute-bound. The existing REG candidate already sits on the compute lower bound. `small` is a launch-bound tier. `flops` includes the activation's `5*M*N` term. The compute lower bound uses the measured fp16 peak in the report (14.7659 TFLOPs).

Output parallelism is not the problem: `paper`'s grid is `32×32 = 1024` threadgroups, and `small` is `4×4 = 16`. There is no output-parallelism gap that needs Split-K or a cross-block reduction. The intermediate here belongs to a single output element. After the multiply-add it is already in the same thread's fragment, and it does not need to be read again by another execution unit.

## REG candidate

The candidate tree is [`tests/support/golden/metal/gemm_silu_reg`](../../tests/support/golden/metal/gemm_silu_reg):

| Tier | Source | single stage | SHA-256 |
| --- | --- | --- | --- |
| `small` | `gemm_small_steel.metal` (MLX v0.32.3 steel GEMM, BM=BN=64/BK=16) | `grid=4,4,1 threads=32,2,2` | `d5203e459ac2c8bca4d1d59a0fb22ba5910e568fde98fe9b83da7e43f9f07d4c` |
| `paper` | `gemm_paper_best.metal` (P3's 2048³ candidate) | `grid=32,32,1 threads=128,1,1` | `461cff911579129e2a6209fc31c2a14db68eac867c1d15d18d6378c713cc5330` |

Both sources add only an fp32 SiLU epilogue on a fragment, `math fast`, and one fp32→fp16 store:

- `small`: add `mlx::steel::TransformSiluFused`, and fill in the `Epilogue::apply` that the stock fixture missed on the MN-aligned fast path. Without this step, `256×256×128` silently drops the activation, and the measurement is an unactivated GEMM.
- `paper`: compute SiLU in place on `thread_elements()`, then take the original `(half)` conversion. **The result must not be written back to `te[0]/te[1]`**: writing back into the simdgroup fragment makes the compiler spill all 16 accumulator fragments, and paper goes from 1177 µs to 2464 µs. This is the only implementation rework in this stage. The reason and the final form are both kept in the source comments.

All six cases passed. `small`'s `tiny` scaled error is 0.9778 (threshold 1.0, passed by the subnormal floor of the output format). The other cases peak at 0.2138. `paper`'s `tiny` is 0.9759, and the rest peak at 0.2233. `ieee` NaN/inf matches the reference position by position (in the fresh sample, `small` has 4686 NaNs and `paper` has 399815).

## Baseline and fresh

Both fresh subjects derive the fresh seed from P2-I's public master key. The search seed is still 7. Identity is `match`. The first confirmation is `confirmed`:

| Tier | REG fresh | fastest baseline | latency ratio | vs fastest baseline | second-fastest baseline | vs second-fastest |
| --- | ---: | --- | ---: | ---: | --- | ---: |
| `small` | **1.8252 µs** | MLX 3.0520 µs | 0.5980 | 1.6721× | Torch-MPS 15.8080 µs | 8.66× |
| `paper` | **1160.8681 µs** | MLX 1169.0564 µs | 0.9930 | 1.0071× | Torch-MPS 1219.4722 µs | 1.0505× |

`small` is `fp16/small/benchmark`, fresh seed `3775173618909035`. `paper` is `fp16/paper/benchmark`, fresh seed `6349172394694722`. Both tiers pass the 1.10 latency gate. `paper` is only 0.7% faster than the fastest baseline, which is still not enough to treat as a stable production speedup conclusion.

The first fresh sample of `paper` was lifted to 1315.23 µs by external load (MLX was lifted at the same time to 1330.83 µs, cv 0.0411). It is kept as-is in [`reg-paper-confirmation-occupied.json`](../../tests/support/golden/shared/acceptance-epochs/fixtures/p2o/evidence/reg-paper-confirmation-occupied.json), as a retry record only, and it does not enter the decision. A rerun in a quiet window produced the 1160.87 µs in the table above (cv 0.0047). The seed and the build/evaluation identity are the same as the first time.

## Same-algorithm fusion cost

The difference between REG and a control that uses the same GEMM algorithm with only SiLU removed is the cost of "leaving the activation on the fragment". The control runs on `tasks/gemm`, because `gemm_silu` correctness requires SiLU. The two sides share ABI, shape, and timing protocol. The candidate source differs only by those SiLU epilogue lines:

| Tier | REG | plain GEMM control | fusion cost | share of REG |
| --- | ---: | ---: | ---: | ---: |
| `small` | 1.8252 µs | 2.0022 µs | −0.177 µs | −9.7% |
| `paper` | 1160.868 µs | 1158.508 µs | **+2.360 µs** | **+0.203%** |

This is a cross-run difference of two independent full runs, not an A/B inside one run. `small`'s −0.177 µs cannot be resolved at this scale as fusion benefit versus run-to-run offset. It can only be recorded as "unresolved". It cannot be read as "fusion is faster". `paper`'s +2.36 µs also carries cross-run uncertainty. The independent flop lower bound is `5*M*N / 14.766 TFLOPs = 1.42 µs`. Both estimates are about 0.2% of REG (paper's 2.36 µs is 0.203%). The decision needs only an upper bound: **moving SiLU out of REG can save back at most about 1.4–2.4 µs (paper). On small it is an unresolvable fraction of a microsecond**.

## The full cost of GLOBAL

The legal form of GLOBAL must be: GEMM writes the fp32 accumulator into global scratch → buffer barrier → a second kernel reads fp32, does SiLU, and writes the fp16 output. An fp16 intermediate cannot be written, because OpSpec's `rounding=single_round_at_output` allows rounding only once, at the output. Rounding to fp16 first and then computing SiLU introduces a second rounding.

The increment of GLOBAL relative to REG is therefore fixed:

- scratch write + read-back = `2 * M * N * 4` bytes;
- one extra stage of launch and barrier;
- if buffer + `device_zero` is chosen, the whole fp32 scratch must also be cleared inside the timing window (16 MiB at paper).

`experiments/gemm_silu_scratch_probe.py` measured four incomplete probes on real Metal (`not_a_candidate=true`, no GEMM, and they do not participate in correctness):

| probe group | what it does | small | paper |
| --- | --- | ---: | ---: |
| `single_stage_fp16_write` | one stage writes a full fp16 output (REG's store baseline) | 3.6150 µs | 24.3896 µs |
| `two_stage_floor` | 4 fp32 texture elements, producer → barrier → consumer, no fill | **8.7713 µs** | 9.9254 µs |
| `two_stage_texture_roundtrip` | one R32 texel per logical fp32, write+read, no fill | 13.5858 µs (+9.9708 vs single stage) | 104.2154 µs (+79.8258) |
| `two_stage_buffer_roundtrip` | the same bytes through a buffer, `device_zero` fill inside the timing window | 24.0550 µs (+20.4400) | 496.3208 µs (+471.9312) |

The texture group does not describe itself only by the JSON byte count: the producer writes `float((i & 1023) + 1)` into element `i`, and the consumer writes the same value to output `i`. After one run the probe reads back the whole scratch and the whole output, and requires the `M*N` elements to be equal one by one. Both the texture and buffer groups of `small` and `paper` have `scratch_elements_match=true`, `output_elements_match=true`, and `elements=M*N`. The old `float4` quarter version, which wrote on a single R32 coordinate, left 3/4 poison and was caught by the same check at `index 1` (`quarter_coverage_negative.detected=true`). This check is P2-O's regression gate, not a comparison of declared byte fields only.

`paper`'s texture path reaches about 402 GB/s (`10 * M * N / time`, 40 MiB). The buffer+fill path is only about 118 GB/s: 16 MiB of `device_zero` is cleared by the harness's per-byte fill kernel, `16 MiB / 256 B = 65536` threadgroups, and this item alone lifts the time to nearly 500 µs. The texture path is the fairer upper bound. It has no fill. It is still 79.83 µs more than a single-stage write.

The decision uses two conservative lower bounds, rather than taking the worst probe as the conclusion:

- The two-stage launch floor `two_stage_floor`: any GLOBAL has at least two stages;
- **stage-2 read + output traffic** `6*M*N / measured peak bandwidth` (fp32 read 4 B + fp16 write 2 B; paper 475.07 GB/s, small 449.27 GB/s). The extra `2*M*N` fp32 that the producer writes may be absorbed by a compute-bound GEMM, so it is not counted in the lower bound. GLOBAL's stage 1 does not pay SiLU, so the measured fusion cost is subtracted again (the larger of 0 and the measured value).

The fully serialized `8*M*N / peak` number is kept as a reference estimate (paper 70.63 µs), but it **is not** a lower bound: it assumes the producer's extra write is fully serial, and it counts again the SiLU that stage 1 does not do.

| Tier | REG | stage-2 traffic lower bound | two-stage floor | conservative lower bound | probe extrapolation | conservative / REG | probe / REG |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `small` | 1.8252 µs | 0.8752 µs | 8.7713 µs | **8.7713 µs** | 11.7960 µs | **4.806×** | 6.463× |
| `paper` | 1160.868 µs | 52.9730 µs | 9.9254 µs | **1211.4809 µs** | 1240.6939 µs | **1.0436×** | 1.0688× |

`paper`'s conservative lower bound adds `52.97 µs − 2.36 µs fusion cost = 50.61 µs` to REG, so the total floor is `1160.868 + 50.61 = 1211.4809 µs`, that is 1.0436×. If no credit is given for the fusion cost, it is 1.0456×. If credit is given by the independent flop lower bound of 1.42 µs, it is 1.0444×. The producer write and texture inefficiency were not treated as necessary conditions. The measured texture-probe extrapolation of 1240.69 µs (1.0688×) is higher than this lower bound, which matches the expectation. `small`'s conservative lower bound is the two-stage floor itself, already 4.8 times REG. The probe extrapolation of 11.7960 µs is above the floor of 8.7713 µs. Both are far above REG, so the conclusion is not held up by extrapolation.

Both tiers satisfy `global_would_win=false`. The full derivation, every level of the numbers, and the stop reason are in [`evidence/decision.json`](../../tests/support/golden/shared/acceptance-epochs/fixtures/p2o/evidence/decision.json), computed by the recording script from the fresh subject, the control, and the probe, and recomputed field by field by the verifier.

## Why there was no GLOBAL A/B

Following item 1 of the plan, measure and compute first, then implement. Both stop conditions have already fired:

1. **The two-stage floor already excludes small**: an 8.77 µs floor is already 4.8 times the 1.83 µs REG. No real Split/two-stage algorithm can pull it back inside the 1.10 gate.
2. **Scratch traffic already excludes paper**: a legal fp32 intermediate must be read back in stage 2 and written to the output. The conservative stage-2 traffic of 24 MiB is 52.97 µs at the measured peak bandwidth. Subtract the at most 2.36 µs that can be saved by moving the activation out of REG, and the net increase is 50.61 µs (4.4% of REG). The fully serialized 32 MiB estimate is 70.63 µs (6.1%), but that is not a necessary condition. Stage-2 traffic is about 22 times the fusion cost, and it saves no FLOP.

Even if an illegal fp16 scratch were allowed (it would introduce a second rounding), write+read is only 16 MiB, about 35.3 µs (paper) or 0.58 µs (small). Paper is still larger than the 2.36 µs fusion cost, and small still has to add the two-stage floor. The conclusion does not depend on a concession about numeric precision.

So this stage wrote no GLOBAL candidate: `implementation.global_candidate_source_added=false`, `same_algorithm_ab_run=false`. What is recorded here is a **negative result**: GLOBAL was rejected by the data, and REG is kept. A slow kernel was not implemented in order to use ScratchSpec.

## The boundary among REG, SHARED, and conv2d

This case is `REG`: the intermediate belongs to one thread's fragment, is consumed as soon as it is done, and uses zero global scratch. conv2d's global `U` is `SHARED`: one weight transform is read by many tiles, and the producer's fixed cost can be amortized across a large number of consumers, so P2-I measured a 2.39× global-reuse benefit on paper. The criteria differ:

- The comparison for `REG` is "move the activation out of the fragment". What is saved is a few flops. Any global round trip loses.
- The comparison for `SHARED` is "every consumer recomputes the same transform". What is saved is repeated compute. It wins only when producer + traffic is smaller than the repeated compute.

conv2d's positive case cannot be fitted mechanically onto gemm_silu, and the negative case here cannot be generalized into "global scratch is never valuable". `gemm_silu` has no second consumer, and no reusable cross-tile transform.

## Evidence, replay, and boundaries

- Fresh subjects for both tiers: [`reg-small-confirmation.json`](../../tests/support/golden/shared/acceptance-epochs/fixtures/p2o/evidence/reg-small-confirmation.json), [`reg-paper-confirmation.json`](../../tests/support/golden/shared/acceptance-epochs/fixtures/p2o/evidence/reg-paper-confirmation.json). The retry polluted by load is in `reg-paper-confirmation-occupied.json`.
- Same-algorithm control: [`plain-gemm-small-control.json`](../../tests/support/golden/shared/acceptance-epochs/fixtures/p2o/evidence/plain-gemm-small-control.json), [`plain-gemm-paper-control.json`](../../tests/support/golden/shared/acceptance-epochs/fixtures/p2o/evidence/plain-gemm-paper-control.json).
- Probe: [`scratch-probe.json`](../../tests/support/golden/shared/acceptance-epochs/fixtures/p2o/evidence/scratch-probe.json), `not_a_candidate=true`.
- Decision and recomputation: [`decision.json`](../../tests/support/golden/shared/acceptance-epochs/fixtures/p2o/evidence/decision.json).

Re-record and replay:

The re-record entry is still `uv run python -m tests.backends.metal.gemm_silu_scratch_record --confirmation --control --probe --decision`. The acceptance directory has left the working tree. The restore command is in `tests/support/golden/shared/retired.json`. The evidence links above point at copies that tests still read.

Single nodes:

```bash
uv run pytest -q -n 0 tests/shared/test_gemm_silu_scratch_decision.py
uv run pytest -q -n 0 -m gpu tests/backends/metal/test_gemm_silu_scratch_gpu.py
```

Boundaries:

- `publication_allowed=false`. Speedup is not published. `paper`'s 1.0071× and `small`'s 1.6721× only state a relative position under this protocol. They are not production numbers.
- No `taic` paid search was started, and no model was called. The prompt surface, `current_prompt_sha1`, the six RPCs, field numbers, HMAC, and BlobChannel were not changed.
- Qingwei NPU still has only a simulator. This stage did not run a real NPU, and did not change `tests/support/npu_sim/`.
- The manifests of P2-I/J/K/L/M/N are unchanged file by file. P2-N's uncommitted worktree keeps its original bytes. The task-package closure is still 79 files, digest `5512395852ea7608a6075e2b6b45dca9bd85f112210af336cf6f8f77f5fd811f`.

## Remaining limits

- The conclusion covers only the two registered shapes `fp16/small` and `fp16/paper`. It does not extrapolate to other M/N/K, bf16, or a non-MLX steel algorithm.
- `paper`'s 1.0071× is only 0.7% from 1.0×. It is not publication evidence of a stable speedup. This stage also did not compute a confidence interval over multiple fresh rounds.
- `small`'s `tiny` case has scaled error 0.9778, close to 1.0, because the output lands in the fp16 subnormal region and passes by the format floor. If the activation formula changes later, this tier needs to be checked again.
- The probe's texture path measured about 402 GB/s, below the buffer peak. Therefore `paper`'s 79.83 µs increment is an extrapolation of this texture probe. It is not a theoretical minimum, and it is not a measurement of a GLOBAL candidate. The decision does not depend on it: the conservative lower bound of 50.61 µs (1.0436×) is already enough to reject GLOBAL.
- Historical `runs/triton_baselines/` still has a set of Triton GLOBAL observations (plain GEMM 1381.63 µs, GLOBAL 1440.56 µs, +58.93 µs), but `runs/` is not checked in and is not P2-O evidence. It is only a side observation. It does not enter the decision or the verifier.
