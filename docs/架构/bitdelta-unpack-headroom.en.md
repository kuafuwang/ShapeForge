[English](bitdelta-unpack-headroom.en.md) | [简体中文](bitdelta-unpack-headroom.md)

# bitdelta_gemm: the crossover between on-the-spot REG unpack and SHARED expanded reuse

> **Snapshot scope**: this is the P2-P measurement snapshot checked against the archive on 2026-11-26, not a new measurement taken that day. Historical numbers stay unchanged. For current status see [AGENTS.md](../../AGENTS.md); for performance semantics see [评测.md](评测.md).

## Read first: the question, terms, and conclusion

**Headroom** is the room that could still be recovered relative to a declared lower bound, not a guaranteed gain. This note compares two complete routes, not the isolated action of unpacking.

| Term | Plain-language meaning | Role in this note |
| --- | --- | --- |
| `REG` | Unpack inside each output tile and keep the intermediate in registers or on chip | The route retained |
| `SHARED` | Expand weights into global memory first, then read them in another stage | The route measured and rejected |
| probe | A diagnostic kernel for structure or cost, sometimes deliberately incomplete | Marked `not_a_candidate=true`; never a candidate score |
| fresh confirmation | Independently remeasure the same candidate with a fresh seed | Kept separate from the search-time best |
| hardware floor | An optimistic time bound under this note's algorithm, precision, and traffic assumptions | Estimates remaining room within the same algorithm |
| same-round pairing | Measure both sides back to back in each round, then take the median of per-round ratios | Reduces the effect of machine drift on differences of a few percent |

```mermaid
flowchart LR
  q["where should packed weights be unpacked?"] --> reg["REG: unpack inside each tile"]
  q --> shared["SHARED: expand globally, then reuse"]
  reg --> cost["compare full cost<br/>compute, traffic, stages, barriers"]
  shared --> cost
  cost --> pair["fresh + same-round pairing"]
  pair --> decision["keep REG on both tiers<br/>do not implement a slower SHARED candidate"]
  decision --> limit["snapshot evidence<br/>not a production publication"]
```

P2-P (Plan 2B) answers one question: should the packed sign word of `bitdelta_gemm` be **unpacked on the spot inside each output tile** (REG, on-chip, no global intermediate), or **expanded into a global weight matrix first and then read by GEMM after a barrier** (SHARED: producer → barrier → consumer)? This phase measured the full cost of every legal shape on real Metal. The conclusion is **keep REG**. A SHARED candidate is not implemented.

`publication_allowed=false`. Every microsecond figure below is evidence from this phase. It is not a production speedup publication.

## Semantics, bytes, and parallelism

`tasks/bitdelta_gemm` declares `y[i,j] = scale · Σ_k x[i,k] · W[k,j]`, where `W[k,j] = +1` when bit `k mod 32` of `bits[k//32, j]` is 1, otherwise `-1`. `bits` is u32 `[KB, N]` (`KB = K/32`), so the packed volume is `4·(K/32)·N = K·N/8` bytes. An fp16 expansion is `2·K·N`. The ratio is constantly **16×** (an fp32 expansion is 32×).

| Tier | M | N | K | packed | expanded fp16 | expanded fp32 | decoded elements | REG tile / grid / TG | SHARED tile / TG |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | --- | --- |
| `small` | 128 | 256 | 256 | 8 KiB | 128 KiB | 256 KiB | 65,536 | 32×32 / 8×4 / 32 | 64×64 / 8 |
| `paper` | 512 | 4096 | 4096 | 2 MiB | 32 MiB | 64 MiB | 16,777,216 | 64×64 / 64×8 / 512 | 64×64 / 512 |

The number of times a decode is reused is decided by **that route's own** output row-block count. The two routes cannot share one number: small REG is a 32×32 tile (`grid=8,4,1`, four row blocks), and the SHARED consumer is 64×64 (two row blocks); on paper both are 64×64. So REG decodes 4×K×N = 262,144 (small) / 8×K×N = 134,217,728 (paper) elements, while SHARED unpacks only `K·N` elements. Likewise, REG's deduplicated packed read is 32,768 / 16,777,216 B and the issued traffic is 131,072 / 33,554,432 B (on small each word is shared by 4 lanes, on paper by 2). The x read is 524,288 / 268,435,456 B. These fields are derived independently from the candidate source's launch grid, `TM/TN` (or `BLOCK_M/BLOCK_N`), and the unpack lane map. `_traffic()` computes them separately per route. An early version applied `M/64` and a 64-column geometry to small. That is void (r4). This 4×/8× unpack saving is the only possible source of benefit for SHARED.

REG reads very few bytes: each threadgroup, at each k step, reads only 32×64/32 = 64 packed words (on paper every two lanes share one word, issuing 512 B/step). The whole paper REG issues 32 MiB of packed reads (16 MiB after dedup, all in L2). By contrast, the SHARED consumer must read the expanded matrix once per row block: paper 8×32 MiB = **256 MiB**, and the fp32 shape 8×64 MiB = 512 MiB. Expansion trades "read 1/8 of the bytes 8 times" for "read 16× the bytes 8 times," and saves only once on the unpack ALU.

## REG candidates and the hardware floor

Candidate tree [`tests/support/golden/metal/bitdelta_reg`](../../tests/support/golden/metal/bitdelta_reg):

- `small`: the init candidate from the paid search of 2026-11-03 (search best 2.765×), 32×32 tile, 4 SIMD groups, one packed word shared by every 4 lanes. The only change is the v2 rebind of the `SCALE` attr (a compile-time constant, not a buffer slot). `y` moved from buffer(3) to buffer(2). SHA-256 `29fdc86f…`.
- `paper`: the registered `gemm_paper_best.metal`, 64×64×32 tile, 4×4 `simdgroup_float8x8` fragments. The only changes are the B path (u32 packed → `[n][k]` threadgroup tile + transposed `simdgroup_load`) and the `SCALE` multiply in the epilogue. The five fragments `load_a` / `store_a` / MMA accumulate / `qid` row mapping / output store are byte-identical to the fixture (the epilogue is not byte-identical). SHA-256 `988317bd…`.

fresh (P2-I public master key, search seed 7):

| Tier | fresh seed | REG | GPU median | cv | hardware floor | REG/floor | fastest baseline | latency ratio |
| --- | --- | ---: | ---: | ---: | ---: | ---: | --- | ---: |
| `small` | `4060777825911240` | **2.1044 µs** | 1.8223 µs | 0.0293 | 1.1362 µs | 1.852 | MLX-compile 12.7646 µs | 0.1649 |
| `paper` | `7898682953837593` | **1219.0597 µs** | 1208.8792 µs | 0.0029 | 1163.4844 µs | **1.048** | MLX-compile 1291.2111 µs | 0.9441 |

The paper roofline is `compute` (17.18 GFLOP / measured 14.7659 TFLOPs = 1163.48 µs; the minimum 10.5 MB of bytes needs only 22.6 µs). REG is already stuck to the compute floor, only **4.78%** above it. That sets the ceiling of the whole question:

> **Inside the same fp16-MMA algorithm, any rewrite that "moves the unpack out" can recover at most the 55.58 µs (4.56%) by which REG sits above the hardware floor.**

This is not an extrapolation. It is the ratio computed directly from `roofline.lower_bound_us` and `candidate_us` in the same report. `decision.json` records it as `recoverable_decode_headroom_fraction=0.0456`. It does **not** claim that "switching to a completely different algorithm can also be at most 4.56% faster." That is a different question and needs another phase. This phase only compares REG unpack with SHARED expansion.

**The criterion is "faster than the REG that is delivered now," which is separate from "passing the registered baseline's 1.10 gate."** The repository's gate is `candidate_us / baseline_us ≤ 1.10` (`tcenv/portfolio_performance/performance.py::MAX_REGRESSION_RATIO`). On this phase's numbers, paper's cheapest SHARED estimate `1219.0597 × 1.0259 = 1250.59 µs` against the fastest baseline MLX-compile 1291.21 µs is 0.9685 and **would pass** that gate. small's 16.72 µs against 12.76 µs is 1.31 and would fail. So 1.10 cannot be written as the reason "SHARED cannot pass." This phase did not write a SHARED candidate. The reason is that it is slower than REG on both tiers (12/12 paired rounds), and paper's recoverable room is only a single-digit percentage.

`small` is a launch-limited tier (REG is 1.85× the floor). There is still room on the hardware, but any two-stage route adds one stage. The two-stage floor measured below already exceeds the whole REG.

The six cases are not run once: harness correctness runs three initial values for each case (out1 poisoned, out2 zero-filled, out3 a repeat of the poison), and requires the three outputs to be byte-identical, `unwritten=0`, and `safety.violations=[]`. `nondeterminism` is an empty list on both tiers, `unwritten` is 0 throughout, so the result neither depends on the output's initial value nor leaves an element unwritten, and read-only inputs were not rewritten. The NaNs of `ieee` match the reference position by position (`small` 768, `paper` 53288).

## There are only three legal SHARED shapes

On this toolchain the first producer of `uninitialized_poison` scratch must be **declared and reflected** as `write`. A non-const `device T*` always reflects `readwrite` (`u[tid]=1.0f` is the same). Only `texture2d<float, access::write>` reflects `write`. Therefore:

1. **`shared_packed16` (added in this phase, the cheapest)**: a poison fp32 texture, one texel holding two decoded half bit-patterns (2 B/weight, the same footprint as an fp16 expansion). The consumer does one 16 B copy per 8 halves and does not need a fill. This is the only legal shape that avoids both the fill and the doubled fp32 traffic.
2. **`shared_fp32`**: a poison fp32 texture, one texel one fp32 value, and the consumer converts to half. No fill is needed, but the consumer reads 512 MiB (paper).
3. **`shared_fp16`**: an fp16 buffer scratch must declare `device_zero`. The harness's byte-granular fill runs **inside the timing window** and clears `2·K·N` bytes each round (paper 32 MiB).

A fourth "standard fp16 poison expansion" does not exist in the contract. A probe can measure its lower bound only by taking the `device_zero` fill out of the timing window (the `no_fill` group, marked `not_a_route`). `host_written` fp16 scratch would require the candidate Host Program to write 16.7M halves from the CPU inside the timing window. It cannot be faster than the GPU producer's 41–44 µs. This phase does not implement it and does not treat it as evidence.

## Probe: 8 groups + three-tier coverage + same-round pairing

`experiments/bitdelta_unpack_probe.py` measures on real Metal (`not_a_candidate=true`):

| Group | What it does | small | paper |
| --- | --- | ---: | ---: |
| `floor` | 4 fp32 texels, producer → barrier → consumer, no fill | 6.2565 µs | 2.2614 µs |
| `expand_fp32` | a legal poison producer, writing `[K,N]` fp32 element by element | 2.8090 µs | 220.9211 µs |
| `expand_fp16` | a `device_zero` fp16 producer (fill + write `2·K·N`) | 19.9782 µs | 903.6974 µs |
| `fill_fp16` | the harness fill alone (+ two empty kernels) | 14.8880 µs | 818.6364 µs |
| `packed` | **REG candidate source, byte for byte** | 1.9125 µs | 1245.2113 µs |
| `shared_packed16` | packed16 producer + GEMM consumer | 15.7252 µs | 1257.5208 µs |
| `shared_fp32` | fp32 producer + GEMM consumer | 16.3634 µs | 1356.1629 µs |
| `shared_fp16` | fp16 producer + fill + GEMM consumer | 29.3097 µs | 1813.3525 µs |
| `no_fill` (`shared_fp16`) | the same, but the declared fill is taken out of the timing window (not a route) | 14.4144 µs | 1265.5083 µs |
| `no_fill` (`shared_packed16`) | the same; packed16 has no fill to begin with | 15.3761 µs | 1253.9557 µs |

None of the three expansion groups uses a self-reported byte count: the producer writes the exact ±1 decode of each packed word into scratch, and after the run the **whole** scratch is read back and compared element by element with the CPU decode (fp16 compares the uint16 bit pattern, fp32 compares the float, packed16 compares the half bit pattern). All three tiers have `expected_elements = K·N` (16.7M at paper) and `mismatched_elements=0`. packed and the three shared groups receive the same bits and `x=1`. The output `y` must match element by element (`packed_vs_shared_*_equal=true`).

### The calibration gap between the probe and fresh

The probe's `packed` group is the candidate source byte for byte, but it runs on the raw batch timer (16 groups rotating, a 60 ms window each round) and does not interleave the harness baseline. So the probe/fresh gap differs by tier: paper is +2.2% (1245.21 vs 1219.06), small is **−9.1%** (1.9125 vs 2.1044) — small's fixed per-round overhead is larger under the harness protocol. This gap is a recorded item, not a gate. The decision uses fresh's absolute cost, the hardware floor computed from the same report, and the paired ratio **inside the same probe** (numerator and denominator share the same round's calibration).

### Same-round paired A/B

Sequential measurement is not enough to decide a question of a few percent: the REG group drifted 6.7% between the r2 and r3 runs, while the packed16 group drifted only 0.2%. So the probe added **same-round pairing**: in each of 12 rounds every group runs once back to back (each rotating 16 parameter groups). What is reported is the **median** of the per-round ratios, which is separate from the ratio of two medians.

| Tier | `shared_packed16`/REG | `shared_fp32`/REG | `shared_fp16`/REG |
| --- | ---: | ---: | ---: |
| `small` | **7.9445** (7.69–8.28, slower on 12/12) | 8.4109 (8.13–8.79, 12/12) | 15.2128 (14.67–15.92, 12/12) |
| `paper` | **1.0259** (1.0119–1.0374, slower on 12/12) | 1.0918 (1.0785–1.1129, 12/12) | 1.4754 (1.4547–1.5313, 12/12) |

On paper, the **best round** of the cheapest legal shape is still 1.19% slower. The slowest round is 3.74% slower. No round reversed on noise.

An archived replay (`evidence/unpack-probe-replay.json`, the same machine, another run) reproduced a stable comparison: paper's paired medians are 1.0255 / 1.0875 / 1.4739, and the order matches the archive. small's 8.2818 / 8.8025 is the same order of magnitude as the archive's 7.9445 / 8.4109. But **between small's two cheapest shapes** the comparison is unreliable: packed16 was slightly better in the archive, a review rerun once flipped 8.5589 against 8.5482, and the archived replay's small absolute microseconds also drifted from 1.91 to 2.00. That is exactly why pairing is used rather than two absolute values, and it means small's conclusion can only be read as "an order of magnitude apart." It cannot be read as an exact multiple or as a ranking between the two.

## The cost of fill, and the "subtraction trap"

Subtracting the separately measured `fill_fp16` from the fp16 route gives `1813.35 − 818.64 = 994.72 µs`, which is 13% below the same GEMM's hardware floor of 1163.48 µs and is physically impossible: a byte-granular fill is memory-bound and the consumer is compute-bound. Across rotation groups the two overlap. Measuring fill alone gives "the fill time of an exclusive GPU," which is separate from its marginal cost inside the pipeline.

The measured marginal cost is `1813.35 − 1265.51 = 547.84 µs` (30.2% of that route), and the same batch of kernels' no-fill pipeline at 1265.51 µs and `shared_packed16` (1257.52 µs, which has no fill to begin with) corroborate each other within 0.6%. So the decision uses the **measured no-fill**, and does not use a subtraction extrapolation. `decision.json` records both algorithms and gives a difference of 270.79 µs (`subtraction_error_us`). The verifier requires it to be positive.

## Decision

| Tier | REG | cheapest legal SHARED | ratio | against the fastest baseline | conclusion |
| --- | ---: | ---: | ---: | ---: | --- |
| `small` | 2.1044 µs | 16.72 µs | 7.9445× | 1.31 (would fail) | excluded |
| `paper` | 1219.0597 µs | 1250.59 µs | 1.0259× | 0.9685 (would pass) | excluded |

The paper row is converted with the paired ratio: `1219.0597 × 1.0259 = 1250.59 µs` (`decision.json` records the paired median and the interval; the probe's sequential-group median is 1257.52 µs). 0.9685 against the baseline shows it is **not** excluded by the baseline gate. It is excluded because it is slower than REG, and under the same algorithm there is no double-digit room for gain.

The reasons to stop are three layers, and they do not depend on each other:

1. **Structural exclusion of small**: the two-stage floor across five archived runs is 2.68–7.47 µs, every time above REG's 2.1044 µs (the current 6.2565 µs = 2.973×; the smallest one was 1.28×). The three shapes measured 7.9×–15.2×.
2. **An upper bound constrains paper**: REG is already at 1.048× the hardware floor. The recoverable ceiling is 4.56%, a single digit.
3. **Measurement excludes the three legal shapes**: the cheapest shape 1.0259×, the fp32 shape 1.0918×, and fp16+fill 1.4754×, all slower on 12/12 rounds.

Therefore `adopted_route=REG`, `decision=reg_only`, `shared_candidate_source_added=false`, and `same_algorithm_ab_run=false`. A candidate known to be slower was not written in order to "use ScratchSpec."

## The boundary with conv2d and gemm_silu

| Phase | Intermediate | Conclusion | Criterion |
| --- | --- | --- | --- |
| P2-I (conv2d) | a global `U` weight transform, reused by many tiles | **SHARED wins** (paper 2.39×) | the producer's fixed cost is amortized across many consumers |
| P2-O (gemm_silu) | a one-shot activation intermediate | REG | what is saved is a few flops; any global round trip loses |
| P2-P (bitdelta) | the expanded weight matrix | **REG** | what is saved is an 8× unpack, traded for a 32 MiB write + a 256 MiB read + one stage; the unpack itself is cheap |

The conv2d positive case cannot be fitted onto bitdelta: conv2d's producer does **a large amount of arithmetic** (a Winograd transform) and is reused by 36 positions. bitdelta's producer is only bit operations plus a write, and the consumer already reads very little. The negative case here also cannot be generalized into "global scratch is never valuable." The criterion is the size relationship between "repeated computation that gets amortized" and "added traffic + a stage."

## Evidence, replay, and boundary

- fresh subject: [`reg-small-confirmation.json`](../../tests/support/golden/shared/acceptance-epochs/fixtures/p2p/evidence/reg-small-confirmation.json), [`reg-paper-confirmation.json`](../../tests/support/golden/shared/acceptance-epochs/fixtures/p2p/evidence/reg-paper-confirmation.json).
- probe: [`unpack-probe.json`](../../tests/support/golden/shared/acceptance-epochs/fixtures/p2p/evidence/unpack-probe.json), plus the original bytes of the superseded r1 (B staging out of bounds) / r2 / r3.
- decision: [`decision.json`](../../tests/support/golden/shared/acceptance-epochs/fixtures/p2p/evidence/decision.json), generated by the recording script from fresh + probe. The verifier recomputes it field by field.
- acceptance record: [`P.md`](../../tests/support/golden/shared/acceptance-epochs/fixtures/p2p/P.md).

The acceptance directory has left the working tree. The restore command is in `tests/support/golden/shared/retired.json`. The evidence links above point at copies that tests still read.

Boundary: `publication_allowed=false`; no paid `taic` search and no model call; the prompt surface / `current_prompt_sha1`, the six RPCs, field numbers, HMAC, and BlobChannel were not changed; trust was not re-signed; NPU remains simulation-only. The conclusion covers only the two registered fp16 shapes. It does not extrapolate to other M/N/K, bf16, or other GPUs.

## Remaining limits

- The cheapest legal shape on paper is only 2.59% slower. That is "credibly does not win," which is separate from an order-of-magnitude gap. The real dividing line comes from the hardware floor (REG is 1.048× the floor).
- `shared_packed16` depends on the measured property that "an R32Float texture write is bit-exact." Both tiers were verified by a whole-block readback, but it has not been verified on other Apple GPUs.
- The probe's shared groups uniformly use a 64×64 tile. small's REG is 32×32 (the block counts of the two routes are recorded separately in the evidence). small's conclusion does not depend on this: the two-stage floor across five archived runs is 2.68–7.47 µs (1.28×–3.55× REG, the current 6.2565 µs = 2.973×), already above REG on its own. The three legal shapes measure 7.9× and above. Do not use the absolute values of small's shared groups to infer that "changing the tiling would catch up."
- `host_written` fp16 scratch was not measured (it needs a candidate Host Program, and it would write 16.7M halves from the CPU inside the timing window).
- This phase's full fast CPU suite (`-m 'not gpu and not llm and not slow'`) was **5185 passed, 13 skipped, 32 failed**. All 32 failures fall in the existing selfcheck/harness-overlay/process-permission class and are unrelated to P2-P: 18 of them are `AF_UNIX path too long` (this session's TMPDIR was too long; after switching to a short TMPDIR, `test_selfcheck_bridge.py` passed 20/20), and the other 14 reproduce 1:1 on a **clean checkout** of `git archive HEAD` (`ps` permission, process group, selfcheck host record, harness overlay/patch). P2-P's own 8 CPU nodes and 5 Metal nodes are all green. The whole report cannot be written as "all green."
