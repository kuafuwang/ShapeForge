[English](seq-state-handoff-headroom.en.md) | [简体中文](seq-state-handoff-headroom.md)

# Cost and boundary of causal state handoff across stages (SEQ)

> **Snapshot scope**: this is the P2-Q measurement snapshot checked against the archive on 2026-11-26, not a new measurement taken that day. Historical numbers stay unchanged. For current status see [AGENTS.md](../../AGENTS.md).

## Read first: what SEQ means here

**SEQ** is this note's class name for causally ordered state passed across stages, not a new `ScratchSpec` type. After one piece finishes, the next piece must receive the state it handed off; their order cannot be swapped.

| Term | Plain-language meaning | Role in this note |
| --- | --- | --- |
| stage | One ordered phase of a candidate execution | Stages are ordered by serial encoding and barriers |
| piece | One segment cut from a recurrence chain | This note compares three segments with one |
| handoff | Write the previous segment's state, then read it in the next segment | Adds traffic, initialization, and scheduling |
| barrier | A memory-ordering barrier between phases | Provides ordering, not parallelism |
| workspace | A named work tensor declared by the OpSpec task contract | `handoff_states` remains here |
| scratch | A device temporary buffer declared by the candidate | Changing buffer ownership does not remove the existing costs |
| headroom | Cost room that could still be recovered | This note finds that adding scratch cannot recover it |

```mermaid
flowchart LR
  p0["piece 0<br/>read initial_state"] --> h0["write handoff state"]
  h0 --> b0["serial encoder + buffer barrier"]
  b0 --> p1["piece 1<br/>read the previous state"]
  p1 --> h1["write the next handoff state"]
  h1 --> b1["serial encoder + buffer barrier"]
  b1 --> p2["piece 2<br/>write final_state"]
  p2 --> serial["pieces run sequentially without overlap<br/>splitting the chain adds no concurrency"]
```

This document answers the Plan 2C question: **when must causally ordered state be handed across stages, is the existing protocol safe, and is the handoff write/read plus scheduling cost actually worth paying.** Conclusion first: the existing SEQ protocol is safe, and the write-back and state checks are sufficient. Under the allowed synchronization model (serial encoder + buffer barrier), splitting a chain **does not add concurrency**, so its cost is pure expenditure. `handoff_states` stays in the OpSpec workspace. **This phase does not add a ScratchSpec**, and it does not change any ABI.

The evidence package has left the working tree. Files that tests still parse are in `tests/support/golden/shared/acceptance-epochs/fixtures/p2q`. The restore command for the whole package is `git checkout 8b648df70cda1d46e725fc0c19f03f31103e2880 -- tests/support/golden/shared/shape-portfolio-阶段验收/P2-Q`. Every number was measured on this Apple M4 Max. `publication_allowed=false`. This is not a speedup publication.

## 1. Three kinds of "state" must stay separate

Separate these three things first. Otherwise conv2d `U` reuse, the varlen work list, and the causal state here get mixed into one thing.

| Concept | Who owns it | Where it lives | Lifetime | Can it be reused across stages |
| --- | --- | --- | --- | --- |
| OpSpec workspace | Task contract | Named tensors; capacity enters the ABI | A valid span per call; correctness poisons out1/out3 and zeroes out2 | Yes; read/write permission is checked by stage reflection |
| Candidate ScratchSpec | Candidate geometry | Declared by the candidate; capacity enters geometry identity | Each timed iteration is rewritten by the producer (poison), cleared inside the timing window (zero), or written by the Host (`host_written`) | Yes, but constrained by the initial-value policy |
| Causal recurrence state | Inside the candidate's algorithm | Thread / threadgroup memory of the recurrence kernel | Decided by causal order inside one chain | It needs to be externalized only when the chain is split |

`tasks/kda` and `tasks/varlen_kda` declare the externalized state as OpSpec workspace:

| Tensor | Role | Capacity formula |
| --- | --- | --- |
| `work_items` | Candidate work-item table; bit layout is decided by the candidate | `kda` fixed `3×2` u32; `varlen_kda` `num_seqs*H*3×2` u32 |
| `item_counts` | Number of work items actually published this call | 1 i32 (`kda`) or `num_seqs*H*3` (`varlen_kda`) |
| `handoff_states` | fp32 state on piece boundaries | `kda` `2*H*D*D*4` B; `varlen_kda` `num_seqs*H*2*D*D*4` B |
| `handoff_flags` | ready/consumed protocol (`varlen_kda` only) | `num_seqs*H*4` i32 |

`tasks/mamba2_chunk_scan` is a third case and is worth the contrast. Its chunk state `states[BATCH,NCHUNKS,NHEADS,HEADDIM,DSTATE]` is a **contract input**. Recurrence inside a chunk is solved in parallel from `dA_cumsum` and `states` together. That task hands the whole "cross-chunk state" to the caller. The kernel does not need SEQ internally. Its OpSpec has no workspace. **A task that can do a parallel scan does not need state handoff. Handoff is required only for a strict per-token recurrence.**

## 2. How the existing SEQ path runs

The fixed-length `tasks/kda` candidate is an msl-bundle packed by `tests/support/kda_fixed_bundle.py`:

```text
Host Program (host/tiling.c, native64)
  pieces = min(3, N)；均衡切分，每 piece 非空
  只发布 work_items 与 item_counts；不写 device-owned 的 handoff_states
        |
        v
stage 0  kda_piece0  grid=H  threads=1
  从 initial_state 读状态；处理 work_items[0]
  若无后续 piece 则写 final_state，否则写 handoff_states[0*H*D*D + ...]
        |  serial encoder + memoryBarrierWithScope(MTLBarrierScopeBuffers)
stage 1  kda_piece1  grid=H  threads=1
  从 handoff_states[(1-1)*H*D*D + ...] 读状态
  published < 2 时直接返回（Dyn-0：静态 grid，运行时 count）
        |  同上 barrier
stage 2  kda_piece2  grid=H  threads=1
  从 handoff_states[...] 读状态；写 final_state
```

`piece_handoff.metal` for `varlen_kda` is the same shape in a more complete form: the plan stage reads **this call's actual** `cu_seqlens`, splits evenly by `min(3,len)`, resets flags to `FLAG_EMPTY`, and materializes `final_state = initial_state` for empty sequences. The three piece stages hand off with the ready/consumed protocol on `handoff_flags`. The last piece also requires every flag on this chain to have been cleared.

Both paths **do not spin across threadgroups**. Order between stages comes from a serial encoder and a buffer barrier in the same command buffer. That is the only safe approach on Apple GPU when there is no portable cross-TG forward-progress promise.

### 2.1 Why "splitting" does not create concurrency in this delivery

Upstream KDA splits a chain because it assigns different pieces to **different CTAs at the same time** and hands off with acquire/release flags. In our Metal delivery, pieces land in **different stages**, and stages are ordered by a barrier, so:

- the three pieces of the same chain never execute overlapped;
- splitting a chain divides that chain's total token work into three segments, but between segments the full state is externalized and reloaded twice;
- splitting can buy parallelism only when one chain is longer than a single threadgroup's budget, or when the grid is far smaller than the core count and more threadgroups are needed. The registered shapes (`kda` H=2/8, `varlen_kda` mixed with 6 chains) are neither case.

To actually get concurrency, different pieces of the same chain would have to run in parallel **inside one stage** and wait on each other's flags. That is exactly the approach this project explicitly does not accept (deadlock risk, and no portable guarantee). So the conclusion of this section is that there is no recoverable concurrency under the allowed synchronization model.

## 3. Measurement: what chain splitting actually costs

### 3.1 Three groups of the same algorithm (harness end to end, search seed 7, 3 independent full runs each)

The device source of the three groups is **byte-identical**. Only the Host Program's piece count and the stage count in the candidate's own geometry change:

| Size | A: three pieces / three stages (current) | B: one piece / three stages | C: one piece / one stage | A relative to C | of which handoff (A−B) | of which stage floor (B−C) |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| `kda single` (N=1) | 153.81 µs | 152.54 µs | **137.65 µs** | +11.7% | +1.27 µs | +14.89 µs |
| `kda small` (N=14) | 247.44 µs | 221.40 µs | **201.13 µs** | +23.0% | +26.05 µs | +20.26 µs |
| `kda tail` (N=17) | 253.01 µs | 227.80 µs | **212.37 µs** | +19.1% | +25.20 µs | +15.44 µs |
| `kda paper` (N=256, H=8, D=64) | 188402.36 µs | 187476.21 µs | **187375.16 µs** | +0.5% | +926.16 µs | +101.05 µs |
| `varlen mixed` (3 segments 4/8/2) | 53.72 µs | 34.35 µs (one piece, still 4 stages) | — | +56.4% | +19.36 µs | same stage count, no such difference |

`kda single` with N=1 has only 1 piece. A and B are the same work list (153.81 vs 152.54 µs, a 0.8% difference). That itself is a self-check: the difference between the two groups must disappear before the difference can be attributed to chain splitting.

Both `varlen mixed` groups keep the 4 dispatches of plan + three piece stages, so the entire 19.36 µs is the cost of handoff and the flag protocol. It is unrelated to the stage floor.

### 3.2 Taken apart: state copy, barrier, stage scheduling

`experiments/seq_handoff_probe.py` measures these items alone with the same `host_piece_handoff.metal` and an empty-stage pipeline (`not_a_candidate=true`). GPU time is the median of `iters=100` inside the same command buffer.

| Item | Archived measurement this time | Note |
| --- | ---: | --- |
| One extra empty stage (slope from 1→4 stages) | −0.2 µs (not resolvable) | An empty kernel of 8 threadgroups is far smaller than one command-buffer submit. The GPU timestamp measures the encoder gap. This side can only show that "an empty stage is not worth measuring alone." It cannot be used as the floor |
| `kda small` one stage vs three stages, same work | 40.61 → 48.91 µs GPU | Each extra stage ≈ 4.2 µs (including 14 buffer parameters and the barrier) |
| `kda small` three pieces vs one piece, same three stages | 48.91 → 62.51 µs GPU | Chain splitting itself +13.6 µs |
| `kda paper` one stage vs three stages | 186787.82 → 186969.63 µs GPU | Each extra stage ≈ 91 µs (0.049%) |
| `kda paper` three pieces vs one piece | 186969.63 → 187869.45 µs GPU | Chain splitting +900 µs, 0.48% |
| State write+read D=64, 8 heads (128 KiB ×2) | +64.6 µs (8 threads) | 4.1 GB/s: one thread moves one 16 KiB state; latency bound |
| The same bytes, 2048 threads | **+0.42 µs** | 630 GB/s |
| State write+read D=8, 2 heads (512 B ×2) | +1.6 µs (2 threads) | Same reason |

Each number is the median of 5 repeats. The spans are also in the archive: `small` one stage 39.7–41.0, one piece 42.9–50.5, three pieces 60.6–64.1 µs; each of the three `paper` groups spans < 0.15%; D=64 narrow copy 54.1–149.6 µs (wide copy 1.99–2.02). On small shapes the encoder and the timing granularity take a large share, so absolute values are only a decomposition reference. The direction (three pieces slowest, wide copy near zero) holds in every repeat.

The last group is the **width effect of the copy itself**: the same 128 KiB of state takes tens of microseconds with 8 threads and is below the noise with 2048 threads. The existing fixture has one thread per head. At a cross-stage handoff that one thread serially moves the whole `D×D` block, so this item is genuinely expensive on that fixture.

**It cannot explain the whole chain-splitting cost.** The chain-splitting cost on `paper` is 926 µs, while a pure round trip of 512 KiB is only about 129 µs even at the 4 GB/s the probe measured, a factor of 7. The 26.05 µs on `small` is likewise an order of magnitude above a pure-copy model of about 1–3 µs. The remaining headroom comes from each stage's prologue (rereading `A_log`/`dt_bias`, reloading and initializing `state[D*D]`), the per-token access cost after `paper`'s thread-local state of `D*D = 4096` spills to device memory, and the fixed overhead of each stage. This phase **did not** finish decomposing that remainder, so the only claim is that "copy width is one measurable lever." The claim is not that "chain-splitting cost is copy cost."

So "SEQ is expensive" is not the same statement as "the protocol is expensive," and it also cannot be reduced to "just widen the copy." To actually bring this cost down, first decompose the prologue and the thread-local state above, then decide which part of the recurrence kernel to change. Changing which buffer owns the state does not change any of those items.

### 3.3 Role and cost of the Host Program

The `kda` planner is the candidate's own native64 C99 Host Program, with `input_dependent=true / preprocesses_inputs=true / inside_timing=true`, so it is inside the candidate timing boundary. Steady-state time recorded by the harness:

| Size | Host wall (inside the timing window, range across the three groups) | Range across the three groups |
| --- | ---: | ---: |
| `kda single` | 6.96 – 7.08 µs | 0.13 µs |
| `kda small` | 7.42 – 7.63 µs | 0.21 µs |
| `kda paper` | 21.35 – 22.08 µs | 0.73 µs |

That is: **whether the chain is split barely affects Host cost** (the planner loops at most 3 times and writes 6 u32s). Host cost is mostly reading mapped inputs and checking the ABI. It is higher on `paper` because each of the 4 `[N,H,D]` fp16 inputs is 2 MiB. The first call has an extra one-time cost of about 320 µs (see the first correctness entry of host_runs). That is checking and table building, not steady-state scheduling.

### 3.4 State capacity grows with shape

Capacity comes from the OpSpec. The candidate does not choose it:

| Instance | Chain count | State per chain | Capacity (state count / bytes) | Actually written when fully split | Unused states |
| --- | ---: | ---: | --- | ---: | ---: |
| `kda:single` | 2 | 256 B | 4 / 1024 B | 0 | 4 |
| `kda:small` | 2 | 256 B | 4 / 1024 B | 4 | 0 |
| `kda:tail` | 2 | 256 B | 4 / 1024 B | 4 | 0 |
| `kda:paper` | 8 | 16 KiB | 16 / 262144 B | 16 | 0 |
| `varlen_kda:fixed` | 2 | 256 B | 4 / 1024 B | 4 | 0 |
| `varlen_kda:mixed` | 6 | 256 B | 12 / 3072 B | 10 | 2 |
| `varlen_kda:uniform` | 4 | 256 B | 8 / 2048 B | 8 | 0 |
| `varlen_kda:capacity` | 8 | 256 B | 16 / 4096 B | 16 | 0 |

The two "unused" rows are not typesetting errors. `kda:single` has only 1 token on the chain, `min(3,1)=1`, so **not a single handoff slot is written**. In `varlen_kda:mixed` a segment of length 2 needs only 2 pieces, so its second slot stays empty.

## 4. Safety: passing on normal inputs is not enough

`tests/backends/metal/test_seq_state_handoff_gpu.py` runs 27 nodes on real Metal. Positive cases cover every registered case (`kda`'s three: `normal`/`wide_range`/`outlier`; `varlen_kda`'s nine L1 cases, including `zero_length`, `max_handoff_stress`, and `chunk_boundary`). Every case goes through the harness's three initial-value rounds (out1/out3 poisoned, out2 cleared).

Negative cases, in the harness check order:

| Negative case | Construction | Verdict |
| --- | --- | --- |
| Middle/last piece continues from `initial_state` | Change the handoff read to `initial_state` | `incorrect` |
| Middle/last piece continues from zero | Change it to `0.0f` | `incorrect` |
| State **partially written** (last row omitted) | store loop `vi + 1u < D` | `unsafe` / `incorrect` (the row that is read changes with the trial's initial value) |
| **Stale handoff state** | piece 0 plants `initial_state + 0.5` into slot 1; piece 1 skips the store for the whole segment | Rejected; error 4232.65 changes with the planted offset (0.25 → 2995.36), proving the last piece really read those bytes; the control that only plants and does not skip is `ok` |
| consumer-first (swap stage 0/1) | Candidate geometry stage order | `incorrect` / `unsafe` |
| One stage missing while still three pieces | Geometry keeps only 2 stages | `unsafe`: nobody writes `final_state` |
| More pieces published than stages dispatched | `item_counts = 4` | `unsafe`: the fixture's own `published > 3` guard makes every stage return immediately, and nobody writes `final_state` |
| **Work list out of bounds** | The planner publishes 4 pieces and writes 8 u32s, above capacity 6 | Rejected; the reason includes `guard sentinel` |
| `final_state` partially written | Last row not written | `unsafe` |

The `varlen_kda` side also has existing nodes that pin the flag protocol (READY not published, flag not cleared, a slot shared across chains, a flag that depends on zero initialization, the three control experiments of stale READY + stale state, and an empty sequence that does not advance state) and a byte-for-byte diff of the device work list against the NPU adapter. This phase reran them as they were.

### 4.1 `out1/out2/out3` and fresh

Every positive case runs three initial-value rounds, with `safety.ok=true` and empty `nondeterminism`. The result does not depend on the output's initial value or on `read_write` state, and read-only inputs were not modified. All eight measured groups received fresh confirmation: identity `match`, `status=confirmed`. The fresh seed is derived from P2-I's public master key. None of them is search seed 7. The fresh subject is in `evidence/confirmations.json`.

Note that `tasks/kda` **has no `ieee` case** (its `reference.py` generates only `normal`/`wide_range`/`outlier`). This phase did not add one: adding a case to the task would move the task-contract identity, which belongs to another phase. So "every declared case" on this task is those three. No gate was relaxed.

## 5. Should SEQ get a new ScratchSpec

The answer is **no.** The reason has to be stated precisely, because the first draft got one sentence wrong here. That record is kept below.

**Where the first draft was wrong (withdrawn).** The first draft said "causal state is naturally `read_write`, so `uninitialized_poison` cannot hold it." Independent review gave a counterexample, and this phase reproduced it: change the state to **two ping-pong buffers** (stage 0 writes `state_a`, stage 1 reads `state_a` and writes `state_b`, stage 2 reads `state_b`), declare both `uninitialized_poison`, and `preflight_submission` returns **True**. The rule "the first use of each buffer must be a write" can be satisfied. The protocol **can** express one causal-state handoff. That first-draft sentence was wrong and has been removed from the code assertions, from this document, and from `AGENTS.md`.

The four reasons now:

1. **There is no performance to trade.** Putting the same bytes in the OpSpec workspace or in candidate scratch does not change the dispatch count, the barrier count, or the state size. The A/B in §3.1 already measured the chain-splitting cost. It comes from "how many segments were cut" and "who moves the state." It does not depend on which buffer owns the bytes.
2. **A shape that can satisfy both the strict poison rule and a causal handoff has to rebuild the state layout, and it saves nothing.** A single buffer that both "receives" and "hands off" has a first use that is necessarily `read_write`, and the lifecycle rejects it directly (the real message is below). The ping-pong shape is legal, but it **does not change the total bytes**: two `H*D*D` fp32 buffers add up to exactly the declared `2*H*D*D` capacity (128 KiB each on `paper`, 256 KiB total = the workspace's 262144 B). There is neither a storage penalty nor a traffic benefit. There is only one extra kernel parameter and a different slot layout.

   ```text
   execution_geometry.scratch: uninitialized_poison scratch 'chain_state' is first used as
   read_write; the first active stage must bind it write-only so a later stage cannot read an
   unwritten value
   ```
3. **`device_zero` only pays one extra clear inside the timing window, and it does not buy a probe.** It is not stricter than workspace: correctness still poisons out1/out3 and clears out2 for `device_zero` scratch, while the residue / full-round probes are given only to `uninitialized_poison`. This route has neither a performance benefit nor a validation benefit. (This phase did not measure its timing cost: like the ping-pong shape, it was blocked first by the worker defect below.)
4. **OpSpec workspace writes the capacity into the ABI, which is stronger than a candidate choosing it.** The harness can therefore independently compute how large `handoff_states` is, check bounds, and build a comparison for `final_state`/`read_write` on the reference side. Moving it to scratch would demote "a chain has at most 3 segments, and each segment's state is this large" from a contract fact to a candidate declaration.

### 5.1 The limitation at the time: bundle + Host Program + scratch could not run in P2-Q

Both the ping-pong shape and the `device_zero` shape pass preflight (the single-buffer `read_write` shape does not even pass preflight), but the first two both stopped in the same place when P2-Q actually evaluated them:

```text
v2 worker failed: TaskContractError: the lifecycle was registered for a different resolved geometry
```

The root cause at the time was that `tcenv/v2_worker.py::_lifecycle_from_document` dropped the `scratch` field when rebuilding `ResolvedGeometry`: `ResolvedGeometry.document()` writes that key when scratch is non-empty (`tcenv/track/geometry.py`), so the geometry document frozen by the control machine was not equal to the one rebuilt by the worker, and the identity comparison in `tcenv/taskcontract/runner.py` failed. `msl-single` (the path conv2d takes, with no Host Program and no lifecycle comparison) is unaffected, which is why P2-I's conv2d scratch can run.

This was not a decision basis for this phase, but it meant that at the time **any** `msl-bundle + Host Program + scratch` candidate could not be evaluated, including the ping-pong form of SEQ. P2-R made the worker restore `scratch` from the frozen document, so this path can be evaluated now. P2-Q did not change `tcenv/v2_worker.py` in this phase: the estimate was that it would move the 79-file closure and invalidate the digests already registered for P2-N/O/P, so it was only recorded and left to a later phase. The real outcomes of both shapes are in `evidence/seq-handoff-scratch-attempt.json`.

## 6. Adopted route

**Keep the existing implementation:** `handoff_states` / `work_list` / `item_counts` remain OpSpec workspace. Multiple stages are still ordered by a serial encoder + buffer barrier. The candidate still owns the split and the stage order. The Host Program is still the only role that can read this call's inputs and write the work list. This phase did not change any ABI, did not change the prompt surface, did not re-sign trust, and did not touch the six RPCs / field numbers / HMAC / BlobChannel.

When it is worth reconsidering SEQ:

- the task shape makes the grid far smaller than the core count, **and** multiple pieces of the same chain can actually run concurrently (that needs a new synchronization primitive; scratch cannot solve it);
- or first split apart the undecomposed remainder in §3.2 (per-stage prologue, spilled thread-local state), then judge whether the recurrence kernel should move state with more threads;
  looking only at the copy, widening it can bring handoff down into the noise, but on the archive it explains only a small part of the chain-splitting cost;
- neither of those is something "change the buffer declaration" can do.

## 7. Reproduction

```bash
# 三组测量 + 八次 fresh confirmation + scratch 尝试 + probe + 决策（约 15 分钟 GPU）
uv run python -m tests.backends.metal.seq_handoff_record

# 只重算某一项
uv run python -m tests.backends.metal.seq_handoff_record --measurements
uv run python -m tests.backends.metal.seq_handoff_record --decision
uv run python -m experiments.seq_handoff_probe

# 验收
# P2-Q/verify.py 已移出工作区。恢复命令：git checkout 8b648df70cda1d46e725fc0c19f03f31103e2880 -- tests/support/golden/shared/shape-portfolio-阶段验收/P2-Q
uv run pytest -q -n 0 tests/shared/test_seq_handoff_decision.py
uv run pytest -q -n 0 -m gpu tests/backends/metal/test_seq_state_handoff_gpu.py
```

## 8. Remaining limits

- Every number covers only the registered shapes, fp16, and this Apple M4 Max. A single chain of `kda:paper` is still a one-thread recurrence (on the order of 186 ms), so the "0.5%" on `paper` only says that handoff is small relative to one slow recurrence. It cannot be extrapolated into "SEQ is cheap on paper."
- `tasks/kda` has no `ieee` case. Behavior on non-finite inputs is not in this phase's contract evidence. `mamba2_chunk_scan` has `ieee` (injected into `states`), but it does not use SEQ, so it cannot stand in.
- The barrier cost of an empty stage is **not resolvable** on this machine (slope ±0.2 µs, even negative): an empty kernel of 8 threadgroups is smaller than one command-buffer submit, and the GPU timestamp measures the encoder gap. §3.2 therefore measures the stage floor with "same work, one stage versus three stages." The empty-stage side is kept only as a record that that route does not work.
- There is still cross-run noise among the three groups' full runs. This phase takes the median of 3 independent full runs and requires cv < 6%, but it did not do same-round pairing. The same-round pairing evidence is the probe's same-process group (§3.2). The two agree in direction and differ in magnitude (harness end to end includes parameter encoding for every stage).
- The `capacity` / L2 size of `varlen_kda` was not included in the SEQ ablation. Only L1 `mixed` was.
- No real NPU was run. Qingwei still has only a simulator (`simulated=true`, `publication_allowed=false`).

## 9. Summary: when recomputation beats storage and communication

Storage and communication are not necessarily the only bottleneck, but they often decide whether reuse pays. When choosing an algorithm, compare the total cost of the two paths, rather than which name, "reuse" or "recompute," sounds more advanced:

```text
重算成本
    vs
中间结果写入 + 读取 + 同步 + 额外 stage + 存储占用 + 调度成本
```

When recomputation is cheaper, recompute. Externalize an intermediate only when the repeated work saved by reuse exceeds the whole storage and communication cost. What can stay in registers or threadgroup memory should be reused on chip first. Global scratch must have a large enough real reuse benefit.

Positive and negative examples in this project:

| Scene | Conclusion | Reason |
| --- | --- | --- |
| `gemm_silu` | REG recompute/fusion is better | The intermediate is used once; a global write and read does not reduce any computation |
| `bitdelta_gemm` | Unpacking in place inside the tile is better | Expanding the weights reduces repeated decode, but the expanded traffic, the producer stage, and the barrier cost more |
| `conv2d small` | Recomputing U in one stage is better | Two-stage launch and synchronization already exceed the total MLX time |
| `GEMM Split-K` | Not splitting is better | Output parallelism is already enough or already near the roofline; partial write/read and the reduction have no benefit |
| `KDA / varlen SEQ` | Do not add a ScratchSpec for the sake of uniformity | Splitting a chain across serial stages adds no concurrency; handoff and scheduling are pure expenditure |
| `conv2d paper` | **Global U reuse succeeded** | The same U is shared by 6272 output tiles. The repeated transform that is saved exceeds the global traffic. Fresh 617.29 µs versus recompute 1474.42 µs, 2.3885× faster |

So the final principle is that storage and communication are not automatically the bottleneck, and a cache is not automatically faster. **Find real reuse first, then compare the full cost. Recompute when there is no net benefit. Store only when there is a clear reuse benefit.**
