[English](中间结果复用与Scratch Workspace.en.md) | [简体中文](中间结果复用与Scratch Workspace.md)

# Intermediate-result reuse and Scratch Workspace

A candidate may write one device buffer inside a single launch, for a later stage to read again. That buffer is called scratch. It is not a workspace tensor in OpSpec, and it does not enter the reference inputs. The harness owns capacity, lifetime, the timing boundary, and identity. The algorithm, the tiling, and whether to use scratch are still decided by the candidate itself.

The authoritative implementation is in `tcenv/scratch/`. Metal parsing, binding, and timing are in `tcenv/backends/metal/`. The main body records the contract accepted in Plan 1 / P2-I. For the later prompt-surface change see [scratch-prompt-epoch.en.md](scratch-prompt-epoch.en.md); for current status and live anchors see [AGENTS.md](../../AGENTS.md) and `tests/support/live_anchors.json`. NPU remains offline simulation only.

## One-screen guide: what scratch is and how reuse stays safe

**Scratch** is a device temporary buffer declared by a candidate to pass an intermediate between stages of one call. It is not a task input or output, and it cannot hide work that belongs inside timing inside `prepare`.

| Term | Plain-language meaning | Boundary to remember |
| --- | --- | --- |
| OpSpec workspace | A named work tensor declared by the task contract | Capacity enters the task ABI; this is a different layer from candidate scratch |
| stage | One ordered phase in a candidate execution | Serial encoding and barriers establish ordering between phases |
| producer / consumer | The stage writing the intermediate / the stage reading it | Both must do their work every round rather than consume the previous round's residue |
| poison | Deliberate bit patterns used to catch missed writes or stale-value dependence | Never a valid input on which a candidate may rely |
| guard band | Extra protected memory on either side of a buffer | A change indicates an out-of-bounds write |
| `init_policy` | How scratch is initialized at the start of every round | Poison, clear inside timing, or Host write |
| fresh confirmation | Independent remeasurement with a fresh seed | Separate from both the search best and a publication claim |

```mermaid
flowchart TD
  spec["candidate declares ScratchSpec<br/>the candidate still owns algorithm and tiling"] --> precheck["precompile checks<br/>capacity, names, write-first use, Host Program"]
  precheck -->|invalid| reject["refuse before compilation or timing"]
  precheck -->|valid| init["initialize scratch each round<br/>poison / device_zero / host_written"]
  init --> producer["producer stage writes the intermediate"]
  producer --> barrier["barrier in the same command buffer"]
  barrier --> consumer["consumer stage reads it<br/>output goes to independent y"]
  consumer --> probe["coverage probes after correctness and benchmark<br/>catch missed writes, stale values, overflow, input modification"]
  probe --> identity["scratch enters geometry and artifact identity"]
  identity --> compare["compare recompute and reuse under one protocol<br/>do not externalize without a net gain"]
```

## Where the problem comes from

Winograd `F(m×m, 3×3)` for conv2d first turns each filter into `U = G g Gᵀ`, then computes `V = Bᵀ d B` for each output tile, and finally `Y = Aᵀ (U ⊙ V) A`. `U` depends only on the weights. The `U` of the same `(c, oc)` is reused by every output tile.

If every tile recomputes `U` from `w`, what is repeated is the same transform. If `U` is written into a global buffer and read back, the compute that is saved must cover this extra traffic. The paper shape is `N=32, H=W=56, C=64, OC=128, KH=KW=3, OH=OW=54`. The `U` of `F(2×2)` is `16×C×OC` fp32 values, 524288 bytes in total. `F(4×4)` is `36×C×OC` fp32 values, 1179648 bytes in total. The remainder of `OH=OW=54` modulo 4 is 2. The tail tile transforms a zero-padded input. It is not another algorithm.

Borrowing the output `y` as an intermediate buffer stacks the result and the temporary value on the same piece of memory. Old state, a missed write, and an out-of-bounds write all become correctness accidents. Computing `U` only once in prepare, and letting later timing iterations read it directly, moves the candidate's work outside the timing window.

## When to reuse

First see whether the intermediate result can stay in registers or on-chip memory, and whether other execution units do not have to compute it again.

| Class | Data dependence | Storage | Example at this stage |
| --- | --- | --- | --- |
| `REG` | One execution unit can use it up internally | Registers or threadgroup, zero global scratch | Fused operators. This stage has no new empirical result |
| `SHARED` | Many tiles read the same input or weight transform | Global scratch. One producer finishes writing each round. After a barrier, multiple consumers are read-only | `U` of conv2d |
| `SPLIT` | Output parallelism is not enough. The reduction dimension has to be cut and then merged | One scratch per slice, then a final reduction | Split-K / Split-KV. This stage has no new empirical result |
| `SEQ` | A sequence or a time step must pass state in causal order | The candidate's own handoff buffer. Stages are serial. A barrier establishes the order | piece handoff of `varlen_kda` |

Net benefit is compared only under the same protocol: producer time + consumer time + scratch traffic, against the time of "each consumer recomputes it itself." When scratch is larger, or the consumer still dominates the total time, reuse can be slower. The naive conv2d kernel below is that result. A predicted number of microseconds is not a completion condition.

## Fields

The fields of `ScratchSpec` are a closed set:

| Field | Meaning |
| --- | --- |
| `name` | A C/MSL identifier. It cannot share a name with an OpSpec tensor, a symbol, attrs, a stage's `derived_scalars`, or another scratch |
| `dtype` | A scalar type already registered in the repository, for example `fp32` |
| `size_terms` | An integer expression of `tcenv/track/expr.py`. `F(4×4)` is written `36*C*OC`. After evaluation it is multiplied by the byte size of `dtype` |
| `init_policy` | One of `uninitialized_poison`, `device_zero`, `host_written` |

The target ceilings sit in `TargetAbiLimits`: `max_scratch_buffers` defaults to 8. `max_total_scratch_bytes` is 67108864 on `apple-m4-max`. These two keys do not enter the ABI `document()`, and they do not enter `target_generation_digest`, so the old target fingerprint and the P4 simulation replay keep their original bytes. Over the limit, the CPU precheck gives `GeometryError`.

`msl-single` writes this in `/* taic-launch */`:

```text
scratch uwin fp32 36*C*OC
launch conv2d_wgrid grid=128,1,1 threads=64,1,1 scratch=uwin:write
launch conv2d_kernel grid=12544,1,1 threads=64,1,1 scratch=uwin:read
```

`zero` means `device_zero`. `host` means `host_written`. Writing neither is `uninitialized_poison`. `msl-bundle` puts the same specification in the optional top-level key `scratch` of `execution_geometry.json`. When the key is absent, the geometry document is identical key by key to the document before the change. An explicit empty array disappears at canonicalization. The old file itself does not have this key.

An OpSpec workspace is still a named tensor in the task contract. Its capacity enters the ABI. Scratch is part of the candidate geometry. Its capacity enters geometry identity. The same physical buffer cannot be reported as both workspace and scratch. The bytes are counted only once.

## Lifetime

`check_scratch_lifecycle` does these checks before compile:

1. The buffer count and the total bytes do not exceed the target ceiling.
2. The name does not collide with a reserved name, a workspace, or another scratch. Borrowing the output `y` lands on this item.
3. `host_written` requires the candidate to really have a Host Program. Without a host entry it is refused.
4. Every name a stage references must be in the specification.
5. The first activating use of `uninitialized_poison` must declare `access=write`. A read first, or a first use that is `read_write`, is refused.
6. Scratch that no activating stage uses is refused.

## Five stages of borrowing y

Borrowing the output `y` as `U` walks five steps. Each step competes with the real output for the same buffer:

1. The producer writes the transformed weights into `y`. At this moment `y` is not yet the convolution result.
2. The consumer reads this region of `y` as `U`. This is a RAW of the producer in the same iteration, but what is read is the output tensor.
3. The consumer writes the convolution result back to `y`, covering the `U` just written. This is a WAW on the same buffer, and it is also a WAR of step 2.
4. If the next timing iteration does not recompute, what is read is the output left by the previous round, not this round's `U`.
5. The final `y` that evaluation wants and the intermediate `U` can no longer be distinguished. A missed write of `U` is disguised as written by the next round's output.

These five steps stop before compile. When a scratch name collides with the output tensor `y`, an input tensor, a symbol, or a workspace, `resolve_geometry` reports `GeometryError`, matching `collides`. The harness does not make another alias for `y`, and it does not turn the output slot into a reusable intermediate texture.

A legal producer/consumer uses an independent scratch. It does not borrow `y`:

```text
iteration i
  poison / device_zero / host_written     initial value for this round, scratch only
           |
           v
  stage 0  producer  write U              write side of RAW
           |  barrier: buffer, plus texture when a texture is present
           v
  stage 1  consumer  read U, write y      read side of RAW; y is a separate buffer
           |
           v
iteration i+1
  a new scratch buffer or a rewrite on the same rotation group
  do not read the U left by iteration i
```

Dependences:

| Relation | What it is on this path | The actual refusal point |
| --- | --- | --- |
| RAW | Stage 1 reads the `U` that stage 0 just wrote | The barrier between the two stages must cover the storage that was written. When there is only a buffer, it is a buffer barrier. When scratch is a texture, the barrier covers both the buffer and the texture. A read before a write is refused before compile, matching `first used as read` |
| WAW | Two stages in the same round both write the same scratch. The later write covers the earlier write | The first `uninitialized_poison` must be declared and reflected as `write`. A device pointer reflected as `readwrite` is refused. It cannot be rewritten as `write` |
| WAR | A later stage writes, and an earlier stage has already read the same buffer. When `y` is borrowed, the output and `U` cover each other | A name collision with `y` is refused directly. A partial write whose three rounds agree but whose numbers are wrong is judged `incorrect`. A producer that sees a sentinel and skips later elements leaves unmodified words across the whole probe. Both correctness and benchmark refuse |

On this machine, a non-const `device float*` reflects `readwrite` even when it is only stored. `texture2d<float, access::write>` reflects `write`. `access::read` reflects `read`. So the first use of `uninitialized_poison` must satisfy both: the geometry declares `write`, and the reflection is exactly `write`. Declaring `write` but reflecting `readwrite` is refused. Scanning the source cannot rewrite `readwrite` into `write`. A legal conv2d producer uses a write texture. The consumer uses a read texture. The texture keeps one extra full row. The first texel of that row lands on the tail guard band, so going one element out of bounds still changes `0xCD`. A buffer write of `device_zero` and `host_written` still accepts a reflection of `write` or `readwrite`, because that write-only reflection constrains only the first use of poison.

Three initial values:

| Policy | Who writes | Timing window |
| --- | --- | --- |
| `uninitialized_poison` | The producer covers every element on every timing iteration | Benchmark does not insert a clear. When every argument is a buffer, or one more constrained fp32 scratch texture is added, an empty fill takes `native_batch`. When there is no texture the barrier covers only the buffer. When there is a texture the same barrier covers both the buffer and the texture. Correctness fills out1/out3 with poison and out2 with zero |
| `device_zero` | A fill inside the timing command buffer, before that round's stages | The clear is counted in the candidate's time. A free clear in prepare does not hold |
| `host_written` | The candidate Host Program really executes. Only a return of 0 submits the span, and only then is there a dispatch | A non-zero return fails. It does not leave a span, and it does not launch a stage. Both `evaluate_task` and the portfolio precheck must carry whether the candidate really has a Host Program |

Correctness and safety share one run. An output that changes with the poison/zero initial value, that changes an input, or that crosses the guard band, is recorded as `unsafe`. Three rounds that agree with each other but disagree with the reference are recorded as `incorrect`. The three negative cases of conv2d are archived in this order in `tests/backends/metal/test_conv2d_scratch_gpu.py`:

- Stage 0 returns directly on the last OC. The `U` of out1/out3 keeps `0xFF`, out2 keeps 0, and `y` changes with them. The report is `unsafe`, because the result depends on the initial value of the write output. The plan text of M2 wrote this case as `incorrect` under quick. The actual order of evaluation looks at safety first: if the result changes with the initial value it stops at `unsafe`. It is not rejudged in order to match a word in the plan. The safety gate stays as it was. This case is not relaxed into `incorrect`.
- The last element of every `U` is written as 0. The three rounds agree. The numbers are wrong. The report is `incorrect`.
- One extra float is written at the end of `uwin`. The guard band `0xCD` catches it. The report is `unsafe`.

The legal two-stage kernels of `F(2×2)` and `F(4×4)` are `ok` on all six paper cases `normal / wide_range / large / tiny / outlier / ieee`, including image 0, image 31, and the tail of `54 = 13×4+2`. When an input or a transform is non-finite, that tile switches to direct convolution. When `U` itself is non-finite, a missed write is not filled in from `w` into a correct answer.

## Recompute every round

The timing loop launches every activating stage on every iteration. Encoding a stage only says the command was submitted. It does not say the intermediate result was regenerated.

After timing ends, `uninitialized_poison` still has to pass two probes. Quick mode also runs the same pair when correctness has all passed and safety and nondeterminism are both empty, so a bad kernel that only runs correctness cannot hide. A result that is already `incorrect` or `unsafe` is not probed again, so that a missed write of the last element and an out-of-bounds write are not rejudged into another status.

1. The residue probe leaves word 0, paints every later 4-byte word as a mutually distinct signaling NaN, and launches one more round. A producer that sees a sentinel in scratch and skips later compute leaves these words as probe poison. A quiet NaN after arithmetic quieting differs bit by bit from the probe, so a NaN written by an IEEE input is not treated as unwritten.
2. The full-round probe replays by the iteration count of this round's timing, at least two rounds. Each round paints every word, including word 0, with a signaling NaN unique to that round, and then requires every word to change. An empty write and a partial write both leave probe poison.

Each probe launches the candidate stages again. After all probes finish, correctness calls `safety_violations()` again on the argset the probes used, including the guard and read-only inputs. A new violation is recorded as `unsafe`. After the probes, benchmark calls the unreplaced `safety_violations()` on every rotation group, and keeps the result of `guard_violations()` and the covering probe. The read-only input comparison is against the `_read_snapshot` written by `load_initial`, not against bytes temporarily copied before and after the probe. If a timing launch has already changed `x`/`w`, and the probe itself no longer writes those two inputs, the bytes before and after are the same, and it must still report `input was modified by the kernel`. Do not retake this snapshot after the probe. The timing samples have already been taken. This check does not enter the median. A stage that writes through the tail guard band only when it sees the residue probe's NaN leaves the guard band of an ordinary round intact. Putting the check in front of the probe would report it as `ok`.

A buffer shorter than 8 bytes has no tail that can be hidden. The residue probe has no word to check. The full-round probe still requires that one word to change. The probes run after the timing median has been taken, and they do not rewrite a `workspace_probe` that has already been taken off. `device_zero` and `host_written` do not participate in these two probes.

Each rotation group has its own `GuardedBuffer`. Groups do not share the same `uwin`. The CPU negative cases are in `tests/backends/metal/test_candidate_scratch_cpu.py`: a lazy sentinel is refused on both correctness and benchmark. A stage that writes through the tail guard band only when the residue probe appears is likewise refused on both paths. When an ordinary timing launch changes `x`/`w` and the covering probe does not write those two inputs, both rotation groups report that a read-only input was changed. A fake kernel that rewrites the whole span every time, and does not touch the guard band or the read-only inputs, passes.

The fill of `device_zero` stays inside the timing command buffer. `host_written` goes through a real native64 Host Program. Only a return of 0 submits the bytes to the device.

## Identity chain

Empty scratch does not appear in the document. So the canonical bytes of a single kernel, a bundle, TileLang, and an existing geometry, `GeometryPair.identity`, the bundle digest, the artifact digest, and the native digest keep their original values. The proof is in `tests/shared/test_scratch_spec.py`. The historical manifest files of P2-0, P2-H, P2-G, P3, and P4 were not rewritten.

Non-empty scratch enters every link below. Changing one field yields another digest. An old cache cannot hit:

1. `ExecutionGeometry.document()` writes `scratch` when scratch is non-empty.
2. `resolve_geometry` does the lifetime check. The result goes into `ResolvedGeometry`.
3. `GeometryPair.candidate_resolution` saves this resolved geometry. `GeometryPair.identity` covers it.
4. `CanonicalBundle.bundle_digest` covers the geometry document.
5. `attach_execution_geometry` recomputes `artifact_set_digest`. `execution_geometry.sha256` of the native descriptor changes with it.

`dispatch_signature` appends the scratch names after the workspace names. When scratch is empty, this tuple is the same as before.

The task-pack closure therefore first went from 74 files to 76: `tcenv/scratch/__init__.py` and `tcenv/scratch/spec.py` were added. Production evaluation has to judge whether the candidate has a Host Program, so `tcenv/taskcontract/runner.py` imports `host_tiling_entry`. The closure then takes in `tcenv/hostprogram/delivery.py`, `errors.py`, and `precheck.py`, becoming 79 files. After `tcenv/evaluate.py` writes the fused GPU median of the selected timing into `candidate_gpu_us_median`, the file count is still 79, and the digest becomes `5512395852ea7608a6075e2b6b45dca9bd85f112210af336cf6f8f77f5fd811f`. The P2-H verifier still pins 74 and its own parent HEAD. Rerunning it on this tree stops at closure drift. That is the same kind of decision as P2-F keeping the start-surface anchor. The new epoch P2-I has left the workspace (the files the tests still resolve are in `tests/support/golden/shared/acceptance-epochs/fixtures/p2i`. The restore command is `git checkout 8b648df70cda1d46e725fc0c19f03f31103e2880 -- tests/support/golden/shared/shape-portfolio-阶段验收/P2-I`), epoch `p2-i-scratch-1`, parent HEAD `72a9c3a08986b51a366bfc489e34038b5983dec6`. `current_prompt_sha1` is still `27e2bd2c2dfe3c009b065e1e83c9e2051bed9381fce79aa36b92618c2ac0fe3c`. The prompt surface, `experience.md`, and the six RPCs / field numbers / HMAC / BlobChannel were not changed. The above are the anchors of P2-I at that time. The current values follow `tests/support/live_anchors.json`: 78 files, `99acb3a63f4abceabd73ad80ef457f1a1eb7ed02e740dec95756b7497269a8c9` (the closure: the set of production files covered by this task-pack digest), prompt `25d2e428b91c105179599871da05fd811647a9d2764fa944381504f859859364`.

At search start, `msl-bundle` does not yet have a candidate. Scratch is unknown. A problem with no workspace is still refused. After projection and evaluation see the candidate geometry, either an OpSpec-declared workspace or a non-empty candidate scratch is enough to allow the bundle. An empty shell where both are empty continues to be refused.

## Metal and NPU

The production path is Apple GPU / MSL. Both channels are connected: the launch block of `msl-single`, and the geometry document of `msl-bundle`. The Qingwei NPU still has only a simulator, `simulated=true`, `publication_allowed=false`. This stage did not change NPU simulation code, and it did not run a real NPU. Whether the same `ScratchSpec` can later be mapped into the simulation protocol is left to a separate plan.

## What is borrowed from KDA / CAKE2

Only the boundary can be borrowed:

- The candidate owns the algorithm, the tiling, and the stage order. The harness does not build in a Winograd or KDA scheduler.
- Between stages, serial encoding plus a barrier establishes read/write order. When there is only a buffer, the scope is the buffer. A scratch texture adds the texture on the same barrier. There is no spin between threadgroups.
- A Host Program submits only when it returns 0. `host_written` follows this.
- A shape portfolio is still the candidate's ShapePlanner plus an independent fallback. What scratch changes is variant identity. It does not change "an uncovered point goes to fallback."

What is not copied:

- The work list, `handoff_states`, and `handoff_flags` of `varlen_kda` solve the causal state of a variable-length sequence. The `U` of conv2d is a weight transform inside the same round. It does not answer segmentation, capacity, or continuous batching. The variable-length contract still follows [varlen支持计划.md](varlen支持计划.md).
- The multi-stage bundle example of KDA is in [fixed-kda-bundle示例.md](fixed-kda-bundle示例.md). The handoff workspace of that example is the task's own OpSpec workspace. It is not the candidate scratch of this document.
- CAKE2's Host Tiling and TilingKey are not moved in wholesale. The comparison is written in [KDA-CAKE2-与ShapeForge的ABI设计深度对比.md](../可信harness/KDA-CAKE2-与ShapeForge的ABI设计深度对比.md), [KDA-CAKE2-与ShapeForge的Host调度成本对比.md](../可信harness/KDA-CAKE2-与ShapeForge的Host调度成本对比.md), and [KDA-CAKE2-与ShapeForge的多Track交付对比.md](../可信harness/KDA-CAKE2-与ShapeForge的多Track交付对比.md). Scratch only adds one device buffer owned by the candidate. It does not add a second tiling primary key.

## Practices that do not enter the contract

| Practice | Where it breaks | The refusal point now |
| --- | --- | --- |
| Borrowing the output `y` as scratch | The result and the temporary value stack together. A missed write looks like correctness noise | The name collides with the result tensor. The precheck refuses |
| Computing `U` only once in prepare, or skipping after the first round writes a sentinel | The producer time stays outside the window. Spot-checking one changed byte does not show it | The residue probe plus full-round poisoning after correctness and benchmark. Leaving probe poison, or writing through the guard band or changing a read-only input while the probe runs, is a refusal. A read-only input changed during the timing stage is refused against the original snapshot even if the probe no longer writes it |
| Spinning across CTAs to wait for the previous block to finish writing | It can deadlock on the device. Metal evidence does not accept this wait | Between stages there is a barrier in the same command buffer: a pure buffer blocks only the buffer. When scratch is a texture it also blocks the texture |
| Writing a global intermediate matrix and reading it back in the same stage | One extra round trip, often slower than fusing in registers | The `REG` path does not allocate scratch. This stage does not treat this writing style as a speedup |
| Allocating a large scratch even with no benefit | It occupies the quota, changes identity, and the consumer still dominates time | The quota ceiling refuses the excess. Whether there is a benefit is decided by an ablation under the same protocol. The harness does not delete a legal scratch for the candidate |

## P2-I and the conv2d measurement

The acceptance directory's `verify.py` and `manifest.sha256` left the workspace with P2-I. The restore command is `git checkout 8b648df70cda1d46e725fc0c19f03f31103e2880 -- tests/support/golden/shared/shape-portfolio-阶段验收/P2-I`. `verify.py` re-recorded, with the same public master key as P2-H, the 79-file closure, 14 default domain instances, and the per-launch evidence of softmax. The paired fresh median recorded at the time was 0.967099× to 1.012472×. `publication_allowed` stays false. The historical P2-H, P2-G, P2-F, P3, and P4 files were not changed.

### The first per-thread consumer: reuse was slower

All three conv2d groups go through `confirm_candidate`. The search seed is 7. The fresh seed is derived from this key and the problem face of that run. None of the three is 7. Paper, fp16, benchmark, reps 15. The first confirmation round is already `confirmed`. Identity is `match`. Each group's JSON keeps the full subject (`search_report`, `confirmation_report`, `identity`, `expected`). `verify.py` recomputes identity with `verify_subject_document`, and requires `candidate_sha256` to equal the regenerated source digest. The `candidate_gpu_us_median` of both search and confirmation is the fused GPU median inside the same command buffer. The verifier checks the digest and the subject item by item. The stage times in the table below are GPU clocks of the same kernel, the same grid, each on its own command buffer, the median of 5 `gpu_s/8`. They split stage 0 and stage 1. They are not the confirmation median. The confirmation median is still the harness wall clock. The `uwin` of the two-stage group is `texture2d<float, access::write/read>`, because a device pointer on this machine does not reflect `write`. The native encoder binds buffer slots and texture slots separately. The barrier covers both. The raw numbers are in [conv2d-ablation.json](../../tests/support/golden/shared/acceptance-epochs/fixtures/p2i/evidence/conv2d-ablation.json). The earlier version that kept only a hand-copied summary and dropped the subject stays in `conv2d-ablation-r1-summary.json`. It is not evidence for this table.

| Group | fresh seed | wall-clock median µs | fused GPU µs | cv | Torch-MPS µs | MLX µs | relative to Torch-MPS | stage0 GPU µs | stage1 GPU µs |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| Single-stage recompute of `U`, `F(2×2)` | 4067513467619784 | 17622.82 | 17576.44 | 0.00252 | 776.57 | 1012.81 | 0.04407 | — | 17450.17 |
| Two-stage scratch `F(2×2)` | 1220837283154464 | 19480.31 | 19425.36 | 0.03674 | 772.70 | 996.24 | 0.03967 | 5.69 | 19655.26 |
| Two-stage scratch `F(4×4)` | 2163249565235418 | 17473.25 | 17416.40 | 0.00605 | 771.26 | 978.03 | 0.04414 | 15.46 | 17304.52 |

All three groups are about 17–25 times slower than the Torch-MPS and MLX measured in the same run. The producer is about 6 to 15 microseconds. The consumer is the entire time. On this per-thread scalar kernel, writing `U` to global memory and reading it back is slower than each tile recomputing `U` itself. `F(4×4)` has fewer tiles. Its wall clock is below both `F(2×2)` groups, and it is still far slower than the vendor convolution. This is a record of mechanism acceptance and a same-protocol ablation. It is not a speedup publication, and it is not used to prove that "scratch is certainly faster."

The correctness chimney is in `tests/backends/metal/test_conv2d_scratch_gpu.py`. The comparison of the matrix form and direct convolution is in `tests/backends/metal/test_conv2d_winograd_cpu.py`.

### Switching to an MMA consumer: reuse has a benefit under the same lifetime

The negative result above applies only to the per-thread scalar consumer of that time. It cannot be used to conclude that "global U reuse certainly has no benefit." The same ScratchSpec lifetime was then kept, and the consumer was replaced by a historical interleaved-U layout `simdgroup_float8x8` F(4×4) implementation. All six paper cases (including IEEE and the three initial values) passed. The key correction is to detect a complete 6×6 input patch and a complete `K_TOTAL` filter, rather than depending on a global flag that out1/out3 poison would hit. The candidate fixture is `tests/support/golden/metal/fixtures/conv2d_f4_mma_scratch.metal`. The search/fresh wall clocks of the official fresh confirmation are 602.93/617.29 µs, 1.2924×/1.2461× relative to their own Torch-MPS, identity `match`. In the independent stage diagnosis the producer is about 17.65 µs and the fused GPU is about 552 µs. The consumer still takes most of the time. These stage numbers are not the published median. The full subject is in P2-I's `evidence/conv2d-mma-f4-confirmation.json`. The old three-group evidence is kept as it was. The same helper also generates a strict A/B control: the consumer's tiling, MMA, output epilogue, and IEEE fallback stay the same. Only the 144 interleaved-U reads are replaced by each threadgroup recomputing, and the producer/ScratchSpec is deleted. The control also passes all six cases, identity `match`. The fresh wall clock is 1474.42 µs against the global U's 617.29 µs. Global reuse is 2.3885× faster. The fresh fused GPU is 1427.08 µs against 561.25 µs, about 2.54×. The control is only 0.5206× relative to its own Torch-MPS. Both full subjects are in P2-I's `evidence/conv2d-mma-f4-confirmation.json`. So on the Apple M4 Max conv2d paper shape and this F(4×4) MMA algorithm, global U reuse has a clear net benefit. That conclusion is still not extrapolated to other shapes, algorithms, or a production publication.

## Candidate portfolio of small and paper

The paper `simdgroup_float8x8` F(4×4) source is still `tests/support/golden/metal/fixtures/conv2d_f4_mma_scratch.metal`, SHA-256 `5fbfea6c501f6439e5abc69a18633d1d1f6c8205759d4add39ce723c749b5be2`, 227864 bytes. The candidate tree [conv2d_portfolio/coverage.json](../../tests/support/golden/metal/conv2d_portfolio/coverage.json) places this source unchanged at `variants/paper/kernel.metal`. The coverage plan has only this one variant. The guard requires the nine symbols N, H, W, C, OC, KH, KW, OH, OW to equal paper at the same time. small does not match this set of symbols. Exact dispatch selects the independent general fallback, for the reason `outside_candidate_coverage`. Fallback correctness and wall clock are not recorded as a variant speedup. `fallback_credits_variant` stays false.

small has no dedicated MMA variant. The confirmed producer puts C=64 into the low 3 bits of the thread id and OC=128 into the next 7 bits. The consumer expands 144 U panels at stride 2048. small is N=4, H=W=18, C=32, OC=64, KH=KW=3, OH=OW=16. This set of panel and stride constants belongs to another kernel. The blocking note is in [small-mma-blocker.json](../../tests/support/golden/metal/conv2d_portfolio/small-mma-blocker.json).

The general fallback itself declares `scratch uwin fp32 36*C*OC zero`. It does not borrow `y`. A finite tile reads the U that has already been written. When the input or the transform is non-finite, that tile switches to fp32 direct convolution. The producer grid is `C*OC/64`. The consumer grid is `N*OC/64`. small is (32,1,1) and (4,1,1). paper is (128,1,1) and (64,1,1). After the last U element is written as 0, small's normal case is `incorrect`. Direct convolution did not fill this finite path in as correct.

Real Metal correctness is in `tests/backends/metal/test_conv2d_shape_portfolio_gpu.py`, seed 7. The portfolio's paper point executes the MMA variant. The six declared cases and out1/out2/out3 pass. OH=54 remainder 2. The portfolio's small point executes the fallback. The six cases and the three initial values pass. OH=16 remainder 0. The same fallback source is run once more on paper by itself. The six cases pass, covering a 2-wide tail. CPU-side exact dispatch, overlapping guards, removing the fallback, and a one-byte change of variant identity are in `tests/shared/test_conv2d_shape_portfolio.py`.

The replayable records of search seed 7, reps 15, benchmark are [conv2d-portfolio-small.json](../../tests/support/golden/shared/acceptance-epochs/fixtures/p2i/evidence/conv2d-portfolio-small.json) and [conv2d-portfolio-paper.json](../../tests/support/golden/shared/acceptance-epochs/fixtures/p2i/evidence/conv2d-portfolio-paper.json). [full-eval.json](../../tests/support/golden/metal/conv2d_portfolio/full-eval.json) is derived from these two runs. `publication_allowed` is false. `fresh_confirmation` is false. The P2-I verifier lists the candidate tree, the helper, the CPU/GPU tests, and these two runs in the manifest, and reruns the corresponding nodes. The rerun checks the direction of provider, variant/fallback identity, the six cases, safety, and the 1.10 gate. It does not require wall-clock microseconds to be equal value by value. The archived fresh confirmation is still 617.29 µs, 1.2461× relative to Torch-MPS.

| Domain point | provider | wall clock µs | fused GPU µs | cv | Torch-MPS µs | MLX µs | speedup (Torch-MPS÷candidate, >1 is faster) | speedup (MLX÷candidate) |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| small | fallback | 1264.88 | 1246.59 | 0.01775 | 19.27 | 3.18 | 0.01524 | 0.00251 |
| paper | candidate | 608.83 | 560.35 | 0.00792 | 769.97 | 984.59 | 1.2647 | 1.6172 |

The `candidate_sha256` executed by paper this time equals the fixture above. The two columns in the table are speedups (baseline÷candidate). The latency ratio in the body is its reciprocal. The 1.10 gate compares the latency ratio. The latency ratio relative to Torch-MPS is 0.791, below 1.10. The previous sample under the same protocol is small 1255.56 µs, latency ratio 64.73, paper 612.69 µs, 1.2628×. That time has no archived run file. It is only a reference. Both samples leave small outside the 1.10 gate and leave paper inside the gate. The latency ratio of the small fallback relative to MLX is 397.94. A dedicated MMA performance variant for small still does not exist. The final r4 acceptance has passed: `done=true` is recorded in P2-I/review.json (the restore command is `git checkout 8b648df70cda1d46e725fc0c19f03f31103e2880 -- tests/support/golden/shared/shape-portfolio-阶段验收/P2-I`). The manifest covers 71 `DELIVERABLES`. The full `verify.py` is 139 CPU + 23 real Metal nodes. The real Metal rerun is paper 612.28 µs (0.7897× relative to Torch-MPS) and small 1272.53 µs fallback (62.78×), equal field by field to the archived `stable_identity`. These numbers are still not a production speedup publication. `publication_allowed=false`. small has no dedicated MMA. The performance generalization is not finished.
