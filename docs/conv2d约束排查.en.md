[English](conv2d约束排查.en.md) | [简体中文](conv2d约束排查.md)

# conv2d: where the constraints differ when comparing with an existing library

## What this article is about

An investigation note from 2026-10-20. Both committee searches for conv2d that day had a speedup that did not exceed 1. This article records how the day was investigated, and, if our kernel and an existing library are to face the same set of constraints, which differences are reasonable and which are not.

- The investigation **did not change evaluation**, and it did not change the search that was still running then. Evaluation was later changed according to this article's conclusion. See "What was opened later" at the end.
- The conclusion splits in two: four differences we had that were unreasonable (how many kernels, how launch works, workspace, and whether the algorithm may change), and four that must stay (data layout, finite numbers must match, NaN/infinity, and the safety and determinism checks).
- A 2026-10-21 addendum overturned one hardware claim from the investigation: feeding fp32 operands into the matrix unit is not slow.

The numbers then: a direct call of `runs/apple-m4-max/conv2d-committees-20261020` confirmed 0.795. The best during search was 0.779. The seed was `init`. The `hmz` run `runs/apple-m4-max/conv2d-committees-hmz-20261020` also had seed `init` at investigation time, speedup 0.785. Two earlier finished confirmations were 0.779 and 0.783. See [诚实说明.md](诚实说明.md).

## Glossary and timeline

| Term | One-sentence meaning |
| --- | --- |
| Roofline lower bound | A time bound estimated from the operation count and minimum movement of a specified reference algorithm; switching to Winograd changes that operation-count premise |
| Winograd | A convolution algorithm that transforms inputs, weights, and outputs to reduce multiplies, unlike direct tap-by-tap convolution |
| NHWC / NCHW | Two tensor layouts; reordering itself costs time and belongs in the same timing boundary |
| Trace | A tool-captured record of the actual kernel and execution path, stronger than guessing an implementation from a library name |
| fp16 / fp32 | 16-bit / 32-bit floating-point representations; operand type and accumulation type must be stated separately |
| Named workspace | Candidate-declared intermediate storage whose clearing and use are covered by correctness and timing rules |

| Date | Event in the snapshot | How to read it |
| --- | --- | --- |
| 2026-10-20 | Investigated against a direct-convolution bound and found that the library actually used Winograd | Bound and baseline no longer share an algorithm premise; this cannot justify forbidding an algorithm change |
| 2026-10-21 | An independent probe showed fp32 matrix operands were not slower, and a handwritten fp32 Winograd passed six cases | The earlier unmeasured hardware claim was overturned without rewriting that day's original numbers |
| 2026-10-23 | A separate multi-stage, workspace, fp32 implementation had a recorded confirmation | It belongs to a different implementation and run, and cannot be merged directly with 0.831× into one conclusion |

## Investigation order

### 1. Compute this task's lower bound first

The lower bound is counted as a direct 3×3 convolution.

- **Operation count**: at the paper size, one multiply-add per output, per input channel, and per tap, `2 × 93312 × 128 × 576 = 1.376×10¹⁰` floating-point operations.
- **Minimum movement**: each input, weight, and output byte is touched once, fp16, 36,880,384 bytes in total.
- **Peak** was measured on this M4 Max on 2026-10-06. It is not a datasheet number: fp16 large matrix multiply 14.77 TFLOP/s. More than half of the bytes this task writes fall into the copy-bandwidth band, 449 GB/s.
- **Two times**: compute time 931.8 microseconds, bandwidth time 82.1 microseconds.
- **The lower bound on the scorecard takes the slower of the two**, which is 931.8 microseconds. There is no other time upper bound.

The formula is `roofline` in `tcenv/backends/metal/profile.py`. The operation count is `flops` / `min_bytes` in `tasks/conv2d/opspec.json` (at investigation time these still lived in the retired `tasks/conv2d/task.py`).

### 2. The comparison implementation was faster than the lower bound

torch-mps was about 790 microseconds, faster than this 931.8-microsecond lower bound. So it did not perform all of these 1.376×10¹⁰ multiply-adds.

### 3. Capture a trace and see which kernel it actually ran

One run was taken along the same path as the baseline: fp16, NCHW, image `(32, 64, 56, 56)`, weight `(128, 64, 3, 3)`, stride 1, no padding. That is the shape `torch_mps` in `tasks/conv2d/baselines.py` hands to `F.conv2d` after the reorder (at investigation time this lived in `_torch` in `task.py`).

`MTL_CAPTURE_ENABLED=1` still reported that the capture layer had not been inserted, so the instructions compiled on the spot were not disassembled line by line. Metal System Trace was used instead.

| What the trace showed | Value |
| --- | --- |
| The compute shader this Python process compiled | `ndArrayConvWinogradBatched` |
| The one whose name contains `normal_half` | The kernel that fills random numbers |
| Which library the name comes from | `default.metallib` of the system library `MPSNDArray` |
| Source file on AIR | `MPSNDArrayConvolutionA14Winograd.metal` |
| Parameter structure | `MPSNDArrayConvolutionParametersA14Winograd` |
| Inside the half-precision implementation | 8×8 multiply-add of `simdgroup_matrix`, operands fp16, accumulation fp32, the transform uses `fma` |
| Also in the same library, but absent from this trace | `ndArrayConvWinogradBatched_reducedTile`, `ndArrayConvWinogradGEMMA18`, `ndArrayWinogradAMD_NCHW` |

That is, the library uses Winograd: fewer multiplies, trading a transform for operation count.

### 4. Why the reference answer does not use `F.conv2d`

This is not fabrication. Winograd does fewer multiplies, but finite numbers still have to land inside the tolerance. An infinity multiplied by 0 inside the transform becomes NaN and paints a whole small tile.

So when the input contains NaN or infinity, the reference answer does not use `F.conv2d`. It switches to adding tap by tap. The code is `reference` in `tasks/conv2d/reference.py`.

### 5. Are the inputs and the timing the same batch of numbers

Yes. `prepare_case` draws one set. Our kernel reads it as NHWC. torch, inside the timing, lays the same batch out as NCHW, sends it into `F.conv2d`, and lays it back. Timing uses this same set and copies several copies to read in rotation. See `tcenv/backends/metal/testing.py`, `tcenv/backends/metal/baselines.py`, and `tcenv/evaluate.py`.

### 6. Does the program forbid changing the algorithm

No. We did not use the program to forbid changing the algorithm. On the day of the investigation, when the library was already faster than the lower bound, the scorecard wrote one sentence: the library being faster is not a reason to change the algorithm. That sentence was later deleted from `tcenv/report.py`. Cases including ieee still have to match the reference. The model tried Winograd. Some were numerically wrong. Some were slower. The seed stayed on the direct-convolution version.

```mermaid
flowchart TD
    A["Compute the bound: 931.8 µs for direct 3×3 convolution"] --> B["torch-mps is about 790 µs, faster than that bound"]
    B --> C["It therefore does not perform all 1.376×10¹⁰ multiply-adds"]
    C --> D["Metal System Trace captures ndArrayConvWinogradBatched"]
    D --> E["The library uses Winograd to reduce multiplies"]
    E --> F["The reference switches to tap-by-tap addition for NaN/infinity"]
    F --> G["Input and timing use the same values; the program does not forbid an algorithm change"]
    G --> H["The question becomes constraint differences: four unreasonable and four reasonable"]
    H --> I["Evaluation later opens multi-stage taic-launch and workspace"]
```

**One sentence for the situation that day:** the 0.78× at investigation time compared a kernel whose launch was written down, against a library that can split itself and change its own algorithm. The search processes were reading the code from before the evaluation change.

## Unreasonable

The table below is the constraints from before the 2026-10-20 evaluation change. A single kernel, fixed threads, and a forbidden workspace have been opened according to "What was opened later" at the end. The sentence about changing the algorithm is no longer on the scorecard. Convolution still has no `@` menu. `BLOCK_*`, textures, and read-only inputs remain. The program still does not forbid Winograd.

On the day of the investigation, these four were things we had and the existing library did not. If the goal is to face the same set of constraints as the library, these four were unreasonable then.

| Constraint | Our kernel | Existing library |
| --- | --- | --- |
| How many kernels | Only one may be submitted. The program launches once | It may reorder first, then run several stages |
| How many threads, how to tile | Written into the task. Convolution has no menu for choosing another set | The library chooses |
| Extra workspace | No extra buffers or textures | The library may allocate its own intermediate results |
| Whether the algorithm may change | The scorecard stated: the library being faster is not a reason to change the algorithm | The library had already switched to Winograd |

## Reasonable

These four stay. The data format is part of the task. The reference answer on special numbers is adding tap by tap. It is not a copy of the result the library paints when it spreads infinity. The safety check does not enter timing.

| Constraint | Our kernel | Existing library |
| --- | --- | --- |
| How the data is laid out | What the caller passes in is NHWC | The library may reorder internally. That time counts in its cost |
| Finite numbers must match | Compared with the CPU reference. The tolerance is fixed | The same batch of numbers must also compute this convolution |
| NaN, infinity | Must agree with "multiply once per tap, then add" | The same batch of inputs. The library's output on this kind of input may differ from the reference answer. We do not mark the library wrong for that |
| No out-of-bounds, no infinite loop, two results must match | Only our kernel is checked | The library does not go through this set of checks |

## What was opened later

Source may contain a `/* taic-launch */` block. Current `msl-single` is rejected if the block is missing. Evaluation does not fill in the task grid.

**Opened:**

- at most 32 stages, placed in the same command buffer, one wait;
- each stage's own grid and threads;
- a named device workspace;
- a dynamic threadgroup;
- optional `math safe`;
- the scorecard no longer writes "the library being faster is not a reason to change the algorithm."

**Left in place:**

- **The input is still `device const`. The bytes are unchanged after the run.** The runtime already compares an input snapshot. The use of this static check is to reject **before evaluation**, saving one compile and one GPU launch.
- **Arbitrary textures and samplers in the calling convention are still rejected** (data layout belongs to the task). Scratch may use a constrained fp32 linear texture. Texture slots and buffer slots are separate.
- **The total number of threadgroups in one stage does not exceed 2^24.** The contract's thread index is a 32-bit `uint`, so 2^32 is a hard bound. 2^24 groups × 1024 threads = 1.7e10 threads, which is 1000 times the repository's largest tensor (paper's 2^24 elements). 65536 groups (2^24 elements, 256 threads per group) must be allowed through.
- **At most 32 stages.** Encoding measured 1.42 µs/stage. Extra stages only penalize their own time. Winograd is 4 stages. split-K is k+1 stages (the k that has been seen does not exceed 16). 32 is a 2× margin.
- **A hang is judged on this command buffer**: 2 seconds for a single kernel, the pipeline multiplies 2 seconds by the stage count and caps at 8 seconds, shader validation is twice that number, and exceeding it still counts toward `max_hangs`.
- **None of these are done this time**: deciding the grid from runtime data, multiple queues, new scalars outside the task, a self-chosen language version, private storage, and includes other than `<metal_*>`.

**Lower bound and early stop:**

- The lower bound is still computed from the reference algorithm's operation count and byte count. When a launch description is present, the occupancy percentage in the feedback notes this.
- When the seed's own `time_over_lower_bound` is below 0.95, the ceiling early-stop does not fire. Merely writing a launch description does not disable early stop.

**Timing window and workspace (why it was set this way):**

Timing starts at encoding and ends at `waitUntilCompleted`. Encoding and `commit` are both inside the timing window, the same window as MLX's `mx.eval` and PyTorch's launch loop.

Inside every timing iteration, and inside the same command buffer, the workspace is zero-filled by a compute kernel first, then the stages run. The zero-fill counts in the candidate's time. The prompt also writes this down, so a smaller workspace is more worthwhile.

Putting the clear before the timing window would let the kernel leave the transform result in the workspace and let later iterations reuse it directly, while the three correctness passes refill every time and would not see it.

Magnitude: at this machine's measured peak bandwidth of 449 GB/s, an 8 MB workspace is about 0.018 ms each time (+2% for a 1 ms kernel). 108 MB (the im2col size of conv2d paper) is about 0.24 ms (+25%).

## 2026-10-21 addendum: fp32 matrix multiply-add does not slow down, and Winograd is not out

### A claim that was never measured lived for four rounds

The investigation and the searches that followed both ruled Winograd out, on the same sentence: the matrix unit's operands can only be fp16, and after the transformed operands are narrowed to fp16 the scaled error is 1.8–3.8, which does not pass 1.0. That sentence appeared three times in the notes of r1, r5, and r7. It was never measured.

On 2026-10-21 a twenty-line probe measured the operand type alone (`runs/manual-muse-20261021/probe_fmma.py`; after the fragments are loaded it only loops multiply-add):

| Operand type | Measured |
| --- | ---: |
| fp16 operands | 15.42 TFLOP/s |
| fp32 operands | 15.09 TFLOP/s |

The calibration already had a line for the fp32 peak (MLX large matrix multiply, 12.83 TFLOP/s). The scorecard only ever printed the peak of the task's type, so nobody saw it. From this point on, the roofline section of the scorecard prints the measured peak of each operand type.

### After keeping everything in fp32: Winograd can pass

After the transform and the multiply stay in fp32 the whole way, the error is identical to direct convolution. One handwritten kernel (`runs/manual-muse-20261021/kernel.metal`, two stages: first transform the filter into the workspace, the second stage does fp32 fragment multiply-add, and a NaN/Inf group switches to tap-by-tap direct computation) timed 767.5–772.1 µs over three runs, against torch-mps 777.7–780.2 µs, speedup 1.011–1.014, and all six cases passed (ieee 0.206).

The confirmed best on the search side at that time (2026-10-21) was 0.831×. This handwritten kernel does not count as a search result.

When local `runs/` was checked on 2026-10-23, `runs/apple-m4-max/conv2d-feedback-20261021/result.json` already recorded confirmation status `ok`, a source fingerprint, and `confirmed_speedup` 1.6896× (1.7276× during search, 24 rounds, budget 15 dollars, `stop_reason=budget_exhausted`). That source used a two-stage `/* taic-launch */`, a named workspace, and fp32 matrix multiply-add.

0.831× is the confirmation value of `runs/apple-m4-max/conv2d-flame-20261020`. It belongs to the direct-convolution version that does not use multi-stage launch or a workspace. The two numbers are not the same class of implementation and cannot be synthesized into one conclusion.

### Lessons

1. **A hardware claim that decides whether an algorithm lives or dies must be measured first.** A probe is much cheaper than a wrong rejection. This wrong rejection lived through four rounds of search in the notes.
2. **Handoff amplifies the error.** Each new session reads only the first 1500 characters of the previous round's NOTES. That claim was there every time, while the only number that could overturn it (the fp32 peak in the calibration) was never printed into the feedback.

Three places were changed this time:

| Change | Content |
| --- | --- |
| Contract and skill | State that "an upper-bound claim that has not been measured is marked unverified and may be reopened" |
| Handoff | The cap was widened to 4000 characters (as of 2026-10-21; the current `_notes_for_next` in `taic/orchestrator.py` keeps only 2500 characters by default, and `render_contract` in `taic/kernel_agent.py` then cuts the NOTES section to 1800 bytes) |
| Scorecard | Print the peak of each type |
