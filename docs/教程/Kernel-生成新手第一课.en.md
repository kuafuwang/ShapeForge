[English](Kernel-生成新手第一课.en.md) | [简体中文](Kernel-生成新手第一课.md)

# First lesson for generating a kernel

This is for someone generating a Metal kernel for the first time, and for a kernel-writing agent working inside a task directory. The goal of the first lesson is not the fastest kernel. It is a candidate that is **correct, reproducible, and able to explain why the next change is the one to make**.

The real kernel-writing process in this repository starts from this session's `TASK.md`. This page helps you understand the concepts in that task brief. It does not replace the brief, and it does not authorize a GPU run or a paid search.

## The route in one sentence

Make the plainest version correct first, then change one variable at a time. Each time, write the source, the self-check numbers, and the tradeoff into `NOTES.md`. The search best is only an observation inside the search. It is not an external publication.

## What to read after entering the task directory

Read in this order. Do not start with someone else's final kernel:

1. `TASK.md`: which files to submit, which two commands to run, and which seed is current.
2. `device.md`: this chip's measured bandwidth, compute, and threadgroup limits.
3. `experience.md`: experience and boundaries already verified on this chip.
4. `msl_reference.md`: the Metal APIs this compiler actually supports.
5. When you need a measurement or an ablation, read the measurement section of the `taic-tools` skill.

If you are at the repository root and not inside a task working directory, you may also read `tasks/<op>/opspec.json` and `tasks/<op>/reference.py` to understand the problem. Inside a kernel-writing session, the authoritative input is still this session's `TASK.md`.

## What the task contract (OpSpec) is saying

Use `tasks/relu/opspec.json` as a minimal task:

```json
{
  "spec_version": 2,
  "op_name": "relu",
  "symbols": {"N": {"min": 1}},
  "tensors": {
    "x": {"role": "input", "dims": ["N"], "access": "read"},
    "y": {"role": "output", "dims": ["N"], "access": "write"}
  },
  "sizes": {
    "small": {"N": 65536},
    "paper": {"N": 16777216}
  }
}
```

Translate each item into a candidate boundary:

- `x` is an input and is read-only; `y` is an output and must be written in full.
- `N` is a symbol in the runtime contract. Do not hard-code `65536` or `16777216` in the source.
- `small` and `paper` are two instances. Passing small does not mean passing paper.
- Tolerances, dtype, cases, and the baseline live in the task contract. The candidate does not choose them.

`reference.py` is an independent oracle (the reference implementation that decides whether an answer is right or wrong). A candidate must not import it, and must not bypass it by rewriting inputs, caching answers, or calling a library function.

## Write the first candidate in the simplest form

For an elementwise ReLU, the first version should express only "one thread handles one element." The following is a conceptual sketch, not a candidate you can submit as-is. Real slots, the contract header, and the launch expression follow the contract generated in `TASK.md`:

```metal
kernel void relu_like_kernel(
    device const half* x,
    device half* y,
    constant uint& n,
    uint i [[thread_position_in_grid]])
{
    if (i < n) {
        y[i] = max(x[i], half(0));
    }
}
```

This version has to answer:

- whether every legal `i` writes one `y[i]`;
- whether it stays inside the bounds of `x` and `y`;
- whether NaN, negative zero, and the dtype rules are preserved;
- whether this `N`, this seed, and this baseline are not hard-coded.

Do not add simdgroup MMA, double buffering, a pipeline, or scratch in the first version just to look professional. Those need a proof that the current shape actually requires them.

## The order from correct to faster

```mermaid
flowchart TD
  A["Read TASK.md and the frozen material"] --> B["Write a plain correct version"]
  B --> C["quick: compile, ABI, safety, correctness"]
  C -->|fails| D["Fix correctness first; do not discuss performance"]
  C -->|passes| R["Read the quick EvalReport<br/>status, stage, correctness"]
  R --> E["Atomically replace the submission file"]
  E --> F["timed: correctness and timing"]
  F --> T["Read the timed EvalReport<br/>timing, cv, cache_hit"]
  T --> G{"Is optimization worthwhile?"}
  G -->|no| H["Keep the correct version and state its boundaries"]
  G -->|yes| I["Change only one variable at a time"]
  I --> J["ab: compare versions with clearly different SHAs in one window"]
  J -->|correct with a net gain| E
```

### quick and timed are not the same thing

Copy the concrete commands and absolute paths from this session's `TASK.md`. The generic forms below show which command belongs to which evidence level; `OP`, `KERNEL`, `A.metal`, and `B.metal` are placeholders.

| Check | Typical command | What it can prove | What it cannot prove |
| --- | --- | --- | --- |
| `--quick` | `uv run python -m tcenv.cli eval-v2 OP KERNEL --quick` | Compilation, ABI, safety, and correctness on the current inputs; no benchmark timing | That it is faster, or that it is also correct on fresh inputs |
| `--timed` | `uv run python -m tcenv.cli eval-v2 OP KERNEL --timed` | Correctness and the timing inside this self-check window | That search or publication will accept it |
| `ab` | `uv run python -m tcenv.cli ab A.metal B.metal --task OP --dtype fp16 --size small` | Which correct versions are faster inside one interleaved Metal window, using its paired ratios | It is not publication evidence; check `timed_by` because a window can fall back to wall clock |
| New-seed confirmation remeasurement | The search orchestrator's two-step confirmation, not a kernel-session shortcut | The same winner is repeated 3 times on the search seed, then 15 times on a new seed | It is not an unconditional production authorization |

The first three commands execute on the real Metal GPU and need authorization. For `ab`, compare GPU-derived fields only when the report says `timed_by=gpu_timestamp`; a wall-clock fallback is a different measurement boundary. `eval-v2 --json` prints the schema-4 EvalReport as JSON on stdout; when `TASK.md` asks for `report.json`, use its printed absolute path, for example `... --json > /absolute/path/report.json`. Read `status` and `stage` before interpreting the rest.

### Replace the submission file atomically

Once a version passes verification, save it before trying the next one. The recommended flow is:

```bash
cp candidate.metal submission.tmp
mv submission.tmp submission.metal
```

Do not write the submission file in place: a killed process can leave a partial file. When no version has passed, keep the latest working version. Do not copy the seed or an old `kernel.metal` into the submission just to make a command pass.

## Read these words in plain language first

| Term | Plain language |
| --- | --- |
| thread | The smallest execution lane on the GPU |
| threadgroup | A group of threads that can share threadgroup memory and synchronize with a barrier |
| grid | All threads launched by this kernel |
| simdgroup | A group of adjacent threads on Metal that can do matrix or reduction operations together |
| workspace | A temporary buffer declared by the task; its purpose, capacity, and clearing rules are in the contract |
| scratch | A cross-stage intermediate buffer declared by the candidate; it is not a free cache |
| baseline | A registered existing implementation of the same task, used for comparison; it is not the reference implementation |
| fallback | An independent general implementation used when the candidate does not cover an input |
| fresh | An input or seed the search has not seen, used to recheck a conclusion |
| ABI | The buffer/argument/geometry interface the candidate must implement |
| EvalReport | The schema-4 JSON verdict for one evaluation; `status`, `stage`, correctness, timing, and identity have different roles |
| SHA | A content hash used to name exact candidate bytes; changing whitespace changes it, but does not create a meaningful optimization |
| cv | Coefficient of variation: a spread measure for repeated timings, not a correctness score |
| guard band | Extra bytes around a buffer with a known pattern; a changed pattern exposes an out-of-bounds write |
| ablation | Remove or change one mechanism while holding the rest fixed, then measure whether it actually helped |

## How to look up the first failure

| Status | Look here first | Do not do this |
| --- | --- | --- |
| `compile_error` | The source line after the contract header, and whether the Metal API exists in `msl_reference.md` | Add an undeclared include, or swap APIs from memory |
| `abi_error` | Slots, names, dtypes, read/write roles, and launch geometry | Change the harness so the signature passes |
| `incorrect` | One minimal case, one output location, and the error scale | Loosen the tolerance |
| `unsafe` | Out of bounds, a read-only input that was modified, scratch lifetime | Delete a safety check or hide a side effect |
| `timeout` / `crash` | Keep the scene and the candidate bytes, then see whether it is an infinite loop or too many resources | Keep forcing timed in the same self-check directory |
| `unchanged` | Whether the current candidate is byte-for-byte the same as an existing candidate | Change whitespace to dodge a duplicate |
| `duplicate` | Whether it matches an earlier candidate in this session or an external candidate | Add a meaningless difference to manufacture a "new candidate" |

## Ten things a newcomer should not do

1. Do not hard-code a shape, a case, a seed, or a baseline time.
2. Do not write a new input the search has not seen into the candidate's decision.
3. Do not call PyTorch, MLX, or another library to finish the candidate's computation.
4. Do not forge outputs, cache outputs, or pass only a guard-band check.
5. Do not copy one sentence from `experience.md` onto the current shape without reading the boundary it declares.
6. Do not rank two versions with one `--timed`; alternate them in the same window.
7. Do not call an `ab` ranking a publication result.
8. Do not delete a correctness check, a fallback, or tail handling in the name of "optimization."
9. Do not change the task contract, ABI, tolerance, or harness to make the candidate pass.
10. Do not wait until the end to write `NOTES.md` and `FEEDBACK.md`.

## What to leave at the end

`NOTES.md` should have at least four lines:

- what this version changed;
- the source filename or SHA;
- the `--timed` median and cv when timing was run; for `--quick`, record status and correctness instead of inventing timing fields;
- why it was kept or dropped.

`FEEDBACK.md` records only propositions that are useful later. A measured proposition names the file, the number, and the unit. An unmeasured proposition says explicitly that it is unverified. Do not write hardware capability, register pressure, or whether an instruction exists as a fact without a probe.

## Keep reading

- Learn this repository's agent boundary first: [First lesson for a new agent](Agent-新手第一课.md).
- Then the evidence levels of quick, timed, ab, and confirmation: [Introduction to kernel measurement and evidence](Kernel-测量与证据入门.md).
- When you need to reuse an intermediate result across stages, read [Reusing intermediate results and Scratch Workspace](<../架构/中间结果复用与Scratch Workspace.md>) first.
