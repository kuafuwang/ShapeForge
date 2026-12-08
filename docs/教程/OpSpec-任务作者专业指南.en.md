[English](OpSpec-任务作者专业指南.en.md) | [简体中文](OpSpec-任务作者专业指南.md)

# OpSpec task-author professional guide

This page is for a professional contributor adding an OpSpec v2 task under `tasks/<op>/`. The goal is not "make the loader able to read it." It is to make the task's semantics, oracle, baselines, tolerances, and negative cases independently reviewable.

A new task is not a performance experiment. Without explicit authorization, do only offline/CPU verification; real Metal, fresh confirmation, paid search, and publication are separate projects.

### Task-author vocabulary

| Term | Plain meaning |
| --- | --- |
| Loader | The code that reads `opspec.json` and `reference.py`, validates their closed contract, and creates a concrete task instance |
| Oracle | The independent mathematical reference used for correctness. In v2 it lives in `reference.py`; a timing baseline is not an oracle |
| Instance | One resolved `(dtype, size)` combination with concrete symbols and attrs |
| Case | A declared input condition such as `normal`, `ieee`, or a boundary case; it is separate from the size label |
| ABI | The buffer/argument/geometry interface generated from the contract and candidate delivery |
| Workspace | A task-declared temporary ABI buffer. It is excluded from reference inputs and result diffing, but its poison/zero initialization and declared lifecycle are still checked |
| Scratch | Candidate-declared intermediate storage with its own lifecycle; do not use the word interchangeably with task workspace |
| Pack digest | An identity over the closed task-package inputs. It changes when relevant task bytes change; it is not a performance result |
| Typed refusal | A stable rejection such as a contract error for a missing file or invalid dimensions, rather than an unexplained crash |

## Definition of done

A new task reaches a reviewable state only when it meets at least these eight:

1. `load_task_contract` can load the default instance;
2. `discover_standard_tasks` can discover it, and it does not conflict with other directories;
3. Every declared `(dtype, size)` can be instantiated;
4. `reference.py` can independently produce the correct output;
5. Input generation is deterministic, covers the declared cases, and can be punctured by a negative case;
6. Baselines are used only for comparison and do not take part in the correctness oracle;
7. Fixed tests pin the contract, oracle, ABI, baselines, and at least one class of counterexample;
8. The documentation explicitly states which verification is not yet authorized.

## Write the directory to the contract first

The standard entry allows only this file set:

| File | Required? | Responsibility |
| --- | --- | --- |
| `opspec.json` | Required | Semantics, symbols, attrs, tensors, numerics, cases, sizes, work accounting, and discovery information |
| `reference.py` | Required | Independent oracle: `reference(inputs, attrs)` |
| `reference.json` | Optional | Supplementary data for the oracle; read by the reference loader according to the contract |
| `baselines.json` + `baselines.py` | Optional, but must be a pair | Register comparison targets and the runner; they do not judge right or wrong |
| `display.json` | Optional | Display text for TASK; it cannot replace the mathematical contract |
| `known_good.metal` | Optional | A harness self-check kernel; it is not the reference and it is not a baseline |

The same directory must not also contain `task.py`, `track.json`, `kernel_triton.py`, or `naive.metal`. These v1 marker files make the directory a mixed pack and are rejected immediately.

```mermaid
flowchart TD
  spec["opspec.json<br/>semantics and instances"] --> contract["load_task_contract"]
  ref["reference.py<br/>independent oracle"] --> contract
  base["baselines.*<br/>comparison targets"] --> contract
  display["display.json<br/>display text"] --> contract
  known["known_good.metal<br/>optional self-check"] --> contract
  contract --> tests["The task's own fixed tests"]
  tests --> discovery["discover_standard_tasks"]
```

## Write the semantics before the implementation

Design in the order below. Do not write Metal first.

### 1. Formula and boundaries

`formula` writes only mathematical facts: inputs, outputs, special values, in-place state, and workspace use. Do not write "which algorithm should be used" or "how fast it should be."

For example, ReLU's boundaries include: non-positive values write `+0`, NaN propagation, dtype of the output, and contiguous layout. Tasks such as FlashAttention, KDA (Kimi Delta Attention), or MoE (mixture of experts) must also state the mask, state, sequence boundaries, and final state.

### 2. symbols and attrs

- `symbols` are shape symbols, for example `N`, `H`, `D`, `total_tokens`.
- `attrs` are the task's integer or enum parameters, for example `SEG`, `BASE`, `STEP`.
- Do not disguise something that should be an attr as a shape symbol so that a candidate is easier to write.

Every symbol gets a `min`. Every attr gets `dtype` and `default`; add `domain` when its legal values need further restriction. Duplicate constants between attrs and the reference/baseline must be pinned by tests, so the two texts do not drift.

### 3. Tensors and workspace

Every tensor states `role`, `dims`, `dtype`, `layout`, `strides`, `space`, and `access`.

- `global` is an ordinary ABI input/output;
- `workspace` is temporary storage declared by the candidate/task; it does not enter oracle inputs and is not a result diff. Correctness still uses zero/poison initialization to expose undeclared dependencies, and timing clears a workspace when the candidate declares `zero`;
- `read_write` is contract state the candidate modifies in place; correctness must check the final state.

Take `tasks/affine_ramp` as the example: `x` is a global input, `y` is a global output, and `scale_tab` is a workspace output. A baseline may take only `contract.inputs` and recompute the ramp itself; it must not read the candidate workspace.

### 4. Numerics and tolerances

Tolerances are the task contract, not a knob for making a test pass.

- State `acc_dtype`, output rounding, and whether it is `exact`;
- Write `rtol` / `atol_rel` by dtype;
- When there is a special scale, write `error_scale`; do not hide a local bad point with a global constant;
- Widening that tolerates library error must have a measurement basis and an upper bound, and cannot be widened so that a candidate passes.

### 5. Cases and input generation

Input generation must be deterministic: the same case, seed, and instance produce the same input. Consider at least:

| Coverage | What to ask |
| --- | --- |
| normal | Does an ordinary distribution pass |
| tiny / subnormal | Are small values, subnormals, zero, and negative zero handled correctly |
| large / outlier | Do large values, overflow, and abnormal magnitude fail to hide an error |
| ieee | Do NaN, Inf, and special bit patterns propagate or reject according to the formula |
| tail / boundary | Are non-divisible sizes, tails, and resource boundaries covered |
| handoff / state | Is cross-stage state passed according to the declared lifetime |

If a class of input cannot be constructed, the test must say `not_constructible` or `unknown` explicitly; ordinary input must not stand in for it.

### 6. size, usage, and the default instance

Every size writes symbol values and `usage`. A size with no baseline must not be marked `benchmark`, or "correctness only" is disguised as "there is a performance conclusion." `discovery.default_instance` decides which instance is loaded when dtype/size are omitted, and it must really exist.

### 7. Work accounting and roofline

`work_accounting.flops` and `min_bytes` are the minimum work of the reference algorithm, not a hardware promise, and not an algorithm the candidate must use. Do not underestimate bytes or FLOPs in order to write utilization high.

## reference.py must be independent

The oracle owns the mathematical definition; the candidate, the harness, and the baseline cannot testify for it.

- Do not import the candidate, the harness, `tcenv`, or a baseline;
- Do not take candidate source, a report, or a run directory as input;
- Use the precision required by the numerical contract, often fp64 for the oracle. Do not pre-round to the candidate output dtype unless the contract explicitly requires it; output rounding and comparison belong to the harness's numerical boundary;
- Do not copy a baseline output into the reference;
- Do not read environment variables, the current time, or run-directory state.

`known_good.metal` is only an optional complete v2 self-check kernel. When it is absent, state "no known-good self-check kernel" explicitly; do not skip silently. The required independent oracle is still `reference.py`.

## A baseline is not an oracle

`baselines.json` registers the name, framework, implementation id/version, and parameters; `baselines.py` provides the runner. The two must be a pair, and the registered set must match the runner key set.

A baseline can answer only "how much faster is the candidate relative to it," not "whether the candidate is correct." If the baseline and the reference need the same constants, a deliberate duplicate is allowed, but a test must prove the two copies agree.

```text
Correctness: reference.py + tolerances + scaled_error
Timing comparison: baselines.json + baselines.py
Self-check: known_good.metal (optional)
Publication: fresh confirmation + publication predicate
```

## Shape combinations and variable length are not the default

Enter a shape portfolio, L1 `seq_lens`, or L2 `capacity + workload_profiles` only when the task really needs them. The three shape tiers must not be mixed.

- Fixed tier: symbols have fixed values;
- L1: canonical `seq_lens` derives the total shape;
- L2: capacity and the resolved shape are separate, and padding poison is checked byte by byte outside the logical region.

Adding these capabilities changes the opspec/instance digest, pack digest, ABI, and acceptance scope. Do not rewrite an old task's fixed tier as varlen to get around tests.

## Which tests must be written

A new task must have its own group of CPU tests, not borrowed fixtures from another task.

| Test | What it must pin |
| --- | --- |
| discovery | It can be discovered by `discover_standard_tasks`, and task id/op do not conflict |
| contract load | The default instance loads, and there are no mixed-pack files |
| every instance | Symbols, attrs, and tolerances of every dtype/size can be instantiated |
| independent oracle | A hand calculation or an independent path agrees with `reference.py` |
| input determinism | The same case/seed/instance input agrees, and a different seed is not disguised as fresh |
| ABI/space | Spans, dtype, and access of global/workspace/read_write match the contract |
| baseline closure | The registered set matches the runner key set, and the baseline does not read candidate workspace |
| negative case | Missing files, bad dims, mixed pack, baseline drift, or bad input are rejected with a typed error |

Real Metal tests run only with explicit GPU authorization, and are marked `-m gpu` separately. A CPU/protocol pass cannot be written as a real Metal pass.

## How identity moves

Changing `opspec.json`, `reference.py`, a baseline, display, or known_good can change the task fingerprint, pack digest, instance digest, assembled header, or evaluation identity.

- Do not change an old epoch, acceptance package, or historical run to prove a new task;
- Put new evidence in a new phase or a new test;
- When the task-pack closure changes, update the current anchor and the documentation;
- A prompt-surface change moves `current_prompt_sha1` and needs the authorization re-signed.

## Checklist before submit

```text
[ ] opspec/reference are the only semantic sources for this task, with no second handwritten contract
[ ] Every dtype/size has an instantiation test
[ ] reference does not import the harness, a candidate, or a baseline
[ ] Cases cover normal, boundaries, special values, and at least one direction that must fail
[ ] Baselines do not participate in correctness, and runner and registration closed sets match
[ ] read_write final-state comparison and workspace initialization/clearing lifecycle have tests
[ ] No v1 marker file is mixed in
[ ] CPU tests pass; GPU/paid/fresh/publication status is explicitly unauthorized or listed separately
[ ] The new document states applicable shapes, target, backend, and limits on generalization
```

## Keep reading

- Current task directories and the v1 comparison: [架构/题目.md](../架构/题目.md).
- OpSpec v2 fields, geometry, and varlen: [架构/v2协议参考.md](../架构/v2协议参考.md).
- A complete example of separating workspace and baseline: `tasks/affine_ramp/` and `tests/shared/test_affine_ramp_task.py`.
- How a new result is reviewed independently: [内核证据复核专业指南](内核证据复核专业指南.md).
