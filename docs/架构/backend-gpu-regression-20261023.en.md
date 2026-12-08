[English](backend-gpu-regression-20261023.en.md) | [简体中文](backend-gpu-regression-20261023.md)

# Backend GPU regression (2026-10-23)

## What this document covers

> This is a one-time local regression record from 2026-10-23. The numbers and conclusions below correspond only to that day's code, machine state, and local logs. They do not move with later code, and they cannot be used as the current baseline. A later rerun should be recorded again under the conditions at the end of this document. For current project status see [AGENTS.md](../../AGENTS.md).

The guide separates three terms: **smoke** is one compile, correctness, and timing run per task; **GPU timestamp** is device time, not end-to-end wall time; **pp** means percentage points. P0 names the historical “backend Phase 0 baseline” stage. A “formal P0 publication record” below belongs to that historical regression protocol and does not imply current production publication permission.

```mermaid
flowchart LR
  d23["2026-10-23<br/>16-task smoke + six P0 comparisons"] --> fail["GPU timestamp narrowly missed the gate<br/>baseline not updated"]
  fail --> d24["2026-10-24<br/>three new independent samples"]
  d24 --> pass["all fixed gates passed at the time<br/>recorded as the historical P0 publication record"]
  pass --> now["after code or machine changes<br/>fresh confirmation is required; old numbers cannot be reused"]
```

The scope is the two items the user authorized:

1. One compile + correctness + timing smoke per task;
2. A comparison of `flash_attention` against the P0 baseline in `docs/架构/backend-phase0-baseline.json`.

There were no model calls. Only the local Metal device was used.

How the two records relate:

| Date | What was done | Conclusion |
| --- | --- | --- |
| 2026-10-23 | 16-task smoke plus P0 comparison, 6 local runs | Smoke all passed. GPU-timestamp missed the gate by a critical 0.028 pp. Baseline not updated |
| 2026-10-24 | P0 rerun as a formal publication gate, as the user requested, 3 local runs | All gates passed. Recorded as the formal P0 publication record, as the user requested |

## 1. Full-task smoke

Command pattern (`tcenv.cli naive` was deleted with the v1 retirement; copying it today reports `invalid choice`. This section records only that day's command. A later smoke of the same kind uses `uv run python -m tcenv.cli eval-v2 …`):

```bash
uv run python -m tcenv.cli naive <task> --dtype fp16 --size paper --seed 12345 --reps 5
```

All 16 tasks returned `STATUS: ok (stage reached: done)`:

```text
sigmoid relu silu swiglu rmsnorm softmax reduction_sum rope
gemv gemm gemm_silu conv2d flash_attention lion bitdelta_gemm
mamba2_chunk_scan
```

Raw output is in the local `logs/gpu-smoke-20261023-204514/`, not committed.

## 2. Phase 0 comparison

The same conditions as the baseline were used:

```text
task    flash_attention
dtype   fp16
size    paper
seed    105886635628786
mode    full
reps    15
source  tests/support/golden/metal/backend_phase0_kernel.metal
```

Six local runs were taken, and the median of all six was used. Raw JSON is in `logs/gpu-phase0-20261023-204713/`, not committed.

| Metric | P0 old | P0 recorded current | median of these 6 | vs old | vs recorded current | 2% / 0.03 gate |
|---|---:|---:|---:|---:|---:|---|
| candidate wall µs | 322.4375 | 320.3125 | 321.1730 | -0.392% | +0.269% | pass |
| candidate GPU µs | 299.6367 | 298.3711 | 305.7129 | **+2.028%** | **+2.461%** | **fail by 0.028 pp** |
| MLX µs | 331.4359 | 331.0750 | 337.9208 | +1.957% | +2.069% | pass |
| speedup vs MLX | 1.027907 | 1.033634 | 1.052796 | +0.024889 | +0.019162 | pass |

## Conclusion

- Smoke passed for all 16 tasks. No compile, ABI, safety, correctness, or timing stage failed.
- Wall time and speedup for `flash_attention` are inside the P0 gate. The GPU-timestamp median is 2.028% above P0 old,
  0.028 percentage points past the fixed 2% gate. That is a critical failure.
- A single run shows clear drift in the GPU timestamp and the MLX baseline (GPU across the 6 runs is 298.8–318.7 µs, MLX is 329.0–343.0 µs).
  The slowest wall time is 340.4 µs; the rest are 319.1–323.3 µs.
- This pass therefore **does not update the P0 baseline, does not write the difference up as a confirmed regression, and does not commit any kernel-catalog change**.
  A formal publication gate should rerun the same seed/reps when the machine is quieter and GPU temperature is stable, and should record a new independent sample.

## Formal rerun on 2026-10-24

The user asked for P0 to be rerun as a formal publication gate. Conditions match the section above. Machine load at the time was
`2.95 / 4.61 / 6.31`, still above an ideal quiet line, but the three results were stable and all passed the fixed gates:

Raw JSON: `logs/gpu-p0-formal-20261024-004120/` (local, not committed).

| Metric | P0 old | median of these 3 | vs old | 2% / 0.03 gate |
|---|---:|---:|---:|---|
| candidate wall µs | 322.4375 | 316.8203 | -1.742% | pass |
| candidate GPU µs | 299.6367 | 294.5703 | -1.691% | pass |
| MLX µs | 331.4359 | 326.5476 | -1.475% | pass |
| speedup vs MLX | 1.027907 | 1.030379 | +0.002472 | pass |

Per-run results:

```text
run 1: wall 314.1091, GPU 295.5962, MLX 322.7169, speedup 1.027404
run 2: wall 316.8203, GPU 294.5703, MLX 326.5476, speedup 1.030703
run 3: wall 317.9062, GPU 294.5299, MLX 327.5640, speedup 1.030379
```

`current_runs`, `current_median`,
`delta_percent`, and `passes` in `docs/架构/backend-phase0-baseline.json` were updated to this set. `old` is unchanged.

Note: this rerun is not a sample taken under ideally quiet conditions, but every gate passed, so it is the
formal P0 publication record as the user requested. If the machine state or the code changes later, run a new independent sample. This record cannot
stand in for a new confirmation.
