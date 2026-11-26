[English](gpu-validation-backfill-2026-11-23.en.md) | [简体中文](gpu-validation-backfill-2026-11-23.md)

# GPU validation backfill: native guard, timing, recheck, AB, and scratch

This batch had an explicit user GPU authorization and ran the planned Metal backfill serially. **There were no paid models, searches, or NPU device calls.** Script-model and existing-candidate model cost was $0. The conclusions cover only the real Metal mechanisms below. This is not a speedup publication, and it is not the full result of all 299 GPU nodes.

## Pytest nodes that ran

In the end **15 real GPU nodes passed**:

| Scope | Nodes and real results |
| --- | --- |
| native Host bound storage | Two new cases in `test_varlen_hostprogram_gpu.py`: a bit-pattern rewrite of a really bound `cu_seqlens` is judged `incorrect` and the report says `input ... was modified`; one byte before the start is judged `incorrect`, `guard sentinel`, with no workspace write committed. The positive C99 planner's 9 L1 cases also passed. |
| per-launch and A/A control | `test_per_launch_preserves_read_write_generation_dependencies` checks `gpu_s>0`, `gpu_span_s>=gpu_s`, and `gpu_per_iter_s=gpu_s/6` on the real SharedEvent path. `test_real_a_a_control_is_wall_clock_and_not_a_baseline` checks that control is wall-clock, seed 7, not a baseline, and that the candidate GPU median is non-empty. |
| GPU samples of the selected attempt | The three pairs of single-buffer / per-launch fresh evaluations in `test_p2_g_softmax_paired_fresh_evaluations` passed. Both paths newly assert `candidate_gpu_us_median>0` and the actual attempts boundary. |
| differential recheck | Positive GEMM in `test_search_v2_gpu.py`: the candidate after the script fix passed a real recheck at seed 7. A new ReLU counterexample: the same bytes have full=`ok` and derived fresh quick=`incorrect`, and it does not become a seed. Both provenances in `rechecks/init.json` have SHA `53807ecd8798fee93b34d3877bf024cef12ca91f3d087acf2763d3c9d9c9a060`. Both groups have `seed=7`. No paid model. |
| AB stop path | `test_ab_gpu.py` uses a real Metal runner and timestamps. After the safety hook injects into timing, a guard violation occurs. The result is `unsafe`, with no rows and no ranking. The side that failed really launched once; the other side launched 0 times. The injection only checks the stop control flow. A real out-of-bounds write is proved by the Host/MTLBuffer negative cases above. |
| resource fallback | `test_p1_gpu_a_single_source_launch_overflow_runs_only_the_declared_fallback` passed: a real in-source launch overflow executes only the fallback that declared `resource_unavailable`. |
| conv2d scratch | A missed OC write=`unsafe`, a partial write=`incorrect`, an out-of-bounds write=`unsafe`, and the positive full-case F(4×4) including a partial tail block: 4 nodes passed. |

The related non-GPU regression was **92 passed**. `git diff --check` passed.

## Real AB smoke

Command:

```bash
uv run python -m tcenv.cli ab \
  kernels/apple-m4-max/conv2d/fp16/paper/best.metal \
  tests/support/golden/metal/conv2d_portfolio/variants/paper/kernel.metal \
  --task conv2d --dtype fp16 --size paper --reps 4 --json
```

Both groups have `status=ok`, `timed_by=gpu_timestamp`, and `measurement_scope=fused_command_buffer_per_iteration`:

| label | SHA-256 | median | cv |
| --- | --- | ---: | ---: |
| `best.metal` | `285f90f945b8d21865c3284f03b77ddec07960bcd4a4f6b77a3c3c255c7278fc` | 390.44791871371365 µs | 0.02855015772784958 |
| `kernel.metal` | `5fbfea6c501f6439e5abc69a18633d1d1f6c8205759d4add39ce723c749b5be2` | 565.9054508074545 µs | 0.008508446887802988 |

`paired_ratio_to_first=0.6951075987844966` is only this read-only N-way ablation. It is not a fresh publication, and it does not consume the `--timed` promotion quota.

## Real v2 profile

`tcenv profile ... --json` was run on the conv2d paper candidate `5fbfea6c…`. A real Instruments Metal System Trace returned:

- a 19.103166209 second window and 7511 dispatches;
- 1161 spills and 538704 spilled bytes;
- shader code 42620 bytes;
- thermal state `Nominal`; median dispatch 159.542 µs, p10/p90 = 66.0/1517.25 µs.

Instruments did not export a process column, so this is a **machine-wide** window, and tracing perturbs timing. This only proves that a v2 profile can really record a pressure signal. The times above are not a median performance or a speedup proof.

## Contract boundary of the short-tail probe

A short-tail scratch was tried with `u8[5]` plus a device pointer. The real ABI legally refused it: the first producer of `uninitialized_poison` must reflect as write-only, and a device pointer can only reflect readwrite. The legal texture route is fp32. So the current production contract has no u8 short-tail execution path. The new test was withdrawn. The ABI was not relaxed in order to get a result. The non-aligned / short-tail byte algorithm is still covered by `test_scratch_boundary_cpu.py`. What this batch confirmed on a real GPU is conv2d's partial write, out-of-bounds write, and partial tail block.

## Boundary and next step

- This batch changed tests and assertions. It did not change production kernels, tasks, trust, the prompt, or historical acceptance packages.
- The full GPU suite, a paid search, a real SSH/remote site, and the NPU were not run. `publication_allowed=false`.
- Real remote infrastructure and a second device remain a separate phase. They cannot be extrapolated from this machine's Metal results.
