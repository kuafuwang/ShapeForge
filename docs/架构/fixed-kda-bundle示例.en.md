[English](fixed-kda-bundle示例.en.md) | [简体中文](fixed-kda-bundle示例.md)

# Fixed-length KDA standard task and a complex msl-bundle example

This page is for readers who want to understand the fixed-length KDA example. Start with “Terminology” and “How the three-stage bundle executes,” then continue to the standard task, candidate files, and acceptance boundary. For just the conclusion, jump to “Current conclusion” and the final two sections. For current project status see [AGENTS.md](../../AGENTS.md).

## Terminology

**KDA** in this page means **Kimi Delta Attention**, the operator in the task formula. It does not mean the upstream Kernel Design Agents search process. This example concerns only candidate splitting and state recurrence for a fixed-length sequence.

| Term | Meaning in this page |
| --- | --- |
| `piece` | One contiguous token segment split from length `N` by the planner; at most 3 pieces |
| native64 Host Program | The candidate-owned native 64-bit C99 host-side program. In this example it only splits static `N`; it is not a harness scheduler |
| `stage` | One separately encoded Metal kernel dispatched in order. This example always launches 3, but a stage whose piece is absent returns immediately |
| `work_items` | The `[begin, count]` work table written by the candidate into OpSpec workspace, not a global scheduler table in the harness |
| `handoff_states` | The fp32 recurrent state passed across piece boundaries. It is task-declared OpSpec workspace, **not candidate scratch** |
| Buffer barrier | A barrier in the serial Metal encoder that makes one stage finish its state writes before the next reads them. It does not make pieces concurrent |
| `taic-launch` | A comment block in device source that cross-audits math and workspace. Actual dispatch follows `execution_geometry.json` |

## How the three-stage bundle executes

This example is the candidate's own three-stage pipeline. It is not a KDA scheduler inside the harness. The Host splits only from the static `N`. The device recurses from the split result. The figure below describes the data flow in the source. It is not one GPU trace. The same planner and device bytes later ran correctness and fresh timing on real Metal (an independent rebuild and remeasurement with a fresh seed); see [seq-state-handoff-headroom.md](seq-state-handoff-headroom.md). A paid search has still not been run.

`kda_fixed_planner.c` takes `pieces = min(3, N)`, then splits evenly: `base = N / pieces`, and the remainder `N % pieces` is given to the earlier pieces, one extra each. It publishes only `work_items` (one `[begin, count]` per piece) and `item_counts[0] = pieces`. `handoff_states` is written by the device. The Host does not write it.

All three Metal kernels are launched. When the piece count in `item_counts[0]` is smaller than the stage number, that stage returns immediately. Stage 0 reads `initial_state`. Later stages read the `handoff_states` written by the previous piece. The piece numbered `pieces - 1` writes the final state into `final_state`. Earlier pieces write `handoff_states`. Stages are ordered by the existing serial Metal encoder and a buffer barrier. The workspace of this fixed-length example has no `handoff_flags`. The flag protocol is `piece_handoff.metal` in `tasks/varlen_kda`. `taic-launch` (the `/* taic-launch … */` comment block in the device source; it is not a command and not a tool) is only a cross-audit. Dispatch follows the bundle's `execution_geometry.json`.

```mermaid
flowchart TB
  planner["kda_fixed_planner.c<br/>pieces = min(3, N)<br/>split static N evenly"]
  spans["Publish valid spans<br/>work_items: begin and count per piece<br/>item_counts 0 = pieces"]
  s0["Stage 0 kda_piece0<br/>start from initial_state"]
  bar01["Buffer barrier in the serial encoder"]
  s1["Stage 1 kda_piece1<br/>continue from handoff_states<br/>return immediately if fewer than 2 pieces"]
  bar12["buffer barrier"]
  s2["Stage 2 kda_piece2<br/>return immediately if fewer than 3 pieces<br/>only the last piece writes final_state"]
  planner --> spans --> s0 --> bar01 --> s1 --> bar12 --> s2
```

| N | pieces | work item `[begin, count]` |
| --- | --- | --- |
| 1 (`single`) | 1 | `(0, 1)`. Stage 1 and stage 2 return after seeing the piece count. Stage 0 writes `final_state` |
| 14 (`small`) | 3 | `(0, 5)`, `(5, 5)`, `(10, 4)` |
| 17 (`tail`) | 3 | `(0, 6)`, `(6, 6)`, `(12, 5)` |

The `paper` tier is `N=256`, `H=8`, `D=64`. The same formula yields 3 pieces. The capacity of `handoff_states` is two slots (at most 3 pieces need 2 handoffs), size `2 * H * D * D` fp32 elements.

## `tasks/kda` and `tasks/varlen_kda`

| | `tasks/kda` | `tasks/varlen_kda` |
| --- | --- | --- |
| Shape contract | Fixed `[N, H, D]`. `initial_state` / `final_state` are `[H, D, D]` | L1 fixes total length and piece count with `seq_lens`. There is also an L2 `capacity` tier. The V6 six tiers are L1 with `D=128`, `H=64/96`, `total_tokens=8192` |
| Sequence boundary | No `cu_seqlens`, no varlen case-domain, no capacity / resolved | `cu_seqlens` is a runtime input. Other legal splits of L1 are Evaluation Cases. L2 changes this call's total/count within capacity |
| What this page's example does | A native64 planner splits static `N` into at most 3 pieces. Three Metal piece stages hand off through `handoff_states` | Dyn-0's `prep_chain.metal` and `piece_handoff.metal` have been accepted on real Metal. V6's `chunked_gform.metal` is msl-single |
| Whether the Host reads this call's split | This planner reads only the static shape. It does not read a variable-length boundary | The L1/L2 Host Program may read this call's `cu_seqlens` and then write the work list |
| This page's original CPU acceptance | The task contract, planner bytes, and bundle preflight. Twelve focused CPU tests passed at that time | The V0–V6 mechanism and the V6-scale acceptance are in `docs/架构/varlen支持计划.md` |
| Conclusions this page itself does not publish | Later real-Metal correctness and fresh timing are in [seq-state-handoff-headroom.md](seq-state-handoff-headroom.md). A paid search has still not run, and this page publishes no number of its own | V6's 8.72×–10.38× is only versus naive Torch-MPS. It does not belong to the fixed-length bundle on this page |

## Current conclusion

Fixed-length KDA already has an independent OpSpec v2 standard task, `tasks/kda`, and a candidate-owned complex bundle example:
**native64 Host Program + three Metal device stages + fp32 state handoff**.
This page's own acceptance is **the task contract, the native planner, and the bundle offline/CPU**. Later real Metal correctness and fresh timing of the same bytes are recorded in [seq-state-handoff-headroom.md](seq-state-handoff-headroom.md). A paid model search is still unexecuted. Correctness/performance numbers cannot be published from this page.

This is not a rename of a single-sequence tier of `varlen_kda`. The fixed task has no `cu_seqlens`, varlen case-domain,
`total_tokens/num_seqs`, or capacity/resolved semantics.

## Standard task

`tasks/kda/` contains:

- `opspec.json`: a fixed `[N,H,D]` input ABI, `initial_state/final_state[H,D,D]`, fp32 recurrence;
- `reference.py`: an independent fp64 token-by-token oracle and normal/wide_range/outlier input generation;
- `baselines.py` + `baselines.json`: the registered `torch_mps` per-token baseline, used only for a future same-boundary timing;
- `known_good.metal`: an independent fixed-shape naive candidate. It does not treat the bundle planner as a Harness rule.

The tiers are `single(N=1)`, `small(N=14)`, `tail(N=17)`, and `paper(N=256,H=8,D=64)`.
The discovery default of `bind_task("kda", ...)` is small. `tcenv tasks` keeps the existing behavior of “prefer paper, and fall back to the task default tier when paper is missing,” so the default list shows `kda paper` and `varlen_kda mixed`.

## The candidate-owned complex bundle

The example is three real files:

| File | Role |
| --- | --- |
| `tests/support/golden/shared/hostprogram/kda_fixed_planner.c` | native64 C99 planner. It outputs the work list and the valid span |
| `tests/support/golden/metal/kda/host_piece_handoff.metal` | Three KDA piece kernels and the fp32 state handoff |
| `tests/support/kda_fixed_bundle.py` | Generates `host/execution_geometry.json` and packs an ordinary msl-bundle envelope |

The planner splits N evenly with `pieces=min(3,N)`:

- N=1: `[(0,1)]`;
- N=14: `[(0,5),(5,5),(10,4)]`;
- N=17: `[(0,6),(6,6),(12,5)]`.

It publishes only the valid span of `work_items` and `item_counts`. It does not write device-owned handoff state.
This planner depends only on the static shape. It does not pretend to be input-driven scheduling or a Host performance optimization.

On the device, each stage handles one piece: stage 0 starts from `initial_state`, later stages continue from
`handoff_states`, and the last active stage writes `final_state`. Stages use the existing serial Metal
encoder plus a buffer barrier. They do not use a cross-threadgroup spin. `taic-launch` is only an executor cross-audit.
Dispatch still takes the bundle's ExecutionGeometry as authoritative.

The Harness did not add a KDA-specific planner, a task-name registry, or a scheduling rule. The split, the work list, the stages, and the handoff
all belong to the candidate.

## Non-GPU acceptance that has been run

The node counts below are acceptance snapshots from when this page was completed, not live test counts.

`tests/shared/test_kda_fixed.py` and `tests/backends/metal/test_kda_bundle.py` together are **12 passed**:

- The fixed ABI contains no varlen boundary. The final-state shape and the workspace capacity are correct.
- A handwritten single-token recurrence proves “decay the current state first, then compute the residual.”
- normal/wide_range inputs are replayable and the initial state is nonzero. The baseline package is closed.
- The native planner publishes the work spans above byte for byte on single/small/tail. A change in the target view does not change the result.
- The bundle preflight keeps the native Host and the three stages `kda_piece0/1/2`.
- A single device source cannot impersonate a bundle. A missing `host/tiling.c` is refused with a typed error.

Task discovery, frozen migration, and the v2 mapping regression are **78 passed, 1 existing conditional skip**. The OpSpecError fallback of `tcenv tasks`
is also fixed and has a regression test: a varlen task without paper no longer fails the whole task table.
The final full fast CPU suite is **4561 passed, 13 skipped**.

## What this page's acceptance did not run at the time

The four items below were not in this page's CPU acceptance. A later SEQ test covered the same bundle on real Metal with `evaluate_candidate(..., track_id="msl-bundle")`. A paid search has still not started. What was listed to check at the time was:

1. output + final_state of small/tail/single;
2. the actual host span, the three-stage dispatch, the buffer barrier, and workspace poison;
3. negative cases such as a missing/stale handoff, a skipped producer, and a wrong final-state;
4. the identity and E2E timing boundary of search and fresh confirmation.

Paid `taic run/resume` is still unauthorized and unstarted. This example is not V6 performance evidence and is not a new P3 publication conclusion.
