[English](gemm-splitk-headroom.en.md) | [简体中文](gemm-splitk-headroom.md)

# GEMM Split-K: feasibility conclusion against implementing it

> **Snapshot scope**: this is the P2-L measurement snapshot checked against the archive on 2026-11-26, not a new measurement taken that day. Historical numbers stay unchanged. For current status see [AGENTS.md](../../AGENTS.md).

## Read first: what Split-K is and why this stopped

**Split-K** divides the GEMM reduction dimension K into parallel pieces and then combines their partial sums. It can help only when output parallelism is insufficient and the waiting saved can pay for partial-sum traffic and reduction.

| Term | Plain-language meaning | Role in this note |
| --- | --- | --- |
| partial | The fp32 partial sum produced by one piece of K | Split-K must write, read back, and reduce it |
| launch floor | The time lower bound imposed merely by launching the required stages | On small, the two-stage floor already exceeds the complete existing candidate |
| probe | A deliberately incomplete diagnostic kernel | Measures only a floor, with `not_a_candidate=true` |
| roofline | A model boundary from compute or bytes and hardware capability | Paper is already near the compute floor, leaving little room to pay for extra traffic |
| headroom | Room that might still be recovered relative to the current bound | Neither a target that must be consumed nor publication evidence |

```mermaid
flowchart TD
  q["should the K dimension be split?"] --> p["inspect small and paper separately<br/>parallelism, launch floor, and traffic"]
  p -->|small| sfloor["two-stage no-fill floor: 7.0390 µs"]
  p -->|paper| pgrid["1024 output threadgroups already<br/>and near the compute floor"]
  sfloor --> scost["partial writes, reads, and reduction still follow"]
  pgrid --> pcost["Split-2 adds at least a 64 MiB round trip"]
  scost --> stop["do not implement Split-K"]
  pcost --> stop
  stop --> note["diagnostic snapshot; no new candidate or publication"]
```

P2-L only answers whether Split-K is worth implementing. It does not add a candidate, and it does not treat a probe as a performance publication. The conclusion rests on the measured launch floor, the existing P3 candidate, output parallelism, and scratch traffic.

## small

The existing P3 candidate is **1.8763 µs**, and the MLX baseline is **2.2444 µs**. A real runtime probe of the GEMM ABI, measured on an incomplete kernel, gave:

- single-stage wall-clock median: 2.9669 µs;
- two-stage, no-fill wall-clock median: **7.0390 µs**;
- two-stage GPU median: 4.7752 µs.

These kernels are intentionally incomplete, with `not_a_candidate=true`, and they carry no correctness or candidate-performance meaning. The two-stage floor is already **3.75×** the existing candidate, and it exceeds the MLX baseline. Real Split-K partial computation and the reduction would only add more time. The fp32 partial write plus read for Split-2 also needs at least 1 MiB of traffic, about 1.991 µs even at the calibrated peak. small therefore does not implement Split-K.

## paper

The existing paper candidate is **1160.09 µs**, the MLX baseline is **1155.36 µs**, and the measured fp16 roofline is about **1163.48 µs**, already close to the compute lower bound. The current grid is 32×32, that is **1024 output threadgroups**, so there is no shortfall in output parallelism that Split-K would need to increase.

The fp32 partial write plus read per split is 32 MiB. Split-2 totals at least **64 MiB / 127.42 µs**, about **10.98%** of the current candidate, before counting the reduction output and the extra stage. There is no compute headroom that could pay for that, so paper likewise does not implement Split-K.

`experiments/gemm_splitk_probe.py` can rerun the real Metal floor. `P2-L/evidence/analysis.json` is computed by `tests/support/gemm_splitk.py` from that floor and the fixed P3 anchors. The conclusion cannot be hand-edited. CPU tests recheck the formula and the rejection reasons. The real Metal node reruns the probe and checks only the rejection condition. It does not pin wall-clock floating-point values to exact equality.

This phase records `implementation_started=false`, `candidate_source_added=false`, and `publication_allowed=false`. ScratchSpec has no Split-K-specific type. Scratch has only the four fields `name` / `dtype` / `size_terms` / `init_policy`. If a future task really lacks output parallelism and the reduction cost can be covered, it may still declare only one scratch block with those fields. It does not add a type. A SHARED success on conv2d is not a reason to force the same pattern onto other tasks.
