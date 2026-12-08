[English](KDA 怎么做.en.md) | [简体中文](KDA 怎么做.md)

# How KDA / CAKE2 do it: an early design memo

Status: an early design memo, aimed at the multi-Track plan draft of that time (the draft itself is no longer in the working tree; the §4.1 / §4.3 / §5.2 cited here have no corresponding file today). The `opspec-to-msl`, `triton-spec-to-msl`, and `host_device_bundle` that appear in the text are not current Tracks. The current registry is [backends/metal/tracks.json](../backends/metal/tracks.json) (`msl-single`, `msl-bundle`, and `tilelang-pipeline` `/1`, `/2`, `/3`, of which only `/1` is `interface_only`). The derived scalars, per-stage binding, and per-shape specialized switching proposed in section 1 are all implemented today. See the status note in that section.

## What to read here, and what the abbreviations mean

This memo compares what an external system fixes at the call boundary with what this project still restricted at that time. Read the status paragraph above and the status note in section 1 first. A historical proposal is not today's operating manual.

| Abbreviation or term | One-sentence meaning |
| --- | --- |
| KDA | NVIDIA Kernel Design Agents, work that uses coding agents to generate and optimize GPU kernels |
| CAKE2 | In this article, Huawei Ascend CANNBot-CAKE's operator-generation and delivery path. It is neither Qingwei NPU nor a ShapeForge Track |
| ABI | Application binary interface. Here it broadly covers the handoff contracts for task semantics, memory, Host/Device calls, and delivery |
| Host Tiling | CPU-side work that decides partitions, work items, and launch parameters from input shapes |
| Track | A route for delivering, validating, building, executing, and evidencing a candidate. It is not a synonym for a DSL |
| Shape | The size of each tensor axis. Different shapes of one operator may need different specialized implementations |

> Snapshot and verification boundary: project facts were checked against the registry and v2 protocol on 2026-11-26. Section 3 combines KDA and CAKE2 into one “single-run correctness, repeated timing” sequence without per-claim upstream source anchors. That generalization is **unverified** and must not be read as the uniform behavior of every external path.

```mermaid
flowchart LR
  A["External task contract<br/>inputs, outputs, semantics"] --> B["Candidate owns its internals"]
  B --> C["Host precomputation and partitioning"]
  B --> D["One or more Device Kernels"]
  C --> D
  D --> E["Independent correctness and timing"]
  E --> F["Delivery under current Track and evidence rules"]
```

Comparing **KDA (NVIDIA Kernel Design Agents)** and **CAKE2 (Huawei CANNBot-CAKE)**, this early memo summarizes their lesson as follows: **the system fixes the operator's external call boundary, while the candidate decides how to split internal kernels, define Tiling structs, and dispatch by Shape.** In ShapeForge, that freedom remains bounded by the task contract, declared resources, safety, and evidence. It does not permit arbitrary Host includes, undeclared resources, or sandbox escape.

Following the principle “learn industrial practice, and do not restrict kernel-candidate ability,” here is how KDA / CAKE2 handle these 4 points, set beside the **4 remaining invisible constraints** in the plan of that time:

---

### 1. Kernel parameters and Host Tiling: CAKE2 / KDA let the candidate define Tiling parameters, while §4.1/§4.3 of that plan locked scalar parameters to the raw `opspec` fields

* **How KDA / CAKE2 do it**:
  * **CAKE2 (Ascend)**: the operator contract locks only the external input/output tensors and the raw attributes, but the candidate itself defines a **`TilingData` struct** and a **`TilingFunc` (Host C++)**. The candidate can precompute any derived parameter on the Host CPU (for example `1.0f / sqrt(d)`, the fast integer-division magic numbers `magic/shift`, the per-core start/end offset of Split-K, the tail size `tail_m`, and a dynamically chosen `tiling_key` branch), pack them into `TilingData`, and pass them to the kernel, so each GPU/NPU thread does not repeat an expensive scalar division and branch inside the kernel.
  * **KDA (CUDA C++ / PTX)**: the outside locks only one `launch(...)` entry. Inside, the candidate can write several `__global__` helper kernels with different signatures (for example Kernel 1 transposes/pads into Workspace, Kernel 2 does the main matrix multiply, Kernel 3 does the Split-K reduction). The parameter struct of each sub-kernel is entirely the candidate's decision.

* **Constraints still left in the plan of that time**:
  * Look at **§4.1 (contract-constant convergence)** and **§4.3 (scalar parameter width/type must match the contract)**: the kernel's scalar slots could only be the raw dimension symbols in `opspec.json` (such as `M, N, K`) and the raw `attrs` (such as `EPS`), and every kernel in a multi-stage pipeline had to match that fixed signature strictly.
  * On Metal that meant:
    1. **The candidate could not pass any Host-precomputed derived scalar into the kernel** (such as `num_tiles`, `inv_N`, `stride_batch`);
    2. **A helper kernel in a multi-stage pipeline (an init kernel, a reduction kernel) was forced to declare a long list of contract tensors and scalar slots it did not use**;
    3. **The candidate could not switch Kernel specializations (`tiling_key` / template branch) from the runtime `(M, N, K)` size** (for example a small `M` takes a GEMV kernel, a large `M` takes a Tile GEMM kernel).

> Status note: all three are open today. Only a floating-point derived scalar still has to go around:
>
> - a stage's `derived_scalars` can `setBytes` integer derived scalars by name (MSL `int` / `uint` / `long` / `ulong`, 4 or 8 bytes by their width, and they must be read-only parameters);
> - a floating-point derived quantity is not among them. It can only be written into the workspace the task provides or into the candidate's own scratch, or computed inside the kernel;
> - each stage binds only the tensors it reads and writes;
> - `when` decides whether that stage is active from the instance's symbol values;
> - `taic-launch`'s `grid` / `threads` already take symbolic arithmetic expressions (such as `grid=C*OC/64`).
>
> The source is the geometry closed-set section of [v2协议参考.md](架构/v2协议参考.md) and `tcenv/backends/metal/stage_binding.py`.

* **How to open it fully in the KDA / CAKE2 way (a proposal written for the draft at the time; the substance of items 1 and 2 is implemented by the mechanism in the status note above. A `role: output` tensor that is written then read across stages still needs the task to declare it `read_write`. Item 3 was not adopted: the current registry has no `host_device_bundle`)**:
  1. **`taic-launch` supports symbolic expressions, conditional branches, and candidate-defined derived scalars (Derived Scalars)**: let the candidate compute `grid/threads/threadgroup/workspace` in the launch block with `symbols/attrs` arithmetic expressions (such as `grid=(ceil_div(N, 256), M, 1)`), declare derived scalars and pass them into the kernel, and route to different specialized kernels inside the candidate file by a dimension condition (such as `when M <= 16`);
  2. **A multi-stage pipeline supports per-stage argument binding (Per-Stage Argument Binding)**: let one helper stage bind only the contract tensors/workspace/scalars it actually reads and writes (omission defaults to binding every slot), and a `role: output` tensor is naturally allowed to be written then read across stages (a read-write intermediate accumulation);
  3. **Also allow `host_device_bundle` (or a C++ Launch entry) on Mac as a higher Track**: do not confine `host_device_bundle` to the NPU. When Metal later needs to be pushed to the limit (or mixed with C++/assembly scheduling), the candidate can likewise hand in a `Host Tiling + Metal Kernel` bundle. The Mac and NPU architectures would be fully isomorphic.



---

### 2. Problem specification (prompt input): KDA / CAKE2 take `reference.py` directly as the exact mathematical specification and do not maintain two code descriptions

* **How KDA / CAKE2 do it**:
  * CAKE2's entry for the Agent is `op_desc_template.json` (a fixed-version field list) plus `<op>_reference.py` / `<op>_custom.py`. KDA's contract is text items (Objective / Inputs / Correctness / Constraints / Validation / Evaluation / Promotion) plus an eval command. Neither uses this repository's `opspec.json`. This repository's `opspec.json` + `reference.py` is a different design.
  * The reason is simple: for a complex operator (FlashAttention, a Mamba2 state scan, MoE routing, RoPE), natural language or a one-line `formula` cannot state the boundary conditions (for example a mask diagonal offset, which intermediate is promoted to FP32 accumulation, the broadcast-axis order). The `reference.py` the author must fill in is itself the most exact, unambiguous mathematical definition.

* **How the plan was changed (done)**:
  * The v2 task text already renders the OpSpec statement together with `reference.py`. What `taic/kernel_agent.py` writes is “the specification is the OpSpec statement and the derived ABI above; there is no Triton source. The read-only reference implementation below is the scoring oracle” (only a `sem_*` semantic-recovery problem uses `display.json.spec_text` to cover what is hidden).
  * The `triton-spec-to-msl` Track is no longer needed. The v1 Triton statement (`track.json` / `kernel_triton.py`) is retired. A v2 task directory that contains these marker files is refused. See [v2协议参考.md](架构/v2协议参考.md).



---

### 3. Evaluation isolation of in-place update (In-Place `read_write`): KDA / CAKE2 strictly separate “single-step verification” from “multi-step timing”

* **How KDA / CAKE2 do it**:
  * A large share of high-performance operators in industry update in place (incremental KV Cache writes, in-place RoPE rotation, in-place residual accumulation `x += f(x)`, an optimizer step).
  * When evaluating this kind of operator, they split the flow into two steps that do not interfere:
    1. **Correctness Pass (single-step verification)**: clone a clean input → run the candidate kernel **once** → check Guard Band overrun + check that the output / in-place tensor contains no illegal `NaN/Inf` + compare error against `reference.py`;
    2. **Benchmark Pass (continuous multi-round timing)**: after warmup, launch $N$ times in a row inside one CommandBuffer (for example 100 times) and measure pure hardware latency → **check only whether the Guard Band overruns. Never do a numeric or overflow check on a tensor that was iterated in place 100 times** (because `x *= 1.5` run in place 100 times in a row must overflow to `Inf` under FP16 — multiplication is exponential growth; `x += y` is only linear growth, and whether it overflows depends on `y` and the initial value — but none of that is a kernel bug).

* **How the plan should change**:
  * Add one sentence at **the last paragraph of §4.3 (replay and differential isolation of `read_write`)**: **“Correctness differentials and finite-value/NaN checks of the result run only on an independent input copy of a single execution. After continuous multi-round timing (benchmark reps), do not redo a numeric differential on a `read_write` tensor that was iterated in place, and do not fail a candidate because of numeric accumulation/overflow. The guard band, the residual probe / full-round probe of scratch, and the recheck of the read-only input snapshot still run as before.”**



---

### 4. Compiler options and unlocking hardware instructions: do not lock compiler flags to a single default tier

* **How KDA / CAKE2 do it**:
* In platform C / assembly generation, many limit optimizations (for example Metal's `simdgroup_matrix` hardware matrix multiply, fast-math fused multiply-add, or a particular compiler-macro switch) depend on compiler options.

> This section was unfinished in the original. It is missing the two parts “constraints still left in the current plan” and “how to change it.” In the current implementation the only compiler option a candidate can choose is the math mode of `taic-launch`: `math fast` / `math safe` / `math relaxed`. There is no other flag, and the candidate cannot choose an MSL version or an include outside `<metal_*>`. See [v2协议参考.md](架构/v2协议参考.md) and [评测.md](架构/评测.md). Hardware matrix multiply such as `simdgroup_matrix` is not a compiler switch. The candidate uses the builtin directly in MSL.

