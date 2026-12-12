[English](KDA-CAKE2-与ShapeForge的ABI设计深度对比.en.md) | [简体中文](KDA-CAKE2-与ShapeForge的ABI设计深度对比.md)

# What an ABI actually fixes: a deep design comparison of KDA, Ascend CAKE2, and ShapeForge

> **This document is written for a technical intern who does not necessarily write kernels.**
>
> We answer three questions:
>
> 1. Why are the ABIs of KDA, Ascend CAKE2, and ShapeForge designed the way they are?
> 2. Does a fixed ABI limit a candidate's freedom of algorithm?
> 3. If there is simply no ABI, and the candidate brings its own inputs, outputs, and launch code, what goes wrong?
>
> The conclusion first:
>
> **An ABI always creates a constraint. A reasonable ABI fixes only "how two independent components hand work to each other." It should not fix "how the candidate computes inside."**
> The difference among the three is not only a different parameter list. It is a different assumption about **hardware, lifetime, the trust boundary, performance measurement, and delivery responsibility.**

> **Boundary of the current status:**
>
> - ShapeForge follows the current **native64 C99 Host Program + Metal** path. It no longer uses a Wasm/Wasmtime virtual machine.
> - The production Tracks that have already been accepted all run on Metal (`msl-single`, `msl-bundle`, and `tilelang-pipeline` `/2` and `/3`). The Qingwei NPU has only flow, data, protocol, and identity simulation,
>   and must keep `simulated=true` and `publication_allowed=false`.
> - The CAKE2 in this document faces **Ascend NPU / CANN**. It is not the Qingwei NPU.
> - KDA's public kernel numbers come from NVIDIA devices. CAKE2's delivery faces Ascend. This document does not compare their performance multiples,
>   and it does not treat an upstream result as a measurement on this machine.
> - External judgments are limited to the fixed source-review versions listed at the end. They are not a permanent assertion about a future upstream version.

---

## What to read here, and what the abbreviations mean

Read the term table and handoff diagram below, then the five-layer split in section 2. The core question is not “who has fewer parameters,” but who owns semantics, resources, scheduling, timing, and evidence.

| Abbreviation or term | One-sentence meaning | Where it is used |
| --- | --- | --- |
| ABI | Application binary interface. This article also discusses adjacent contracts for task semantics, memory, delivery, and evidence | It compares boundaries throughout, without flattening five layers into one parameter list |
| KDA | NVIDIA Kernel Design Agents. The review mainly examines the CUDA call and preparation lifecycle of its public KDA kernels | `prepare/run`, work items, and CUDA Graph |
| CAKE2 / CANN | CAKE2 means Ascend CANNBot-CAKE; CANN is the Ascend software stack | `TilingData`, `TilingKey`, and native operator projects |
| Host / Device | Host means CPU-side preparation and scheduling; Device means the actual GPU/NPU computation | It separates who partitions, who computes, and who owns timing |
| varlen | Variable-length sequences; this article uses `cu_seqlens` to describe their boundaries | KDA input partitioning and ShapeForge variable-length tasks |
| CTA | CUDA's cooperative thread block, the scheduling work unit in the KDA examples | Work-item assignment and internal handoff |
| LPT | Longest Processing Time, a load-balancing heuristic that handles long work items first | KDA Host work assignment, not a fixed ShapeForge policy |
| E2E | End to end; includes the Host and Device work that the contract requires in the timing boundary | The timing boundary, not pure kernel time |
| MSL | Metal Shading Language, Apple GPU's shading language | ShapeForge Metal Tracks and Device kernels |
| Track | A route for candidate delivery, validation, build, execution, and evidence | ShapeForge's four available Metal Tracks and one `interface_only` version |
| native64 C99 Host Program | The candidate's native 64-bit C99 scheduler running in a restricted worker today | It replaced historical Wasm and is not an interpreted virtual machine |

> Snapshot note: external mechanisms apply only to the pinned source-review versions at the end; project facts were checked on 2026-11-26. Performance records and protocol states from different dates must not be stitched into a claim about “today.”

```mermaid
flowchart LR
  A["Task semantics<br/>what to compute and what is correct"] --> B["External ABI<br/>how work is handed over"]
  B --> C["Candidate internals<br/>algorithm, partitioning, resources"]
  B --> D["Independent harness<br/>safety, timing, identity"]
  C --> E["Build and independent acceptance"]
  D --> E
  E --> F{"Contract and evidence pass?"}
  F -->|"Yes"| G["Keep a reproducible result"]
  F -->|"No"| H["Reject or retain only a failure record"]
```

## 1. Build the most important intuition first

Think of one operator execution as "a restaurant asking an outside cook to make a dish."

The restaurant at least has to agree with the cook:

- what each ingredient on the order is;
- which ingredients must not be changed;
- where the finished dish is plated;
- where a half-finished dish may be put;
- when the kitchen counts as having started work;
- how the dish is accepted at the end.

Those are the handoff boundary.

The restaurant does not need to prescribe:

- which recipe the cook uses;
- how many cuts;
- how many teams;
- which team goes first;
- how a private transfer label is encoded.

**The ABI is the order, the plate, and the handoff rules. It should not be the recipe.**

But an ABI is not only "how many parameters a function has." In a real GPU/NPU system it also includes:

- parameter order and names;
- dtype, shape, stride;
- memory addresses and alignment;
- 32/64-bit pointer width;
- read/write permission of a buffer;
- the size and the valid region of workspace;
- when an object is created, reused, and destroyed;
- which step the Host owns and which step the Device owns;
- which writes take effect when there is an error;
- which code, input, and evidence this call corresponds to.

So **two implementations can both be called `run()` and still have completely different ABIs.**

---

## 2. Separate five layers first: they are often all called "ABI"

To avoid an apples-to-oranges comparison, separate the five layers first.

| Layer | The question it answers | ShapeForge's main carrier |
| --- | --- | --- |
| **Task semantic contract** | What to compute, and what a legal input and a correct result are | `opspec.json + reference.py` |
| **External memory / call contract** | How tensors are passed, who may write, and where the output is | `TensorMemoryContract` |
| **Delivery and execution contract** | Which files the candidate submits, which stages there are, and how it is launched | CandidateArtifact, Track, ExecutionGeometry |
| **Native Host ABI** | How Python/the worker calls the candidate C planner, and how pointers and spans are checked | The generated `host_contract.h`, `sf_native_invoke()` |
| **Evidence identity** | Which code, input, geometry, and environment this build and this measurement actually correspond to | candidate/build/evaluation identity, HostRunEvidence |

KDA and CAKE2 also have these layers, but they do not necessarily have independent, versioned types the way ShapeForge does.

So:

- KDA's `prepare/run` is mainly **the candidate lifecycle and the call boundary**;
- KDA's `(word0, word1)` is **the Host→Device work-item format inside one candidate**;
- CAKE2's `TilingData` is **the data handoff from CANN Host Tiling to the Device kernel**;
- CAKE2's `TilingKey` is **the key that selects an implementation variant**;
- ShapeForge's `OpSpec` is **the primary task-semantic contract**. It is not a replacement for a KDA work item;
- ShapeForge's `host_contract.h` is **the ABI by which the worker calls the candidate Host Program**. It is not a general struct that must be stuffed directly into a Metal kernel.

**These names cannot be drawn as equal signs.**

---

## 3. Why the three ABIs grew into different shapes

One table for the design goals:

| System | Primary design goal | Who the ABI mainly serves | The main cost |
| --- | --- | --- | --- |
| **KDA kernels** | Extreme performance on a known KDA operator and NVIDIA hardware | A specific `kda_forward` call, a CUDA kernel, graph replay, CTA scheduling | Tightly bound to the task shape, CUDA pointers/descriptors, the synchronization model, and the prepare lifecycle |
| **Ascend CAKE2** | Let an agent generate an Ascend-native operator project that can be compiled, installed, bound, and evaluated | CANN Host Tiling, AscendC Device, TilingKey, package/PyBind | Tightly bound to the CANN/Ascend toolchain, the project structure, and the variant delivery method |
| **ShapeForge** | Let a person or an LLM freely submit a candidate, while an independent harness checks, measures, and keeps evidence uniformly | OpSpec, a general Candidate/Track, a worker-native Host ABI, the Metal runtime, the evidence chain | Resources must be declared explicitly, worker/ABI checks must be accepted, and a stricter identity and timing responsibility is carried |

This is not "who designed it absolutely better." It is:

> **KDA serves a specific high-performance implementation first. CAKE2 serves an Ascend-native project first. ShapeForge serves candidate freedom and independent trusted acceptance first.**

Different design goals make different ABIs.

---

## 4. KDA: designed for a specific KDA task and high-performance CUDA execution

### 4.1 The external call boundary is already clear

The shared task entry of a KDA forward implementation is:

```python
run(
    q, k, v, g, beta,
    A_log, dt_bias, scale,
    initial_state, cu_seqlens,
) -> (output, final_state)
```

The public README also fixes representative ABI facts:

- `q/k/v/g` are bf16, shape `[1, T, H, 128]`;
- `beta` is bf16;
- `A_log` and `dt_bias` are fp32;
- `initial_state` and `final_state` are fp32;
- `cu_seqlens` is int64 `[N+1]` or `None`;
- `D=128`, and the state uses a specific V-first recurrent layout.

This is a **task ABI of a specific operator**. It lets three completely different implementations — CuTe, TIRx, and static PTX — be compared around the same mathematical task.

It does not require the three implementations to use the same internal kernel, the same scheduler, or the same work-item format.

### 4.2 `scale` shows that "the same parameter name" is not the same ABI

In the TIRx wrapper, `scale` is converted to a Python `float`:

```python
data = {
    # ...
    "scale": float(scale),
}
```

In ShapeForge's current `varlen_kda` OpSpec:

- `cu_seqlens` is an **i32 tensor**;
- `scale` is an **fp32 input tensor `[1]`**;
- `q/k/v/g` may be fp16 or bf16 in the declared tier;
- shapes use symbols such as `total_tokens/H/D`, rather than permanently fixing `D` at 128.

So even if both sides write:

```text
q, k, v, scale, cu_seqlens
```

the call bytes or the Python parameters cannot be converted into each other directly without an adapter.

**The same name is not the same ABI. Type, container, shape, precision, and lifetime must all agree.**

### 4.3 `prepare/run` separates "prepare" from "replay"

A typical TIRx process is:

```text
prepare(*inputs)
   ├─ 分配 output / final_state
   ├─ 编译和准备 tensor maps
   ├─ 建立 Host work list
   ├─ warmup + synchronize
   └─ 记录私有 CUDA Graph
          ↓
       launch()
          ↓
       replay，并返回准备好的输出 buffer
```

The PTX route also provides a prepared launch, and it emphasizes Host scheduling, the descriptor table, and the graph lifecycle.

This is very well suited to answering:

> **How fast is a kernel that has already been prepared, when it executes under a fixed binding and launch plan?**

Its ABI is therefore not a single function call. It also includes:

- which objects are created in `prepare`;
- which input addresses are captured by the launch closure or the graph;
- which descriptors can be reused;
- whether the output buffer returns the same one every time;
- which preparation must be redone when the current input changes.

All of those are part of the ABI lifetime.

### 4.4 KDA's work-item bit layout is an ABI inside the candidate

TIRx's `_host_item_table` generates `(word0, word1)` for each CTA:

```text
word0:
  token offset 的拆分 bits
  + valid rows
  + handoff source/destination
  + first/last

word1:
  sequence
  + head
```

The token offset is packed into 21 bits, and the code also checks explicitly:

```python
assert T < (1 << 21)
assert T * H * D < (1 << 31)
```

This is an excellent and very specific engineering decision:

- compress scheduling information into a small word width;
- reduce the amount of data in the Host→Device table;
- let the Device kernel decode with a fixed bit operation;
- optimize together with a fixed chunk, CTA scheduling, and the handoff protocol.

But it is not a general ABI, because:

- the bit positions are agreed jointly by this Host and Device source;
- the 21-bit token cap comes from that layout;
- the meaning of first/last/handoff depends on that algorithm;
- Metal or another candidate may choose a completely different work item;
- after a different chunk, state layout, or scheduler, this encoding may no longer be reasonable.

**It is a high-performance private ABI inside a KDA candidate. It should not be promoted into ShapeForge's global schedule format.**

### 4.5 KDA's low-level ABI is deeply bound to the CUDA execution model

In the PTX shims you can see:

- `TensorView`;
- a raw pointer;
- a TMA descriptor/table;
- a kernel argument array;
- grid/block/stream;
- a handoff flag address;
- CUDA graph and stream capture.

The Host and the Device do not only share a few Python tensors. They also share:

- pointer values;
- descriptor lifetime;
- the kernel parameter layout;
- synchronization and stream semantics;
- ownership of flag/state.

These designs let a specific NVIDIA implementation work efficiently. They cannot be moved to Metal directly.

### 4.6 Why KDA is designed this way

Because what it mainly optimizes is:

```text
已知任务 ABI
+ 已知 NVIDIA 硬件
+ 已知高性能候选
+ 已准备计划的重复执行
```

It prefers to eliminate:

- repeated Host scheduling;
- graph rebuilds;
- repeated descriptor uploads;
- unbalanced CTA work assignment;
- Device decode cost.

It has no duty to provide a unified OpSpec, a candidate sandbox, a frozen geometry, or fresh confirmation for every ShapeForge operator.

**This is not a missing piece or a mistake. The design goal is different.**

---

## 5. Ascend CAKE2: designed for a CANN-native Host+Device project

### 5.1 `op_desc` is an entry summary, not a complete general ABI

The fixed-version `op_desc_template.json` contains:

```text
op_name
category
description
shape_info.input_shapes / output_shapes
attributes
test_cases
```

It is suitable for telling the agent:

- what the operator is called;
- what the representative inputs and outputs are;
- which attributes there are;
- which test cases to start from.

But the template itself does not fully express what ShapeForge needs:

- the final value of `read_write`;
- alias;
- workspace lifetime;
- a complete semantic domain;
- the authority of tolerance/error-scale;
- work accounting;
- baseline identity;
- build/evaluation identity.

This does not mean CANN itself cannot express these concepts. It means: **this CAKE2 example template cannot directly become ShapeForge's second primary contract.**

### 5.2 The Python side connects evaluation through Model / ModelNew

CAKE2's `evaluate.py` loads, separately:

```text
<op>_reference.py  → Model
<op>_custom.py     → ModelNew
```

Then:

- create inputs from the test case;
- run reference and custom;
- also do a three-way numeric comparison with a CPU fp64 golden;
- then measure performance.

The Python calling convention here serves the agent project and the evaluation pipeline. It lets different Evo variants reuse the same reference, wrapper, and test entry.

But Python `ModelNew(*inputs)` is only the outer API. The real Host+Device handoff is in the CANN project below.

### 5.3 Host Tiling is part of the native C++ project

In CAKE2's FlashAttention migration example, the Host side has:

```cpp
static ge::graphStatus TilingFunc(gert::TilingContext* context)
```

It is responsible for:

- reading attrs;
- setting the block dim;
- filling `FlashAttentionCustomTilingData`;
- `SaveToBuffer(...)` writing the raw tiling buffer;
- setting the actual tiling data size;
- computing and filling workspace sizes;
- returning the execution status.

Its structure is:

```text
输入 shape / attrs / platform
           ↓
     Host TilingFunc
           ↓
 TilingData + workspace sizes + block dim (+ TilingKey)
           ↓
       CANN runtime
```

This is a native operator ABI: the Host is no longer a small script interpreted temporarily at runtime. It is part of what is formally compiled, installed, and delivered.

### 5.4 The Device receives data through a fixed entry and a tiling buffer

The corresponding Device entry is similar to:

```cpp
extern "C" __global__ __aicore__ void flash_attention_custom(
    GM_ADDR q,
    GM_ADDR k,
    GM_ADDR v,
    GM_ADDR out,
    GM_ADDR workspace,
    GM_ADDR tiling);
```

Then:

```cpp
GET_TILING_DATA(tiling_data, tiling);
int S1 = tiling_data.S1;
int S2 = tiling_data.S2;
// ...
```

Two key handoffs happen here:

1. Python/CANN hands the external inputs, outputs, and workspace to the Device;
2. Host Tiling hands custom derived parameters to the Device through the tiling buffer.

The fields of `TilingData` are defined by the operator project. CANN macros and the serialization mechanism keep the Host and the Device in agreement about it.

This is quite different from KDA's `(word0, word1)`:

- the KDA example emphasizes hand-packed bits and CUDA scheduling;
- CAKE2 emphasizes a native struct, CANN serialization, and integration into the operator project.

### 5.5 TilingKey connects "the current situation" and "the specialized implementation"

A typical pattern in CAKE2 strategy material is:

```text
Host:
  根据 dtype / shape / mode / applicability
  计算 tilingKey
       ↓
Device:
  TILING_KEY_IS(...)
  选择对应的实现类或模板实例
```

For example:

- an ordinary dimension and a large HeadDim use different algorithms;
- fp16/bf16/fp32 use different template instances;
- traditional two-pass and Welford use different tiling keys;
- different implementations own their own TilingData fields.

What this solves is:

> **Inside the same operator project, which tiling and specialized implementation should the current input use?**

It is not:

- KDA's varlen work list;
- ShapeForge's Track;
- a general VariantRegistry;
- ShapeForge's fresh evidence.

It is the cooperative dispatch mechanism of CANN Host+Device.

### 5.6 Build, install, and PyBind are also part of the delivery ABI

A CAKE2 project also includes:

```text
op_host / op_kernel
   ↓
host library + device object + .run package
   ↓
安装到算子工作目录
   ↓
生成/加载 PyBind extension
   ↓
ModelNew 调用与 evaluate.py 评测
```

So its ABI is not only a struct in memory. It also includes:

- the operator-project directory convention;
- the compile products;
- the install location;
- the runtime library;
- the Python binding;
- how a variant is switched.

Evo variant switching in the fixed document installs the corresponding `.run` into a shared base directory, overwrites the current runtime, and then evaluates. It is first an engineering delivery and search flow. It is not a multi-Track identity protocol of the ShapeForge kind.

### 5.7 Why CAKE2 is designed this way

Because what it has to solve is:

> **How does a result generated by an agent become an Ascend-native operator that CANN can actually build, install, call, and evaluate?**

So it prefers to:

- keep the native execution efficiency of Host Tiling;
- use CANN's TilingData/TilingKey;
- align with AscendC's GM_ADDR, AIC/AIV, and workspace model;
- make build, install, bind, and test a complete engineering loop.

Moving it directly onto Metal does not automatically get the same performance or safety. It only moves CANN's assumptions along with it.

---

## 6. ShapeForge: layered for "an unknown candidate + an independent trusted harness"

What ShapeForge faces is not one fixed high-performance KDA implementation, and it is not a CANN project that has already been decided.

It may receive:

- a candidate written by a person;
- a candidate written by an LLM;
- a single-file MSL;
- a Host+Device Bundle;
- different algorithms and different internal resources;
- an implementation that is correct, wrong, unsafe, or deliberately cheating.

So it cannot only say "just call the candidate's `run()`." It has to split the boundary into several layers.

### 6.1 Layer one: OpSpec + reference fix the mathematical semantics

`opspec.json` fixes:

- tensor names and order;
- role, dtype, layout, stride, access;
- symbolic shape and attrs;
- cases, the semantic domain, and the tolerance;
- the necessary workspace capacity declaration;
- work accounting. The performance baseline is registered by an independent `baselines.*`.

`reference.py` gives an independent mathematical answer.

It **does not fix**:

- tile;
- grid;
- threads;
- num_warps;
- the planner;
- StagePartitioner;
- the candidate's optimization parameters.

For example, `varlen_kda`'s `work_items` declares a capacity and two u32 words, but the OpSpec document says explicitly:

> the **bit layout** of the token range, valid rows, sequence/head, first/last, and handoff source/destination **belongs to the candidate**; the capacity formula belongs to the ABI.

This distinction is very important:

```text
Harness 需要知道：最多多少项、每项多少字节、怎样保证不越界。
Candidate 自己决定：这些字节里的每一位是什么意思。
```

### 6.2 Layer two: TensorMemoryContract fixes the external memory facts

`TargetAbiDeriver` derives, from the semantic instance and the target limits:

- tensor identity;
- role/dtype/access;
- concrete shape/strides;
- global/workspace;
- accumulator dtype and the tolerance;
- buffer slot/resource caps.

It explicitly does not include:

- tile;
- grid;
- threads;
- launch constants;
- fallback geometry.

**This is the code-level boundary of "fix the handoff, do not fix the algorithm."**

### 6.3 Layer three: CandidateArtifact / Track / ExecutionGeometry fix the delivery

A candidate may take:

- `msl-single`: a single-file MSL + a declarative geometry;
- `msl-bundle`: a candidate Host Program + a Device kernel + schedule/resources;
- `tilelang-pipeline` (`/2`, `/3`): the DSL source `kernel.py` + the candidate's own `host/execution_geometry.json` (a `kernel_pipeline` geometry).

ExecutionGeometry belongs to the candidate. It describes:

- stage;
- kernel;
- grid/threads;
- `when`;
- workspace;
- derived scalars.

After the build, the complete geometry is frozen as `execution_geometry.json`, added to the artifact set, and then `provenance.artifact_set_digest` is recomputed.

So the ABI does not only say "how data is passed." It is also bound to "how it is actually launched."

### 6.4 Layer four: the native64 Host ABI fixes the handshake between the worker and the candidate planner

The current Host entry is:

```c
int32_t host_tiling(
    const SfHostInputs *inputs,
    const SfHostShapes *shapes,
    const SfHostTarget *target,
    SfHostWorkspaces *workspaces,
    SfHostResolved *resolved);
```

The related C structs are generated by the harness from the OpSpec/ABI.

Inside the function the candidate may still write:

- its own helper functions;
- a cost model;
- LPT, range-cut, divmod, or another planner;
- loops and a state machine;
- its own work-item bit encoding;
- handoff generation logic.

What is fixed is the entry and the safe handoff, not the planner algorithm.

### 6.5 Why the C compiler owns the layout, rather than Python guessing offsets

The current native ABI explicitly requires:

- a pointer width of 64 bits;
- the C compiler owns `sizeof`, alignment, and `offsetof`;
- Python does not read a raw struct;
- Python only calls the generated scalar/address accessors and `sf_native_invoke()`;
- the control machine does not `dlopen` the candidate library, and it does not touch a native pointer.

The actual compile and load happen only inside the bounded worker.

The reason is:

```text
Python  dict/JSON 的字段顺序
≠ C struct 的内存布局
≠ Metal buffer 的字节布局
≠ 另一种硬件上的自然对齐
```

If Python guesses for itself:

- whether there is padding after a `uint32_t`;
- whether a pointer is 4 bytes or 8 bytes;
- whether a struct is aligned to 4, 8, or 16 bytes;
- whether there is tail padding at the end of an array;

then a field the Host wrote may be read at a different position by the Device or by another piece of C code.

**Letting the compiler own the layout eliminates a whole class of hidden ABI bugs.**

### 6.6 Input ABI: small inputs are mapped, large inputs are a typed read

The current rule is:

| Input | What the Host sees | Why |
| --- | --- | --- |
| A mapped input such as `cu_seqlens` or a small scalar | A strongly typed read-only pointer and metadata | The planner usually needs to read it directly |
| A large input such as `q/k/v/g` | `id/numel/elem_nbytes` metadata | Avoid copying a large input into the Host by default |
| A large input that really needs to be read | A whitelist callback `sf_input_read_<dtype>(...)` | Control the id, the dtype, and the range, and record the interval that was actually read |
| A `read_write` input | Does not enter a writable view of the candidate Host | The Device owns it exclusively, so the Host cannot quietly change the input / final-value semantics |

Every fresh call still reads this call's inputs. Input values cannot be cached by the build, and an old plan cannot be reused.

### 6.7 Workspace ABI: capacity and the valid span are separate

Each workspace has:

- the actual address;
- `capacity`;
- `offset`;
- `count`;
- `elem_nbytes`.

It must satisfy:

```text
offset + count <= capacity
```

There are two different questions here:

1. **How much can be stored at most**: capacity, used for allocation and an out-of-bounds check;
2. **How much was actually written this time**: the valid span, used for commit and Device consumption.

If only capacity is fixed and the span is not, the Host may have written only 4 items while the Device reads 100 items at the maximum capacity, and then it reads old data or poison (term: poison, a stretch of sentinel bytes the harness fills into a buffer/workspace in advance; a value equal to that sentinel means nobody wrote that region).

If only the span field name is fixed and ownership is not, the candidate may retarget the workspace pointer at a read-only input, causing an overrun or an input tamper. So after the call, the pointer, the metadata, the guard (term: guard, the same sentinel bytes at the head and tail of a buffer; an out-of-bounds write damages it, and the check finds that), and the read-only inputs still have to be rechecked.

### 6.8 L1 and L2: the static shape and this call's resolved shape are separate

The current ABI also distinguishes:

- `SfHostShapes`: the compile-time / capacity shape;
- `SfHostResolved`: the real resolved scalars of this call.

For an L2 capacity instance:

- buffers are allocated by capacity;
- `total_tokens/num_seqs` are parsed from each real input;
- Python writes the resolved values every call;
- the candidate must not rewrite those fields;
- HostRun reads the actual values back from the ABI;
- correctness compares only the logical region, and padding is checked by the protocol;
- the same build can serve different resolved batches, with no recompile because total/count changed.

The CPU/protocol and real Metal mechanism of V5 L2 have been accepted. A continuous-batching mixture does not publish a speedup. The six V6 tiers and P2-F have separate records. A V6 multiple is only relative to the registered naive Torch-MPS baseline.

This says:

> **What the ABI fixes is the meaning of a shape and the storage boundary. It is not permanently freezing every input shape.**

### 6.9 Atomic commit: a failure must not leave "half an answer"

A Host call may commit a valid span and a resolved scalar only when it returns 0 and every check passes.

The atomic commit path is below. A failure branch does not let a partial new state enter the Device.

```mermaid
flowchart LR
  input["fresh 输入与合同快照"] --> planner["bounded worker<br/>native64 Host Program"]
  planner --> proposal["候选写入<br/>workspace span + resolved scalar"]
  proposal --> check{"返回 0，且合同、guard<br/>pointer/span 检查通过？"}
  check -->|否| discard["丢弃本次全部写入<br/>不向 Device 提交"]
  check -->|是| commit["提交有效 span<br/>与 resolved scalar"]
  commit --> device["Metal Device stages<br/>按冻结合同绑定"]
```

The following must discard this call's writes:

- a non-zero return;
- a native trap;
- a span out of bounds;
- a broken guard;
- a read-only modification;
- an illegal import;
- a worker timeout.

Otherwise this can happen:

```text
workspace A 已写入新计划
workspace B 仍是旧计划
resolved scalar 又是第三次的值
Device 却把三者拼在一起执行
```

This "partly new, partly old" state is more dangerous than a direct failure, because it can produce a wrong result that looks plausible.

### 6.10 Evidence identity is also part of the ABI design

ShapeForge does not only care that "it can be called." It also cares "which thing was called."

The core accounting is:

```text
candidate_sha256 == provenance.source_sha256

候选 entries
→ 编译
→ 冻结 ExecutionGeometry 加入 artifact set
→ 重算 artifact_set_digest
→ correctness / benchmark / fresh confirmation
```

A Bundle's candidate digest comes from a canonical manifest that contains only the candidate source entries. It is not the hash of the transport envelope.

A native Host also has:

- `program_sha256`;
- `assembled_host_sha256`;
- `native_sha256`;
- compiler/platform;
- `execution_backend=native-c99`.

`native.descriptor/native_digest` is used for a cross-audit. It does not replace the canonical candidate/artifact/evaluation identity.

So **changing the ABI is not only changing one header**: it may change the derived header, the real compilation unit, the native product, the execution behavior, and the evaluation identity. Old evidence cannot be inherited automatically.

---

## 7. Put the three sides in one ABI comparison table

| Comparison | KDA kernels | Ascend CAKE2 | ShapeForge |
| --- | --- | --- | --- |
| Main abstraction level | A specific KDA task API + an ABI inside a CUDA candidate | A CANN-native operator-project ABI | A layered ABI of a general task / candidate / execution / evidence |
| External entry | `run(...)`; some implementations also have `prepare(...)` | `ModelNew` / a custom wrapper / a CANN call | An OpSpec instance + a formal Track + a CandidateArtifact |
| Source of task semantics | The `kda_forward` task ABI and the benchmark | op_desc, reference, the project interface, test cases | Versioned OpSpec v2 + an independent `reference.py` |
| Representative `cu_seqlens` | An int64 tensor or `None` | Depends on the concrete operator project | The current `varlen_kda` is an i32 tensor, with explicit boundary/sentinel rules |
| Representative `scale` | A Python scalar; the TIRx wrapper converts it to `float` | Depends on op_desc / Host Tiling | The current task is an fp32 input tensor `[1]` |
| Output ownership | The TIRx `prepare` example allocates output/final_state and the launch returns them | Managed by the CANN/custom wrapper project | The harness allocates, initializes, restores, and compares by the contract |
| Host lifetime | prepare once, then a prepared launch/replay | A native TilingFunc + compile, install, and run | A native64 Host Program inside a bounded worker; a fresh call executes on the real input |
| Host→Device schedule data | A Python scheduler + work tables + a raw pointer/descriptors | TilingData + a raw tiling buffer + TilingKey | The valid span of the candidate workspace + frozen geometry + a typed binding |
| Internal work-item layout | Fixed by a specific implementation, such as 21-bit token packing | Defined by the concrete TilingData / project | Defined by the candidate. The harness owns capacity, span, safety, and identity |
| shape/variant selection | A shape planner, a retained implementation, a fallback | TilingKey, a shape regime, a template instance | A candidate ShapePlanner, one-of-N dispatch, an independent fallback |
| workspace | A CUDA buffer, a TMA descriptor, handoff state/flags | CANN workspace size and GM_ADDR | A declared capacity, a valid span, three initialization states, guard/poison |
| Native pointer boundary | Used inside CUDA/C++ shims and the concrete kernel | Used inside the CANN/AscendC project | Only inside the bounded worker. The control machine does not see a native pointer |
| Who owns the struct layout | Agreed jointly by the concrete Python/C++/CUDA/TVM components | CANN TilingData macros and the project's type system | The C compiler owns the C layout. Python uses only generated accessors |
| Failure-commit semantics | Decided by the concrete candidate, the runtime, and the fallback protocol | Decided by the CANN return status and the project implementation | A non-zero return, a trap, an illegal span, a guard, a read-only write, and the like are all discarded |
| Correctness judgment | The output/final_state and the numeric gate of a concrete benchmark | Evaluation such as reference/custom/CPU fp64 golden | Only `tolerances + scaled_error`, including the final `read_write` value |
| Timing boundary | A common benchmark prepares first, then measures launch/replay | Depends on the CAKE2 operator evaluation definition | Necessary Host work driven by the input is counted in E2E. A reusable build is reused by identity |
| Build and evidence identity | There is packing, a snapshot, and a benchmark record. It is not the local full protocol | There is a project, a package, an evaluation, and an Evo report. It is not the local full protocol | candidate/geometry/artifact/native/evaluation identity are accounted separately |
| Real hardware boundary | A concrete implementation such as NVIDIA CUDA / Blackwell | Ascend NPU / CANN | Metal in production. The Qingwei NPU is simulation only |
| Best suited to answer | How fast a prepared specific KDA kernel is, and how it is scheduled | How to deliver an Ascend-native operator that can be built and installed | How an unknown candidate is received and accepted independently, correctly, and reproducibly |

---

## 8. The same varlen example: what each of the three ABIs cares about

Suppose the input has:

```text
cu_seqlens = [0, 4, 12, 14]
```

That is, three sequences of length `4, 8, 2`.

### What KDA cares about

- organizing `(sequence, head, chunk)` into CTA work;
- how a long sequence is split;
- how LPT/range-cut balances the work;
- how `(word0, word1)` is compressed;
- how CTAs hand off to each other;
- how descriptors, the graph, and the launch are reused.

### What CAKE2 cares about

If it is expressed by a similar native project, it cares more about:

- how Host Tiling reads shape/attrs;
- which derived parameters TilingData holds;
- how much workspace is needed;
- how the block dim/TilingKey is chosen;
- how AIC/AIV, or the concrete Device implementation, consumes that data.

This does not mean CAKE2 ships a general KDA varlen planner.

### What ShapeForge cares about

- whether this call's `cu_seqlens` matches the contract;
- which input intervals the candidate actually read;
- whether the planner was written by the candidate itself;
- whether the work list exceeds the declared capacity;
- what the valid span is;
- whether handoff state/flags execute by the candidate's protocol;
- whether output/final_state is correct only in the logical region;
- whether Host work enters the timing boundary it should;
- what the candidate/geometry/artifact/input identity bound to this execution is.

### Where the same "split" sits in different layers

```text
len=4 切成 2/1/1 还是 4
```

This is an algorithm decision of the candidate planner. The ABI should not fix it.

```text
最多允许 3 个 piece，每个 work item 是 2 个 u32
```

This is the capacity and storage contract of the current concrete ShapeForge task/candidate declaration. The ABI needs to fix it.

```text
第 28 bit 表示 handoff destination
```

If the candidate chooses this encoding, it is a joint agreement of that candidate's internal Host+Device. It should not become a global rule for every candidate.

---

## 9. Does a fixed ABI limit the candidate?

**Yes. Any ABI limits something.** The question is whether the limit is in the right place.

### 9.1 Reasonable limits

| What is fixed | Why it must be fixed |
| --- | --- |
| External inputs and outputs, and dtype/layout | Otherwise inputs cannot be generated, buffers cannot be allocated, and results cannot be compared |
| read/read_write/write permission | Otherwise inputs cannot be protected and the final state cannot be checked |
| workspace capacity/span/lifetime | Otherwise an overrun, old data, and a partial commit cannot be prevented |
| The Host call entry | Otherwise the harness does not know how to call the candidate |
| Native pointers / struct layout | Otherwise different languages and components read the wrong bytes |
| Binding a stage to the actual dispatch | Otherwise the candidate's self-report and the hardware execution may differ |
| The timing boundary | Otherwise different candidates are not measuring the same thing |
| Candidate and build identity | Otherwise old evidence can be fitted onto a new implementation |

### 9.2 Unreasonable limits

If the ABI starts fixing the following, it has crossed the boundary of candidate freedom:

- every candidate must use KDA's `(word0, word1)`;
- every candidate must use CAKE2's TilingData/TilingKey;
- `D` can only ever be 128;
- a chunk can only ever be 64;
- LPT must be used;
- it must be split into a fixed number of stages;
- some shape must use some tile;
- persistent kernels, loops, state machines, or a public native matrix capability are forbidden;
- a central algorithm is stuffed into the candidate by `op_name`.

That is no longer an ABI. It is **an algorithm registry disguised as an ABI.**

### 9.3 What to do when the current contract cannot express a new mechanism

Do not pretend an ABI never limits anything, and do not let the candidate quietly bypass it.

The right approach is:

1. Judge clearly whether it is an algorithm change, a resource-declaration change, or an external-semantics change;
2. an ordinary algorithm/tiling change does not need an ABI change;
3. a new workspace or geometry is declared explicitly by the candidate, and the build identity is rebuilt;
4. a genuinely new call/resource mechanism needs a versioned ABI or a new Track;
5. independently verify safety, correctness, timing, and evidence;
6. an unknown version or an unsupported capability fails closed. It does not silently fall back to another ABI;
7. do not endorse a new ABI with performance evidence of the old ABI.

**Candidate freedom does not mean "every idea is already supported by the current system." It means the system does not secretly prescribe an algorithm for the candidate for its own convenience.**

---

## 10. What goes wrong if there is no ABI

"No ABI" usually has two meanings:

1. do not write an explicit ABI, and rely on everyone's tacit agreement;
2. let each candidate decide every call and memory convention itself.

The first is only an **implicit ABI**. The second makes an independent harness lose a uniform basis for judgment.

The practical consequences are below.

### 10.1 Even "whether the result is correct" cannot be defined uniformly

Suppose the candidate submits only:

```python
def run(*args):
    ...
```

Without a contract it is impossible to know:

- whether the third parameter is `v` or `g`;
- whether `scale` is a Python float or an fp32 tensor;
- whether `cu_seqlens` is int32 or int64;
- whether the second element of the return value is `final_state`;
- whether `initial_state` is modified in place;
- whether workspace is wrongly mixed into the reference outputs.

Even if the run reports no error, it cannot be compared reliably with `reference.py`.

**An ABI first gives "correct" a shared object.**

### 10.2 The Host and the Device may read the same memory and get different meanings

For example the Host thinks:

```c
struct WorkItem {
    uint16_t offset;
    uint16_t count;
};
```

and the Device thinks:

```c
struct WorkItem {
    uint32_t offset;
    uint32_t count;
};
```

Both compile, and the memory exists, but the Device splices neighboring bytes into different fields.

Or, under native64, stuffing a pointer into a `uint32_t`:

```text
真实地址：0x00000001_23456780
截断之后：0x23456780
```

This is not "a bit slower." It is a direct access to the wrong address.

Without a shared ABI, there is no reliable way to find this inconsistency.

### 10.3 Workspace cannot be allocated and checked reliably

If the candidate only says "I need scratch," but does not give:

- dtype;
- capacity;
- alignment;
- lifetime;
- offset/count;
- an initialization policy;

the harness does not know:

- how much to allocate;
- whether it needs to be cleared;
- which region has valid data;
- how much the Device should read;
- whether the candidate went out of bounds;
- whether the next call can reuse the old contents.

The usual results are:

- an allocation that is too small causes an overrun;
- an allocation that is too large distorts the performance measurement;
- uninitialized data is treated as state;
- the Device reads a garbage tail at the maximum capacity;
- the previous case's handoff leaks into the next case.

### 10.4 `read_write` and final state are easy to miss

Many stateful operators are not only "input → output":

```text
initial_state + 当前输入
       ↓
output + final_state
```

Without an explicit ABI:

- the candidate may return only output;
- the benchmark may forget to check final_state;
- repeated correctness trials may not restore initial_state;
- the state after continuous timing may be mistaken for the result of the original input;
- the Host may quietly modify a read_write input.

ShapeForge includes the final `read_write` value in `tolerances + scaled_error` exactly to prevent "the main output is right, but the state is wrong."

### 10.5 The Host+Device synchronization protocol goes out of control

A handoff at least requires both sides to know:

- where the state is;
- where the flag is;
- which value means READY;
- who writes and who reads;
- when it is cleared;
- whether it is discarded after a failure;
- whether the previous round's READY belongs to the current generation.

Without a shared protocol, these can happen:

- the consumer starts first and waits forever;
- the producer wrote the state but has not published the flag;
- the consumer reads the previous round's READY;
- the flag is READY, but the state is not yet visible to the other side;
- the stage order does not match the spin assumption.

This class of problem does not necessarily produce a compile error. It may show up as an occasional wrong result or a deadlock.

### 10.6 The timing definition can be hollowed out on purpose or by accident

If the candidate decides the prepare/run boundary itself, but does not declare:

- which work depends on this call's input;
- which results can be cached;
- which copies happen inside the timing window;
- when workspace is allocated and cleared;
- when the output is synchronously readable;

it can put all the heavy work outside the timing window:

```text
计时前：
  读取输入
  计算 work list
  预处理数据
  建 graph
  清空 workspace

计时内：
  只按一下 replay
```

That result is not the end-to-end execution cost.

The role of the ABI and the lifetime contract is to let the harness know which work cannot disappear from the measurement. **Otherwise different candidates are not measuring the same thing at all.**

### 10.7 You can hash a file, but you cannot prove "in what way it was executed"

Without an ABI, the source can still be hashed with SHA-256, but these cannot be answered completely:

- which Track/ABI version was used;
- which ExecutionGeometry was frozen;
- which workspaces and stages were activated;
- which input and resolved shape were consumed;
- whether the actual dispatch agrees with the selection;
- which baseline/environment took part in the comparison.

So "the source did not change" is not enough to reuse old evidence.

**Identity is not only the code bytes. It is also how the code was built and called.**

### 10.8 A variant and a fallback may select the wrong implementation

Suppose the candidate has:

```text
小形状 variant A
大形状 variant B
通用 fallback C
```

Without an explicit guard and dispatch contract, these can happen:

- the same request hits both A and B;
- nothing hits, and an unverified implementation is used silently;
- the fallback's result and time are counted as the variant's score;
- the Host selects A, and the Device actually launches B;
- a tune shape is passed off as unseen generalization evidence.

The ABI/schedule contract needs to guarantee exactly-one dispatch, and to account the fallback separately.

### 10.9 "The same bytes" across hardware can be mistaken for "the same semantics"

The same bytes can mean different things on different hardware because of:

- a different dtype;
- a different endianness/alignment;
- a different pointer width;
- a different work-item order;
- different target resources;
- a different synchronization model.

ShapeForge's NPU simulation parity therefore distinguishes:

- the same target: compare the full span metadata, the bytes, and the resolved scalars;
- a different target: compare the deduplicated item set, unique claim, the completion set, and the semantic dependence edges, and allow a target-dependent order to differ.

And all of that is still `simulated=true/publication_allowed=false`. It is not real NPU evidence.

### 10.10 The safety boundary degenerates into "trust the candidate's conscience"

If the candidate can pass any pointer, include a host file, declare a hidden resource, or rewrite an input, the harness has no object to check without an ABI.

Of course, **having an ABI is not absolute safety**:

- the native ABI itself is not a sandbox;
- a runaway still needs an external watchdog;
- MSL/C compile and load still need worker isolation;
- a guard/span check cannot prove every mathematical error.

But without an ABI, even these limited and targeted checks are hard to implement uniformly.

---

## 11. Several alternatives to "I don't use an ABI" still need a contract

### Plan A: each candidate brings its own Python `run()`

This is the plan that is easiest to think of.

It suits a fixed-task prototype, but it still implicitly prescribes:

- parameter order;
- tensor types;
- the output form;
- buffer lifetime;
- whether prepare is inside the timing window.

Without an independent contract, the harness can only execute the flow the candidate reports. It cannot compare different candidates fairly.

### Plan B: let the candidate write a JSON description itself

This is better than no description at all, but it is still an ABI, only one supplied by the candidate.

It still has to answer:

- which fields the harness derives independently;
- which fields the candidate is allowed to own;
- what happens when the self-report disagrees with the actual execution;
- what happens with an unknown field and version;
- whether the digest covers it;
- whether JSON can prove real hardware behavior.

**A self-reported JSON is a declaration. It is not a hardware fact.**

### Plan C: infer everything automatically by MSL/C reflection

Reflection can tell the harness some facts:

- the kernel name;
- parameter names;
- part of the types and binding positions.

But it usually cannot independently derive:

- which parameter is `cu_seqlens`;
- which tensor is read_write;
- the mathematical semantics of `final_state`;
- the workspace initialization policy;
- whether Host prepare should be timed;
- the tolerance and the error scale;
- which semantic domain fresh evidence belongs to.

Reflection is a tool for binding an ABI. It is not a replacement for the task contract.

### Plan D: serialize everything and then RPC

Serialization only changes the ABI into an on-the-wire format:

- field names;
- types;
- versions;
- order;
- optional values;
- error semantics;
- the byte encoding;

those are still an ABI/protocol. It may also add copies and latency. It does not eliminate the contract.

### Plan E: each candidate brings its own launcher + evaluator

This is the freest and the most dangerous way:

- the candidate can do any optimization;
- but it can also decide what to measure, when timing starts, and which outputs to compare;
- the harness is no longer an independent judge.

This suits some upstream fixed-task workspaces. It does not match ShapeForge's trusted-publication goal.

**So the real question is not "whether to have an ABI." It is "who owns the ABI, how much it fixes, and how it is verified."**

---

## 12. How the three ABIs can learn from each other

| Upstream mechanism | What ShapeForge should learn | What should not be copied |
| --- | --- | --- |
| KDA `prepare/run` | State the prepare and execute lifetimes clearly. A cache must have an identity | Putting every input-dependent prepare outside the timing window |
| KDA work list | The Host generates schedule work from the real input | A fixed bit layout, a 21-bit cap, CTA/SM rules |
| KDA handoff | Splitting a long chain, continuing state, fallback, and negative cases | The CUDA assumption of a cross-CTA spin / acquire-release |
| CAKE2 Host Tiling | Native cooperative delivery of Host+Device | Transplanting CANN TilingContext/TilingData as it is |
| CAKE2 TilingKey | Applicability, a stable variant key, exact dispatch | Treating it as a general Track or a varlen work list |
| CAKE2 project delivery | Compile, install, bind, and evaluate form a loop | A CANN package, ACL/PyBind, msopgen, msprof |
| ShapeForge's local base | OpSpec, the worker, canonical identity, fresh evidence | Maintaining a second KDA/CAKE2 runtime path in order to imitate upstream |

The end state is not:

```text
KDA ABI + CAKE2 ABI + ShapeForge ABI
```

It is:

```text
一条去重后的 ShapeForge 合同与执行链
  ├─ 学习 KDA 的生命周期和调度方法
  ├─ 学习 CAKE2 的原生 Host+Device 工程方法
  └─ 保留本地候选自由、Metal/清微边界和可信证据
```

---

## 13. An ABI review checklist for an intern

The next time you see an ABI change, you can ask in this order.

### A. Which layer does it belong to?

- Task semantics?
- The external tensor ABI?
- Candidate/Track delivery?
- The Host native ABI?
- A work item inside the candidate?
- Execution geometry?
- Evidence identity?

Do not compare fields from different layers as if they were the same.

### B. Does it fix a handoff, or an algorithm?

Reasonable to fix:

- type, permission, capacity, lifetime, error semantics, identity.

Be wary of fixing:

- tile, the planner, the chunk, the stage algorithm, some upstream bit layout.

### C. Who owns it?

- OpSpec/reference is owned by the task contract;
- the ABI, safety, measurement, and evidence are owned by the harness;
- the algorithm, Host Tiling, ExecutionGeometry, and the internal layout are owned by the candidate;
- a Track owns only the delivery mechanism.

### D. Which identities must change after the edit?

They may need to change:

- the opspec/instance digest;
- the candidate manifest;
- the derived header / assembled source;
- the native binary;
- the frozen geometry;
- the artifact set;
- the evaluation identity.

Do not change only the implementation and keep reusing old evidence.

### E. Is there a corresponding negative case?

Consider at least:

- a wrong parameter order or dtype;
- a rewritten pointer;
- a span over capacity;
- a modified read-only input;
- an undeclared workspace;
- a stage/grid that disagrees;
- a partial commit after a non-zero return or a trap;
- a fresh input reusing an old plan;
- a fallback passed off as a variant;
- an NPU simulation passed off as real performance.

### F. Does it really need to enter the global ABI?

If it is only one candidate's own encoding, leave it inside the candidate.

**Do not promote one candidate's good implementation into a format every candidate must obey.**

---

## 14. A one-sentence summary at the end

**KDA's ABI serves "high-performance prepare/replay and scheduling of a specific KDA operator on CUDA." CAKE2's ABI serves "an agent generating a CANN-native Host+Device operator project and delivering it for evaluation." ShapeForge's ABI serves "letting a person or an LLM write a candidate freely, while an independent harness allocates, checks, executes, times, and keeps evidence uniformly."**

Compressed once more:

> **Without an ABI, a candidate looks freer, but inputs and outputs, memory, lifetime, timing, and evidence cannot actually be shared reliably. An ABI that is too large eats the freedom of the algorithm. ShapeForge's choice is: a strongly typed external handoff, the internal implementation belongs to the candidate, every change enters identity, and every declaration is verified by real execution.**

---

## 15. Sources that were checked

### 15.1 ShapeForge, this repository

1. [Native Host Program ABI](../架构/native-host-program-ABI.md): the current native64 Host ABI, input/span/atomic commit, the L2 resolved shape, and evidence.
2. [Native Host data-flow timing report](../架构/native-host-program-数据流耗时报告.md): the current Host path and the timing boundary. This document does not cite its numbers as a cross-system performance comparison.
3. `tcenv/track/abi.py`: `TargetAbiDeriver` fixes tensor/ABI facts, and explicitly does not include tile/grid/threads.
4. `tcenv/track/plane.py`, `tcenv/track/delivery.py`: TensorMemoryContract, CandidateArtifact, ExecutionGeometry, and the candidate manifest.
5. `tcenv/hostprogram/native_abi.py`, `native_toolchain.py`, `native_runtime.py`: the C compiler owns the layout, worker-only native64 build/load, and the real call.
6. `tasks/varlen_kda/opspec.json`: the current i32 `cu_seqlens`, the fp32 `scale` tensor, symbolic shapes, workspace capacity, and the boundary of the candidate bit layout.
7. [v2 protocol reference](../架构/v2协议参考.md) and [AGENTS.md](../../AGENTS.md): candidate freedom, Track, identity, and timing invariants.
8. [Upstream port ledger](../../tests/support/golden/shared/跨硬件算子生成分工-G0/upstream-map.json): the fixed upstream version and the reference/reuse/port/adapt/local decisions.
9. [Host scheduling cost comparison](KDA-CAKE2-与ShapeForge的Host调度成本对比.md): Host cost and the prepare/run timing definition.
10. [Multi-Track delivery comparison](KDA-CAKE2-与ShapeForge的多Track交付对比.md): why Track, Variant, Agent, and Target are not the same concept.

### 15.2 KDA external read-only snapshot

- Repository: a kernel-branch snapshot of `NVlabs/kda`;
- Review commit: `f539baab8e46712eb03c88562fc9d9c4b0798aa3`;
- Main files:
  - `README.md`: the external `run` parameters, dtype/shape, and the prepare/run lifecycle;
  - `kda-tirx/kernel.py`: the TIRx prepare, output allocation, and the graph-replay wrapper;
  - `kda-tirx/kda_fwd_varlen.py`: the CTA work item `(word0, word1)`, 21-bit token packing, and the range asserts;
  - `kda-cake-ptx/kernel.py`, `kda_ptx/scheduler.py`: prepare, the scheduler, fallback, and the descriptor/handoff lifecycle;
  - `kda-cake-ptx/kda_ptx/shims/*.cc`: TensorView, raw pointers, kernel args, and the CUDA launch boundary;
  - `bench.py`: the fixed workload, module loading, and the correctness/timing entry.

### 15.3 CAKE2 external read-only snapshot

- Repository: `https://gitcode.com/cann/cannbot.git`;
- Review commit: `b699c3247241dbe0884f0ea95c619d0cc85d30f4`;
- Root directory: `plugins-community/collaborative-agent-kernel-evolution/`;
- Main files:
  - `skills/op-desc-generation/references/op_desc_template.json`: example fields of op_desc;
  - `skills/ascendc-evaluation/scripts/evaluate.py`: Model/ModelNew, input generation, and the three-way numeric evaluation;
  - `docs/EVALUATION_INSTRUCTION.md`: op_host/op_kernel, build and install, PyBind, and Evo variant switching;
  - `skills/dsl-easyasc-post/references/migration_examples/flash_attention/`: examples of `TilingFunc`, workspace, GM_ADDR, and `GET_TILING_DATA`;
  - `skills/cake-evo/references/meta_prompts/strategies/dtype_03_tilingkey_dispatch.md`: the TilingData/TilingKey and specialized-dispatch strategy.

These external materials are used only for an architecture comparison. CUDA/CANN code, toolchains, chip knowledge, and specialized ABIs do not enter ShapeForge production, the pack, or `agent_guidance`.

