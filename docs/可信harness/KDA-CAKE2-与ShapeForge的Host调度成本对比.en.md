[English](KDA-CAKE2-与ShapeForge的Host调度成本对比.en.md) | [简体中文](KDA-CAKE2-与ShapeForge的Host调度成本对比.md)

# Host scheduling, input preparation, and kernel launch cost: KDA, Ascend CAKE2, and ShapeForge

> **This note is written for people who do not necessarily do kernel development.** It does not start with the details of Metal, CUDA, or C99, and answers only one question:
>
> **Before a GPU/NPU operator really starts computing, who does the preparation? How much time does that preparation take, and whose account should it be charged to?**

> **Current implementation status (native64)**: the V3 Wasm numbers in section 4, section 5.4, and the related ABI paragraphs
> are kept only as **historical cost attribution of a removed design**. Current ShapeForge has deleted the Wasm runtime/toolchain/probe
> and the `wasmtime` dependency, and changed to a native64 C99 Host Program inside a bounded worker; CPU/protocol/NPU
> simulation and real Metal rechecks have all passed. **The current Metal Host production path has no Wasm/Wasmtime virtual machine**;
> Python/ctypes only does a thin call and structured result handling inside the worker, and does not interpret and execute the candidate planner.
> The latest contract is in `docs/架构/native-host-program-ABI.md`.
> The median Host wall of three independent uninstrumented full evaluations is **7.583 µs**, native Host is
> **4.584 µs**, and the candidate median is **238.994 µs**. Earlier Wasm Host was about 200 µs, and E2E was about
> 443 µs. C batch checks, Metal address binding, and a direct C atomic commit removed the timed intermediate objects; the full data is in
> `docs/架构/native-host-program-数据流耗时报告.md`. This is a measured improvement of the current fixture, not
> a P2/V6 publication conclusion. Except for paragraphs explicitly marked "historical V3" or discussing the general virtual-machine concept, ShapeForge
> in this document means the current native64 path.

---

## What to read here, and what the abbreviations mean

While reading, keep asking two questions: does the preparation depend on this input, and is it inside the timing clock? The table aligns the vocabulary, and the diagram then compares the three mechanisms.

| Abbreviation or term | Plain-language meaning |
| --- | --- |
| ABI | Application binary interface; here it also covers call, memory, and lifetime conventions |
| Host | The CPU side, which parses inputs, partitions work, fills tables, and initiates execution |
| Kernel | A program that does the actual computation on a GPU/NPU |
| Host Tiling | Host-side computation of partitions and launch parameters from shapes and attributes |
| varlen | Variable length; sequence lengths and boundaries are described by `cu_seqlens` |
| LPT / range-cut | Two strategies for partitioning and balancing work; the article borrows only their scheduling ideas |
| FFI | Foreign Function Interface, a call boundary across languages or runtimes |
| Wasm / Wasmtime | WebAssembly and its runtime; used only to explain the removed historical V3 path |
| CTA / threadgroup | CUDA's cooperative thread block / Metal's cooperative thread group. Do not equate their scheduling guarantees |
| CUDA Graph / replay | Record a launch graph and submit it repeatedly. Replay time excludes the earlier preparation |
| E2E | End to end, from receiving this input to finishing every declared piece of work. This is ShapeForge's publication timing boundary in this article |

> Snapshot note: KDA and CAKE2 mechanisms follow the pinned upstream versions in the text. The native64 microsecond figures are measurements of one fixture, not a P2/V6 publication conclusion. Historical V3 Wasm figures remain for cost attribution and do not describe the current path.

```mermaid
flowchart TB
  subgraph kda["KDA: prepare, then replay"]
    A["prepare<br/>partition, fill tables, build launch plan"] --> B["Timed replay<br/>preparation is outside this clock"]
  end
  subgraph cake["CAKE2: native operator project"]
    C["Native Host Tiling"] --> D["Ascend Device Kernel"]
  end
  subgraph sf["ShapeForge: input-dependent work is inside E2E"]
    E["native64 Host Program<br/>read this input and submit geometry"] --> F["Metal Device stages"]
    F --> G["End-to-end timing<br/>includes declared Host and Device work"]
  end
```

## 1. Say the problem in plain language first

One operator execution can be imagined as "having a kitchen cook":

1. **Host-side scheduling**: the manager first decides who cooks which dishes, and which cook each dish is given to;
2. **Input parsing**: the manager looks at the order and knows how many people came to each table and how much each person ordered;
3. **Workspace preparation**: the manager prepares cutting boards, plates, intermediate half-finished food, and handoff notes;
4. **Kernel launch**: the fire is really lit, and the cooks start cooking.

What is slowest in the kitchen is sometimes not the cooking, but **the manager repeatedly writing orders, moving plates, and passing messages**.

In our scene, the order is not one fixed menu. It is variable length:

- some sequences have only 1 token;
- some sequences have 8 tokens;
- some sequences have 12 tokens;
- and there is also an empty sequence.

These lengths sit in an array called `cu_seqlens`, for example:

```text
[0, 4, 12, 14]
```

It means three sequences:

```text
Segment 1: tokens 0–3, length 4
Segment 2: tokens 4–11, length 8
Segment 3: tokens 12–13, length 2
```

If the manager has to translate the order from one format into another every time, and then prepare a pile of intermediate tables, the preparation can be more expensive than the real computation.

**KDA, Ascend CAKE2, and ShapeForge all have to solve this problem, but they put the manager in different places, and the way of working is also different.**

---

## 2. How does KDA solve it?

### 2.1 Finish the preparation once, and reuse it afterward

KDA's typical flow is:

```text
Input order (cu_seqlens)
        ↓
prepare: assign work, prepare work tables and handoff information,
         and build the launch plan
        ↓
Obtain a directly executable launch
        ↓
Replay this launch plan repeatedly
```

KDA's `prepare()` does these things:

- according to the length of each segment, cut `(sequence, head, chunk)` into work items;
- decide which work items each CTA (roughly, one cook group) is responsible for;
- use strategies such as LPT and range-cut, so the groups' work is as even as possible;
- prepare intermediate state and handoff information when a long sequence crosses groups;
- build a CUDA Graph or an equivalent replayable launch plan.

**The key point is: preparation is done once, and afterward what is mainly repeated is the launch plan that has already been prepared.**

### 2.2 What it solves is the cost of "the manager preparing again and again"

If the same order has to be processed many times, KDA does not need to, every time:

- read the order;
- compute the split;
- fill the work table;
- rebuild the launch plan.

So its cost structure is more like:

```text
第一次：花较多时间准备
后续很多次：只执行准备后的计划
```

This is favorable for a benchmark, because what later measurements time is "replaying the launch plan."

### 2.3 But there is an important timing difference here

KDA's `bench.py` calls `prepare()` first, and then times the returned launch.

That is, **the speed in a KDA report is mainly not the total time "from receiving the order to finishing everything," but "the execution time after preparation is done."**

This does not mean KDA's method has a problem. It answers a different question:

> **How fast does an already prepared KDA kernel execute?**

The question ShapeForge has to answer is stricter:

> **Starting from receiving this real input, including scheduling, preparation, and execution, how fast is the whole end-to-end process?**

So we can learn KDA's splitting and state management, but **we cannot simply move `prepare()` outside the timing and pretend our whole system is equally fast.**

---

## 3. How does Ascend CAKE2 solve it?

### 3.1 Host Tiling is itself part of the native operator project

CAKE2 does not treat host-side work as a small script that has to be interpreted and executed every time. It makes it native code inside the operator project.

Its structure is roughly:

```text
算子合同（op_desc）
        ↓
Host Tiling（原生 C/C++）
        ↓
Device Kernel（AscendC）
        ↓
编译、打包、绑定、安装、评测
```

Host Tiling is responsible for:

- computing tiling parameters from the shape and attributes;
- choosing a suitable TilingKey/specialized kernel;
- deciding how data is blocked and how it is moved;
- doing work assignment among cores;
- writing tiling metadata or workspace.

The Device Kernel is responsible for:

- the real computation;
- on-chip storage and the pipeline;
- in-core synchronization and data transfer.

The biggest difference from our **historical V3** is: Host Tiling is compiled native code, not interpreted and executed through Python or a virtual machine every time. Current ShapeForge has also changed to a native Host, so the difference between the two is no longer "native versus virtual machine." It is that CAKE2 relies on the CANN/Ascend project, and we use restricted C99, native64, a bounded worker, and our own ABI and evidence protocol.

### 3.2 What it solves is "the host code itself has to execute fast"

CAKE2's host side can still have cost:

- tiling computation;
- shape-specialization selection;
- metadata writes;
- CANN calls and launch.

But this work is finished inside the native operator project, and does not have to pass through:

```text
Python → 虚拟机 → 再回 Python → 再回设备
```

It is closer to:

```text
输入元数据 → 原生 host tiling → workspace/metadata → device launch
```

So CAKE2's experience is:

> **Host Tiling should be a native deliverable that can be compiled, deployed, and checked, not a small program interpreted temporarily at runtime.**

### 3.3 CAKE2's shape specialization and KDA's varlen scheduling are not the same thing

CAKE2's host-level strategy mainly includes:

- choosing different TilingKeys by shape regime;
- choosing a specialized kernel for different shapes;
- multi-core load balance;
- handling a straggler core;
- L1/L2 memory tiering.

What it mainly solves is:

> **For tasks of different shapes, which implementation and which set of split parameters should be chosen?**

What KDA's varlen mainly solves is:

> **The sequences in this input have different lengths. How should the work items be cut, and how should cross-segment state be handled?**

Both have host scheduling, but the object of the scheduling is different. **CAKE2's TilingKey cannot be treated directly as KDA's varlen work list.**

### 3.4 A supplement from CANNBot FA: complex varlen also sits in the native project

In CANNBot's FA/catlass skill, a more concrete practice can also be seen:

- a prefix sum from seqlen;
- KV split;
- TND varlen handling;
- non-whole-block tail handling;
- CrossCore flag;
- AIC/AIV cross-core collaboration;
- state continuation such as `needL1Carry`.

These are also finished in the native host+device project, not executed every round through a general interpreter.

---

## 4. Historical review: why ShapeForge V3 once used Wasm (removed)

### 4.1 At the time, the candidate's freedom was also meant to be kept

ShapeForge's goal is not to optimize only one fixed KDA kernel. It wants:

- the candidate can decide its own scheduling algorithm;
- it can choose LPT, range-cut, or another planner;
- it can write a multi-stage kernel;
- it can handle handoff, workspace, and state;
- the harness is responsible for ABI, safety, correctness, timing, and evidence.

V3 at the time chose to let the candidate write restricted C99, compile it to Wasm, and execute it in Python through a Wasm runtime. **This execution path has now been deleted.**

Its path at the time was roughly:

```text
候选 C99
   ↓
Clang + wasm-ld
   ↓
Wasm module
   ↓
Python / Wasmtime
   ↓
读取输入、执行 planner、读出 span
   ↓
再把 span 写入 Metal workspace
   ↓
执行 Metal kernel
```

### 4.2 The problem of this historical route: preparation was carried back and forth through many layers

On historical V3, we measured at the time that the Host Program cost about **300 µs**, while the real C99 planner computation itself took only a small part.

In a finer breakdown, about 169 µs of HostRuntime execution time includes:

| Work | About |
|---|---:|
| Create a Store | 10 µs |
| Build a Linker and register imports | 45 µs |
| Instantiate the module | 9 µs |
| Read exports and the ABI base | 16 µs |
| Write mapped inputs | 50 µs |
| The C99 planner call | 26 µs |

It can be seen that **the largest cost at the time was not the planner algorithm, but boundary management and data movement between Python and Wasm.** The about 300 µs here, the about 169 µs breakdown, and the about 200 µs Host number in the historical full evaluation at the front are not a precise ledger that can be added item by item from the same round of experiment; they are used only to explain the cost center of historical V3, and cannot be spliced or mixed with the current native measurement.

In the kitchen metaphor:

> The cook at the time could actually cut the food quickly, but every time the manager had to pick up the order again, translate the order, find the plates, move the plates from one room to another, and register again.

### 4.3 Our constraint is stricter than KDA's

ShapeForge also requires:

- host work that reads the current input must be timed;
- fresh/unseen input cannot steal the tune schedule cache;
- preparation time cannot be hidden inside prepare;
- every actual segmentation must be replayable and auditable;
- a candidate failure cannot leave a partial workspace write;
- an NPU simulation result cannot impersonate real-device performance.

So we cannot simply say:

> "Like KDA, prepare once first, and do not count it afterward."

That would break our end-to-end evidence definition.

---

## 5. How do the three actually solve the same cost problem?

### 5.1 A one-sentence comparison

| Object | Main practice | Which cost it saves |
|---|---|---|
| **KDA** | `prepare()` does host scheduling and the graph once, then replay | Repeated scheduling and repeated preparation |
| **Ascend CAKE2** | Host Tiling is compiled into native C/C++ and delivered together with the device kernel | The Python/virtual-machine boundary, interpreted execution, and repeated translation |
| **ShapeForge historical V3 (removed)** | C99 is compiled to Wasm and executed through Python/Wasmtime | It originally wanted to move into a safety sandbox, but it introduced FFI, Store, copy, and instantiation cost |
| **ShapeForge current native64** | Restricted C99 is compiled by Clang into a worker-local `.dylib` and called through a thin C ABI | The Wasm-specific FFI, Store, instantiation, and repeated copies are gone; the real cost of fresh input, checks, the native call, and the Metal launch remains |

### 5.2 Where is KDA's cost?

KDA is not without host cost. It has:

- reading `cu_seqlens`;
- computing the work list;
- LPT/range-cut;
- handoff preparation;
- graph preparation.

It just puts this work mainly in `prepare()`, and does not repeat it on every replay.

**Its optimization focus is: prepare once, reuse many times.**

### 5.3 Where is CAKE2's cost?

CAKE2's host tiling also has cost:

- tiling-parameter computation;
- shape selection;
- metadata writes;
- native operator launch.

But it does not have historical V3's:

- Python creating a Store;
- creating a Linker;
- Wasm instantiation;
- multiple copies between Python bytes and Wasm memory.

**Its optimization focus is: the host side itself executes natively.**

### 5.4 Where was historical V3's cost?

The cost at the time was mainly:

- FFI between Python and Wasm;
- Store/Linker/instantiation;
- multiple copies of inputs and outputs;
- rereading ABI and view information every time.

The real planner's C99 computation was not the main cost. So the optimization focus at the time was to remove the virtual-machine boundary and change to a native Host Program; **this migration is already complete.**

### 5.5 Where is the current native64 cost?

The current path is:

```text
Metal shared inputs
   ↓
C 捕获合同和 fresh-input 快照
   ↓
C candidate planner
   ↓
C 批量校验并直接提交有效 workspace span
   ↓
Metal device stages
```

The Wasm Store, Linker, module instantiation, and Python ↔ Wasm memory copies no longer exist. The remaining cost comes from real work: address binding of each fresh input, the C planner, contract/read-only/guard/span checks, the Python/ctypes call and the Metal adapter remainder, and Device execution.

In three independent uninstrumented full evaluations of the current small fixture, the Host wall median is **7.583 µs**, native Host is **4.584 µs**, Device is **64.374 µs**, and the candidate median is **238.994 µs**. These numbers describe only that fixture, and are not a P2 publication or a V6 real-scale conclusion.

**What still needs analysis is the remaining native Host/Device cost and real-scale behavior, not deleting again a virtual machine that is no longer on the production path.**

---

## 6. Why can we not just say "learning KDA is enough"?

Because the problems the three face are not exactly the same.

### 6.1 What does KDA teach us?

What can be learned:

- generate work items from the actual `cu_seqlens`;
- use a cost model for LPT/range-cut;
- long-sequence splitting and handoff;
- partial tail;
- an independent `final_state` per segment;
- fixed/mixed/uniform tiered timing.

What cannot simply be copied:

- the measurement definition in which `prepare()` is not timed.

### 6.2 What does CAKE2 teach us?

What can be learned:

- deliver host tiling and the device kernel together;
- compile host tiling into native code;
- shape/TilingKey specialization;
- manage delivery with artifacts and verification records;
- optimize the implementation with real measurement feedback.

What cannot simply be copied:

- the CANN/Ascend toolchain and dedicated APIs;
- saying CAKE2's shape specialization is directly KDA's varlen mechanism.

### 6.3 What did ShapeForge keep, and what has already changed?

What must continue to be kept:

- the candidate owns the algorithm and scheduling freedom;
- the harness owns the contract, ABI, safety, and evidence;
- input-driven host work is timed;
- correctness coverage of fresh/unseen;
- a failure does not partially commit;
- an NPU simulation is not published as real performance.

The change already completed is:

- **the Metal production path no longer goes through Python ↔ Wasm;**
- it has changed to **restricted C99 → native64 local code + a bounded worker + a thin C ABI**;
- the Host Program works through native addresses and valid spans, and the C side batch-checks and commits directly;
- NPU simulation reuses the same candidate C99/native ABI for parity, and no longer maintains a separate Python/Wasm execution semantics.

---

## 7. The final difference: what is the current route?

| Comparison | KDA | Ascend CAKE2 | ShapeForge's current implementation |
|---|---|---|---|
| Host code form | Python setup + native CUDA/TIRx/graph | Native C/C++ Host Tiling | Restricted C99 → local code |
| How the host executes | Replay after prepare | Native execution after compile | Native execution inside the worker |
| Main cost source | Scheduling and graph preparation | Tiling and native launch | The native Host call, fresh-input binding/checks, and the Metal launch; Wasm-specific cost has been removed |
| Whether a prepared result can be reused | Yes, prepare once and then reuse | Yes, frozen after the build | The compile result and ABI metadata can be reused, but the result of a fresh input cannot |
| Whether Host cost is counted | prepare of that bench is usually not timed | Depends on the operator evaluation definition | **Input-driven Host work must be counted**; a reusable build result is reused by identity |
| Whether arbitrary legal segmentation is supported | Yes, the core of KDA | The core is mainly shape cases | L1 is accepted; L2 capacity's CPU/protocol and real Metal mechanism are accepted, and mixture speedup is still withheld |
| Whether candidate freedom is kept | Freedom inside a concrete KDA implementation | Freedom of agent/DSL/candidate generation | The candidate writes the planner itself, and the harness does not build in a KDA algorithm |
| Evidence focus | Kernel correctness and speed | Delivery, compile, verification, performance, and knowledge reuse | End-to-end correctness, input identity, the actual launch, timing, and the publication gate |
| Real-device boundary | A real CUDA machine | A real Ascend machine | A real Metal machine; the NPU is only simulated, and cannot impersonate a real measurement |

**Final conclusion:**

> **KDA teaches us how to cut work and pass state. CAKE2 teaches us how to make Host Tiling a native deliverable.**
>
> **ShapeForge has already compiled the Host Program into local native64 code, executes it inside a bounded worker, and at the same time keeps its own end-to-end timing, correctness, and evidence discipline. Python↔Wasm is no longer the current production path, and it is not the current cost center.**

This does not equal "a virtual machine is always bad": a safety reference, teaching, or cross-platform interpreted execution may still be a fit for a virtual machine. But in this document, Wasm/Wasmtime is used only to explain **why historical V3 was slow, and why it has already been moved away**, and it cannot be used to describe current ShapeForge.

---

## 8. Why is the ABI of KDA / CAKE2 not copied as a whole?

The full layered comparison, the design motive, and the failure mode of "not using an ABI" are in [ABI 设计深度对比](KDA-CAKE2-与ShapeForge的ABI设计深度对比.md).

After reading the above, many people naturally ask: since KDA and CAKE2 already have mature practices, **why not take their ABI as it is, and save designing it ourselves?**

The short answer is: **an ABI is not only "the names and order of a few parameters." Behind it are also bound the hardware, the lifetime, algorithm assumptions, and evidence rules. Copying it as a whole would carry over someone else's assumptions, and that does not fit ShapeForge.**

### 8.1 The three ABIs were not designed for the same thing to begin with

| Comparison | KDA | Ascend CAKE2 | ShapeForge |
| --- | --- | --- | --- |
| Main hardware | CUDA / NVIDIA GPU | Ascend NPU / CANN | Apple Metal; the NPU is currently only simulated |
| Host lifetime | `prepare()` prepares once, then replay | The native operator project compiles, installs, and binds | Every real input must be audited; input-driven Host work must be timed, and a reusable build is reused by identity |
| Main scheduling object | `(sequence, head, chunk)` work items | shape case, TilingKey, inter-core blocking | the candidate's own work list, stage, and workspace |
| State and evidence | output/final_state and the benchmark | operator delivery, verification, performance, CAKE Book | input identity, the actual dispatch, HostRunEvidence, the publication gate |
| Acceptable abstraction | CUDA CTA, SM, CUDA Graph | CANN TilingData, AIC/AIV, TilingKey | OpSpec v2, Metal buffer, NPU simulation semantics |

Therefore, **KDA's ABI serves "a certain KDA kernel running efficiently on CUDA"; CAKE2's ABI serves "an Ascend native operator project"; ShapeForge's ABI serves "a candidate that can be generated freely, trusted evaluation, and evidence binding."** They are not standard parts that can be swapped directly.

### 8.2 Why KDA's ABI cannot be taken directly

KDA has several things that look attractive, but they cannot be used directly as ShapeForge's ABI:

- **CUDA/C++ raw pointers, tensor maps, and device descriptors**: they depend on CUDA's address, memory, and execution model, and Metal cannot use them directly.
- **Bit packing of a CTA item**: stuffing token offset, valid rows, first/last, a handoff pointer, and so on into `word0/word1` is a compressed format of a KDA-specific kernel, not a format every candidate must adopt.
- **The handoff slot and flag layout**: it depends on CUDA's CTA scheduling and acquire/release semantics. Metal defaults more toward a serial stage + a buffer barrier, and cannot pretend to have the same forward-progress guarantee across threadgroups.
- **Assumptions of a fixed KDA shape**: for example D=128, chunk=64, and a V-first fp32 state. Our candidate can choose another algorithm, another chunk, and another state layout.
- **The lifetime of `prepare()`**: KDA can put preparation outside the timing. ShapeForge requires host work driven by the current input to enter end-to-end timing.

If it is copied directly, the result is not "getting KDA's performance," but **binding our candidate freedom, Metal constraints, and timing definition to KDA's specific implementation**.

### 8.3 Why CAKE2's ABI cannot be taken directly either

CAKE2's ABI is also not a general interface that can be used independently of CANN:

- **CANN host tiling structs and TilingData**: they are part of the Ascend native project, and they are not the same thing as a Metal buffer or a Metal stage binding.
- **TilingKey**: it serves shape-regime/specialized-kernel selection, and it is not KDA's `cu_seqlens` work list, and it is not ShapeForge's evaluation case or varlen instance.
- **AscendC kernel parameters and workspace descriptions**: they assume AIC/AIV, on-chip UB/L1, and CANN's call and resource model, and cannot be mapped directly onto a Metal threadgroup or our NPU simulator.
- **The delivery ABI of a CANN package/binding**: it solves Ascend's build, install, and Python binding, and it does not solve ShapeForge's OpSpec, fresh evidence, exact dispatch, and publication gate.

Copying this content would not run on Metal and would also mix up our OpSpec, NPU simulation semantics, and evidence identity.

### 8.4 How have we already changed our own ABI, and what is the reason?

"Do not copy" does not equal "our ABI never changes." The following changes have already landed, and each has a clear local reason:

1. **Local 64-bit layout**: historical Wasm32 pointers and offsets cannot be used directly for a local `.dylib`. Real 64-bit pointers and C natural alignment are used now. The C compiler owns the layout, and Python does not guess `sizeof/offsetof`.
2. **Less copying at the boundary**: input addresses and valid spans are passed through the native ABI, avoiding the multiple copies of historical Python ↔ Wasm; a fresh input is still read and checked on every call, and an old plan is not stolen by input value.
3. **Continue to generate a strongly typed contract header from OpSpec**: an undeclared input, workspace, or scalar is rejected at compile time, and is not guessed at runtime.
4. **Keep atomic commit**: commit only when 0 is returned; a non-zero, or a failed guard/span/pointer/read-only check, is discarded entirely, and a crash/timeout is reaped by the bounded worker.
5. **Worker isolation**: native code is compiled and loaded only inside the bounded worker, and the control machine does not touch a native pointer.
6. **Keep evidence identity**: `HostRunEvidence`, `evaluation_input_digest`, the actual dispatch, and end-to-end timing are still ShapeForge's responsibility, and cannot be replaced by an external ABI.

These changes are to **remove the historical Python↔Wasm cost while holding our own contract**, not because KDA's or CAKE2's ABI looks a certain way; they are not a next-step plan still waiting to be implemented.

### 8.5 The reasonable relation is "learn the mechanism, do not copy the ABI"

| Mechanism that can be learned | ShapeForge's own corresponding way |
| --- | --- |
| `cu_seqlens` is a first-class runtime input | Keep our i32 `cu_seqlens` input and L1/L2 semantics |
| The host generates a work list from the input | The candidate's own Host Program generates `work_items/item_counts` |
| Host+Device collaboration | Keep `host/tiling.c` + device source + execution geometry |
| Intermediate state and handoff | Keep `handoff_states`, the flag workspace, and per-segment `final_state` |
| Specialize by shape | Use the existing shape portfolio / exact dispatch |
| Native Host Tiling | Restricted C99 → local code + a bounded worker, no longer Python↔Wasm |
| Valid rows and tail blocks | Use our valid span, poison/sentinel, and partial-tail checks |
| Input identity and replay | Keep `evaluation_input_digest` and HostRunEvidence |

**One sentence: it is not copying KDA/CAKE2's ABI. It is giving ShapeForge's ABI capabilities of equal importance.**

---

## 9. One sentence for a lead

**KDA is "arrange the work once, and reuse it afterward"; CAKE2 is "compile the person who arranges the work directly into a regular employee"; our historical V3 was "hire a translator every time to explain the work arrangement again," so it was slow in translation and message-passing, not slow in the actual cooking. The translation step has now been removed: the person who arranges the work executes directly inside the local worker, while the strict requirements on the real input, the total time, and correctness continue to be kept.**
