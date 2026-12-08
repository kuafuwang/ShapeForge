[English](LLM与NPU-DSL：为什么被选中、如何为LLM设计.en.md) | [简体中文](LLM与NPU-DSL：为什么被选中、如何为LLM设计.md)

# LLMs and NPU DSLs: why one gets chosen, and how to design one for an LLM

> **One-sentence answer:** an LLM-friendly DSL is not "a language that looks shorter." It is a representation and a set of conventions that let the model **guess fewer facts, make fewer irrelevant decisions, keep the performance controls that matter, and let external tools check, locate, and falsify.** A DSL is only the representation layer. A compiler, a verifier, a harness, permissions, and a publication judgment cannot be replaced by it.
>
> This document is for teaching and for a general explanation. It does not run a GPU or an NPU, and it does not write paper results as results of this repository. The `teaching-npu`, `teaching_dsl`, Typed Sketch, and pseudo-ISA in the text **are all teaching constructions. They are not an API of this repository, and they are not the programming interface of any real chip.**

**Source conventions**:

- `[本地 PDF]`: a PDF inside the repository that can be clicked and checked. The numbers are all **the original paper's wording**, not a reproduction in this repository.
- `[arXiv HTML]`: NKI-Agent, NPUEval, and JAXBench are not in the local PDF set. Only their arXiv pages and existing reading notes are cited. No local path is invented.
- `[本地工程/文档]`: used to confirm engineering content, the shape of an interface, or open-source status. It does not mean this document ran it.
- "A suggestion of this document," "a teaching example," and "a scoring threshold" are methodology or a classroom exercise. They are not passed off as a paper conclusion. Where something cannot be verified, the text says "unverified" or "not extrapolable."

### Frequent terms and abbreviations explained first

| Notation | One-sentence meaning |
| --- | --- |
| DSL | Domain-specific language; here, a programming representation for a specific operator or hardware domain, not necessarily a short syntax |
| IR | Intermediate representation; a structured form used between intent and device code for analysis, transformation, and checking |
| kernel | A program that executes an operator or part of one on a device; here it is the candidate being generated, checked, and measured |
| golden / golden reference | An independently owned reference implementation or result for numeric comparison, not the performance baseline |
| LLM | Large language model; here it generates or modifies candidates and does not own final acceptance |
| NPU / GPU | Neural processing unit / graphics processing unit; legality and performance conclusions do not transfer directly between devices |
| RMSNorm | Root-mean-square normalization, the mathematical operator used as the running example; its teaching parameters are not a real chip contract |
| API / ABI | Source-level call interface / binary or host–device calling convention; a correct name does not prove layout, binding, and launch are correct |
| dtype / shape | Data element type / tensor dimensions; both belong to the contract and correctness scope |
| Tail / mask | The remainder of a non-divisible shape / selective suppression of invalid elements; neither may be omitted |
| Fallback | An explicitly used general implementation when a specialized path is unavailable, validated and booked separately |
| Typed Sketch | A sketch that writes key schedule decisions as typed fields; a teaching construction here, not a current repository interface |

---

## 0. What you will be able to do after reading: a learning map

This article is not organized as a paper-by-paper excerpt. It is organized by a problem an engineer actually meets: **why generating a low-level kernel directly tends to fail, which representation layer is useful to insert, and how to know that layer is not another kind of magic.**

| Ability after reading | Sections | The judgment you should be able to make |
| --- | --- | --- |
| Explain "LLM-friendly" in plain language | §1–2 | Distinguish DSL, IR, lowering, contract, oracle, compiler, and harness |
| See what an abstraction actually removes | §3 | Write the same RMSNorm from natural language down to pseudo-assembly, and say which decisions each layer keeps |
| Work backward from a failure to a design | §4–5 | When you meet an API hallucination, a tail, synchronization, or correct-but-slow, know whether to change the representation, the compiler, or the harness |
| Do one DSL design review | §6–7 | Review the side effects of the ten principles, and recognize bad designs such as "implicit state, a free hint, only pass/fail" |
| Cite paper evidence correctly | §8–9 | Do not compare numbers across different task sets, baselines, models, and budgets, and do not treat a DSL as the only lever |
| Draw the boundary between automation and a person | §10 | Know which searches can be automatic, and which contracts, permissions, verification, and publication duties cannot be handed to the candidate generator |
| Evaluate or design your own route | §11–12 | Use the required-item / bonus scoring table, the decision tree, and the acceptance checklist, rather than inventing a DSL by how the language looks |
| Self-test and keep learning | §13–15 | There are exercises, a glossary, a reading order, and a one-page summary |

**The classroom question that runs through the whole text** is only one: given the mathematical intent of RMSNorm, how do you let an LLM generate a candidate that **computes correctly, really executes on the target device, has evidence for its speed, can be repaired when it fails, and has an acceptable cost?**

**Goals that are not pursued**: memorizing every API of some vendor; proving that "a new DSL is always better than an old DSL"; or saying that automatic search does not need a compiler, a harness, or a person.

> **Remember this:** what this document evaluates is the whole chain of "model — representation — tools — acceptance," not a beauty contest of language syntax.

---

## 1. What "LLM-friendly" actually means

### 1.1 An operational, falsifiable definition

The definition this document uses is:

> **Under a fixed model, task set, target device, toolchain, and budget, a representation is a better fit for this LLM workflow if it makes it easier for the model to propose a candidate that is legal and can express a high-performance plan, makes it easier for an external system to check, diagnose, and remeasure, and records failure and cost clearly.**

The definition deliberately carries five qualifiers, because "LLM-friendly" is not a permanent property detached from the environment:

1. **A fixed model**: a model that knows Python well and a model that was specially trained have different priors.
2. **A fixed task**: elementwise, normalization, convolution, and matrix multiply need different expressive power.
3. **A fixed target**: the same representation, landed on different backends, can differ in both legality and performance.
4. **A fixed toolchain and harness**: whether there is compile feedback, a local diagnosis, and an external golden changes the conclusion.
5. **A fixed budget**: single-shot, ten rounds of repair, and an unbounded real-device search are not the same problem.

So a review should not ask "is this DSL born AI-friendly." It should ask: **under which target, which class of operator, which toolchain, and how much budget did it improve which metric?**

### 1.2 Four "is not equal to"

| Common misunderstanding | Why it is wrong | What should actually be observed |
| --- | --- | --- |
| **Short syntax = LLM-friendly** | A short program can still hide the target, the layout, synchronization, and precision. Knowing Python syntax is not the same as understanding hardware | Whether an illegal program can be rejected at construction time; whether the key decisions are readable and checkable |
| **Higher abstraction = friendlier** | After tile, buffer, pipeline, and parallelism are also hidden, the model may only be able to generate a program that is "correct but slow" | Whether mechanical boilerplate is reduced, while a performance commitment is still explicit |
| **Having autotune = a friendly DSL** | Autotune is a search strategy. A DSL is the search space and the semantic representation. A bad space can be searched for a long time. A good DSL can also be used only single-shot | Whether the search object is legal and comparable; whether each round has real feedback; whether cost is under control |
| **Designed for an LLM = no person is needed** | The mathematical contract, the golden, the tolerance, permissions, the applicable domain, and publication risk all need an owner. The model cannot announce its own success | Which decisions are made automatically, which gates are executed by a deterministic tool, and which changes must be reviewed by a person |

One more sentence: **"friendly" is not "make the model comfortable forever."** Forcing `target`, layout, tail, and synchronization to be written out may make the output longer, but it reduces guessing. That is a purposeful constraint, not a syntactic trick.

### 1.3 The whole loop: the DSL is only one box in the diagram

```mermaid
flowchart LR
    A["Task and frozen contract<br/>shape dtype target tolerance permissions budget"] --> B["The LLM proposes a candidate"]
    K["Versioned documents and samples<br/>retrieved by target and category"] --> B
    B --> C["Typed DSL or IR"]
    C --> D{"Structural and resource checks"}
    D -- "Reject" --> E["Diagnostics located at a field or stage"]
    E --> B
    D -- "Pass" --> F["Lowering and compilation"]
    F --> G{"External numeric oracle"}
    G -- "Failure or undecidable" --> E
    G -- "Pass" --> H["Real execution-path audit<br/>no silent fallback"]
    H --> I["Performance measurement with a suitable baseline"]
    I --> J["Confirmation remeasurement bound to kernel and target"]
    J --> K2["Evidence ledger<br/>results costs versions failures"]
    K2 --> B
    J --> L{"Publication-owner review"}
    L -- "Accept reject or abstain" --> M["Controlled publication"]
```

The diagram has three disciplines:

- **The candidate generator does not hold acceptance authority.** The golden, the timing, the tolerance, and the scoring materials are protected by the harness and the verification owner.
- **A cost model and the model's self-evaluation are not the final ground truth.** Cake explicitly uses the cost model for ranking and filtering. The final word is still the device measurement ([本地 PDF：CAKE](../可信harness/papers/2608.12629_cake-compiler-agent-codesign.pdf) §3.1).
- **Passing confirmation is not automatic publication.** The applicable range, the rollback strategy, the maintenance cost, and the risk are still decided by the publication owner.

> **Remember this:** the core of LLM-friendly is not "the generation looks right." It is "an error is harder to hide, a decision is easier to look up, and success has external evidence."

---

## 2. Six terms: an analogy first, then straight back to the technology

### 2.1 An analogy used only to set up the roles

Think of generating a kernel as **construction under a contract**. The analogy only helps separate the roles. It cannot replace a technical definition.

| Term | An intuitive analogy | The accurate meaning once you are back at an NPU/LLM | What the analogy cannot imply |
| --- | --- | --- | --- |
| **DSL** | A standard annotation language for a class of engineering | A programming representation for the operator domain. It can describe computation, tile, movement, storage, and synchronization | It is not necessarily short, and it is not necessarily only for a person |
| **IR** | A structured work order that can be computed and reviewed | An intermediate object between frontend intent and backend implementation, for analysis, transformation, and verification | It is not necessarily "lower" than a DSL, and it is not necessarily stored as a separate file |
| **Lowering** | Translating the work order into the concrete steps of a particular crew | Turning one layer of representation into a representation closer to the target, such as Sketch → Triton/AscendC → device code | It does not automatically prove semantic equivalence, and it is not the same as autotune |
| **Contract** | A construction and acceptance contract signed in advance | Fixes inputs and outputs, the shape domain, dtype, layout, target, tolerance, allowed resources, fallback, and timing rules | It is not a sentence in the prompt that says "please be as correct as you can" |
| **Oracle** | A measuring instrument and an acceptance method independent of the builder | An external criterion that can support rejecting or accepting a claim, such as a reference implementation, a hidden input, or a static resource proof | A test-style oracle has coverage blind spots. It is not an all-powerful mathematical judge |
| **Harness** | The process, the records, the tools, and the permission system of the whole site | The environment that assembles context, receives a candidate, calls tools, executes gates, controls the budget, saves evidence, and decides the next route | It is not only a retry for-loop, and it is even less the DSL itself |

A **compiler** does the concrete work of type/semantic analysis, lowering, optimization, and code generation. It can be called by the harness, but it is not the harness. A **verifier** is responsible for a class of checks. It also does not cover every correctness and performance problem.

### 2.2 The technical layers and the trust boundary

```text
                冻结的外部 Contract（生成者不可改）
 ┌──────────────────────────────────────────────────────┐
 │ 自然语言 / PyTorch 参考 / 数学意图                     │
 │        │ 模型或人补齐并显式承诺                         │
 │        v                                               │
 │ Typed DSL / IR ──────► 局部诊断、资源与合法性检查        │
 │        │ lowering（可确定性，也可 LLM 辅助）             │
 │        v                                               │
 │ 目标 DSL / C / MLIR ──► 编译器 ──► 可执行物              │
 │                                      │                 │
 │                         外部数值 Oracle + 路径审计       │
 │                                      │                 │
 │                         性能测量 + 确认复测 + 发布门      │
 └──────────────────────────────────────────────────────┘
```

Three points are especially easy to mix up:

1. **DSL and IR are overlapping concepts, not mutually exclusive labels.** Cake IR is a typed schedule representation that the agent edits directly. It is both the language the author faces and the IR the compiler analyzes ([本地 PDF：CAKE](../可信harness/papers/2608.12629_cake-compiler-agent-codesign.pdf) Appendix B).
2. **Lowering is not necessarily fully deterministic.** AscendCraft's four-pass DSL → AscendC lowering is guided by an LLM, and each pass is followed by compile-and-correct. So "there is a lowering" is absolutely not "the conversion has been proved correct" ([本地 PDF：AscendCraft](2601.22760_ascendcraft-automatic-ascend-npu-kernel-generation-via-dsl-guided.pdf) §4.2).
3. **The scope of a passed check is limited.** Passing a schema does not imply it compiles. Compiling does not imply the numbers are correct. Correct numbers do not imply it is fast. Being fast on one target does not imply it is fast on another target.

> **Remember this:** the DSL is responsible for expression, the IR is responsible for organizing intermediate facts that can be analyzed, the compiler is responsible for conversion and checking, the oracle is responsible for an external judgment, and the harness is responsible for putting all of that inside a controlled process.

---

## 3. One RMSNorm through five layers: what the model actually does less of

### 3.1 Freeze the mathematical intent and the teaching contract first

This document uses a common form of RMSNorm. For each row `x[m, :]`:

```text
sumsq[m]  = Σ_h float32(x[m, h])²
inv_rms[m] = rsqrt(sumsq[m] / H + eps)
y[m, h]   = cast_to_output_dtype(float32(x[m, h]) * inv_rms[m] * float32(gamma[h]))
```

The original RMSNorm paper is [Root Mean Square Layer Normalization](https://arxiv.org/abs/1910.07467). The `eps`, the fp32 accumulation, and the output conversion in the formula above are **teaching-contract choices of this section**. They do not say that every framework and every RMSNorm implementation uses exactly the same numeric policy.

```text
第 m 行： [x0, x1, ..., x(H-1)]                 gamma: [g0, g1, ..., g(H-1)]
              │                                      │
              ├─ 平方并累加 ─► /H ─► +eps ─► rsqrt ─► inv_rms
              │                                      │
              └──────────── 与 inv_rms 和 gamma 逐元素相乘 ─► y[m, :]
```

| Contract item | Value fixed in this section | Why it has to be written down |
| --- | --- | --- |
| Inputs and outputs | `x[M,H]`, `gamma[H]`, `y[M,H]` | Prevents treating the whole matrix as one normalization row |
| Mathematical domain | `M ≥ 0, H ≥ 1, eps > 0`, including an `H` that does not divide the tile. The teaching example promises only finite inputs | `H=3` and `H=256` expose different tail problems. NaN/Inf needs a separate contract |
| dtype | Input/weight/output fp16. The sum of squares, `inv_rms`, and the multiply are computed in fp32 | Precision cannot be uniquely deduced from the four characters "RMSNorm" |
| Layout | `x/y` are compact row-major (`row_stride=H`). `gamma` is contiguous | An implicit stride turns address calculation into a guess |
| target | A fictional `teaching-npu-v1` + `teaching-cc-1` | Instruction, resource, and synchronization commitments must be bound to a version |
| Performance decision | One row per core, H-dimension tile=128, two passes over a row | This is a schedule choice to be evaluated. It is not part of the mathematical semantics |
| Acceptance | An external reference, tail/extreme values, a path audit, and timing on the same target | The model's self-evaluation cannot replace this evidence |

Two passes are a **teaching schedule**: the first pass computes the sum of squares, and the second pass reads `x` again and writes `y`. It avoids requiring an arbitrarily long row to stay resident on chip, but it increases the number of global reads of `x`. It may not be the optimal plan. Keeping this drawback is exactly to show that "an explicit performance decision" and "the compiler guarantees optimality" are not the same thing.

### 3.2 Layer 1: natural-language intent

```text
请为 teaching-npu 写一个 RMSNorm kernel。输入是 x 和 gamma，输出 y；
每一行单独归一化，要支持不同 H，并尽量快。
```

To a person this already "says it clearly," but the model still has to guess:

- What dtype are the input, the output, and the accumulation? Which side is `eps` on, and what value does it take?
- Is H the reduction axis or a parallel axis? Is M parallel? How many rows does each core handle?
- When H is large, does the whole row sit on chip, or is it tiled, read in two passes, or some other algorithm?
- Which storage level is the data on? How big is the tile? Is there double buffering?
- How is a tail that does not divide masked? What is the fill value of a masked load?
- Which operations are asynchronous? Where is a wait/barrier required?
- "As fast as possible" relative to eager, a vendor library, or an existing kernel? On which shapes is it measured?

**The natural-language layer is not useless. It is suitable for expressing a goal. It is not suitable as the whole machine contract.** If the downstream generates C/assembly directly, the decisions above flood into one generation together with the API, addresses, registers, and instruction selection.

### 3.3 Layer 2: a Typed Sketch — turn intent and the schedule into fields

Below is a YAML-style Typed Sketch. **It is a teaching format constructed by this document. It is not the verbatim syntax of AKG Unified Sketch, and it is not a repository interface.** What it refers to is the design idea of AKG's "strategy separated from implementation" and Cake IR's "typed, and hardware commitments can be checked." The original AKG paper does give another RMSNorm Unified Sketch example ([本地 PDF：AKG](2512.23424_akg-kernel-agent-a-multi-agent-framework-for-cross.pdf) Figure 2).

```yaml
sketch_version: rmsnorm-teaching-v1
operation: rms_norm                 # 枚举语义，不靠自由字符串猜测
contract_ref: rmsnorm_contract_v1   # 指向冻结的数学与验收合同

target:
  device: teaching-npu-v1
  compiler: teaching-cc-1
  local_memory_bytes: 4096          # 虚构预算，仅用于演示资源检查

tensors:
  x:     {shape: [m, h], dtype: fp16, layout: contiguous_row_major, strides: [h, 1], space: global, access: read}
  gamma: {shape: [h],    dtype: fp16, layout: contiguous, strides: [1], space: global, access: read}
  y:     {shape: [m, h], dtype: fp16, layout: contiguous_row_major, strides: [h, 1], space: global, access: write}
  eps:   {dtype: fp32, kind: scalar}

schedule:
  parallel: {axis: m, unit: core, rows_per_core: 1}
  h_tile: 128
  row_algorithm: two_pass            # 第一遍归约，第二遍归一化；不是“最优”标签
  reduction: {axis: h, accumulator: fp32, primitive: vector_reduce_sum}
  buffers:
    x_tile:     {shape: [128], dtype: fp16, space: local, lifetime: h_iteration}
    gamma_tile: {shape: [128], dtype: fp16, space: local, lifetime: h_iteration}
    y_tile:     {shape: [128], dtype: fp16, space: local, lifetime: row}
    sumsq:      {shape: [1],   dtype: fp32, space: local, lifetime: row}
  stages: [load_square_reduce, compute_inverse_rms, load_scale_store]
  synchronization:
    - {after: async_load, before: first_use, scope: core}
    - {after: async_store, before: output_buffer_reuse, scope: core}
    - {after: async_store, before: kernel_exit, scope: core}

boundary:
  h_tail:
    load: mask_and_fill_zero
    store: mask
  empty_m: no_launch

performance_notes:                    # 可审计说明，不是性能证明
  x_global_passes_per_row: 2
  cross_core_reduction: false
```

From natural language to a Sketch, what the model does less of is not "the performance decision." It is **the freedom to hide those decisions in prose.** It must explicitly commit: row-level parallelism, a 128-element tile, a two-pass algorithm, buffer placement, fp32 accumulation, the tail, and synchronization. The machine can then check, before target code is generated:

- whether `h_tile=128` agrees with the buffer shape;
- whether the lifetime and capacity of every local buffer can be satisfied;
- whether `rows_per_core=1` means no cross-core reduction is needed;
- whether a zero fill of a masked load makes the tail contribute zero to the sum of squares;
- whether the target has the declared `vector_reduce_sum` and the storage space.

But these checks still cannot prove that the numbers necessarily meet the tolerance, that 128 is the fastest tile, that two reads beat keeping the whole row resident, or that lowering introduced no new error.

### 3.4 Layer 3: the target DSL — write the commitment as concrete calls

The `teaching_dsl` below uses a Python appearance, only to show one possible lowering. **Every decorator, function, and event semantic is a teaching definition. It must not be copied into a real environment and run.**

```python
@teaching_dsl.kernel(target="teaching-npu-v1", launch_axis="m")
def rmsnorm(x, gamma, y, m: i32, h: i32, eps: f32):
    row = program_id(0)
    if row >= m:
        return

    x_tile = local_buffer(fp16, [128])
    g_tile = local_buffer(fp16, [128])
    y_tile = local_buffer(fp16, [128])
    sumsq = local_scalar(fp32, 0.0)
    lanes = arange(0, 128)

    # Pass 1：x 的 tail load 填零，因此 tail 不贡献平方和。
    for h0 in range(0, h, 128):
        mask = h0 + lanes < h
        async_load(x_tile, x[row, h0 + lanes], mask=mask, other=0.0)
        wait_for_load(x_tile)                     # 显式兑现 Sketch 的同步承诺
        xf = convert(fp32, x_tile)
        sumsq += reduce_sum(xf * xf)              # fp32 归约

    inv_rms = rsqrt(sumsq / convert(fp32, h) + eps)

    # Pass 2：再次读取 x；gamma 与 store 也处理 tail。
    for h0 in range(0, h, 128):
        mask = h0 + lanes < h
        async_load(x_tile, x[row, h0 + lanes], mask=mask, other=0.0)
        async_load(g_tile, gamma[h0 + lanes], mask=mask, other=0.0)
        wait_for_all_loads()
        if h0 > 0:
            wait_for_store(y_tile)                # 复用输出 buffer 前等待上一块写出
        xf = convert(fp32, x_tile)
        gf = convert(fp32, g_tile)
        write_tile(y_tile, convert(fp16, xf * inv_rms * gf))  # 写入已有 buffer，不是 Python 变量重绑定
        async_store(y[row, h0 + lanes], y_tile, mask=mask)

    wait_for_all_stores()                         # 退出前完成最后一块写出
```

From the Sketch to the target DSL, the Coder turns fields into concrete calls. Compared with writing low-level C directly, what the model does less of is explicit byte addresses, part of the object lifetime, and event/ABI boilerplate. It still has to, or the Coder still has to:

- choose load/reduce/store APIs that really exist;
- use the correct parameter order, mask, and dtype conversion;
- write the tile, the address slice, the buffer, and the event object correctly;
- not quietly change `two_pass` into another algorithm during lowering.

**The performance decision does not disappear.** `128`, the two reads, one row per core, the local buffer, the reduction method, and load/store synchronization can all still be pointed at in the code. If the backend automatically changes to another tile, or introduces an implicit fallback, that must appear in the lowering trace or in the audit evidence. It cannot exist only inside the compiler.

### 3.5 Layer 4: low-level C — addresses, events, and lifetimes start to show

Below is C-style pseudocode of the same algorithm. `dma_*`, `vector_*`, and the event interface are fictional mnemonics.

```c
void rmsnorm_teaching(GlobalTensor x, GlobalTensor gamma, GlobalTensor y,
                      int m, int h, float eps, TargetV1 target) {
    int row = core_id();
    if (row >= m) return;
    LocalBuffer xb = local_alloc(128 * sizeof(fp16));
    LocalBuffer gb = local_alloc(128 * sizeof(fp16));
    LocalBuffer yb = local_alloc(128 * sizeof(fp16));
    float sumsq = 0.0f;

    for (int h0 = 0; h0 < h; h0 += 128) {
        int valid = min(128, h - h0);
        size_t x_addr = ((size_t)row * h + h0) * sizeof(fp16);
        dma_load_async(xb, x.base + x_addr, valid * sizeof(fp16),
                       ZERO_FILL_TO_128);             // 参数顺序和填充语义都要正确
        event_wait(xb.load_done);                     // 在第一次读取 xb 前等待
        sumsq += vector_square_reduce_fp32(xb, 128);  // fp16 输入，fp32 平方与归约
    }
    float inv = rsqrt_fp32(sumsq / (float)h + eps);

    for (int h0 = 0; h0 < h; h0 += 128) {
        int valid = min(128, h - h0);
        size_t offset = ((size_t)row * h + h0) * sizeof(fp16);
        dma_load_async(xb, x.base + offset, valid * sizeof(fp16), ZERO_FILL_TO_128);
        dma_load_async(gb, gamma.base + h0 * sizeof(fp16),
                       valid * sizeof(fp16), ZERO_FILL_TO_128);
        event_wait_all_loads();
        if (h0 > 0) event_wait(yb.store_done);         // 防止上一块异步写出仍在读 yb
        vector_scale_fp16io_fp32compute(xb, gb, inv, yb, 128);  // fp32 相乘后转 fp16
        dma_store_async(y.base + offset, yb, valid * sizeof(fp16));
    }
    event_wait_all_stores();
    local_free(xb);                                   // 真实系统还需核对所有生命周期
    local_free(gb);
    local_free(yb);
}
```

Compared with the target DSL, this layer adds: explicit byte addresses, API parameter order, event objects, allocation/free, and the launch ABI. If an LLM is asked to write this layer directly, it must not only understand RMSNorm. It must also get these mechanical details and the performance reasoning right at the same time. The value of a Sketch is to let the first class of details be handled, as far as possible, by a constrained lowering.

### 3.6 Layer 5: pseudo-assembly — physical instructions and registers become decisions

```asm
; 教学伪 ISA，仅展示第一遍的一个 tile；不是 Ascend、Metal 或任何真实 ISA
; r_x 指向当前 x tile，r_mask 是 tail mask，r_acc 保存 fp32 sumsq
VLD.F16.MASK  v_x, [r_x], r_mask, ZERO
VCVT.F32.F16  v_xf, v_x
VMUL.F32      v_sq, v_xf, v_xf
VREDSUM.F32   r_part, v_sq
FADD.F32      r_acc, r_acc, r_part
; 后续还要由编译器或作者处理循环分支、第二遍、rsqrt、转换与写出
```

This layer may also involve register allocation, instruction selection, the pipeline, physical synchronization, and instruction scheduling. Handing all of that to one LLM generation makes the search space larger and diagnosis harder. But even in a high-level DSL, these physical effects cannot be pretended to be unrelated to performance. The right approach is: **let the compiler do the mechanical mapping, and let the generated artifact and the profile expose the physical result.**

### 3.7 The five layers side by side: what is reduced is a class of decisions, not a class of responsibility

Looking up from the bottom, each layer of abstraction means the model directly handles one fewer class of lower-level decision. Walking down from natural language is filling in commitments step by step. Every "spared" in the table below is relative to a lower layer:

| Representation layer | What the same RMSNorm looks like | Which lower-level decisions can be spared by stopping here | Performance decisions that must still be kept explicit / checked | What this layer cannot prove |
| --- | --- | --- | --- | --- |
| Natural language | "Normalize each row, support different H, as fast as possible" | No low-level implementation is written yet, but semantics and acceptance still have a large number of unsettled items | Almost none of them are fixed | dtype, layout, schedule, and the acceptance definition cannot be uniquely recovered |
| Typed Sketch | An enumerated op + typed tensors + tile/buffer/stage/sync fields | Does not directly write a vendor API, a byte address, a physical register, or an opcode | Row parallelism, the H tile, two passes, storage, the reduction, synchronization | Cannot prove that the API lowering is correct or that the schedule is the fastest |
| Target DSL | A concrete kernel function, load/reduce/store/mask | Writes fewer byte addresses, part of the events/ABI, physical registers, and opcodes by hand | The same as above, and it must not be quietly changed by lowering | Compile success is still not numeric and performance success |
| Low-level C | buffers, DMA, addresses, events, launch | Usually does not need to allocate physical registers or choose a machine opcode directly; but the C API, addresses, and events have to be written correctly | Copy granularity, events, and lifetime control are added | Running through also does not prove there is no fallback or a distorted measurement |
| Pseudo-assembly | Physical registers, vector instructions, branches, and scheduling | Already the lowest layer. There is no lower-level decision left to spare | Instruction selection, register pressure, and the physical pipeline directly affect performance | "Closer to the hardware" alone cannot imply faster or more suitable for an LLM |

**The most important step is natural language → Sketch: the new fields are not "automatically deduced" from the original sentence. They are design commitments filled in by the model or by a person.** Those commitments must be reviewable. Otherwise a Typed Sketch only turns a guess into YAML.

> **Remember this:** a good abstraction reduces mechanical decisions and implicit guesses. It does not delete performance decisions. Every time you sink one layer, you have to be able to answer "who made this decision, and where is it checked."

---

## 4. Why a DSL that was originally for people gets chosen by an agent

### 4.1 It is usually not the model "choosing a language" by taste

Strictly, the common process is:

```text
系统设计者建立候选 DSL/track 白名单
  → capability gate 按 target、算子类型和工具链排除不可行路线
  → harness 提供该路线的版本化技能、文档、编译与验证工具
  → 可选的路由器依据历史评测选择路线；信息不足则探索、回退或弃权
  → LLM 只在被允许的路线上提出候选
```

CANNBot-CAKE is an example of the later kind, "dynamic routing from historical evaluation." It is not the default shape of every system (see §8.5). So "a human DSL was chosen by an agent" is usually a **systems-engineering choice**: a syntactic prior is only one of the conditions. An existing compiler, runtime, examples, tests, and a deployment path matter just as much.

### 4.2 A low-corpus failure is mainly a "platform-fact gap," not only a syntax gap

Every row of the table below is **the original paper's wording**. The task sets, models, and metrics differ. They cannot be ranked against each other.

For a first reading, `Comp@1` / `Pass@1` below are one-candidate compile / functional-correctness metrics; more generally, `pass@k` means at least one of k candidates meets the stated metric, so k is part of the budget. SFT means supervised fine-tuning; RAG means retrieval-augmented generation.

| Evidence | What was observed | The direct meaning for design |
| --- | --- | --- |
| **AscendKernelGen**: among about 4,000 AscendC failures, API/overload 51.9%, dtype/conversion 19.8%, scope/lifetime 16.4%, and syntax/structure plus macros/preprocessing and the like total 3.7%. Qwen3-8B zero-shot compiles 1.39% on L2/L3, and functional correctness after compile is 0% (NPUKernelBench, 158 operators) | Code that "looks like C++" does not fill in platform API, type, and object knowledge | Prefer to provide signatures, types, scopes, and compilable examples, rather than training only syntax ([本地 PDF](2601.07160_ascendkernelgen-a-systematic-study-of-llm-based-kernel-generation.pdf) Table 1, Figure 7) |
| **MultiKernelBench**: on 285 tasks, Claude-Sonnet-4's Comp@1/Pass@1 on CUDA is 92.3%/47.0%. The highest Pass@1 of any model on AscendC is DeepSeek-V3's 2.5%. Among AscendC compile failures, 74.8% contain `no member named` | The same model's ability cannot be moved across platforms directly | Measure per backend, and connect a real compiler ([本地 PDF](2507.17773_multikernelbench-a-multi-platform-benchmark-for-kernel-generation.pdf) Table 4) |
| **NKI-Agent**: 150 tasks, NKIGen-Bench, the Trn1 real-device definition. Opus 4.8 (rank-aware prompt) goes from single-shot 6.0% (9/150) to NKIAgent (at most 10 tool rounds) 77.3% (116/150). Qwen3-Coder-30B-A3B + SFT goes from 19.3% (29/150) to 20.7% (31/150) | A tool loop can amplify a strong model's ability, but it does not guarantee that every model gets the same gain. The budgets of single-shot and multi-round are not the same | Do not report only the best row, and do not treat 6.0%→77.3% as a same-token, same-round ablation ([arXiv HTML：2607.04395](https://arxiv.org/abs/2607.04395) Table 1, Table 3) |
| **NPUEval**: AMD NPU, 102 operators. After vectorized-kernel RAG was added, most models improved on vectorization, but DeepSeek R1 went down. The paper links the cause to a Chess-specific pragma in the examples that does not match the LLVM-AIE toolchain | Retrieved material can also pollute target knowledge | Examples must be bound to a toolchain. An "official/public example" cannot be treated as unconditionally correct context ([arXiv HTML：2507.14403](https://arxiv.org/abs/2507.14403), the RAG and DeepSeek R1 result analysis) |
| **JAXBench**: Gemini 3 Flash, 50 Pallas workloads. With no target context, 99.7% of best-of-N samples and 93.8% of iterative-agent samples fail at compile or at the first execution. With Autocomp target context and the search algorithm unchanged, per-sample correctness goes from 5.8% to 37.3% | For an under-represented language, target information may be one of the primary bottlenecks | Fill in the current API, architecture, rules, and selected examples first, and only then talk about a more complicated search ([arXiv HTML：2607.20466](https://arxiv.org/abs/2607.20466) §3.2, §4) |

This evidence does not support "every failure is only a lack of information." The huge gap between different models under the same NKI-Agent tools is exactly evidence that **a capability gap remains after information is filled in**. Adding context in JAXBench also does not mean API misuse goes to zero.

### 4.3 Ready-made assets that a human DSL provides

| DSL / programming surface (a qualitative comparison) | Why it might be included as a candidate | Failures that still have to be guarded against |
| --- | --- | --- |
| **AscendC** | It expresses Ascend low-level semantics directly, and it has a CANN compile, examples, deployment, and measurement ecosystem | The burden of API, types, storage, alignment, synchronization, and the host/device interface is heavy |
| **Triton-Ascend** | A Python/Triton style can reuse part of an existing programming pattern, and it can connect an Ascend backend | Knowing Triton is not the same as knowing Ascend resources and the Cube/Vector path |
| **TileLang-Ascend** | A tile representation and the TVM ecosystem, suitable for expressing data blocks and a schedule | tile, the storage hierarchy, the pipeline, and target-specific lowering can still be wrong |
| **PyPTO** | A Python/Tile multi-layer representation and observable generated artifacts, with an existing CANNBot orchestration route | "Multiple IR layers" must not be misread as automatically solving hardware scheduling and deployment |
| **CANNBot-DSL** | Explicit storage, movement, tile, and program order, with examples, documentation, precision tests, and observation of generated artifacts | The public repository is not a complete compiler source tree. The backend wheel, the version, and the target still have to match |
| **EasyAsc** | Python → instruction IR. A simulator can be used first, then lowering to AscendC | The process state of the target facade, the tail, shape binding, synchronization, and precision still need an external check |
| **NKI / AMD AIE / Pallas** | Each has a real toolchain and a corresponding agent evaluation, so execution feedback can be formed | Their models, storage, APIs, and target constraints differ. Scores cannot be moved from one to another |

What they share is: **they turn the model's output from a piece of text into a candidate that a tool can reject, execute, and measure.** A language that was not chosen is not necessarily a bad design. It may only lack a mature backend, tests, or a deployment chain.

> **Remember this:** a human DSL gets chosen often because it already brings the asset combination of "a syntactic prior + a compiler + examples + verification + deployment," not because it is the shortest or the most popular.

---

## 5. Common failure modes → DSL / IR / compiler / harness design

### 5.1 A mapping table that can be used directly in a design review

The RMSNorm failure examples in the table below are all **teaching constructions**, used to explain the mechanism. They do not claim that these errors appear as RMSNorm in some paper. The paper evidence after the table says why these failure classes are worth defending against.

| Failure mode | What it might look like in RMSNorm | How the DSL / IR should be designed | What the compiler / verifier should do | What the harness / acceptance should do |
| --- | --- | --- | --- | --- |
| **API hallucination** | Invent `fast_rmsnorm()` or a load primitive that does not exist | A small core instruction set, enumerated ops, a typed API schema of the current target. Forbid freely importing an unknown interface | Resolve the signature at construction time. An unknown symbol gives a usable near alternative, rather than only reporting "failed" | Retrieve the current-version API. Classify a compile failure separately. Do not count it as a numeric failure |
| **Parameter order / type error** | Treat `mask` as `other`, or pass an fp16 pointer to an fp32 parameter | Keyword arguments, explicit dtype/space types, a uniform calling convention | Type checking, overload resolution, shape/unit checks | Save the shortest error and the call site. A repair goes back only to the Coder, rather than randomly changing the algorithm |
| **Implicit layout** | Treat row-major `x[m,h]` as column-major, or ignore stride | Tensor fields explicitly write layout/stride/alignment. Do not depend on an undeclared global default | Check producer/consumer layout compatibility and address constraints | Test a non-trivial stride on layouts the contract supports. An undeclared layout should be refused. Do not look only at a single contiguous input |
| **Buffer overrun / lifetime error** | `x/gamma/y` tiles are resident at the same time and exceed local memory, or a buffer that has not finished being read is reused | space, shape, dtype, lifetime, and alias/ownership of a buffer become typed objects | Do resource accounting, live-range, and alias checks. When the capacity is unknown, return undecidable | The static gate comes before the real device. Record the peak, not only the source declaration. Recheck on the real target |
| **A tail out of bounds, or a polluted reduction** | `H=3` still reads 128 elements, or an out-of-bounds position is filled with 1 and the sum of squares is polluted | The tile and `shape_domain` are explicit. Tail load/store semantics are written as an enumeration | Check the boundary predicate and the fill semantics of a masked op. Do a memory-safety analysis as far as possible | Must test in-contract boundaries such as `H=1,3,7,128,129`. A fresh shape, an address guard, and a numeric golden are separate |
| **Missing synchronization / a wrong wait** | Reduce before the load has finished, or exit before the last block's store has finished | copy/compute/store stages, events, scope, and dependences are made explicit | Check the producer→wait→consumer order and the barrier scope | Verify under real-device pressure and different shapes. Classify a hang and a wrong result. One pass does not let you claim there is no race |
| **Wrong parallelism / a wrong reduction** | Several cores update one row's `sumsq` at the same time, with no cross-core reduction, or H is also treated as an independent parallel axis | The parallel axis, the reduction axis, and per-core ownership become fields | Check data races, the reduction's associativity, and inter-core dependences | A multi-shape differential. Route "algorithm/schedule wrong" to the Designer. Do not only fix syntax |
| **A wrong precision path** | Accumulate a very long row in fp16, or the backend silently lowers a declared fp32 path to low precision | acc dtype, conversion points, and the allowed precision commitment are explicit | Check type lowering and the actual instruction path | Test with a large magnitude, near zero, a long reduction, and a strict/calibrated tolerance. Record the path that was actually generated |
| **Correct but slow** | A serial reduction per element, one core handling every row, a tile that is too small, or two reads that cause unnecessary traffic | Keep performance controls such as tile, parallelism, buffer, pipeline, and reduction. Do not write only the formula | Give a bottleneck/resource report. A cost model only ranks. It does not announce the fastest | Time against a suitable baseline. Report the performance distribution inside the correct pool. A slow candidate is not published automatically just because `correct=True` |
| **A forged performance / a speculative pass** | Special-case only a public shape, return a cache/constant, or modify the timing and the golden | The shape domain and the allowed specialization are written into the contract. A candidate cannot express write permission on scoring materials | A structural audit of a suspicious guard, a no-op, and a compute path that was not called. A regex is not a proof | Independent hidden/fresh inputs, a degenerate-task screen, immutable scoring materials, a recheck after timing. A person audits an anomalous speedup |
| **Framework fallback** | The target kernel fails to compile, the wrapper quietly calls eager RMSNorm, and the result is still "correct and fast" | An explicit backend/track and fallback state. Forbid an implicit replacement | Record the actual lowering/link/load path and the symbol source | Tag the execution trace generated/fallback. If the contract forbids fallback, refuse. If it allows it, report them separately |
| **Stale knowledge / a mismatched target** | Copy an old compiler pragma. Use the UB/layout assumption of a 48-core machine on a 40-core machine | target, compiler, and skill/example version are first-class fields. Old knowledge has an invalidation condition | Refuse an unsupported instruction and resource by the capability fingerprint. Missing information is undecidable | Version-filtered retrieval. After a target/toolchain change, mark an old conclusion unverified and confirm again |
| **Only pass/fail, and the repair thrashes** | After a numeric error, tile, eps, mask, and synchronization are changed at the same time, and nothing can be attributed | A stable artifact ID, a field path, and a lowering trace | Return a stable error code, the stage, the region, the related contract, and the minimal evidence | Change one class of problem at a time inside the budget. Keep the raw log, but give the model a short, actionable diagnosis |
| **An infrastructure failure counted as a model failure** | The device is busy, the compile service times out, or a dependency is missing, but it is recorded as "the kernel is incorrect" | Candidate state and execution state are separate | Distinguish a tool error from an error in the program being checked | List `infra_failed / timeout / inconclusive` separately. A retry uses an independent budget. It cannot be forged into a pass or an algorithm fail |
| **Unbounded retry, cost out of control** | A kernel that was already correct is repeatedly broken by an unrelated warning, and real-device time keeps growing | An artifact that can be modified locally, so each round does not rewrite everything | Cheap static checks first. Expensive checks are upgraded on demand | Limit rounds, tokens, tool calls, device time, and the budget. Record the total cost of each accepted candidate |

### 5.2 The hard evidence behind this table

- **A tail is not a corner case.** One softmax tail-mask mutation in Correctness Illusion fails 13 of 30 random shapes, but fails 0/10 when only regular shapes are used. The problem appears at `H=3` and disappears at `H=256` ([本地 PDF](../可信harness/papers/2606.20128_correctness-illusion.pdf) §4). This supports "put the shape domain and the tail into the contract." It does not support "every model has the same bug rate."
- **Correct but slow is not a theoretical worry.** A TileLang LayerNorm in Correct-but-Slow passes the correctness gate, yet on a large GH200 shape it is 323× slower than PyTorch. RMSNorm also has a 117× case ([本地 PDF](2607.04454_correct-but-slow-an-empirical-study-of-the-gpu.pdf) §IV). So the correctness gate and the performance gate must be separate.
- **"Too fast" also has to be audited.** KernelBench-Verified reports a ReLU candidate that uses an all-positive input and a shape guard to return the input unchanged, and gets 374× under the standard protocol. A hidden negative input makes it fail ([本地 PDF](../可信harness/papers/2607.16241_kernelbench-verified.pdf) Appendix H).
- **A toolchain mismatch can reverse knowledge.** Besides the NPUEval RAG counterexample, CANNBot-CAKE also records that a development machine with 48 vector cores and an official evaluation machine with 40 cores made the first official submission fail 12 cases. The local oracle inside that round had passed ([本地 PDF](../可信harness/papers/2610.31034_cannbot-cake.pdf) §4.4).

**The key boundary:** a DSL/IR can make some errors unrepresentable or checkable at construction time, but it cannot by itself solve numeric coverage, the real execution path, the validity of timing, permissions, and publication. When a static check does not have enough information, it should output `unknown/inconclusive`. "Not found" must not be treated as "passed."

> **Remember this:** every class of failure has a cheapest line of defense and a final external judgment. Do not push every problem onto the DSL, and do not expect the harness to rescue a representation that cannot express a key fact.

---

## 6. Ten operational principles for "designing for an LLM"

### 6.1 The master table: what it solves, how to implement it, what overdoing it does, and how to verify it

This table is itself a design-review checklist. Every row has to answer all four columns at once. Writing only "concise, explicit, modular" is not a finished design.

| # | Principle and the failure it solves | How to implement it | What overuse does | How to verify that it is actually useful |
| --- | --- | --- | --- | --- |
| **1** | **A small, canonical typed vocabulary**<br>Solves API hallucination, synonymous spellings, and parameter chaos | Keep only the necessary primitives. Ops/hints are enumerations. tensor, shape, dtype, and space have types. Prefer a canonical form for the same class of operation. An unknown value may be an explicit `unknown` rather than a wild guess | A vocabulary that is too small cannot express an expert schedule. Over-canonicalization forces a legal optimization to be rewritten, or leaves a new operator with no path | Make illegal API/type mutations, and measure the construction-time rejection rate. Have an expert reproduce a representative fast kernel, and measure expressive coverage. Compare with free text under the same model and the same budget |
| **2** | **An explicit target, version, and capability fingerprint**<br>Solves implicit global state, stale knowledge, and cross-machine misuse | Each artifact binds the device, compiler, runtime, skill/example version, and resource capability. Forbid an implicit process-level target. A fingerprint change invalidates an old conclusion | A fingerprint that is too fine fragments the cache and remeasures on any small change. One that is too coarse reuses wrongly | Make negative cases of an unknown target, an old compiler, and a different core count. Check whether it refuses or abstains. Measure the effective reuse rate and the cost of missed reuse |
| **3** | **Hide mechanical boilerplate, and keep the minimum necessary performance controls**<br>Solves the dilemma of low-level burden and "correct but slow" | Hide repeated initialization, a fixed launch format, and metadata that can be derived. Explicitly keep parallel/tile/buffer/stage/sync/layout/acc dtype. The lowering trace can be inspected | Exposing every control falls back to low-level C. Hiding everything makes an optimization inexpressible. Treating "recommended_fast" as a performance guarantee is worse | Use the same algorithm to make a correct-and-slow variant and a correct-and-fast variant, and confirm the representation can express both. Diff the generated artifacts and measure performance on the real target |
| **4** | **Turn a commitment into a machine-checkable contract**<br>Solves buffer, layout, lifetime, tail, synchronization, and wrong parallelism | Build typed fields and static rules for resources, the shape domain, memory space, alias, event scope, boundaries, and dtype. An unknown capacity/semantics returns undecidable | Too many rules falsely reject a legal kernel. A formal model that disagrees with the hardware manufactures a "passed" illusion. The verifier itself also gets complicated | Build a correct control and an injected-bug corpus. Measure missed detections and false rejections separately. Compare with real compile/execution. Regress every rule change |
| **5** | **Staged lowering, with a checkable artifact at each stage**<br>Solves the high entropy and the attribution difficulty of generating a whole kernel at once | For example intent→Sketch→host tiling→device initialization→compute→alignment. Each step has a schema/compile check. Keep a source map. Return to the matching stage by error type | Too many stages amplify tokens, latency, and error propagation. An error in an earlier stage may be "fixed" by a later stage until it cannot be traced | Do a same-budget ablation against one-shot generation. Count the failure-localization rate of each stage, the total cost, and the final pass rate. Check whether an artifact can be replayed |
| **6** | **A local, stable, actionable diagnosis**<br>Solves only pass/fail, and thrashing during repair | The error code includes the stage, the artifact/field path, the contract that was violated, the minimal failing input, and a suggested repair owner. The raw log is saved separately. Distinguish blocking, report, and hint | Giving a wrong root cause too early misleads the model. A diagnosis that is too long dilutes the context. Too many warnings induce unrelated edits | Inject a known bug. Measure diagnosis localization and repair-routing accuracy. Compare the number of repair rounds and the rate of "breaking a candidate that was already correct." Allow unknown when it is undecidable |
| **7** | **Retrieve a small example and a hard constraint by category, target, and version**<br>Solves a low corpus and stuffing a whole manual into the context | Hard-filter DSL/backend/compiler first, then retrieve by operator category/shape/bottleneck. Separate API facts, hard constraints, counterexamples, and optimization knowledge that carries a measurement. Record the source and the invalidation condition | Too many examples dilute the context, encourage copying, and leak tests. A wrong version actively hurts. A best-practice essay is not optimization evidence | Do an ablation of no context / the whole manual / a selected context. Test generalization on unseen tasks and different versions. Record retrieval hit rate, wrong-citation rate, and token cost |
| **8** | **An independent layered oracle and a protected harness**<br>Solves self-justification, false correctness, a forged performance, and an implicit fallback | schema→resources→compile→numerics→path audit→performance→confirmation remeasure. The golden/tolerance/inputs/timing cannot be modified by the candidate. Candidate permissions are minimized. Fallback is an explicit tag | Too many gates increase cost and false rejections. A test oracle with insufficient coverage can still pass falsely. A tolerance that is too loose absorbs bugs. One that is too tight falsely rejects a legal numeric difference | Audit the gates with an adversarial candidate, a degenerate input, a tail/fresh shape, and an anomalous speedup. Calibrate the tolerance. The confirmation gate binds the kernel, the target, and the baseline. An independent review before publication |
| **9** | **Budget, cost, and abstention are first-class design**<br>Solves unbounded retry, wasted real-device time, and a wrong attribution of infra | Cheap gates before expensive gates. Limit rounds, tokens, tool calls, and device time. Adjust exploration by stage. Record the cost of each candidate. List infra/unknown separately | A budget that is too small kills a hard problem that converges slowly. A cost model that is too strong prunes a kernel that is actually fast. Chasing low cost too early selects only a conservative plan | Report a "budget — success rate — accepted-candidate cost" curve, not only the best result. Measure the correlation of the cost model with measurement. Evaluate difficulties separately. Keep the undecidable cases |
| **10** | **The DSL, the compiler, and the harness evolve together, but a change has a human review and a version**<br>Solves a repeated failure that is forever patched in the prompt | Classify a recurring failure as an IR primitive, a lowering, a verifier, a diagnosis, an example, or a cost-model problem. Run the corpus after the change. Bind a version, and be able to roll back. Merging and widening the applicable range are approved by a person | Self-modifying a gate turns into weakening the gate. Primitive/rule inflation raises maintenance cost. Evolving and evaluating on the same batch of tasks overfits | Compare the old and new versions on held-out tasks and an attack corpus. Report missed detections, false rejections, performance, and maintenance cost separately. Review the diff and the evidence. Do not accept the model's self-report |

The correspondence of these principles to public designs can be checked directly: AKG's minimal primitives and the separation of strategy and implementation ([AKG](2512.23424_akg-kernel-agent-a-multi-agent-framework-for-cross.pdf) §3.2), Cake IR's Canonical/typed/analysis-friendly/test-gated principles ([CAKE](../可信harness/papers/2608.12629_cake-compiler-agent-codesign.pdf) Appendix B), and AscendCraft's pass-by-pass lowering and category examples ([AscendCraft](2601.22760_ascendcraft-automatic-ascend-npu-kernel-generation-via-dsl-guided.pdf) §3–4).

### 6.2 The hard part of principle 3: how to find the "minimum necessary control"

Use three questions to delete, rather than deciding whether a field stays by how it looks:

1. **If it is deleted, does the model still have to guess?** If target, layout, or synchronization, once deleted, can only be guessed from context, it should be explicit.
2. **If it is kept, can it change a real optimization plan?** If tile, buffer, or the reduction strategy can distinguish a fast kernel from a slow kernel, it cannot be handed only to an unobservable black box.
3. **Can the backend derive it with no ambiguity?** A fixed ABI, repeated initialization, and metadata derived from shape are usually suitable for lowering. But the derivation rule must be checkable.

In RMSNorm, `h_tile` is a schedule field that should be visible. The concrete byte address of `x_tile` can be derived by lowering. `fp32 accumulator` is a numeric contract. It should not be hidden "to write fewer characters." `recommended=fast` is not a verifiable commitment. It is far less useful than `memory_space=local, tile=128, two_pass=true`.

### 6.3 The concrete shape of principle 6: what a good diagnosis looks like

```json
{
  "status": "rejected",
  "code": "TAIL_LOAD_FILL_INVALID",
  "stage": "typed_sketch",
  "path": "boundary.h_tail.load",
  "observed": "mask_and_fill_one",
  "expected_contract": "square-reduce 的无效 lane 必须贡献 0",
  "minimal_case": {"M": 1, "H": 3, "h_tile": 128},
  "repair_owner": "designer",
  "blocking": true
}
```

This is a teaching example, not a repository error code. Compared with "numerically incorrect," it adds **the location, the commitment that was violated, a minimal reproduction, and the repair responsibility**, and it is easier to enter the next round's context than a whole compile log. It may still be only a diagnostic hypothesis. If the harness does not have enough evidence, `code` should allow `UNKNOWN_NUMERIC_MISMATCH`, rather than confidently inventing a root cause.

### 6.4 The concrete shape of principle 7: do not mix four classes of knowledge into one lump

| Knowledge class | An RMSNorm example | The most suitable representation | Invalidation condition |
| --- | --- | --- | --- |
| An API fact | The signature of load, and the order of mask/other | The schema that matches the current compiler, and a minimal call example | The compiler or the DSL version changes |
| A hardware hard constraint | Local buffer capacity, alignment, supported dtypes | A machine-checkable target profile | The chip or the resource model changes |
| A category structural example | The two-pass scan, the tail, and the synchronization skeleton of a row normalization | A small, complete, compilable example that carries a test | The operator structure or the shape domain differs too much |
| Optimization experience | Under some bottleneck, changing the reduction or the buffer improved a measurement | An experience tuple that carries the applicable symptom, the code diff, the measurement, and the baseline | The target, the baseline, the version, or the bottleneck changes |

AscendOptimizer's counterfactual says the last row well: giving the model an oracle-level bottleneck description but no retrieved experience reaches the target latency only 1 time in 100. Adding the official Best Practices document is still 1/100. It supports "optimization experience has to carry a concrete transform and a measurement." **It does not mean every document is useless** ([本地 PDF](../可信harness/papers/2603.23566_ascendoptimizer.pdf) §4.3).

> **Remember this:** every principle has to carry a side effect and a way to verify it. There is no "more is better" for abstraction, documentation, diagnosis, static gates, or the search budget.

---

## 7. Good design versus bad design: from the shape of the code to one acceptance sequence

### 7.1 Comparison table

| Design point | Bad design | Good design | Why the good design is easier to verify |
| --- | --- | --- | --- |
| **target state** | After `set_device("latest")`, every kernel depends on process-level implicit state | The artifact explicitly carries a target/compiler/capability fingerprint. Unknown means refuse or abstain | You can judge whether the knowledge, the code, and an old measurement apply to this execution |
| **An optimization hint** | `@hint("make it blazing fast")`, a free string | Enumerated or typed fields such as `parallel_axis=m`, `h_tile=128`, `pipeline=2`. An unknown enumeration is an error | The value domain can be checked, it can be mapped to lowering, and a diff and a measurement can be done |
| **The generation process** | One prompt generates the whole set of host, device, ABI, mask, synchronization, and deployment | Intent→Sketch→target code in stages, and each step leaves an artifact and a check | You can locate which step introduced the error, and avoid a full rewrite every round |
| **Feedback** | `FAILED`, or several KB of raw log | A stable error code + a field/region + minimal evidence + a repair owner + a link to the raw log | The model knows which decision to change, and a person knows whether the diagnosis is trustworthy |
| **Context** | The whole manual, every backend's examples, and historical experience are stuffed in together | Hard-filter by target/version/category first, then retrieve a few examples and entries related to the current error | Reduces version pollution and context dilution. The contribution of each class of knowledge can be measured |
| **The success judgment** | The model says "I measured it, 10× faster" | An external golden, the real execution path, an independent timing, a suitable baseline, a confirmation remeasure | The generator and the judge are separate. An anomalous result can be replayed |
| **fallback** | On failure, quietly call a framework operator, and still record the result as a generated kernel | An explicit three-state of generated / fallback / unsupported. The contract decides whether it is allowed | Prevents a "pass" from actually coming from another execution path |
| **Scoring materials** | The candidate can change the shape, the tolerance, the golden, and the timing script | The contract and the scoring materials are read-only. Expanding the domain uses an independent, same-source, unseen shard | Prevents scoring by changing the question rather than improving the kernel |
| **System evolution** | The model finds a failure and directly changes the verifier so that it passes | Proposal → attack/legal corpus → missed-detection and false-rejection evaluation → human-review merge → versioning | Improving the verifier is itself subject to verification |

### 7.2 Two minimal code comparisons

**Implicit global state versus an explicit target (teaching pseudocode):**

```python
# 坏：调用顺序改变全局含义；旧样例和旧测量也无法确定属于谁
set_global_target("some_npu")
kernel = compile(rmsnorm_source)

# 好：编译输入自包含；能力未知是显式状态，不是默认通过
target = Target(device="teaching-npu-v1", compiler="teaching-cc-1")
kernel = compile(rmsnorm_source, target=target, capabilities=target.capabilities)
```

**A free-string hint versus a verifiable commitment (teaching pseudocode):**

```python
# 坏：编译器无法判断 fastest 的语义，也无法做可靠的静态检查
@llm_hint("use the fastest memory and amazing pipeline")

# 好：值域、单位和资源承诺明确；但是否真的更快仍由实测决定
@schedule(memory_space="local", h_tile=128, pipeline_depth=2)
```

### 7.3 The sequence from one generation to acceptance

```mermaid
sequenceDiagram
    autonumber
    participant O as Task and verification owner
    participant H as Harness
    participant M as LLM
    participant C as Checker and compiler
    participant G as External numeric oracle
    participant P as Performance and path audit
    participant R as Publication owner

    O->>H: Freeze the contract, permissions, budget, baseline, and shape domain
    H->>M: Supply retrieval material and tool entries for the current target
    M->>H: Submit a Typed Sketch
    H->>C: Request schema, resource, and target checks
    alt Static checks fail or are undecidable
        C-->>H: Return localized diagnostics and evidence status
        H-->>M: Request a local repair within the remaining budget
    else Static checks pass
        C->>C: Lower and compile while preserving a trace
        H->>G: Compare candidate and reference on controlled inputs
        alt Numerics fail or the path is unclear
            G-->>H: Return the minimal failure and undecidable items
            H-->>M: Route repair by failure class
        else Numerics pass
            H->>P: Audit the real path and time on the bound target
            P-->>H: Return latency, baseline, noise, fallback, and cost evidence
            H->>H: Confirm again with the same kernel and target
            H->>R: Submit the evidence package and applicable domain
            R-->>H: Accept, reject, or abstain, and never expand scope automatically
        end
    end
```

Note that neither loop in the sequence is "retry forever": the harness must know the remaining budget. When the budget is exceeded, the target is unknown, or the oracle is unavailable, it may be **undecidable / abstain**. That is more reliable than forcing a boolean answer.

### 7.4 Minimal end-to-end pseudocode: intent → Sketch → target code → evidence

**The following is still a teaching sketch. It is not an API of this repository, and it was not executed in this document.** What it shows is the data flow and the trust boundary, not a runnable security sandbox.

```python
@dataclass(frozen=True)
class Evidence:
    status: str                 # rejected / inconclusive / eligible
    compile_log: str | None
    numeric_report: dict | None
    path_report: dict | None
    perf_report: dict | None
    cost_report: dict
    fingerprint: str            # sketch + source + binary + target + contract + skill 版本

def build_candidate(intent, frozen_contract, retrieved_examples, budget):
    # 唯一交给 LLM 的是“提出候选”；它不能修改 frozen_contract 或评分函数。
    sketch = llm_propose_typed_sketch(intent, frozen_contract, retrieved_examples)

    static = independent_static_check(sketch, frozen_contract.target)
    if static.status == "unknown":
        return inconclusive_with_missing_evidence(static)
    if not static.passed:
        return rejected_with_local_diagnosis(static)

    target_source = lower_with_trace(sketch, frozen_contract.target)
    compiled = external_compiler(target_source, frozen_contract.target)
    if not compiled.ok:
        return rejected_at_stage("compile", compiled.log)

    numeric = external_numeric_oracle(
        compiled.binary,
        reference=frozen_contract.golden,
        cases=frozen_contract.public_and_hidden_cases,
        tolerances=frozen_contract.tolerances,
    )
    if numeric.status == "unknown":
        return inconclusive_with_missing_evidence(numeric)
    if not numeric.passed:
        return rejected_with_minimal_case(numeric)

    path = audit_execution_path(compiled.binary, forbidden=frozen_contract.fallbacks)
    if path.status == "unknown":
        return inconclusive_with_missing_evidence(path)
    if not path.matches_declared_backend:
        return rejected_or_explicitly_label_fallback(path, frozen_contract)

    perf = external_measure(
        compiled.binary,
        baseline=frozen_contract.baseline,
        target=frozen_contract.target,
        timing_policy=frozen_contract.timing_policy,
    )
    confirmed = independent_remeasure(compiled.binary, frozen_contract, perf)
    cost = budget.actual_cost_so_far()

    # eligible 只表示“证据足以交给发布评审”，不表示自动上线。
    if confirmed.inconclusive:
        final_status = "inconclusive"
    else:
        final_status = "eligible" if confirmed.meets_frozen_gate else "rejected"
    return Evidence(
        status=final_status,
        compile_log=compiled.log,
        numeric_report=numeric.report,
        path_report=path.report,
        perf_report=confirmed.report,
        cost_report=cost,
        fingerprint=hash_all_artifacts_and_versions(...),
    )
```

The real permission boundary has to be implemented by the filesystem, the process, the tool interface, and read-only artifacts. `frozen` in the pseudocode is only the intent. It cannot be treated as a security proof.

> **Remember this:** a good design gives every step a clear input, output, check, and owner. A bad design kneads "generate, tune, verify, accept" into one unauditable black box.

## 8. Key cases: read the design mechanism, the evidence, and the boundary together

These cases are not a leaderboard. Read each one as **mechanism → original evidence → boundary**, and use the numeric tables to check the scope of a claim rather than to rank different systems.

### 8.0 Separate four similar names first

| Name | What it is | Target and main materials | What it must not be written as |
| --- | --- | --- | --- |
| **AscendCraft** | A DSL-guided transcompilation paper | Ascend NPU; a lightweight DSL + category examples + four-pass LLM lowering | It is not Cake IR, and it cannot be claimed to have an official open-source implementation |
| **CAKE / Cake IR** | Compiler–Agent Co-Design; the agent directly edits a typed schedule IR | NVIDIA GPU; explicit warp/buffer/pipeline/barrier, static gates, and a cost model | It is not the Ascend routing system of CANNBot-CAKE |
| **CANNBot-CAKE / CAKE2** | An Ascend-native system for multi-DSL generation, evolution, routing, and knowledge reuse | CANN-Bench, several code-generation tracks, the CAKE Book | It is not the GPU Cake IR. The CAKE Book is also not Cake IR |
| **CANNBot-DSL** | A public example, documentation, precision-test, and backend-distribution project of one concrete DSL | Explicit storage/movement/tile/order in Python, and observable generated artifacts | The public repository is not a complete compiler source repository. The backend is provided mainly by a wheel |

This distinction is not a naming fuss. Their **representation layer, hardware target, verification evidence, and open-source status all differ**, so numbers and conclusions cannot be borrowed from each other.

### 8.1 AscendCraft: insert an intermediate DSL, mainly to solve "how to write it"

Local paper: [AscendCraft](2601.22760_ascendcraft-automatic-ascend-npu-kernel-generation-via-dsl-guided.pdf) (read §3–5 first).

Its design mechanism splits into three things:

1. **Abstract accidental complexity**: hide details such as the tedious configuration of `DataCopyPad`.
2. **Keep target-related control**: UB/L1 allocation, CopyIn–Compute–CopyOut, tiling, and inter-core structure stay explicit.
3. **Constrain the generation path**: category/shape-related expert examples, and a four-pass lowering of host→kernel initialization→kernel compute→optional alignment/padding, with compile feedback after each pass.

This corresponds in design to the RMSNorm layering of §3: first let the model express the dataflow and the schedule, then let a later stage handle vendor API details. But remember that its lowering is itself LLM-guided, so **the compile of each pass and the final external verification cannot be omitted.**

**The original paper's results, and the limits that must be read with them** (Ascend 910B2, CANN 8.1, PyTorch 2.6):

| Metric | The original paper's wording | How it must not be read |
| --- | --- | --- |
| Comp@1 / Pass@1 | 98.1% / 90.4% on 52 kernels | Not a reproduction in this repository, and not a general success rate for every NPU operator |
| Fast0.2 / Fast0.8 / Fast1.0 | 82.7% / 57.7% / 46.2%, denominator PyTorch eager | 90.4% correct is not 90.4% matching eager, and it is even less matching a vendor library |
| Category boundary | MatMul and Conv as whole classes were not included. The authors say the Cube path is still being explored | The conclusion cannot be extrapolated to the operators that need MMA/Cube the most |
| Comparison numbers | The text cites a prior work's 13.0% correctness for Claude Sonnet-4 writing AscendC directly | This is a literature comparison. It should not be written as an ablation in which every variable was strictly controlled |
| A new-architecture case | Two mHC kernels correct in one pass, initially 6.6×/3.0× relative to eager, and 15.9×/7.2× after further human and LLM optimization | The final numbers include later human and LLM optimization. They cannot all be attributed to one generation |

Two evaluation details are worth a classroom discussion: Normalization's Fast1.0 is only 37.5%, and Reduce's Fast0.8/Fast1.0 are both 0%. The paper uses updated KernelBench shapes so that a single-core execution exceeds 15 ms, to reduce the risk that launch overhead dominates the measurement. They further show: **"can generate" and "the generation has performance value" are two gates.**

As of the materials described in the [local retrieval note](NPU与昇腾资料.md), no official open-source implementation of AscendCraft was found. That is not a proof that it will never be open-sourced, and a third-party repository of the same name cannot be passed off as it. This document uses only the DSL definition and the cases the paper made public.

### 8.2 Cake IR: not hiding the hardware, but making the hardware commitment verifiable

Local paper: [CAKE: Compiler–Agent Co-Design](../可信harness/papers/2608.12629_cake-compiler-agent-codesign.pdf) (read §2–4, §6, and Appendix B first).

Cake IR is a typed, hardware-explicit schedule representation. The agent writes the warp role, buffers, SMEM/TMEM views, the pipeline, barriers, instructions, and data-representation commitments. It deliberately does not require the agent to operate on layout algebra, but it does require a concrete layout commitment to be written, and then the compiler judges whether the commitment is legal.

Its harness splits checks into different scopes:

| Check class | Role | What it still cannot replace |
| --- | --- | --- |
| Program safety | Find synchronization, order, and memory-use hazards before compile | Cannot replace every real-device race and numeric test |
| Hardware conformance | Check resources, instructions, and the architecture contract | When the target model is incomplete, it can still misjudge |
| Data consistency | Check that the dataflow and the producer/consumer representations are compatible | Does not prove that the formula is the user's intent |
| Schedule semantics | Check structural invariants of the declared schedule | Does not prove the schedule is the fastest |
| Cost model / reports / hints | Ranking and filtering, a bottleneck report, a non-blocking suggestion | Final performance is still the device measurement |

It also shows how a harness evolves under control: a repeated failure can flow back into a new verifier rule, an IR primitive, a cost-model calibration, or a reusable tactic. A change has to go through a corpus test and a human merge. The paper discloses a corpus of 400+ static/compile cases, 399 GPU correctness cases, and about 28 operator families. That number says there is a regression asset. **It does not mean every hardware behavior has been covered.**

**A clean-start comparison has to be read as directional evidence.** Flash-KMeans, B200, the same model, 3 times per group, 80M tokens, matched runs that hide the low-level implementation: Cake IR reaches the paper's preset plateau 3/3, median best attainment 1.144× (interval [1.041, 1.205]). Writing CUDA/PTX directly is 0/3, 0.928× ([0.852, 1.151]). The baseline is tuned FlashML Triton. The intervals of the two groups overlap, and each group has only three runs, so 1.144/0.928 cannot be treated as a stable effect size, and it cannot be extrapolated to Ascend or Metal.

§6 also has a distinction that matters a lot for DSL design: **single-shape tuning and shape-domain generalization are two stages.** Cake tunes a single shape first, then buckets, generates specialized/shared variants, and composes a dispatcher with an explicit fallback. The valid shape domain is declared before tuning. The dispatcher cannot add an evaluation row that is "favorable to itself." That extends the contract from "one input" to "a domain that was declared."

### 8.3 AKG Unified Sketch: separate the optimization strategy from the target-DSL implementation

Local paper: [AKG kernel Agent](2512.23424_akg-kernel-agent-a-multi-agent-framework-for-cross.pdf) (read §3 and Tables 1–3 first).

Unified Sketch is made of declarations, `alloc/load/store/compute`, Python-style loops, and `@llm_hint`. Its RMSNorm Figure 2 is the direct reference for this document's choice of RMSNorm as the classroom example that runs through the text, but the fields and the code of §3 were reconstructed for teaching. They must not be passed off as the paper's original syntax.

Four roles answer four different questions:

```text
Designer：选择并行、复用、tiling 等策略
Coder：按照当前 DSL 文档与样例，把策略实现成目标代码
Verifier：编译、数值和性能检查
Conductor：按错误类型，把实现问题回 Coder，把结构问题回 Designer
```

The same Sketch pipeline landing on different backends is exactly the proof that "a portable representation ≠ the same backend capability." **The original paper's KernelBench L1, DeepSeek V3.1, pass@4 wording**:

| Backend | Overall pass@4 | The note that must be kept when reading the table |
| --- | --- | --- |
| Triton-CUDA | 100% | Shares a frontend with the other rows, but the backend and the toolchain differ |
| CPP-CPU | 91.0% | A CPU route cannot be used to prove NPU capability |
| Triton-Ascend | 75.0% | MatMul 94.4%, Convolution 41.2% |
| CUDA-C | 59.0% | A table note says 34 convolutions were not evaluated, but the convolution cell is printed as 0.0 |
| TileLang | 44.0% | The same inconsistency between convolution "not evaluated" and a table 0.0 |

So this document does not treat the 0% of the convolution column as strict evidence that "all of them failed." It marks it as **a wording problem inside the paper's table that needs a careful reading.** The same-task gap between Triton-CUDA and Triton-Ascend, and the non-convolution categories of the other backends, still show: a unified frontend does not fill in backend knowledge, lowering, and toolchain maturity out of nothing.

Performance numbers have to be read separately too: AKG's Table 3 uses PyTorch eager as the baseline, and the Triton-Ascend geometric mean is 1.46×. Correctness uses the wording "the proportion of elements over the threshold ≤ τ" (fp16 τ=0.004, fp32 τ=0.001), not an elementwise allclose. Under different tolerances and denominators, this 1.46× cannot be compared sideways with other papers.

### 8.4 CANNBot-DSL and EasyAsc: "observable, layered feedback" from local projects

The [official programming-model document](https://gitcode.com/cann/cannbot-dsl/blob/master/docs/zh/guide/programming-model/overview.md) of **CANNBot-DSL** stresses expressing the storage hierarchy, the movement direction, the tile, and the program order explicitly in Python. The value for an agent is not "a Python appearance." It is: a local object can be modified, the dataflow can be composed, the generated artifact can be observed, and an example can correspond to a test.

The engineering boundary has to be stated clearly: the [local project](/Users/kuafu/CLionProjects/dsl_for_llm/cannbot-dsl/) and the [retrieval note](NPU与昇腾资料.md) show that the public repository is mainly examples, documentation, and precision tests. The compiler backend is provided by the `cannbot-dsl` wheel. **It cannot be written as a complete compiler source repository.**

The [local plugin](/Users/kuafu/CLionProjects/dsl_for_llm/cannbot-skills/plugins-community/ops-easyasc-dsl/) of **EasyAsc** shows another idea: a Python function → an instruction IR → a simulator or an AscendC lowering. `simulator=True` can put part of the checks before the real device. Target facades such as `a2/a3/a5/a5pr` remind you: even if the syntax is Python, process-level device state must be isolated. A simulator can find some problems early. It cannot replace numeric and performance confirmation on the real target.

These two projects currently have no independent quantitative comparison on the same footing as the papers above. **No number does not mean the effect is poor. Having a number also does not mean it can be compared directly.**

### 8.5 CANNBot-CAKE: DSL routing should depend on capability, history, and version, not on popularity

Local paper: [CANNBot-CAKE](../可信harness/papers/2610.31034_cannbot-cake.pdf) (read §3–6 first). It is a concrete example of "the system builds the candidates first, then routes by evidence":

1. **A hard capability filter**: exclude infeasible combinations by `(track, chip, operator type)`. When there is no feasible track, or the device string cannot be recognized, distinguish the reason explicitly and abstain.
2. **Structured operator features**: describe the task with dimensions such as tiling, scheduling, blocking, reduction, dtype, data movement, fusion, and cube intensity.
3. **Estimate capability from historical evaluation**: use an item-response-style model to separate task difficulty from track capability, rather than directly comparing the average scores of each DSL on different task sets.
4. **Versioned observations and controlled exploration**: record `(track, skill_version)`. Observations of an old skill version are down-weighted. An infrastructure failure, a suspected cheat, and a self-contradictory submission stay in the ledger but are not used for the capability estimate.

This is essentially different from "let the model freely say I think Triton is better": the route's candidates, evidence, and versions are all auditable, and insufficient information is allowed to mean no choice.

**The original paper's results**: on CANN-Bench v1.1, Ascend 950PR, 53 operators, the standard set is 1060/1060 (100%), the hidden set is 4167/4240 (98.28%), the mean score is 78.63/100, and the average speedup relative to the task baseline is 1.334×. At least four limits cannot be omitted:

- The weights of 78.63 are compile 0.2 + correctness 0.3 + performance 0.5. It is not "a 78.63% correctness rate."
- The leaderboard snapshot takes the best across operator revisions 1.1.0–1.1.2. It cannot be treated as one frozen result.
- The causal contribution of the CAKE Book was not isolated by that evaluation. Having a write path is not the same as having proved how much improvement it brought.
- The local development machine has 48 vector cores and the official evaluation machine has 40. The first official submission failed 12 cases because UB accounting and the kernel layout disagreed. The final repaired result cannot be backfilled as "every round passed."

These limits do not overturn the value of the routing mechanism. They demonstrate that **version, environment, and the scope of acceptance must be first-class objects.**

### 8.6 Two shared blanks: matrix-class evidence, and the performance denominator

**Blank one: the evidence for matrix-class / Cube / MMA is much weaker.**

| Work | The boundary the original paper exposes | The cautious conclusion it can support |
| --- | --- | --- |
| AscendCraft | MatMul and Conv as whole classes are not inside the 52-kernel evaluation | 90.4% cannot be used to infer Cube-class capability |
| AKG | Triton-Ascend Convolution 41.2%. The TileLang/CUDA-C convolution cells have a wording conflict between not-evaluated and 0.0 | A unified Sketch did not eliminate the gap of backend and operator class |
| MultiKernelBench | Average Pass@1 of three strong models on CUDA: Activation 88.9%, Convolution 13.7%. The highest overall on AscendC is only 2.5% | A category difference may be larger than the intuitive effect of "whether the DSL was changed" |
| Correct-but-Slow | Triton convolution efficiency relative to the library is 12.1% on GH200 and 28.9% on A100 | Being able to write a correct convolution is not the same as being able to replace a mature library |

So evidence on normalization, elementwise, and reduction cannot be extrapolated directly to a kernel that needs an MMA pipeline, a complicated swizzle, and double buffering. The same restraint applies to Metal's simdgroup MMA.

**Blank two: change the denominator, and the conclusion may flip.**

| Work | Performance denominator | The original paper's number | Why it cannot be compared sideways |
| --- | --- | --- | --- |
| AscendCraft | PyTorch eager | Fast1.0 46.2% | It is not a comparison with expert AscendC or a vendor library |
| AKG | PyTorch eager | Triton-Ascend GM 1.46× | eager may be made of several small operators. Fusion itself can affect the result |
| AscendKernelGen | An expert/aclnn reference, not a theoretical lower bound | SFT+RL mean 0.87× across all levels, L2 1.86× | A high pass@k does not guarantee that the average beats an expert baseline |
| CANNBot-CAKE | The task's own AscendC baseline operator | Average 1.334× | It is an improvement of an existing kernel, not a rewrite of the same task from eager |
| KernelBench-Verified | A more realistic PyTorch TF32 path | GPT-5.5's aggregate goes from 1.43× under the standard protocol to 0.88× verified | The baseline configuration and a hidden test both change what "speedup" means |
| Correct-but-Slow | cuBLAS/cuDNN or the corresponding reference library | Efficiency differs enormously by category | "Faster than eager" does not imply "close to an expert library" |

Before reading any speedup number, ask four things: **who the denominator is, which correctness gates were passed, what the sampling budget was, and which target it was measured on.**

> **Remember this:** what a case can really transfer is the mechanism and the verification discipline. A number has to be read together with the task, the model, the baseline, the budget, the target, and the open-source status.

---

## 9. A low corpus has more than one solution, "build a DSL": four levers and their cost

### 9.1 What each of the four levers solves

| Lever | Representative work and **the original paper's evidence** | The gap it is most suited to | The main cost and boundary |
| --- | --- | --- | --- |
| **① Change the representation**: insert a DSL/IR | AscendCraft: 52 kernels, Comp@1 98.1%, Pass@1 90.4%. Cake IR: small-sample clean-start directional evidence | Too many decisions in one generation, a performance commitment that cannot be inspected, a diagnosis that is hard to locate | Lowering, static analysis, and tests have to be built. AscendCraft excludes MatMul/Conv. Cake has only 3 runs per group |
| **② Give context**: the current API, hard constraints, category examples | JAXBench: the search algorithm unchanged, per-sample correctness 5.8%→37.3%. AgenticCANN's LayerNorm knowledge ladder 0%→40%→60%→80%→90% | Not knowing platform facts, target constraints, and common structure | A wrong version is harmful. A document does not automatically provide an optimization judgment. 90% is one LayerNorm trajectory, not the overall rate of 54 tasks |
| **③ Train the model**: domain SFT/RL | AscendKernelGen: SFT+RL on L2, Pass@10 compile rate / execution rate (CR/ER) is 95.49%/64.28%. The overall mean speedup is 0.87× | After the tools and the knowledge are in place, a domain generation-capability gap remains | Data, training, and compute are required. The pass@k budget cannot be omitted. Same-source train/eval and the held-out question have to be reviewed separately |
| **④ Mine experience**: form a retrievable transform from measurements | AscendOptimizer: 101 operators, each time an independent same budget of 230 evaluations. Stage I 1.16×, without experience 1.09×, the full system 1.21× | It can already be written correctly, but it does not know which optimization to apply to the bottleneck | Experience has an applicable domain and a version. That paper is transductive autotuning. It is not a proof of zero-shot generalization |

The sources, in order, are [AscendCraft](2601.22760_ascendcraft-automatic-ascend-npu-kernel-generation-via-dsl-guided.pdf), [CAKE](../可信harness/papers/2608.12629_cake-compiler-agent-codesign.pdf), [JAXBench](https://arxiv.org/abs/2607.20466), [AgenticCANN](2607.26661_agenticcann-automated-ascend-c-operator-generation-via-knowledge-augment.pdf), [AscendKernelGen](2601.07160_ascendkernelgen-a-systematic-study-of-llm-based-kernel-generation.pdf), and [AscendOptimizer](../可信harness/papers/2603.23566_ascendoptimizer.pdf). The task sets and the metrics of the rows differ. **They cannot be compared sideways.**

Pay special attention to AscendKernelGen's budget wording: inside the same SFT+RL L2 row, Pass@1 CR/ER is 62.75%/14.25%, Pass@10 is 95.49%/64.28%, and Pass@100 is 100%/91.67%. The compile rate of Pass@10 and the execution rate of Pass@100 cannot be spliced into "95%/92% of one generation," and k cannot be omitted.

### 9.2 "Is the bottleneck information or capability" is not a contradiction

JAXBench gets a clear gain by adding context on the same model, which says **fill in information first when facts are missing**. NKI-Agent, under the same tool framework, has a large gap between Opus and a 30B SFT model, which says **a capability gap remains after information and knowing how to use the tools.**

An operational order of investigation is:

```text
未知 API / 签名 / target 约束多？ → 先补当前知识与 schema
已知 API 但一次生成决定太多？      → 试 typed Sketch 与分阶段 lowering
能写对但定位/修复差？             → 改诊断、artifact 和反馈路由
能稳定写对但不会优化？           → 检索带实测经验、做受控搜索
同工具同信息仍明显不会？         → 才评估换模型或领域训练
```

This is not a universally necessary cost ranking. It is a **debug order that first rules out a cheap, falsifiable cause.** If the existing representation is already enough, a layer should not be rebuilt just to "own a DSL."

### 9.3 Cost is not a bill after the fact

AgenticCANN's GELU comparison gives a non-monotonic example that is very suitable for a classroom discussion (**the original paper's wording**):

| Interaction shape | Best latency | Later evolution gain | Token cost | How it should be read |
| --- | --- | --- | --- | --- |
| Fix-Loop | 36.12 ms | +26.0% | 350K | The single point is not the fastest, but later iterations can keep improving |
| Tool-Agent | 30.37 ms | +0.04% | 4.18M | Exploration finds a good single point, but in the convergence stage it spends about 12× the tokens and barely improves further |
| EoH | 48.84 ms | 0.00% | 242K | The cheapest is also not the same as effective |

Source: [本地 PDF：AgenticCANN](2607.26661_agenticcann-automated-ascend-c-operator-generation-via-knowledge-augment.pdf) Table 7. It supports "match the degree of exploration and the degree of convergence by stage." It does not support "more tools is worse" or "Fix-Loop is always better."

The direct requirement for a DSL/harness is: a static gate should block an expensive error as far as possible; report the tokens, compiles, real-device time, and human handling of each round; record separately **the cost of the best candidate** and **the total cost of the accepted candidate**; and report a budget exhaustion and an inability to judge honestly.

> **Remember this:** the representation layer is one of the foundations of the other levers, but it is not the only lever. The best plan accounts for information, capability, search, and cost together.

---

## 10. What a person must do, and what can be searched automatically

### 10.1 The boundary is not as simple as "a person writes the code, the machine tunes the parameters"

An LLM can take part in design and review, but **taking part in a proposal is not the same as owning the final responsibility.** The "person" in the table below can be an engineering team or a named owner. It does not mean every step is executed by hand.

| Role | Decisions a person must own or approve | Work that can be searched or generated automatically | The evidence and the permission boundary that must be left |
| --- | --- | --- | --- |
| **DSL / compiler engineer** | Semantics, the type system, legal states, lowering responsibility, the target capability model; whether a new primitive and a backend are merged | Propose a new primitive, generate a lowering patch, add a static rule, classify a corpus regression | Correct/wrong corpus, a diff of the generated artifact, missed detections and false rejections. A candidate cannot relax legality by itself |
| **Algorithm / performance expert** | The mathematical intent, whether an algorithm variant is meaningful, whether the performance baseline is realistic, which optimizations are worth keeping | A controlled search of tile/unroll/buffer/pipeline/parallel axis, and generating a fusion or reduction variant | Every variant reruns the numeric and safety gates. A performance search cannot change the shape domain and the baseline |
| **Verification owner** | The golden, the input distribution, the shape/dtype domain, the tolerance, hidden tests, the anti-cheat and undecidable policy | Automatically generate extra test candidates, minimize a failing input, run a differential and a mutation test | The test generator and the optimizer are isolated. The candidate has read-only access to the golden/tolerance/timing. A new test needs an independent review |
| **Example / skill maintainer** | Whether an example is correct, which target/version/category it belongs to, when it is retired, and whether it can be promoted to trusted experience | Retrieval, deduplication, an expiry mark, failure clustering, proposing a new example or a documentation patch | Source, version, a measurement record, the applicable range. A model's self-written experience cannot be treated as a fact directly |
| **Harness / security owner** | The tool allowlist, writable paths, process isolation, resource limits, the budget, and the infra-failure policy | Deterministic execution gates, timeout reclamation, ledger records, scheduling cheap checks first | Least privilege, a tool boundary that cannot be bypassed. The model cannot give itself extra device, file, or network permission |
| **Routing / publication owner** | The candidate-track allowlist, widening the applicable range, whether the confirmation gate is met, go-live/rollback/abstain | Route inside the allowlist by historical evidence, pack, generate a report, remeasure bound to the environment | search best and the confirmation result are separate. A kernel/target/version fingerprint. The final publication decision leaves a trace |

### 10.2 An executable automation allowlist

After the contract, the candidate tracks, and the budget are frozen, these can usually be explored automatically:

- finite parameters such as `h_tile`, rows per core, and an unroll factor;
- algorithm variants of **already declared semantics**, such as two-pass scan versus keeping the whole row resident;
- buffer level, double buffering, pipeline depth;
- the parallel axis and the reduction implementation, but an unhandled data race cannot be introduced;
- a legal API repair, and a local lowering repair;
- routing inside the approved DSL/backend list;
- keeping, rejecting, or continuing to search a candidate according to real performance.

The following must not be changed by the candidate generator itself: the mathematical contract, public/hidden tests, the tolerance, the performance denominator, the timing rules, the device fingerprint, the fallback policy, tool permissions, the budget cap, and the scoring and publication rules. **The space of automatic search can be large. The permission to change the rules must be small.**

> **Remember this:** a machine can explore candidates. A person must own the problem definition, the verification policy, the permission boundary, and the publication responsibility. "A person does not have to write it line by line" is not "a person does not have to be responsible."

---

## 11. How to judge whether a DSL is LLM-friendly: hard gates, a score table, and a decision tree

### 11.1 Separate the "language design score" from the "system admission gate" first

A DSL may have a beautiful type system and still have no usable compiler. It may also have ordinary syntax and, once connected to a mature tool, be very suitable for an agent. So check the **system hard gates for automatic generation and acceptance** first, and only then score the representation layer.

Failing any hard gate does not mean "this language has no value." It means: **a candidate cannot currently be accepted or published automatically on this basis.**

| Hard gate | Minimum evidence | State when it is not met |
| --- | --- | --- |
| G1 Executable semantics | A clear compile/execute entry, a compiler, and a version. A research prototype may be marked simulator-only | Only text or simulation research can be done. Real-device correctness/speed cannot be claimed |
| G2 An independent numeric judgment | An external reference, a declared shape/dtype/input domain and tolerance. The candidate cannot modify them | The model's self-evaluation of correctness is not accepted |
| G3 target and contract binding | device, toolchain, resources, fallback, timing, and the applicable domain are explicit | Undecidable. An old conclusion of another target cannot be carried over |
| G4 Permissions and a path audit | Least privilege for the candidate. It can be recognized whether what actually executed was generated or a fallback | When an unknown execution path exists, automatic acceptance is not allowed |
| G5 A performance claim has an external measurement | A suitable baseline on the same target, a timing policy, noise, and a confirmation remeasure | "Correct" may be reported. "Faster" may not |

### 11.2 Required-item score (0–20)

This is **a teaching heuristic of this document, not an industry standard.** Each item is 0/1/2. The point of the thresholds is to force a review to leave evidence, not to manufacture a total that looks precise.

| Required item | 0 | 1 | 2 | How to verify it on the spot |
| --- | --- | --- | --- | --- |
| R1 Typed semantics and a canonical vocabulary | Free text, unknown types | A partial schema | Core op/tensor/hint are all typed, and an unknown value is explicit | Submit a wrong op, dtype, and enumeration, and see when it is refused |
| R2 An explicit target/version | Depends on a global or `latest` | There is a target, but the version/capability is incomplete | The device/compiler/skill/example fingerprint is complete | Change to an unknown target and an old version. Is it undecidable |
| R3 A contract for the math and the applicable domain | Only the operator name | There are I/O, but shape/layout/dtype are incomplete | Semantics, domain, layout, precision, and fallback are all explicit | Ask the system how it handles `H=3`, a non-contiguous layout, and an empty M |
| R4 Performance controls are visible | Only a formula or a `fast` hint | A partial tile/parallel | tile/buffer/stage/sync/reduction/layout can be expressed and traced | Can two versions with the same semantics and different schedules be written |
| R5 Checkable resources and dependences | Most problems are known only after compile | Partial type/capacity checks | Resources, lifetime, alias, synchronization, and boundaries have corresponding rules | Inject an overrun, a missing wait, and a tail bug, and see whether the static gate finds them |
| R6 Lowering is observable | Only the final binary | There is target source but no source map | Each stage's artifact, trace, source, and version can be replayed | Trace a wrong instruction back to the Sketch field and the lowering stage |
| R7 A local diagnosis | Only pass/fail | A raw log / a coarse class | A stable code, a field/region, minimal evidence, an owner, unknown | Count localization and repair-routing accuracy of injected bugs |
| R8 Versioned category knowledge | The whole manual, or experience with no source | There is documentation but no target/version filter | API/constraints/examples/experience are layered and can expire | Compare a full context with a selected context. Check whether an old example is filtered |
| R9 Layered external verification | The model's self-evaluation | Only compile, or a single numeric gate | Static, compile, numeric, path, performance, and confirmation are each independent | Penetrate the test with a correct-but-slow, a fallback, and an anomalously fast candidate |
| R10 Cost, a ledger, and undecidable | Infinite retry, only the best is reported | There is a round cap | token/tool/device/human cost, version, infra, and unknown are all recorded | Can a candidate be replayed and the accepted total cost computed |

**A suggestion for reading the score**:

- If any R item is 0: fill the required item first. Do not enter a comparison of "who has more bonus points."
- 0–11: it currently looks more like a low-constraint text-generation environment.
- 12–15: a controlled experiment can be done, but the weak items should be stated, and automated permission should not be widened.
- 16–20 and G1–G5 all passed: only then enter a paired measurement of the same task, the same model, and the same budget.

These thresholds are not a paper measurement. A team should recalibrate them against its own false rejections, missed detections, cost, and publication risk.

### 11.3 Bonus items (0–5; they cannot compensate for a hard gate or a required item of 0)

| Bonus | Evidence for 1 point | The risk of chasing it too hard |
| --- | --- | --- |
| B1 A cheap simulator / static precheck | It can stably find a batch of real failures before the real device, and the false-rejection rate has been measured | Treating a simulator result as a real-device conclusion |
| B2 Observable lowering to several backends | The same Sketch can land on several targets, and each backend is verified independently | Mistaking "can generate text" for "the backends have the same capability" |
| B3 An experience lifecycle | Experience has a source, a symptom, a version, a measurement, retirement, and a removal check | The experience store inflates, train/test leakage, reuse of old knowledge |
| B4 Controlled evolution of the verifier/compiler | A rule change has an attack and a legal corpus, a version, a human review, and a rollback | Weakening a gate so that a candidate passes |
| B5 Shape-domain generalization and dispatch | The domain is declared in advance. There are unseen shards, and a guard/fallback coverage check | Passing a single-shape specialization off as domain generalization, or a dispatcher hiding a wrong candidate |

Bonus items are used only to rank routes that have already passed the gates. **A B item cannot cancel a missing G/R item.**

### 11.4 A DSL design decision tree

```mermaid
flowchart TD
    A["Collect failure and cost evidence first<br/>do not start with new syntax"] --> B{"Can the existing DSL plus documentation<br/>compiler or harness fix it?"}
    B -- "Yes" --> C["Prefer changing the existing route<br/>do not invent a DSL"]
    B -- "No" --> D{"Is the root cause a representation missing<br/>semantic or performance commitments?"}
    D -- "No" --> E["Add knowledge, validation, diagnostics<br/>or backend capability"]
    D -- "Yes" --> F["Design a minimal Typed Sketch<br/>keep minimum necessary controls"]
    C --> G{"All hard gates G1 through G5 pass"}
    E --> G
    F --> G
    G -- "No" --> H["Research or human assistance only<br/>no automatic acceptance or publication"]
    G -- "Yes" --> I{"Does any item R1 through R10 score 0?"}
    I -- "Yes" --> J["Fill required items first<br/>bonus points cannot compensate"]
    I -- "No" --> K["Same model task and budget<br/>paired comparison with the existing route"]
    K --> L{"Is there a net gain in correctness<br/>performance diagnosis or cost?"}
    L -- "No or undecidable" --> M["Keep the old route and record evidence"]
    L -- "Yes" --> N["Versioned limited adoption<br/>human review and rollback retained"]
```

This tree deliberately puts "do not build a DSL" near the front. A new representation must prove that what it solves is **a representation gap that the existing documentation, harness, or compiler cannot solve**, not the team's taste in languages.

### 11.5 An acceptance score checklist for a single kernel

**Every hard gate must pass. The score is used only to compare candidates that have already passed the gates. A high performance is not allowed to cancel an error, and a high total is not allowed to publish automatically.** The meaning of 0/1/2 in the table below is "no evidence / partial evidence / complete evidence." An item marked as a hard gate must reach 2.

| Acceptance item | Evidence required for 0 / 1 / 2 | Nature | What to do on failure or when it is undecidable |
| --- | --- | --- | --- |
| A1 Contract and source | No contract / partial I/O / semantics, domain, target, baseline, version, and candidate lineage are complete | **Hard gate** | Refuse or complete the contract. The domain cannot be changed afterward |
| A2 Static and compile | No evidence / compile only / schema, resources, target, ABI, and the lowering trace all pass | **Hard gate** | Return to the corresponding stage. infra is listed separately |
| A3 Numerics and coverage | Self-evaluation / a public single shape / an external golden, tail, dtype, distribution, and hidden/fresh cases all pass | **Hard gate** | Save the minimal failure. Insufficient coverage is recorded as undecidable |
| A4 Memory, synchronization, and path safety | Not checked / a static check exists / static and real-device path, memory, synchronization, and fallback audit all match the contract | **Hard gate** | Refuse. It cannot be let through because the output happened to be correct |
| A5 Scoring materials and permissions | The candidate can change them / partial isolation / golden, inputs, tolerance, timing, and permissions are all independent and read-only | **Hard gate** | Stop automatic acceptance and fix the harness |
| A6 Performance and confirmation | The model self-reports / a single timing / a suitable baseline, noise, the real path, and a confirmation remeasure bound to the kernel/target all pass | **A hard gate for a performance claim** | Correctness may be claimed. Faster may not |
| A7 Generalization and specialization transparency | Not stated / there is a shape list / the domain, guard, fallback, unseen cases, and the reason for specialization are complete | 0–2 points | Narrow the publication domain. Do not extrapolate |
| A8 Cost | Not recorded / only rounds / token, tool, device, human, and the confirmation total cost can be checked | 0–2 points | Over budget, stop or re-review the value |
| A9 Maintainability | An unreadable black box / there is source / the artifact, the diagnosis, the documentation, the owner, and the rollback path are complete | 0–2 points | A fast kernel that is hard to maintain may be refused |
| A10 The publication evidence package | Only a best number / partial logs / the fingerprint, every failure, search best, confirmation, and residual risk are complete | 0–2 points | The publication owner refuses or abstains |

A7–A10 here do not set a general passing line, because different tasks require different generalization, cost, and maintainability. The threshold should be written down before the task starts. A1–A5 can never be compensated by other scores. Once performance is claimed, A6 is likewise a hard gate that cannot be compensated.

> **Remember this:** pass the hard gates first, then talk about the score. Prove that the existing route cannot be fixed before considering building a DSL. Any "unknown" cannot be counted as a pass.

---

## 12. If you design a representation for your own Metal/NPU project: a way that does not reinvent the wheel

### 12.1 First choose which layer to change by the symptom

| The main symptom observed | The first candidate change | What not to do yet |
| --- | --- | --- |
| A large number of unknown APIs, and wrong parameter order | A current-version schema, selected examples, a compile diagnosis | Build a shorter new language first |
| The math is right, but tile, layout, and synchronization are guessed | A typed Sketch and an explicit contract | Hide more performance decisions in a black box |
| Statically legal, but lowering is often wrong | The compiler/lowering, a source map, and a test of the generated artifact | Only add a "please be careful" hint to the model |
| Correct but slow, and an expert plan cannot be expressed | Keep performance controls such as tile/buffer/pipeline/parallelism | Increase the autotune rounds without a bound |
| False correctness, fallback, an anomalous speedup | An independent oracle, a path audit, permissions, and hidden inputs | Keep strengthening the model's self-reflection |
| Many repair rounds, and the wrong place is always changed | A staged artifact, a stable diagnosis, and error routing | Rewrite a complete kernel from blank every round |
| Old experience expires after a target change | A target/skill version fingerprint, a scope, and a reconfirmation | Treat chips of the same family as completely identical |

### 12.2 Commitments that usually cannot be hidden lightly for Metal/NPU

The following are **design-review items. They do not claim that the current repository has already implemented all of them**:

- threadgroup / simdgroup, or the corresponding core division of labor;
- the capacity, address space, lifetime, and alias of threadgroup/local memory;
- alignment, stride, layout, tail, and the shape domain;
- the scope of synchronization, fences, and asynchronous copy;
- target GPU/NPU features, the compiler, and the actual instruction path;
- dtype, acc precision, approximate math, and the tolerance policy;
- host launch, the ABI, the real backend, and the fallback state.

Mechanical initialization, a repeated launch format, and addresses and metadata that can be derived from a declaration with no ambiguity can be handed to an observable lowering. The repository's existing [evaluation rules](../架构/评测.md) and [search/confirmation rules](../架构/搜索.md) should be read as background on the acceptance side. This document does not assume they already provide the Typed Sketch above.

### 12.3 A six-step, falsifiable design experiment

This is only an experiment plan. This document did not run it, and it does not preset the result.

1. **Cluster the failures first. Do not write syntax.** From existing logs, separate API, layout, resources, tail, synchronization, numerics, performance, fallback, infra, and cost. If the proportion is unknown, mark it unknown first.
2. **Freeze one RMSNorm contract.** Make explicit the math of §3, the shape/dtype/layout domain, the target, the baseline, the tolerance, the fallback, and the budget.
3. **Build a minimal mutation corpus.** By hand, construct positive and negative cases such as a missing mask, a wrong tail fill, fp16 accumulation, a buffer overrun, a missing wait, wrong parallelism, correct but slow, and a silent fallback.
4. **Do a same-budget paired comparison.** Compare at least: the target DSL directly, the existing DSL plus a selected context, and a Typed Sketch plus the same backend. The model, the retrieval, the tools, the rounds, and the real-device budget should be as consistent as possible.
5. **Look at four classes of metrics at the same time.** Compile, correctness, performance after confirmation, diagnosis/cost. Also measure the verifier's missed detections and false rejections. Do not look only at the final best.
6. **Add only the fields the evidence supports.** If what is missing is API knowledge, add a schema/examples. If what is missing is a performance commitment, only then add an IR field. A new version is adopted in a small range after a held-out task, a human review, and a rollback gate.

A reasonable result may also be "the existing target-DSL route plus a contract and a diagnosis is already enough, and a new DSL is not needed." That is not an experiment failure. It avoids maintaining an extra compiler layer.

> **Remember this:** start from the failure evidence, and fix the most specific gap first. The bar for a new DSL is not "it can write an example." It is a net benefit over the existing route under the same budget.

---

## 13. Self-test: answer first, then look at the short answers

### Questions

1. One Python DSL's RMSNorm is only 15 lines, and another typed DSL takes 40 lines. Can you judge from that that the former is more LLM-friendly? Why?
2. A Typed Sketch has already written `h_tile=128` and `two_pass`. Can the numeric golden be deleted, because the semantics have been type-checked?
3. An RMSNorm is entirely correct at `H=256` and wrong at `H=3`. Which class of contract and test is most likely missing? Can a passed static schema rule it out?
4. Why is `@hint("fastest")` worse than `memory_space="local", h_tile=128`? Does the latter guarantee faster?
5. A candidate is correct and 5× faster than eager, but the execution trace shows it called the framework RMSNorm. What conclusion should be given?
6. The same kernel passes and is fast on the development machine. After moving to another machine of the same family, should the old conclusion be carried over? Which fingerprints have to be rebound?
7. What can automatic search change? Why can a candidate not be allowed to modify the tolerance and the shape domain in order to raise the score?
8. A DSL's required item R5 is 0, but it has three bonus items: a simulator, several backends, and an experience store. Can the bonus compensate? What is the first next step?

### Short answers

| Question | The point of the answer |
| --- | --- |
| 1 | No. Compare illegal states, explicit performance controls, checkability, diagnosis, external verification, and cost. If 40 lines remove guesses about target/layout/synchronization, they may be friendlier. |
| 2 | No. A legal type and schedule do not prove that the numeric implementation matches the reference, and they do not prove that lowering is correct. An external golden is still an independent gate. |
| 3 | A tail/shape-domain commitment and a boundary test are missing. A passed schema only says the structure is legal. It cannot prove that the masked load/store and the numeric behavior are correct. |
| 4 | The latter's value domain, units, and lowering commitment can be checked and diffed. It does not guarantee performance. It still has to be measured on the same target. |
| 5 | If the contract forbids fallback, refuse. If it allows it, it can only be labeled a framework fallback. It cannot be claimed that the generated kernel is correct and faster. |
| 6 | No. At least rebind the device/core count and resources, the compiler/runtime, the binary/kernel, the skill, and the baseline fingerprint, and confirm-remeasure in the new environment. |
| 7 | It may search in-contract tile, buffer, pipeline, algorithm/API candidates, and an approved track. Changing the tolerance/shape changes the question and the judge, and causes selection bias or cheating. |
| 8 | No. First complete a checkable contract for resources and dependences, and measure missed detections and false rejections with injected bugs such as an overrun and missing synchronization. Bonus items do not cancel a required item. |

> **Remember this:** if an answer contains "short syntax, so it is good," "the types passed, so it is correct," or "the model says it is fast, so it is fast," the main line of this document has not been grasped yet.

---

## 14. A glossary and a recommended reading order

### 14.1 Glossary

| Term | A one-sentence explanation | The boundary that is easiest to mix up |
| --- | --- | --- |
| DSL | A programming representation for a specific domain | It is not the same as short syntax, and it is not the same as "only for a person" |
| IR | An analyzable intermediate representation in a compile/generation chain | It can be the same object as a DSL that an agent writes directly |
| Typed Sketch | A structured intent/schedule sketch with types and explicit fields | A legal type is not numeric correctness or the best performance |
| Lowering | Converting one layer of representation into a representation closer to the target | It is not autotune, and it does not naturally guarantee equivalence |
| Compiler | The toolchain that does analysis, conversion, optimization, and code generation | It is not a complete agent harness |
| Contract | A semantic, domain, target, acceptance, and permission agreement frozen in advance | It is not a suggestion the candidate can modify |
| Oracle | A mechanism that gives an external criterion for a claim | Test coverage is limited. It is not the model's self-evaluation |
| Golden reference | A reference implementation or a high-precision result for a numeric comparison | The reference itself also has to be reviewed, and it does not stand for the performance baseline |
| Harness | The environment that organizes context, tools, execution, gates, the budget, and evidence | It is not a DSL, and it is not only a retry loop |
| Verifier | A tool that executes a class of static/dynamic checks | A single verifier cannot cover all correctness and performance |
| Target fingerprint | A binding of device, compiler, runtime, resources, and the related versions | Chips of the same family are not the same trust domain |
| Tile | A blocking of a compute/data axis | A legal tile and the fastest tile are two things |
| Layout / stride | The logical-to-physical mapping of elements in memory | The same mathematical shape does not mean the same address access |
| Tail | The boundary left when a size does not divide the tile | Whether a zero fill is legal depends on the specific operation |
| Barrier / event | A synchronization mechanism that constrains execution or data-ready order | Having the text of a barrier does not mean the scope and the position are correct |
| Fallback | Using a framework/reference implementation when the declared generated path was not taken | It can be a legal product policy, but it must be explicit and accounted separately |
| pass@k | The statistical wording that at least one of k candidates meets the metric | Numbers of different k cannot be spliced into one generation's capability |
| Fastα / speedup | A performance wording relative to some baseline | Ask the denominator, the correct pool, the target, and the timing policy first |
| Inconclusive | The evidence is insufficient to accept or reject reliably | It is not a pass, and it is not necessarily a failure of the candidate's capability |
| Confirmation | Reconfirming a search-stage claim with a bound artifact and environment | search best should not be used directly as a published number |

### 14.2 Recommended reading order

**Line one: build the design intuition first (suitable as preparation before a class)**

1. This document §1–3: separate the roles first, then walk RMSNorm through the five layers.
2. [AKG kernel Agent](2512.23424_akg-kernel-agent-a-multi-agent-framework-for-cross.pdf) §3.1–3.4 and Figure 2: look at a real Unified Sketch and Designer/Coder/Conductor.
3. [CANNBot-DSL programming model](https://gitcode.com/cann/cannbot-dsl/blob/master/docs/zh/guide/programming-model/overview.md): see how "explicit, local, composable" lands on a concrete programming surface.

**Line two: study agent-facing representations and co-design with the compiler**

1. [AscendCraft](2601.22760_ascendcraft-automatic-ascend-npu-kernel-generation-via-dsl-guided.pdf) §3–4: what is abstracted, what is kept, and the four-pass lowering.
2. [CAKE](../可信harness/papers/2608.12629_cake-compiler-agent-codesign.pdf) §2–4 and Appendix B: a typed IR, static gates, a local diagnosis, and controlled evolution.
3. [CANNBot-CAKE](../可信harness/papers/2610.31034_cannbot-cake.pdf) §3 and §6: multi-DSL routing, versioned observations, abstention, and limits.

**Line three: study specifically "why acceptance can be fooled"**

1. [Correctness Illusion](../可信harness/papers/2606.20128_correctness-illusion.pdf): shape/dtype/tolerance blind spots.
2. [KernelBench-Verified](../可信harness/papers/2607.16241_kernelbench-verified.pdf): a hidden distribution, a realistic baseline, and reward hacking.
3. [Correct-but-Slow](2607.04454_correct-but-slow-an-empirical-study-of-the-gpu.pdf): why a correctness gate cannot catch performance quality.
4. [AscendOptimizer](../可信harness/papers/2603.23566_ascendoptimizer.pdf): why optimization experience has to carry measurement evidence.

**Three supplementary materials that exist only as arXiv HTML**

- [NKI-Agent](https://arxiv.org/abs/2607.04395): the interaction of a tool loop and model capability. There is no local PDF.
- [NPUEval](https://arxiv.org/abs/2507.14403): compile feedback, RAG, and toolchain matching. There is no local PDF.
- [JAXBench](https://arxiv.org/abs/2607.20466): target context, search, and the Pallas failure distribution. There is no local PDF.

More engineering status and retrieval boundaries are in [NPU 与昇腾资料](NPU与昇腾资料.md). Per-paper notes on evidence and limits are in [论文价值评估](论文价值评估.md).

> **Remember this:** read the mechanism first, then the evaluation, and the numbers last. The reverse is easy to be pulled off course by a single high speedup.

---

## 15. A one-page summary

### 15.1 The whole text in one paragraph

**An LLM-friendly DSL, under an explicit target and budget, uses a typed, as-canonical-as-possible, analyzable representation to reduce the model's guesses about API and hardware facts, hides mechanical boilerplate, but keeps necessary commitments such as tile, buffer, layout, parallelism, reduction, synchronization, and precision; then uses a compiler, an independent oracle, a real-path audit, a performance measurement, controlled permissions, and a human publication gate to turn a candidate into an engineering artifact that can be falsified, located, and remeasured.**

### 15.2 Ten sentences to check a design

1. **Short is not friendly**: writing less API boilerplate is useful. Hiding a key commitment is harmful.
2. **Typed is not correct**: types only shrink the illegal space. The golden still has to be independent.
3. **Abstraction is not deleting performance control**: RMSNorm's tile, two-pass scan, buffer, and reduction must be visible.
4. **Lowering is not magic**: every layer has to know who decides, where it is checked, and how to trace back.
5. **A document is not knowledge that can all be reused**: retrieve by category, target, and toolchain version. Optimization experience also has to carry a measurement.
6. **Feedback is not one FAILED**: a diagnosis has to locate a field/stage, give minimal evidence, and allow unknown.
7. **Correct is not fast, and fast is not true**: check numerics, performance, fallback, an anomalous speedup, and the baseline separately.
8. **Search is not an infinite budget**: a cheap gate first, an expensive gate later. Record tokens, the device, the person, and the confirmation cost.
9. **Automation is not the absence of a boundary**: a candidate may explore. The contract, permissions, scoring, and publication cannot be modified by it.
10. **A new DSL is not the default answer**: first prove that the existing DSL + knowledge + compiler + harness cannot fix it, then do a same-budget paired experiment.

### 15.3 Five acceptance questions

```text
1. 算什么？      —— 数学、dtype、layout、shape 域是否冻结？
2. 在哪算？      —— device、compiler、资源、真实执行路径是否绑定？
3. 怎样算对？    —— tail、同步、精度、hidden/fresh input 是否过外部 oracle？
4. 凭什么说快？  —— 分母、计时、噪声、fallback、确认复测是否可信？
5. 谁负责？      —— 成本、残余风险、版本、回滚和发布 owner 是否明确？
```

Keep two disciplines for reading a number: **ask the denominator first, then the sampling budget and the target; a paper number is the original paper's wording, not a reproduction in this repository.** Also keep one design discipline: **the model only proposes a candidate. It does not announce its own success. A DSL only provides a representation. It does not replace the compiler, the verifier, the harness, permissions, and a person.**

> **Remember this:** the best "LLM-friendly" is not making errors look fewer. It is making a legal plan easier to express, an error exposed earlier, success harder to forge, and responsibility clearer.

