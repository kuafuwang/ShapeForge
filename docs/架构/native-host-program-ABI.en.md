[English](native-host-program-ABI.en.md) | [简体中文](native-host-program-ABI.md)

# ShapeForge Native Host Program ABI (independent design)

Status: **the native64 ABI is connected to the production build/execution path. CPU/protocol and real Metal correctness/timing have both been accepted.
V5's L2 continuous-batching and V6's six-tier Metal acceptance are done. P2-F has been re-recorded. The microsecond table in this note is still a small fixture. It is not a speedup publication**.

Verified: an independent header generator, the assembled digest of real compiled bytes, native digest replay, a valid span,
post-call checks of guard/read-only/metadata/shape/target/pointer, a typed large-input read, fresh replay,
the final dylib symbol boundary, segfault/timeout recovery of the bounded worker, and native parity of the NPU simulation.
`MetalHostProgram` already uses `native_sha256 + execution_backend=native-c99`. HostRunEvidence is
`tcenv.hostprogram.run.2`. The old Wasm runtime/toolchain/probe and the `wasmtime` dependency have been deleted.

The candidate-owned representative varlen example implements a cost model, range partition, an LPT whole-chain assignment, stable worker grouping,
bounded pieces, a partial tail, per-piece state handoff, and an empty-sequence `final_state`, and it compares balanced/cost-lpt.
These algorithms still belong only to the candidate. They do not enter the harness scheduler.

Real Metal has passed native Host Program **10/10**, V1 **11/11**, and V2 Dyn-0 **19/19**, **40/40** in total.
CPU/protocol/negative cases are **128 passed**. The Host wall median of three independent uninstrumented full evaluations is
**7.583 µs**. native Host is **4.584 µs**. The candidate median is **238.994 µs**. Device is
**64.374 µs**. The instrumented median of the C planner body is about **0.167 µs**. The full data flow, the original three measurements, and
the Wasm/first native comparison are in `docs/架构/native-host-program-数据流耗时报告.md`. That result covers only the current
small fixture. It is not a speedup publication. The correctness gate of the V6 six tiers is `tests/backends/metal/test_varlen_v6_chunked_gpu.py`. The multiple boundary is in `AGENTS.md`. P2-F's F.md left the working tree with the P2 package. The restore command is `git checkout 8b648df70cda1d46e725fc0c19f03f31103e2880 -- tests/support/golden/shared/shape-portfolio-阶段验收/P2`.

> The pass counts and microseconds in this page are snapshots of that acceptance run, not a live test report or a general performance promise. For current task-pack closure and prompt identity, see [live_anchors.json](../../tests/support/live_anchors.json).

Reading path: start with the terminology and “Architecture and the trust boundary” for the main picture. To write or review a Host Program, continue with the deliverables, ABI, calls, and evidence fields in §1–§8. To check only the completed scope and remaining work, go directly to §10; the acceptance counts and timings above are not required reading first.

## Terminology

| Term | One-sentence meaning |
| --- | --- |
| ABI (application binary interface) | The structs, fields, symbols, and call rules that both sides of the C boundary must follow; it is not the candidate algorithm |
| Host Program | The candidate's `host/tiling.c`, which derives scheduling and valid workspace contents from this call's inputs |
| native64 | Native 64-bit code compiled and executed on the worker's host; neither Wasm nor a statement about NPU bit width |
| Bounded worker | A separate worker process with time, resource, and permission limits; candidate native code can be loaded and executed only here |
| Guard band | Reserved memory around a buffer, filled with known sentinel bytes to expose out-of-bounds writes |
| Valid span | The `offset + count` element range actually published by the candidate. Only this range is committed; it is not the whole workspace capacity |
| Resolved scalar | A scalar determined by this call's real inputs or shape. The actual value is read back through the ABI and entered into evidence |

## Architecture and the trust boundary

The control process receives only structured results: digests, spans, errors, and timings. Compilation, loading, and execution of the candidate `.dylib` all happen inside the bounded v2 worker. The control process does not `dlopen`, and it does not receive a native pointer. The `.dylib` does not enter `ArtifactBundle.entries`.

The C compiler owns the layout of five structs: `SfHostInputs`, `SfHostShapes`, `SfHostTarget`, `SfHostWorkspaces`, `SfHostResolved`. Python does not compute `offsetof`, and it does not pass a pointer into `sf_native_invoke()`. That function has no parameters. The five structs are passed internally by C to the candidate's `host_tiling()`.

After a return of 0, the worker checks the pointers, capacity, `elem_nbytes`, shape, target, resolved scalar, input metadata, guard, and read-only inputs again. Only when all of them pass is the valid span copied into the real Metal workspace and a CommandBuffer encoded. Any nonzero return, trap, out-of-range span, broken guard, rewritten read-only input, or worker timeout discards every span and resolved scalar. The real buffer is not partially written.

```mermaid
flowchart TB
  ctrl["Control process<br/>structured JSON only<br/>no dlopen and no native pointers"]
  worker["bounded v2 worker"]
  clang["System Clang<br/>host_contract.h + host/tiling.c<br/>compiled to a worker-local .dylib"]
  invoke["sf_native_invoke<br/>C passes inputs, shapes, target, workspaces, resolved internally"]
  layout["The C compiler owns struct layout<br/>Python uses only generated accessors"]
  gate{"Return 0, and guard, spans, read-only inputs,<br/>pointers, and shapes are unchanged and valid?"}
  drop["Discard every span and resolved scalar<br/>real Metal buffers keep their original bytes"]
  metal["Copy valid spans<br/>encode the Metal CommandBuffer"]

  ctrl -->|"Digests, errors, timing"| worker
  worker --> clang --> invoke --> layout --> gate
  gate -->|"No"| drop
  gate -->|"Yes"| metal
```

The field-level contract is in sections 3–7. The time split of one call is in `docs/架构/native-host-program-数据流耗时报告.md`.

## Three workspace states

Each workspace has exactly one initialization policy on the Host Program path. A valid span is submitted as element `offset + count`. An unwritten tail is not cleared as a whole block up to the maximum capacity.

| State | Who writes the initial bytes | Device side | What it catches |
| --- | --- | --- | --- |
| `host` | The CPU writes the valid span. The unwritten policy in the evidence is recorded as `host` | This block is not filled again | The candidate's own plan, work list, and flags |
| `device_zero` | The Host does not write this block. The evidence records `declared-zero`, corresponding to a block whose geometry declared `zero` | The clear and the device stage are encoded into the same CommandBuffer | A zero initial state the device needs, with the clear kept inside the timing window |
| `none` / poison | Not cleared. The evidence records `poison-sentinel` | The poison bytes stay where they are | The kernel read this block before writing it. A poison trial exposes that |

`host` and `device_zero` cannot land on the same block. For `host/tiling.c`, this block is either initialized by the Host Program, or handed to the device fill by the geometry's `zero` declaration. The two ownerships are mutually exclusive. This combination is refused when the Host Program is called: at the start of the call the timing path intersects the workspaces referenced by the candidate source with the blocks declared `zero`. A nonempty intersection is `host_program_invalid`. Every path checks again from the actual span after the call returns. Both checks sit after allocation and before any span is copied into the real buffer. The envelope cannot refuse this combination at build time. Only the check at call time can stop the later writer from covering the earlier writer. An existing `host/tiling.json` linear plan still follows the original order of “fill first, then the host writes,” and it is not under this mutual-exclusion constraint. The same candidate also cannot deliver both host files.

```text
One workspace, exactly one choice on the Host Program path

host
  CPU   [ written span | tail not cleared as a whole block up to capacity ]
  GPU   does not fill this block

device_zero
  CPU   this block's span is empty
  GPU   the clear and later kernels share one CommandBuffer

none / poison
  CPU   no clearing
  GPU   poison bytes remain; a trial that depends on uninitialized content fails

Host writes + geometry declares the same block zero
  Refused at the Host Program call (a pre-call check + a post-call span recheck)
  A real device never sees “write the plan, then overwrite it with a device clear”
```

### Minimal and representative verification evidence

- `tcenv/hostprogram/native_contract.py`: independent native64 header generation and a minimal compile entry. It does not import the production contract
  module `contract.py` (the old `_layout()` Python offset model no longer exists);
- `tests/shared/test_native_host_abi.py`: the C ABI, span, guard, failure, and replay;
- `tests/shared/test_native_host_device.py`: a minimal Host span → Device consumer;
- `tests/support/golden/shared/nativehost/varlen_host_device.c`: a **test candidate**, not a harness
  planner. A general range-cut/LPT and state recursion. It contains no CUDA/CANN mechanism;
- `tests/shared/test_native_host_varlen.py`: two candidate strategies × eight distributions, compared value by value against an independent Python reference,
  plus a negative check of a missing handoff and an illegal split.

The candidate's fixed-point cost-model result for the skewed case `[1,1,1,1,10]`: balanced worker loads are
`[3940,486,486,486]`, cost-lpt is `[3454,972,486,486]`, and the model makespan falls from 3940 to 3454.
The output/final_state of the two strategies match completely. **This is only a scheduling cost-model check. It is not a Metal wall-clock performance conclusion.**

The final CPU safety regression (excluding three explicitly deferred P2 test files) is **4412 passed / 13 skipped**.
The only failure is the existing `test_remote_job_worker_bridge` 2-second wall-clock threshold under parallel high load (measured 2.87s).
The serial reproduction passed at 0.94s. It is not a native-path regression. The previously found undeclared `pyyaml` dependency and the parallel
segfault test deadline have been fixed. The related parallel recheck is `105 passed / 1 skipped`. The 4412 above is the regression count of that time. P2-F and the V6 six tiers were completed later. This 40/40 and cv=0.021 are still only a small fixture. They are not a speedup publication.

This ABI is used for the Host Program of the Metal production path. It replaces the earlier Python ↔ Wasm execution method.
It is not a copy of the KDA or CAKE2 ABI, and it is not a 64-bit patch of the old Wasm ABI.

**Overall principle: learn the general engineering ideas and algorithm mechanisms of KDA/CAKE2. Do not learn the
platforms, chips, and dedicated toolchains they bind to CUDA, Ascend, and CANN.**

What to learn:

- Host+Device delivered together;
- schedule from the real input, not only a guess from the static shape;
- a work list, a cost model, load balance, a partial tail, and state handoff;
- compile Host Tiling to native code, and avoid an interpreter boundary;
- checkable artifacts, an independent reference, real measurement, and evidence-driven optimization.

What not to learn:

- CUDA's CTA/SM model, raw pointer, tensor map, bit packing, and acquire/release spin;
- Ascend's AIC/AIV, TilingData, TilingKey, AscendC, CANN package, and dedicated APIs;
- any practice that treats KDA's fixed `D=128`, chunk=64, CUDA graph, or CAKE2's shape case as a general contract.

## 1. Goal and boundary

The Host Program is part of the candidate deliverable. It schedules from **this call's real input**, generates the work list, writes a valid
workspace span, and provides resolved scalars. It runs inside a **bounded worker**, is compiled by the local Clang into a
worker-local `.dylib`, and is called through a thin C ABI.

Design goals:

- remove the Store/Linker/instantiation and repeated-copy cost of Python ↔ Wasm;
- keep the candidate's algorithm freedom. Do not build KDA's LPT/range-cut or CAKE2's TilingKey into the harness;
- keep ShapeForge's OpSpec, workspace, correctness, timing, and evidence identity;
- native code never executes in the control-machine process.

## 2. Deliverables and identity

| Deliverable | Owner | Constraint |
| --- | --- | --- |
| `host/tiling.c` | Candidate | Restricted C99, containing the candidate's own planner |
| `host_contract.h` | Generated by the harness | Derived from the OpSpec/ABI. Strongly typed fields, capacities, and accessors |
| `host/execution_geometry.json` | Candidate | Still the only static geometry declaration |
| `host.dylib` | Worker build | Worker-local only. Compile once and reuse |
| `HostRunEvidence` | Harness | Records the actual input, the valid span, resolved scalars, time, and errors |

Identity fields:

```text
program_sha256          = sha256(host/tiling.c)
assembled_host_sha256   = sha256(实际完整 C 编译单元：生成 ABI/支持代码 + host/tiling.c)
native_sha256           = sha256(host.dylib bytes)
compiler_version        = clang --version 首行
execution_backend       = native-c99
worker_identity         = bounded-v2-worker
```

`native_sha256` enters `NativeExecutable.descriptor["host_program"]`, and therefore affects `native_digest`.
The `.dylib` does not enter `ArtifactBundle.entries`, and it is not stuffed into `BuildOutcome.payloads`.
The control machine receives only digests and structured results. It does not receive a native pointer.

Inside the same worker process, an already loaded module is reused by the native/assembled/program digest, `memory_bytes`, and `used_workspaces`.
A different worker must recompile, and it must reproduce `native_sha256` and `assembled_host_sha256` byte for byte,
or `HostProgramError` refuses execution.

## 3. C ABI: the compiler defines the layout. Python does not guess offsets

The candidate calls only one entry:

```c
int32_t host_tiling(const SfHostInputs *inputs,
                    const SfHostShapes *shapes,
                    const SfHostTarget *target,
                    SfHostWorkspaces *workspaces,
                    SfHostResolved *resolved);
```

`SfHostInputs`, `SfHostShapes`, `SfHostTarget`, `SfHostWorkspaces`, and `SfHostResolved` are all defined by
`host_contract.h`. Field names, dtype, numel, capacity, and the access method come from the OpSpec and the candidate geometry.

**Python does not compute `offsetof`, does not read a raw struct, and does not modify a candidate pointer.** Every address and span is obtained through an accessor
provided by the generated header:

```c
int32_t  sf_native_invoke(void);  // C 内部传递五个强类型子结构体；Python 不传指针
uintptr_t sf_native_input_cu_seqlens_address(void);
uintptr_t sf_native_workspace_work_items_address(void);
uint32_t  sf_native_workspace_work_items_offset(void);
uint32_t  sf_native_workspace_work_items_count(void);
uint32_t  sf_native_shape_total_tokens(void);
```

These accessors are generated by the harness from the contract. The candidate may use the strongly typed fields directly:

```c
const int32_t *cu = inputs->cu_seqlens;
workspaces->work_items_count = n_items;    // 字段在 C 结构体里是展平的，没有 work_items.count
workspaces->work_items_offset = 0;
```

An undeclared name is an error at Clang compile time. There is no need to guess a name or an array index at runtime.

## 4. Memory model: ABI metadata and Workspace Storage are separate

The Native ABI has two independent kinds of memory. They cannot be mixed:

### 4.1 ABI metadata

It contains:

- `SfHostShapes`: compile-time symbols/attrs;
- `SfHostTarget`: the integer parameters the target profile publishes;
- `SfHostResolved`: the real resolved scalars of this call. `total_tokens`/`num_seqs` of a fixed shape and of an L1 instance
  are already static shape fields, so their `SfHostResolved` is still the historical
  `{ uint32_t reserved; }` (the generated header is byte-for-byte unchanged, and the existing assembled digest and descriptor length stay
  valid). Only an L2 capacity instance has real fields `total_tokens`/`num_seqs`: the capacity shape stays in
  `SfHostShapes`, and the resolved shape changes with each call;
- the real pointers, capacity, offset/count, and elem_nbytes of inputs/workspaces.

They are provided by the generated field accessors: `sf_native_input_<name>_abi_address()` of a mapped input and
`sf_native_workspace_<name>_abi_address()` return the address recorded in the ABI. `sf_native_shape_<name>()`,
`sf_native_target_<name>()`, and `sf_native_workspace_<name>_{capacity,offset,count,elem_nbytes}()`
return field values. `sf_native_abi_address()` belongs only to the minimal probe contract `tcenv/hostprogram/native_contract.py`.
The production ABI does not have this whole-block entry. The worker may write metadata only inside the range the ABI declares.

### 4.2 Workspace Storage

It contains the contents of mapped inputs and workspaces. Each block is an independent C region, with:

- a strongly typed `data[]`;
- a 32-byte guard sentinel before and after;
- an independent real address, provided by `sf_native_input_<name>_address()` or
  `sf_native_workspace_<name>_address()`.

Python does not compute the structural offset of a region. A span's `offset/count` is in elements, returned by a generated accessor.

On the Metal path a mapped input can be bound directly to a shared-buffer address (`sf_native_bind_mapped_inputs`). This
region holds the real input only on the CPU/NPU path. A workspace is always written into the region by the candidate, and copied to the real
Metal buffer at submit time. On the timing path, C's `sf_native_commit_spans` checks every span first and then copies once. On the audit
path, Python collects the spans and then writes them.

An input and a workspace cannot overlap. The pointer of an unallocated workspace is `NULL`. If the candidate returns a nonempty span, the whole call fails.
`0xFFFFFFFF` must not be treated as a legal address or as a legal “uninitialized value.”

## 5. Input ABI: small inputs are mapped directly. Large inputs are read on demand

| Input type | How it is delivered | Constraint |
| --- | --- | --- |
| A small tensor (such as `cu_seqlens`, `scale`) | Mapped as a strongly typed pointer in the worker address space: Metal binds a shared-buffer address, CPU/NPU copies into the native region. A single tensor ≤ 64 KiB and all mapped inputs together ≤ 1 MiB | Read-only. Each call binds the real input of this case |
| A large tensor (such as q/k/v/g) | Only `id/numel/elem_nbytes` metadata is provided (`SfTensorMeta`. The semantic dtype is determined by `elem_nbytes` and the task declaration) | No pointer is provided. A default full copy is forbidden |
| A large-input read | `sf_input_read_<dtype>(id, elem_off, (uintptr_t)dst, count)` | A typed callback. id/dtype/range are checked. The actual read interval is recorded |

Only a read-only input (`access=read`) may enter the Host Program. A `read_write` input is exclusive to the device. The Host
cannot read or write it.

A mapped input points at this case's real storage on every call (Metal is an address bind, CPU/NPU is a copy). Its value cannot be cached by build.
Structural metadata such as shape/target/pointer may be reused, but a computed result of a fresh input cannot be reused.

## 6. Workspace and the valid span

Each workspace has only one contiguous valid span. Each workspace in `SfHostWorkspaces` is flattened into five fields. There is no
nested struct (the example below is `work_items`):

```c
uint32_t *work_items;            // 指向 worker 内的 region；提交时复制到真实 Metal buffer
uint32_t  work_items_capacity;   // 元素上限
uint32_t  work_items_offset;     // 候选填写的起始元素
uint32_t  work_items_count;      // 候选填写的有效元素数
uint32_t  work_items_elem_nbytes;
```

Rules:

- `offset + count <= capacity`;
- `count == 0` is legal. It means this call does not write;
- a per-core layout must be packed into this one span. The ABI does not introduce a multi-segment write;
- only the valid span is copied to the real Metal workspace;
- an unwritten tail uses poison/sentinel. The device must stop by count/resolved shape;
- do not write or clear the whole max capacity.

Each workspace also generates the compile-time macros `SF_WS_<NAME>_CAPACITY_ELEMS`/`SF_WS_<NAME>_ELEM_NBYTES` and
`SF_HOST_USE_<NAME>`. The candidate can judge allocation and capacity directly in the planner.

The three Host initialization states:

- `host`: the CPU clears/writes the span. The device does not fill again;
- `device_zero`: the host does not write. The fill and the device stages are in the same CommandBuffer;
- `none/poison`: not cleared. A poison trial catches an uninitialized dependence.

A conflict of a Host write and `device_zero` on the same block is refused when the Host Program is called: the timing path checks the candidate-source reference set first, and every path checks the actual nonempty span again after the return.

## 7. Call and atomic commit

The diagram separates “call the candidate” from “allow real buffers to change.” The key order is **execute and validate everything first, then copy any valid span**. No failure path leaves a partial commit.

```mermaid
sequenceDiagram
  participant Ctrl as Control process
  participant Worker as bounded v2 worker
  participant Native as native shim / .dylib
  participant Candidate as candidate host_tiling
  participant Metal as Metal workspace / CommandBuffer
  Ctrl->>Worker: Evaluation request, frozen ABI, and identity
  Worker->>Worker: Compile or reuse .dylib, then restore contract, target, and resolved scalars
  Worker->>Worker: Bind this call's inputs and capture contract and input snapshots
  Worker->>Native: sf_native_invoke()
  Native->>Candidate: Pass five strongly typed structs
  Candidate-->>Native: Return 0 or nonzero
  Native-->>Worker: Return status
  alt Nonzero, native trap, or worker timeout
    Worker-->>Ctrl: Typed error, discarding all spans and resolved scalars
  else Return 0
    Worker->>Worker: Recheck pointers, capacity, shapes, guards, read-only inputs, and all spans
    alt Every check passes
      Worker->>Metal: Copy valid spans
      Worker->>Metal: Encode CommandBuffer
      Worker-->>Ctrl: Structured summary and HostRunEvidence
    else Any check fails
      Worker-->>Ctrl: Typed error, with real buffers keeping their original bytes
    end
  end
```

The order of each call:

1. the worker restores the ABI, writes this call's target and **this call's resolved scalars** (`sf_native_set_resolved_*`),
   copies/binds the mapped inputs, then snapshots the contract (`sf_native_capture_contract`/`capture_inputs`);
2. call the parameterless `sf_native_invoke()`. C passes the five strongly typed sub-structs to the candidate;
3. if the return is 0, read the offset/count given by the accessors;
4. recheck every pointer, capacity, elem_nbytes, shape, target, resolved scalar, input metadata,
   guard, and read-only input (if the candidate rewrites any resolved field, the whole call fails);
5. only after the checks pass is the valid span copied to the real workspace.

The candidate source first passes a static precheck at projection time (`tcenv/hostprogram/precheck.py`): refuse any `#include`, `#pragma`,
`#import`, libc/process/file/network call, function pointer, inline asm/varargs, and the `sf_native_*` internal entries.
An alias of `SfHostWorkspaces`, an assignment to `workspaces`, or taking its address is also refused (otherwise a name scan cannot audit the written blocks and
the host/device-zero ownership). The compile command is `-nostdlib -fno-builtin -Wl,-undefined,error`. The candidate cannot depend on
any host symbol.

The build also checks the final `.dylib` with `nm`/`size`: any unresolved host symbol, a candidate-defined export, or static storage over
`memory_budget_bytes` is refused before load. Dynamic runaway is still handled by the external watchdog.

**Any nonzero return, native trap, out-of-range span, broken guard, read-only modification, illegal import, or worker timeout
discards every span and resolved scalar. A partial commit is not allowed.**

Native code may be compiled, loaded, and executed only in the bounded worker. The control machine does not `dlopen` the candidate library, does not receive a pointer, and does not
disguise a worker crash as a candidate correctness failure.

## 8. HostRunEvidence

It reuses the semantics of the existing `HostRun`/`HostWorkspaceSpan`. It does not invent another planner or another evidence set:

```text
schema_id = tcenv.hostprogram.run.2
candidate_sha256 / program_sha256 / assembled_host_sha256
native_module_digest / native_digest / execution_backend=native-c99
backend_id / target_id / platform
input_reads[]       = 实际读取的输入区间与 digest
workspace_writes[]  = 有效 span、字节数、digest
unwritten_policy    = host / declared-zero / poison-sentinel（`declared-zero` 就是声明 `zero`
                      的 device_zero 块）
resolved_scalars    = 本次实际值（从生成 accessor 回读，不是调用方的期望）
resolved_shape      = L2 的 resolved 形状文档（capacity/full_capacity/profile id；L1/fixed 为 None）
evaluation_input_digest = 本次实际输入的可重放身份：L2 绑定声明的 workload profile id/canonical
                      seq_lens 与字节推出的 resolved total/count（scope 明确为
                      boundary-bytes+shape-metadata+declared-profile，不是整输入内容哈希）；
                      L1 沿用现有规则
geometry_digest / launch_geometry_digest（按 Dyn 级别）
input_dependent / preprocesses_inputs / inside_timing
host_status / typed_error / error_detail
host_tiling_wall_ns / native_wall_ns / device_kernel_ns / end_to_end_wall_ns / timing_mode
digest_mode         = audit（benchmark 合并时写入：digest 与 reads/writes 来自 audit launch，timed 只合并中位数时间）
simulated / publication_allowed
```

Audit and timing are separate:

- correctness and warmup collect the digest, the read intervals, and the actual dispatch;
- timed records only elapsed time. It does not compute sha256 and does not generate JSON;
- the Host Program's wall time is included in the candidate E2E. It cannot be placed outside timing the way KDA's prepare is;
- `device_kernel_ns` is diagnostic only. It cannot replace the E2E publication predicate.

The build also forces the lifecycle's `inside_timing`/`input_dependent`/`preprocesses_inputs` to all be true, otherwise
it refuses to bind the Host Program. Writing a workspace that no possible stage can bind is also refused at build time
(the allocation range is the union of possible stages).

## 9. Relation to KDA / CAKE2: take only the general part

### General mechanisms that can be learned

| General idea | How ShapeForge lands it |
| --- | --- |
| Host+Device is a joint deliverable | `host/tiling.c` + device source + `host/execution_geometry.json` |
| The Host derives the schedule from the real input | The candidate reads the actual `cu_seqlens` and generates its own work list |
| Variable-length work items and a cost model | The candidate chooses LPT, range-cut, an even split, or its own planner. The harness does not build in the KDA algorithm |
| Long chain / tail / state management | The candidate declares handoff state/flags. The harness checks the partial tail and the per-piece `final_state` |
| Native Host Tiling | Restricted C99 compiled to worker-local native code, a thin C ABI, no longer Python↔Wasm |
| Artifact + verification + measured feedback | candidate/build/evaluation identity, an independent reference, real Metal acceptance, and fresh confirmation |
| Shape specialization and fallback | The existing shape portfolio, exact one-of-N, and an independent generic fallback |

### Platform parts that are explicitly not learned

- **CUDA**: CTA/SM count and occupancy, raw pointer, tensor map, CTA item bit packing, CUDA graph,
  cross-CTA spin/acquire/release flag;
- **Ascend/CANN**: AIC/AIV, TilingData, TilingKey, AscendC, CANN package, msopgen, msprof;
- **KDA-specific shape and timing**: fixed D=128, chunk=64, prepare outside timing, measuring only replay;
- **CAKE2-specific routing/delivery**: a DSL router, a CANN build binding, and a dedicated knowledge-base format.

These are not “general best practice.” They are how those systems are implemented on a particular hardware and toolchain. ShapeForge learns only
**why they need Host+Device, why they need scheduling, why they need a state protocol, and why they need measured evidence**,
and then implements that with its own OpSpec, ABI, Metal worker, and NPU simulation.

### Responsibilities ShapeForge keeps

OpSpec, candidate freedom, the worker boundary, fresh/unseen, input identity, atomic commit, correctness, E2E timing, and evidence.
This is not a reskin of the KDA/CAKE2 ABI. It is a translation of their general experience into our contract.

## 10. Implementation status and what is next

Done:

0. **V5 L2 continuous batching (CPU/protocol and the real Metal mechanism)**: an L2 capacity instance's `SfHostResolved` has real fields `total_tokens`/
   `num_seqs` and generated accessors. Python writes them on each call. The C contract check refuses a rewrite. HostRun reads them back and records them.
   `resolved_shape`/`evaluation_input_digest` enter HostRunEvidence. The L1/fixed header is byte-for-byte unchanged.
   After review: one continuous execution keeps **every** HostRun document in ordered-case order (duplicate correctness trials with the same content
   are deduplicated. A failed run and a successful run have the same field set and carry this call's resolved shape/input identity). It also records each call's
   `launch_runs` (phase/ordinal/case/trial/resolved shape/digest/provider). It does not deduplicate by the frozen dispatch signature.
   The scope of `evaluation_input_digest` is explicitly boundary bytes + shape + the declared profile, and
   `prepare_v2_case`/the comparator check that the resolved total/count derived from the bytes equals the declared profile.
   Real Metal `test_varlen_capacity_gpu.py` 3/3 passed: the same build executes 9 resolved batches,
   a continuous mixture, and a resolved-tamper refusal. The public portfolio evidence keeps the ordered launch/batch records at the same time.
   One full-mixture candidate median is 193.07 µs (cv 0.0445), native Host 7.375 µs, device
   22.791 µs. speedup withheld. This is not a P2/V6 publication conclusion.
1. An independent native64 ABI, a minimal Host+Device, and a representative candidate example;
2. an independent work-list oracle differential, and replay of the real assembled/native digest;
3. the production binding of `MetalHostProgram` and `tcenv.hostprogram.run.2`;
4. crash/timeout of the bounded probe worker, and verification that the control machine does not load;
5. NPU native parity (still `simulated=true/publication_allowed=false`);
6. deletion of the Wasm runtime/toolchain/probe, the old Wasm32 renderer, and the `wasmtime` dependency.

Next, executed under authorization:

1. the Host wall of the small fixture is already stably below 10 µs. Later, break down large-input reads and larger span cost by workload;
2. P2-F has re-recorded freeze/golden/evidence/manifest in a quiet window. The historical start-surface anchor still refuses drift;
3. V5 L2 and the V6 six-tier Metal acceptance are done. V6's multiples are only relative to the registered naive Torch-MPS baseline. Paid search and NPU-P0 are still unfinished.
   P3-B/P3-C were completed afterwards (the restore command is in `tests/support/golden/shared/retired.json`).

Real Metal descriptor/run2, dispatch, workspace, and negative cases such as a nonzero return/illegal span have all been rechecked. Timed
`native_wall_ns` records the timed median the same way Host/E2E does. It no longer mixes in audit-call time.
