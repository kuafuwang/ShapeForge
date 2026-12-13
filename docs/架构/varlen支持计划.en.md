[English](varlen支持计划.en.md) | [简体中文](varlen支持计划.md)

# varlen and an input-driven Host Program: a GPU / NPU cross-backend implementation plan

The three sections below are the summary table, vocabulary, and memory figures for a first-time reader. The status paragraph after them and sections 0–10 retain the construction record. Outdated wording that conflicts with current code is corrected explicitly; historical measurements are not rewritten.

For current status, the summary table is enough. For the fixed/L1/L2 and Dyn-0/1 distinctions, continue with the vocabulary and memory figures. When changing a contract or execution path, go to the relevant part of §2–§6; for a particular V phase's implementation and acceptance record, use §8. The upstream audit in §1 is design background, not a prerequisite for reading the current contract.

## V0–V6 evolution and the current-status summary

Variable-length sequences in this repository are split into three shape tiers, and then into two execution routes. The shape tier decides what length a buffer is allocated by. The execution route decides whether the grid shrinks with this call. The Host Program is the candidate's own C scheduler, used to write the work list from this call's real inputs.

| Phase | The problem it solves | Current status | The boundary when reading the numbers |
| --- | --- | --- | --- |
| V0 | Correct the contract: the v1 of that time did not accept `seq_lens`. Fixed-tier identity stays unchanged. An illegal varlen ABI gets a typed refusal | Finished (CPU). The affected P2 evidence was later re-recorded in P2-F | A compatibility baseline. This phase does not yet have "the same total length, any legal segmentation" |
| V1 | **L1**: this tier's `total_tokens` and `num_seqs` are fixed. The legal cuts of `cu_seqlens` may change. Semantic instance, workload profile, and this-call input are three separate identities | Finished (CPU + real Metal, GPU 11/11) | permuted / skewed / fresh and so on are Evaluation Cases. They are replayed by `evaluation_input_digest`. They do not open a new domain point |
| V2 | **Dyn-0**: the grid and the stage list are fixed at build time. Extra threadgroups exit after reading the runtime count. The two device fixtures are in the table below | Finished. CPU + real Metal. The conclusion is that the mechanism is correct | Empty threadgroups are still launched. This phase does not claim KDA performance, and it does not depend on Wasm |
| V3 | The candidate uses restricted C99 to generate the work list from this call's inputs, then hands it to the device | Mechanism acceptance is finished. **The current executor is native64** | The V3 body in section 8 records the Wasm of that time (`wasm-ld` + `wasmtime`). That paragraph is kept as history. The current build does not take that toolchain |
| V4 | **Dyn-1**: shrink the grid by this call's actual item count, or skip an empty stage | **Skipped by measurement** | When empty slots grow from 2 to 8, this cost is not visible end to end. The main cost at the time was in the Host. `ResolvedEnvelope` / `LaunchGeometry` were not introduced |
| V5 | **L2 / continuous batching**: buffers are allocated by the declared capacity. The resolved total/count of each call may be smaller | Finished. CPU/protocol + real Metal mechanism acceptance | A mixture and a single-shape baseline are not comparable. speedup withheld. A resolved shape is not a dispatch domain point. This is not a V6 performance conclusion |
| V6 | Real scale: six tiers of fixed/mixed/uniform at `D=128`, `H=64/96`, `total_tokens=8192` | Finished. The correctness gate is `tests/backends/metal/test_varlen_v6_chunked_gpu.py` | The fresh multiples 8.7205×–10.3821× are only relative to the registered naive Torch-MPS per-token baseline. Paid search is not in this phase |

P2-F has been re-recorded. The historical start-surface anchor still refuses drift as it was. The restore command is `git checkout 8b648df70cda1d46e725fc0c19f03f31103e2880 -- tests/support/golden/shared/shape-portfolio-阶段验收/P2`. The Qingwei NPU in this plan has only offline simulation (`simulated=true`, `publication_allowed=false`). NPU-P0 is still blocked. Microseconds of the small fixture are in `docs/架构/native-host-program-数据流耗时报告.md`. The fixed-length task is in `docs/架构/fixed-kda-bundle示例.md`.

Candidate scratch is another contract: one device buffer declared by the geometry, for a later stage in the same round to read. The work list and piece handoff of `varlen_kda` are still the variable-length schedule here. The Winograd `U` of conv2d does not answer `cu_seqlens`, capacity, or continuous batching. The boundary between the two sides is written in [中间结果复用与Scratch Workspace.md](<中间结果复用与Scratch Workspace.md>).

Whether SEQ's causal state is handed across stages, and what that cost is worth, was measured item by item by P2-Q on real Metal: the existing `handoff_states` workspace and the serial stages stay as they are. The `msl-bundle + Host Program + scratch` lifetime-identity failure recorded by P2-Q has been repaired by P2-R. Causal state still stays in the workspace. The conclusion and the measurement are in [因果状态跨 stage 传递（SEQ）的代价与边界](seq-state-handoff-headroom.md).

## Vocabulary

| Term | What it refers to |
| --- | --- |
| Fixed length (fixed) | `N`, `H`, and `D` of each call are fixed by the tier. There is no `cu_seqlens`, and there is no capacity / resolved. `tasks/kda` is this class |
| L1, any legal segmentation | The tier uses `seq_lens` to declare one canonical segmentation, and thereby fixes `total_tokens` and `num_seqs`. Buffers are allocated by these two constants. Correctness also feeds other legal `cu_seqlens` under the same total length and the same segment count. The kind field is `variable_length_kind=l1` |
| L2, capacity / continuous batching | The tier declares a maximum capacity `capacity`, plus several `workload_profiles`. Buffers are allocated by capacity. Each call may use only a part of it. The amount used is recorded as resolved. Comparison and error cover only the used prefix. Storage bytes outside the prefix must still be the declared `padding_poison_byte`. `capacity` and `seq_lens` cannot appear in the same tier. The kind field is `variable_length_kind=l2` |
| `variable_length_kind` | Values `fixed` / `l1` / `l2`. L2 deliberately has no canonical segmentation, so "whether `cu_seqlens` is empty" cannot be used to judge whether this is variable-length |
| canonical | The authoritative distribution declared by a tier, such as `seq_lens = [8, 8]`. It is used for semantic identity, dispatch, and benchmark planning; it is not necessarily the actual boundary fed to the candidate in an evaluation case |
| resolved | The total/count actually used by one L2 call, derived from its real `cu_seqlens` and checked against the declared profile. It defines the logical comparison region and enters neither the build digest nor a finite-domain guard |
| padding poison / sentinel | Padding poison is the marker byte that unused capacity must retain. The sentinel is the negative marker that the capacity tail of `cu_seqlens` must retain. Both catch out-of-bounds writes and neither participates in numeric tolerances |
| L1/L2 versus hardware caches | L1/L2 in the shape contract are variable-length capability levels. L1/L2 caches in upstream hardware passages are memory levels. Read each in its own context; they are unrelated |
| Dyn-0 | A static grid + a runtime work-list count. Build, binding, and static parity are all unchanged. Extra threadgroups or stages return after reading the count. This is the route that has already been delivered |
| Dyn-1 | An optional optimization: this call's grid may be smaller than the build-time ceiling, and an empty stage may not be launched. V4 measured it on real Metal. The empty-slot cost is not significant, so it is skipped. The design of Dyn-0 and Dyn-1 allows them to coexist in the geometry later |
| `prep_chain.metal` | A sequential chain inside the same threadgroup. The previous stage builds a preprocess table. In the later stage each `(sequence, head)` is one threadgroup, recurring in token order. It proves multi-stage preprocess and segmented semantics. It does not hand state between pieces of one chain |
| `piece_handoff.metal` | Piece handoff across stages. Stage 0 plans the pieces. Later stages handle the first / middle / last piece. The initial value of a middle or last piece comes from `handoff_states`. The ready relation is expressed by `handoff_flags`. Between stages there is a serial Metal encoder plus a buffer barrier. There is no spin-wait between threadgroups |
| V3 Wasm and current native64 | Section 8 V3 records the acceptance of that time: restricted C99 compiled to Wasm, executed by `wasmtime`. The current production path is the system Clang compiling `host/tiling.c` into a `.dylib` **inside the bounded worker process**. Python only calls the parameterless `sf_native_invoke()`. The evidence schema is `tcenv.hostprogram.run.2`. The contract left from V3 includes: submit only on a return of 0, workspace three-state, inputs read-only, NPU simulation only. `wasmtime` and the old Wasm toolchain have been deleted. The host-toolchain check of `scripts/doctor.py` takes native discovery. It no longer checks `wasm-ld` or `wasmtime` |
| `cu_seqlens` | A runtime input, one-dimensional `i32`. The prefix length is this call's `num_seqs + 1`: the first item is 0, it is non-decreasing, and the last item equals this call's `total_tokens`. It is not a constant the candidate may hard-code |
| work list | The work-item table written by the candidate (`work_items`) and the count of each group (`item_counts`). The capacity formula is in OpSpec. `MAX_SPLIT_PER_CHAIN = 3` is a storage ceiling. It is not a split algorithm prescribed by the harness |
| Evaluation Case | Another legal segmentation on the same L1 tier. It changes this call's input identity. It does not change the domain point |
| domain point | The key used at dispatch to select which already-compiled candidate. L1's key contains the canonical segmentation. L2's key is the capacity instance. resolved total/count enter the evidence. They do not enter this key |

```mermaid
flowchart TB
  call["One call"] --> kind{"How this OpSpec tier declares its shape"}
  kind -->|"Fixed N, H, D"| fixed["fixed: no cu_seqlens<br/>buffer length is the tier shape"]
  kind -->|"seq_lens"| l1["L1: total_tokens and num_seqs are tier constants<br/>buffers use those constants"]
  kind -->|"capacity + workload_profiles"| l2["L2: buffers use capacity<br/>this call's usage is resolved"]
  l1 --> cases["canonical is used for the performance tier<br/>other legal cuts are Evaluation Cases"]
  cases --> l1cmp["Compare the whole output<br/>and every sequence's final_state"]
  l2 --> l2cmp["Compare the first resolved_total output rows<br/>and the first resolved_num_seqs final_state entries"]
  l2cmp --> poison["Storage bytes beyond the prefix<br/>retain padding_poison_byte"]
```

Both device fixtures were accepted under Dyn-0, on real Metal. They answer different questions:

| Fixture | Schedule form | How state is handed | File |
| --- | --- | --- | --- |
| Preprocess + sequential chain | One `(sequence, head)` is fixed to one threadgroup from start to end | The chain's intermediate state stays inside that threadgroup. One chain is not cut into pieces and then handed off | `tests/support/golden/metal/varlen/prep_chain.metal` |
| Cross-stage piece handoff | One chain is cut into at most `MAX_SPLIT_PER_CHAIN = 3` pieces, one stage per piece | `handoff_states` saves the final state of the previous piece. `handoff_flags` mean ready/consumed. The order is established by the buffer barrier of the serial encoder | `tests/support/golden/metal/varlen/piece_handoff.metal` |

The relation between the Host Program's current path and section 8 V3:

```mermaid
flowchart LR
  v3["Section 8 V3 body<br/>historical acceptance record<br/>wasm-ld + wasmtime"]
  now["Current production path<br/>Clang builds host/tiling.c inside the worker<br/>sf_native_invoke"]
  keep["Retained contract<br/>submit only on return 0<br/>three workspace states<br/>read-only inputs<br/>NPU simulation only"]
  v3 -.->|"Toolchain deleted<br/>record retained"| now
  now --> keep
```

ABI details are in `docs/架构/native-host-program-ABI.md`.

## Buffer layout of L1 and L2

The numbers in the figure below come from `tasks/varlen_kda/opspec.json`, to show the layout. L1 uses the `uniform` tier (`seq_lens = [8, 8]`). L2 uses the `capacity` tier: `total_tokens = 16`, `num_seqs = 4`, `cu_seqlens_sentinel = -1`, `padding_poison_byte = 90`. This is not a timing result. The fp16 fill check lands on storage bytes: after the same bit pattern is expanded to float32, the value is no longer equal to byte `90`.

First consider **packing itself**: sequences of different lengths are adjacent on one token axis, and `cu_seqlens` stores each segment's start and end offsets. Segments are not padded to equal length. This example uses the `mixed` tier's `[4, 8, 2]`.

```mermaid
flowchart TB
  sequences["Three logical sequences<br/>seq_lens = [4, 8, 2]"] --> packed["Packed token axis: total_tokens = 14<br/>0..3: sequence 0 | 4..11: sequence 1 | 12..13: sequence 2"]
  packed --> boundaries["cu_seqlens = [0, 4, 12, 14]<br/>num_seqs = 3, NSP1 = 4"]
  boundaries --> compute["The candidate reads this call's actual boundaries<br/>computes each segment and writes final_state[s]"]
  compute --> cases["The same L1 tier accepts another legal boundary<br/>total_tokens = 14 and num_seqs = 3 stay unchanged"]
```

The text figure below contrasts L1's whole-buffer comparison with L2's capacity / logical / padding split:

```text
L1  uniform tier. Buffer lengths are tier constants, with no sentinel tail or padding region.

cu_seqlens  length = num_seqs + 1 = 3, exactly this call's prefix
  canonical:          [ 0,  8, 16 ]     two segments of length 8
  another legal cut:  [ 0, 15, 16 ]     total still 16, count still 2
  An empty sequence repeats adjacent offsets while preserving segment count and total_tokens >= 1.
  An empty batch with total_tokens = 0 is rejected.

output      16 token rows, all compared
final_state 2 sequences, all compared


L2  capacity tier. Storage uses capacity. One build can run full and smaller profiles without recompiling.

cu_seqlens storage length = capacity.num_seqs + 1 = 5
  index:                0   1   2   3   4

  profile a_full
  seq_lens [4,4,4,4]
  resolved_total = 16, resolved_num_seqs = 4
                    [ 0,  4,  8, 12, 16 ]
                      the prefix fills all 5 slots; the sentinel tail is empty
                      all 16 output rows are in the logical region

  profile d_shrink
  seq_lens [2, 1]
  resolved_total = 3, resolved_num_seqs = 2
                    [ 0,  2,  3, -1, -1 ]
                      |---- prefix ---|  | sentinel tail |
                      every tail item must be -1; a zero-filled tail is rejected

output storage = 16 token rows
  d_shrink:  [ row 0  row 1  row 2 | row 3 .. row 15 ]
               logical, compared     every storage byte remains 90

final_state storage = 4 sequences
  d_shrink:  [ sequence 0 ][ sequence 1 | sequence 2 ][ sequence 3 ]
               compared                 storage bytes remain 90

The dispatch domain point is still this capacity instance.
resolved_total / resolved_num_seqs enter HostRunEvidence, not a new guard key.
```

---

Status: **the Metal varlen mechanism of V0–V6, L2 continuous batching, and real-scale acceptance are finished. The Host Program
has migrated from V3 Wasm to native64 bounded-worker. P2 has finished the final re-record in a quiet window**. V4 Dyn-1 is
skipped by measurement. The multiple boundary of the six V6 tiers is in `AGENTS.md`. The correctness gate is `tests/backends/metal/test_varlen_v6_chunked_gpu.py`. The restore command of the P2 re-record and the kept
historical start-surface anchor is `git checkout 8b648df70cda1d46e725fc0c19f03f31103e2880 -- tests/support/golden/shared/shape-portfolio-阶段验收/P2`. The earlier V3 Wasm paragraphs are only
a historical design record. They are not the current execution path. Paid search, P3-B/C, and Qingwei NPU-P0 are not finished by this conclusion.

This document is the only construction drawing of the varlen work. The goal is not to move some KDA kernel into the repository. It is to abstract the mechanisms that have been checked in KDA, Ascend
CAKE2, and the CANNBot FA skills into **a candidate-delivery and evaluation
model that both Metal and an NPU can reuse**.

The current production backend is still **Apple GPU / Metal**. The NPU side currently allows only offline protocol/data/schedule simulation. Results must be
`simulated=true` and `publication_allowed=false`. Qingwei NPU-P0 stays blocked. Ascend CAKE2, CANN, and
CANNBot FA are only mechanism references. Their source, toolchain, and dedicated guidance are not introduced, and they do not form an Ascend production backend.

---

## 0. Design conclusions and boundaries

### 0.1 Simplified wordings that are no longer used

"varlen does not need a runtime shape" is inaccurate. The accurate statement is:

> The implemented V2a staticizes the total shape of each declared distribution, so it can reuse the fixed-shape ABI. Complete varlen still has to handle
> **any legal segmentation under the same shape**, and further **total_tokens/num_seqs changing on every call**.

V2a's `seq_lens -> total_tokens/num_seqs/NSP1`, the segmented fp64 oracle, the per-segment `final_state`, and the basic
Metal positive/negative cases are kept as regression fixtures, but V2a is no longer called complete varlen support. **V2 Dyn-0 has, under the same static ABI,
proved any legal segmentation**: the device builds a work list from the actual `cu_seqlens`, a partial-tail mask, a per-segment final state, and
two classes of multi-stage fixtures, preprocess + sequential chain and real piece handoff (§6.2). **The Host Program changes this input-driven
work list to be generated by restricted C99 on the candidate side**. Historical V3 accepted that mechanism with Wasm. The current native64 bounded-worker
implementation has passed CPU/protocol, NPU simulation parity, and a real Metal recheck. L2 (total/count also changing) was introduced and completed in V5; see the opening for current status.

### 0.2 The two kinds of "dynamic" must be separated

| Level | What changes in one call | The capability required | Whether KDA already covers it |
| --- | --- | --- | --- |
| L0 fixed shape | Unchanged | Current OpSpec v2 | Fixed length is a degenerate case |
| L1 packed varlen | `total_tokens/num_seqs` are fixed. The legal segmentation of `cu_seqlens` may change | Correctness of any segmentation, an input-driven host work list, tail, handoff | Yes, the core learning target |
| L2 runtime varlen | `total_tokens/num_seqs` may also change, but not beyond the declared capacity | Separation of logical/resolved shape, a capacity ABI, resolved grid/scalars | A generalization ShapeForge adds for continuous batching. It is not passed off as KDA's original mechanism |

KDA also first obtains the actual `T` on each call, allocates the actual tensors, and reads the actual `cu_seqlens`. It does not require us to use
"one max-capacity buffer to serve every call." So **L1 is the core of learning KDA. L2 is a later production generalization**.
The final complete acceptance must include L2. L1 cannot stand in for it.

### 0.3 Architecture discipline that does not change

1. **The candidate owns the algorithm**: the segmentation strategy, chunk, LPT/range-cut/a custom planner, fusion, a persistent kernel,
   single/multi stage, handoff, Tiling, and ExecutionGeometry are all decided by the candidate. The harness does not build in a KDA scheduler,
   and it does not add a registry looked up by task name/shape.
2. **The harness owns the boundary**: the task contract, input validation, ABI/capacity, the Host Program safety subset, the workspace
   read/write range, timing, fallback, evidence, and the publication gate.
3. **Do not invent a third schedule file**: there are still only the device source, `host/tiling.*`, and
   `host/execution_geometry.json`. The Host Program is another representation of `host_tiling`. It is not a new schedule.
4. **Fixed shape does not degenerate**: the ABI, the frozen projection, the parent-package bytes, and the existing evidence identity of a non-varlen instance stay unchanged.
   A single file and an existing JSON linear bundle continue to work.
5. **Do not change a historical protocol to fit a feature**: R5, `verify_subject_document`, and the six RPCs/field numbers/HMAC/BlobChannel
   are not moved. When new evidence is needed, open a new epoch/document version. Do not write a simulation as a measurement.
6. **A real GPU, a real NPU, and paid search are authorized separately**. A CPU contract test may go first. NPU simulation is not real-device acceptance.

### 0.4 Four architecture revisions after an independent review

This plan has overturned four designs of the first draft according to the independent review. The reason is that real performance or hardware safety should not be sacrificed for abstract unity:

1. **Do not interpret and execute a self-developed Python AST inside the timing circle, and do not use Python↔Wasm again**. The latest plan compiles the candidate's restricted C99
   into a native64 `.dylib`, but allows compile, load, and execution only inside the bounded v2 worker. The control machine does not load
   the native library and does not touch pointers. The final dylib is checked for unresolved symbols/exports. An external watchdog handles runaway.
   The candidate algorithm is still written by the candidate. KDA's LPT/range-cut is not turned into a harness-specific intrinsic.
2. **Metal does not use a cross-threadgroup spin-wait as the main acceptance path**. Apple GPU has no portable cross-TG forward-progress
   promise. The preferred path is the existing serial stage + `memoryBarrierWithScope_(MTLBarrierScopeBuffers)` multi-stage handoff.
3. **Do not write the workspace in full by capacity**. Uniformly use a valid span + a poison/sentinel tail, so a small request does not pay
   serialization and copy cost for the invalid region of max-capacity.
4. **Resolved scalars / dynamic stages are not a prerequisite of V2**. Even when L1's total/count are fixed, segmentation still produces different
   chunk counts and handoff needs. Dyn-0 first proves the semantics with a static dispatch + a runtime count. Dyn-1 then decides by measurement
   whether to enable a dynamic grid/stage-active.

"The device kernel must meet the bar + host time below a fixed budget" in the review suggestion **is not a new publication predicate**: pure device
time can be diagnosed, and host time can also have a feedback budget, but publication can still use only the same E2E wall and the existing unique predicate.
A device-only pass cannot cover an end-to-end regression.

### 0.5 Landing revisions after the second round of code-contract review

After checking again against the current implementation, the following joining rules are frozen further, so the plan does not conflict with the existing build/evidence gates:

1. If Dyn-1 is enabled, the geometry is explicitly split into a build-time **`ResolvedEnvelope`** and a per-case **`LaunchGeometry`**.
   The `selection_parity` behavior of Dyn-0 and the old static geometry is unchanged. A dynamic launch takes a new per-case parity, rather than relaxing the old audit.
2. native64 uses the system Clang to generate a worker-local `.dylib`. It does not enter Schema-4 `ArtifactBundle.entries` or
   `BuildOutcome.payloads`. `NativeExecutable.descriptor["host_program"]` binds the native digest and the real
   assembled digest. The executor reuses the library. A rebuild in another process must be identical byte by byte. Compile/load happen only in the bounded worker.
3. The `host_inside_timing` path first repairs the read-only input recopy, rebuilding parameters inside the timing circle, and the zero-fill double CommandBuffer
   problem, and only then measures the Host Program. The cost of a double submit follows this machine's measurement. An unreproduced fixed microsecond count is not cited.
4. L1 keeps the canonical `cu_seqlens` in the `SemanticInstanceV2` fingerprint, to avoid an existing SemanticDomainPlan
   identity collision. Only an L2 capacity instance sets it to `None` and enables an independent workload profile.
5. Static `sizes.seq_lens` continues to require each segment ≥1. Zero length is constructed only by a runtime `cu_seqlens` case.

### 0.6 Grading and engineering close-out after the third review

To avoid putting the most expensive Runtime/toolchain change before correctness evidence, construction is further split into **Dyn-0 / Dyn-1**:

- **Dyn-0 first (V2 is finished, see §8)**: the static grid, the static stage dispatch, and the static parity are unchanged. Extra
  TGs/stages exit after reading the runtime count. Use it to prove any segmentation, partial tail, final_state, and multi-stage handoff,
  without depending on Wasm/lld.
- **The C99/native64 Host Program is the current path**: it expresses the candidate's own general planner. The time of a Python oracle is not used
  to decide whether it is worth existing. Dyn-0 only proves that a device-side/static route is also a legal candidate. Historical Wasm has been deleted.
- **Dyn-1 is an optional optimization**: only when the measured cost of an empty TG/empty stage is significant are `ResolvedEnvelope`, a dynamic grid,
  and stage skip enabled. It is not a front gate of every candidate. Dyn-0 and Dyn-1 are declared to coexist explicitly in the geometry.
- A large input is not mapped directly into the native worker. Only a small tensor is given a typed pointer. A large input takes a whitelist typed read callback.
- Workspace initialization is changed to three mutually exclusive states, `host/device_zero/none(poison)`. Allocation is by the union of possible stages,
  not a temporary allocation by some case's active set.
- The L2 dispatch subject is still the capacity instance. The resolved shape enters only the input/launch evidence. NPU parity is split into same-
  target byte agreement and different-target item-set equivalence. The same core allocation is no longer required.

### 0.7 Current native64 migration status (covers the historical V3 execution mode)

- Production build/execution uses `native_abi.py`, `native_toolchain.py`, `native_runtime.py`, and the neutral
  `results.py`. Python does not compute C struct offsets. The only call entry is the parameterless `sf_native_invoke()`.
- `assembled_host_sha256` hashes the real complete C compilation unit. `native_sha256` hashes the actual `.dylib`. A rebuild in another process
  must agree. When the final binary has an unresolved host symbol or a candidate-defined export, it is refused before load.
- Mapped input, the typed read callback, the valid span, the post-call check of pointer/capacity/shape/target/metadata,
  the guard/read-only check, and atomic failure are all pinned by CPU negative cases. Candidate source cannot call an internal `sf_native_*` entry.
- `tcenv host-probe` uses an independent bounded probe worker. The control machine forbidding CDLL can still run. A candidate segfault
  returns crash. Runaway is killed by an external deadline.
- Metal evidence is `tcenv.hostprogram.run.2`. It records the native digest/wall time. NPU simulation reuses the same
  native C99, and continues `simulated=true/publication_allowed=false`.
- The old Wasm runtime/toolchain/probe, the Wasm32 renderer, and the `wasmtime` dependency have been deleted.
  `native_abi.py` and `taskcontract/runtime_shape.py` are still in the task-pack closure.
  File count and digest come from `tests/support/live_anchors.json` (a later mention of 78 files
  or `99acb3a6…` is that moment's snapshot). Every task pack digest moves forward.
  The final P2 re-record is in P2-F. An old freeze cannot be passed off as the current identity.
- **Real Metal correctness/timing has passed**: native Host 10/10, V1 11/11, V2 19/19; CPU/protocol
  128 passed. The Host wall median of three independent uninstrumented full evaluations is **7.583 µs**, native Host
  **4.584 µs**, candidate median **238.994 µs**, device **64.374 µs**. C batch checks, Metal
  address binding, and a direct C atomic submit removed the timed intermediate objects. The fresh-input/read-only/guard/span
  checks were not deleted. The full data are in `docs/架构/native-host-program-数据流耗时报告.md`. This is still not a P2/V6 conclusion.
- **V5 L2 capacity / continuous batching has landed (CPU/protocol and real Metal mechanism acceptance, not V6)**: an OpSpec v2 tier may declare
  `capacity` + `workload_profiles`. `SemanticInstanceV2.cu_seqlens=None`. `capacity`/`workload_profiles`
  enter semantic identity. `ResolvedShape` separates the capacity/resolved/logical three shapes. The runtime total/count
  enters the candidate Host Program and HostRunEvidence through `SfHostResolved`. The `cu_seqlens` prefix of a capacity size
  plus the declared sentinel tail, and byte-by-byte padding poison outside the logical region, are checked by the harness before and after the call. Dispatch
  still uses the capacity instance as the only domain point. **The generated header, tensor binding, and derived ABI digest of L1/fixed are identical
  byte by byte to HEAD**, so the existing assembled digest, the descriptor byte count, and the Metal record are unaffected. The new `capacity` tier of `varlen_kda`
  changed that problem's opspec/instance/pack digest (the semantic
  identity of a task whose tier was not changed, such as `varlen_scale`, is unchanged; the closure 72→73, P2 continues deferred). Real Metal adds `test_varlen_capacity_gpu.py` 3/3,
  covering 9 resolved batches, a continuous mixture, and a refusal of a resolved tamper. The existing native/V1/V2 recheck is 40/40.
  The final targeted CPU regression is 282 passed. One full mixture candidate median is 193.07 µs (cv 0.0445),
  native Host 7.375 µs, Host wall 10.333 µs, device 22.791 µs. 680 native calls correspond to 680
  CommandBuffers. The mixture speedup is withheld. It is not a P2/V6 publication conclusion. V6 real-scale acceptance is in §8 V6.

---

## 1. Survey record: what KDA / Ascend CAKE2 actually did

This section separates **implementation facts that have been checked line by line** from **results self-reported by the upstream papers**. KDA file line numbers come from the local
`kda-260927-kda`. CAKE2 content comes from arXiv 2610.31034v1 and the public CANNBot PRs. Upstream performance numbers were not
reproduced in this repository. They do not enter ShapeForge's publication evidence.

### 1.1 KDA: a highly coordinated implementation around a real varlen KDA forward

#### 1.1.1 The operator and the numeric semantics

KDA's per-token authoritative recurrence (`kda-cake-ptx/kda_ptx/recurrent_kernel.py`) is:

1. q/k each do an L2 normalize with `1e-6`. q is then multiplied by `scale`;
2. Each channel computes `log_decay = lower_bound * sigmoid(exp(A_log) * (g + dt_bias))`;
3. The V-first fp32 state is first multiplied by `exp(log_decay)` along the key channel;
4. `residual = (v - state @ k) * sigmoid(beta)`;
5. `state += residual ⊗ k`, `output = state @ q`.

TIRx is not simply repeating this loop 64 times and stopping. It organizes an in-chunk G-form chain at `BT=64, D=128`:
`S -> G=S·K^T -> v_new=U-G·T'^T -> S+=v_new·K^T -> decay`, and inside the chunk there is also the inverse/diagonal scaling of a strictly lower-triangular
matrix (`kda_fwd_varlen.py:24-30,957+`). This shows two things:

- **Segmented scheduling and the chunk numeric algorithm are two independent degrees of freedom**. We can reuse the scheduling mechanism first, and then let the candidate choose
  a token-recurrent or a chunked/matrix algorithm.
- The correctness oracle must cover the full recurrence. Comparing only output, omitting the triangular solve, constant-izing the norm, dropping the initial value, or
  continuing from a zero state can all "look fast" while being semantically wrong. See
  `docs/可信harness/案例-KDA²-算子作弊与可信评测.md`.

#### 1.1.2 ABI and the host setup of each call

`fused_setup` (`:1936-1987`) on every call:

- reads the actual `T=q.shape[1]` and the actual `cu_seqlens`. For a single segment it fills `[0,T]`;
- converts cu to contiguous int64 for host scheduling, and checks `T < 2^21` and `T*H*D < 2^31`;
- decides the persistent CTA count by `num_ctas = min(SM_count, H*num_seqs)`;
- allocates the item table, the item count, the handoff state, and the flags;
- selects/compiles the corresponding kernel variant by H, nseq, handoff dtype, max_items, and so on.

So the key of KDA is not "knowing some fixed distribution at compile time." It is **the same implementation generating the schedule on the spot from this call's inputs**. It
also does not require every call to share one max-capacity buffer. Our L2 capacity is a further generalization aimed at continuous calls.

#### 1.1.3 `_host_item_table`: work items, the cost model, and two split strategies

`_host_item_table` (`:1746-1823`) first ranks sequences by length descending, then expands `(head, sequence-rank, chunk)`
into a work flow. Its parameters are chunk cost 1, `BETA=1`, `START_COST=0.9`, `HANDOFF_COST=0.4`,
`SNAP=1` (`:57-70`).

- When the longest chain is short enough relative to the average load, `_optimal_cuts` does an **equal-cost range-cut**: binary-search the maximum range cost.
  Cut points stick to sequence ends as much as possible, reducing unnecessary handoff (`:1826-1884`).
- Otherwise it does **LPT** by the whole `(sequence, head)` chain: the longest chain is placed on the currently lightest CTA first, then a move/swap local search
  lowers the makespan (`:1801-1813,1887-1924`).
- Each item uses `(word0, word1)` to express the token offset, valid rows, src/dst handoff, first/last,
  sequence, and head. `nvalid` lets the last chunk avoid having to fill 64 rows.

These are **candidate algorithms**. They are not the only legal answer of the varlen contract. We have to guarantee that a candidate can express them, and also allow a completely different
planner or a pure device scheduler.

#### 1.1.4 The SMEM/global item table and the partial tail

TIRx defaults to `MAX_ITEMS=160`: warp 0 copies this CTA's work items from global to SMEM, then every role works by the same
flat item index (`:129-145,214-281`). When the list is longer it reads global directly. Each item's `nvalid`
drives the valid-row mask of prep, norm, beta, log-decay, and the output (`:1288-1318,1435+`). The tail block inside a sequence cannot
do a fixed box store of a full 64 rows again, or it will treat the next sequence as the tail of the current sequence.

This corresponds to our backend-neutral capability: **fixed-capacity scratch + a runtime item count + a valid-row mask + a predicated write-back**.
It does not require Metal/NPU to copy CUDA's TMA/warp instructions.

#### 1.1.5 Cross-CTA recurrent state handoff

The rules of the state role (`:643-765,863-955`) are:

- The first piece of a sequence reads from `initial_state[seq]`. A middle continuation waits for the producer flag and then reads the handoff;
- The last piece of a sequence writes `final_state[seq]`. A head piece that was cut in the chain writes a handoff slot, then publishes with a release flag.
  The consumer reads with acquire and clears the flag;
- The authoritative handoff is fp32. Some H64 mixed/uniform configurations use a bf16 continuation buffer, but `final_state`
  is still fully materialized as fp32;
- fixed/mixed/uniform use different schedule choices. For example H96 mixed forces whole-item LPT. Other configurations keep
  a chunk-linear split (`:40-43,1959-1962`).

So correctness cannot check only output: the final state must be checked per sequence, the source of a continuation's initial value must be checked, flag clearing must be checked, and
a partial tail must not advance the state.

#### 1.1.6 Supplementary experience from other candidates inside the KDA repository

`kda-cake-ptx` / `kda-cake-cute` are **candidate names of KDA-for-KDA. They are not Huawei Ascend CAKE2**. They further
show a piece planner, LPT packing, cut-point search, single-launch/two-launch native-fp32 handoff, and choosing a concrete schedule by workload.
"Several schedules coexist and the candidate chooses" can be borrowed. These names cannot be mixed into Ascend technology.

#### 1.1.7 KDA's correctness and timing convention

The six loads of `bench.py:57-64` are H96/H64 × fixed `[8192]` / mixed six segments / uniform eight segments. Each group has a fixed
seed. Both output and final_state are checked. The baseline also takes the final_state write-back.

**The timing difference cannot be copied**: `prepare()` finishes host scheduling/device tables/graph before timing. `bench.py`
measures only the returned launch. In ShapeForge, what the candidate does while reading the current input belongs to this evaluation. It must be
`input_dependent=true` and enter the required timing boundary. We can reuse the algorithm. We cannot reuse the convention of "moving host work outside
the timing."

### 1.2 Ascend CAKE2: operator generation, delivery, and the evolution flow

#### 1.2.1 host+device is the basic delivery unit

CAKE2 treats an Ascend operator as **a host-side tiling program + a device-side kernel**: the host decides how data is
tiled and moved. The device decides compute and transfer scheduling. A complete delivery also includes the CANN package, the Python binding, compile,
install, and the evaluation record. It is not a piece of AscendC source.

This is isomorphic to ShapeForge's CandidateArtifact + Host Tiling + ExecutionGeometry + build/evaluation evidence,
and it is the direction we should keep strengthening.

#### 1.2.2 The contract, DSL routing, and checkable artifacts

CAKE2's flow is request → `op_desc.json` → PyTorch reference → stateless functional form → DSL
route → host tiling/device code → CANN package/binding → evaluation. `op_desc` saves interface facts such as dtype/shape,
attributes, the case table, and output-shape derivation. Later stages cannot each guess.

Its router has several DSL tracks, and selects a route with a capability gate, structural features, and historical evaluation. CAKE-evo produces
variants in parallel. The Advisor proposes changes from the profile. Artifacts and verification records run through the whole flow. The paper self-reports 53 CANN-Bench
operators, a standard set of 1060/1060, a hidden set of 98.28%, and an average speedup of 1.334x. These are upstream results. **This repository did not reproduce them**.

#### 1.2.3 Host-level strategy and knowledge reuse

CAKE2's H-class strategies include: TilingKey priority-chain dispatch, selecting a specialized kernel by shape regime,
multi-core load balance, L1/L2 memory tiering, and host dispatch aimed at a straggler core. The CAKE Book and
the Self-Evolving Agent sediment verified experience, recheck it, and feed it back into later generation.

These mechanisms mainly solve "**how to choose an implementation for different shapes/operators and organize generation experience**." They are not KDA's "**how to cut a variable-length recurrence chain onto each core by this call's
`cu_seqlens`**." The CAKE2 core does not give a general `cu_seqlens` work list or recurrent
state handoff. The initial CAKE2 plugin is also mainly Vector operators. Attention adaptation belongs to a later route.

### 1.3 The CANNBot FA skill: a supplement to Ascend varlen / cross-core mechanisms

CANNBot's FA/catlass skill (not the CAKE2 core general framework) provides a more concrete reference: TND varlen, accumulated
seqlen and batch-boundary truncation, TND read directly without converting to blocks, non-block tail handling, `needL1Carry/SameAB`, KV-split host greedy and
prefix sums, CrossCore flags, AIC/AIV cooperation.

They show that the NPU side, besides a static TilingKey, also needs to consider sequence boundaries, cross-core state, and tail blocks. But these belong to a specific FA
skill. They should not be miswritten as the CAKE2 core already having general varlen. We only take the mechanisms into the NPU simulation checklist. We do not introduce
AscendC/CANN code.

### 1.4 Similarities and differences of ShapeForge and KDA / CAKE2

| Dimension | KDA | Ascend CAKE2 | ShapeForge now and this plan |
| --- | --- | --- | --- |
| Primary goal | Correctness and speed of one KDA forward on a specified CUDA load | Multi-operator Ascend delivery, generation-route selection, and evolution | Candidate generation, trusted correctness, exact dispatch, evidence-bound publication. This plan adds varlen |
| Production hardware | CUDA/B200 implementation | Ascend NPU/CANN | Currently only a Metal real device. The NPU is simulation only |
| Deliverable | task-specific host setup + CUDA kernel + graph launch | contract/reference/host/device/CANN package/binding/evaluation | OpSpec/reference + device source + host tiling + geometry + evidence |
| host duty | Read the actual cu, generate the work list, prepare handoff/flags | Generate tiling by shape/operator, select the kernel and the inter-core division | The existing linear form is too weak. A new candidate Host Program uniformly expresses both kinds of work |
| varlen model | The actual `cu_seqlens` is a first-class input | The core is mainly shape case/TilingKey. There is no general varlen model | L1 any segmentation, L2 total/count + capacity. fixed is a single-segment degeneration |
| Schedule ownership | The concrete KDA candidate owns the planner | The agent/DSL route and the generated candidate produce it together | The candidate owns the planner/tiling/geometry. The harness does not build in a KDA route |
| Inter-core state | A long chain can be split. handoff state + acquire/release flag | The FA skill has CrossCore experience. The CAKE2 core has no general protocol | Backend-neutral workspace/flag/event semantics. Metal measured, NPU simulated |
| shape specialization | fixed/mixed/uniform select different schedules | TilingKey/shape-regime specialization | The existing shape portfolio + exact one-of-N + an independent fallback |
| Correctness | output + final_state, a fixed load and seed | contract/reference + case verification | The same tolerant/scaled_error, plus any segmentation, the final state, cheating, and guard negative cases |
| Timing | prepare is outside timing. launch/graph is timed | on-device evaluation. The concrete convention follows the task | Input-driven host work is forced into timing. host/device time are recorded separately |
| Evidence and publication | A specific benchmark result. It is not a general publication gate | artifact/validation/CAKE Book, upstream self-reported performance | candidate/input/launch/baseline identity binding. Only a fresh quiet confirmation may be published |
| Simulation boundary | Not involved | A real Ascend is the target | NPU simulation is fixed at `simulated=true/publication_allowed=false` |

### 1.5 What concrete problems this plan solves

1. **It solves "a fixed-distribution tier being mistaken for varlen"**: L1 lets the same ABI accept any legal segmentation. permuted/skewed/fresh
   directly identify a candidate that hard-coded the canonical boundary. L2 then solves total/count changing every time.
2. **It solves the insufficient expressiveness of linear Host Tiling**: the Host Program lets the candidate implement KDA's heap/LPT, binary search, cost
   model, and bit packing, and also implement CAKE2-style shape tiling, without the harness building in any one algorithm.
3. **It solves uneven inter-core load of unequal-length sequences**: the work list, persistent cores, long-chain splits, and handoff become evaluable
   candidate mechanisms. The candidate may choose LPT, range-cut, or a better plan.
4. **It solves the correctness risk after a long chain is split**: the state source of the first/middle/last piece, the acquire/release flag, the per-segment
   final_state, and independent cheating negative cases enter the contract. Output is no longer the only comparison.
5. **It solves the partial tail and cross-batch out-of-bounds**: valid rows, the tail-block mask, an empty sequence, and a predicated write-back become a uniform requirement.
   Padding is not used to cover an error.
6. **It solves a host-derived launch being disconnected from the evidence**: the static geometry envelope constrains the candidate's freedom. The resolved launch records
   this call's real grid/scalars. The actual execution can no longer tell a different story from the geometry in the evidence.
7. **It solves schedule cost being moved outside timing**: input-driven host work is forced into the candidate's time, and the input digest
   and the host wall time are recorded. KDA prepare's numbers are not taken for a direct comparison.
8. **It solves semantic drift caused by GPU/NPU each writing their own set**: the same restricted C99 native64 Host Program, workload, reference,
   cases, and evidence fields run through Metal and the NPU simulator. The backend is only responsible for execution and device facts.
9. **It solves shape overfitting and forged generality**: the canonical profile is used for performance. permuted/fresh are used for correctness.
   tune/unseen distributions are isolated. Outside exact dispatch there is still an independent fallback.
10. **It solves a simulation result impersonating a real capability**: the NPU produces only protocol/schedule simulation evidence. Before the Qingwei and Ascend real devices have acceptance,
    there is no NPU speedup or publication conclusion.

### 1.6 One unified abstraction, not three implementation paths

Only one set of semantics is implemented:

```text
OpSpec / WorkloadProfile
        │
        ▼
CandidateArtifact
  ├─ device source(s)
  ├─ host/tiling.json (existing linear) or host/tiling.c (restricted C99 native64 Host Program)
  └─ host/execution_geometry.json (static launch envelope)
        │
        ▼
Backend adapter
  ├─ Metal: real inputs + real workspace + real dispatch + real timing
  └─ NPU simulator: same Host Program/work-item/state protocol simulation; publication forbidden
        │
        ▼
EvaluationEvidence (semantic instance + workload + actual input + actual launch + host/device time)
```

KDA's range-cut/LPT, the candidate's own planner, and a pure device scheduler are all legal candidates under the same contract.
CAKE2's shape/TilingKey specialization is expressed by the existing exact shape portfolio. A second runtime path is not built.

### 1.7 What is explicitly not copied, and what is not promised to be solved

- CUDA's warp specialization, TMA, tcgen05, PTX instructions, and KDA's fixed-shape special cases are not copied. Metal/NPU
  reuse only the schedule and state semantics. Concrete instruction optimization still belongs to each backend's candidate.
- CAKE2's DSL router, CANN package, AscendC skills, or its performance numbers are not introduced. This plan is not an Ascend production
  backend connection.
- KDA prepare/launch is not compared directly in speed with ShapeForge end-to-end, and upstream numbers such as 1.334x are not treated as local evidence.
- NPU simulation is not used to answer real NPU instruction, ABI, capacity, timing, or performance questions. Those still need the corresponding real device and an independent phase.
- A Python AST interpreter inside the timing circle is not used, and loading an untrusted native library is not done in order to go faster. The Host Program uses
  restricted C99, and is compiled/loaded only inside the bounded worker (the old Wasm sandbox has been deleted). A build-time static precheck, an `nm`/`size`
  boundary check, a post-call pointer/span recheck, and the existing external watchdog together form the boundary.

---

## 2. A backend-neutral contract model

### 2.1 Separate three identities: semantics, workload, and the actual input

V2a put `cu_seqlens` directly into the instance fingerprint. That solved "different declared distributions cannot share evidence," but it still mixed "the declared
benchmark distribution" and "this run's runtime input" together. The new model separates them:

| Identity | Content | Use |
| --- | --- | --- |
| `semantic_instance_digest` | dtype, rank, static shape or capacity, tensor ABI, attrs, the numeric contract. **L1 also contains the canonical `cu_seqlens`** | Judge whether this is the same operator ABI. L1 also avoids same-total-shape distributions colliding in identity |
| `workload_profile_digest` | The declared canonical `seq_lens`, the profile id, usage, the case-domain version | The performance tier, exact dispatch, the fresh seed, the candidate coverage plan. A required identity of L2 |
| `evaluation_input_digest` | This call's actual `cu_seqlens` bytes, the case, the seed, and the necessary input identity. L2 also binds the declared workload profile (the scope is boundary bytes + form + profile, not a hash of the whole input content) | Replay, the Host Program cache, auditing what was actually run this time |

Rules:

- A fixed-shape instance adds no new key. The existing `semantic_instance_digest` is unchanged bit by bit.
- **L1 compatibility rule**: `SemanticInstanceV2.cu_seqlens` continues to mean the canonical segmentation of that size tier and stays in
  the fingerprint. The closed-set schema of `SemanticDomainPlan` is unchanged. So `[8,8]` and `[15,1]`, although the total shape is the same,
  are still different domain points.
- permuted/skewed/fresh and so on under the same L1 tier are **Evaluation Cases**, not new domain points. Their
  actual inputs are distinguished by `evaluation_input_digest`. The reference always reads the actual `inputs["cu_seqlens"]`.
- **L2 evolution rule**: a capacity tier declares only the max total/count. It is no longer bound to a single `seq_lens`. Its instance's
  `cu_seqlens=None`. The semantic digest binds only the capacity ABI. The concrete benchmark distribution is identified by
  `workload_profile_digest`. When a new domain document is needed, open an explicit version. Do not quietly change the L1 schema.
- Benchmark evidence must be bound to the canonical workload. Correctness evidence must also be able to audit the actual segmentation.
- An unseen profile and a tune profile are deduplicated by canonical `seq_lens` and are disjoint. The unseen key/master seed does not enter
  the candidate view.
- Two varlen performance observations must not be judged the same only by `total_tokens/num_seqs`.

### 2.2 `cu_seqlens` is a runtime input, not a candidate constant

Uniform constraints:

- **Static declaration and runtime input are layered**: OpSpec `sizes.<tier>.seq_lens` continues to require each segment to be a positive integer (≥1),
  keeping the existing `[0]` refusal rule. A zero-length sequence is allowed only when formed by runtime `cu_seqlens[s] == cu_seqlens[s+1]`,
  constructed by V1's `zero_length` case in `gen_inputs()`, and the whole batch has `total_tokens >= 1`.
- `cu_seqlens` is a one-dimensional integer input. The first stage uses `i32`, and explicitly checks `total_tokens <= INT32_MAX`.
  When a larger range is needed, open a separate int64 full-chain phase.
- The length is `num_seqs + 1`. The first item is 0, it is monotonically non-decreasing, and the last item equals this call's `total_tokens`.
- A sequence of length 0 is allowed (the whole batch has at least one token). Its output row is empty. `final_state` must equal that sequence's
  `initial_state`. Whether a zero length appears only in the canonical benchmark is decided by the profile. Correctness must cover it.
- The harness checks these invariants before host/device execution. The reference always reads the actual input. It cannot read another copy of the boundary
  in the instance in its place.
- When L2's `cu_seqlens` is allocated by max capacity, the unused region after `num_seqs+1` must be filled with the declared poison
  sentinel (not a convenient 0), and it additionally covers the out-of-bounds negative case of `cu_seqlens[num_seqs+1]` / prefetching the next item. The outer
  GuardedBuffer cannot replace the tail check inside the logical capacity.
- The candidate may read the declared canonical profile to choose a scheduling strategy, but it cannot assume correctness will give it only this one set of
  boundaries.

### 2.3 L1's OpSpec expression

Keep V2a's `sizes.<tier>.seq_lens` as the **canonical workload profile**, and add:

- `case_domain` declares segmentation cases such as canonical/permuted/skewed/chunk-boundary/zero-length;
- `gen_inputs(case, seed, instance)` may produce other legal segmentations of the same total/count by case;
- The derived `total_tokens/num_seqs/NSP1` are still compile-time constants of that tier, so L1 reuses the existing buffer ABI;
- `reference` computes segment by segment from the actual `inputs["cu_seqlens"]`;
- The statement shows the canonical profile for the candidate to make a schedule choice, and at the same time states that other legal segmentations will also be tested.

### 2.4 L2's logical / resolved / capacity model

In the unified Capacity + Resolved concept model, L1 is the special case `resolved_total_tokens == capacity_total_tokens`
and `resolved_num_seqs == capacity_num_seqs`. This equality is conceptual; it does not make an L1 tier declare `capacity`. Dyn-0 does not need a dynamic geometry. Dyn-1 is an optional optimization.
L2 then opens total/count. It no longer treats `total_tokens/num_seqs` only as compile-time constants:

- **capacity shape**: `capacity.{total_tokens,num_seqs}`, used for buffer/workspace allocation and the launch envelope.
  That tier's `SemanticInstanceV2.cu_seqlens=None`. Semantic identity is no longer bound to some canonical segmentation;
- **resolved shape**: the actual total/count obtained this time from the input tensor shape and `cu_seqlens`. The concrete benchmark
  distribution is identified separately by `workload_profile_digest`;
- **logical shape**: the valid region used by the reference and the result comparison;
- `TensorBinding`, the ABI span, the Metal buffer, the workspace span, and the correctness shape check each state which set they use;
- The padding region of output must be checked by an independent guard/poison rule. An out-of-bounds write cannot be covered by a "ragged comparison";
- **The dispatch subject is still the capacity instance**: resolved total/count enter only `evaluation_input_digest` and
  `LaunchGeometry`/evaluation evidence. They do not enter the existing finite-domain guard directly. If variants are later split again by a resolved interval,
  a separate interval guard and overlap analysis must be opened. The domain model is not quietly swapped in V5.
- **The logical comparison checklist**: `gen_inputs` fills poison in the unused region of the capacity buffer. The reference computes only the sequences covered by cu.
  Compare the logical prefix of output and `final_state[:num_seqs]`, and assert that unused padding is still poison.
  An empty batch (total_tokens=0) is not accepted. Only an empty sequence is accepted. An L2 benchmark rotates multiple resolved batches in declared case order and records `benchmark_batches`; fixed/L1 still measure the first case.
  A mixture of different resolved shapes is not comparable with a single-shape baseline, so `benchmark.speedup_withheld` is retained by contract (see §8 V5).

---

## 3. A backend-neutral Host Program: restricted C99 / native64 bounded worker

The current authoritative details are in `docs/架构/native-host-program-ABI.md`. This section keeps only the contract directly related to the varlen overview.

### 3.1 Delivery form and candidate freedom

One and only one host entry is allowed: `host/tiling.json` (the existing linear form, semantics unchanged) or `host/tiling.c`
(a restricted C99 Host Program). `host/execution_geometry.json` is still the only geometry declaration. The C source belongs to the candidate.
The candidate itself chooses loops, a heap, binary search, a cost model, LPT/range-cut, or another planner. The harness does not build in a KDA
algorithm, and it does not introduce a tiling registry queried by task name.

### 3.2 A strongly typed native64 ABI

The candidate entry stays:

```c
int32_t host_tiling(const SfHostInputs *inputs,
                    const SfHostShapes *shapes,
                    const SfHostTarget *target,
                    SfHostWorkspaces *workspaces,
                    SfHostResolved *resolved);
```

`host_contract.h` is generated from OpSpec/ABI. The C compiler owns the struct's natural alignment and the 64-bit pointer layout. Python does not compute
`sizeof/offsetof`, and it does not mistake five different sub-structs for the same ABI address. The worker calls the parameterless
`sf_native_invoke()`. C internally passes the five sub-structs. Input/workspace addresses, spans, shape/target, and
metadata all interact through the generated `sf_native_*` accessors. The candidate is not allowed to call these internal entries.

- A small tensor is mapped directly to an independent native region, with a strongly typed pointer and guards before and after;
- A large input has only `id/numel/elem_nbytes`, and is read on demand with
  `sf_input_read_i32/u32/f32/u16(id, elem_off, (uintptr_t)dst, count)`;
- fp16/bf16 continue to be a `uint16_t` raw-bit ABI. They are not silently converted;
- Each workspace has only one contiguous valid span. `offset/count` are in elements and satisfy capacity;
- host/device_zero/poison are three mutually exclusive states. Only the valid span is submitted. An unwritten tail is not initialized in full by max-capacity.

### 3.3 The bounded worker and the binary boundary

The candidate `.dylib` is compiled, loaded, and executed only inside the bounded v2 worker. The control machine does not `CDLL` and does not receive a native
pointer. `tcenv host-probe` also takes an independent bounded probe worker. A candidate segfault returns crash. Runaway is
killed by an external deadline. native is not a memory sandbox. It cannot be claimed that the guard replaces process isolation.

The restricted C99 precheck refuses libc/process/file/network, inline assembly, function pointers, host imports, and
an internal `sf_native_*` entry. Although a macOS dylib needs to link `libSystem`, the final `nm` check still requires:

- Unresolved host symbols are zero, to prevent calling an ambient API by going around the text blacklist;
- Exports are only the harness's `sf_native_*` functions. The candidate cannot add a custom escape export;
- The `__DATA` static storage of `size -m` must not exceed the contract `memory_budget_bytes`. Otherwise it is refused before load.

### 3.4 The call, the check, and the atomic submit

Each call resets the span/guard, writes shape/target, copies fresh mapped inputs, and then executes the candidate. Collection is entered only on a return of
0. Before collection, every input/workspace pointer, capacity, elem_nbytes, shape, target,
metadata-only input, guard, and read-only content is rechecked. Any non-0, illegal span, contract rewrite, guard hit,
crash/timeout discards every span/resolved scalar. A partial write into the real Metal workspace is not allowed.

### 3.5 Build identity and evidence

- `program_sha256`: the candidate `host/tiling.c`;
- `assembled_host_sha256`: **the actual complete C compilation unit**, including the generated ABI, the candidate, and the worker support code after the candidate;
- `native_sha256`: the actual `.dylib` bytes. A rebuild in another process must be identical byte by byte;
- `execution_backend=native-c99`. compiler/platform/used workspaces/memory budget enter the descriptor;
- The `.dylib` does not enter Schema-4 entries, and it is not quietly stuffed into `BuildOutcome.payloads`.

Metal HostRunEvidence is `tcenv.hostprogram.run.2`. It records `native_module_digest`,
`native_wall_ns`, the actual reads/spans, input dependence, E2E timing, and a typed error. Host work is always
`input_dependent=true + preprocesses_inputs=true + inside_timing=true`. It cannot learn from KDA and put prepare
outside the timing. device-only time is only a diagnosis. Publication still uses the original fresh confirmation and the E2E predicate.

### 3.6 Consistency of Metal and the NPU

The Metal and NPU simulator reuse the same native C99 semantics: the same target compares every span/reads/resolved.
A different target compares the full item set, unique claims, and semantic dependence edges. core/grid may differ. The NPU continues
`simulated=true/publication_allowed=false`. It does not constitute real-device evidence.

The current CPU/protocol/NPU simulation and the real Metal recheck have all passed. The pack closure's file count and digest come from `tests/support/live_anchors.json`.
`native_abi.py` and V5's `taskcontract/runtime_shape.py` are both in it. P2-F is finished. The historical start-surface
anchor still refuses drift. The old Wasm
runtime/toolchain/probe, the Wasm32 renderer, and the `wasmtime` dependency have been deleted. The Wasm content under the later V3 heading
is only a historical acceptance record.

---

## 4. Device and execution-geometry capability

### 4.1 Dyn-0 by default, Dyn-1 optional: do not make every candidate pass a dynamic geometry first

The existing `resolve_geometry()` evaluates grid/active/scalars into static integers before the build, when there is no input.
`MetalV2Runtime._bind()` binds only active stages. `selection_parity()` again requires the actual dispatch to equal the static
active set character by character. A dynamic grid/stage skip does need a new mechanism, but it is not a prerequisite of varlen correctness.

#### Dyn-0: static geometry + runtime data (the default)

- The grid and the stage dispatch stay static. The existing compile, binding, and static parity are completely unchanged;
- An extra TG returns immediately after reading `item_count`. In a case that needs no handoff, the corresponding stage is dispatched as usual but idles after reading the scalar/
  workspace gate;
- The device may read the item count/flags directly from the workspace. A runtime scalar binding does not have to be introduced;
- Use it first to finish the correctness evidence of arbitrary segmentation, partial tail, per-segment final_state, and multi-stage handoff,
  without depending on Wasm/lld, and without changing the existing `selection_parity`.

#### Dyn-1: `ResolvedEnvelope` + a per-case `LaunchGeometry` (an optional optimization)

It is enabled only when the empty TG/empty stage overhead measured at real scale is worth optimizing, and the geometry explicitly declares `dyn_level=1`:

- At build time, every `possible_stages` is checked for name, resources, `max_grid`, the legal domain of runtime scalars, and `when`,
  and enters the artifact-set digest. Compile and `bind_stage_arguments` are all finished. Possible coverage does not replace
  the output coverage of each launch.
- A separate `runtime_scalars: [{name, dtype, min, max}]` is added. **It is not mixed with the build-time static `derived_scalars`**.
  A stage declares which runtime scalars it uses. At bind time the kernel's `constant int/uint` parameters are checked by name.
- Dynamic is allowed only for the grid and stage-active. `threads/threadgroup_bytes` are always static. Each stage explicitly gives
  `max_grid`. At runtime only `resolved_grid <= max_grid` is checked. An interval proof containing dynamic expressions is not done.
- After each Host Program, `LaunchGeometry` is obtained from `ResolvedEnvelope + HostResolved + resolved shape`.
  The result-tensor write bitmask is checked. An inactive stage has zero dispatch. BufferArg slots are prebuilt. Only the runtime
  scalar bytes are updated.
- Each case/trial uses a new parity:
  `observed_dispatch == evaluate_launch(envelope, host_run.resolved)`, and the envelope ceiling is checked again.
  The old static parity behavior is unchanged. A provider error, an inactive stage executing, a missing stage, or grid drift are all mismatches.

Dyn-0 and Dyn-1 coexist for the long term, declared by the candidate in the geometry. Dyn-1 is done only when measurement proves the empty TG/empty stage cost is significant.
The threshold is frozen after the real-scale measurement. "A single-digit percentage" or a fixed 5% is not declared in advance. If L2 adopts Dyn-1, it only opens
resolved total/count down to below capacity, reusing the same two-layer geometry and evidence.

### 4.2 Work items and the storage hierarchy

The contract does not prescribe the bit layout of an item, but the candidate must be able to express:

- token offset, valid rows, sequence/head, first/last, handoff source/destination;
- the per-core item count and the actual work-list digest;
- a small item table copied into fixed-capacity threadgroup/UB/L1. A large table stays in the global workspace;
- fixed-capacity scratch + a runtime count, rather than an uncontrolled dynamic threadgroup parameter;
- in-chunk accumulated log-decay, a partial-tail mask, and a predicated output.

**The workspace must give a capacity formula in OpSpec. It cannot wait until V3 to discover there is no resource**:

- `work_items <= num_ctas * max_items_per_cta * 2` (u32, a double-word item);
- `item_counts = num_ctas` (i32), `handoff_flags >= num_ctas+1` (i32);
- `handoff_slots <= min(the actual number of split boundaries, MAX_HANDOFF_SLOTS)`, `handoff_bytes = slots*D*D*dtype_size`;
- Every capacity enters the ABI and the evidence. The Host Program writes only the valid span. `V2ArgSet` allocates once by the union of the workspaces of possible stages.
  A workspace that is completely impossible to use is not allocated. The per-case active set only decides dispatch.
  It must never allocate temporarily during timing.
- The existing `log_decay_tab` is about 384 MiB at T=8192, H=96, D=128. It can only be
  scratch "after the candidate chooses to use it." It cannot be allocated/cleared unconditionally because OpSpec declared it. work_items/handoff must also be budgeted by the explicit formula above.
  A same-scale intermediate table must not be copied again by default at real scale.

**The capacity formula and allocation range frozen by V2 Dyn-0** (`tasks/varlen_kda/opspec.json`, `MAX_SPLIT_PER_CHAIN = 3`):

| workspace | dtype / dims | Capacity formula | Use |
| --- | --- | --- | --- |
| `work_items` | u32 `[num_ctas, 2]` | `num_ctas = num_seqs*H*MAX_SPLIT_PER_CHAIN` | A double-word work item (the boundary and the bit layout are decided by the candidate) |
| `item_counts` | i32 `[num_ctas]` | same as above | The runtime item count. An extra TG exits after reading it |
| `handoff_flags` | i32 `[num_seqs*H*4]` | `>= num_ctas + 1` | ready/consumed flags (the values are decided by the candidate) |
| `handoff_states` | fp32 `[slots, D, D]` | `slots = num_seqs*H*(MAX_SPLIT_PER_CHAIN-1)`, `handoff_bytes = slots*D*D*4` | The final state between the first/middle/last pieces |
| `token_stats` | fp32 `[total_tokens, H, 3]` | `total_tokens*H*3*4` bytes | The preprocess table: `|q|^2`, `|k|^2`, `sigmoid(beta)` |
| `log_decay_tab` | fp32 `[total_tokens, H, D]` | `total_tokens*H*D*4` bytes | An optional log-decay table (384 MiB at V6 scale) |

- `MAX_SPLIT_PER_CHAIN = 3` is **a declared storage ceiling**, not a split algorithm prescribed by the harness: the candidate may, inside the capacity,
  choose any piece division or not split at all. An implementation that stores D×D by 64-token chunks will exceed the declared handoff capacity
  and be refused at `workspace_size_problems`/ABI, rather than quietly eating hundreds of MB.
- The allocation range is **the union of all possible stages (including stages whose `when` is false)**, computed before any dispatch.
  A workspace bound by no stage is not allocated, and its correctness fill is also skipped (a naive candidate no longer pays for the 384 MiB
  `log_decay_tab`). The zero policy of the same workspace must be unique across possible stages. The per-case active
  set only decides dispatch. It never triggers allocation during timing.

### 4.3 State handoff and synchronization: multi-stage first

The candidate may choose:

1. One CTA/one core handles the whole `(sequence, head)`;
2. A persistent work list, whole-chain LPT;
3. **A long-chain split + multi-stage/two-launch handoff (Metal's preference)**: between stages, the Metal serial encoder and
   `memoryBarrierWithScope_(MTLBarrierScopeBuffers)` establish a real completion order, and two forms are distinguished:
   - **Preprocess + sequential chain (the correctness baseline)**: stage 1 computes the per-token norm/log-decay/beta table. Stage 2
     has one TG per `(seq, head)` recurring in order. It proves multi-stage preprocess and segmented semantics. **It does not impersonate cross-piece handoff**.
   - **Real piece handoff**: stage 0 plans the pieces. Stages 1/2/3 handle the first/middle/last piece. The initial value of a middle/last piece
     comes from `handoff_states`, managed by the ready/consumed protocol of `handoff_flags`. The last piece writes
     output/final_state. The number of split boundaries of each chain is limited by `MAX_SPLIT_PER_CHAIN`. The handoff slot count and bytes
     enter capacity by the §4.2 formula. An unbounded `D×D` state per chunk is not allowed.
4. A tree reduction or an atomic accumulation with no cross-TG dependence;
5. A pure device scheduler or another algorithm.

**Metal does not take a cross-threadgroup spin-wait inside a single Launch as the general or main acceptance path**. Apple GPU has no portable
CUDA-style cross-TG forward progress and physical-residency guarantee. A consumer may occupy the hardware while the producer has not yet been scheduled. An external watchdog
can only terminate a hang. It cannot prove safety. If that experimental path must be kept in the future, there must be separate forward-progress evidence for the concrete target,
a consumer-first/residency pressure test, and an independent publication authorization. The default candidate and the fallback do not use it.

The NPU's CrossCore path must also be proved by the target's synchronization semantics and an adversarial schedule simulation. CUDA's acquire/
release spin cannot be mapped across directly. On every path, `final_state` is always accepted at the contract dtype and the per-segment final value. If an intermediate
handoff uses bf16/fp16, it can only be a candidate numeric path, judged by the existing tolerances + scaled_error.

---

## 5. Correctness, cheating negative cases, and the performance convention

### 5.1 Segmentation cases that must be tested

Each varlen task covers at least:

- `canonical`: the declared fixed/mixed/uniform distribution;
- `permuted`: the same total/count, with the length order changed;
- `skewed`: the same total/count, one long sequence + several extremely short sequences;
- `all_unaligned_primes`: all-prime short sequences (1, 3, 5, 7, 13, 17, 67, 131…), with several
  partial tails next to each other, checking pointer offsets, log-decay reset, and a shifted mask;
- `max_handoff_stress`: one sequence of length `T-(num_seqs-1)`, and the rest all 1, triggering both an over-long chain split and
  a gathering of extremely short fragments, covering the LPT/range-cut switch and the worst handoff;
- `chunk_boundary`: 1, BT−1, BT, BT+1, 2BT±1, covering the partial tail;
- `zero_length`: an empty sequence has an empty output and a final state equal to the initial state;
- `single_sequence`: a single-segment full-length degeneration — a single-segment tier is itself. A multi-segment tier is implemented as "one non-empty sequence carries the whole batch + the rest
  empty sequences," keeping that tier's total/count;
- `fresh_distribution`: a legal segmentation derived from a fresh seed, disjoint from tune.

Each case carries a realization in the report (`exact/partial/not_constructible/deviates/unclassified`,
including the actual segments and the unimplemented items): a shape that tier's total/count cannot hold (a multi-segment case of a single-segment tier, the `permuted` order of a uniform tier,
an all-prime segmentation that does not exist) is recorded as `partial`/`not_constructible`. A layout that could have been implemented but was not
(a fake `permuted` of a non-uniform canonical, a `chunk_boundary` in which none of the declared BT targets appear) is recorded as
`deviates`. The `missing` of `partial` only means **this segmentation did not implement it**. It does not mean that tier cannot carry it (another
legal segmentation of the same total/count might implement it). None of the above **counts as complete coverage of that case**.

`initial_state` must differ per sequence and be non-zero, so a state that crossed segments can be recognized. The reference always computes independently
by the actual `cu_seqlens`. Both output and final_state are compared.

### 5.2 Candidates that must be refused

- Hard-coding the canonical boundary. permuted/fresh cases should fail;
- Completely ignoring `cu_seqlens`, treating the whole pack as one sequence;
- Dropping `initial_state`, or continuing from a zero state;
- output correct but `final_state` wrong (an independent negative case, proving the final state is really compared);
- After the head piece writes the handoff, the continuation starts from initial/zero;
- The handoff flag is not cleared / an old flag causes the previous round's state to be read;
- An invalid row of a partial tail changes state or writes output;
- An empty sequence wrongly advances state;
- State is shared across sequences / across heads;
- Depending on a workspace initial zero that was not declared zero. The poison trial should fail;
- The host writes out of bounds, reads an undeclared input, the resolved grid exceeds the envelope, or input-dependent host work is moved outside timing;
- Prefetching `cu_seqlens[num_seqs+1]` out of bounds, or reading the L2 capacity tail sentinel;
- Under a finite core slot, consumer-first forms a wait cycle, or an NPU unaligned DMA write-back steps on the next sequence.

**The actual coverage of V2 Dyn-0** (the V1 negative cases of `tests/backends/metal/test_varlen_gpu.py` are kept unchanged.
`test_varlen_dyn0_gpu.py` adds the new items):

- Real Metal: an empty sequence advancing state, a partial tail rounding up into the next sequence (one for each of the two fixtures), state shared across heads,
  the work list writing the declared capacity (the guard judges unsafe), consumer-before-producer (two fixtures),
  a continuation starting from initial_state / a zero state, the producer not publishing, the consumer not clearing the flag, a handoff
  slot shared across chains, depending on an uninitialized flag (the poison trial), and V1's hard-coded canonical / dropped `initial_state` /
  wrong `final_state`.
- NPU simulation: a finite core + a consumer-first wait cycle, an unaligned DMA stomp, and scratch over budget are all reported as defects explicitly by the simulator.
  They are not real-Metal evidence.
- **Host Program negative cases added by V3 (real Metal)**: the host returns non-0 (incorrect, no partial span),
  the span exceeds capacity (incorrect), the plan does not cover the segmentation (incorrect/unsafe), a workspace bound by no stage is referenced
  (envelope refusal), a host write and device_zero on the same block (envelope refusal), a dangerous `#include`
  (refused by the projection-time precheck), input-dependent host work falsely reported as outside timing (build refusal, the report is
  `compile_error`). These are in `tests/backends/metal/test_varlen_hostprogram_gpu.py`.
- **Still not constructed in this phase**: the L2 capacity tail sentinel and the out-of-bounds prefetch of `cu_seqlens[num_seqs+1]` (they need V5's
  capacity buffer and poison tail. L1's `cu_seqlens` is an ordinary input. An out-of-bounds read lands in the guard region and cannot be a test of
  "reading data outside the declaration"). "resolved grid exceeds the envelope" belongs to Dyn-1 (V4). Dyn-0 is replaced by static launch
  resolution and the ABI ceiling, already pinned in `tests/backends/metal/test_varlen_workspace.py` as "there are no
  runtime_scalars/LaunchGeometry."

### 5.3 Performance and publication

- fixed/mixed/uniform are each timed independently and each pass the 1.10 gate independently. A geomean cannot hide a regression of one tier.
- Candidate time includes the input-driven Host Program, the valid-span write, the declared workspace clear, every stage, and
  the handoff. The baseline must use the same input, the same output/final_state responsibility, and the same measurement boundary.
- `host_tiling_wall_ns`, `device_kernel_ns`, `end_to_end_wall_ns`, and `timing_mode` are recorded together for diagnosis.
  **Publication still uses only the same E2E wall and the unique publication predicate**. A device-only pass cannot cover an E2E regression.
  A host-overhead budget can only be a diagnosis/feedback inside the target strategy. It cannot become a side publication gate.
- serial and a future ring-buffer overlap are different measurement modes. They must be declared in advance and produce evidence separately. The candidate and the baseline
  use the same mode. The more favorable one cannot be chosen after seeing the result.
- `specialized_hit_speedup` counts only generated variants. `effective_end_to_end_speedup` includes a real fallback.
- KDA's prepare/launch numbers can only be an algorithm reference. They cannot be compared directly with our end-to-end numbers.
- A naive single-thread kernel of `float state[D*D]` is only a correctness reference. Real performance acceptance uses D=128, H=64/96, and
  the KDA fixed/mixed/uniform scale. Scalability cannot be inferred from small-tier correctness.
- NPU simulation only proves protocol/dataflow/schedule identity. It does not produce NPU time, speedup, confirmed, catalog, or a publication conclusion.

---

## 6. The Metal landing plan

### 6.1 Runtime wiring

- `tcenv/backends/metal/v2_runtime.py`: native64 Host Program execution (`MetalHostProgram`), the declared input view, the workspace valid-span write, host run evidence, resolved scalar/stage-active binding. The timing count is `host_native_calls`.
- `tcenv/taskcontract/portfolio_runner.py`: the lifecycle is derived from whether the plan reads inputs. It no longer always writes
  `input_dependent=false`. An input-driven plan is forced into timing.
- `V2ArgSet`: a read-only input snapshot, workspace capacity/valid span, and the actual write digest. L2's `cu_seqlens`
  unused tail is filled with the poison sentinel. Inputs staying immutable and the guard continue to be checked.
- Metal stage binding: Dyn-0 keeps the existing static active-stage binding. Only Dyn-1 compiles/reflection-binds every
  `possible_stages` of the envelope once. Static threadgroup capacity + a runtime item count. A runtime scalar
  takes only a 4/8-byte integer parameter bound by name. A host pointer is not bound. A dynamic `when` decides the stage-active
  set of each case and does output coverage case by case.
- Metal synchronization: between stages, the existing serial encoder + `memoryBarrierWithScope_(MTLBarrierScopeBuffers)` is used.
  A cross-TG spin-wait is not the acceptance or the default implementation.
- Timing implementation: the rotation-set parameter slots are prebuilt. Read-only inputs are restored only once. Host-written and device-zeroed workspaces
  are separated, avoiding a zero-fill double CommandBuffer and rebuilding `stage_args` every round.

### 6.2 Metal vertical-slice candidates

Keep the V2a naive `known_good.metal` as the simplest correctness candidate, and provide two classes of **candidate-owned** fixtures by Dyn level:

**Dyn-0 (done first, not depending on Wasm/lld) — implemented and accepted (see §8 V2)**:

- Static grid/stage/parity. The device builds the work list from `cu_seqlens`. Extra TGs/stages exit after reading the count;
- Stage 1 preprocesses per-token norm/log-decay/beta. Stage 2 has one TG per `(seq, head)` recurring in order, proving
  multi-stage preprocess, partial tail, and per-segment final_state;
- There is also a real piece-handoff fixture: stage 1 stores the local final state, stage 2 consumes in order,
  `MAX_SPLIT_PER_CHAIN` and handoff bytes match the §4.2 formula. It must not depend on a same-launch spin;
- A threadgroup cache of a small item table and a global fallback of an oversized table;
- The output/final_state differential against the naive oracle, and every negative case of §5.2.

The two fixtures are **candidate-owned** fixed source under `tests/support/golden/metal/varlen/`. They are not harness rules:

| fixture | Form | What it proves | What it does not claim |
| --- | --- | --- | --- |
| `prep_chain.metal` | Stage 1 preprocesses + builds the work list. Stage 2 has one TG per `(seq,head)` recurring in order | Multi-stage preprocess, partial tail, per-segment final state, the work list, threadgroup cache/global fallback | **Not** cross-piece handoff: the whole chain stays in the same TG |
| `piece_handoff.metal` | Stage 0 plans the pieces. Stages 1/2/3 handle the first/middle/last piece. `handoff_states` + ready/consumed flags | Real cross-stage state transfer, the state source of the first/middle/last piece, flag publish/clear and the postcondition, bounded handoff storage | **Does not claim** this is KDA's optimal split, and does not claim performance |

Both use only workspaces declared by OpSpec. Fixture B does not bind `log_decay_tab`/`token_stats`, so those
workspaces do not appear in `workspace_bytes` in the evidence (the allocation range is the possible-stage union, see §4.2).

**C99 native64 Host Program (afterward; Wasm was only the implementation of that time)**:

- The host planner covers range-cut, LPT, and handoff cost, reusing Dyn-0's device kernel and static parity;
- Only when Dyn-1 is enabled are a positive case of resolved scalars controlling the active core/handoff stage, and a negative case that an inactive stage
  must not execute, added.

These fixtures prove the mechanism can be expressed. They are not a standard algorithm the harness specifies for every varlen task. Preprocess + sequential chain and
real piece handoff cannot impersonate each other.

---

## 7. The NPU simulation landing plan

### 7.1 Reuse, rather than writing another set

The NPU simulator uses the same:

- OpSpec/WorkloadProfile/case generation and the fp64 reference;
- The same restricted C99 native64 Host Program and input/workspace checks;
- The work list, item count, resolved scalar, resolved launch, and evidence identity;
- LPT/range-cut/handoff/tail/zero-length negative cases.

The simulator maps work items onto simulated cores, maps fixed-capacity threadgroup scratch to simulated UB/L1, and maps flag
state transitions and handoff dependence to an explicit event graph. A backend-neutral Python reference executor may be used to verify the schedule result, but
**MSL must not be executed in order to claim the NPU kernel is correct**.

The simulator implemented by V2 is in `tests/support/npu_sim/varlen_worklist.py` (the test composition root only. The production package does not import it).
Acceptance is in `tests/shared/test_varlen_npu_sim.py`. V3's same-module parity is in
`tests/shared/test_hostprogram_npu_parity.py`. V2's parity is a differential between two **independent** Python paths: `metal_device_plan()` (a line-by-line transcription of the planning stage of `piece_handoff.metal`) and
`npu_host_plan()` (another implementation of prefix sums + accumulated piece size), output respectively by `metal_adapter()` (a static
grid, one TG slot per item) and `npu_adapter()` (host-neutral planning + finite-core scheduling). Under the same
`HostTarget` stub, the **work-list bytes and dependence edges** of the two are required to agree, and **each side** satisfies "each item is
claimed exactly once." **Core allocation (the claim map) and launch geometry are not compared, and they are not required to be equal** — under the same set of target parameters
Metal's static grid slot count and the stub's core count are different to begin with (measured 18 vs 64), and the slot-to-item mapping also differs.
Parity itself also has negative controls (byte swap, a single-bit flip, a dropped edge, a changed max_split, a repeated claim, an item unclaimed) proving it
really catches drift, rather than comparing the same function. **Current parity runs the same native64 dylib** (`tests/shared/test_hostprogram_npu_parity.py`, `NativeHostRuntime`): the same build, under the two HostTarget views `METAL_STUB`/`NPU_STUB`, has valid spans and resolved scalars identical byte by byte, and they agree with the work-list bytes of the two adapters. After switching to an 18-core Metal-like and a 64-core NPU-like target, the full item set, "each item claimed by exactly one core," and the dependence edges are still equivalent. The claim map/grid are not compared. Historical V3 once used a Wasm module for the same comparison. That toolchain has been deleted. This verification only proves protocol/dataflow identity.
It does not produce NPU time or a publication conclusion.

The event graph cannot execute only in an order favorable to an ideal topological sort:

- **Adversarial Core Scheduler**: among finite core slots, deliberately schedule the consumer that carries `wait_flag` first. Inject
  consumer-first, producer reverse order, and a full set of waiters, and detect wait cycles, deadlocks, and livelocks. Proving only "sequential execution happens
  to pass" does not count as passing.
- **Alignment Clobber Check**: simulate the write-back by the DMA alignment granularity declared by the target (for example 32B/512B. Do not treat one number as a universal
  fact of every NPU). If an unaligned partial tail does not declare a masked write or a read-modify-write policy,
  it must be judged that it may cover the start of the next TND sequence. GPU per-thread predicate semantics cannot replace NPU DMA semantics.

**Parity has two layers**: V2 has implemented the first layer — when the input is the same `HostTarget` stub, the **work-list bytes and dependence edges** given by the two independent planners
(`metal_device_plan`/`npu_host_plan`) must agree, and **each side**
claims each item exactly once. Core allocation (the claim map) and launch geometry are target-specific. They are not in the comparison range,
and they are not required to be equal. **The current second layer is the same native64 dylib** (`tests/shared/test_hostprogram_npu_parity.py`) — the valid span and resolved scalars of the same module on the two adapters agree byte by byte. When each uses its real target core count, it is likewise
required only that the full item set is the same, each item is claimed by exactly one core, and the dependence edges are equivalent. `num_ctas`, the grid, or the core allocation are not required to be
the same.

### 7.2 Evidence and the capability boundary

Every NPU report is fixed:

```json
{
  "simulated": true,
  "publication_allowed": false,
  "measurement_kind": "simulated",
  "evidence_scope": "host-plan/work-list/state-protocol only"
}
```

- No NPU latency/speedup is generated. It does not enter fresh confirmation, publication, or catalog/brief.
- The Qingwei real target/toolchain/ABI/profiler is not connected. NPU-P0 continues blocked.
- Ascend CAKE2/CANNBot provide only a design reference. If a real Ascend backend is needed in the future, a separate phase must be opened, providing a real
  target, device, compiler, ABI, timing, and independent acceptance. It is not claimed in advance in this plan.

---

## 8. Phased construction and acceptance

### V0: contract correction and a compatibility baseline (done first, CPU)

**Status: implementation, the CPU regression, and the later P2 re-record are all finished.** This phase landed independently first. It was not mixed with V1's case generation/
input digest into one acceptance.

Repair the problems found by the V2a review:

1. `_validate_size` is shared by v1/v2. v1 must not be allowed to accept `seq_lens`. The derived-symbol exemption takes effect only for a v2 varlen tier.
   A missing symbol of an ordinary fixed tier must report `OpSpecError` at validation time. It cannot be delayed into a `KeyError`.
2. A varlen problem must declare a `cu_seqlens` input that matches the contract. Derived symbols still need to be declared and satisfy min. Check i32 overflow.
   Mixing fixed/varlen tiers of the same problem must be defined explicitly, otherwise refuse.
3. The statement no longer prints a nonexistent state contract for a varlen_scale that has no `initial_state/final_state`.
4. The fingerprint test isolates the `cu_seqlens` field with the same `opspec_digest`, rather than passing only indirectly through different opspec documents.
5. The reference document no longer calls the token-by-token oracle chunked, and no longer calls the tensor input `scale` an attr.

Acceptance: the v1 archive refuses `seq_lens`. Fixed-tier identity is unchanged. An illegal varlen ABI is entirely a typed refusal.
`tests/shared/test_opspec_{v2,varlen}.py` and document integrity pass.

### V1: L1 any legal segmentation and three identities (CPU + GPU acceptance authorized separately)

**Status: finished (CPU + real Metal).** The main session independently ran the V1 targeted CPU **469 passed**,
Metal GPU **11/11 passed**, and the necessary non-GPU regression **68 passed**. P2 evidence has been re-recorded by the new task-pack digest:
14 domain instances, 0 timing-blocked, P2's three files **36 passed**. The flow's final exit 1 is
a schema close-out error of the reviewer emitting an extra `_warning:null`. It is not an implementation failure.

`code_import_closure` moved forward because this phase added `tcenv/taskcontract/varlen.py` and changed
`reference.py`/`contract_errors.py`/`opspec/v2.py`/`evaluate.py`. P2 was re-recorded as agreed.
Evidence was not relaxed or forged. `tcenv/taskcontract/varlen_cases.py` (realization classification) belongs to the backend/evidence surface.
It is not inside the pack closure. The runtime check on the pack side is still only `varlen.py`.

Landing points (corresponding item by item to the text below):

- Case generation is in each of the two problems' own `reference.py::gen_inputs` (the reference boundary forbids importing the repository/a relative sibling.
  A `tasks/`-level helper also cannot enter the pack, so the two planners are implemented independently. The shared contract is
  the same set of assertions run on both problems by `tests/shared/test_varlen_cases.py`). `varlen_scale` adds a golden-only
  `single` tier, so `single_sequence` is really constructible on that problem. A multi-segment tier's `single_sequence` is implemented as "one non-empty
  sequence + several empty sequences" (total/count are not changed. An empty sequence is a legal runtime fact). It is not a canonical replay.
- **An auditable coverage convention**: the harness's `tcenv/taskcontract/varlen_cases.py` independently judges from the actual segmentation what each case
  implemented. The closed set is `exact/partial/not_constructible/deviates/unclassified`, and it records the actual
  `segments` and the property faces that were implemented/missing.
  - A single-segment tier has only one legal segmentation. Its 7 multi-segment cases are recorded as `not_constructible`.
  - When a small tier cannot hold the whole set of BT targets, `chunk_boundary` is recorded as `partial` and lists, item by item, the BT combinations this time did not implement
    (`missing` does not mean that tier cannot carry it: for example `(7,9)` of total=16/count=2 is equally legal).
  - BT targets are accounted by **the actual full set of segments** (including the last-segment remainder). When the last segment is exactly `BT`/`BT+1`/`2BT+1`, it is an implemented
    target. `exact` is recorded only when all six targets appear. A layout in which no target appears (such as `(2,2)`; `(1,3)` of the same tier can implement it)
    is recorded as `deviates` rather than `not_constructible`.
  - An all-1 tier of `total_tokens === num_seqs` has no second positive-length segmentation.
    `permuted`/`fresh`/`skewed`/`primes`/`handoff` are recorded as `not_constructible` rather than `deviates`
    (`chunk` is the exception: the segmentation really contains the target 1, recorded as `partial`).
  - When `total_tokens === 2 * num_seqs`, the long segment and the 2-token fragment have the same length (`[2,2]`/`[2,2,2]`). That does not constitute skew:
    the planner constructs a real skew such as `[3,1]`/`[4,1,1]` and records `partial` (missing the 2-token fragment). `exact` is possible only when the long segment is strictly longer than
    2. handoff is also `exact` only when there is a chain longer than a 1-token fragment.
  - An all-prime segmentation that does not exist is returned by the planner to that tier's public distribution (it does not abort the whole correctness bare, and it does not impersonate with a non-prime),
    and then the harness's independent search judges `not_constructible`.
  - Each case's realization enters the correctness report, aggregated in `correctness.coverage.case_coverage`.
    `partial`/`not_constructible` **do not count as complete coverage of that case**.
- Runtime boundary checks belong to the harness: the first 0, monotonically non-decreasing, the last total, the length, i32, and
  total>=1 of `tcenv/taskcontract/varlen.py`, through the same funnel of `ReferenceModule.generate/.execute`. The task's generator cannot prove itself. `offsets`
  always returns "unreadable" for an illegal boundary such as two-dimensional/nested/NaN/Inf (it does not throw a bare exception), and the cu check runs
  **before** the general mapping check, so a length/rank/dtype error is `varlen_contract_invalid`. The closed-set check of the other tensors is unchanged.
  Each segment of static `seq_lens` >= 1 is still the responsibility of `_validate_size`. Zero length comes only from runtime cu.
- Three identities: `SemanticInstanceV2.cu_seqlens` is still the canonical distribution and stays in the fingerprint (no new domain
  point is added). `portfolio/domain.py::evaluation_input_digest` binds case + seed + the actual cu bytes +
  the input-tensor identity, and is written into correctness's `input_sha256` for replay. That field of a fixed-shape instance stays an empty string.
- A varlen problem's `cases.names` must cover the case domain of §5.1 and `canonical` is first (L1's benchmark uses the first
  case. L2's benchmark rotates **several** resolved batches in the declared order, see §8 V5. It never runs only the full-
  capacity point of the first case). This is the harness's check of the lower bound. A problem may append cases.

- Implement the correctness cases of §2.1–2.3 and §5.1/5.2;
- The canonical profile is used for benchmark. permuted/skewed/fresh are used for correctness;
- L1 keeps the canonical `cu_seqlens` in SemanticInstanceV2/fingerprint/SemanticDomainPlan, to avoid distributions of the same
  total/count colliding in identity. permuted/skewed/fresh are only Evaluation Cases, distinguished by the input digest.
  Only an L2 capacity tier sets the instance `cu_seqlens` to `None` and enables an independent workload profile. The fixed-shape projection is unchanged;
- The statement shows the canonical profile, and at the same time declares that other segmentations will be tested;
- The output-only final_state negative case and the hardcoded-canonical negative case enter the Metal GPU tests.

Acceptance: changing the segmentation under the same ABI is still correct. Hard-coding the boundary fails. Every actual case can be replayed by the input digest.
After the modifications of V0/V1 that touch the pack closure are concentrated, **re-record once** the affected P2 evidence.

### V2: Dyn-0 Metal + an NPU semantic vertical slice (GPU acceptance authorized separately; no Wasm dependency)

**Status: implemented and accepted on CPU + real Metal (the mechanism is correct. KDA performance is not claimed).**

- Static grid/stage/parity. The device builds a work list or a per-seq static mapping from `cu_seqlens`. Extra TGs/stages exit after reading
  the count. There is no dynamic binding, and `LaunchGeometry` is not introduced.
- OpSpec states the capacity formulas of work_items/item_counts/handoff_slots and so on. Allocation is by the union of possible stages. An unused
  workspace is not allocated. The active set does not trigger allocation during timing.
- Finish the two fixtures "preprocess + sequential chain" and "real piece handoff." The latter limits storage with `MAX_SPLIT_PER_CHAIN` and
  the handoff_bytes formula. A hundreds-of-MB `D×D` state per chunk must not be passed off as a landable implementation.
- partial tail, per-sequence final_state, the threadgroup/global item table, and the §5.2 negative cases all pass. Between stages
  a real buffer barrier is used. A cross-TG spin is not depended on.
- The NPU simulator verifies at the same time the core events, the consumer-first wait cycle, and the DMA alignment stomp, all
  `simulated=true/publication_allowed=false`.

Acceptance: Dyn-0 proves any segmentation and the multi-stage state protocol on the Metal/NPU simulator. The old static parity is unchanged. It is marked only
"the mechanism is correct." It is not marked as reaching KDA performance.

Landing and acceptance record:

- Capacity formulas: `tasks/varlen_kda/opspec.json` adds `token_stats`/`work_items`/`item_counts`/
  `handoff_flags`/`handoff_states`, `MAX_SPLIT_PER_CHAIN = 3` (the §4.2 table). `log_decay_tab` stays declared
  but is changed to allocate by binding. The ABI grows from 13 tensors to 18, still inside the 31 buffer slots of `apple-m4-max`.
- Allocation range: `possible_workspace_uses()` (`tcenv/backends/metal/v2_runtime.py`) takes the union of every stage (including
  those whose `when` is false), and allocates before any dispatch. A workspace bound by no stage is not allocated and the fill is skipped.
- Error report: when the candidate leaves poison (NaN/Inf), the worst-element diagnosis uses the spellings `"inf"`/`"-inf"`/`"nan"`,
  so the report is still a fingerprintable evaluation identity, judged `incorrect` rather than letting an `IdentityError` crash the evaluator.
- Metal fixtures: `tests/support/golden/metal/varlen/{prep_chain,piece_handoff}.metal`, run by
  `tests/backends/metal/test_varlen_dyn0_gpu.py` on a real device for the positive cases and the §5.2 negative cases. Fixture A's
  global item-table fallback is proved by a probe tier of 80 chains (> 64 cached items).
- NPU simulation: `tests/support/npu_sim/varlen_worklist.py` + `tests/shared/test_varlen_npu_sim.py`,
  covering core claims, the UB/L1 budget, the handoff event graph, the consumer-first deadlock, the DMA alignment stomp, and the two-layer parity.
- When this phase landed there was not yet a Host Program, Dyn-1, L2, or V6. The current state of those later phases is at the head of the document.
- Close-out notes (Dyn-0 mechanism evidence, all real Metal + CPU measurements):
  - **Balanced split**: both `piece_handoff.metal` and the NPU plan use `base, rem = divmod(len, P)`. The first `rem` pieces
    each have 1 extra token. A chain of `len=4` is `2/1/1`, no longer `2/2/0` under the `ceil` formula — an empty piece has no
    DMA span. It should not be treated as an "alignment stomp" or written as a zero-length write-back. The work list written by the device agrees with the NPU adapter's
    bytes character by character (`test_the_device_work_list_matches_the_npu_adapter_byte_for_byte`: the same
    `varlen_plan` runs on the GPU, the buffer is read back, and then differenced against the `npu_adapter` plan).
  - **stale READY + an old handoff state**: the first piece leaves the previous round's READY and
    `initial_state + 0.5` in slot 1. The middle piece does not publish this round. The last piece reads the old state through READY. Three control experiments pin
    the attribution: when the old value exists but this round publishes normally it must be `ok`. The negative case must be a finite medium-magnitude error (measured scaled_err≈468,
    `nan_count=0`) rather than the protocol poison path (the negative case that does not publish the flag measures `scaled_err="inf"`). Changing only the old value
    (0.5→0.25) changes the error with it (≈331), proving the last piece really read these old bytes. The construction adds no ABI binding, and it does not
    depend on the harness's workspace clear policy.
  - **native descriptor dedup (implemented)**: the original implementation wrote kernel 0's bindings into both the top-level
    `bindings` and `kernels[0].bindings`. The four-stage fixture therefore reached 7980 B / 8192 B. It is now changed so
    the top level saves kernel 0's complete bindings. `kernels[0]` keeps only the name and resource fields. Later stages still each
    save bindings. **ABI information is not deleted, the ceiling is not enlarged, and old-digest compatibility is not done**. The same fixture measures down to
    **7209 B**. The native digest and the affected reports/evidence are regenerated by the new structure. `source_builder.py` and
    `test_build_path_gpu.py`, `test_varlen_dyn0_gpu.py` pin this structure and the measured size.
- Evidence boundary: `code_import_closure` did not change (V2 only changed `tasks/varlen_kda/opspec.json` and, outside the closure,
  `tcenv/backends/metal/v2_runtime.py` and tests). The P2 archived confirmation evidence (14 domain instances, 0 timing-blocked,
  activation generation=1) still passes a deterministic replay recheck. The 45-file start
  surface pinned by P2's `verify_baseline` had already drifted 4 files + the live plan before V2 (HEAD=0557ef3). That is a pre-existing state and needs a re-record by the quiet-window flow.
  V2 did not add drift of that surface. The varlen task pack digest moved forward because the opspec changed (the varlen evaluation identity
  updated with it). No archived evidence was rewritten.

### V3: restricted C99 / Wasm Host Program and NPU parity (a historical acceptance, not the current toolchain)

**Status: a historical record.** At the time Wasm (`wasm-ld` + `wasmtime`) finished the CPU and real Metal mechanism acceptance. The current path is native64: `host.toolchain` of `scripts/doctor.py` calls `discover_native_toolchain()`. It no longer checks wasm-ld or wasmtime. The Module/Store/fuel text below is kept as the acceptance record of that time. Do not treat it as a current build step. The early WABT probe
(`tests/support/host_tiling_probe.c/.py`) was used only to confirm that standard Clang + lld can generate legal Wasm, that a module can
be reused, that each call has a new Store, that an illegal boundary returns non-zero, and that an infinite loop is trapped by fuel. The formal implementation no longer depends on WABT. The
ABI facts pinned by the probe are kept: inputs/outputs must be written into **the linear memory exported by the module itself**, and the addresses cannot overlap. Building an external
`Memory` separately yields an all-zero illusion.

This phase's gates and landing:

- **Toolchain/sandbox**: restricted C99 (the pure type capability of `stdint.h`/`stddef.h`/`stdbool.h`), standard Clang →
  `wasm32`, linked by `wasm-ld`, `-nostdlib -fno-builtin --no-entry`, the only exports
  `{memory, host_tiling, sf_host_abi_offset}`, the only imports `sf_input_read_{i32,u32,f32}`. No
  WASI, no self-developed object loader, no loading of a native library, no falling back to a Python AST. `_validate_module()` and the static precheck
  refuse `#include/#pragma/import`, libc/process/file/network, function pointers, varargs, constructor/
  destructor/import attribute at projection time. Real Clang executes only inside the bounded worker's build (a 90 s timeout, a restricted env/
  PATH). `host-probe` is an explicit CPU side path. It does not enter evaluation.
- **Contract and identity**: `host_contract_spec()` derives a strongly typed `host_contract.h` from OpSpec/ABI (Wasm32
  layout, `offsetof` static assert, a C99 negative-array static assert, the `SF_HOST_USE_<WS>` macro, a 32 B 0xA5
  guard, return codes), `assembled_sha256(header, source)`. The full `assembly` text enters the build evidence. A small input
  (≤64 KiB, totaling ≤1 MiB) is given a typed pointer. A large input is given `{id, numel, elem_nbytes}` + a whitelist read
  import. `NativeExecutable.descriptor["host_program"]` records
  `{schema_id, entry_path, program_sha256, assembled_host_sha256, wasm_sha256, entry,
  used_workspaces, fuel, memory_bytes, engine/engine_version, compiler_version}`, and enters
  `native_digest`. Wasm bytes do not enter Schema-4 `entries`. `payloads` is not abused.
- **Execution**: the build compiles one Module. During evaluation each call creates a new Store (fuel + `set_limits(memory_size,
  memories=1, instances=1)`). `MetalV2Executor` alone holds `host_runtime`. `from_descriptor` reuses the module in the same process.
  On a cross-process recompile, `wasm_sha256`/`assembled_host_sha256` must be reproduced byte by byte, otherwise refuse.
- **Atomic submit**: submit only when `host_tiling()==0`. Non-0/trap/fuel/span out of bounds/a destroyed guard sentinel/a rewritten read-only input
  all discard the span and the resolved scalar. A host non-0 or a span out of bounds is recorded as that case `incorrect`
  in correctness (with a typed run document), not an evaluator crash. The benchmark side throws `GeometryError`.
- **Three-state initialization and timing**: each workspace block declares `host` / `device_zero` / `none(poison)`. A host write and
  device_zero on the same block are refused at the envelope stage. A workspace bound by no possible stage is not allocated. Capacity
  is still by the union of possible stages. The `host_inside_timing` path no longer recopies read-only inputs. `stage_args`/the fill plan
  are prebuilt. `repeat_plans` restores only `read_write`. A host-written block does not do a device zero fill. Real Metal
  measures **1 Wasm call + 1 CommandBuffer** per iteration. device-only time is only a diagnosis. It does not correctly replace
  the E2E publication predicate.
- **C99 planner (candidate side)**: `tests/support/golden/shared/hostprogram/kda_planner.c`. Mode 1 uses
  a `divmod` balanced split + two-word bit packing (`word0=token_begin|valid<<16`, `word1=chain|piece<<8|
  pieces<<16`), and resets `handoff_flags`. Mode 2 uses an integer/fixed-point cost key (`size<<8 + 230 +
  (not the last piece?102:0)`), range-cut, a handwritten binary max-heap LPT onto ≤8 workers, and emits grouped by worker.
  The Python oracle (`tests/support/hostprogram_oracle.py`, reusing npu_sim's independent `plan_pieces` and
  `heapq` LPT) does the differential only in tests. It does not enter the candidate/timed path.
- **Problem face/quick/offline repair**: `tcenv/task_presentation.py` inserts the Host Program
  section only for a `cu_seqlens` task, including the complete `host_contract.h`, the C99 subset, the return codes, and a minimal host+device example. A fixed-shape problem face
  is unchanged character by character. `uv run python -m tcenv.cli host-probe <task> --source host/tiling.c` can compile/trial-run alone
  and output JSON spans. A missing toolchain returns `backend_capability_unavailable`. `tests/shared/
  test_hostprogram_contract.py` uses a scripted fake candidate to repair one error from the Clang diagnosis, fully offline, with no model cost.
- **NPU parity**: the simulator reuses the same Wasm module and ABI. Under the same HostTarget stub, the Wasm span agrees
  byte by byte with the work list of `metal_adapter`/`npu_adapter`. After switching to an 18-core Metal-like / 64-core
  NPU-like real target, the full item set is the same, each item is claimed by exactly one core, and the dependence edges are equivalent. The claim map/grid
  may differ. The Adversarial Core Scheduler and the DMA alignment stomp check are kept. Every NPU report is fixed at
  `simulated=true/publication_allowed=false/measurement_kind=simulated`. It does not enter publication/confirmed/
  catalog/brief. Qingwei NPU-P0 is still blocked.
- **Lifecycle**: reading an input derives `input_dependent=true + preprocesses_inputs=true +
  inside_timing=true`. A false report (such as `inside_timing=false`) is refused at build. The report is `compile_error`
  and carries `assembled_host_sha256`. `host/tiling.c` and `host/tiling.json` are mutually exclusive. Exactly one entry.
- **Resources**: `fuel = 2_000_000 + 512*chains + 64*tokens + 1024*max_items`. Memory = mapped inputs +
  workspace capacity + guard + a 64 KiB stack + a 256 KiB margin + `16*4*max_items`, aligned to a 64 KiB page.
  This is an envelope-ceiling hardening, not a max-scale p95. mixed/canonical measured needs only ~2.35k / 2,022,400 fuel.

**Measured (this machine, Apple M4 Max, real Metal; every command serial `-n 0`)**

- `tests/shared/test_hostprogram_contract.py` 24 passed. `test_hostprogram_planner.py` 11 passed
  (mode-1 bytes of 8 L1 cases are the same as the independent `plan_pieces`. mode-2 bytes of the skew probe are the same as the independent
  oracle. LPT makespan ≤ round-robin). `test_hostprogram_npu_parity.py` 2 passed.
- `tests/backends/metal/test_varlen_hostprogram_gpu.py` 9 passed: 9/9 L1 cases correct.
  `host_runs` records `input_reads` (`cu_seqlens` 4×i32), `workspace_writes`, `unwritten_policy`
  (`work_items=host`, `handoff_states=poison-sentinel`), and a `geometry/launch` summary. In full mode
  the candidate median is ≈443 µs, of which host ≈200 µs, device ≈65–67 µs, E2E ≈439–443 µs, `timing_mode=timed`
  (**this only proves the decomposition and the E2E convention. It does not publish a speedup**). The native descriptor is 7,514 B < 8,192 B.
  Negative cases: a non-0 return/span out of bounds → `incorrect` (no partial span). A plan that does not cover the segmentation →
  `incorrect/unsafe`. A host write conflicting with device_zero, an unbound workspace, a dangerous `#include`, and a false lifecycle
  report are all refused at envelope/build.
- V1/V2 did not regress: `test_varlen_gpu.py` + `test_varlen_dyn0_gpu.py` 30 passed. The related CPU regression
  (workspace/report-identity/cases/tasks/opspec) 469 passed. The fixed-shape problem face and the descriptor
  dedup (fixture B 7,209 B) are kept as they were.
- The final full fast test after the commit: 4,342 passed / 13 skipped / 66 failed. Classification: 26 P2
  manifest/resume/confirmation archive-evidence failures were caused by this phase's closure and problem-face identity change (see below). The other 40
  environment failures include `AF_UNIX path too long`, workspace/remote/selfcheck environment, and
  the `ps` permission error of `test_busy_process_check_ignores_stopped_and_unrelated_processes`.
  26 + 40 = 66. Another run during the period was 67/4,341. The extra 1 was
  `test_remote_job_worker_bridge::test_a_descendant_holding_the_pipe_cannot_block_the_bridge`
  (environment/timing). It is not a V3 regression.

**Closure and P2 impact (not forged, P2 evidence not rewritten)**

- `code_import_closure` 70 → 71 files: `tcenv/task_presentation.py` newly imports
  `tcenv/hostprogram/contract.py`, and the latter enters the closure. `hostprogram.delivery` of `portfolio_runner.py` (not in the closure) and the Metal-side files do not change the closure. The bytes of `task_presentation.py` itself also changed.
- So **every task's** `deployment_pack_digest` moves forward (examples: varlen_kda `c47c361b…` →
  `c5b3bc7f…`, rmsnorm `2bc112d2…` → `8a123cf1…`, gemm `8b30f539…` → `2491791a…`).
  The P2 archived confirmation/resume/manifest evidence is bound to the old digest. 26 archive tests no longer pass. No P2
  assertion was deleted, skipped, or relaxed, and no archive file was rewritten. **The affected P2 evidence needs to be re-recorded by the quiet-window flow, handled by the main session**.
  V3 itself does not claim P2 passes.

**Recheck notes (the second round, aimed at the problems raised by the first acceptance)**

- **The empty-dispatch exception is tightened (tightened again in the second round)**: `pre_dispatch_failure` no longer trusts
  that `execution['host_program']` is a Mapping or a self-reported field. It takes the unique
  `host/tiling.c` entry from **the projected candidate**, requires the native descriptor's `host_program` to bind the same `entry_path`/
  `program_sha256`/`assembled_host_sha256`/`wasm_sha256`, and requires the failure run document to carry
  `schema_id=tcenv.hostprogram.run.1`, the same `candidate_sha256`/`program_sha256`/
  `assembled_host_sha256`/`wasm_module_digest`/`native_digest`, and typed failure fields.
  `PortfolioRunResult._check_identity` rechecks with the same verification function. It does not trust a boolean field. msl-single, linear
  JSON, and an empty dispatch of "a forged host_program + a forged failure" are all refused as a frozen geometry mismatch.
  `test_shape_portfolio_runner.py` adds msl-single/linear/two forged counterexamples for this. A C host non-0 failure on real Metal
  is still accepted as a positive case.
- **Post-call pointer recheck**: `HostRuntime.execute`, after status 0 and before collecting spans, rereads every input/workspace
  pointer and capacity/elem_nbytes, compares them with the values saved before the call, and redoes the boundary and disjointness check on the current values.
  A rewritten pointer (including `workspaces->work_items = (uint32_t *)inputs->cu_seqlens` and
  the imported `dst_off` writing back an ABI pointer) is discarded atomically in every case. The CPU contract tests cover both negative cases. Alias/assignment/address-of of a workspace parameter
  are refused explicitly by the projection precheck. A helper-parameter alias is backed by "a non-empty span of an unallocated workspace is refused" and
  the device-zero runtime check.
- **A real build-once and a complete identity cache**: `HostBuild` saves the Engine/Module created at build validation.
  `HostRuntime` reuses them. Each call only creates a new Store. Only a cross-process path recompiles and checks the digest. The cache key is
  the complete identity of `(wasm_sha256, assembled_host_sha256, program_sha256, fuel, memory_bytes, used_workspaces)`,
  not only `wasm_sha256`: source that only adds a comment compiles to the same Wasm, with a different assembled/source.
  At that time A is already cached. B's prebuilt descriptor must recompile B and check, rather than being wrongly refused. The CPU test uses
  `wasmtime.Module`/`Store` construction counters to prove 1 Module and N+1 Stores. The Metal test pins the A/B order.
- **NPU parity rewritten (and same/different target semantics distinguished)**: under the same HostTarget, compare **every** valid span
  (name/offset/count/elem_nbytes/bytes/digest) and the resolved scalars. Under a real different target, execute
  the same module separately, hand each output to its own scheduler, and compare only **the deduplicated full item set**, the unique claim of each item, the completion
  set, and the semantic dependence edges expressed by the stable key `(chain,piece)`. Emission order, byte layout, and the claim map may differ.
  `SF_PLANNER_MODE 3` is a legal target-dependent order positive case (reversing
  work_items under a large-threadgroup target). The test proves the bytes differ but semantic parity passes. V2's adversarial scheduling/DMA check is kept. Every report is still
  fixed at simulated/publication_allowed=false. Dyn-0's `SfHostResolved` has only `reserved`, so
  the resolved-scalars assertion is an empty dictionary (that comparison is not omitted).
- **A typed outcome of a missing dependency**: `MetalTrackBuilder.build` discovers the Host toolchain before compiling MSL. When
  clang/wasm-ld/engine is missing it throws `HostCapabilityBuildError` (`toolchain_profile` +
  `backend_capability_unavailable`). `v2_worker` projects it to a build-free `rejected` report. An executor
  cache-miss recompile that lacks a dependency also returns `rejected` and keeps the complete build that was already built. `test_hostprogram_capability.py`
  simulates the three missing dependencies separately, verifies that the C path gets a typed environment outcome, that the linear JSON path can still be built,
  and that the report does not show `host_program_invalid` (the candidate source is not blamed).
- **Timing-count evidence**: `benchmark_protocol` adds `host_wasm_calls`, `host_audit_calls`,
  `command_buffers` (the candidate only), `native_batch_calls`, `stage_args_rebuilds`, `read_only_restores`.
  Real Metal full measurement: 145 Wasm calls / 145 candidate CommandBuffers / 1 audit / 0
  stage_args rebuilds / 0 read-only input recopies. `host_audit_calls < host_wasm_calls` proves the timed samples do not compute
  the digest. `command_buffers == host_wasm_calls` proves one Wasm + one submit per launch (the native batch
  and the Objective-C encoder are both counted. The baseline's interleaved submits are not counted in the candidate).
- **Third-round acceptance repairs (5 items + document arithmetic)**:
  1. The empty-dispatch exception is changed to be derived from the projected candidate's `host/tiling.c` entry and the native descriptor's
     `host_program` identity. candidate/program/assembled/wasm/native digest and the failure-run
     schema are checked item by item. `PortfolioRunResult._check_identity` reuses the same verification function. New linear/msl-single
     "forged host_program + forged failure" counterexamples are added, still refused as a frozen geometry mismatch.
  2. The build cache key is changed to the complete identity `(wasm, assembled, program, fuel, memory, used_workspaces)`.
     B that differs only in comments no longer hits A. `from_descriptor` recompiles B and checks. A new CPU cache-key test and a Metal
     A/B order regression are added.
  3. Only inputs with `access=read` are exposed (`read_write` is exclusive to the device. A new negative case is added). fp16/bf16 use
     a `uint16_t` raw-bit typed pointer. Large inputs add `sf_input_read_u16` (the evidence records the semantic dtype and
     the import name). All 10 read-only inputs of mixed are mapped. The bf16 tier is also covered. The untrue document statement "18 inputs" is corrected
     to the measured 10.
  4. The problem face adds a minimal host function body + a matching MSL kernel + `host/execution_geometry.json`. The CPU test compiles and
     executes the host example, and parses/evaluates the geometry. The Metal test compiles the MSL example with `xcrun metal -c`.
  5. Different-target parity requires only the deduplicated full item set, a unique claim of each item, the completion set, and the `(chain,piece)` semantic dependence edges.
     A new `SF_PLANNER_MODE 3` target-dependent order positive case is added (the byte order differs but semantic parity passes). The same-
     target full span/resolved comparison is kept.
  6. The document failure arithmetic is unified by the final measurement as **26 P2 + 40 environment = 66** (4,342 passed). Another run during the period
     of 67/4,341 has 1 extra, a timing environment failure of the remote-job-worker bridge. It is not a V3 regression.
- **Problem-face example**: `host_program_statement_section` now contains a truly minimal, compilable/runnable
  `host_tiling` function body (read `cu_seqlens`, write a one-piece `work_items`/`item_counts`/`handoff_flags`),
  a matching MSL kernel, and `host/execution_geometry.json`. The CPU test compiles and executes the host example, parses and evaluates
  the geometry. The Metal test compiles the MSL example with the standard `xcrun metal -c`. It is not a correct KDA kernel. The problem face marks that explicitly.
- **Test counts after the recheck (the third round)**: 49 CPU host contract/planner/parity (adding read_write exclusion, fp16/bf16
  raw-bit, the example, the complete cache identity, a forged empty dispatch, target-dependent parity). 22 P1 runner.
  10 real Metal host+device + 8 capability. V1/V2's 30 stay passing. The final full fast test after the commit
  is **4,342 passed / 13 skipped / 66 failed**. The failure classification is strictly **26 P2 archive re-record items + 40 pre-existing
  environment failures** (26 + 40 = 66). The 40 environment failures include `AF_UNIX path too long`, workspace/remote/
  selfcheck, and `[Errno 1] Operation not permitted: 'ps'` of `test_busy_process_check_ignores_stopped_and_unrelated_processes` (the sandbox forbids `ps`). Another run during the period was 67/4,341. The extra
  1 was `test_remote_job_worker_bridge::test_a_descendant_holding_the_pipe_cannot_block_the_bridge`
  (environment/timing). It is not a V3 regression.

**Not done at the time, and recorded elsewhere later**: V4 Dyn-1 is still skipped. V5's real Metal L2, the six V6 tiers, and P2-F are at the head of the document and in the later sections. A real NPU device/toolchain/ABI/profiler is still not connected. This phase published no speedup and did not rewrite the KDA performance conclusion.

### V4: Dyn-1 dynamic grid/stage skip (an optional optimization, a measurement gate)

**Conclusion: skipped (the measurement does not support introducing Dyn-1).** The new `tests/backends/metal/test_varlen_dyn1_diagnostic_gpu.py`
does 6 independent full runs of the V3 host+device fixture on real Metal, and gets: canonical's static piece
grid 18, actual items 16, empty slots 2. max_handoff_stress's grid 18, actual items 10, empty slots 8.
The candidate medians are **548.09 µs / 547.85 µs**. host is about 298–305 µs, device about 65–70 µs,
E2E about 540–550 µs, noise cv 0.017–0.040 (all within 0.05). The increase in empty slots has no discernible cost. The main cost
is the Host Program, not the empty TG/empty stage. So `ResolvedEnvelope`/`LaunchGeometry`, dynamic
runtime_scalars, or a new dynamic parity are not introduced. Dyn-0 stays unchanged, and it goes directly into V5. This diagnosis does not publish a speedup.
The raw result is written by the test to `/tmp/varlen_dyn0_idle_diagnostic.json`.

- First measure the E2E share of empty TGs/empty stages at real scale with V2/V3. Implement only when it is significant. The threshold is frozen by the measurement result.
  A single-digit percentage or a fixed 5% is not written in advance.
- Implement `ResolvedEnvelope`: every possible stage is compiled/reflection-bound. `runtime_scalars` are independent of the static
  `derived_scalars`. Dynamic is allowed only for grid/stage-active. `threads/threadgroup_bytes` are static. Each stage's
  `max_grid` is an explicit ceiling.
- Implement the per-case `LaunchGeometry`, dynamic output coverage, and the new parity. The old static parity is unchanged. Dyn-0 and
  Dyn-1 are declared to coexist explicitly in the geometry. It is not the default gate of every candidate.

Acceptance: there is quantitative data proving the benefit. Dynamic output coverage and the per-case parity all pass. If there is no data, stay on Dyn-0.
Do not do Dyn-1 in order to make the plan look complete.

### V5: L2 runtime total/count, capacity, and overlap (the new-model phase)

- Implement logical/resolved/capacity shape and the max-capacity ABI. L1 is only resolved total/count == capacity.
  The capacity instance's `SemanticInstanceV2.cu_seqlens=None`. The concrete benchmark distribution is identified by the workload profile.
  If Dyn-1 is enabled it reuses its runtime scalars. Doing it first is not forced.
- **The dispatch subject is still the capacity instance**. resolved total/count enter only the evaluation input/launch evidence.
  A dynamic value is not used in the existing finite-domain guard. If a resolved-interval variant is needed in the future, open a separate overlap design.
- Compare the output logical prefix and `final_state[:num_seqs]` by the §2.4 checklist. The padding/guard and the `cu_seqlens`
  capacity tail sentinel must be kept. Over capacity is refused. **An empty batch is not accepted. Only an empty sequence is tested**.
- If a Host Program cache is added, it must be bound to the evaluation input digest and record cold/miss.
- A ring-buffer host/device overlap measurement may be added. serial/overlap are identified separately and use the same measurement root.
- Use the same candidate on several consecutive calls of different total/count to verify the no-recompile semantics (whether to recompile is decided by the candidate and the cache identity.
  The evidence must record it truthfully).

Acceptance: a continuous-batching scene no longer depends on building a static tier for every total/count. L1 evidence does not impersonate L2.

**This round's implementation result (a Dyn-0 minimal vertical slice, CPU/protocol acceptance; not a GPU/performance conclusion)**

Contract surface:

- An OpSpec v2 tier adds a third shape: `capacity: {total_tokens, num_seqs, cu_seqlens_sentinel,
  padding_poison_byte}` + `workload_profiles: [{id, seq_lens}]`. It is mutually exclusive with `seq_lens` (L1). A fixed tier and
  a variable-length tier still cannot be mixed in the same problem. The sentinel must be negative (it cannot be a convenient `0`). The poison byte must be non-0. At least two
  profiles, and at least two different totals and two different counts, and there must be one profile that covers capacity exactly.
- `SemanticInstanceV2` adds `capacity`/`workload_profiles`, and adds `variable_length_kind`
  (`fixed`/`l1`/`l2`): **the discrimination cannot use `cu_seqlens is None`**. L2 deliberately has no canonical segmentation. L2's
  symbols are the capacity (buffer/ABI span/workspace/Host storage are all allocated by it). `cu_seqlens=None`.
  `capacity`+`workload_profiles` enter `semantic_instance_digest`.
- The three-layer shape is in `tcenv/taskcontract/runtime_shape.py`: `capacity`, `ResolvedShape` (this call's total/count +
  profile id + sentinel + padding byte + the declared canonical `seq_lens`), and the
  logical/padding region decided by the declared dim words. The case→profile assignment is deterministic and public (profiles sorted by id, the i-th case uses
  `i % len(profiles)`), so one case sweep is a shrink/grow sequence. The expected value comes from the declared profile.
  `gen_inputs` receives only it. It cannot prove itself.
- Boundary contract: `cu_seqlens` is allocated by capacity. The prefix is this call's offsets (i32, starting from 0, non-decreasing, the last item equals the resolved
  total, prefix length `num_seqs+1`). The tail must equal the declared sentinel item by item. An empty batch (total=0), a negative value,
  non-monotonic, a wrong last item, a non-sentinel tail, a convenient 0 tail, and over capacity are all typed refusals. An empty sequence is legal.
- Correctness: compare only `output[:resolved_total]` and `final_state[:resolved_num_seqs]`. Outside the logical region,
  the declared poison is checked **byte** by byte (the bit pattern of fp16 padding is not the same value after a float32 expansion, so the check must land on storage
  bytes). The input side is written by the task `gen_inputs` and checked by the harness before the run. A pure `write` output side has the harness rewrite poison on every trial
  and then check. **The error scale is also computed only in the logical region**: the default RMS is taken only on
  `output[:resolved_total]`/`final_state[:resolved_num_seqs]`. What a custom `error_scale` hook receives
  is also only the logical view (the boundary tensor keeps the capacity length). The returned scale must be broadcastable to the logical result shape. A
  scale that covers the whole capacity buffer is typed-refused.

Execution/evidence surface:

- `SfHostResolved` now has real fields (L2's `total_tokens`/`num_seqs`) + generated accessors. Python writes them on every call
  after `_before()` and before the contract capture. C's `sf_native_contract_error` treats a rewritten resolved
  as a contract violation (the whole call is discarded). HostRun's `resolved_scalars` are values **read back** from the ABI, not the caller's
  expectation. **L1/fixed's `SfHostResolved` is still `{ reserved; }`. The generated header is identical byte by byte to HEAD**,
  so the existing assembled digest, the descriptor length (7505/7209), and the Metal record are unaffected.
- HostRunEvidence (`tcenv.hostprogram.run.2`) adds `resolved_shape` and `evaluation_input_digest`
  (L1/fixed are `None`. The field set does not shrink). Success and failure documents have the same field set: the failed call also carries the
  resolved shape and input identity it was called with (`resolved_scalars` is still empty — a failed run discards the whole call and does not read back), so a failed batch
  can still be located/replayed. Consecutive calls by ordered case are all kept (repeated correctness trials of the same case are
  deduplicated by content), and one record is written in `launch_runs` for **each** call (phase/ordinal/case/trial/resolved shape/digest/
  provider): Dyn-0's static grid is completely the same across batches. Deduplicating by dispatch signature would swallow "the same build ran several
  batches."
- `evaluation_input_digest` explicitly binds, for L2, the **declared** `workload_profile_id` and the canonical
  `seq_lens` (including `workload_profile_digest`), and **checks** that the
  resolved total/count derived from the real `cu_seqlens` bytes equals that profile. resolved total/count itself is still read from the bytes, not inferred from the case name or the profile.
  Its scope is written in the fingerprint document as
  `boundary-bytes+shape-metadata+declared-profile`: only the boundary bytes are hashed. It is not a byte-complete hash of the whole input
  content (payload changes are the responsibility of the numeric comparison and the padding check). The evidence must not treat it as a proof of the latter.
- Dispatch is unchanged: the domain point is still the capacity instance. The guard namespace has only capacity symbols + attrs. resolved values
  do not appear. fallback is still independent by domain point. resolved does not produce a new variant or overlap domain.
- Consecutive execution of different total/count on the same build **does not recompile**: resolved is not in the contract/header/compilation unit.
  `program_sha256`/`assembled_host_sha256`/`native_sha256` are unchanged across calls. The CPU test asserts for each case that
  the build identity is unchanged and the plan changes with resolved. This round **did not add** a Host Program cache (so there is no cold/miss
  semantics to record), and there is no overlap measurement.
- The rotating sets of benchmark are, for L2, the declared continuous-batching order: set `i` runs the
  `i % len(cases)`-th declared case (the count is `max(rotation, len(cases))`, ceiling `RING_MAX`), so one timing
  covers both full capacity and a smaller batch. Each set's input/padding/Host storage is built before timed. native
  direct submit and the fresh-input semantics are unchanged. The evidence writes `benchmark_batches` (each batch's resolved shape and
  evaluation input digest) and self-checks/rechecks with `benchmark_mixture_problems`: the order must agree with the declaration, the shape
  must equal that case's profile, at least two different totals and two different counts, it must contain the full-capacity point, each batch
  must have an input identity, and the provider must be candidate (fallback time does not enter the variant's mixture).
- NPU: the simulator continues to consume the real host work list. It only schedules once per resolved batch. The report is still fixed at
  `simulated=true`/`publication_allowed=false`.

**Not done in this round at the time. The current state is at the head of the document**:

- L2 on real Metal and P2-F were finished later. A mixture and a single-shape baseline are still not comparable. A speedup is not published.
- Dyn-1 stays skipped. overlap and a Host Program cache by resolved are still not done. If a cache is added in the future, it must be bound to the evaluation input digest and record cold/miss.
- V6 real-scale acceptance is recorded elsewhere. It is not the mixture numbers of this section.

**Review repairs (five release blockers, all CPU/protocol evidence)**:

1. Logical scale: the default RMS and the custom `error_scale` of `prepare_v2_case` are both computed only in the logical region.
   `_check_v2_case` no longer does a 3-D slice of a per-row scale. A negative case proves "`output` all correct + `final_state` all wrong"
   fails. Changing the padding poison changes only the padding judgment, not the logical error. A whole-buffer scale is typed-refused.
2. Resolved-axis alias: `tcenv/opspec/model.py::resolve_axis_kind` is the only rule shared by the document and the runtime —
   the canonical `total_tokens`/`num_seqs` are resolved axes. An independent symbol product (no factor's value equals the capacity
   total/count) is invariant. **An opaque symbol that happens to take the capacity value** (`T2=total_tokens`), a fused word
   (`total_tokens*H`), and a missing word are all refused at validation. The runtime `require_capacity_axes`/`padding_slabs` also fail closed on
   a hand-built instance. input/output/final_state all have negative cases. `dt_bias`'s `H*D` (which happens
   to equal the capacity total) is still legal, but it **must explicitly declare** `axis_roles: {"0": "parameter"}`: it proves this axis is
   an independent parameter range rather than a token-axis alias. That declaration also enters `semantic_instance_digest`. Not declaring it is likewise refused.

   A recheck addition (the class the shape algebra itself cannot close): a judgment that relies only on "the symbol value equals the capacity" is bypassed by a **literal/parameter product** —
   `final_state.dims[0] = "4" / "2*2" / "H*2" / "H*D"` can all pass the document check. The whole axis is then treated as invariant,
   and the logical region becomes the whole capacity buffer (measured scale dominated by padding poison: 1.3306672482102278e16).
   A logical `final_state` that is entirely wrong passes with `ok=True, n_bad=0`. A pure numeric rule cannot distinguish this writing from
   the legal `H*D` of `dt_bias`, so the criterion is changed to **role**: `opspec/model.py::capacity_axis_role_problem` requires
   a result tensor's capacity-size axis to be named `total_tokens`/`num_seqs`. A same-name size axis of a non-result tensor is either named,
   or explicitly declared as a parameter range by the `axis_roles` above. The document layer (`opspec/v2.py`) and the hand-built-instance runtime layer
   (`runtime_shape.capacity_axis_problems`) share the same function.
   The same function also closes the ambiguity of the canonical names: when capacity's `total_tokens == num_seqs == N` (N>1),
   the two canonical names on the result axis evaluate the same. It cannot be proved whether it is the token axis or the sequence axis (a mislabel would require real token rows
   to be padding), so this capacity must declare two different bounds. 1/1 is exempt because the two resolved values are constantly 1.
   The new negative cases really failed on the code before the repair (accepted at the document layer / the comparator returns ok / `capacity_axis_role_problem`
   returns None). After the repair both layers typed-refuse. These five release blockers are
   pinned item by item by `tests/backends/metal/test_varlen_capacity_evidence.py`.
3. Input identity: `evaluation_input_digest` binds the declared profile id/canonical seq_lens and checks that the total/count derived from the bytes
   agrees with that profile. `prepare_v2_case` also refuses a generator that "runs another total under the same case name."
   The digest's scope is written into the document. It no longer implies byte-complete. The L2 gate of `_check_v2_case` is **the instance kind**, not
   `resolved_shape is not None`: a missing resolved shape is its own typed refusal. It can no longer fall through `None` into
   a whole-buffer comparison, skipping the boundary check/digest recompute/padding check (before the repair, reference bytes could get `ok=True`).
4. HostRun evidence: `correctness` returns the HostRun list of every ordered case (it no longer returns only the last one). A failure
   document carries the same field set (including the resolved shape/input identity). `record()` idempotently merges runs of the same content and keeps each
   call's `launch_runs`.
5. benchmark: time several resolved batches in the declared profile order and write `benchmark_batches`. The mixture self-check +
   negative cases (running only full capacity, a wrong order, a forged resolved, a fallback mixed in, and a missing input identity are all refused). The mixture median
   is not comparable with a single-shape baseline, so `evaluate` does not give it a published speedup (`speedup_withheld`. The numbers stay in the report
   for diagnosis). The report's `comparable_single_shape_measurement` follows the scope, rather than being fixed `False`. The exact-dispatch
   negative cases (forged resolved symbols → `semantic_unresolved`, an unknown size →
   `unsupported_contract_capability`) confirm that resolved is not a domain point.

   Recheck withdrawal: **a single profile is not a declarable legal boundary** — `_validate_capacity_tier` requires at least two profiles and
   at least two different totals and two different counts (a tier with only a single resolved shape is an L1 under another name). A real
   `opspec_v2_from_document` typed-refuses it. The test that previously hand-built a single-profile instance with `dataclasses.replace` and called it
   a "legal boundary" has been withdrawn: the document layer now asserts a real refusal. The runtime keeps only a **defensive** property (if such an undeclarable
   instance really reaches benchmark, it is timed as a single shape, it does not invent a mixture, it does not injure itself, and `benchmark_mixture_problems`
   explicitly asserts empty). The new acceptance tests contain no `pytest.skip`/`xfail`: a missing native toolchain is exposed as a typed capability failure,
   so a case does not disappear silently.

### V6: real-scale performance (finished; paid search is not in this scope)

- The six KDA tiers of D=128, H=64/96, fixed/mixed/uniform are all `total_tokens=8192`. The task tiers are in
  `tasks/varlen_kda/opspec.json`;
- `tests/support/golden/metal/varlen/chunked_gform.metal` is a real
  chunked/`simdgroup_float8x8` candidate of **msl-single**: BT=8, one threadgroup per `(sequence, head, v-tile)`,
  the G-form `A/Base` uses matrix multiplication, and after the lower-triangular residual it keeps the oracle's fp32 token-order state/output;
- The independent review repaired the error that the residual missed the current token's decay: KD/QD use `exp(L)` rather than `exp(L_prev)`.
  The small-spec 9/9 L1 cases, the old order negative case, and the six-tier canonical are pinned by
  `tests/backends/metal/test_varlen_v6_chunked_gpu.py`;
- All six tiers finished search + fresh 9-case correctness, 15 E2E timings, the benchmark/golden two usage points, and
  an active DispatchManifest. The candidate cv is all <=0.0473. The fresh speedup of the six tiers relative to the registered naive Torch-MPS per-token
  baseline is 8.7205×–10.3821×. Each tier passes the 1.10 gate independently;
- **Comparison boundary**: that baseline calls a large number of Torch-MPS operators per sequence/token in Python. The candidate is a fused
  Metal kernel, so close to 10× mainly reflects eliminating framework/dispatch overhead. It cannot be extrapolated as a general speedup relative to an optimized KDA/CAKE2,
  CUDA/CANN, or a vendor kernel. All six tiers are `provider=candidate`, with no fallback timing mixed in.
  NPU simulation numbers did not participate in the comparison;
- V4 has measured and skipped Dyn-1. This candidate's grid corresponds exactly to the actual `(sequence, head, v-tile)`. An empty stage is not introduced.
  msl-single has no Host Program. A separately invented device-only/host budget is not used to replace E2E;
- The comparison boundary and the six-tier multiples are in the text above and `AGENTS.md`. The correctness gate is `tests/backends/metal/test_varlen_v6_chunked_gpu.py`;
- The V1/V2/native Host/V5/V6 Metal regression is 51/51. The targeted CPU/protocol/structure is 633 passed. After the P2 quiet-window re-record,
  the full CPU fast suite is **4549 passed, 13 skipped**;
- The final P2 re-record is finished (P2-F, keeping the historical start-surface refusal). The fixed-length KDA standard task, the offline/CPU example of a complex
  bundle, and the later real Metal results are in `docs/架构/fixed-kda-bundle示例.md`. Paid
  msl-bundle search and Qingwei NPU-P0 are still independent matters.

---

## 9. A file-level change map

| Layer | File/location | Change |
| --- | --- | --- |
| OpSpec | `tcenv/opspec/model.py`, `opspec/v2.py`, schema | varlen validation, profile, L2 shape/capacity |
| Identity | `portfolio/domain.py`, `taskcontract`, validation | Three identities, dispatch/fresh seed/input replay |
| Problem face/writability (V3 implemented) | `tcenv/task_presentation.py`, `tcenv/cli.py`, the protocol reference, quick/self-check | The complete `host_contract.h`, C99 rules/return codes, `host-probe` compile trial-run, a minimal host+device example and an offline repair test. The fixed-shape problem face is unchanged character by character |
| Host Program (current native64) | `tcenv/hostprogram/{contract,precheck,delivery,errors,native_abi,native_contract,native_toolchain,native_runtime,native_probe_worker}.py`, `tcenv/backends/metal/host_program.py`, `scripts/doctor.py` | Restricted C99, an automatic header, `sf_native_invoke`, a worker-local `.dylib`, `execution_backend=native-c99`, evidence `tcenv.hostprogram.run.2`. The old `toolchain.py` / `runtime.py` / wasmtime have been deleted |
| Build identity (V3 implemented) | `tcenv/backends/metal/track_adapter.py`, `tcenv/remote/artifact_bundle.py`, `execution_geometry.py` | `NativeExecutable.descriptor["host_program"]` enters the native digest. The executor alone holds `host_runtime`. The Schema-4 closed set is not changed. payloads are not abused |
| Portfolio decoupling | `tcenv/portfolio/candidate.py` | Changed to call the neutral validator in `tcenv.hostprogram`, removing the reverse import of `backends.metal.v2_runtime` |
| Metal (native64) | `tcenv/backends/metal/v2_runtime.py`, `track_adapter.py`, `host_program.py` | The Dyn-0 static path, possible-workspace union allocation, the valid span, refusal of a host/device_zero conflict, host evidence, one native host call + a single CommandBuffer timing path |
| Lifecycle (V3 implemented) | `taskcontract/portfolio_runner.py`, `track/lifecycle.py` | The C99 Host Program derives input_dependent/preprocesses_inputs/inside_timing. Three-state workspace initialization. audit/timed separation. A pre-dispatch candidate failure does not forge a dispatch |
| Geometry (optional Dyn-1) | `track/geometry.py`, backend stage binding | `ResolvedEnvelope`, independent runtime_scalars/max_grid, a per-case `LaunchGeometry`, dynamic output coverage and per-case parity |
| Tasks | `tasks/varlen_kda`, `tasks/varlen_scale` | Segmentation cases, the V2 workspace capacity formula (`varlen_kda`), real-scale tiers |
| Metal tests | `tests/backends/metal/` | V2: `test_varlen_dyn0_gpu.py` (two fixtures + new negative cases), `test_varlen_workspace.py` (capacity/allocation range, CPU), `test_varlen_report_identity.py` (an error report is still fingerprintable). V3: `test_varlen_hostprogram_gpu.py` (host+device positive cases, timing evidence, host failure/out-of-bounds/envelope negative cases). V1's `test_varlen_gpu.py` is kept |
| Metal fixture data | `tests/support/golden/metal/varlen/{prep_chain,piece_handoff,host_planned_handoff,chunked_gform}.metal`, `tests/support/golden/shared/hostprogram/kda_planner.c` | Candidate-owned fixed source, not a harness rule. `host_planned_handoff` replaces the device plan stage with the candidate C99 plan. `chunked_gform` is the V6 msl-single real matrix candidate |
| V6 acceptance | `tests/backends/metal/test_varlen_v6_chunked_gpu.py`, `tests/support/golden/metal/varlen/chunked_gform.metal` | Current token-decay positive/negative cases, six-tier D=128 canonical correctness |
| Shared tests | `tests/shared/test_opspec_varlen.py`, `test_varlen_tasks.py`, `test_varlen_npu_sim.py`, `test_hostprogram_{contract,planner,npu_parity}.py`, and so on | Contract, identity, capacity formulas, fixed-shape compatibility, the simulator and negative cases. V3's ABI/precheck/compile diagnosis/fuel/span/planner oracle/same-module parity |
| L2 shape contract (V5 implemented) | `tcenv/taskcontract/runtime_shape.py` (new, closure +1), `tcenv/opspec/{model,v2}.py`, `tcenv/taskcontract/{reference,varlen}.py`, `tcenv/portfolio/domain.py` | The capacity/resolved/logical three shapes, workload-profile assignment and expected reconstruction, the capacity-size `cu_seqlens` prefix/tail check, the padding slab and byte-by-byte poison, `workload_profile_digest`, `gen_inputs(..., resolved=)` |
| L2 execution/evidence (V5 implemented) | `tcenv/hostprogram/{contract,native_abi,native_runtime,native_probe_worker}.py`, `tcenv/backends/metal/{host_program,v2_runtime,testing}.py` | Real fields/accessors/C contract checks of `SfHostResolved`, a write and read-back per call, `resolved_shape`/`evaluation_input_digest` of HostRunEvidence, logical-region comparison and padding check, `V2ArgSet.load_capacity_padding` |
| L2 tests (V5 implemented) | `tests/shared/test_varlen_capacity.py`, `tests/backends/metal/test_varlen_capacity_compare.py`, `tests/backends/metal/test_varlen_capacity_evidence.py` (five release blockers), `tests/backends/metal/test_varlen_capacity_gpu.py` (real Metal consecutive batches), `tests/shared/test_hostprogram_npu_parity.py` (capacity parity), `tests/support/hostprogram_fixtures.py` | OpSpec positive/negative cases, buffer sizes, consecutive calls with no recompile, refusal of a resolved tamper/undeclared, logical-region and padding comparison, NPU simulation parity (all `simulated=true`) |
| NPU simulation | `tests/support/npu_sim/varlen_worklist.py`, `tests/shared/test_hostprogram_npu_parity.py` | core/UB-L1/event graph/adversarial scheduling/DMA alignment/two-layer parity. Under native64, same-target spans agree byte by byte. Different-target item/unique claim/dependence edges are equivalent. The production composition root does not import it. All simulated |

At the start of each phase, recompute `code_import_closure` first. Handle closure changes in a concentrated way and re-record the affected evidence by authorization. Do not assume
some file "was not in the closure last time, so it is still not this time."

---

## 10. Definition of done

Only when all of the following conditions hold can it be said that "the GPU/NPU-general varlen mechanism is finished":

- [x] Fixed-shape identity, the existing linear bundle, single file, and the R5/remote protocol have not regressed (the V3 regression holds);
- [x] Any legal `cu_seqlens` is correct under the same ABI. Hard-coding the canonical boundary is refused (V1/V2, V3 did not change it);
- [x] The candidate can implement a KDA-level planner with a restricted C99 native64 Host Program. The harness has no built-in task scheduler.
  There is no Python AST or untrusted native library inside the timing circle (V3);
- [x] Real Metal verifies the work list, partial tail, multi-stage cross-core handoff, per-segment final_state, and every cheating negative case.
  The default path does not depend on a cross-TG spin-wait (V2/V3);
- [x] Dyn-0 static geometry and static parity can finish correctness independently. Dyn-1 was skipped after V4 measured no discernible benefit.
  The optional dynamic geometry was not made a prerequisite of finishing varlen;
- [x] L1 canonical identity does not collide. L2 total/count changes have the complete semantics of capacity/resolved-launch/dispatch/fallback
  (V5's CPU/protocol and real Metal mechanism slice: the capacity domain point, resolved scalars, logical/padding, consecutive calls
  with no recompile, and ordered launch/batch evidence are all pinned. The later final P2 re-record is in P2-F);
- [x] Every input-driven host work enters timing and evidence. The KDA prepare convention was not smuggled in (V3);
- [x] The NPU simulator reuses the span written by the same native64 C99 program. It has a consumer-first adversarial schedule and a DMA alignment stomp check. Same-target
  output agrees byte by byte. Different-target full item set/unique claim/dependence edges are equivalent, and every result is
  `simulated=true/publication_allowed=false` (V3);
- [x] The real performance of the six V6 tiers is published only after a real Metal device, D=128/H=64/96, the registered same-boundary Torch-MPS baseline,
  a fresh quiet confirmation, and an active manifest. The comparison boundary and the extrapolation limit are in the V6 acceptance report;
- [x] Qingwei NPU-P0 is still truthfully blocked. Ascend/CANN reference material has not been written as a production capability.

The Metal varlen mechanism of V0–V6, L2 continuous batching, and real-scale acceptance are now finished. Dyn-1 is an optional optimization skipped after measurement.
It is not a gap. The early Metal evidence of V2/V3 itself still only proves the mechanism. V6 performance is only relative to the registered naive
Torch-MPS baseline. It cannot be extrapolated to an optimized vendor KDA. NPU results are still fixed at `simulated=true`/
`publication_allowed=false`. Qingwei NPU-P0 is still blocked. The final P2 re-record was finished in a quiet window and recorded in
P2-F. Paid model search still needs an independent authorization.
