[English](varlen-v5-rlar任务包.en.md) | [简体中文](varlen-v5-rlar任务包.md)

# V5 rlar task package: runtime total/count, capacity, and continuous batching

Status: this was the implementation input at the time, not completion evidence. The "not authorized" lines below constrain only the round that wrote this task package. V5's CPU/protocol work and real Metal, the V6 six shapes, and P2-F all landed later. Current status follows the opening of `docs/架构/varlen支持计划.md`.

Original authorization: this round authorizes the rlar actor/reviewer to spend tokens. **It does not authorize a GPU kernel, a paid model search, or a P2 re-record.**

## 1. Goal

Let the same candidate, under the same max-capacity ABI, handle a sequence of calls with different `total_tokens/num_seqs`,
without creating a static tier for each total/count. In the unified conceptual model, L1 can be understood as the degenerate case where resolved total/count equals capacity. Its OpSpec expression is still `seq_lens`; it does not contain `capacity`.

### Reading key

| Term | Meaning in this task package |
| --- | --- |
| rlar actor / reviewer | A workflow that separates the implementer from an independent reviewer. The reviewer looks for contract holes; this is not performance-publication approval |
| max-capacity ABI | Buffers in the call contract are allocated at the declared ceiling, so one build can serve different actual batches within that ceiling |
| L1 / L2 | Two variable-length shape-contract levels, not hardware L1/L2 caches. L1 fixes total tokens and sequence count; L2 lets the actual totals change per call |
| resolved total/count | This call's `total_tokens` / `num_seqs`, derived from its actual boundaries. It enters evidence, not a new static dispatch key |
| logical region | The valid prefix actually compared with the reference. The rest of the capacity is padding |
| poison / sentinel | Marker bytes prefilled by the harness in unused regions / marker values in the boundary tail, used to catch out-of-bounds or undeclared candidate writes |
| work list | Work items and counts produced by the candidate planner. Splitting belongs to the candidate; capacity ceilings and safety checks belong to the contract |
| Dyn-0 | Grid and stage list are fixed at build time, and extra threadgroups exit after reading the runtime count. This phase does not enable Dyn-1 |
| typed error | Reject an illegal input or candidate with a fixed failure type rather than an ambiguous error, silent repair, or continued execution |
| E2E | End-to-end elapsed time. Host preparation owned by the candidate cannot move outside the timing boundary |

```mermaid
flowchart TD
  spec["capacity + workload_profiles<br/>buffers allocated at the ceiling"] --> dispatch{"Exact dispatch by<br/>capacity instance"}
  dispatch -->|Exactly one variant| build["Same candidate / same build"]
  dispatch -->|Zero matches| fallback["Independent general fallback<br/>not credited to the variant"]
  callA["Call A: one resolved total/count"] --> runtime["Read this call's actual cu_seqlens"]
  callB["Call B: another resolved total/count"] --> runtime
  build --> runtime
  runtime --> host["Candidate Host Program<br/>builds the work list from actual inputs"]
  host --> device["Device computes the logical region"]
  device --> check["Independent harness checks<br/>logical results, padding, sentinel, identity"]
  runtime -. "Resolved values enter evidence only<br/>no rebuild and no finite-domain guard" .-> dispatch
```

## 2. Immutable boundaries

1. The candidate owns the algorithm, planner, tiling, work list, and ExecutionGeometry. The harness does not ship a KDA-specific scheduler.
2. The dispatch subject is the capacity instance. Resolved total/count enters only evaluation input/launch evidence,
   and dynamic values are not pushed into the existing finite-domain guard.
3. L2 has `SemanticInstanceV2.cu_seqlens=None`. The benchmark distribution is identified by an independent workload profile. L1
   canonical `cu_seqlens` identity stays unchanged, and the fixed-shape projection stays unchanged.
4. On every call, `cu_seqlens` must be i32, start at 0, be monotonic, and have a last item equal to this call's total_tokens.
   `total_tokens>=1`. An empty sequence is allowed. An empty batch and a batch over capacity are rejected.
5. Compare the logical output prefix and `final_state[:num_seqs]`. Unused padding, the `cu_seqlens` capacity tail,
   and the guard/sentinel must keep the declared poison (term: bytes the harness writes in advance into unused regions, which the candidate must not change).
   Correctness uses only the existing tolerances + scaled_error.
6. Host Program stays `input_dependent=true + preprocesses_inputs=true + inside_timing=true`.
   Prepare cannot be moved outside E2E.
7. Keep native64 batch validation, Metal address binding, and direct C atomic commit. Do not lower cost by deleting fresh-input,
   read-only/guard/span checks.
8. Keep the Dyn-0 static capacity grid. This stage does not enable Dyn-1, and does not treat overlap as a prerequisite.
   (Terms: Dyn-0 means the grid and stage list are fixed at build time, and extra threadgroups exit after reading the runtime count. Dyn-1 means
   shrinking the grid or skipping an empty stage for this input. This stage uses only Dyn-0.)
9. NPU is simulation only, always `simulated=true/publication_allowed=false`. Qingwei NPU-P0 stays blocked.
10. Do not change the six RPCs/HMAC/BlobChannel, R5, historical acceptance files, or P2 golden/evidence/manifest.

Likewise, do not introduce `PatternResolver`, `LoweringRuleRegistry`, `StagePartitioner`, `TileConnector`, or a per-task tiling registry to generate a plan for the candidate. The harness validates the planner output the candidate has already delivered.

## 3. Required implementation

### 3.1 Shape and capacity contract

- Declare max total/count and the capacity derivation rule in OpSpec/schema;
- Distinguish logical, resolved, and capacity shape. Buffers are allocated at capacity;
- An L2 instance has `cu_seqlens=None` and an independent workload-profile identity;
- Reject mixing fixed/L1/L2. Illegal capacity/alias/shape formulas produce a typed error.

### 3.2 Runtime resolved scalar

- Each call provides the real total/count to the device and to the candidate Host Program;
- Extend native `SfHostResolved` and the generated accessors. They are no longer only a reserved field (L2 capacity instances only;
  L1/fixed remain `{ reserved; }`, and the generated header and the existing assembled digest stay unchanged);
- The resolved scalar enters HostRun/evaluation evidence, and its contract is checked before and after the call;
- The C compiler owns the native64 layout. Python does not guess offsets.

### 3.3 Continuous-batching inputs and correctness

- The same candidate / same build runs a sequence of different total/count values and different legal segments, without recompiling per total/count;
- Record each actual `evaluation_input_digest`, resolved shape, and case order;
- Poison unused input, the `cu_seqlens` capacity tail, output padding, and final_state padding;
- Cover total=1, count=1, count=capacity, total=capacity, empty sequence, skewed, permuted, fresh,
  and a batch that shrinks and then grows. Reject total=0, negatives, non-monotonic sequences, a wrong last item, and over-capacity.

### 3.4 Dispatch / fallback / evidence

- Exact dispatch uses the capacity instance. Resolved total/count is not another static domain point;
- Fallback stays independent. Fallback time and correctness must not be presented as variant evidence;
- Build/candidate/native digest does not change because resolved total/count changed;
- HostRunEvidence keeps run.2/native identity and adds resolved total/count and the actual input digest;
- If a cache is added, it must be bound to the evaluation input digest and record cold/miss. Otherwise state clearly that it is not added.

### 3.5 Documentation

- Update the varlen plan and the current native ABI status. That round did not claim GPU/performance acceptance was complete. Later V5 Metal and V6 are at the opening of the varlen plan;
- Recompute `code_import_closure` and record the digest advance. P2 stayed deferred at the time. P2-F was completed later;
- Do not delete or rewrite historical V0–V3 acceptance evidence.

## 4. CPU tests that must be added

1. OpSpec/schema positive cases for fixed/L1/L2 and negative cases for mixing them;
2. Logical/resolved/capacity shape and buffer sizing;
3. Input generation, runtime checks, digest, and poison for a sequence of different total/count values;
4. Native Host Program resolved-scalar read/write/replay, and rejection of tampering;
5. The same build runs continuously without recompiling, and a changed resolved input produces a different correct plan;
6. Output/final_state compares only the logical region. Padding/sentinel is not counted or modified by mistake;
7. Empty batch, over capacity, illegal cu, tail clobber, forged resolved, and forged dispatch are all rejected;
8. Regression of the existing native Host Program, V1/V2 CPU, fixed-shape projection, and linear JSON bundle;
9. NPU simulator parity (simulation only; no real-device claim).

## 5. Explicitly out of this round

- Do not run any GPU test or kernel;
- Do not run `taic run/resume` or any other paid model search;
- Do not modify the P2 package that has left the working tree (restore command: `git checkout 8b648df70cda1d46e725fc0c19f03f31103e2880 -- tests/support/golden/shared/shape-portfolio-阶段验收/P2`);
- Do not do Dyn-1, overlap, or a final P2 re-record. V6 and P2-F are not in this round's authorization. Their later records are at the opening of the varlen plan;
- Do not delete/skip/xfail existing negative cases, and do not loosen assertions, tolerances, or the publication gate.

## 6. rlar working method and delivery

Actor: implement the minimum complete V5 vertical slice above. Prefer the contract and continuous-call correctness. Do not add a surface compatibility shell.
Reviewer: independently check candidate freedom, identity, padding, resolved values, fallback, the timed boundary, and whether native optimization has regressed.
Look especially for an implementation that "renames L1 and presents it as L2".

Delivery: the actual diff, test results, and unresolved risks. The main session then reviews the diff and decides GPU-authorized acceptance and the commit.
