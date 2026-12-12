[English](shape-portfolio实施计划.en.md) | [简体中文](shape-portfolio实施计划.md)

# Shape portfolio implementation and acceptance plan

## Status overview

These phases are all complete: P0, P1, P2-0, the main body of P2, P3, and P4. P4 is only Qingwei's offline simulation. Real Qingwei device acceptance (NPU-P0) is still blocked.

For follow-on device work, see the Chinese [GPU/NPU multi-device implementation plan](GPU与NPU多设备支持实施计划.md). It is a delta plan for TAIC backend integration, staged real-NPU bring-up and independent-device concurrency; it changes neither the completed phases above nor the NPU communication contracts.

A few words used later are explained once here:

| Word | Meaning |
| --- | --- |
| epoch | The snapshot at the start of an acceptance round: the code version, the file list, and the digests of that moment. It prevents old code from being passed off as a new baseline. |
| RLAR | One person writes the implementation, another person looks for errors independently, for several rounds. |
| live==archived | Evidence recomputed on the spot matches the archived files. |
| unseen shard | A shape the candidate is not shown during tuning, and that is brought out only at acceptance, to see whether it can do only the problems it has seen. |
| ratio | Candidate time divided by baseline time. Less than 1 means the candidate is faster. |
| fake-NPU | A fake Qingwei service on this machine, not a real device. |
| two ledgers | Two accounts of the same batch of shards: `specialized_hit_speedup` counts only the shards that hit a specialization, and `effective_end_to_end_speedup` also counts real fallback execution in the end-to-end figure. |
| four identities | The four identity digests of candidate, geometry, artifact, and evaluation. |
| closure | The list of which files a task pack is fixed to contain. The closure digest mentioned below is computed from that list. |
| ShapePlanner / coverage plan | The candidate's own shape planner and the coverage plan it emits: which implementation handles which shapes. The harness validates this plan; it does not write one for the candidate. |
| variant / guard | A variant is a specialized implementation that can be built and validated independently. A guard is the closed-set condition declaring the instances to which it applies. |
| exact dispatch | Every guard must leave exactly one matching variant. Zero matches take the independent fallback; multiple matches or an undecidable result is refused. |
| fallback | An independent general implementation outside candidate specialization coverage, with its own correctness and identity evidence. Its success and time are not credited to a variant. |
| fresh confirmation | After search, rebuild with a fresh input set and recheck identity and timing. The fastest search observation is not a publishable speedup. |

```mermaid
flowchart LR
  P0["P0 defines the rules<br/>no GPU work"] --> P1["P1 minimal example<br/>runs on a real Mac"]
  P1 --> P2["P2 unseen shapes<br/>remeasure, activate, and resume"]
  P2 --> P3["P3 finite-domain performance<br/>all 9 shards within 10 percent of baseline"]
  P3 --> P4["P4 Qingwei offline simulation<br/>fake service only"]
  P4 -.-> NPU["Real Qingwei NPU-P0<br/>still blocked"]
```

| Phase | In one sentence | Status |
| --- | --- | --- |
| P0 | Decide which requests are legal, and how exactly one implementation is selected. Purely offline. | Complete |
| P1 | Walk the contract through on a real Mac with one minimal example. | Complete |
| P2-0 | Evidence against forgery: types are strict, recomputation must be stable, and changing one byte must be rejected. | Complete |
| P2 | Measure again with shapes the candidate has not seen, and manage activation, revocation, and recovery. | Complete, including the P2-F re-record |
| P3 | No shard's candidate may be more than 10% slower than the baseline. | Complete |
| P4 | Offline simulation of the Qingwei protocol. | Complete |
| NPU-P0 | Real Qingwei device acceptance. | Still blocked |

Facts left by each phase:

- **P0.** The original starting snapshot was not recorded at the time, and it cannot be reconstructed (see historical P0.md §7.2; `git checkout 8b648df70cda1d46e725fc0c19f03f31103e2880 -- tests/support/golden/shared/shape-portfolio-阶段验收/P0.md`). Later, following the second path in that section, a new baseline was made from the real working tree (`P0/acceptance-baseline.json`, epoch `p0-reacceptance-baseline-1`), and P0 was redone as a new phase. An independent re-verification signed `done=true`. This is a rebuilt baseline. It is not a written waiver, and it does not claim the original starting snapshot is still there.
- **P1.** RLAR was written by `pi/kimi-code/k3.1-pro:xhigh` and reviewed by `pi/deepseek/deepseek-flash:xhigh`. It ran a full 5 rounds, and blockers 20–24 were fixed round by round. After the reviewer rewrote the attack script, it signed `done=true`. The main session then ran the full default acceptance: 189/189 negative cases, 18 CPU tests plus 6 GPU tests, with no skips, and live matched archived. The twenty-four historical blockers remain in P1.md §8, which has left the working tree (`git checkout 8b648df70cda1d46e725fc0c19f03f31103e2880 -- tests/support/golden/shared/shape-portfolio-阶段验收/P1.md`). They were not changed back.
- **P2-0.** The strict evidence model, deterministic recomputation, trust-root perturbation, and the automatic mutation gate all passed independent review.
- **P2.** P2-A through P2-E are complete. P2-F finished its re-record in a quiet window. The historical start-surface anchor still rejects the current drift. That baseline was not changed in order to pass.
- **P3.** P3-A/B/C are complete. Two tasks, the full finite domain, and 9 benchmark shards all have ratio ≤ 1.10. The two ledgers, the device, dispatch, and the four identities are archived and were compared with the live site. The phase-start baseline is kept as it was.
- **P4.** Exact selection of the finite domain was connected to the existing fake NPU source/bundle protocol. Evidence stays `simulated=true`, `publication_allowed=false`, and `npu_p0.status=blocked`. P4 does not lift NPU-P0, and it cannot be treated as real-device correctness or performance.

## What this plan does

The goal is close to the KDA/CAKE2 approach: the candidate plans shape coverage itself, several specialized implementations coexist under stable identities, each request selects exactly one implementation, an input that is not covered takes a separately verified general implementation, and shapes the candidate has not seen are used to check whether it can do only the problems it has seen.

This plan does not restore LoweringProfile, `@variant`, or a per-problem tiling registry, and it does not modify the existing R0–R6/A1–A6 historical evidence. The baseline is the current post-A6 working tree. At the start of each phase, record the complete HEAD, the working-tree list, and the SHA-256. An old HEAD must not be passed off as the current baseline. How the missing original P0 start is handled is in the P0 item above and in historical P0.md §7.2 (the restore command is above).

If you only want to see how far it has gone, you can stop here. Sections 1–3 below are contract details for people changing the code. Section 4 is the acceptance record of each phase. Sections 5–6 are the acceptance discipline. Read them when you change the code or re-verify a phase.

## 1. Invariants and scope

- The candidate owns the ShapePlanner, the coverage plan, the algorithm, fusion, Tiling, Host Tiling, and ExecutionGeometry.
  The harness owns the semantic domain, the normalized request, exact dispatch checks, the measurement boundary, and the evidence.
- Arbitrary host code of the candidate planner is not executed. The production input is the `coverage_plan/portfolio.json` the planner has already generated.
  The harness only parses, validates, and executes a closed-set guard.
- Do not add `PatternResolver`, `LoweringRuleRegistry`, `StagePartitioner`, or `TileConnector`, and do not add an algorithm to a Track by
  op_name/shape. v2 `@variant` continues to be rejected.
- The first implementation uses an **outer portfolio envelope plus a child CandidateArtifact projection**. It does not add an
  `msl-portfolio` Track. The parent package is unpacked first by `tcenv/portfolio/candidate.py`. It is never handed directly to
  `CandidateArtifact.validate_for` or TrackRegistry. P0 does not change the two MSL Track documents, and it does not write
  op/shape into a Track. The live `backends/metal/tracks.json` later added
  `tilelang-pipeline` in the MT epoch. The registry bytes of P0's time stay in the MT1b archive `tracks-v1-epoch.json`. Do not backfill them.
  The digests of the two MSL Track documents are still pinned by `TRACK_DIGESTS` in `tests/shared/test_shape_portfolio_candidate.py`.
- Reuse the single `artifact_builder`, CandidateArtifact/CanonicalBundle, the schema-4 EvalReport, evaluation
  identity, fresh confirmation, and the single publication gate. The six RPCs, field numbers, HMAC, and BlobChannel are unchanged.
- Each phase uses a fixed human candidate. It does not call a model search, does not run `taic run/resume` or `Orchestrator.run`, and does not run
  a paid experiment. A real Mac GPU runs only after that phase has execution permission. Qingwei is offline simulation only. NPU-P0 stays blocked.
- Each phase has `verify.py`, `manifest.sha256`, stable positive and negative node ids, an acceptance document, and an independent reviewer.
  A required GPU node must not be skipped. A phase that has not passed must not enter the next phase.

### 1.1 Who writes the plan, and who accepts it

ShapePlanner is the planner a candidate uses during generation. Production acceptance reads the `portfolio.json` it has already emitted. The harness neither executes arbitrary planner host code nor fills in a missing plan.

```mermaid
flowchart LR
  subgraph candidate["Candidate side"]
    tune["Visible tune shards"] --> planner["Candidate ShapePlanner"]
    planner --> plan["coverage_plan/portfolio.json<br/>buckets, guards, variants, fallback"]
    plan --> owned["Each implementation carries its own<br/>algorithm, Tiling, and ExecutionGeometry"]
  end
  subgraph acceptance["Harness side"]
    domain["OpSpec + TargetAbiLimits<br/>define the legal semantic domain"] --> check["Parse and validate the plan<br/>never invent one for the candidate"]
    owned --> check
    check --> validate["Build, correctness, and identity<br/>exact dispatch and unseen-shard validation"]
    validate --> manifest["Only after every check passes<br/>may a DispatchManifest be activated"]
  end
```

| Matter | Candidate responsibility | Harness responsibility |
| --- | --- | --- |
| Coverage plan | Divide buckets, write guards, and choose variant and fallback entries | Validate closed-set fields, guards, entries, identities, and coverage; never invent a bucket |
| Algorithm and geometry | Choose the algorithm, fusion, Tiling, Host Tiling, and ExecutionGeometry | Check the ABI, safety, and resource limits; never choose tile/grid by task for the candidate |
| Tuning and validation samples | Read only tune shards in `CandidateTuneView` | Keep the full `ValidationPlan`, unseen keys, master seed, and fresh seeds |
| Execution and accounting | Supply independently verifiable variants and a general implementation | Select exactly one provider; record fallback separately as `provider=fallback`, never as variant success |

Therefore, `PatternResolver`, `LoweringRuleRegistry`, `StagePartitioner`, `TileConnector`, or a per-task tiling registry must not become a second planner hidden inside the harness.

## 2. Freeze three domains and three identities first

### 2.1 Three domains

1. **Semantic Domain:** the dtype/size/shape/layout/attrs the OpSpec accepts. Outside the domain, the only result is rejection.
2. **Candidate Coverage:** what the guards declared by the candidate variants and the fallback can cover.
3. **Validated Coverage:** what independent verification and fresh evidence actually proved. A declaration is not verification.

The first implementation supports only **finite, explicitly named OpSpec instances**. An undeclared shape does not enter the semantic domain because its numbers are close.
`domain_kind` registers only the two values `finite|non_finite`. The activation set contains only `finite`, so `non_finite` is now
rejected directly by `UnsupportedContractCapability`. It is not treated as sampled-finite (`tcenv/portfolio/domain.py`).
The verification side has no `validation_kind` field. What actually landed is `coverage_kind`: a portfolio registration report
(`RegistrationReport`) records `exhaustive_finite_point_check`, and a confirmation/manifest subject records
`sampled_unseen|tune_confirmation`.
Activation of a non-finite domain waits for a real OpSpec domain extension later. It is not smuggled into this plan. Sampled evidence must never claim a whole-domain proof.

### 2.2 Three identities

- `variant_id`: the identity the candidate declares, including the domain plan, the canonical guard, the variant entries, the geometry declaration,
  and the planner identity. It does not contain measurement results, and it does not contain instance-resolved geometry.
- `evaluation_binding_digest` (in code, `EvaluationBinding.identity`): the pre-build identity after a variant or fallback is projected.
  P0 binds only the provider, the variant/fallback id, the domain/portfolio digest, the parent portfolio SHA,
  `candidate_sha256`, the track, the original geometry path and content SHA, and the entries. The bundle/artifact/native/evaluation/target
  identities are appended by the runner and the confirmation sidecar. They are not inside this one digest.
- `dispatch_manifest_digest`: the identity of the verified combination, the validation plan, the per-variant confirmation, and the activation
  generation.

`GeometryPair.identity` contains the instance-resolved result. It cannot replace a stable `variant_id`. A human `variant_key` is diagnostic only.

## 3. Contract and module boundaries

### 3.1 SemanticDomainPlan

Add `tcenv/portfolio/domain.py` and `tcenv/portfolio/schema/semantic-domain-plan.v1.json`:

```json
{
  "schema_id": "tcenv.semantic-domain-plan.1",
  "normalization_version": 1,
  "opspec_digest": "...",
  "target_generation_digest": "...",
  "domain_kind": "finite",
  "instances": [
    {
      "instance_key": "...",
      "dtype": "fp16",
      "size": "small",
      "usage": "golden|benchmark",
      "semantic_instance_digest": "...",
      "target_abi_digest": "..."
    }
  ]
}
```

It contains only semantic instances and the ABI. It does not contain candidate tiles, and it does not contain hidden shards added after the fact. Normalized dtype/layout/stride/target are exact
key fields. The first guards use the existing closed-set integer expressions in `track/expr.py` only for symbols and integer attrs.

Guards uniformly use the **functional/JSON syntax** `expr.py` already has, for example
`and(ge(N, 64), eq(rem(N, 2), 1))`. No infix parser is added. `guard_digest` must hash the normalized
`expr.Call` AST. It must not hash the raw string. Normalization allows only pure structural rearrangement: `gt(a,b) → lt(b,a)`,
`ge(a,b) → le(b,a)`, flattening and sorting `and`/`or`, and sorting commutative operands by canonical bytes. It must not rewrite
`a-b<0` into `a<b`, must not cancel terms, expand, or change evaluation order. Syntactically equivalent forms such as swapped conjuncts must get the same
digest. Canonicalization does not claim general logical equivalence or SMT decidability.

The existing **exact-division semantics of `/` stay unchanged**. They must not be changed into truncating division for the portfolio. P0 adds explicit
`trunc_div(a,b)` and `rem(a,b)` in `expr.py`: truncation toward zero, the remainder sign follows the dividend, division by zero raises `GeometryError`, and the dispatch
layer converts that to `dispatch_unknown`. Negative numbers, a zero divisor, and boundary-value goldens verify the same cross-backend semantics. An odd tail and
an alignment check may use only `rem`. They must not borrow `/`.

### 3.2 PortfolioCandidate

Add `tcenv/portfolio/candidate.py` and `tcenv/portfolio/schema/candidate-portfolio.v1.json`. The fixed entry of the outer portfolio
envelope is `coverage_plan/portfolio.json`:

```json
{
  "schema_id": "tcenv.candidate-portfolio.1",
  "domain_plan_digest": "...",
  "planner": {"id": "candidate-owned", "version": 1},
  "coverage_plan": {
    "buckets": [{"bucket_key": "...", "guard_digest": "..."}]
  },
  "variants": [
    {
      "variant_key": "diagnostic-name",
      "bucket_key": "...",
      "guard": {"expr": "...", "digest": "..."},
      "entries": ["device/a.metal"],
      "geometry_entry": "host/variant_a_geometry.json"
    }
  ],
  "fallback": {
    "kind": "registered_implementation|refuse",
    "implementation_id": "candidate-local-generic",
    "implementation_version": 1,
    "entries": ["device/generic.metal"],
    "geometry_entry": "host/generic_geometry.json",
    "reasons": ["outside_candidate_coverage", "resource_unavailable"]
  }
}
```

`guard.digest` must be the digest of the normalized AST. The `guard_digest` in a `coverage_plan` bucket is that digest. A missing `digest`, or a digest written from the author's original text, is rejected.
`registered_implementation` is a general implementation registered inside the candidate Bundle. It is not a global lowering registry.
`refuse` must not carry entries.

The parent package is not an `msl-bundle`, and it contains no special role a Track can recognize. It is unpacked by the portfolio
parser before any Track check. Each variant and fallback is then mechanically projected into an ordinary `CandidateArtifact`. Its geometry entry is projected as
`host/execution_geometry.json`, and the existing `evaluate_task` is reused:

- a child package that contains `host_tiling` takes `msl-bundle`. It must have exactly one host entry, and the corresponding test OpSpec must explicitly declare
  a workspace;
- a variant or generic fallback without `host_tiling` takes `msl-single`, and it may have only one self-contained device entry.
  A multi-source variant must satisfy the Host Tiling/workspace conditions of `msl-bundle`. Otherwise it is rejected. It must not forge a host plan,
  a workspace, or stuff several entries into the single-source track;
- the `.metal` source of both paths must keep the candidate's own `taic-launch`, because the existing MetalV2Executor still uses it
  to cross-check workspace/launch;
- the track of an MSL child package is decided only by what was actually delivered. The implementation is not chosen by op_name/shape. When the caller passes a registered DSL Track, `project_provider` keeps that DSL identity. If DSL source is collected into MSL, it raises `UnsupportedContractCapability`. The portfolio still does not change the registry file, and it does not add `msl-portfolio`.

`entries` must list every device source and shared source file that variant needs to compile. Except for the specified `geometry_entry`, the relative paths, roles, media types, and bytes of the other
entries are completely unchanged. A shared dependency must not be dropped by copying only one main source file.
A path conflict after mapping, a duplicate geometry, an undeclared dependency, or an escape of the original path is rejected. `EvaluationBinding` records both the original
geometry_entry path and the content SHA-256. A projection must not modify candidate bytes, lose Host Tiling, loosen the existing include/host
path safety boundary, or reuse the parent portfolio SHA. A legacy non-portfolio bundle does not enter this path.

### 3.3 Exact dispatch

Add `tcenv/portfolio/dispatch.py` and `tcenv/portfolio/schema/portfolio-dispatch-record.v1.json`. The record type at the combination layer
is named `PortfolioDispatchRecord`. It must not be mixed with the single-stage record of `v2_runtime.DispatchRecord`. The resolution order
is fixed:

1. The request cannot be parsed: `semantic_unresolved`;
2. The request is outside the OpSpec: `unsupported_contract_capability`, and never fallback;
3. A guard field, evaluation, or evidence cannot be decided: `dispatch_unknown`;
4. Multiple matches: `dispatch_overlap`. Do not guess by priority;
5. Exactly one: select the candidate variant;
6. Zero matches: select a registered and verified fallback whose reason applies, otherwise `dispatch_unmatched`.

The decision order above is shown below:

```mermaid
flowchart TD
  request["Canonical request"] --> parse{"Parseable and inside the Semantic Domain?"}
  parse -->|No| reject["semantic_unresolved or<br/>unsupported_contract_capability<br/>outside the domain: never fall back"]
  parse -->|Yes| guards["Evaluate every active guard"]
  guards --> decidable{"Guard and evidence decidable?"}
  decidable -->|No| unknown["dispatch_unknown"]
  decidable -->|Yes| count{"Number of variant matches"}
  count -->|More than 1| overlap["dispatch_overlap<br/>never guess by priority"]
  count -->|Exactly 1| preflight{"Geometry preflight result"}
  count -->|0| outside["Reason: outside_candidate_coverage"]
  preflight -->|ok| variant["Execute that variant<br/>provider=candidate"]
  preflight -->|invalid| unavailable["variant_unavailable<br/>candidate defect; do not switch to fallback"]
  preflight -->|resource_unavailable| resource["Reason: resource_unavailable"]
  outside --> canfall{"Fallback registered and validated,<br/>and does it accept this reason?"}
  resource --> canfall
  canfall -->|Yes| fallback["Execute the independent general fallback<br/>provider=fallback<br/>correctness and time accounted separately"]
  canfall -->|No| unmatched["dispatch_unmatched, dispatch_unknown,<br/>or variant_unavailable<br/>by failure stage; no chained fallback"]
```

A fallback reason must come from the actual execution stage, not from the candidate's self-report: when every guard is false, it is fixed as
`outside_candidate_coverage`. After exactly one guard hits, `portfolio_runner.py` must first call
`resolve_geometry(variant_geometry, instance=..., contract=abi, limits=limits)` as a pure CPU preflight. If it exceeds
`TargetAbiLimits`, the reason is fixed as `resource_unavailable`. Only if the fallback has declared that reason does it switch to the projected
fallback CandidateArtifact and call `evaluate_task(..., fallback_geometry=None)`. Otherwise that variant fails directly.
It must not enter `evaluate_task` and wait for the default `select_geometry` to throw. Multiple guard hits are still overlap.
A resource shortage of the fallback itself must not chain into another fallback. Each record stores the matched variant, the failure reason, and the final provider.

When exactly one variant hits but the preflight is not `ok`, record `variant_unavailable`: `resource_unavailable` when the
fallback did not declare that reason, geometry `invalid` (a candidate defect; do not switch to fallback), or a failed preflight of the fallback itself, all land
here, and none of them enter `evaluate_task`. `variant_unavailable` is also registered in the fallback reason vocabulary, but the current
resolver derives only two reasons from the execution stage: `outside_candidate_coverage` and `resource_unavailable`.

Registration of a finite domain enumerates every instance and checks overlap, an empty variant, an unknown bucket, and guards against entries. This is only
**duplicate checking of a finite point set**. It does not introduce SMT or a general static proof of termination or mutual exclusion. At runtime every guard is still evaluated one by one. Multiple matches are always
`dispatch_overlap`. A non-finite domain must not claim static non-overlap by borrowing a finite test. This plan does not activate it.

### 3.4 DomainFallback

It is not an execution-geometry alternative of the current `GeometryPair`, and it is not a timing baseline. Registration roles must explicitly separate
`timing_baseline` and `domain_fallback`. Only an implementation that passes the OpSpec golden reference accuracy acceptance, declares its own applicable domain,
and has an independent identity can become a `domain_fallback`. It is an implementation with an independent projection and independent correctness/confirmation.
The result must record `provider=candidate|fallback` and the triggering reason. A fallback's success and time must not be recorded as the correctness or speedup
of a generated variant. Outside the Semantic Domain, the result is always rejection.

### 3.5 ValidationPlan / EvaluationBinding / Confirmation / Manifest

Add `tcenv/portfolio_validation/validation.py` and `taic/{portfolio_manifest.py,portfolio_confirmation.py}`,
each with a closed-set schema id (`tcenv.portfolio.freeze.1` / `.validation-plan.1` / `.candidate-tune-view.1` /
`.subject-confirmation.1` / `.dispatch-manifest.1`):

- `ValidationPlan`: `derivation_version`, `selection_mode` (`hmac-sha256-master-seed-v1`),
  `portfolio_freeze_digest`, `opspec_digest`, `tune_shards`, `unseen_instance_keys`,
  `required_instance_keys`, and per-unseen-key `fresh_seeds`. The `tune_shards` of the generation and tuning stage are another
  explicit view. They must not contain unseen shards. The candidate may receive only `CandidateTuneView`. There is no `generator_version`,
  `validation_kind`, or `shards[]` field.
- `EvaluationBinding`: the variant/fallback identity, the projected candidate SHA, the original geometry path and content SHA, the entries,
  the parent portfolio SHA, and the track. The bundle, artifact_set/native digest, evaluation fingerprint, and
  target/device identity are recorded by the runner and the confirmation sidecar.
- `PortfolioConfirmation`: the atomic record unit is **`(variant_or_fallback, instance_key)`**. It saves the original
  search and confirmation schema-4 reports, `search_seed`, `confirmation_seed`, `confirmation_attempts`,
  the identity comparison, `coverage_kind`, and a `confirmation_digest` that covers the whole document. `status` / `reason` are recomputed from the two original reports
  and the expected value. The archived value is not trusted. The sidecar has no `cache_hit` field. The judgment requires `cache_hit`
  of both original reports to be `false`.
  Lowering/evaluation identity must not be compared across `instance_key`. The original EvalReport is saved as-is. The combined evidence is a sidecar.
- `DispatchManifest`: `portfolio_freeze_digest`, `validation_plan_digest`, `subjects` sorted by `instance_key`
  (each with provider, variant/fallback id, `candidate_sha256`, `credits_variant`,
  `coverage_kind`, and `stable_confirmation_digest`), `activation_generation`,
  the `validated|active|revoked` state, and `revocation_reason` (non-null only when revoked).
  `dispatch_manifest_digest` covers all of the above.
  There is no `portfolio_set_digest` or `dispatch_rules_version` field (the latter is on `PortfolioDispatchRecord`).

Only `active` may be used for a new execution. An old digest may be replayed, but a revoked active pointer may not continue to execute.

## 4. Phased implementation

### P0: closed-set contract, candidate projection, and an offline exact resolver

**Status: completed (2026-11-01; a full re-verification passed under the new acceptance epoch `p0-reacceptance-baseline-1`, and the independent re-verification signed
done=true).** The P0 acceptance package has left the working tree. The restore command is in `tests/support/golden/shared/retired.json`. The acceptance at that time was the epoch baseline of 44 files plus
36 fixed CPU nodes plus 14 contract self-checks plus the related safe regression. There is no GPU, performance, or active evidence.

Blockers (reviewer, 2026-11-01; all fixed in code and tests, awaiting independent re-verification):

1. `DispatchRequest.document()` emitted `instance_key`, but the closed-set fields did not contain it, so a legal document could not be replayed;
2. request fields were not bound to the authoritative `SemanticInstanceV2` (`str()` silently coerced, op_name/symbols/attrs were not checked,
   and a contradictory request could be resolved or fall back);
3. the "unparseable" negative cases above were wrongly hidden by a shared set of prefix fields, and did not really cover each branch.

The second re-verification found more (all fixed, awaiting re-verification):

4. the domain plan was not bound to the authoritative OpSpec/target/instances. After forging `opspec_digest` / `target_generation_digest` /
   a per-point ABI digest, it could rebind and continue to dispatch;
5. the canonical AST sorted only `eq/ne`. `+`, `*`, `min`, and `max` were not sorted;
6. there was no fixed negative case that "an old bundle without `coverage_plan/portfolio.json` must not enter the portfolio path," and
   the result description of the historical P0.md node count and digest drift did not match.

The third re-verification found more (all fixed, awaiting re-verification):

7. `workspace_declared` of `project_provider` was only the caller's self-report. It did not verify the workspace from the authoritative OpSpec/ABI.
   An OpSpec with no workspace could still forge `msl-bundle`;
8. `verify_historical` did not check the evidence files listed in the A4–A6 manifests;
9. historical P0.md §1/§3.2 still wrote that only `eq/ne` are sorted, which did not match the `{eq,ne,+,*,min,max}` implementation.

The fourth re-verification found more (the first two are fixed; the third stays open):

10. fallback lacked the check "geometry_entry must not also be in entries," and a variant could deliver another provider's
    geometry as an ordinary source, so the same geometry was copied and passed off as Host Tiling;
11. the projection boundary checked only quoted includes and ignored angle-bracket includes (`#include </etc/passwd>` could pass);
12. **the P0 starting baseline was not recorded** (the plan requires the complete HEAD + working-tree manifest + SHA-256 at the start). It cannot be truly
    reconstructed afterward. The current list or an old HEAD must not be used as a stand-in.

The fifth re-verification found more (fixed):

13. `_require_launch_retained` did only a `b"taic-launch"` substring match, so `// taic-launch` could forge a launch. It was changed to
    reuse the scan semantics of `tcenv.backends.metal.launch.unique_launch_block` (line comments, strings, and repeated blocks are rejected).

The sixth re-verification found more (fixed):

14. `unique_launch_block` still used prefix matching, so `/* taic-launch-fake */` could impersonate a launch. It was changed so the first token equals
    exactly `taic-launch`, and any marker mention inside a non-launch block is rejected (including a non-first-token mention next to a real block);
15. `DELIVERABLES` omitted the changed `tcenv/backends/metal/launch.py`, and the related regression omitted
    `tests/backends/metal/test_launch.py`. They were added (manifest 18 files, regression 10 files, 70 passed).

Blocker 12 (the P0 starting baseline was not recorded) **stayed open** from the fourth through the ninth round: it can be closed only if the plan owner/reviewer explicitly accepts the gap
and writes a waiver, or if a baseline is rebuilt and the acceptance is redone as a new phase. The current list, an audit snapshot, or an old HEAD must not be used as a stand-in. This round (the tenth)
closes it by the second path: the user said only "continue" and did not give a written waiver, so **the waiver is not used**. Before any new code change,
`P0/baseline_epoch.py --write` established the epoch baseline `p0-reacceptance-baseline-1` on the current real working tree
(complete HEAD `4a93ed2a4934fe526eedfcf4577de5dbd366e24a`, a `git status` snapshot, SHA-256 of 44 contract-surface files,
the `tracks.json` digest, and the registry/Track digest recomputed on site). The record states explicitly that "this is the real start of a new acceptance phase,
**not** the previously missing P0 starting baseline." Then `verify.py` independently checks that baseline (the record bytes are pinned, every file is rehashed,
the file set, path fingerprint, and groups are pinned, and every covered file is required to equal an **earlier** audit point `baseline_audit.sha256` item by item).
Finally the P0 acceptance is redone in full from the start as a new phase. The production and test contract surfaces had zero changes this round, so there is no second epoch. The original starting baseline
still does not exist. The historical gap is kept honestly in P0.md §7.2, which has left the working tree.

The seventh re-verification found more (fixed):

16. `_pytest` judged the pass count by substring (`"36 passed" in "136 passed"` is true). It was changed to parse an
    integer from the pytest summary and check equality. The contract self-check added a `136 != 36` negative case (self-check items rose from 11 to 12).

The eighth re-verification found more (fixed):

17. `DispatchRequest` did not enforce the registered schema's length limits on op_name/dtype/size, so it could produce a record with an illegal `$.request.size`.
    An over-limit request is now `semantic_unresolved`, and the detail is truncated to the schema limit (self-check items 12→13).

The ninth re-verification found more (fixed):

18. `msl-bundle` checked only the `host_tiling` role and did not reuse `HostTilingPlan.from_candidate`, and the positive fixture was not
    legal host tiling JSON. It was changed to real JSON, and the projection boundary reuses the existing closed-set check (including negative cases for non-JSON, unknown fields, an unknown
    workspace, and dtype);
19. the projection accepted a quoted include, which conflicted with the existing `screen_v2_source` allowing only `<metal_...>`. Quoted
    includes are now rejected, and a shared source stays an ordinary entry.

After the ninth-round fix, `verify.py` passed (manifest of 18 deliverable files + 9 historical records + 32 evidence files + 13 contract self-checks +
36 fixed nodes + 10 regression files, 70 passed). Blocker 12 was still open then.

After the tenth round (this round) closed blocker 12, a re-verification from scratch passed under the new acceptance epoch `p0-reacceptance-baseline-1`: a manifest of 21
deliverable files + the epoch baseline (44 covered files) + 9 historical records + 32 evidence files + 14 contract self-checks + 36 fixed nodes +
10 regression files, 70 passed, with no skip. The independent re-verification has signed done=true. P0 is therefore marked completed. P1 does not start
until P1 has its own permission.

Two small RLAR phases, contract first and then the resolver, with no GPU or model.

**Added**

- `tcenv/portfolio/{__init__.py,domain.py,candidate.py,dispatch.py}`;
- `tcenv/portfolio/schema/{semantic-domain-plan.v1,candidate-portfolio.v1,portfolio-dispatch-record.v1}.json`;
- `tests/shared/test_shape_portfolio_{domain,candidate,dispatch}.py`;
- the P0 acceptance package (verify.py, manifest.sha256, P0.md) is retired. The restore command is in `tests/support/golden/shared/retired.json`;
- the acceptance epoch baseline (blocker 12, the second path): `P0/{acceptance-baseline.json,acceptance-baseline.sha256,baseline_epoch.py}`.

**Positive cases**

- finite domain normalization, guard canonicalization, and variant/fallback projection;
- threshold−1/threshold/threshold+1, an odd tail, a fallback hole, and refuse fallback;
- the same candidate bytes do not change variant_id because of the author or the session; a different guard or entries change variant_id;
- a synonymous AST after swapping or flattening conjuncts gets the same guard_digest, and a semantically different guard gets a different digest;
- a child package with host_tiling takes msl-bundle, and a child package without a host takes msl-single; the parent package does not go through Track checks,
  and tracks.json and the track digest are unchanged;
- negative division and remainder, a zero divisor, shared-source projection, the original geometry path and digest, and a mapped-path conflict all have fixed cases.

**Fixed negative cases**

- overlap, an empty variant, an unknown guard/name/bucket, a missing entry, a duplicate or forged digest, and a non-canonical guard digest;
- `a-b<0` wrongly rewritten algebraically, host-semantic drift of a negative `rem`, division by zero, a missing shared dependency, and a projection path collision;
- the parent package wrongly handed to TrackRegistry, a child package missing host_tiling/workspace/taic-launch, and a Track digest changed by the portfolio;
- dtype/size outside the domain, an unknown request field, unknown evidence, multiple matches, and zero matches with no fallback;
- instance-resolved geometry wrongly treated as a stable variant key;
- the parent portfolio SHA reused as the variant candidate SHA;
- rejection when v2 `@variant`, a non-portfolio old bundle, or a forbidden architecture name is still present.

**Exit gate**

At the start of the phase, build a checkable baseline first (the complete HEAD, the working-tree manifest, the contract-surface SHA-256, and the tracks/registry/Track digest),
and recompute it independently in acceptance (do not regenerate the snapshot): every fixed CPU node passes, with no skip; the finite domain can be checked exhaustively and correctly; the related safe
regression passes; the P0 verifier and the independent reviewer pass. P0 produces no active manifest and no performance claim.

### P1: a real-Mac vertical slice of two specialized variants plus a general fallback

**Status: completed.** RLAR (actor `pi/kimi-code/k3.1-pro:xhigh`, reviewer
`pi/deepseek/deepseek-flash:xhigh`) ran a full 5 rounds. The actor red-teamed round by round and fixed blockers 20–24 (the JSON type of timing fields and `int()`
truncation, a bool impersonating 0/1, an empty list impersonating an object, and comments about digest recomputation and layered rejection that did not match the facts). The reviewer independently rewrote the attack script, tampered with every leaf of the six
evidence files, rebalanced the derived digests, and signed `done=true`. The main session then independently reran the full default `verify.py`, which exited 0 (189/189
negative cases, P1 CPU 18 + GPU 6 with no skip, P0 70, A6 55, A4 4, live==archived, HEAD still `4a93ed2`, and the evidence and test files were not
changed). The remaining non-blocking items were written into P1.md §7, which has left the working tree: the historical 167 groups of negative cases are still recorded as rejected for "any exception" (new groups assert a reason), the `slice` label of each run
is guarded only by the live comparison (a defense-in-depth gap), and raw timing does only type and protocol boundary checks (P1 does not publish a speedup).
The P1 acceptance package is retired. §7 and §8 blockers 1–24 are retrieved with the restore command in `tests/support/golden/shared/retired.json`.

**Historical pending record (closed, kept auditable):** independent re-verification raised twenty-four substantive blockers in sequence. All of them have been fixed in the code, the tests, or the verifier.

1. The lifecycle bound the instance contract of the default locator rather than the requested instance (`threshold` and `above` had the same
   `lifecycle.instance_key`, while `above`'s `lowering_profile_digest` differed). It was changed to derive the requested instance's `run_contract` before dispatch.
   The two instance identities differ from each other and equal the contract fingerprint.
2. The verifier did not recompute bundle/native/evaluation/run identity. Changing all four fields to 0 still passed. Independent recomputation was added
   (the candidate list plus the geometry pair plus the lifecycle, `SHA256(RFC8785(descriptor))`, and the result/combination document) together with 17 forged negative cases.
3. The `resource_unavailable` semantics of a single-source variant/fallback had been narrowed: an in-source launch over the limit threw instead of diverting. An opt-in `source_preflight` was added to
   `ExactDispatchResolver` (off by default, P0 behavior unchanged). It preflights in-source geometry with the real Metal launch
   resolver before the build, and CPU/GPU negative cases were added.
4. The `refused` negative case of `single_source_overflow.json` was not accepted and did not participate in live==archived. It was changed to a complete rejection
   record (the request + the complete dispatch record + the narrow-portfolio identity + zero build/execution). The verifier checks the closed set and independently
   replays it. `refused` participates in exact equality. Another 8 forged negative cases were added.
5. There was no out-of-semantic-domain rejection check on a real GPU. The GPU node `test_p1_gpu_an_out_of_domain_request_is_refused_without_
   fallback_or_device_work` was added (a real Metal adapter, `fp32` and an unnamed size, zero build and execution). The evidence
   `out_of_domain.json` is replayed by the verifier and included in the live comparison.
6. `_observed_dispatch()` folded two active stages with the same signature into a five-tuple, which limited what a multi-stage candidate can express. The dedup identity was changed to
   `(stage, five-tuple)`. The stage index enters the evidence and is aligned item by item by stage. A CPU node "both stages with the same signature are executed"
   and a negative case "one extra nonexistent stage must fail" were added.
7. The verifier did not recompute candidate/geometry identity (changing several fields together and recomputing the derived digests in sync still passed). A fixed slice now
   re-projects the candidate, rebuilds `geometry_pair`, and recomputes the candidate/geometry identity. 5 groups of coordinated forged negative cases were added.
8. Document counts and the evidence list were stale (three items / 5 nodes / 5 evidence files / 4 evidence files / a 15–16 item manifest). They were checked through as
   18 CPU / 6 GPU / 6 evidence files / an 18-item manifest.
9. The timing/dispatch protocol could be forged from the archive (the whole `report.benchmark` was treated as volatile). Only measurement numbers are excluded. `protocol` / `dispatch` / `measure_serial` / `rotation_sets`
   are kept and checked explicitly. 2 groups of coordinated forged negative cases were added.
10. The request contract and the schema-4 evaluation identity were not bound independently (`evaluation_fingerprint`, `lowering_profile_digest`,
    `task_pack_digest`, and `presentation_sha256` could be forged together). They are re-derived from the requested instance and checked. 6 groups of coordinated negative cases were added.
11. The P0/A6 regression had no exact pass-count gate. 70/55 are pinned, the bytes of 15 anchor test files are pinned, and a count-gate negative case was added.
    The independent review of `baseline_epoch.py` is also consistent with the single declared drift rule (exit 0, reporting only `dispatch.py`).

12. The resource negative case only counted the downstream adapter and did not prove the combiner never entered `evaluate_task`. The verifier file header and output still falsely reported the P0 scope.
    The "zero projection" wording of the same-source preflight was too strong. All three were corrected to the actual behavior (the rejection path's spy count at the combiner boundary is 0,
    the declared fallback happens exactly once and receives only the final fallback; the text was changed to "a temporary projection may be used for preflight, and rejection does not return the final projection").
13. "Coordinated multi-field tampering plus recomputing every derived digest" could still bypass the verifier (build evidence compared only same-source digests and only looked at whether entries "looked like geometry";
    Host Tiling checked only non-empty and the last path; the sidecar compared only three blocks and recomputed the archived digest from archived fields). It was changed to **independently rebuild** the expected value from the fixed candidate /
    DomainAuthority / selected projection / request contract (`ReconstructedRun`). Build evidence reuses
    `verify_evaluator_build` + `metal_contract(...).assemble()`. Host Tiling is rebuilt with `HostTilingPlan` and checks `N*4` on each use.
    `projection` / `evaluation` / `record` / `run_identity` / report fields are equal as whole documents. The evidence and run group key sets were changed to
    a closed set. Default negative cases rose from 48 to 81 (38 single-field + 43 coordinated groups, all recomputing derived digests before the check). All 16 new coordinated attacks this round
    were rejected.
14. The native descriptor, `evidence.loaded`, and the internal evidence of ABI/correctness/safety were still not checked independently (changing `backend_id`,
    replacing `descriptor.bindings`, changing the SIMD width / thread limit / threadgroup memory, falsely reporting a loaded artifact, `correctness.ok=true`
    while changing a case to a failure, and a non-empty `safety.violations` / `abi.violations` still counting as ok could all pass). Added: the native record and
    the descriptor are checked field by field independently (backend/kind/compiler/MSL version/thread limit/SIMD width/static threadgroup memory/
    `kernel_names`). `bindings` are rebuilt from the fixed candidate source kernel signature against the production `DTYPES` table and compared as a whole table.
    `evidence.loaded` must be empty. The `ok` of ABI/correctness/safety must be entailed by the internal evidence of `violations` / `cases` and
    must match the requested instance's tolerance, case set, seed, and element count. `verification` must be the harness's original "no checker" text. The related blocks were changed to
    a closed set. Default negative cases 81 → **120** (38 single-field + 82 coordinated groups). All 37 attacks this round that independently recomputed digests were rejected by semantic checks.
15. Build provenance, the MSL version, the timing-protocol text, the stage timeline, unknown compile/benchmark fields, and the compile-log claim had no independent
    semantic gate (`language_version` was witnessed by two fields still under review; `compile_profile` / `toolchain` / `builder_id` had no production rebuild;
    `coverage.scope`, the worst index, and `scaled_err` consistency were only weak checks; `protocol` / `dispatch` checked only a substring,
    and `rotation_sets` checked only a lower bound; the whole `timeline` was volatile, unknown compile/benchmark fields were neither compared nor rejected; a log could be written as
    0 bytes). Added: the MSL version is pinned as a toolchain fact and checked with the production probe in the real GPU phase. Provenance is rebuilt from the registered builder/target
    and is a closed set. coverage/worst/scaled_err converge. protocol/dispatch equal the v2 original text character by character. rotation_sets are rebuilt from the ABI.
    The timeline follows the mode's fixed sequence (only durations are excluded). compile/benchmark are a closed set. The compile log is bounded by the production template. Default negative cases 120 →
    **141** (38 single-field + 103 coordinated groups). All 18 attacks this round that independently recomputed digests were rejected by semantic checks.
16. Derived conclusions of measurement evidence were not checked against the production formula (samples could contradict median/mean/min/cv, noise_cv was decoupled from candidate.cv,
    attempts had no upper bound, a roofline bound could be changed and unknown fields stuffed in, and worst's got/want could be changed arbitrarily while the error was 0). Added:
    candidate statistics are rebuilt from the samples by the `interleaved` formula and the whole block must be equal. `noise_cv == attempt_noise(...)`,
    `noisy` is derived from that, `1 ≤ attempts ≤ BENCH_ATTEMPTS`, the roofline is rebuilt by `roofline(task, median_s, calibration asset)` and the
    whole dictionary is equal, worst's `want` is checked against the production `prepare_v2_case` reference output of the fixed case/seed, and `scaled_err` is recomputed with the production
    `scaled_error`. Default negative cases 141 → **152** (38 single-field + 114 coordinated groups). All 10 attacks this round that independently recomputed digests
    were rejected by semantic checks.
17. The measurement protocol and the fixed-slice facts still had holes (`noisy=true` but `attempts=1`, the repetition count chosen by the report itself, the request
    identity of an out-of-domain rejection trusting the sidecar, a compile-log digest wrongly treated as not recomputable, and `host.machine` checking only a prefix). Added: `noisy ⇒ attempts ==
    BENCH_ATTEMPTS`, `EXPECTED_REPS=3` fixes the repetition count, a rejected request is independently rebuilt from the fixed instance and compared as a whole document,
    the compile log is rebuilt byte for byte from the production template (size/sha256/duration_ms exact), and the host block equals this machine's `platform` facts field by field
    (shared by the run level and the document level). Default negative cases 152 → **164** (38 single-field + 124 coordinated groups, including 12 new groups of which two fully
    rebalance statistics/noise/roofline/digests by the production formula as measurement forgeries).
18. Floating fields and the fixed candidate output were not sealed (`device_warnings` as arbitrary text, `elapsed_s=-1`, and rewriting
    `worst.got` inside tolerance while rebalancing scaled_err). The main session converged on recomputing the warning with the production probe and moving it out of volatile,
    a finite non-negative check of elapsed, and `got==want==reference` plus the worst-first-element rule for a fixed exact candidate. Three new
    coordinated negative cases were added, and the stable live comparison is checked at the same time. Default negative cases 164 → **167** (38 single-field + 127 coordinated groups).
    The full default P1 verify has passed, awaiting independent re-verification.
19. Nobody checked the timing batch `iters` (it only required `>=1`, so changing it to `10**9` or `1` and recomputing the digest was accepted by the verifier). The main session
    found this on review. The production `interleaved` records a sample of each launch, so `iters × min_s` is one batch of wall clock. `choose_iters`
    also gives three rules: `kmax=4000`, `BATCH_WALL_BUDGET_S=1.6 s`, and a slow-kernel cap `kmin` (16 rotation groups in this slice).
    `iters` is now constrained by these three, and the pinned constants are cross-checked with `inspect.signature` + `BATCH_WALL_BUDGET_S`.
    Two coordinated negative cases were added (`10**9`, `1`). Default negative cases 167 → **169** (38 single-field + 129 coordinated groups). P1 does not publish
    a speedup. This item does not block P1's own publication predicate, but it is the same class of protocol-statement defect, and it was closed before P2/P3 reused archived timing.
20. The JSON types of timing fields could still be forged (`attempts=1.5` and `gpu_lock_wait_s=false`, after recomputing the three digests, both passed
    semantic acceptance and the stable live comparison at the same time). Found by this round's independent red team. attempts must now be a non-bool integer, and lock wait must be
    a non-bool finite non-negative number. Two default negative cases that are fully rebalanced and assert a specific rejection reason were added. 169 → **171**
    (38 single-field + 129 coordinated + 4 fully rebalanced measurement attacks). Forged negative cases moved into the GPU phase. CPU diagnosis no longer opens a Metal device.
    The original suspicion of quiet retry was refuted by real fallback evidence and the production loop (quiet is legal only the second time). The wrongly added
    `quiet ⇒ attempts == 1` of this round was withdrawn. The existing noisy rule was not weakened.
21. Integer semantic fields could still be truncated by `int()` or impersonated by a bool (when n_bad=-0.5, case.ok=true still passed, and this also covered
    nan_count/unwritten/n_elems/seed, worst.index, document.n, rotation_sets, and candidate.iters/reps).
    Found by the second-round reviewer and reproduced independently by the actor. Those fields now all require a non-bool integer before the value/range check.
    `_rebuilt_bench_stats` no longer calls int() before comparing. 10 default negative cases that recompute the digest and assert a specific reason were added.
    171 → **181** (38 single-field + 139 coordinated + 4 fully rebalanced measurement attacks). target_s uses a probe that is not archived.
    The document explicitly claims only the kmax/watchdog/rotation invariants that can be proved. It does not forge an exact rebuild of the final min_s against the probe.
    The worst.got document was updated in sync to say it is rebuilt from the fixed reference.
22. A bool impersonating a 0/1 number could still pass two evidence gates (allow=true, case/worst scaled_err=false, pipeline.stages=true;
    native static_tg_bytes=false was also accepted at the archive layer). Found by the third-round reviewer. A recursive strict JSON comparison was added and used for
    report/build/record/projection/evaluation/refusal/stable live. The types of every similar
    integer and numeric field of correctness numbers and the descriptor are also checked before conversion. 5 negative cases with specific reasons were added. 181 → **186** (38 single-field + 144 coordinated +
    4 fully rebalanced measurement attacks). As a side effect, the pinned target_s/watchdog values were changed to exact equality, and the production choose_iters AST
    cross-checks the 0.1 slow-kernel threshold, closing the false claim that the constant gate only checks a positive number.
23. An empty list could impersonate an empty JSON object (baselines/baseline_us passed both gates at once, and speedups passed the archive gate), and §7
    wrongly said every volatile field is recomputed. Found by the fourth-round reviewer. The three fields must now be a Mapping before they are required to be empty.
    3 negative cases with specific reasons were added. 186 → **189** (38 single-field + 147 coordinated + 4 fully rebalanced measurement attacks). The document now states
    that raw timing does only the type and protocol boundary, and that only the three report-derived digests are recomputed every time. A forgeable raw measurement is not packaged as an offline truth.
24. The digest-recomputation comment pointed at a nonexistent `_check_identity_documents`, and the coordinated docstring absolutized that only independent
    reconstruction can reject. Found by the fifth-round reviewer. It now points at the real assignment
    and comparison of `_reconstruct_run` / `_check_one_evidence`, and states that the production canonical/closed-set reader rejects some cases first and independent reconstruction rejects the rest. Text only. Tests,
    evidence, and assertions were not changed. Default negative cases stay **189**. The full default acceptance was rerun.

P1's acceptance gate **does not include** P0's 14 contract self-checks (`P0/verify.py: verify_contracts()`): item 11 of those requires the current working tree
to pass the P0 epoch baseline as a whole, and the `dispatch.py` extension P1 has declared necessarily violates it (P1 does not rewrite the P0 verifier). The substitute guarantee is
P0's 36 fixed nodes (including 13 dispatch nodes), the exact 70 of 10 regression files, the P0 manifest (only that one declared
drift is allowed), the byte-for-byte cross-check of P0 historical records and 44 shared files, and P1's own 79-file contract-surface check.

Current evidence: a real Mac Apple M4 Max, 18 fixed CPU nodes + 6 fixed GPU nodes (no skip) + live==archived.
`tcenv/portfolio/dispatch.py` is the only file that changed in the P1 start baseline (it was re-pinned in `P1/manifest.sha256`,
and P0's 36 fixed nodes continue to pass). P1 still does not activate the portfolio (no active manifest, no `portfolio_run.json`,
and no speedup publication).

**Added**

- `tcenv/taskcontract/portfolio_runner.py`: resolve → CPU geometry preflight → project →
  `evaluate_task`, returning `PortfolioDispatchRecord + TaskEvaluationResult`, and not creating an active manifest;
- `tests/shared/test_shape_portfolio_runner.py`;
- `tests/support/shape_portfolio_metal.py`: a fixed human candidate and a finite test domain;
- `tests/backends/metal/test_shape_portfolio_gpu.py`;
- `P1/{verify.py,manifest.sha256,evidence/}` and `P1.md`, which has left the working tree (`git checkout 8b648df70cda1d46e725fc0c19f03f31103e2880 -- tests/support/golden/shared/shape-portfolio-阶段验收/P1.md`).

**The real slice**

- one finite elementwise problem, two variants with different implementations and geometries, and one independent generic fallback;
- at least one variant uses the candidate's Host Tiling and the test OpSpec declares a workspace, taking `msl-bundle`; the generic fallback without Host
  Tiling takes `msl-single`; every MSL source carries its own `taic-launch`;
- two declared dispatch boundaries, one odd tail, and one hole in the candidate coverage.

**Must be verified**

- threshold−1/threshold/threshold+1, the tail, the coverage hole, and rejection outside the semantic domain;
- the actual provider/grid/threads/workspace and selection/dispatch parity;
- variant candidate/geometry/artifact identities differ and match the projection;
- the fallback really executes, but `provider=fallback`, and it does not enter the variant's performance or correctness credit;
- Host Tiling, read_write, workspace, guard, and the timing boundary keep their existing semantics.

**Fixed negative cases**

A forged provider, a wrong grid, parent/variant identities swapped, a fallback impersonating a candidate, an invalid artifact,
missing Host Tiling, and an out-of-domain request triggering fallback; a guard hit followed by a resource overrun when the fallback did not declare
`resource_unavailable`, and the fallback itself running out of resources again. A resource-preflight negative case must prove the diversion happened before
`evaluate_task` was called, and that only the finally selected projected candidate is built.

**Exit gate**

P0 has passed. Every required real GPU node executed, with no skip. The evidence contains the real device, a schema-4 report, the actual dispatch,
and the identities. The A4 geometry anchor and the A6 preserved-v1 anchor do not regress. The independent reviewer passes. P1 still does not activate the portfolio.

### P2-0: the evidence authority graph, the strict model, and a minimal Projector prototype

**Status: completed (the CPU-only prototype is complete and received ACCEPT from the independent reviewer in two rounds).** Final evidence: 39 handwritten-reason
negative cases, 1238 automatic mutations (1232 structured rejections + 6 legal volatile + 0 unchecked), P0/P1's 54 fixed
CPU nodes + 6 structure nodes + 1 P2-0 extension node, all passing with no skip. R1–R8 and the final F1–F6 are all closed.
The default acceptance command at the time was `uv run python -u tests/support/golden/shared/shape-portfolio-阶段验收/P2-0/verify.py`. That file has left the working tree. The restore command is `git checkout 8b648df70cda1d46e725fc0c19f03f31103e2880 -- tests/support/golden/shared/shape-portfolio-阶段验收/P2-0`.
This phase verified that the architecture in `docs/架构/证据验收方法-问题与架构建议.md` can eliminate a whole class of problems, rather than first refactoring P1's 5105-line
verifier. P1's verifier, evidence, manifest, and signature stay frozen. P2-0 does not change schema-4, the six RPCs, or the
Track/registry digest, and it does not create an active manifest or a performance claim.

The actual order is fixed as:

1. **P2-0A: a strongly typed evidence boundary and an authority graph.** First define strict types, closed-set fields, and the
   `frozen_input / derived / observed_stable / observed_volatile / external_secret` source classification for P2's new evidence.
   List trust roots such as candidate bytes, the OpSpec, DomainAuthority, ABI/device limits, the master seed, fresh execution, and the protocol epoch.
   Production writes and acceptance reads use the same strict model. Unknown fields and bool/number/container deformations must be rejected at one boundary.
   They cannot be repaired later by field-by-field `int()` / `float()`. The existing schema-4 report is handled first as a frozen input or a raw observation. The
   whole historical model is not reworked.
2. **P2-0B: a minimal Deterministic Projector.** Use the CPU-rebuildable part of the existing P1 human fixture as the new prototype:
   `FrozenInputs + RawObservations -> a complete derived view`. The derived report is generated by the single projection and compared strictly as a whole tree. A==B is no longer handwritten field by field. Identity and canonical rules continue to reuse the single production function, with frozen golden vectors. A complete readable report may
   be saved, but it is only a projection cache, not a second authority. A Raw Observation in an offline archive is still a self-report. It must never be marked as naturally unforgeable.
3. **P2-0C: trust-root perturbation and a classified mutation gate.** Default negative cases cover at least perturbations of the candidate source, the OpSpec/DomainAuthority, ABI/device
   limits, the freeze/plan binding, and the protocol epoch. Each root declares which conclusions must change with it. A missed rejection must also distinguish a legal
   insensitivity. A mutation of a derived field must be rejected by re-projection. A volatile field is handled by an explicit exemption. A negative case must assert a semantic reason. It cannot only
   catch an arbitrary exception. Raw timing and unseen generalization are explicitly handed to P2 fresh confirmation. Heuristics are not piled into the offline checker.
4. **After entering the main body of P2, add Hypothesis state-machine tests in sync.** Generate sequences of real DispatchManifest activation/revocation/recovery transitions.
   They supplement, and do not replace, the fixed crash-recovery negative cases, the real GPU nodes, and fresh confirmation.

**Prototype delivery and acceptance:** `tcenv/portfolio_evidence/projection.py` (the strict model and the deterministic projection infrastructure),
and, under `tests/support/golden/shared/shape-portfolio-阶段验收/P2-0/` which has left the working tree, evidence-model.md, verify.py, mutate.py, golden.json, mutation-report.json, and manifest.sha256 (the test copy of `golden.json` is `tests/support/golden/shared/acceptance-epochs/fixtures/p20/golden.json`; the whole-package restore command is `git checkout 8b648df70cda1d46e725fc0c19f03f31103e2880 -- tests/support/golden/shared/shape-portfolio-阶段验收/P2-0`), plus the shared-test extension this phase explicitly registers,
`tests/shared/test_shape_portfolio_evidence.py::test_p2_0_core_api_strict_json_and_numeric_boundaries`.
P0's fixed tests explicitly require `tcenv/portfolio/` to contain only the four files `__init__/candidate/dispatch/domain`, so the P2
evidence layer is independent as `tcenv/portfolio_evidence/`: it only calls the P0/P1 production resolver/projection. It does not form a second dispatch,
and it does not bypass the anchor by modifying a P0 test or renaming a new file. The main body of P2 uses an independent `tcenv/portfolio_validation/`,
because P2-0 has already sealed its own evidence package into two files. Continuing to add modules there would break the completed P2-0 acceptance. The new package only reuses
the production functions of P0/P1/P2-0. P3 performance starts a separate `tcenv/portfolio_performance/`, and each establishes its own closed file list and forbidden-architecture check.
P2-0 does not bypass the closed test set of P0/P1 by renaming a new test. The new node above was written into the P2-0 verifier and manifest as **P2-0's own
exact extension**. The default acceptance runs exactly P0/P1's 54 fixed CPU nodes,
the 6 nodes of `tests/shared/test_structure.py`, and that 1 extension node. skip/xfail/deselect are all forbidden. The new test calls only
the core API. It does not call P2-0 verify, so it does not form a pytest recursion. The P0/P1 verifiers are not edited back. Their
manifest and evidence stay pinned, and the fixed node ids and exact-count anchors are run. A later extension when entering the main body of P2 must still be declared separately.

**Exit gate:** a strict-type attack is rejected at the unified boundary; every declared trust root has a perturbation negative case; a derived field can be
intercepted by re-projection without a field-by-field comparison; the trust boundary between raw observations and derived conclusions is written into evidence-model.md; the P0/P1 historical files are unchanged; the independent reviewer
passes before the main body of P2 may start. The prototype's line count is not an acceptance target, and "it must be reduced to 500 lines" is not preset.

**What upstream already does (see `docs/架构/上游证据防伪测试盘点.md`):** cannbot's npubench and ops-perf have implemented and tested
the same class of mechanism — a private-key HMAC receipt plus `build_attempt_id` against replay, rehashing before accepting a result (TOCTOU),
stale evidence must leave an invalidation ledger with a reason, and a self-reported speedup is not trusted; it is recomputed from raw latency. The P2 evidence design should list these
as candidate mechanisms and combine them with "an externally pinned freeze/expected digest plus re-projection," rather than doing only one of them:
HMAC proves the receipt came from that controlled build, and re-projection proves the evidence is the deterministic projection of that input. The private key must be held by the upper harness.
It must not be placed in a directory the agent can write. The capability must not be claimed before a real receipt has been received.

### P2: independent unseen shards, fresh confirmation, activation, and recovery

**Implementation sub-phases (accepted piece by piece, not mixed and pushed all at once):**

- **P2-A (complete):** `PortfolioFreeze / ValidationPlan / CandidateTuneView`, freezing the candidate and isolating the two-stage shards;
- **P2-B (complete):** fresh rebuild/confirmation of independent unseen shards, and atomic confirmation evidence;
- **P2-C (complete):** DispatchManifest, the activation/revocation generation, and the coverage gate;
- **P2-D (complete):** the portfolio resume/observe sidecar, crash recovery, and idempotency;
- **P2-E (complete):** the full real-Mac acceptance, a review of the performance boundary, and an independent signature.
- **P2-F (the final re-record is complete):** a quiet-window re-record of golden/evidence/manifest after native64/V5/V6. 14/14
  archived and live fresh confirmations are all confirmed, 0 timing-blocked, 46 P2 CPU + 5 live Mac
  and the checkpoint lifecycle passed, and the full fast CPU suite was 4549 passed. The historical start-surface anchor still rejects
  the current drift as it was. The baseline was not rewritten to turn green. See `P2/F.md` (the P2 acceptance package has left the working tree; the restore command is in `tests/support/golden/shared/retired.json`).
- **P2-H (the ABI candidate-failure classification fix is complete):** `abi_error` is returned as a normal candidate report before the first dispatch.
  The runner no longer promotes it to a whole-search exception. The pack digest is unchanged. The new `P2-H/` directory uses one fresh master key.
  61 CPU + 9 real Mac nodes passed. The P2-G protocol's fresh benchmark recheck is 1.014475×.
- **P2-I (scratch closure re-record):** after candidate scratch entered the task pack, production evaluation imports the Host Tiling entry again. The closure is 79 files. After the fused GPU median was written into the evaluation report, the digest is `5512395852ea7608a6075e2b6b45dca9bd85f112210af336cf6f8f77f5fd811f`. The new directory,
  P2-I, which has left the working tree (the files the tests still resolve are in `tests/support/golden/shared/acceptance-epochs/fixtures/p2i`; the restore command is `git checkout 8b648df70cda1d46e725fc0c19f03f31103e2880 -- tests/support/golden/shared/shape-portfolio-阶段验收/P2-I`), re-recorded the closure, the 14 default-domain instances, and the softmax evidence with the same public master key as P2-H. P2-H and earlier evidence directories keep their original bytes. The design, the lifecycle, and
  the three measured conv2d groups are in [Reusing intermediate results and Scratch Workspace](中间结果复用与Scratch Workspace.md).
  The `done=true` of r1, r2, and r3 have all been voided. r3 missed the guard and the read-only input check after the coverage probe. The original `safety_violations()` is now called after the probe, compared with `_read_snapshot` of `load_initial`, and the three evidence groups were re-recorded. The allocator tolerates an old geometry that has no scratch field. The verifier's printed title that round was 66 CPU + 18 real Metal nodes (that is only the literal output of that round; the sum of each group's `expected` in the script was 131 CPU + 18 Metal then, and only later, after the portfolio group was added, became 139 + 23). The new F(4×4) `simdgroup_float8x8` candidate passed six cases, the fresh identity is `match`, and fresh relative to Torch-MPS is 1.2461×. The fresh of the same-algorithm recompute-U control is 1474.42 µs, against 617.29 µs for the global U, a global-reuse benefit of 2.3885×. After r4's final acceptance, `done=true` holds (`P2-I/review.json`, scoped only to the P2-I mechanism and the conv2d small+paper portfolio replay). These results are not a production speedup publication. `publication_allowed=false`.
- **conv2d small+paper portfolio (correctness has been measured; the performance generalization is not finished):** the candidate tree `tests/support/golden/metal/conv2d_portfolio/` has only the paper variant. The guard is exact equality of nine symbols. The source is byte-identical to the confirmed F(4×4) MMA fixture, SHA-256 `5fbfea6c501f6439e5abc69a18633d1d1f6c8205759d4add39ce723c749b5be2`. small is covered by an independent general F(4×4) fallback, reason `outside_candidate_coverage`, and the time is not recorded as a variant. The P2-I verifier's manifest includes the candidate tree, the helper, the CPU/GPU tests, and the two portfolio runs. Acceptance reruns these nodes. The archived run is small fallback 1264.88 µs, a latency ratio of 65.63 relative to Torch-MPS, and paper 608.83 µs, 1.2647×. The previous sample under the same protocol was 1255.56 µs / 64.73 and 612.69 µs / 1.2628×. There is no archived run file. It is only a reference. The rerun checks the stable identity and the 1.10 gate. It does not require wall-clock values to be equal one by one. The archived fresh is still 617.29 µs, 1.2461×. Final acceptance status: `manifest.sha256` was rewritten as 71 `DELIVERABLES` (the previous 59 lines were missing 12 new files). The full `verify.py` passed **139 CPU + 23 real Metal** nodes. The real Metal rerun was paper 612.28 µs (0.7897× relative to Torch-MPS, 0.6257× relative to MLX) and small 1272.53 µs fallback (62.78× / 398.69×). Both `stable_identity` values equal the archive field by field. r4's independent review `done=true` is in `P2-I/review.json`. `publication_allowed=false`. This `conv2d_portfolio` still had no small-specific MMA when P2-I ended. The later `tests/support/golden/metal/conv2d_small_mma/` already has a single-stage small variant. The performance generalization is still not finished. The record is in the section "the candidate portfolio of small and paper" of [Reusing intermediate results and Scratch Workspace](中间结果复用与Scratch Workspace.md).
- **P2-G (acceptance of the new timing protocol is complete):** an optional `per_launch_set_event` was added. A single-stage candidate uses one CommandBuffer per launch,
  and a SharedEvent per rotation group to keep the dependency. The default `single_buffer` is unchanged. Fresh confirmation uses an independent epoch 4.
  The P2-G acceptance package is retired. The restore command is in `tests/support/golden/shared/retired.json`. At the time that package bound a new pack digest of 74 files.
  The default 14/14 and the softmax golden+benchmark were all fresh confirmed. 60 CPU + 9 real Mac nodes passed.
  The paired median rose from 0.967986× to 1.009056×. The full fast CPU suite was 5135 passed, 13 skipped.
  The old P2/P3/P4 packages were not modified. That ratio is not a production speedup publication.

**Added**

- `tcenv/portfolio_validation/validation.py` (the schema id is a closed-set constant in the code, not a JSON schema file),
  `tcenv/backends/metal/portfolio_confirmation.py` (fresh rebuild and the activation expectation), and
  `taic/{portfolio_confirmation.py,portfolio_manifest.py,portfolio_store.py}`;
- a dedicated checkpoint/resume entry in `taic/shape_portfolio.py`;
- an explicit sidecar reader in `observe/shape_portfolio.py`;
- `P2/{verify.py,manifest.sha256,evidence/}` and `P2.md`.

**The independent-shard protocol**

1. **Two-stage isolation:** the generation and tuning stage mounts only `tune_shards` from the complete finite named pool onto the candidate. The retained
   unseen instance_keys do not land in the candidate working directory;
2. `opspec.json["sizes"]` states the complete finite instance pool from the start (including the named sizes of boundary/tail/hole), so
   the opspec/task-pack digest does not need to change in a later phase, and is not allowed to change. This plan does not dynamically generate new shape numbers;
3. first freeze the candidate bytes, the domain plan, the task pack, and the guidance digest, forming `portfolio_freeze_digest`.
   After that the candidate/Bundle is read-only;
4. Confirmation is an independent process using `master_seed + opspec_digest + portfolio_freeze_digest` kept by the harness.
   **It selects instance_keys that were not used for tuning from the declared named pool, and derives each shard's fresh input seed.** The plan/seed does not enter
   the task pack, agent_guidance, or a context the candidate can read;
5. verification covers threshold±1, the tail, the resource boundary, and instance combinations that were not used for planning. Every instance can be assembled by the existing
   `instantiate_v2`. The opspec must not be changed afterward, and symbol overrides must not be injected quietly;
6. resume may use only a saved plan/seed. A change of candidate bytes must produce a new freeze and validation plan;
7. before-and-after snapshots prove the task pack and guidance did not change. A shard must not be handed to the candidate early under the name "hidden." A `symbol_overrides` domain extension that truly hides shape numbers
   is outside this plan.

The complete finite instance pool is written in `opspec.json["sizes"]` from the start. Isolation concerns which instances tune the candidate, which remain for validation, and their seeds; it does not invent new shape values afterward.

```mermaid
flowchart TB
  pool["Complete finite named pool<br/>opspec sizes fixed from the start"] --> freeze["Freeze candidate, domain, task pack, and guidance"]
  freeze --> plan["Full ValidationPlan kept by the harness"]
  master["master_seed"] -. "Held only by the harness<br/>derives selection and fresh_seeds" .-> plan
  plan --> check{"Tune and unseen are disjoint<br/>required is a subset of unseen"}
  check -->|Fails| refuse["Reject the ValidationPlan"]
  check -->|Passes| tune["tune_shards"]
  check -->|Passes| unseen["unseen_instance_keys"]
  plan --> required["required_instance_keys<br/>boundary / tail / resource"]
  required -. "Every item must remain unseen" .-> unseen
  tune --> view["CandidateTuneView<br/>only freeze digest + tune_shards"] --> candidate["Candidate generation and tuning"]
  unseen --> fresh["Independent fresh rebuild / confirmation<br/>fresh seed per instance"] --> evidence["Validation evidence and activation decision"]
  secret["unseen keys, master_seed, and fresh_seeds<br/>never enter the task pack, guidance, or candidate context"] -.-> candidate
```

**Evidence and activation**

- every `(variant_or_fallback, instance_key)` has an independent fresh rebuild + fresh confirmation, using the existing
  identity comparator;
- `usage=benchmark`: execute `compare_confirmation_identity` and the existing timing confirmation gate; `usage=golden`: execute
  `compare_confirmation_identity`, and require `status=ok`, `cache_hit=false`, and `build.shape=full`. Do not
  call `confirmation_publication`, which requires a speedup/benchmark block;
- save the original schema-4 reports. PortfolioConfirmation/DispatchManifest are sidecars only;
- an atomic checkpoint per freeze, plan, evaluation, confirmation, and activation;
- missing, failed, expired, unknown, stale, or cache_hit evidence must not be active;
- every fallback reason must be really constructed and verified;
- **partial specialized coverage may be activated**, but every Semantic Domain instance must hit exactly one active variant, or
  hit an applicable and already verified `registered_implementation` fallback. A combination with a coverage hole and `fallback.kind=refuse`
  must not be active;
- sampled always keeps the sampled label.

**run/resume compatibility**

- the existing schema-3 `run_config.json` is not changed. `portfolio_run.json` is added in the same directory and bound to its digest;
- `active_portfolio_pointer.json` stores only `dispatch_manifest_digest` and `activation_generation`, as the
  active pointer. It does not copy or rewrite a single variant's schema-4 evidence;
- the front of `taic/resume.py::inspect_run` checks `run_dir / "portfolio_run.json"`. If it exists, it returns
  `{"resumable": false, "kind": "portfolio_run", "reason": "use portfolio resume"}`.
  `load_snapshot` raises `ResumeError` for the same sidecar. `taic/cli.py::prepare_resume` then turns a non-resumable result
  into `ResumeRefused(code=3)`. resume.py must not import cli in reverse. Both paths are fixed P2 CPU negative cases;
- the portfolio uses its own resume entry. The recovery behavior of old schema 1–3 runs is unchanged;
- observe reads the sidecar explicitly and records the per-shard provider, `credits_variant`, coverage, and invalidation records.
  The fallback reason / failure / unknown are in the shard evidence and the confirmation sidecar, not in `portfolio_run.json`.
  There is no SQLite migration.

**Exit gate**

Real unseen Mac shards and fresh rebuild/confirmation pass. Every checkpoint crash-recovery negative case passes. An already confirmed fresh batch is not completed a second time.
A revoked/stale/unknown manifest cannot be executed. The independent reviewer passes.

### P3: finite-domain performance governance and a second task

**Implementation sub-phases (status kept in sync):**

- **P3-A (complete):** the performance model and the two ledgers. `latency_ratio=candidate/baseline`, `speedup=baseline/candidate`.
  specialized uses the median of the per-shard ratios, and effective uses sum/sum. The usage allowlist, instance deduplication, a missing or extra shard,
  and the no-variant block have landed. `performance-policy.json` has frozen 1.10. 20 CPU nodes passed. The independent reviewer ACCEPT.
- **P3-B (the performance gate has passed):** the second tiled GEMM task. In the fresh evidence, the `fp16/paper/benchmark` ratio is 1.021 and
  the `fp16/small/benchmark` ratio is 0.817. Both are the candidate provider and `publishable=true`. small was about 1.33 before
  because `torch_mps` was placed in the same interleave as the candidate and MLX, which left the GPU frequency in a band less favorable to a launch-bound candidate.
  The current accounting still uses end-to-end wall clock: the candidate and MLX are in the same interleave, and the Torch MPS buffer and its own batch are both after this comparison.
  1.10 was not loosened. The early paper `identity_error`
  was closed by replacing the naive candidate. Runtime encoding optimizations (caching `MTLSize`, reusing the single-stage pipeline state,
  and an equivalent operation iterator) have landed. The small candidate median fell from about 5.85us to about 4.56us. In another xctrace diagnosis,
  candidate wall was about 5.64us and GPU about 3.30us, a wall-GPU gap of about 2.40us (not the same measurement as the 4.56us above).
  The remaining encoding cost and the kernel still need to be handled together. The diagnosis is in
  `P3/evidence/small-timing-diagnostic.json`. It is diagnostic only and must not be published. The ICB prototype hit an address fault.
  The direct epilogue experiment was still about 2.10. Neither was adopted. If kernel-only is added in the future, the candidate and the baseline must establish
  the same GPU measurement root and open a new epoch. The candidate path's cost must not simply be deleted. After Instruments was closed, xctrace succeeded.
  Standalone MLX also has non-empty GPU intervals, but tracing perturbation is significant and the interleaved attribution is not unique. Only diagnosis is allowed now,
  `P3/evidence/kernel-only-feasibility.json`. The full external consultation questions and the reproduction commands are in
  `P3/small-gemm-performance-consultation.md`. The fixed harness native batch encoder has been productionized (a single-stage buffer-only
  with no fill; everything else falls back). Python output consistency and launch hooks have fixed nodes. The official `GEMMKernel::run` small
  full-run correctness/dispatch passed. Those ratios of about 1.33 are old measurements in which `torch_mps` was still squeezed into the same interleave. They are kept in
  `native-batch-feasibility.json`. They are not the current gate. P3-B's gate at the time was the 0.817 / 1.021 above (P3-C's re-recorded numbers are in `P3/C.md`; the above is the historical record). A segmented commit measured worse. The NAX wrapper was stopped at the M5-only boundary.
- **P3-C (complete):** the full finite-domain fresh performance evidence, the two ledgers, and the per-shard device/dispatch/four identities of two tasks (`shape_portfolio_pointwise`, 7 finite-domain shards including fallback, and `tasks/gemm` `small` + `paper`) are archived (`P3/evidence/{pointwise-domain-performance,gemm-domain-performance,gemm-performance,paper-performance}.json`), including a real-GPU local-regression negative case and a live vs archived comparison. See `P3/C.md` (the P3 acceptance package has left the working tree. The `P3/evidence/*.json` and `P3/small-gemm-performance-consultation.md` cited in this section are retrieved by the same restore command in `tests/support/golden/shared/retired.json`). The historical contract-surface drift at the start of the P3 phase is kept as it was.

**Added**

- `tcenv/portfolio_performance/performance.py`;
- `tcenv/backends/metal/portfolio_performance.py`: real Metal shard measurement and per-shard evidence projection;
- `tests/shared/test_shape_portfolio_performance.py`;
- `tests/backends/metal/test_shape_portfolio_performance_gpu.py`;
- changes to `tcenv/backends/metal/runtime.py` and `tests/backends/metal/test_launch.py`: launch-encoding optimizations that do not change the timing boundary,
  and a fixed test of single-stage reuse and rebinding after fill.
- added `tcenv/backends/metal/native_batch.{py,m}`, `tests/backends/metal/test_native_batch.py`, and
  `tests/support/golden/metal/fixtures/gemm_small_steel.metal`; the composition root of `backend.py` and
  the execution-side native-call count of `track_adapter.py` were changed. The native path covers only single-stage buffer-only with no fill.
  Everything else falls back. Under the current timing accounting, the fresh ratios of both small and paper are already ≤1.10.
- `P3/{A.md,B.md,C.md,verify.py,manifest.sha256,evidence/performance-policy.json,evidence/gemm-performance.json,evidence/paper-performance.json,evidence/gemm-domain-performance.json,evidence/pointwise-domain-performance.json,evidence/small-timing-diagnostic.json,evidence/kernel-only-feasibility.json,evidence/native-batch-feasibility.json}` (32 closed deliverable files in all).

**Scope and accounting**

- exhaust one finite domain completely, and add a second fixed candidate task (one tiled-GEMM-class slice);
- only instances with `usage=benchmark` enter the performance comparison. golden-only must not enter;
- the candidate and the registered baseline use the existing interleaved, rotation, first-quiet-attempt, and same-device accounting;
- fallback timing is reported separately. It never counts toward a generated variant's speedup.

**The performance gate**

`performance-policy.json` is frozen before P3 starts. It must not be loosened during implementation. The per-shard regression ratio of the Mac portfolio is fixed at
**1.10**. `timing_uncertain`, unknown, a missing baseline, and any correctness or dispatch failure all block publication.
`PerformanceReport` gives a verdict per shard (the reason for a failure and for unknown), and reports the latency ratio and the fallback
time/count ratios (`fallback_time_fraction`, `fallback_count_fraction`) under the two ledgers. Each shard's candidate/baseline median,
`noise_cv`, and `worst_scaled_err` are recorded in the evidence document of `shard_evidence_document`. The coverage kind is recorded on
the confirmation/manifest subject. The performance report does not have this item.
Performance must be split into two ledgers: `specialized_hit_speedup` describes only the shards that hit a specialization;
`effective_end_to_end_speedup` includes the actual fallback execution under the same semantics, inputs, and timing boundary, and describes the effective end-to-end
result. The latter is not a variant speedup, and it must not be used to dress up the former. A geomean can only be descriptive. It cannot be the only gate, and it cannot hide
a local regression.

| Comparison | `specialized_hit_speedup` | `effective_end_to_end_speedup` |
| --- | --- | --- |
| Scope | Only specialized-hit shards with `provider=candidate` | All benchmark shards, including fallback work actually executed |
| Aggregation | Compute `candidate_us / baseline_us` for each hit, take the median of those ratios, then take its reciprocal | Compute `sum(candidate_us) / sum(baseline_us)` over all shards, then take its reciprocal |
| Fallback credit | Excluded from the numerator, denominator, and variant correctness | Represents real end-to-end work only; still never counts as variant correctness or speedup |
| 1.10 gate | Every candidate shard independently satisfies `latency_ratio <= 1.10` | Every benchmark shard, including fallback shards, independently satisfies the same gate |
| Role of the aggregate | Describes specialized hits and cannot pass the gate by itself | Describes the effective whole and cannot pass by itself or hide a local regression |

Here `PerformanceReport.publishable` means only that this performance report passed the local per-shard gate. The historical P3-B `publishable=true` has the same meaning. It is not permission to publish a speedup externally: the external statement remains `publication_allowed=false`, and publication still requires the unique fresh confirmation / publication predicate.

**Exit gate**

Per-shard correctness, dispatch, and performance of both tasks all pass. The archived and fresh performance evidence agree. The P0–P2
anchors do not regress. The independent reviewer passes.

### P4: Qingwei NPU offline data and protocol simulation

**Added**

- `tests/support/npu_sim/shape_portfolio.py`;
- `tests/shared/test_shape_portfolio_npu_sim.py`;
- `P4/{verify.py,manifest.sha256,evidence/}` and `P4.md`, which has left the working tree (`git checkout 8b648df70cda1d46e725fc0c19f03f31103e2880 -- tests/support/golden/shared/shape-portfolio-阶段验收/P4.md`).

Reuse P0's domain/identity/resolver and P2's validation/manifest negative cases, and connect the existing fake-NPU source/
bundle protocol and the replay mechanism of `docs/架构/清微NPU数据模拟-v2/`. The old `清微NPU数据模拟` package was retired with the v2 protocol migration. The restore command is registered in `retired.json`. Do not change the proto, the six RPCs, field numbers, HMAC,
BlobChannel, or the remote EvalReport.

**Exit gate**

The offline simulation and the existing remote conformance all pass. Evidence is fixed at `simulated=true`, `publication_allowed=false`,
and `npu_p0.status=blocked`. There is no real-device correctness, timing, speedup, or publication field. P4 does not lift NPU-P0.

## 5. Acceptance discipline of every phase

Each phase's verifier must:

1. check the complete manifest and the file SHA-256;
2. pin the exact node id and the pass count. A required node that skips is a failure;
3. include stable negative cases, to prevent deleting a node, dropping a combination, a fake digest, crediting a fallback, and swapping identities;
4. for real GPU evidence, check the device, the actual dispatch, the provider, and the candidate/geometry/artifact/evaluation identities;
5. compare archived and live evidence field by field or by an explicit tolerance. Do not trust only the actor's self-report;
6. new evidence may be generated only by an explicit `--record-evidence`, then an explicit `--write-manifest`. An ordinary verify does not change the archive;
7. a GPU or skipped phase can only diagnose. It cannot write completed;
8. the reviewer independently checks the implementation and the evidence, and is not deceived by a renamed test, a skip, an xfail, or a weakened assertion.

Each phase also runs the related focused regression. P2/P3 run the full fast CPU suite and the related full Metal GPU suite. Existing sandbox
ps/AF_UNIX/host permission failures are classified item by item. A new failure must not be passed off as an environment problem.

## 6. The final definition of done

Only when P0–P3 have all passed, and the P4 offline boundary has also passed, may it be claimed that the Mac side has a first shape portfolio:

- the candidate planner can produce several variants that can coexist and whose identities are stable;
- every legal request is exactly-one dispatch. overlap/unknown/unmatched are not guessed;
- outside the semantic domain is rejection. Outside the candidate coverage domain there is an independently verified generic fallback, or an explicit rejection;
- unseen shards are independent and replayable. Conclusions of the finite domain and the sampled domain are not confused;
- both variant and fallback have independent fresh evidence. active/resume/revoke can be recovered;
- per-shard correctness, performance, failure, unknown, and the fallback rate are auditable;
- the existing single candidate, preserved v1, schema 4, fresh confirmation, and the publication gate have not regressed;
- Qingwei still has only simulated evidence, and NPU-P0 is still blocked.
