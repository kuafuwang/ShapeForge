[English](shape-portfolio研究.en.md) | [简体中文](shape-portfolio研究.md)

# Learning the KDA/CAKE2 shape portfolio: domain planning, exact dispatch, and unseen-shard validation

Status: **research notes. Implementation status follows `docs/架构/shape-portfolio实施计划.md` (P0–P4 already have acceptance records).** This document does not modify the historical R0–R6 plans, and it does not change the completed A1–A6, Track, schema 4, fresh confirmation, or NPU-P0 status. The Qingwei NPU can still only simulate flow, data, protocol, and identity.

## Vocabulary

| Term | Meaning in one sentence | Where it is used |
| --- | --- | --- |
| ShapePlanner | The candidate's own shape planner, deciding which shapes form a group and which implementation serves it; not a harness algorithm library | §4, §5.2 |
| coverage bucket | A group of shapes in the coverage plan, associated with a candidate implementation and guard | §4, §5.2 |
| guard / applicability | A variant's applicability condition, evaluated with closed-set expressions rather than matching a kernel pattern by name | §5.2–§5.4 |
| variant | A specialized implementation with a stable identity that can be built and validated independently | §5.2–§5.3 |
| retained variant | A variant retained in the portfolio after validation, not a temporary best left over from search | §1, §4 |
| unseen / held-out shard | A shard hidden from generation and tuning and used only for independent validation; required boundary/tail/resource instances must remain here | §1, §5.6 |
| exact dispatch | Evaluate every active guard: exactly one match runs a variant, while multiple or undecidable matches are refused | §5.4 |
| fallback | An independently validated general implementation for zero matches or a declared resource failure; never credited as variant success | §5.5 |
| shard | One instance unit of validation or performance accounting, judged separately rather than hidden by an average | §5.6–§5.7 |
| fresh confirmation | Rebuild with a fresh input set, check identity, and measure again; distinct from the search best | §5.3, §5.7 |
| canonical key | A normalized stable key that prevents different spellings of the same semantics from producing different identities | §1, §5.2–§5.4 |

## 1. Conclusion: imitate the combination, do not copy the source

Learn the KDA/CAKE2 combination of **planner → specialization portfolio → exact dispatch → correct fallback → domain validation**, and attach that way of running to the local Candidate/ExecutionGeometry and evidence base.

- **Learn from KDA**: a general shape planner coexists with exact specializations. Each retained variant is identified by a canonical shape/layout/device/mode key. When no suitable retained variant exists, an independent, semantically correct general implementation takes over.
- **Learn from CAKE2**: a variant carries applicability and a stable tiling key. Candidate search/evolution may produce many implementations, but only an independently validated variant may enter the usable portfolio. Results are recorded by domain, rather than leaving only one global best.
- **Fill in a general control plane locally**: upstream has no unified VariantRegistry, DispatchManifest, or held-out shape gate that can be moved over directly, so those general interfaces are implemented locally, while the runtime behavior imitates the upstream pattern above.

Locally we already have Candidate, ExecutionGeometry, CanonicalBundle, an independent fallback geometry, dispatch parity, TaskLocator, and schema-4/fresh confirmation. New work is concentrated on **the candidate ShapePlanner, a candidate-level variant portfolio, exact dispatch, and unseen-shard validation**. It does not need to change how expressive a candidate kernel can be.

## 2. Summary of the upstream source audit

### 2.1 KDA workflow

- `docs/agent-flow.md:14-48` is the task, candidate, evidence, and promotion workflow. It is not a shape registry or a dispatcher.
- `skills/ncu-report-skill/helpers/list_flashinfer_workloads.py:131-192` does coverage statistics by workload tuple and picks representative points. The method "every dispatch path must have evidence" is worth borrowing. It is not hidden-shape validation.
- `scripts/export_huggingface.py:70-90,271-273` provides an immutable snapshot/package identity method. It does not provide variant applicability or out-of-domain execution semantics.

### 2.2 KDA kernels

- `kda-cake-cute/impl/planner.py:179-340` has real shape-only planning. `impl/forward.py:902-1006` forms a plan cache key from shape/layout/device/mode. Planning and cache identity can be borrowed. They cannot be used to claim that a general registry exists.
- `kda-cake-ptx/kda_ptx/scheduler.py:1425-1437` and `fallback.py:17-107` show a clear boundary: "if there is no retained module, take an independent correct implementation." `static_runtime.py:199-230` only lets a selected configuration return a retained module.
- `kda-tirx-bwd/kda_backward_packed.py:12446-12540` chooses a specialized or general path by semantic conditions such as divisibility, a complete chunk, and head relationships. It is a fairly complete example of a portfolio structure.
- `bench.py:54-64` uses fixed shapes. `--seed` only changes input values. It does not change shape. Tail/boundary tests are therefore also not a held-out shape proof.

### 2.3 CAKE2

- The variants in `agents/cake-evo.md:288-297,356,565-581` are mainly search branches, traces, and the final best path. They are not a shape-indexed persistent registry.
- `skills/ascendc-evaluation/scripts/evaluate.py:228-249,634-685` evaluates fixed test cases and aggregates them. It has no train/hidden shape split and no unseen-portfolio validation.
- `skills/cake-evo/references/meta_prompts/strategies/perf_02_adaptive_tiling.md:477-491,621-648` and `dtype_03_tilingkey_dispatch.md:182-214` show the method of applicability, a stable key, and exact dispatch. They are strategy examples, not portable general infrastructure.

## 3. Local assets already present, and the real gap

The table below is the inventory before implementation. P0–P2-F have already filled in the variant guard, exact dispatch, unseen shards, and portfolio resume. Current status follows the opening of `docs/架构/shape-portfolio实施计划.md`. An ordinary `taic resume` that sees `portfolio_run.json` has `resumable=false`, because of `use portfolio resume` (`taic/resume.py`).

| Capability | Reusable asset | Gap at the time |
|---|---|---|
| Semantic domain | Full OpSpec v2 digest, `sizes.usage`, explicit dtype/size rejection (`tcenv/opspec/v2.py`) | Shape/layout/resources were not planned into tune/validation shards |
| Candidates and variants | `CandidateArtifact`, `CanonicalBundle`, candidate/geometry/bundle/artifact identity | No variant guard, `variant_id`, or portfolio registration |
| Geometry and execution | `ExecutionGeometry.when`, a closed expression evaluator, actual dispatch/provider parity | `when` only controls stages inside a single candidate. It is not one-of-N variant dispatch |
| Fallback | An independent fallback ExecutionGeometry and an independent identity | It is a geometry alternative of a single build, not a vendor/legacy-implementation fallback when the declared domain misses |
| Validation | Fixed cases, a fresh input batch, G0, and real Mac evaluation | A fresh seed does not change shape. There is no unseen shard, tail/resource boundary, or fallback-rate acceptance |
| Resume and evidence | TaskLocator, run_config, resume, schema 4, fresh confirmation | Resume currently restores a single best. It does not restore the domain plan, the variant registry, and the dispatch manifest |

`tcenv/track/registry.py` must still describe only the delivery mechanism. Do not stuff op/shape/tiling into a Track, and do not introduce `PatternResolver`, `LoweringRuleRegistry`, `StagePartitioner`, or `TileConnector`. v2's rejection of `@variant` should stay: it prevents a second task contract, and it does not reject a **portfolio inside a candidate Bundle**.

## 4. The model to imitate: the candidate plans, the harness validates, a general implementation is the backstop

The way it runs corresponds directly to the KDA/CAKE2 method:

1. The candidate `ShapePlanner` reads the Semantic Domain, plans coverage buckets by shape/layout/resources and the candidate's own algorithm structure, and decides which implementation, Tiling, Host Tiling, and ExecutionGeometry each bucket uses.
2. Each bucket becomes a variant with an applicability guard and a stable key. Multiple variants may coexist. A single global best is no longer the only thing kept.
3. When a request arrives, match a retained variant exactly by the canonical key. On a miss, take the general correct implementation that the candidate declared and that has been validated, or refuse explicitly.
4. The harness does not design tiles for the candidate. It independently checks the domain, guard, identity, exactly-one dispatch, fallback, and evidence, and it validates generalization with shape shards the candidate did not use for planning.

This combines KDA's "retained specializations + generic correct path" and CAKE2's "applicability + variant key + independent evaluation" into the same candidate delivery model.

This main chain connects candidate planning, independent validation, and exact runtime dispatch. Declared coverage and evidence coverage are still two different things.

```mermaid
flowchart TD
  domain["OpSpec Semantic Domain<br/>the complete legal input set"] --> planner["Candidate ShapePlanner<br/>the candidate plans its own coverage"]
  planner --> portfolio["PortfolioCandidate<br/>variants, guards, independent fallback"]
  portfolio --> validation["Independent harness validation<br/>identity and unseen shards"]
  validation --> evidence["Validated variant evidence"]
  validation --> manifest["DispatchManifest<br/>activation / replay"]
  portfolio --> resolver["ExactDispatchResolver"]
  evidence --> resolver
  request["Canonical Semantic Instance"] --> resolver
  resolver --> decision{"Result of every guard"}
  decision -->|"Exactly one"| variant["Execute the matching variant"]
  decision -->|"Zero matches"| fallback["Applicable registered fallback<br/>otherwise dispatch_unmatched"]
  decision -->|"Multiple / unknown"| reject["Typed refusal<br/>never guess by priority"]
  request -->|"Outside domain / unparseable"| reject
```

| Product or decision | Who produces it | Who checks it, and what that checker must not do |
| --- | --- | --- |
| Coverage plan, guards, and variants | The candidate ShapePlanner and delivery package | The harness parses and validates them; it never divides shapes, chooses algorithms, or fills in tiling for the candidate |
| Independent general fallback | A general implementation explicitly registered in the candidate Bundle | The harness independently validates its correctness, identity, and applicable reasons; it is not variant success |
| ValidationPlan and fresh seeds | The harness derives them from the frozen portfolio | The candidate sees only `CandidateTuneView`; unseen and required instances never enter the tuning view |
| DispatchManifest | The harness derives it from passing portfolio evidence | Candidate self-reports and search bests cannot activate it; missing, failed, or unknown evidence blocks activation |
| Each runtime selection | ExactDispatchResolver evaluates every guard | The harness records the actual provider and reason; it never guesses among multiple matches or sends an out-of-domain request to fallback |

### The three "domains" must stay separate

1. **Semantic Domain**
   - Defined by the OpSpec: which dtype, shape, layout, attrs, and numeric semantics are legal.
   - An out-of-domain request can only be `unsupported_contract_capability`. A vendor implementation cannot turn illegal semantics into legal ones.
2. **Candidate Coverage**
   - Declared by the candidate portfolio's variant guards and fallback.
   - The candidate may freely decide the algorithm, fusion, Tiling, Host Tiling, and ExecutionGeometry. The harness does not choose those implementations for the candidate.
3. **Validated Coverage**
   - Decided by the independent validation plan and the actual fresh evidence.
   - Declared coverage is not the same as validated coverage. A finite sample is not a proof of the whole continuous domain. An unvalidated region can only be refused, or can take a registered and tested fallback. It cannot be counted as generated-kernel success.

The identities of these three domains must enter `opspec_digest`, `portfolio_candidate_digest`, and `dispatch_manifest_digest` separately. They must not be mixed into one digest.

## 5. Recommended components

### 5.1 SemanticDomainPlan

Derived from the OpSpec and TargetAbiLimits. It does not read candidate tiling:

```json
{
  "schema_id": "tcenv.shape-domain-plan.1",
  "planner_version": 1,
  "opspec_digest": "...",
  "target_abi_digest": "...",
  "normalization_version": 1,
  "domain_kind": "finite|sampled",
  "validation_shards": [
    {"shard_id": "...", "usage": "golden|benchmark"}
  ]
}
```

The registered schema that was implemented is `tcenv.semantic-domain-plan.1`: it has no `planner_version` and no `validation_shards`. `target_abi_digest` became `target_generation_digest`. Domain points live in `instances[]` (each point carries `semantic_instance_digest` and `target_abi_digest`). `domain_kind` registers only `finite|non_finite`, and only `finite` can be activated. Validation shards are P2's independent `ValidationPlan`. They do not belong to the domain plan.

Responsibilities:

- canonicalize shape/layout/stride/dtype/attrs and resource bounds;
- separate correctness from benchmark, and do not let a golden-only shape enter a performance claim;
- make the finite enumerated domain and the non-exhaustive domain explicit;
- provide a domain description for independent validation, and do not choose tile/grid/threads for the candidate.

### 5.2 Candidate ShapePlanner + PortfolioCandidate (candidate Bundle)

The candidate first generates `coverage_plan` with its own ShapePlanner. It imitates KDA's shape-only planner, splits the semantic domain into buckets the candidate considers meaningful, and chooses an implementation for each bucket. This planning output belongs to the candidate. It does not belong to a Track or to an algorithm library of the harness. The harness then only validates that it is explicit, evaluable, buildable, and provable.

The candidate adds an optional `portfolio.json`. It does not need a new Track, and it does not change the OpSpec:

```json
{
  "schema_id": "tcenv.candidate-portfolio.1",
  "domain_plan_digest": "...",
  "coverage_plan": {
    "planner_id": "candidate-owned-planner",
    "planner_version": 1,
    "buckets": [{"bucket_key": "...", "guard_digest": "..."}]
  },
  "variants": [
    {
      "variant_key": "diagnostic-name-only",
      "guard": {"expr": "...", "digest": "..."},
      "entries": ["device/a.metal", "host/execution_geometry.json"]
    }
  ],
  "fallback": {"kind": "registered_implementation|refuse", "implementation_id": "..."}
}
```

The fixed envelope entry that was implemented is `coverage_plan/portfolio.json`: `planner` is at the top level (the planner identity of each variant is injected at parse time), and each variant must also declare `bucket_key` (`geometry_entry` may be null). The authoritative shape is in `docs/架构/shape-portfolio实施计划.md` §3.2.

The candidate owns the coverage plan, the guards, and the implementations. A guard only describes the applicable domain. It may use the closed-set evaluator in the existing `track/expr.py`. It is not a kernel pattern, and it does not restrict loops, state machines, or persistent implementations. Multi-stage `ExecutionGeometry.when` continues to control stages inside a variant. It is not mixed with the portfolio guard.

### 5.3 VariantRecord and identity

Each variant binds at least:

- `domain_plan_digest` and a canonical `guard_digest`;
- `candidate_sha256`, `geometry_identity`, and `bundle_digest`;
- `artifact_set_digest` including the frozen geometry;
- evaluation identity, target/device generation, and an independent fresh confirmation.

`variant_id` should be derived from the canonical content above. A human name is diagnostic only. v2 no longer uses a LoweringProfile or a variant factory as variant identity.

A candidate submission cannot become the active registry directly. First generate a `PortfolioCandidate`. Only after it passes build, correctness, dispatch, and hidden-shard acceptance is an activatable `DispatchManifest` derived.

### 5.4 ExactDispatchResolver

The input is not only shape. It also includes the canonical semantic instance, layout/stride/attrs, target_id, and ABI/resource generation. The resolution order must be fixed:

1. The request is outside the Semantic Domain: `semantic_unresolved` or `unsupported_contract_capability`;
2. Evaluate every active guard inside Candidate Coverage;
3. Multiple matches: `dispatch_overlap`. Do not guess by priority;
4. Exactly one: check the variant/evidence identity and execute that variant;
5. Zero matches: only a fallback that is registered and applies to that request reason may execute, otherwise `dispatch_unmatched`;
6. A guard/request field is unknown, or the evidence cannot be decided: `dispatch_unknown`. That is not candidate success.

Registration time also checks guard overlap, unknown fields, an empty variant, a guard that cannot be canonicalized, and missing evidence. Runtime must not skip the actual identity/selection/dispatch parity just because registration already checked.

### 5.5 DomainFallback

This is not the same responsibility as the current independent fallback ExecutionGeometry. It must be modeled separately:

- `kind=registered_implementation`: an implementation ID/version, canonical params, and task-pack/evaluation identity;
- `kind=refuse`: an explicit refusal;
- trigger reasons distinguish `outside_candidate_coverage`, `resource_unavailable`, and `variant_unavailable` (all three are registered in the reason vocabulary, but the current resolver derives only the first two from the execution phase; `variant_unavailable` is also an outcome);
- anything outside the Semantic Domain is always refused. It does not trigger fallback;
- the fallback itself must pass correctness and the necessary negative/tail tests;
- the result records `provider=fallback`, the reason, and the implementation identity. Fallback time or success must not be counted as generated-variant correctness/speedup.

The existing baseline registry is a timing baseline. It does not automatically become a correctness fallback oracle.

### 5.6 UnseenShardValidation

Validation shards are produced independently by the harness. They cannot be chosen by the candidate planner, and they cannot enter the task pack or agent guidance:

- training/tuning shards are separate from final validation shards;
- validation uses a fresh seed, guard threshold±1, odd/tail, resource boundaries, and unseen shape/layout combinations;
- `hidden` means unused for generation and tuning. After the fact, planner_version, seed, and the exact shards must be recorded for replay;
- a registration check of a finite discrete domain only reports `exhaustive_finite_point_check`. A non-exhaustive domain cannot even pass the domain plan now (`domain_kind=non_finite` is a typed rejection). There is no sampled channel, and it must not be written as a whole-domain proof;
- every declared fallback trigger reason must actually construct a negative case;
- an unseen-shard failure, a miss, a multiple match, or unknown evidence cannot be hidden by an average.

### 5.7 PortfolioConfirmation and DispatchManifest

Each variant still uses the existing unique builder, schema 4, evaluation identity, and fresh confirmation. The portfolio layer adds an independent confirmation sidecar (in the archive, `tune-confirmations.json` / `unseen-confirmations.json`). It does not stuff free fields into schema 4.

Suggested derivation:

```text
portfolio_set_digest = SHA256(canonical({
  domain_plan_digest,
  ordered [guard_digest, candidate_sha256, geometry_identity, artifact_set_digest],
  fallback_identity,
  dispatch_rules_version
}))

dispatch_manifest_digest = SHA256(canonical({
  portfolio_set_digest,
  validation_plan_digest,
  per_variant_confirmation_digests,
  activation_generation
}))
```

`DispatchManifest` contains only portfolio evidence that has passed, plus an explicit state (validated/active/revoked). resume/replay/observe uses `dispatch_manifest_digest` as one of the primary keys, and records the variant, provider, fallback reason, and evidence state of every actual resolution. What was implemented takes `portfolio_freeze_digest` + `validation_plan_digest` + subjects sorted by `instance_key`. There is no `portfolio_set_digest` layer (`taic/portfolio_manifest.py`).

Performance results are shown by shape/shard and by variant. An aggregate may be given as well, but the worst item, failures, unknown, fallback rate, and coverage type must be given at the same time. A single best point or one geomean must not stand for the whole domain.

## 6. Suggested minimum vertical slice

Start with one real Metal task and two candidate variants plus one independent fallback:

1. The same OpSpec/reference/ABI. Candidate A covers a small dimension range. Candidate B covers another dimension range;
2. threshold-1/threshold/threshold+1 and an odd tail validate exactly-one dispatch;
3. A zero match inside the domain takes the registered fallback. An out-of-domain request is refused explicitly;
4. Construct negative cases such as guard overlap, an unknown shape field, a broken artifact, and a fallback misrecorded as the candidate;
5. Finally add a fresh shape shard that did not participate in variant design, and do a fresh rebuild/confirmation.

Prefer to reuse `msl-bundle`'s multi-file delivery. Do not add an `msl-portfolio` Track. The existing single-candidate semantics of `msl-single` stay unchanged.

## 7. Recommended implementation order

- **P0: contract and negative cases (offline)**: DomainPlan, PortfolioCandidate, VariantRecord, guard/identity, the exact resolver, and fallback types. Do not run GPU/NPU.
- **P1: a real Mac dispatch vertical slice**: two variants + fallback, real build/correctness/actual dispatch parity. Pin the CPU negative cases first, then run real Metal.
- **P2: hidden shards and portfolio evidence**: an independent validation plan, portfolio confirmation, a dispatch manifest, resume/replay/observe.
- **P3: finite-task rollout and performance governance**: per-shape performance comparison and a regression gate. A total average must not hide a local regression.
- **P4: Qingwei offline simulation**: reuse only domain/identity/protocol tests. NPU-P0 stays blocked until the real device, toolchain, baseline, and timing contract are all in place.

## 8. Questions that were still open before implementation

These five questions were closed by P0–P2. P3-B/P3-C were also completed as P3 in `docs/架构/shape-portfolio实施计划.md`. That performance package has left the working tree. The restore command is in `tests/support/golden/shared/retired.json`. What remains open is NPU-P0 (still blocked).
The original questions from the draft are kept below:

1. Which layout/stride/attrs guard canonicalization must cover, whether the existing expressions are enough, and that a missing case should extend the expression language rather than allow free text.
2. Whether partial Candidate Coverage may be activated; if it may, what fallback evidence the uncovered region must have.
3. How registered-fallback implementation registration is distinguished from a vendor baseline, so a timing baseline is not mistaken for a correctness fallback.
4. Who keeps the hidden-shard seed, when it is disclosed to the candidate, and how to prove it did not enter the task pack/guidance.
5. How the activation/revocation generation of DispatchManifest enters run_config/resume without modifying the six RPCs, field numbers, HMAC, BlobChannel, or schema 4 free fields.

After those questions are solved, the implementation should look like the KDA/CAKE2 shape portfolio: the candidate plans and keeps multiple specialized implementations, an exact key decides the execution path, a general correct implementation handles uncovered inputs, and independent unseen shards decide whether those capabilities are actually trustworthy.
