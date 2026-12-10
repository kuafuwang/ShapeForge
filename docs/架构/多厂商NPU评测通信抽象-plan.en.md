[English](多厂商NPU评测通信抽象-plan.en.md) | [简体中文](多厂商NPU评测通信抽象-plan.md)

# Multi-vendor NPU evaluation communication abstraction plan

Status: the original design date is 2026-10-27, and the later text retains phase-by-phase implementation records. It was organized from Qingwei TX81/TX82 vendor materials
(**not checked into the repository**, kept locally in `docs/tsm/`; this page cites only conclusions and page numbers) and the `tcenv.remote.v1` implementation of that time.
**This plan does not authorize installing an SDK, accessing a real device, running a GPU/NPU, or producing a performance or publication conclusion.** The plan first fixes the abstraction and acceptance.
Any real site connection needs a separate authorization and a new registration of the site/device/evaluator epoch.

> **Current snapshot, 2026-11-26:** production execution is still Apple GPU / `metal` only. Qingwei NPU has offline protocol and data simulation only,
> always with `simulated=true` and `publication_allowed=false`. Real Qingwei device acceptance, **NPU-P0, remains blocked**.
> Section 8's P0 is a fake-vendor source-only protocol loop, not NPU-P0. This page's P4 means “a second real vendor and multi-machine extension,”
> not the completed offline-simulation P4 of shape-portfolio. See [shape-portfolio实施计划.md](shape-portfolio实施计划.md) for current overall status.
> For the delta implementation sequence covering TAIC backend integration, real-device capability levels and independent-device concurrency, see the Chinese [GPU/NPU multi-device plan](GPU与NPU多设备支持实施计划.md). This page remains authoritative for communication, artifact and device-lifecycle contracts.

Reading path: start with §0 for the division among the control plane, device execution plane, and blob data plane. For the offline-simulation evidence that actually landed, read §8 by phase. Sections 1–7 contain vendor research, the target model, and deployment design; §9–§11 cover what a real vendor connection must still prove and cannot promise. Do not read a design passage as a current device capability.

## 0. Core conclusion

Multi-vendor adaptation is not wrapping each vendor's CLI, SDK, or shell in another RPC. It splits the channel by responsibility into three planes:

1. **A unified control plane:** keep using the existing gRPC + TLS + Protobuf six RPCs, mTLS, a per-RPC grant,
   the persistent job/attempt, the lease fence, Submit/GetJob/Watch/Cancel/Retry, the result signature, and the outbox.
2. **A pluggable device execution plane:** the trusted adaptation layer on the device side is made of `VendorDriver` inside the worker and
   `DeviceController` outside the worker. Together they map capability discovery, artifact checks, load/start, synchronize/cancel, cleanup proof,
   health checks, and timing evidence onto common semantics. The vendor SDK, firmware, driver, on-card processor, and fabric tools appear only in
   this layer and its deployment profile.
3. **An independent blob data plane** (P0b, see §4.5): control metadata continues to travel over gRPC/TLS/Protobuf. A large candidate artifact takes
   a trusted, content-addressed chunked channel. The six RPCs and `EvaluationRequest` no longer carry the whole bytes of a large model or a large graph.
   Candidate identity is still bound by `CandidateDigest` + the request digest. The blob is only the byte source of the same identity.

The external API does not add a vendor-specific entry such as `TsmSubmit` or `VendorBSubmit`. An agent also cannot specify an arbitrary
vendor shell, path, MPI command, or raw device address. **What the communication unifies is the request, the capability, the artifact, the result, the error, and
the timing evidence. It does not pretend that every NPU has the same kernel ABI.**

The build must also be one unified layer: `ArtifactBuilder`, on the control_host or inside the evaluator, turns source into
an artifact and produces the same `ArtifactBundle`, `BuildProvenance`, and `BuildEvidence`. Local Metal and
a remote NPU no longer each write an implicit "compile first, then execute" flow. Transport and device execution are handed to
ArtifactTransport and VendorDriver respectively.

### The six RPCs and common terms

An **RPC** (remote procedure call) is the control machine asking the device site to do one thing. The table lists the Evaluator service's six existing entry points.
`GetCapabilities` first asks what is supported; only `Submit` submits work. `GetJob` and `Watch` observe through snapshots and an event stream respectively.
`Cancel` is an explicit cancellation. `Retry` is an explicitly initiated recovery, never an automatic rerun after failure.

| RPC | Purpose in one sentence | What it must not be mistaken for |
| --- | --- | --- |
| `GetCapabilities` | Verify device groups, artifact forms, launch methods, timing sources, and current availability | Proof that a candidate can run or that real-device performance is accepted |
| `Submit` | Create or idempotently retrieve a job by request identity | An entry point for an arbitrary vendor shell, device path, or raw address |
| `GetJob` | Read a persistent job/attempt snapshot at one point in time | Proof of completion or released device resources by itself |
| `Watch` | Stream job events; after a disconnect, reconcile with `GetJob` | The result signature, device timing, or cleanup evidence itself |
| `Cancel` | Explicitly request cancellation and retain the cancellation and cleanup outcome | Automatic release of every resource, or turning cancellation into candidate `ok` |
| `Retry` | Explicitly create a new attempt for an eligible interrupted attempt, with a new capability/fence | Automatic rerun, terminal-state overwrite, or reuse of an old fence |

Other common terms: a **lease** is the device-group occupancy lease; a **fence** is the generation marker that advances with an attempt and rejects old operations;
an **outbox** is the host-side durable record of evaluation results; **content-addressed** means locating a blob by its content digest, so identical bytes have the same identity.
These definitions only explain the existing protocol. **The six RPC names, field numbers, HMAC, and BlobChannel are frozen contracts. A new vendor cannot rename them, renumber fields, or rewrite their semantics to make a feature fit.**

## 1. The actual shapes the Qingwei materials reveal

| Shape | Source in the materials | What the abstraction requires |
| --- | --- | --- |
| host runtime + an on-card processor | `tx_runtime.cn_v1.4.0.pdf` §4.3: kernel launch goes Host → AP → NPU Core Scheduler; `tsm-shell使用指南`: AP/SCP/RMCU, KIQ/shared-memory descriptors | Device operations must stay on the trusted device side. The on-card shell cannot be treated as a general evaluation protocol |
| Several execution objects and launch methods | runtime §4.3: `txModuleLoad` accepts a Triton Kernel ELF or a proprietary bin; SIMT, Cluster, `txLaunchModel` (a BPM table), `txLoadGraph` | A single `source bytes` is not enough to cover every shape. A versioned artifact list and an execution specification are required |
| stream/event/IPC | runtime §4.7–4.9: stream synchronization, event elapsed time, an IPC memory handle | Synchronization and timing are independent capabilities. A successful launch cannot be treated as execution complete. `txDeviceSynchronize` is still marked as a future implementation in the documents. The current basis is stream/event synchronization. Shared memory must not become an implicit cross-host channel |
| Multiple cards, die/tile, and rank | runtime §4.1/4.4: device/tile information, physical/logical rank; SMI FAQ: user/mesh/soft/slot IDs mean different things | The logical device group and the physical topology must be separate. A Linux-enumerated soft id cannot be used directly as a stable identity |
| Single-machine mesh/torus and multi-machine C2C/MPI | `TX81平台软件安装部署指南` §4.1–4.5: discovery, `node_connections.json`, fabric_manager, MPI NIC binding | Fabric setup is site provisioning and lease configuration, not an agent request field. A cross-node fabric does not pass through the control_host |
| Container device mapping | installation guide §3.2: `host-hal`, `--network=host`, mapping `/dev/accel_drv_mgr` and `/dev/accel/dev-*` as needed. Non-privileged is the recommended way | The container lifecycle can be reused, but device mapping, host network, and mounts must be a trusted deployment profile. They cannot be configured by the candidate |
| SMI health/topology/reset | `SMI工具使用指南`: TxIPC obtains health, utilization, and topology; `--reset` applies to all devices and occupancy must end first; the FAQ requires discovery_host to run as root on the physical machine | Health checks and reset are independent operations capabilities. Reset must be privilege-limited and must assess the effect on the whole machine or the whole group. When the vendor supports only a full-device reset, it cannot pretend to isolate by group, and it cannot be the default action of every job |
| An independent profiler channel (the HLD §3 phase table; the LLD has a partial implementation and run samples) | `tx82_profiler_hld` §1–3, `lld-tx82-profiler-ch01`, `raPTI_LLD` §1–4: Host/API span, Intercept Queue, per-die and launch summaries, a PMC buffer, a correlation id | A Host API EXIT is not device completion. Timing evidence must separate host wall, the device event, and profiler dispatch, and must keep correlation and completeness information |

The profiler's phase table is only in `tx82_profiler_hld` §3 (HLD Phase 1 Host/Device time, HLD Phase 2
Intercept, HLD Phase 3 dual buffer, HLD Phase 4 memory lifetime). `lld-tx82-profiler-ch01`
records a partial Phase 1 implementation of the LLD (replacing Create/Destroy, building the intercept queue, Register WI). Appendix A of `raPTI_LLD`
has run-log samples of Host/API spans and per-die/launch device time. These show that the vendor side has a partial implementation,
but they are not this project's acceptance on the target device and version. A capability may be used only after it has been delivered, checked, and entered `TimingEvidence`.

### 1.1 The real boundary of Qingwei Docker

Qingwei Docker is **isolation of the customer software environment, dependencies, and the operation interface**. It is not hardware isolation. Each customer can have its own
Linux image, runtime, configuration, and file view, and can interact with the
host through device mapping, shared files, IPC, and shared memory. What finally operates the driver and the physical NPU is still the runtime and the device on the host. A customer may operate on the host
or inside its own Docker, but they share the same host kernel and the same physical device.

So "one Docker per customer" is not one NPU per customer, and it is not an independent lease or a strong security boundary. The customer environment
can be isolated. The device group, discovery, health checks, reset, and resource cleanup must still be managed uniformly by host and device group.

Two further points must be handled directly, and must not be copied into production:

- The multi-machine deployment materials mention "passwordless root login to other machines" and a requirement that discovery run as root on the physical machine. They may enter only
  a trusted site's provisioning and operations review. **They must not become a capability an agent can call, and a root SSH private key
  must not be placed in the frontend or the workspace.** The device side must provide a least-privilege way to set up the fabric, or an operator must pre-provision and check it.
- Some serial/UUID and stable topology information in the materials is still marked as not yet implemented. Before there is a stable hardware identity, a soft id
  or the enumeration order inside a container must not be passed off as a publication-grade device identity.

## 2. What the existing channel keeps, and what it lacks

This section is the design-time inventory from 2026-10-27. “Currently” and “still missing” describe that starting point. Check the corresponding implementation record in §8 for what later landed; this is not today's to-do list.

### 2.1 Kept directly, with frozen semantics

- The six RPCs, `JobStore` / `JobEngine`, single-writer SQLite, attempt/fence, quota, an immutable terminal state,
  an explicit Retry, and Watch/GetJob reconciliation.
- mTLS, a per-RPC grant, the API/evidence contract, the request digest, the attempt receipt, HMAC, and
  the host site/epoch publication allowlist.
- `AttemptSupervisor`'s create/start/wait/kill/delete/status, cleanup/absence/residue
  proof, and the rule that a timeout, a cancel, and a recovery do not rerun automatically.
- `taic/v2_evaluation.py::V2LocalEvaluator` (the old name `LocalEvaluator` was deleted with the v1 retirement), the Unix selfcheck bridge, the private worker frame, and the existing Metal default path.

### 2.2 The parts that need an abstraction, not a hard-coded path

- `TargetCapability` currently has only target/backend/modes/features. It cannot express a device group, an execution object,
  a launch method, a timing source, or whether a device group is available or isolated.
- `EvaluationRequest.source` describes only a single piece of source waiting to be compiled. It cannot losslessly express an ELF/bin, a graph, a model,
  a parameter table, and auxiliary files. P0b first adds an independent blob channel and a single blob candidate reference (§4.5). A multi-item bundle and
  graph/model semantics still belong to P1.
- `Backend` owns source, language, and launch rules. `AttemptSupervisor` owns the worker lifecycle. Between
  the Backend/worker and the device there is still no explicit **vendor device driver layer**. An SDK must not be stuffed directly into the gRPC server or
  the Docker supervisor.
- Compilation is currently implicit inside the evaluator worker. It cannot express the three timings of compiling on the control_host, compiling on the evaluator, and
  a precompiled artifact. A unified `ArtifactBuilder` is required, to split the build product and the build evidence out of transport and execution
  (§4.2.1).
- The scalar elapsed time of `EvalReport` is not enough to explain multiple ranks, a profiler buffer, a clock domain, and missing evidence. A vendor error also
  cannot be classified by a string alone.

## 3. Target architecture

```mermaid
flowchart TB
  subgraph control["control_host: source, build, and publication policy"]
    source["SourceBundle"] --> builder["ArtifactBuilder"]
    builder --> artifact["ArtifactBundle<br/>BuildProvenance + BuildEvidence"]
    artifact --> host["taic / GrpcEvaluatorFactory<br/>outbox / publication gate"]
  end
  subgraph site["Device site: unified control plane"]
    auth["Authentication, mTLS, per-RPC grant<br/>the fixed six RPCs"] --> jobs["JobEngine<br/>job / attempt / lease fence"]
    jobs --> supervisor["AttemptSupervisor<br/>worker lifecycle only"]
  end
  subgraph execution["Trusted device execution plane"]
    worker["worker + VendorDriver<br/>validate, load, execute, synchronize, time"]
    controller["DeviceController / Reconciler<br/>out-of-worker probe, cancel, cleanup proof"]
    vendor["Vendor runtime / driver / device group"]
    worker --> vendor
    controller --> vendor
  end
  subgraph data["Independent BlobChannel data plane"]
    blob["Grant-bound chunked transport<br/>content-addressed blob"] --> store["BlobStore<br/>single-writer state directory"]
  end
  host -->|"Six RPCs: control metadata"| auth
  host -->|"BlobChannel: large artifact bytes"| blob
  supervisor -->|"Private worker protocol"| worker
  supervisor -->|"Typed + fence-bound"| controller
  store -->|"The worker reads chunks by content id"| worker
```

- The control_host is also the compile server: the LLM, git, source management, compilation, and packaging all stay on the rich-environment side. The NPU
  server keeps only the minimum runtime, driver, and evaluator required for trusted execution. It is not required to have an LLM, git credentials, or a complete
  compile environment. The control_host does not touch `/dev/*`, the on-card AP, or the fabric directly.

Build, transport, and execution are strictly layered:

```text
SourceBundle
  → ArtifactBuilder（control_host 或 evaluator）
  → ArtifactBundle + BuildProvenance + BuildEvidence
  → ArtifactTransport（本地引用 / inline / BlobChannel）
  → VendorDriver（校验、加载、执行、计时）
```
- Each logical device group still corresponds to one single-active frontend, one persistent state, and one lease owner.
  Multiple devices and multiple vendors use independent frontends. v1 does not quietly do global scheduling or HA.
- `Backend` continues to own the source, the language, the reference implementation, the task fingerprint, and launch checks. `VendorDriver` owns
  the infrastructure. `AttemptSupervisor` owns only the worker lifecycle. The three do not swallow each other.

Suggested landing points:

- `tcenv/backends/<backend_id>/`: source, contract, reference, and evaluation semantics.
- `tcenv/remote/drivers/<vendor_id>/`: the vendor infrastructure adapter.
- `backends/<id>/` and `targets/<id>/`: public metadata, skills, and the chip/device profile.
- `deploy/vendors/<vendor_id>/`: the trusted image, the dependency list, the provision/health scripts, and the deployment profile.
- `tcenv/remote/blob_channel.py` and `tcenv/remote/blob_service.py`: the P0b blob data plane and the independent
  gRPC service (§4.5). They do not enter the six RPCs.
- `tests/support/vendor_sim/`: at least two fake vendors of different shapes, and goldens. They do not enter the production composition root.
- `tests/support/blob_sim/`: fault-injection IO, crash/rebuild, and quota scenarios of the blob channel. Injected only in the test composition root.
- `tests/support/tsm_sim/`: the P2a Qingwei runtime/SMI/profiler simulator and fault injection (see §8 P2a),
  injected only in the test composition root.

## 4. The vendor-neutral model

### 4.1 Site, DeviceGroup, and VendorProfile

`device_id` remains an opaque identifier to the outside. Under it, a trusted configuration defines one logical `DeviceGroup`:

- `site_id/device_id/vendor_id/backend_id/target_id`;
- the number of logical devices/cards, the number of dies/tiles per card, the logical rank shape, and a topology summary. These fields may be
  not applicable or empty according to the vendor's shape. They must not be forced to 1 in order to pretend a rank or a die exists;
- the driver/firmware/runtime/SDK/profiler/OS kernel/adapter versions;
- the supported execution objects, launch methods, timing sources, reset/health capabilities, and resource limits;
- the worker shape: a container device mapping, a trusted host runtime, or a vendor-specific trusted RPC (if that shape really exists in the future).

Physical BDF, user/mesh/soft/slot id, and die/tile/rank coordinates are resolved by the site profile and the probe. The agent
does not specify them directly. The profile also saves the mapping from a logical ID to a physical identity, and the evidence of that mapping. A soft id can only be a location for the current session.
It cannot enter the publication identity by itself.

The following DeviceGroup binding applies only to the new NPU contract. The existing Metal/source v1 does not add these fields.
A stable `group_id`, `profile_digest`, `topology_digest`, and resource generation (incremented when the device group is allocated, reset, or
the topology changes, and unrelated to grant generation) must enter the capability, the request digest,
the evaluator epoch/provenance/receipt, and the lease owner. These digests, like `artifact_set_digest`,
use a schema-fixed canonical document plus SHA-256. They are not a digest of Protobuf serialization bytes.
Submit/Retry rechecks them item by item. A topology change refreshes the capability first. A change that affects measurement must be a new epoch. An old
capability must not be used to execute or retry on another group of devices. The same physical device cannot be assigned to two frontends at once. If it must be shared across
frontends, a site-level lease is built first. Otherwise Cancel/reset may hit another job by mistake.

### 4.2 CapabilityDescriptor

Extend structured capabilities on the existing GetCapabilities, rather than letting the client guess:

- `artifact_kinds`: the supported bundle schema, artifact roles, the maximum single-item and total bytes, and whether an external blob is supported;
- `launch_kinds`: public execution shapes such as `KERNEL`, `GRAPH`, and `MODEL`. Vendor
  modes such as SIMT/Cluster/BPM live as subtypes of the trusted profile. They do not enter the public enum;
- `device_groups`: the logical device, the topology summary, rank/die constraints (if applicable), and the availability state;
- `timing_sources`: `HOST_WALL`, `DEVICE_EVENT`, and `PROFILER_DISPATCH`. Only
  a device-side source such as `DEVICE_EVENT` or `PROFILER_DISPATCH` can support a later performance publication.
  `HOST_WALL` alone can only be a diagnosis;
- `versions`: the complete version set and the adapter schema.

health is the responsibility of `DeviceController`. Reset and the worker shape belong to the server's trusted profile and operations. They are not
capabilities the client can request. A capability reports only device-group availability, probe results, and limits. Public fields must be explicit
Protobuf messages. A vendor description blob with `schema_id + digest` may be carried alongside for diagnosis, but **request execution must not
depend on an arbitrary vendor key-value**. Vendor-specific configuration is fixed in the server's trusted profile. When the client lacks
a required feature, it does not Submit. The server rejects the same way before create/start.

### 4.2.1 ArtifactBuilder: a unified local/remote build

`ArtifactBuilder` turns source into an executable artifact. It is part of the Backend and task-semantics layer. It does not belong to
BlobChannel or VendorDriver. **It is the only production build entry:** the evaluator must obtain the builder through
`backend.artifact_builder()`. The Backend protocol deletes the old `compile()`. No backend may
expose another compile path. A low-level runtime primitive such as `MetalContext.compile` may be called only inside the corresponding builder.
The evaluator and other production code are forbidden to bypass the builder and call it directly, and a delegation wrapper of
`backend.compile → builder` is forbidden, because it would manufacture a two-track compatibility path.

Suggested boundary:

```text
ArtifactBuilder:
  probe(build_profile) -> BuildCapabilities
  build(source_bundle, task_contract, build_profile, deadline) -> BuildOutcome
```

`BuildOutcome` uniformly contains:

- `ArtifactBundle`: the executable module/graph/model, and the manifest/digest;
- `BuildProvenance`: the builder id, the build host/profile, the toolchain and SDK versions, the source digest,
  the compile profile, and artifact_set_digest;
- `BuildEvidence`: the compile/pipeline status, the log, the elapsed time, and the error class.

The artifact payload must support both representations. The abstraction must not apply only to files:

- **bytes:** serializable bytes such as an ELF, a bin, a graph, or a model, which may be inline or transported through BlobChannel;
- **a backend-native executable handle:** for example a Metal runtime pipeline handle. It is valid only inside the
  backend and process semantics that created it. The manifest records the handle type, the source/build identity, and the backend metadata. An empty byte string or a forged digest must not impersonate a file artifact, and it must not be handed to BlobChannel or another backend without a dedicated contract.

ArtifactTransport must therefore also distinguish "bytes that can be transported" from "a backend-native handle that is local only." Metal does not need
to serialize a pipeline in order to be uniform, and the NPU bytes/blob path does not need to understand a Metal handle.

placement changes only where the build happens. It does not change the product's semantics:

| Mode | Where and when it builds | The later path |
| --- | --- | --- |
| Precompiled | The control_host builds first, and Submits only after success. A failure does not Submit | ArtifactTransport → the remote NPU, load/execute only |
| Build and evaluate | source is submitted to the evaluator, and is built and executed inside the same attempt | After the build inside the evaluator worker, it enters VendorDriver |
| Local build and execute | The control_host builds and executes locally, as existing Metal does | No remote transport. The existing local semantics stay |

`BuildProvenance` does not change the rule that `artifact_set_digest` describes only the artifact manifest and bytes. It enters the canonical request, the outbox/resume, and the signed BuildEvidence as an independent
field. If a change of the build environment would affect measurement
comparability, the host must also treat it as a new measurement baseline. It cannot keep comparing after only swapping the artifact digest.

A builder may use only a registered build_profile/toolchain. It does not accept an arbitrary shell, path, or build command. The receiver
still rechecks the artifact digest, the vendor signature/ABI, and the task contract. BuildProvenance is not a proof that verification can be skipped.

### 4.3 ArtifactBundle and ExecutionSpec

Add a versioned `ArtifactBundle`. Do not stuff a compressed package or JSON into the old `source`:

- `schema_id`, the manifest, and the root digest (that is, `artifact_set_digest`);
- each item contains only a bundle-relative POSIX path, `role`, `media_type`, the sha256 of the actual bytes, and the size;
- roles use the public enum: `SOURCE`, `EXECUTABLE_MODULE`, `GRAPH_DEFINITION`,
  `MODEL_DEFINITION`, `PARAMETER_TABLE`, and `AUXILIARY`. Whether a role is required is declared by `artifact_kinds`.
  An undeclared role is not required of every vendor;
- reject an absolute path, `..`, a symbolic link, a device file, a duplicate path, a total over the limit, and a digest mismatch. At execution time, recheck
  the actual bytes. Do not do newline or Unicode normalization.

`ExecutionSpec` describes the task family (kernel source/module, graph, model), the launch kind, the logical
device_group, the necessary resource counts, the synchronization policy, and the timing policy. The cache policy stays a request-level field.
It does not enter the artifact identity. Physical device assignment is done by the server. An agent may request only logical resources constrained by policy. It cannot specify
a BDF, a rank coordinate, or a fabric command.

Digest and persistence rules:

- `candidate_sha256` and the algorithm of an existing Metal single-source request stay unchanged;
- `artifact_set_digest = SHA256(RFC8785(canonical_manifest))` covers only the bundle's `schema_id`,
  the schema version, the relative path, the role, the media_type, the size, and each item's sha256. The manifest is stably sorted by path.
  It is the stable identity of the candidate artifact set. It does not contain the device group, placement, ExecutionSpec, or the cache policy;
- `ExecutionSpec`, the task fingerprint, the device group/profile/topology, placement/timing, and
  the cache policy enter the canonical request document of the new contract. `CandidateDigest(algorithm,
  value)` takes sha256(source bytes) for source, and `artifact_set_digest` for a bundle. The
  request digest then binds CandidateDigest together with the execution and placement fields above;
- **a bundle must enable a new API/evidence contract.** It is not an optional field quietly added to old v1. The
  new contract version that carries a bundle uses a oneof so that source and bundle are exactly one, and gives the request/receipt/result
  document a new `document_type` or `document_version`. The old `tcenv.remote.v1.*` and
  the `schema_version=1` field set are unchanged. `CandidateDigest` runs through the canonical request, the request digest,
  the new receipt (which uses `candidate_digest` and does not double-write `candidate_sha256`), the outbox, the result signature, and
  resume. It cannot be left empty, computed once on each side, or have its meaning quietly swapped inside an old field;
- P0 may first publish only the source branch of the new contract. The bundle is added in P1 as a later version of the same new contract.
  The bundle cannot be stuffed back into old v1;
- the actual bundle bytes and the manifest are persisted on the same job lifecycle as source, so recovery and idempotency work. After a terminal state,
  they are deleted under the existing cleanup policy. The old contract accepts only the existing Metal/source and the old verification semantics. Every NPU request
  (including simulated/fake and single source) uses the new contract. A mix, a missing field, or a digest mismatch is rejected.

The first version allows only a bounded inline bundle. A large model or a large graph needs an independent content-addressed blob channel (§4.5.
P0b has already landed a single blob candidate reference first). A host path, a shared directory, or `source` must not be used to disguise large-artifact transport.
ArtifactBundle entering the blob form still belongs to P1. It cannot be claimed early by borrowing P0b.

### 4.4 Result, TimingEvidence, and errors

The existing `EvalReport.status/stage` and `JobFailure.domain/code/retryable` stay. Evidence adds a common
`TimingEvidence`:

- `source`, `clock_domain`, `calibration_digest`, and whether synchronization/flush completed;
- the aggregated start/end/elapsed, and the device/rank/die span and completeness required by the declared topology.
  A single-device or service-style vendor with no rank/die is not judged missing because those fields are not applicable;
- the profiler correlation/launch id (if supported) and profiler overhead / buffer-loss information;
- when a declared required device/rank/span is missing, the clock domain is unknown, or the buffer is incomplete, the result can only be a diagnosis. It cannot be published.

In the new NPU contract, `artifact_set_digest` (if there is a bundle), the device group/profile/topology
digest, `TimingEvidence`, and the vendor diagnosis must enter the same signed result envelope and evidence contract.
The scalar elapsed time of `EvalReport` must not be the only thing signed. The result envelope and verification rules of old Metal/source are unchanged.

A multi-device result must not use an average to impersonate the completion time: after the synchronization semantics are fixed, aggregate by the definition, and keep the evidence of each rank.
The elapsed time returned by a Host launch is recorded separately. It must not be written as device elapsed.

Vendor error codes and the original diagnosis text (redacted, bounded) stay in the evidence. The common classes are still only candidate compile/incorrect/
crash/timeout, infrastructure, and protocol/policy. C2C down, a discovery failure, a driver/firmware incompatibility, a device reset,
and a license/quota problem must be mapped to the correct infrastructure class. They cannot become a candidate timeout or ok.

### 4.5 An independent content-addressed blob channel (P0b)

Goal: a large model or a large graph does not enter a single `EvaluationRequest`, `OpaqueBlob`, or a large Protobuf message. Control metadata is still
the six RPCs + TLS + Protobuf. Large binaries take an independent trusted chunked channel: the `BlobChannel` gRPC service. It is a different service, a different proto package, and different messages from the Evaluator
control plane. The six RPC names, field numbers, digests, and HMAC
algorithm do not change by a single byte.

**Boundary (this round is small-file simulation only)**

- It proves only the protocol, chunking, integrity, recovery, authorization, and cleanup. It does not prove large-file throughput, capacity, cross-site performance, or real
  NPU availability. Real object storage, model download, and device access are not done.
- It does not implement P1's graph-only fake, ArtifactBundle, or a complex ExecutionSpec. A blob reference hangs only on
  the `artifact_kind=source` + `KERNEL`/`SIMT` shape that P0 already has. A multi-item, multi-role bundle is left to P1.
- It does not change the old Metal/source contract: the request, receipt, outbox, and signature semantics of `tcenv.remote.v1.*` do not move.
  P0's `npu-source` contract also does not move. The blob form is a **later contract version** of it.

**BlobDescriptor (the stable identity)**

| Field | Rule |
| --- | --- |
| `content_id` | `blob-sha256-v1:<64 hex>`. The algorithm is fixed as the labeled representation of the content sha256. The same bytes have the same id |
| `sha256` | The SHA-256 of the actual content. It must be byte-for-byte the same as the hex of `content_id`, otherwise fail closed |
| `size_bytes` | The declared size. At commit, recheck it against the bytes actually on disk |
| `media_type` | Must equal the request's `execution.source_media_type`. No content sniffing or transcoding |
| `chunk_size` | The declared chunk size (1..the limit). Both the upload and the read boundaries are decided by it |

The raw binary is opaque: no Base64, no UTF-8 check, and no field-by-field serialization of a model. The descriptor is part of the canonical
request, so what `CandidateDigest` and the request digest bind is the **content identity**, not a checksum note.

**State machine and persistence**

```text
accepted ──begin──▶ uploading ──commit(复核 size+sha256)──▶ ready
                        │                                   │
                        ├──abort/fail/超限/复核不符──▶ failed
                        └──cleanup 失败──────────────▶ quarantine（不假装已清理）
```

- Each blob has one manifest (0600, atomic write + fsync + rename) that records the descriptor, the state, the verified chunk
  set and `received_bytes`, the scope binding, the TTL, the lease list, the cleanup result, and the quarantine reason.
  Each chunk is its own file. Writes use a temporary file plus rename. A crash does not produce a "half chunk already confirmed."
- `ready` is the only state a Submit may reference. `uploading` and `failed` are always rejected. `quarantine` is never automatically
  reused. A repeated `commit` returns `ready` idempotently when the descriptor and the bytes agree. After `ready`, any chunk write
  is rejected.
- After a crash or a restart, resume by `content_id` plus the verified offsets in the manifest. An unverified temporary chunk is discarded.
  Resume continues from the first unverified offset.

**Chunking and the memory boundary**

- `WriteChunk(content_id, offset, data)` accepts only an in-order chunk with `offset == received_bytes` (out of order, out of range,
  over `chunk_size`, and over the declared `size_bytes` are all rejected). A replay with `offset < received_bytes` locates chunk number `offset / chunk_size` by the **declared chunk
  boundary** (it does not recognize only the last chunk): that chunk must already be in the verified set, its length must
  equal the declared length (the last chunk may be short), and when the bytes are exactly the same it acks idempotently and does not advance progress. A non-boundary, a range beyond what is verified,
  a length mismatch, or different bytes are all conflicts.
- `ReadChunk(content_id, offset, length)` returns only a range with `length <= chunk_size`. The read path reads the file by the actual
  range. It does not read the whole content into memory. The commit digest recheck uses a fixed-size buffer and a streaming hash.
- Backpressure is part of the protocol: one RPC ack per chunk, and the client has at most one chunk in flight. The server does not cache later
  chunks. A slow consumer does not make the server pile up memory.

**Authorization, quota, and lifecycle**

- Every upload, read, commit, and lease must carry that RPC's session grant. The server resolves the token into
  a `BlobScope` (site/device/target/subject/run/session) and compares it field by field with the scope recorded on the blob.
  An unauthenticated, expired, or revoked grant is rejected before storage is touched. A cross-scope read (exceeding authority) is rejected even if the
  `content_id` is known.
- The agent provides only the descriptor and the offset/length. It does not provide a local path, a shared directory, a URL, or an arbitrary vendor parameter.
  The server places the blob under its own state directory. The worker is injected with a trusted blob root by the engine. It does not accept agent input.
- Limits: the declared size of a single blob, the lower and upper bounds of `chunk_size`, the chunk count, the number of concurrent uploads per scope, and the per-scope and
  global byte quotas are all configured explicitly. The byte quota is reserved by the **declared size**: a blob in `accepted` or `uploading` occupies the whole `size_bytes` from `begin`
  (it does not count only the chunks already on disk), so two unfinished uploads cannot each pass the check and then together
  write past the limit. `ready` is counted by the declared (verified) bytes. `failed` and `quarantine` are counted by the residual bytes still occupying disk. `write_chunk`
  rechecks the same ledger once more before writing to disk (fail closed when the quota was lowered or the ledger is inconsistent). Over the limit returns
  `resource_exhausted`, and no partial data is written.
- Lifecycle: once upload/commit/abort records an attempt/fence, it is bound to it. An old attempt can neither finish nor abort a new upload.
  A lease is keyed by `request_id` (Submit is earlier than attempt assignment). Only the engine releases it at a terminal state. The agent has no cleanup entry.
  After `Submit` succeeds, the blob establishes a lease with `request_id`. After the job/attempt enters a terminal state, the lease is released.
  When the last lease is released and the policy allows it, the bytes are deleted. A temporary blob that reaches a terminal state or loses the link before the upload finishes is swept by TTL.
  A cleanup failure must mark the blob `quarantine` and keep the evidence. It must never return "already cleaned."

**Integration with the NPU contract (a new contract; the old contract does not move)**

- The new contract: `tcenv.remote.npu-blob.evaluator-api.1` / `tcenv.remote.npu-blob.evidence.1`,
  document version 3. It still reuses the six RPCs, job/attempt/fence, the device group, and the `DEVICE_EVENT` constraint.
- Mutual exclusion: `npu-source` accepts only inline source. `npu-blob` accepts only a blob reference and **forbids** carrying any
  source bytes. The two forms are chosen by the contract identity, not guessed from the request shape. A mix, a missing blob reference, and carried source
  bytes all fail closed.
- `CandidateDigest`: the blob form uses `algorithm=sha256-blob-v1`. `value` equals the descriptor's `sha256`
  and equals the hash of the actual content. The inline form keeps `sha256`. The request digest binds `candidate_digest`,
  `blob_ref` (content id/size/media type/chunk size), and `execution` at the same time.
- The chain: canonical request → request digest → receipt (`candidate_digest` + device group) → outbox row
  (`schema_version=2`) → HMAC result signature → resume (when there are no bytes at a terminal state, rebuild from the persisted fields). Rewriting the descriptor or the digest at any
  link is rejected.
- An unfinished blob, a blob that is not in this scope, and a blob whose digest or size does not match the descriptor are not allowed to Submit. At attempt
  dispatch, the worker reads by content id in chunks again and rechecks the whole digest. A read failure is handled as an infrastructure failure.

**Small-file simulation acceptance matrix (this round)**

| Dimension | Coverage |
| --- | --- |
| Chunking | A very small `chunk_size` forces multiple chunks; an empty file, 1 byte, exactly one chunk, chunk+1, and random binary containing NUL or non-UTF-8 |
| Byte identity | After upload, a chunk-by-chunk read-back is byte-identical to the original. There is no whole-file memory buffer (record the peak of a single read or write) |
| Resume / idempotency | After an interruption, resume from the verified offset. A repeated chunk, a repeated commit, and a repeated begin are idempotent. The same id with different bytes, size, or digest is a conflict |
| Rejection surface | Out of order, an out-of-range offset, over the chunk, over the size, over the quota, use before ready, a write after a repeated ready, and an over-authority, expired, or revoked grant |
| Faults | A storage write or cleanup failure, a process crash then a restart, concurrent use of the same content id, slow-consumer backpressure, and a cleanup failure that must quarantine |
| Contract chain | The descriptor and digest are consistent across the request digest, the receipt, the outbox, the signature, and resume. Tampering with any link is rejected |
| Regression | The candidate_sha256/receipt/outbox verification of old Metal/source is unchanged. The six RPCs, field numbers, and HMAC are unchanged |

**Mutations that can be falsified:** skipping the digest recheck of commit, allowing `uploading` to be used by Submit, reading the whole file into
memory, ignoring a cleanup failure, an old fence or an old attempt submitting or cleaning a new blob, and allowing a cross-scope read. Each one
must make the corresponding test fail.

**What the simulation cannot prove (left for a real environment):** the throughput and capacity of real object storage or shared storage, cross-site bandwidth and tail latency,
the concurrency and resume of a large model (GB scale), storage atomicity when the server process crashes, the large-artifact load path on a real NPU,
multipart checks, and operations quotas. Every result of this round is `simulated=true` and `publication_allowed=false`. It does not enter
confirmed/catalog/brief, and it does not produce a performance conclusion or a conclusion that "large models are supported."

## 5. VendorDriver and the lifecycle

Suggested interfaces (a design boundary; function names do not have to be copied mechanically):

```text
# worker 内，负责协作式执行
VendorDriver:
  prepare(spec, bundle, attempt_context) -> PreparedAttempt
  execute(prepared, progress, deadline) -> VendorOutcome
  close(prepared) -> CooperativeCleanup

# worker 外受信 helper（不是 gRPC frontend 主进程），负责探测与故障对账
DeviceController:
  probe(profile) -> VendorFacts
  capabilities(facts) -> CapabilityDescriptor
  cancel(attempt_id, lease_fence) -> None
  reconcile(attempt_id, lease_fence) -> CleanupProof
  health_check(profile) -> HealthProof
```

Constraints:

- VendorDriver does not define the compile flow: a precompiled artifact is only checked and loaded. Only the build-and-evaluate mode first calls ArtifactBuilder inside the worker,
  and then enters prepare. Both modes must produce the same ArtifactBundle,
  BuildProvenance, and BuildEvidence. A second vendor-specific compile protocol must not be hidden inside the driver.
- Before worker create/start, the frontend does only a pure schema/policy/digest/capability check. It does not load
  a vendor SDK. After the worker starts, and before execution, the driver `prepare` checks the device and the artifact and prepares resources. This stage
  also counts toward the attempt deadline, and it must be cancellable and cleanable by a later reconcile.
- `VendorDriver` inside the worker is not a security boundary: it does only a cooperative lifecycle. It cannot stop a compromised worker
  from continuing to use the device. Real cancel and isolation depend on `DeviceController` outside the worker and on the vendor's per-attempt permission.
  `DeviceController` is a trusted process or service independent of the frontend main process and the attempt container, deployed single-active per device group. A frontend restart cannot treat it as already cleaned. When the controller is unavailable, a job can only
  quarantine. It cannot fall back to cleanup inside the worker. These calls must be bounded and retryable. A timeout is handled as an infrastructure failure.
- Before `prepare` creates a device resource such as a module, a graph, a stream, or IPC, it must first write the attempt_id/lease_fence into
  a persistent resource ledger that is readable outside the worker (or have the controller create the handle on its behalf). Otherwise, after the worker is killed during prepare,
  the controller can only quarantine. It cannot claim that reconcile succeeded. Temporary files inside the container can be proved gone when the container is deleted.
  A host-visible attempt directory or handle must be held or registered in the controller's scope. Deleting the container must not be assumed to clear it.
- `execute` does only typed load/launch/synchronize/timing. It does not accept a shell, an arbitrary path, or a vendor-defined
  command string. A path can be materialized by the driver only from an already checked artifact. The deadline covers setup and execution.
- Cleanup has two layers: while the worker is alive, the driver does a cooperative close. After a timeout, a Cancel, or the worker being killed, `DeviceController.reconcile` outside the worker
  checks the module/graph/stream/IPC/profiler/temporary resources by attempt/fence.
  Deleting the container proves only that the worker is gone. It does not prove that device resources were released. When the vendor cannot provide this external control or proof,
  the only options are quarantine plus human recovery. It cannot be accepted as a successful automatic cancel or timeout cleanup.
- `health_check` is a lightweight known-good probe. It is separate from a full candidate evaluation, and it respects the device-group lease. It cannot run
  concurrently with candidate execution. Reset does not belong to the client or the candidate request path. It can be executed only by trusted operations, in an explicit scope, while the lease
  is held, and when policy allows it.
- `AttemptSupervisor` does not import a vendor SDK. It still reuses the container create/start/kill/delete/verify semantics.
  DeviceController must also accept only typed, fence-bound operations. It must not become a new arbitrary shell channel.

Tradeoffs of the worker profile:

1. **Container device mapping (preferred):** reuse the existing container execution plane, and map the necessary device nodes, a read-only system
   view, and the network policy according to the profile. For Qingwei, this first means one software environment per customer, not device isolation. Both the host and the container
   entry map to the same host device group. DeviceController and the lease are unified on the host side. Deleting the container only ends the
   worker. It cannot be treated as proof that device resources or shared state were cleaned.
2. **A trusted host runtime:** build a production-grade supervisor separately only when the vendor explicitly does not support containers. The current process
   supervisor is a local development path. It cannot be claimed directly to satisfy NPU production isolation.
3. **A vendor-specific trusted RPC:** if the device provides only a remote service, what is added is an internal
   transport of the shared trusted device-control adaptation layer. Both the worker and DeviceController may use it only through a typed interface. Credentials stay in the control zone. Otherwise an external controller
   cannot cancel and reconcile an asynchronous service. This site's JobEngine still owns the attempt, the cleanup, and the evidence. A third-party service is not
   treated directly as this project's trusted evaluator.

## 6. The mapping plan for Qingwei TSM

| Qingwei capability | Where it is adapted, and the rule |
| --- | --- |
| `txModuleLoad` / ELF / bin | `ArtifactCodec` checks the manifest and digest of the executable module. The vendor runtime still checks the module signature. The Qingwei main path is precompiled by the control_host's ArtifactBuilder and handed over. The NPU server does not pull source and does not carry a complete compile environment. If evaluator-side compilation is chosen, it must also reuse the same BuildOutcome. Metal/Triton source must not be assumed to be naturally compatible |
| SIMT/Cluster launch | `LaunchAdapter` maps the trusted-profile subtype (SIMT/Cluster) of the public `KERNEL` onto `txLaunchKernel*`. grid/block/cluster parameters come from the already checked ExecutionSpec. AP scheduling details are not exposed |
| graph/model/BPM | Mapped to the `GRAPH_DEFINITION` / `MODEL_DEFINITION` roles and the `GRAPH` / `MODEL` typed launch. The case directory of `txLoadGraph` is materialized by the driver from the already checked bundle inside the attempt scope. The agent does not provide a path. BPM uses the public `PARAMETER_TABLE`. No arbitrary path field is added |
| stream/event | Basic synchronization and `DEVICE_EVENT` timing. Stream create/synchronize/destroy enter the cleanup proof |
| raPTI/profiler | A `PROFILER_DISPATCH` timing adapter. It keeps the launch correlation id, the per-die and all-die summary, and flush/completeness. A Host EXIT is not treated as device time |
| `/dev/accel*` and host-hal | Each customer's Docker provides an independent software environment and file view, and interacts with the host through device mapping, shared files, and IPC. The host runtime/driver finally operates the device. It is not an independent NPU per customer. The trusted profile maps exactly the nodes that are required. Non-privileged is the default. `--network=host`, `/tmp`, `/sys`, and `/lib/modules` are explicit exceptions. Each is minimized, read-only first, and accepted separately |
| SMI/TxIPC | probe/topology/health. A health failure isolates the device group first. `tsm_smi --reset` supports only all devices and occupancy must end first. It cannot reset by job or by a single card. Assess the whole-machine effect and limit the privilege. Do not execute it by default on every job |
| discovery/C2C/MPI | Handled by the trusted operations path only during site provisioning, before a capability is published, and during fault recovery. A discovery failure means capabilities are unavailable or quarantined. It does not enter candidate execution |
| user/mesh/soft/slot id | Persist the mapping and record the evidence. A soft id is not a stable identity by itself. A missing serial/UUID is listed as a publication blocker |
| tsm-shell, fabric_manager, and passwordless root SSH | Not opened to an agent or a frontend request. They may be used only inside an independent operations boundary, or the device side must provide a least-privilege substitute. Credentials must not enter the workspace |

## 7. Deployment, trust, and the publication gate

- Every vendor profile records the image digest, the adapter version, the driver/firmware/runtime/SDK/profiler,
  the OS/kernel, the task pack, the topology, and the calibration. Any change that affects measurement semantics forms a new evaluator epoch.
- A container defaults to non-privileged, a read-only rootfs, no host HOME or credentials, and the minimum device mapping. Host mounts required by a vendor host-hal or multi-machine fabric,
  such as host network, `/tmp`, `/sys`, and `/lib/modules`, are explicit exceptions. Each is minimized,
  read-only first, and accepted separately. They cannot be expanded into arbitrary egress or a general host path.
- The NPU server keeps only the minimum trusted execution environment: the runtime, the driver, the evaluator, the necessary task pack, and device tools.
  The LLM, git credentials, the source repository, and the complete compile toolchain stay on the control_host by default. They are not shipped with the artifact.
- Each customer's Docker isolates only that customer's software environment. The device-group lease must be judged uniformly across every customer container on that host and the host entry.
  Deleting one customer's container cannot release another customer's lease. A reset must also assess the effect on every customer and
  on in-flight attempts. It cannot be written as a container-level reset.
- Site provisioning is separate from each attempt: root discovery, a firmware upgrade, and fabric configuration do not enter the job.
  When these states are not verified, GetCapabilities must fail or be marked unavailable.
- `simulated=true` can never be published. A real result also needs measured, correct device-side timing, complete evidence, a signature,
  a site/epoch allowlist, and the confirmation gate. Results of different vendors do not share an eval cache, and they are not comparable by default just because the task name is the same.
- A third-party device SDK, logs, a profiler trace, and a source bundle are under the same constraints of who receives the data, the retention period, who may read them,
  and secondary use.

## 8. Phased implementation and acceptance

### P0: a minimal source-only NPU new contract and a six-RPC communication loop

Prove only the minimal loop. Do not expand the bundle, the graph, or complex timing first:

- the new NPU API/evidence contract has only the source branch first. The bundle is added in P1 as a later version of the same new contract, and does not return to old v1;
- the minimal capability/feature negotiation: the new contract ID, a source artifact, `KERNEL`, and a single fake device group.
  Do not unfold bundle, multi-rank, die, or profiler;
- a single-source fake vendor A: source → ELF (the public `KERNEL`, profile subtype SIMT), a device
  event. The minimal `TimingEvidence` records only the source, the clock domain, that synchronization completed, and the single-device elapsed time;
- the full six-RPC chain: GetCapabilities → Submit → GetJob/Watch. Cancel covers an explicit cancel.
  Retry covers a new capability/fence recovery of an interrupted attempt;
- the necessary persistent chain of `CandidateDigest`: the canonical request, the request digest, the new receipt
  (`candidate_digest`), the outbox, the result signature, and resume. The new document_type/version and the outbox
  row version land at the same time. The fields and verification of the old Metal/source contract are unchanged;
- path/digest/feature/limit fail closed. A result of an old attempt or fence is rejected. A simulated or abnormal result cannot be published.

Acceptance: the same client runs A's submit, observation, cancel, and recovery/retry through the six RPCs. `CandidateDigest` is
consistent across the canonical request/request digest, the receipt, the outbox, the signature, and resume. Tampering with any link is rejected.
The existing Metal/local tests are unchanged. Fake gRPC cases such as `sim-npu` move to the new contract. They cannot keep using the old
contract. P0 does not accept a bundle, a graph-only asynchronous fake, multi-rank/die, or profiler timing.

**P0 implementation record (2026-10-27; the code has landed, and it is not connected to a real device)**

- Contract identity: added `tcenv.remote.npu-source.evaluator-api.1` /
  `tcenv.remote.npu-source.evidence.1`. The document_type is `.request-digest` /
  `.receipt-id` / `.result-signature`, with `document_version=2`. The fields and digest bytes of the old
  `tcenv.remote.v1.*` (version 1) are unchanged (a same-source comparison script checked
  `request_digest_document` / `request_digest` / `attempt_receipt_id` / `provenance_document` /
  `receipt_document`). `contracts.ContractDialect` chooses the identity string and the receipt shape. It is not
  inferred from the request shape. `dialect_for` rejects an unknown or mixed API/evidence pair.
- Proto additions: `EvaluationRequest` fields 23/24 (`CandidateDigest`, `NpuExecutionSpec`),
  `TargetCapability` 5–9 (artifact/launch/subtype/device_groups/timing_sources),
  `EvaluatorProvenance` 18–22, and `Receipt` 9/10. `scripts/generate_evaluator_proto.py
  --check` passed (protoc 29.3 / grpc_python_plugin 1.69.0). The six RPC names and semantics did not change.
  No vendor-specific RPC was added.
- The P0 execution shape: `artifact_kind=source`, `launch_kind=KERNEL`,
  `launch_subtype=SIMT`, `synchronization=stream-event`, `required_timing_sources` allows only
  `DEVICE_EVENT`, and a single logical device group. bundle/graph/model/multi-rank/die/profiler are all `ContractError`.
- Persistence migration: the version allowlist of job store schema v4 includes v3. The in-place v3→v4 migration (adding
  `attempts.device_binding_json`) and v3 backup restore both have independent regressions. After migration, the task, the result, and the attempt are kept.
  An old attempt's binding is empty, so it is never reconciled by another device group. The v1/v2→v4 path stays.
- The terminal-state read path (after source has been deleted): `contracts.npu_stored_request_document` rebuilds the
  canonical request from persisted fields (the exact field set, a field-by-field check, CandidateDigest does not depend on source bytes, and it rejects
  legacy `candidate_sha256`), recomputes, and compares `jobs.request_digest`. `_validate_result_envelope`
  and `_validate_durable_state` when the store opens both run that check, and they cross-check the accepted base
  provenance, `attempts.device_binding_json`, and the signed result's device group/artifact/launch/
  timing. Therefore, after changing `task` / `execution` / adding `candidate_sha256` in `request_json`, or changing
  `jobs.provenance_json` or the attempt binding, both a direct `_job_by_id` read and a reopen after close fail closed
  (`from_stored` also no longer silently drops a legacy field). The old Metal read path is unchanged.
- The `CandidateDigest` chain: canonical request → request digest (binding the source sha256, the execution
  spec, and the device group) → receipt (`candidate_digest`, without double-writing `candidate_sha256`) →
  an outbox row `schema_version=2` + the result envelope → the HMAC result signature → resume.
  `GrpcEvaluator.wire_request_digest()` gives the wire digest. The only wiring point on the host side is
  `taic.evaluation_outbox.bind_wire_digest()` (`taic/orchestrator.py` calls it before `begin`,
  covered by the NPU host-adapter regression of `tests/shared/test_orchestrator_runtime.py` for begin→Submit→
  complete→resume).
  The wire digest **must not fall back**: when a field is missing, the client before Submit/GetJob and the outbox at
  begin/complete both reject with `request_digest_missing`. When a recorded value disagrees with the server's recomputation,
  it is rejected before Submit with `request_digest_mismatch`. In the check shared by complete and replay, the outbox
  recomputes the wire receipt under the NPU dialect (dropping the signature/measurement meta fields the host attached), so
  a rewritten `receipt_id` or canonical field of a retained result is rejected directly by replay.
- The host chain of selfcheck binds the same identity: `taic/selfcheck_bridge.py` binds with
  `bind_wire_digest(..., npu_contract=...)` before submit (selfcheck has no outbox row).
  `GrpcEvaluator.selfcheck` / `selfcheck_resume` bind the same identity that is about to be submitted and returned with
  `wire_request_digest()` when the request lacks a wire digest. The old Metal selfcheck path is unchanged.
- Device-group occupancy: it is an in-flight state with a reference count, not an ordinary lock. `GetCapabilities` occupies one slot for the whole
  probe/health/capabilities sequence. Each controller call adds another reference. The reference decreases only when the underlying call
  really returns. An RPC timeout only ends the wait. A stuck call still occupies the device, so the scheduler will not
  claim or start a candidate while the probe has not finished (after a bounded timeout there must still be no running attempt, device
  resource, or running marker). After the call really returns, the candidate starts and finishes normally. The scheduler's claim and
  "the attempt occupies the device group" complete inside the same critical section. A probe cannot insert itself between them. `cancel` / `reconcile`
  are owner calls of that attempt itself. They do not occupy a probe slot. The controller also refuses a probe or a known-good probe while a running marker exists,
  and it does not record the probe.
- Cleanup evidence must exist: when the fake ledger is deleted, `reconcile` returns `complete=False`
  ("ledger is missing"). A read or a release does not recreate the file. `clear()` is available only to the test assembly
  (`operator=True`). Result submission, Cancel, and the recovery path therefore quarantine.
- Every write and read path of the outbox checks the existing row: `begin` / `complete` / `unavailable` uniformly check `schema_version`,
  `transport`, and the API/evidence contract before any state or
  result write (a missing NPU field is rejected directly, and is not let through as an "old row"), plus `request_id`, `request_digest`, `CandidateDigest`, and the state.
  `complete` rejects rewriting a row that is already completed, and it does not write the result file when it fails. `unavailable` does not rebuild or
  cover a damaged NPU row. The loose compatibility semantics of old Metal stay. When the host orchestrator replays a result from the outbox, it returns
  that result directly and does not call `complete` again (so it also does not try to rewrite a completed row).
- A retained envelope must be authenticable: the NPU outbox forces a host result-signature key (a missing key raises
  `ValueError` at construction). Both complete and replay require `result.signature` and verify HMAC with that key,
  covering every field of the report, provenance, evidence, and receipt. Therefore "forge the attempt/fence and then use the public algorithm
  to recompute a legal `receipt_id`," "promote the evidence to measured/publishable," "rewrite the report or the provenance,"
  and a replay after a key change or a key revocation are all rejected. An outbox with no key can no longer retain an NPU result. The host digest
  and optional signature semantics of old Metal are unaffected.
- Device-group binding: `device_group_id/vendor_id/profile_digest/topology_digest/resource_generation`
  enter the capability (target.device_groups + provenance), the request digest, the receipt, the provenance,
  and Retry (the device group of the Retry capability must match the job record. A swapped group is
  `failed_precondition`). Submit also rechecks the capability's complete binding item by item before writing any job, and
  checks that it matches the request execution and the accepted provenance (including artifact/launch/subtype/timing). An idempotent replay
  also requires the binding to match the existing job, so a capability of an old generation cannot create a job for a request of a new generation,
  and it also does not create an attempt or start a worker. The attempt/lease persists the complete binding at acceptance into
  `attempts.device_binding_json` (store schema v4). `CleanupProof` carries the same set of
  vendor/profile/topology/generation. cancel/reconcile take effect only on "the binding that lease accepted."
  When a restart changes the group, it neither sends a cancel to the new group's controller nor marks the old attempt interrupted. It can only
  quarantine.
- Device facts enter the capability: `GetCapabilities` first does a read-only grant precheck
  (`JobStore.require_grant`, which does not consume the nonce and does not write a capability row) to confirm the caller is authenticated.
  When it does not pass, it returns `unauthenticated` / `permission_denied` directly and does not trigger any device operation. Only then does it use
  the controller outside the worker for a bounded
  `probe` / `health_check` / `capabilities` (`device_call_timeout_s`, default 2s), and it first confirms that the
  device group has no active attempt and no probe still in flight (the scheduler's claim and the attempt occupancy are in the same critical section,
  and the controller checks again against the ledger's running marker. When busy, the device side does not even record a probe). It checks
  that `logical_devices == 1` and `DEVICE_EVENT` timing in the
  facts, then checks vendor/profile/topology/resource generation and the P0 execution shape item by item. A probe failure, a timeout, an unhealthy result
  (including `ok=True` but `executed_known_good=False` because the known-good probe did not really run), or
  an inconsistent binding are all `failed_precondition`, and they fail before the nonce is consumed and before the capability is written. A missing controller in the NPU composition root
  is an assembly error (`ValueError` at construction). A controller that disappears at runtime can likewise only
  quarantine. `cancel` / `reconcile` reuse the same bounded mechanism: a timeout is handled as an infrastructure failure, the job stays
  in quarantine, no result is submitted, and cancelled/interrupted is not declared (the Cancel RPC itself returns within a bound).
- Timeout and diagnostic evidence: a candidate deadline still produces a completed report with `status=timeout`, but NPU evidence
  adds a `complete` field. `complete=false` must be unsynchronized, zero device time, zero launches, a clock domain of
  `unobserved`, and not publishable. `complete=true` must be synchronized, have at least one launch, a positive device elapsed time, and
  an observed clock domain. `status=ok` must have `complete=true`. `status=timeout` must not have `complete=true`.
  A report with `status=ok` must also satisfy `candidate_us ≈ device_elapsed_ns/1000` (a tolerance on the order of 1µs),
  executed by `contracts.npu_report_timing_check` in three places: the store (the worker result and the stored envelope), the host
  client, and outbox replay. So a self-contradictory result such as "candidate_us=50000 while device_elapsed_ns=1000"
  is rejected. Host API time and device event time stay separate. Host wait is never written as
  device elapsed.
- The driver boundary: `tcenv/remote/drivers/base.py` has only a typed protocol and data classes (`VendorFacts`,
  `PreparedAttempt`, `VendorOutcome`, `CleanupProof`, `HealthProof`). There is no shell, path, BDF, or
  vendor key-value. Fake vendor A (source → fake ELF/SIMT, a device event, and a cross-process resource ledger) lives only in
  `tests/support/vendor_sim/`. The production composition root does not import it.
- The production entry and the test composition root: `python -m tcenv.remote.grpc_service` raises `ValueError` directly on an `npu-source` contract
  (P0 has no production NPU adapter/controller), and it refuses to serve the old contract to a non-
  Metal target/backend. The test side has only one NPU gRPC composition root (`tests/support/vendor_sim/`,
  the new contract). `tests/support/npu_sim/grpc_service_entry.py` is explicitly downgraded to the legacy
  Metal/source transport acceptance root. The backend defaults to `sim-cpu` and rejects any NPU-form identity.
  The generic old-path fixture backend of `tests/support/job_engine.py` was changed to `sim-fake`. local,
  the selfcheck bridge, the private worker frame, the container execution plane, and the Metal default path were not changed
  (`tests/support/npu_sim/fake_backend.py` is a local Backend. It does not send a gRPC request, and it is outside the contract
  scope).
- Cleanup semantics: after the worker is killed, times out, or is cancelled, the controller outside the worker reconciles. `complete=False` →
  the job quarantines, no result is submitted, Retry is not allowed, and `close()` reports an error. Cancel of a terminal job no longer sends a
  cancel to the controller. Host API time and device event time are recorded separately. `candidate_us` is taken from
  the device event. Fake vendor `prepare` uses the already checked current binding throughout (`PreparedAttempt` and
  the ledger row both write vendor/profile/topology/generation). `reconcile` / `release_attempt` check the binding item by item before release:
  a resource of another group or another generation is neither deleted nor proved cleaned. The proof stays `complete=False` and lists
  them as live resources for quarantine. The running state also belongs to the lease: `mark_device_running` records the complete binding at that time.
  Only a driver `close` or a controller `reconcile` with a matching binding can clear it, and after clearing
  it must be rechecked as empty before `complete=True` may be returned. While a marker remains (or only a marker remains), the proof is always
  `complete=False`. A marker of another group or another generation is kept as it is. A successful proof must also be
  `complete=True` with empty `live_resources`. A self-contradictory proof (claiming complete while still listing a live resource)
  is handled as an infrastructure cleanup failure. The result is not submitted, Cancel does not terminate, and Retry is rejected.
- The terminal `request_id`: `request_id` is not part of the canonical digest, so
  `npu_stored_request_document` checks its identifier shape separately. `_validate_result_envelope` and
  `_validate_durable_state` both compare it with `jobs.request_id`. After tampering, both a direct read and a reopen
  fail closed.
- Verification evidence (each command run on its own):
  `tests/shared/test_remote_npu_{contract,grpc,cleanup}.py` **88 passed**
  (wire receipt and host HMAC tampering, a self-contradiction of clock and candidate time, a hanging cancel/reconcile,
  tampering of the terminal request_id/task/execution/provenance/attempt binding, a Submit across a generation
  capability, the fake vendor's generational prepare/ledger, a running marker and a rejection of another group's or another generation's
  reconcile while keeping the other side's running evidence, zero device calls under an invalid, expired, or revoked grant,
  a self-contradictory proof (complete=True with a live resource) quarantining on the submit, Cancel, and Retry paths,
  a health proof that did not run the known-good probe does not advertise available, an outbox row tamper, a completed row that cannot be rewritten,
  a damaged row that is not silently rebuilt, zero device calls from GetCapabilities under an active lease, the host selfcheck/adapter
  binding the wire digest, mutual exclusion of the probe sequence and candidate start, a missing ledger not counting as cleanup, and an in-group contradiction of timing or device count
  being rejected). After a probe timeout the device stays occupied until the real call returns. A capability missing launch_subtypes, or facts with
  multiple devices or HOST_WALL, is rejected.
  The six old files `test_remote_grpc_{adapter,tls,contract,revocation}.py` and
  `test_remote_{conformance,go_conformance}.py` **62 passed**.
  `test_orchestrator_runtime.py` **20 passed** (including the NPU host wiring regression and the blob wire-candidate evidence
  check: a legal blob result passes, and evidence with a swapped candidate is rejected).
  `test_remote_{job_engine,job_recovery,job_worker_bridge,container_engine,
  container_supervisor,runtime}.py` + `test_evaluation_outbox.py` **265 passed, 1 skipped**
  (the skip is the Linux-only `PF_KTHREAD` check. The in-place v3→v4 migration and the v3 backup-restore regression are in
  `test_remote_job_recovery.py`. The terminal-state read check of `_validate_durable_state` is covered in the same file).
  `test_selfcheck_bridge.py` under the local fence's default TMPDIR was **18 failed, 1 passed** (all
  AF_UNIX paths too long because of a short TMPDIR). Under `TMPDIR=/tmp` it was **19 passed**.
  `uv run pytest -q -m 'not gpu and not llm and not slow'`: **2287 passed / 6 skipped /
  32 failed**. All of those failures
  were caused by the local hmz fence environment: an AF_UNIX path too long in `test_selfcheck_bridge.py` (a short TMPDIR),
  `ps` forbidden (`test_children`, `test_run_detached`, `test_triton_baseline`), and the HOME authority
  log not writable (`test_selfcheck`, `test_harness`, `test_kernel_agent`). The failing files do not import
  remote, NPU, or the new tests.
- Not done (do not claim support from this): bundle/oneof/`artifact_set_digest`, the graph-only fake B, the P2a
  TSM simulator, a real P2 device, profiler timing, multi-rank/die, folding the device group into the evaluator
  epoch, and a rolling upgrade across contracts (legacy state and npu-source state are incompatible. Changing the contract
  needs a new state directory and a new evaluator epoch, so the Docker rolling-restart acceptance was not rerun).
  The Docker acceptance of `tests/support/npu_sim/grpc_sim_runner.py` (this machine has no Docker permission; only the
  import and entry-rejection regression was done). Every result is `simulated=true` and `publication_allowed=false`.
  There is no performance or publication conclusion.

### P0b: an independent content-addressed blob channel and a candidate blob reference (implemented, no real device)

On top of the P0 loop, add only the data plane and the necessary integration. Do not change P0's semantics:

- the design, the state machine, authorization/quota/cleanup, and the simulation matrix are in §4.5;
- the new contract `tcenv.remote.npu-blob.*` (document version 3) adds only the form "candidate bytes come from a blob."
  `artifact_kind=source`, `KERNEL`/`SIMT`, a single device group, and `DEVICE_EVENT` are exactly the same as P0;
- an independent gRPC `BlobChannel` service (a new proto package). It does not add an Evaluator RPC, and it does not change the six RPCs or the old
  field numbers, digest, or HMAC;
- acceptance does not cover P1's bundle or graph-only fake, P2a's TSM simulator, or any real device.

**P0b implementation record (2026-10-28; the code has landed, and it is not connected to a real device or object storage)**

- The data plane: `tcenv/remote/blob_channel.py` (the manifest state machine, chunk files, scope binding, quota/TTL,
  leases and sweep, quarantine) and `tcenv/remote/blob_service.py` (the `BlobChannel` servicer). The proto is
  `proto/tcenv/remote/blob/v1/blob.proto`. The generated code is in `tcenv/remote/blob/v1/`, generated together by
  `scripts/generate_evaluator_proto.py` and checked with `--check`. `evaluator.proto` adds only field 25,
  `EvaluationRequest.blob_ref`. The six RPCs and fields 1..24 are unchanged. The generated bytes are reproducible.
- The contract: `contracts.NPU_BLOB_DIALECT` (`tcenv.remote.npu-blob.evaluator-api.1` /
  `tcenv.remote.npu-blob.evidence.1`, document version 3). The blob form's `candidate_digest.algorithm`
  is fixed at `sha256-blob-v1`. `blob_ref` is required, and source bytes are forbidden. `npu-source` rejects `blob_ref`.
  The receipt, provenance, timing evidence, and result signature have the same shape as P0. The digest enters through
  `candidate_digest`. The descriptor enters through the request digest.
- Integration: before writing any job, `Submit` requires the blob to be `ready`, the scope to be the same, and the descriptor to match the request
  (not ready, or a cross-scope blob, is always rejected, and no job, no attempt, and no lease are created). At attempt dispatch the
  engine injects a trusted blob root (`<state_dir>/blobs`. The agent cannot provide a path). The fake worker reads by content id
  in chunks and rechecks the whole digest. The chunk count, the maximum chunk, and the digest are written into the fake ledger. A terminal state releases the lease and cleans up under the policy.
  A cleanup failure → blob `quarantine` plus a hazard recorded on the job. After a crash or a restart, `reconcile_blobs` releases orphan leases according to
  `JobStore.live_request_ids()`.
- On the host side: `EvaluationRequest.wire_candidate_digest` (host-only, not in `to_dict` or the old digest)
  records the digest of the upload product. `bind_wire_digest` binds the wire digest and the wire CandidateDigest together.
  A blob outbox missing that field is `request_digest_missing`. The row/result `candidate_digest` is checked against the wire value.
  Tampering with the row, the receipt, the evidence, or the host signature is rejected.
- Review fixes of quota and replay (after `af575be`): the byte quota originally counted only chunks already on disk, so two 8-byte declarations under
  `max_scope_bytes=max_total_bytes=12` could both pass and each write full. It now reserves by the declared size at `begin` and
  rechecks at `write_chunk`. The ledger also reports `reserved_bytes` / `quota_bytes`. Replay originally recognized only the last chunk. After writing
  offsets 0/4/8, replaying offset 0 was wrongly rejected. It now locates any confirmed chunk by the declared boundary and checks the full length and the bytes.
  New store cases were added (two unfinished declarations in the same scope / over the global quota across scopes, abort releasing the reservation, a write that fails closed with zero bytes on disk after the quota is lowered, and replay of a non-divisible tail chunk) and gRPC cases (BeginUpload reserving the scope/global quota,
  replaying offset 0/4 across several later chunks, and rejecting a non-boundary and different bytes). Concurrent use of the same content id no longer errors under idempotent replay.
  The assertion was changed to a continuous prefix, commitable, and byte-identical.
- Review fixes of idempotent replay and outbox identity (after `35d8364`):
  `JobEngine.submit` looks up the persistent job row first. Only a **new** accepted job requires a ready blob and takes a lease. A job whose terminal
  cleanup has already deleted the bytes, when `Submit` is called again with the same request/digest, replays from the committed row (the same attempt/receipt,
  no new lease, and no rebuilt bytes). A different digest or another grant scope is still rejected under the original semantics. Originally the lease was taken before the
  replay lookup, so a repeated `Submit` after completed got `not_found: blob does not exist`.
  `EvaluationOutbox._expected_candidate` no longer falls back to the host `candidate_sha256`
  (the empty-source digest) for a blob contract. A missing `wire_candidate_digest` is `request_digest_missing`. `unavailable` runs the same identity gate
  before creating or rewriting any blob row (a missing wire digest or a missing wire CandidateDigest is rejected.
  When there is no persistent acceptance record, it does not write a row and returns silently, following the existing missing-wire semantics). Originally `unavailable` checked only
  the wire digest, and would write a row with a forged empty-content digest of `sha256-blob-v1`.
- Review fixes of the orchestration layer and concurrent submit (after `946cb34`):
  the host orchestrator's NPU evidence check was changed to the wire CandidateDigest (under the blob form, the host `candidate_sha256`
  is the empty-source digest and cannot be the expected value. A missing wire candidate is `request_digest_missing`. The evidence
  candidate's algorithm/value must match the outbox dialect). `JobEngine.submit` puts "the replay decision +
  taking the lease + the persistent commit" inside the same critical section. Two concurrent Submits with the same request id and different blobs or digests leave
  only the winner's lease (the loser is `already_exists`. It neither adds an orphan lease nor wrongly deletes the winner's lease).
  `bind_wire_digest` first checks whether an existing `wire_candidate_digest` was changed by the evaluator, and then does the first blob
  binding (a contradiction is `request_digest_mismatch`. If the evaluator no longer gives a candidate, it is
  `request_digest_missing`). It no longer infers the form from "whether the candidate equals the host digest." A zero-byte blob
  (whose digest happens to equal the empty-source digest) can also be bound correctly.
- Mutation checks (temporarily changed, then restored): skipping the commit digest check, ignoring a cleanup failure, accepting an old attempt/fence,
  skipping the scope check, and removing both ready guards at once all turned the corresponding tests into failures. Changing the quota back to counting only bytes on disk makes
  the reservation case fail. Changing submit back to taking the lease first makes the replay cases after completed, failed, and restart fail. Removing
  the outbox's candidate fallback and the `unavailable` gate makes the missing-candidate case fail. Changing the orchestration layer back to comparing
  the host `candidate_sha256` wrongly rejects the blob evidence case. Replacing Submit's critical section with an empty context makes the concurrent case
  show two leases again. Changing `bind_wire_digest` back to comparing by value first lets the rebind-tamper case pass the tamper.
  The chunk/offset, the ledger, and `io.crashes` recorded by FaultIO prove the fault really fired.
- Verification evidence (each command run on its own):
  `tests/shared/test_remote_blob_channel.py` **36 passed** (boundaries, binary, read/write peaks, crash resume,
  replay of any confirmed chunk and a short tail chunk, out of order, a wrong digest, the same id with a different size, not ready, cross-scope, an old attempt,
  an unfinished declaration reserving the scope/global quota by the declared size, abort releasing the reservation, a write with zero bytes on disk after the quota is lowered, concurrency, expiry/
  sweep, cleanup quarantine, orphan release, and corrupt-chunk detection);
  `tests/shared/test_remote_blob_grpc.py` **18 passed** (a real gRPC upload and a streaming download that are byte-identical,
  an empty file, a missing, expired, revoked, or over-authority grant with zero bytes on disk or zero reads, rejection of out of range, over the chunk, and out of order, resume,
  a repeated chunk/commit, a digest mismatch that fails closed, the same id with a different size, abort, a bounded prefetch for a slow consumer,
  a message with no path/URL/command, and BlobChannel separated from the six RPCs with field numbers unchanged);
  `tests/shared/test_remote_blob_contract.py` **21 passed** (not ready or cross-scope cannot Submit,
  the end-to-end digest chain and the fake worker's chunked-read ledger, a repeated Submit of the same request after completed, failed, or a restart
  that replays from the persistent row and does not create a new lease, a concurrent Submit of the same request id and a different blob that leaves only the winner's lease, outbox
  bind/replay/rebind tampering and rejection of a missing field, `unavailable`
  with a missing wire CandidateDigest that does not write a row and does not forge an empty-content digest, an in-store tamper of `blob_ref`'s sha/size/chunk/media
  that fails closed on both a direct read and a reopen, an interrupted attempt that Retries with the same blob, a cleanup failure
  that quarantines, a restart that releases an orphan lease, npu-source rejecting `blob_ref` while the old Metal digest is still version 1);
  `tests/shared/test_remote_blob_go_conformance.py` **7 passed** (Go independently rebuilds the canonical
  request, receipt, and signature, and rejects five classes of tampering: candidate, blob size, canonical JSON, receipt id, and HMAC).
  The existing P0 regression: `test_remote_npu_{contract,grpc,cleanup}.py` **88 passed**. The old
  `test_remote_grpc_{adapter,tls,contract,revocation}.py` + `test_remote_{conformance,
  go_conformance}.py` **62 passed**. `test_remote_{job_engine,job_recovery,
  job_worker_bridge,container_engine,container_supervisor,runtime}.py` +
  `test_evaluation_outbox.py` + `test_orchestrator_runtime.py` **283 passed, 1 skipped**
  (the Linux-only skip is unchanged). `test_selfcheck_bridge.py` under `TMPDIR=/tmp` was **19 passed**,
  and under the local hmz fence's default TMPDIR it is still **18 failed / 1 passed** (an AF_UNIX path too long; the test was not changed).
  `uv run pytest -q -m 'not gpu and not llm and not slow'`: **2371 passed / 6 skipped /
  32 failed**. The 32 items are still entirely the local fence environment (the selfcheck AF_UNIX path, `ps` forbidden, and the HOME authority log
  not writable). The failing files do not import the new remote, NPU, or blob code.
- Not done (do not claim from this): large-file or GB-model throughput and capacity, real object storage, cross-site performance, a large artifact on a real NPU
  being loaded, multipart and operations quotas, storage atomicity on a server SIGKILL, a bundle or a graph-only fake, and the P2a TSM
  simulator. Every result is `simulated=true` and `publication_allowed=false`.

### P1: a bundle, a graph-only asynchronous fake, and conformance

Extend on the P0 loop. Do not change P0's source-only semantics:

- enable the source/bundle oneof and ArtifactBundle/ExecutionSpec as a later version of the same new contract.
  The bundle must be newly versioned. It cannot be an optional field of old v1;
- a second fake vendor B: graph-only (`GRAPH`) plus asynchronous service-style execution, with no ELF, stream, rank, or die.
  Synchronization and timing evidence are mapped from the completion token returned by the service;
- extend `TimingEvidence`: completeness is judged by the declared topology. The absence of rank/die is not judged as missing. Host launch time is recorded
  separately and cannot be written as device elapsed. The bundle's `artifact_set_digest` enters the signed result envelope;
- finish the CandidateDigest/receipt/outbox/signature/recovery loop of the bundle, and the Python/Go goldens;
- the old contract accepts only the existing Metal/source and the old verification semantics. Every NPU request (including simulated/fake and
  single source) takes the new contract. Fakes such as `sim-npu` no longer have an old-contract exception. The old contract is open only to
  the existing Metal target. The request shape is not used to decide. The server fails closed by contract + required_features;
- an unknown Protobuf field is explicitly rejected by the server according to the contract. The old Metal source request, the six RPCs,
  and the old result verification must not be changed.

**P1 implementation record (2026-10-29; the code has landed, and it is not connected to a real device, SDK, or object storage)**

- Contract identity: added `tcenv.remote.npu-bundle.evaluator-api.1` /
  `tcenv.remote.npu-bundle.evidence.1`. The document_type is `.request-digest` /
  `.receipt-id` / `.result-signature`, with `document_version=4`. The document, fields, and digest bytes of P0 (v2), P0b (v3), and the old
  `tcenv.remote.v1.*` (v1) are unchanged. `ContractDialect.artifact_form`
  adds `bundle`. `candidate_algorithms` at v4 is `("sha256", "sha256-bundle-v1")`.
- The source/bundle oneof: the `artifact` of a v4 request must be exactly one branch —
  `{"source": {size, sha256}}` (inline source) or `{"bundle": <ArtifactBundle>}` (an artifact set). Two branches or
  zero branches, stuffing a bundle into v3, or feeding a v4 request to an old contract, are all `ContractError`. v4 rejects
  a request-level `blob_ref` (a large item takes the P0b channel per entry). Both directions of choosing the branch and the contract version
  fail closed. The contract is not guessed from the request shape.
- ArtifactBundle (`tcenv/remote/artifact_bundle.py`):
  `schema_id=tcenv.remote.npu-bundle.artifact-bundle.1`. Each item has only a relative POSIX path, a public role
  (`SOURCE` / `EXECUTABLE_MODULE` / `GRAPH_DEFINITION` / `MODEL_DEFINITION` / `PARAMETER_TABLE` /
  `AUXILIARY`), a media type, the actual byte size, and the sha256.
  `artifact_set_digest = SHA256(RFC8785(canonical_manifest))`. The manifest covers only schema_id,
  schema_version, path/role/media_type/size/sha256, and is stably sorted by path. It does not contain the bytes, the transport form,
  the device group, placement, ExecutionSpec, or the cache policy. The actual-byte recheck does no newline or Unicode normalization
  (CRLF/BOM is a different artifact). It rejects an absolute path, a `..` / `.` / empty segment, a backslash, a control character, leading or trailing whitespace,
  a duplicate or case-conflicting path, a symbolic link, a device node or FIFO, over the inline limits of 262144 per item, 1000000 total, and 64 items,
  a size or sha256 that does not match the bytes, and a blob reference that does not match the manifest identity. A small item is not allowed to be a blob. A large item is not allowed to be inline.
- ExecutionSpec: a v4 document explicitly contains `schema_id`, `task_family` (`kernel` / `graph`),
  `artifact_kind`, `launch_kind`, `launch_subtype`, the media type, the logical `device_group`,
  `resources` (`logical_devices` plus `required_rank_spans` / `required_die_spans`; `null` means that
  dimension does not exist), the required timing source, and synchronization. The shape is derived from the task family
  (kernel → source/KERNEL/SIMT/stream-event, graph → bundle/GRAPH/SERVICE/
  service-completion-token). The cache policy is still a request-level field. There is no field for BDF, a physical rank, or fabric. `VendorFacts.ranks/dies` (0 = that dimension does not exist) come from the trusted profile. During the GetCapabilities
  probe, the engine compares them item by item. When the agent declares a rank span and the profile does not have that dimension, it is `failed_precondition` before create/start
  (no job, no attempt, and the device is not touched).
- The second fake vendor B (`tests/support/vendor_sim/vendor_b.py` + `graph_service.py`): a bundle /
  `GRAPH` / `SERVICE`, **with no ELF, no stream, and no rank/die**. `prepare` hands the graph job to a file-backed
  asynchronous service and returns `queued` immediately (`launch_returned_before_completion=true`). `execute` polls the service
  until it returns the completion token of this submission. `device_elapsed_ns` comes only from the service record.
  `host_api_elapsed_ns` is the host polling time. The shape difference from A is that the compile product, the synchronization semantics, and the completion observation
  all differ at once. It is not a rename that reuses A's SIMT behavior. A is also served by the source branch of the same v4 contract
  (`BundleSourceGrpcHarness`), which proves both oneof branches can really run.
- TimingEvidence v2 (`tcenv.remote.npu-bundle.timing-evidence.2`): added
  `artifact_set_digest`, `topology` (`logical_devices` / `declared_devices` /
  `required_rank_spans` / `required_die_spans`), `spans` (one per device; rank/die are
  `null` when not applicable, and a dimension that is not in the declaration must not be invented), and an optional `buffer` (flushed/written/delivered/
  dropped/overwritten). Completeness is judged by the declared topology: a missing declared device span, a missing declared rank/die span, an unknown clock domain,
  `device_elapsed_ns` not equal to the slowest span, a buffer drop, overwrite, missing flush, or short delivery, or inconsistent span clock domains
  → only a diagnostic row with `complete=false` and `publication_allowed=false`. `status=ok` must be complete.
  `status=timeout` must not be complete. Host time and device time are always two fields. v1 evidence was not changed by a single character.
- The chain and persistence: a v4 canonical request (including the `artifact` oneof) → the request digest → the receipt
  (`candidate_digest` + the device group, with no `candidate_sha256`) → an outbox row `schema_version=2` →
  the HMAC result signature → resume. The inline bytes of a bundle are stored in the job's
  `source` column as a canonical payload (the same lifecycle and terminal cleanup as old source). `from_stored` rebuilds the typed bundle and rechecks
  that the payload matches the `artifact` document. On the host side, `wire_candidate_algorithm` was added (host-only, not in
  `to_dict` or the old digest): the two v4 branches use different CandidateDigest algorithms. Binding only the value would let a bundle
  digest be treated as an inline digest. A missing algorithm in the outbox is `request_digest_missing`. The `candidate_sha256` / receipt / outbox / HMAC semantics of old Metal/source and
  P0/P0b are unchanged.
- The boundary inside and outside the worker: `FakeVendorBDriver.close` does only a cooperative collect. The real release is given by `FakeVendorBController.reconcile` outside the worker,
  which checks the service state by attempt/fence/the complete binding and then produces
  `CleanupProof`. A lost, duplicate, or wrong completion token, `never_complete`, a worker SIGKILL after submit,
  and a service that refuses to release (`keep_service_job`) → none of them has an `ok` result. Cleanup that is not proved is quarantine, and
  Retry is rejected. When the service leaves the submission live, the evidence stays observable.
- The six RPCs and the wire: `evaluator.proto` adds `ArtifactBundle` / `ArtifactBundleEntry` (entry content is
  a real oneof: `data` or `blob_ref`), `EvaluationRequest.bundle = 26`, `NpuResourceRequirements`,
  and `NpuExecutionSpec` 8..11. The six RPC names, fields 1..25, and the old digest/HMAC are unchanged.
  `scripts/generate_evaluator_proto.py --check` passed (protoc 29.3). An old contract that receives a v4
  execution or bundle field rejects it explicitly by contract. An unknown Protobuf field is rejected at the four levels of request, execution,
  bundle, and bundle entry (`reject_unknown_fields`).
- Python/Go goldens: `tests/support/golden/remote/npu_bundle_v4.json` is generated by production functions. An independent Go
  verifier (`tests/support/remotecontract`) rebuilds, from the raw fields only, the canonical manifest,
  artifact_set_digest, the request document, the receipt, the result envelope, and the HMAC, and independently recomputes the completeness rules of v2 evidence
  (declared device spans, aggregated device time, host/device separation, and the absence of rank/die). The old
  `evaluator_v1.json` and `npu_blob_v3.json` vectors continue to pass.
- Verification evidence (each command run on its own): `test_remote_npu_bundle_contract.py` **42 passed**,
  `test_remote_npu_bundle_grpc.py` **8 passed**, `test_remote_npu_bundle_cleanup.py`
  **14 passed**, `test_remote_npu_bundle_go_conformance.py` **12 passed** (76 in all). The P0/P0b
  regression `test_remote_npu_{contract,grpc,cleanup}.py` +
  `test_remote_blob_{channel,contract,grpc,go_conformance}.py` **170 passed**. The old
  `test_remote_grpc_{adapter,tls,contract,revocation}.py` + `test_remote_{conformance,
  go_conformance}.py` **62 passed**. `test_remote_{job_engine,job_recovery,
  job_worker_bridge,container_engine,container_supervisor,runtime}.py` +
  `test_evaluation_outbox.py` **265 passed, 1 skipped**. `test_selfcheck_bridge.py` under the local
  fence's default TMPDIR was **18 failed / 1 passed** (an AF_UNIX path too long; the test was not changed). Under `TMPDIR=/tmp` it was
  **19 passed**. `uv run pytest -q -m 'not gpu and not llm and not slow'`: **2447 passed /
  6 skipped / 32 failed**. The 32 items are still the local fence environment (the selfcheck AF_UNIX path, `ps` forbidden, and the HOME
  authority log not writable). The failing files do not import the new P1 code.
- Mutation checks (temporarily changed, then restored; the corresponding tests turned into failures): skipping the digest recheck of the bundle manifest, allowing
  a `..` / `.` path segment, allowing an artifact to carry both branches at once, skipping the declared-device-span check, letting fake B use host
  time as device time, letting the driver accept an arbitrary completion token, and letting `_reconcile_device` return
  success directly. Fault injection first proves the trigger (the service records `fault_fired` / `device_failed`, or the submission is still live) and then asserts
  the result.
- Not done (do not claim from this): the P2a TSM simulator, a real TX SDK/driver/firmware, a real graph package format and
  signature check, multi-die/rank aggregation and profiler timing, GB-scale artifacts and object-storage throughput, container device mapping,
  and production publication. `python -m tcenv.remote.grpc_service` still errors directly on an NPU contract. Fake vendors live only in
  `tests/support/vendor_sim/`. Every result is `simulated=true` and `publication_allowed=false`.

**P1 review fixes (2026-10-29, an independent review after a Cursor interruption; still no real device)**

Each item first writes a reproduction that can fail, then changes the code, and finally does a mutation check (temporarily changing the fix back to the old behavior, and confirming the corresponding test turns
into a failure). Item-by-item conclusions:

1. **A parent-directory symbolic-link escape in `materialize` (confirmed, fixed).** Reproduction: place
   `graph -> <outside the bundle root>` in the attempt directory. The old implementation's `target.parent.mkdir(parents=True, exist_ok=True)` successfully
   followed that link, and `open("xb")` wrote the bytes outside the root (the outer directory really did contain `main.json`). The old code checked only
   the final target and the root itself. It did not check the intermediate segments. The fix: `_descend_without_symlinks` does `lstat` segment by segment
   (a link, an ordinary file, or a device node is always rejected). The final file is opened with `O_CREAT|O_EXCL|O_NOFOLLOW`. The read-back also uses
   `O_NOFOLLOW` and `fstat` to recheck that it is an ordinary file. The root itself is also rejected by `lstat` if it is a link or not a directory. Regressions:
   `test_materialize_refuses_a_symlinked_parent_instead_of_writing_through_it` (asserting the directory outside the root is still
   empty), `..._at_the_target_name`, and `..._a_symlinked_root_or_a_file_in_the_way`. At the same time,
   "one entry path is the parent directory of another" is rejected at manifest-check time (otherwise materialize would write halfway).
2. **The v4 result evidence descriptor was mislabeled as v1 (confirmed, fixed).** Reproduction: run a real six-RPC
   graph job to completion, and read `EvaluationResult.evidence` directly (not through the internal document). The old value was
   `schema_id=tcenv.remote.npu-source.timing-evidence.1` + `media_type=application/json`, while
   the actual bytes were a v2 document. Both ends used the same wrong value (`job_store` chose v1 by `npu_source`,
   and `grpc_client` also expected v1 by `npu_source`), so they did not alarm each other. The Python golden, however, was the v2 schema plus
   the v2 media, and the signature document also used v2, so the wire and the golden contradicted each other. The fix: `ContractDialect` explicitly carries
   `evidence_schema_id` / `evidence_media_type`. v4 takes v2/v2. Generation and persistent reads in `job_store`,
   the check in `grpc_client`, and `result_signature_document` (the signature entry shared by both ends and the persistent read) all check by dialect.
   The report descriptor can only be `tcenv.eval-report.v3`. v4 is the first version that "forces the identity it writes itself"
   (`enforce_evidence_identity=True`). v1–v3 still write the historical `application/json`, but the schema is no longer guessed from
   `npu_source`. Each dialect declares it explicitly, and the real-envelope assertions of P0/P0b pin these two
   identities (otherwise the next change would quietly carry a v1/legacy id onto them as well — during this review that did happen once first,
   and the new assertion caught it on the spot). Regression: the six-RPC test asserts directly that the schema/media of `final.result.evidence`
   equals the golden's `unsigned_result.evidence`. `test_the_signed_evidence_descriptor_is_the_version_two_identity`
   proves all three mislabels are rejected by the signature entry. P0 and P0b each add one descriptor-identity assertion. The media type of v1–v3 still
   disagrees with the old golden (frozen). The risk is written into the residual risks.
3. **Uniqueness and completeness of device × rank in TimingEvidence (confirmed, fixed).** Reproduction: one device, two ranks,
   and complete evidence with `required_rank_spans=2` was rejected by the old rule "timing evidence reports a device span twice"
   — that is, `required_rank_spans>1` could never be complete. And a case such as "2 devices reporting only the two ranks of device-0"
   was given only "a duplicate device" by the old rule. The heuristic of the rank set plus `len(spans)%R` could not see
   the device×rank coordinate at all. The fix: span uniqueness became the `(device_id, rank, die)` coordinate. Completeness became the exact Cartesian product of the declared topology
   (exactly one per device × each rank × each die; one extra or one missing is rejected). A span may name only
   a device in `declared_devices`. A rank or die outside the declared range is rejected. A `null` dimension is still not required, and must not be invented.
   A graph-only vendor is not penalized for rank/die. `device_group_requirements` / `_topology_document` add
   an upper bound of "coordinate count ≤ 64." A topology that no evidence row could ever cover is rejected at the request stage. Regressions:
   `test_a_device_with_two_ranks_reports_one_span_per_rank`,
   `test_completeness_is_the_cartesian_product_of_the_declared_topology` (a missing device, a missing rank of some device,
   a duplicate coordinate, an out-of-range rank, an undeclared device),
   `test_a_graph_only_vendor_is_not_penalised_for_absent_rank_or_die_spans`, and
   `test_a_topology_no_evidence_row_could_cover_is_refused_up_front`. The Go verifier independently recomputes the same set of
   golden vectors (`npu_bundle.completeness_vectors`, 6 of which 4 should be rejected). The Python side also asserts
   that the two sides' verdicts agree.
4. **The rollback scope of a failed multi-blob-entry attach (partly refuted, tightened; the second path was completed after review).** Reproduction
   attempt: job A already holds the lease of X, then submit job B that references X plus an uncommitted Y. The old implementation's `release(B)`
   deletes only B's lease. A's lease is kept (released by request id, and it does not cross requests). The real hazard is leases of **different attempts**
   on the same request id (the P0b channel binds a lease to an attempt/fence, which P2a will use):
   the old rollback released by request id and deleted the old attempt's lease as well. The fix: `BlobStore.detach(scope,
   content_id, request_id)` deletes only the lease of a single (blob, request) (the bytes are kept, and the file is not deleted).
   `_lease_blob` records the content ids this loop really added and rolls back only those. Regression:
   `test_a_rejected_multi_entry_submit_only_rolls_back_its_own_leases` (the old attempt's bound lease
   survives, this round's new lease is reclaimed, the rejected Submit leaves no job, and the bytes are still usable). The honest conclusion: the literal "release the lease of an already accepted job of the same
   request" is unreachable in the current implementation (`job_exists` being true means it does not lease at all, and
   `_submit_lock` serializes). That is stated here, rather than treated as a bug that already happened.
   The second review found that after the same attach there is still **a second whole-request `release`**: `JobEngine.submit`,
   when `_lease_blob` succeeds and `store.submit` then fails (for example the capability has already expired), still called
   `blob_store.release(request_id, cleanup=False)`. Reproduction: the same request first holds `older`'s
   attempt/fence lease, then submits a bundle that references only an already ready `fresh` and gives a capability that was never issued.
   Before the call, `older.leases == (request_id,)`. After the call it became `()`. `fresh` was also cleared.
   The fix: `_lease_blob` returns `_ArtifactLease(scope, content_ids)` (the leases this round really added).
   The failure path of `submit` was changed to `_drop_attached_blobs(lease.scope, request_id, lease.content_ids)`.
   `job_engine` no longer has a whole-request `release` (only the terminal cleanup `_release_blob_lease` remains,
   which is supposed to release every lease of that request). Regression:
   `test_a_store_rejection_after_attach_keeps_an_older_attempt_lease` (the old attempt lease survives and
   is still bound to the attempt/fence, this round's new lease is reclaimed, there is no job row, and both blobs are still ready). The original attach-failure
   regression is kept. Mutation check: changing that path back to `release(request_id)` turns the new regression into a failure immediately.
5. **A blob-form bundle was still accepted when there was no blob channel (confirmed, fixed).** Reproduction: a v4
   frontend with no `blob_store` submits a bundle with a blob entry. The old implementation created the job and the attempt as usual and leased the device. The worker then returned 17 because `TCENV_BLOB_ROOT` was missing,
   which was recorded as a retryable infrastructure failure. The fix: `submit` rejects first inside
   `_validate_submission` (`failed_precondition`). `retry` makes the same judgment from the persisted request
   before redispatch. `_lease_blob` also no longer skips silently. Regression:
   `test_a_bundle_that_needs_the_blob_channel_is_refused_before_it_exists` (asserting no job row and no submission on the service,
   while an inline bundle on the same frontend can still complete).
6. **A sweep of similar variants:** this review found no new hole in the async completion token (lost, duplicate, wrong, never_complete, the worker killed, the service
   refusing to release) or in the resource ledger. The corresponding regressions stay in the original files. The schema identity of the report descriptor
   had not been checked by anyone. It was folded into the signature-entry check of item 2. A terminal blob-cleanup failure of a bundle originally had only
   the P0b single-blob regression. `test_a_failing_bundle_blob_cleanup_is_quarantined_not_hidden` was added
   (injecting a `remove` I/O failure → blob quarantine plus a hazard recorded on the job, not disguised as a clean cleanup). The similar hole "rollback
   covers only this lease" did have a second path (see the second round of item 4). It was fixed together, and a regression was added.

**P1 review fixes (the second round, 2026-10-29; still no real device)**

The second independent review reproduced 7 problems item by item. All of them were written as regressions that fail first, and then fixed (the dispatch guard of item 3 was
completed in the third round; see the end of that item. The other items closed in the second round):

1. **`materialize` still had a parent-directory symlink TOCTOU (confirmed, fixed).** Reproduction: after the "segment-by-segment check" and
   before the write, replace the already checked `graph` directory with a link pointing outside the root (injected by a script). The old implementation then reported
   `BundleError` because of the second item, but `main.json` had already really appeared outside the root. `O_NOFOLLOW` protects only the last segment. The path name is
   resolved again at `open`. The fix: use a **dir-fd**. Open the root relative to its parent with `open(O_DIRECTORY|O_NOFOLLOW)`
   (if it does not exist, `mkdirat`). Each parent directory is descended with `openat(O_DIRECTORY|O_NOFOLLOW)`,
   and a missing one is `mkdirat`. The file is created with `openat` + `O_CREAT|O_EXCL|O_NOFOLLOW`. After the write, `fstat` and the read-back recheck from **the same fd**.
   No step does a second path-name resolution. Regression:
   `test_materialize_cannot_be_raced_into_writing_through_a_swapped_parent` (a deterministic rename race,
   asserting the directory outside the root is empty and the bytes stay in the directory that was really opened). Under the old implementation that race really wrote a file outside the root.
2. **The no-channel guard broke terminal idempotent replay (confirmed, fixed).** Reproduction: after a blob-backed bundle finishes `completed`
   and is closed, reopen it with a frontend that has no `blob_store`. A Submit of the same request/digest got
   `failed_precondition no blob channel`, rather than completed plus the original receipt. The fix: the artifact-channel
   check moved from `_validate_submission` into the "this is a new job" branch (`not job_exists`). Replay of an existing job
   still answers from the persistent row. A new job still fails closed. Regression:
   `test_a_terminal_bundle_job_replays_without_the_blob_channel` (both the completed and cancelled
   terminal states replay the original receipt and state, and a new blob job on the same frontend is still rejected and leaves no job).
3. **Fail-closed before create/start was still incomplete (confirmed, fixed).** (a) `retry` checked only the channel, not
   ready/descriptor: the reproduction is that after the first attempt is `interrupted`, the blob is released and deleted, and Retry still writes a new queued
   attempt, and the worker exits 17. The fix: before writing a new attempt, Retry uses the persisted request to `_lease_blob` again
   (ready item by item, the descriptor matches, and the lease is taken again). A failure rejects and does not create an attempt. The normal path still rolls back only the leases
   added this time. Regression: `test_retry_refuses_a_blob_that_is_no_longer_ready` (the job is still the same
   interrupted attempt). (b) A crash leaves an `accepted` blob job that has not yet been enqueued. When it is reopened with no `blob_store`,
   it was still scheduled and really created a worker. The fix: `_run_worker` checks the
   artifact once more before `supervisor.create`. If it cannot be served, the attempt fails with `artifact_unavailable`. No process is created, and the device is not touched. Regression:
   `test_a_recovered_accepted_bundle_job_never_spawns_a_worker_without_the_channel` (create an
   accepted row directly and reopen, asserting `worker_pid is None`, no submission on the service, and the correct failure code).
   The third-round review added: that dispatch guard checked only `blob_store is None` at the time. It did not recheck the blob item by item. Reproduction: upload a
   ready blob → `_lease_blob` in the real Submit order, then create an accepted row directly (the crash window) →
   `store.release(request_id)` deletes the artifact → close and reopen on a frontend that **keeps the channel**. It still
   created and started a worker (`failure.code=worker_failed`, the message is worker exited 17, and
   `worker_pid` is non-empty). The fix: `_unservable_artifact_error` takes the job row's blob scope through the new
   `JobStore.job_blob_scope`, and rechecks ready, a matching descriptor,
   and that the lease still belongs to this request for every descriptor. The failure reason is written into the message of `artifact_unavailable`. Regressions:
   `test_a_recovered_accepted_job_with_a_deleted_blob_is_refused_at_dispatch` and
   `test_a_recovered_accepted_job_with_a_quarantined_blob_is_refused_at_dispatch` (both assert
   `worker_pid is None`, no submission on the service, and a failure of `artifact_unavailable`). The ready/scope/descriptor/lease checks of a new job
   and the terminal no-channel replay semantics stay unchanged.
4. **Two semantic gaps in Go conformance (confirmed, fixed).** (a) `verifyEvidenceCompleteness` did not check
   that `topology.logical_devices` matches the length of the declared list, and did not reject a duplicate device: changing the main evidence's
   `logical_devices` to 2 (still only one device/span) was rejected by Python, while `go run .` was still `ok`. The fix:
   Go adds a count-agreement and duplicate-device check, and puts the two negative vectors `logical-devices-disagree-with-the-list` /
   `duplicate-declared-device` into the shared golden (the Python side rejects them the same way). (b) `verifyBundle`
   did not check the v4 evidence descriptor identity: consistently changing the descriptor in both the unsigned and the document copies to the v1 schema plus
   `application/json`, recomputing the canonical form, and re-signing with the golden key was rejected by Python for identity, while Go was still
   `ok`. The fix: Go fixedly checks the v2 schema and the v2 media type. Regression
   `test_the_go_verifier_rejects_a_consistently_resigned_version_one_descriptor` (keeping only the legal
   vector, so the failure reason is identity rather than HMAC or the vector).
5. **A lease-cleanup gap of queued/accepted Cancel (confirmed, fixed).** Reproduction: stop the scheduler, Submit,
   then Cancel. The snapshot is already `cancelled`, but `blob_store.leases()` still keeps the request/blob until
   shutdown/restart. The fix: the fast path of `cancel()` releases that request's lease at a terminal state. `revoke_grant`'s
   `cancel_scope` returns only the running ones, and the rest become terminal directly inside the scope, so
   `_release_terminal_leases(scope_id=...)` was added to scan the leases of already terminal jobs. Regressions:
   `test_cancelling_a_queued_bundle_releases_its_artifact_lease` and
   `test_revoking_a_grant_releases_the_leases_of_the_jobs_it_cancels` (both the lease and the bytes are released).
6. **`reconcile_blobs` ignored a quarantine record (confirmed, fixed).** Reproduction: an orphan lease injects a `remove`
   failure, then `close(wait=5)` returns True and `close_error=None`, while the manifest is actually already quarantine. The fix:
   check the records returned by `reconcile` one by one. `cleanup=quarantine` becomes an explicit hazard (`close_error`).
   An exception from `live_request_ids()` is also collected into `close_error` rather than thrown. Regressions: the startup and shutdown
   `test_a_quarantining_{startup,shutdown}_reconciliation_*`.
7. **A fatal store-error path after attach (confirmed, fixed).** Reproduction: after attach, `job_exists` throws because the store
   `mark_unavailable`. The original `submit` error was covered by a new `unavailable`. At the same time, the close thread,
   when `live_request_ids` threw `JobError`, did not close the store and did not set the `closed` event, because there was no fallback. The fix: when existence is
   unknown, **do not detach** (keep the lease for a later reconcile) and record the unverified rollback as a hazard. The original exception is thrown as it is.
   The close path falls back for reconcile and the other cleanup, and in any case executes `store.close()` and sets
   `closed`. Regressions: `test_an_unknown_store_state_keeps_the_lease_and_the_original_error` and
   `test_close_finishes_even_when_the_store_cannot_list_live_jobs`.

Second-round evidence (each command run on its own): `test_remote_npu_bundle_contract.py` **57 passed**,
`test_remote_npu_bundle_grpc.py` **8 passed**, `test_remote_npu_bundle_cleanup.py` **38 passed**,
`test_remote_npu_bundle_go_conformance.py` **18 passed** (126 in all). P0/P0b 171, the old
gRPC/conformance/evidence 87, and job/recovery/container/outbox 265 passed/1 skipped are consistent with this round.
`selfcheck_bridge` under the default fence was 18 failed/1 passed (the test was not changed), and `TMPDIR=/tmp` was 19 passed.
`generate_evaluator_proto.py --check` passed (the proto was not changed). The full safe suite was **2474 passed / 6 skipped
/ 32 failed**. The 32 items are still the existing fence environment (`ps` forbidden, AF_UNIX, and the HOME authority log). Second-round mutation checks:
putting the artifact guard back into `_validate_submission` (the replay regression turns into a failure), removing Retry's re-lease
(the retry regression turns into a failure), removing the dispatch guard (the recovery regression turns into a failure), removing the lease release of cancel/revoke
(the two lease regressions turn into failures), removing reconcile's conversion of quarantine into a hazard (the two quarantine regressions turn into
failures), changing `job_exists` back to a bare call (the fatal-store regression turns into a failure), removing the fallback of `live_request_ids`
(the close regression turns into a failure), and swapping Go back to the previous version (the two Go regressions turn into failures separately).

**P1 review fixes (the fourth round, 2026-10-29; still no real device)**

After the third round, 11 classes of gaps were reproduced independently (most of them are "the same semantics was fixed on only one path"). All of them were still written as regressions that fail
first, and then fixed:

1. **Go verified a separate copy of the evidence, detached from the signed bytes (confirmed, fixed).** Reproduction: change `complete` in the decoded
   `evidence_base64` to false, update the descriptor and the canonical JSON in sync, and re-sign with the golden key.
   The separated copy stays true. The old Go returned 0. The fix: parse the real payload inside the signature, run every semantic check on it
   (`verifyBundleEvidence`), and require it to be canonically equal to the separated copy. Regressions
   `test_the_go_verifier_reads_the_signed_evidence_payload` and `..._payload_with_a_contradictory_aggregate`.
2. **Go treated `rank:-1` / `die:-1` as null (confirmed, fixed).** `-1` was originally only an internal sentinel, but it was treated as legal input.
   Python rejects it as out-of-bounds, while Go accepted it. The fix: distinguish `null` from an integer. A negative number is always rejected. The shared vectors add
   `graph-only-rank-negative` and `graph-only-die-negative`, plus the two legal shapes `die-only-two-dies` and
   `rank-and-die-two-by-two`.
3. **`materialize` handed a path name that was not bound to an FD back to the caller (confirmed, fixed).** A real single-entry rename reproduction: the correct bytes written by the FD are in
   `graph-real/main`, but the returned Path read the external attacker's bytes. The fix: return
   `MaterializedEntry` (root + relative path + size/sha). `read_bytes` / `verify` re-read segment by segment with a dir-fd and
   `O_NOFOLLOW`, and recheck the digest. The `vendor_b` consumer rechecks with the handle and no longer uses `is_file()`.
   Regression `test_materialize_handles_cannot_be_talked_into_reading_a_swapped_path`.
   The fifth-round review found the handle was still not closed: `read_bytes` only re-resolved the saved path and did not check before returning. After replacing
   `root` with an ordinary directory and placing an ordinary attacker file at the original location, it returned the external bytes as they were (`verify` reported a separate error, and it was a
   second read). The fix: reading and checking were merged into one atomic operation. `read_bytes` returns only bytes that have been checked.
   `verify` reuses the same operation. Regression `test_materialize_handles_verify_the_bytes_they_return` covers
   both an ordinary-file replacement and a "same size, different content" variant. At the same time, the missing import of `BundleError` in `vendor_b`, which made
   a check failure throw `NameError`, was fixed. Regression `test_the_fake_vendor_b_driver_reports_a_verification_failure_as_value_error`.
4. **`entry_from_file` still had a check/read TOCTOU (confirmed, fixed).** After lstat it called `read_bytes()` by path.
   After it was replaced with an external symlink, it returned and hashed the external bytes. The fix: a dir-fd per component, and a final `O_NOFOLLOW`. `fstat` and
   the read both come from the same FD. Regressions cover a rename of the parent directory and of the final component.
5. **Ancestor conflicts looked only at an exact prefix, with no Unicode alias (confirmed, fixed).** `Graph` and `graph/child`, and a composed or decomposed
   `café`, could both pass the manifest, and then write halfway and hit EEXIST. The fix: `_alias_key` (NFC + casefold) is used for both
   whole-path duplicates and the ancestor check. The manifest and the digest still keep the original path. The regression rejects at manifest time, with zero partial output.
6. **The dispatch guard proved only that the manifest was readable (confirmed, fixed).** Keep a ready manifest, delete the first chunk or change
   one byte, then recover the accepted job. The old guard still created and started a worker (`worker_failed`, a non-empty pid). The fix:
   before `supervisor.create`, stream-read with `iter_chunks` and recheck the whole sha256/size. Regressions cover a missing chunk and a damaged
   chunk. Both assert `artifact_unavailable`, `worker_pid is None`, and no submission on the service.
7. **Retry rollback had no protection for an unknown commit (confirmed, fixed).** Let `store.retry` commit a new queued attempt and then throw.
   The old implementation still detached, and deleted the live job's lease. The fix: share
   `_drop_lease_if_uncommitted` with Submit (retry uses "whether the attempt changed" as the judgment). Roll back only when it is proved uncommitted. If unknown,
   keep the lease and record a hazard. Regression `test_a_retry_that_committed_before_failing_keeps_its_lease`.
8. **A cancelled state could still bypass lease cleanup (confirmed, fixed).** `_interrupt_row` / `fail_attempt` /
   `recovered_attempt` / a cancelled Retry could all change a row to cancelled, while the old code released only on the terminal state it
   expected. The fix: add `_release_if_terminal`, which decides the release uniformly from **the row after the commit**, and attach it to interrupt, fail,
   finish_cancellation, recover, retry, and the cancel fast path. Three regressions cover an interrupt race,
   recovery, and a cancelled Retry.
9. **Two places lost a cleanup hazard (confirmed, fixed).** (a) Startup reconcile used `attempt=None`. A failed deletion of a residual
   lease of a terminal job wrote only `close_error`, and the job stayed `quarantined=False`. It now persists the hazard according to whether the job exists.
   (b) `_release_blob_lease` caught only `BlobError`. After injecting a listdir `OSError`, Cancel was already terminal but threw bare.
   It now catches every exception and records a hazard. Two real-fault regressions.
10. **A leased ready blob still expired by TTL (confirmed, fixed).** The semantics of `ready_ttl_ms` are "how long a committed blob with no lease
    survives," but the read path did not look at the lease, while `sweep` did, so a long attempt lost
    its own artifact after the TTL. The fix: expire only when there is no lease. A comparison regression covers leased (state/iter_chunks/read_chunk still usable, and
    `sweep` skips it) and unleased (it still expires). The P0b authorization and cleanup semantics were not changed.
11. **A cross-job rollback regression (filled in).** Two control regressions of real durable jobs were added:
    `test_a_rejected_bundle_submit_leaves_another_jobs_lease_and_bytes` — A is queued and holds X, B references
    X plus an unready Y and is rejected, then A's job, lease, and bytes are unchanged and it can still finish afterward. It is a refutation control of the literal scene "releasing by request id would hit
    another job by mistake." It cannot be replaced by an old-attempt test of the same request.

Fourth-round evidence (each command run on its own): `test_remote_npu_bundle_contract.py` **58**,
`test_remote_npu_bundle_grpc.py` **8**, `test_remote_npu_bundle_cleanup.py` **42**,
`test_remote_npu_bundle_go_conformance.py` **18** (**126** in all). P0/P0b **171** (blob_channel
added the leased-TTL comparison). The old gRPC/conformance/evidence 87. job/recovery/container/outbox 265
passed/1 skipped. `selfcheck_bridge` under the default fence was 18 failed/1 passed, and `TMPDIR=/tmp` was 19 passed.
`generate_evaluator_proto.py --check` passed (the proto was not changed). The full safe suite was **2492 passed / 6 skipped /
32 failed** (the 32 items are still the existing fence environment). Mutation checks (rerun after restoring): materialize returns a Path, entry_from_file
changed back to a path read, the ancestor check changed back to an exact match, the dispatch content recheck removed, Retry changed back to an unconditional detach, the
terminal release of interrupt/recover/retry removed, reconcile changed back to attempt=None, release catching only BlobError, expiry
ignoring the lease, and Go swapped back to the previous version. The corresponding regressions turned into failures separately.

**P1 review fixes (the sixth round, 2026-10-29; still no real device)**

After e14c758, three more gaps of the same class were confirmed. They were still reproduced first, then fixed:

1. **A rollback failure was swallowed silently (confirmed, fixed).** Reproduction: after a ready blob is attached, an invalid capability makes
   `store.submit` reject, and `store.detach` throws `OSError`. Submit correctly reports `failed_precondition`,
   `job_exists=False`, but the lease is still under that request name and `close_error is None`. Because a leased blob
   does not expire, this lease with no job would stay forever. The fix: `_drop_attached_blobs` records
   an explicit hazard for every failed detach (it does not widen the rollback scope, and it does not cover the original Submit/attach exception). Regressions:
   `test_a_failing_rollback_after_an_attach_error_is_recorded` (the attach loop fails halfway) and
   `test_a_failing_rollback_after_a_store_rejection_is_recorded` (a post-attach store rejection).
   Both assert the original exception, no job, the lease still present, and `close_error` recording the rollback failure, and they assert that a later shutdown
   reconcile releases that lease and the bytes.
2. **The default `close()` fast path bypassed reconcile (confirmed, fixed).** Reproduction: an orphan lease plus a `FaultIO`
   `remove` failure. `close()` (with no wait) returns True, `closed=True`, and `close_error=None`. The lease is still there, and the
   blob is still ready. Only the background path of `close(wait=...)` reconciled. The fix: extract
   `_finish_shutdown` (a fallback reconcile → `store.close()` → set `closed`). The fast path and the background path share it.
   Regression `test_the_default_close_reconciles_an_orphan_lease` (stop the scheduler first, so it takes the fast path).
3. **Go did not check the report descriptor identity (confirmed, fixed).** Reproduction: change the report schema in both `unsigned_result` and `document`
   to the v1 evidence schema at the same time, recompute the canonical form, and re-sign. Go returns 0, while Python
   `result_signature_document` raises `result report descriptor is not the candidate report schema`.
   The fix: Go `verifyBundle` fixes the report descriptor at `tcenv.eval-report.v3` (the same rule as Python,
   without inventing an extra media-type constraint). Regression
   `test_the_go_verifier_rejects_a_consistently_resigned_report_schema` (keeping only the legal vector, and asserting the failure
   reason is the report identity rather than HMAC).

Sixth-round evidence (each command run on its own): `test_remote_npu_bundle_contract.py` **58**,
`test_remote_npu_bundle_grpc.py` **8**, `test_remote_npu_bundle_cleanup.py` **42**,
`test_remote_npu_bundle_go_conformance.py` **18** (**126** in all). P0/P0b **171**. The old
gRPC/conformance/evidence 87. job/recovery/container/outbox 265 passed/1 skipped.
`generate_evaluator_proto.py --check` passed (the proto was not changed). The full safe suite was **2496 passed / 6 skipped /
32 failed** (the 32 items are still the existing fence environment). Mutation checks: changing a detach exception back to a silent `pass` (the two rollback regressions turn into
failures), changing the fast path back to a direct `store.close()` (the default-close regression turns into a failure), and swapping Go back to the previous version (the report-identity
regression turns into a failure).

Evidence after the fixes (each command run on its own): `test_remote_npu_bundle_contract.py` **57 passed**,
`test_remote_npu_bundle_grpc.py` **8 passed**, `test_remote_npu_bundle_cleanup.py` **38 passed**,
`test_remote_npu_bundle_go_conformance.py` **18 passed** (126 in all). The P0/P0b regression
`test_remote_npu_{contract,grpc,cleanup}.py` +
`test_remote_blob_{channel,contract,grpc,go_conformance}.py` **171 passed**.
`test_remote_grpc_{adapter,tls,contract,revocation}.py` + `test_remote_{conformance,
go_conformance,evidence_contract}.py` **87 passed**. `test_remote_{job_engine,job_recovery,
job_worker_bridge,container_engine,container_supervisor,runtime}.py` +
`test_evaluation_outbox.py` **265 passed, 1 skipped**. `test_selfcheck_bridge.py` under the default fence
TMPDIR was **18 failed / 1 passed** (an AF_UNIX path too long; the test was not changed), and `TMPDIR=/tmp` was **19 passed**.
`scripts/generate_evaluator_proto.py --check` passed (the proto was not changed). The full safe suite was **2474 passed /
6 skipped / 32 failed** (the 32 items are still the existing fence environment).

Residual risks (do not claim from these): the evidence descriptor media type of v1–v3 still disagrees with the old golden (frozen,
and not fixed). The **device-id naming** of a per-device span is still self-reported by the vendor. The frontend checks only the count and the coordinates. There is no
physical-id binding on the profile side. `declared_devices` and the profile's rank/die facts check only "whether that dimension exists plus
the count." There is no per-die topology-summary binding. P2a, a real device, real rank/die aggregation, and real SDK timing are all still undone.

### P1c: a unified ArtifactBuilder and control_host artifact handoff (no real NPU; a real Mac/Metal is used)

Position: after P1 and before P2a. Use a unified ArtifactBuilder to separate local/remote build from transport/execution,
then use a small file to prove that a control_host precompiled artifact can enter NPU evaluation. This phase does not access a real NPU, and it does not require
a compiler, git, or LLM credentials to be installed on the NPU server. It does use a real Mac/Metal compile and pipeline,
to check the backend-native artifact abstraction. A fake Metal must not be used as a substitute.

**Implementation and mapping**

- Implement `ArtifactBuilder`'s probe/build/BuildOutcome and the deadline/error classification. The build process accepts only
  a registered build_profile/toolchain. The source digest, the builder/toolchain/profile, and the actual artifact
  bytes all enter BuildProvenance/BuildEvidence, and are connected to the canonical request, the outbox, the signature, and resume.
- **Metal must be the only build implementation on the real path, not a conceptual mapping or a test-only class:** implement
  `MetalSourceBuilder` in `tcenv/backends/metal/`. probe returns the real macOS/Metal runtime/device
  capabilities and versions. `tcenv/evaluate.py` must call it through `backend.artifact_builder()`. The Backend protocol
  deletes the old `compile()`, and removes `MetalBackend.compile`. No delegation or compatibility second path is kept. Except for the builder,
  production code must not call `MetalContext.compile` directly. build reuses the existing
  MSL compile and pipeline-creation path of `MTLDevice.newLibraryWithSource_options_error_`, and returns
  a backend-native pipeline handle + a manifest + BuildProvenance + BuildEvidence. The old
  candidate_sha256, the compile/pipeline report fields, the cache, execution, and the publication semantics are unchanged. It does not switch to the NPU
  contract, and it does not force a pipeline to be serialized into a file. If the existing ArtifactBundle supports only files, extend the neutral model by the backend-native payload of §4.2.1,
  rather than making Metal accommodate the file model.
- **Real Mac acceptance:** valid MSL is actually compiled and a pipeline is created. Invalid MSL is mapped to a compile failure.
  Check the real source digest, the builder/runtime/device versions, BuildEvidence, and the same
  behavior and error classification as the old path. A small correctness check may be done. Do not run a performance benchmark, do not make a published speedup, and do not run the full
  GPU suite. If a real Mac/Metal is unavailable or permission is insufficient, it must be marked blocked. A fake must not be used as a substitute.
- The TSM main path uses the control_host's TsmModuleBuilder: a small source → a small ELF/module →
  ArtifactBundle/manifest → BlobChannel → the fake NPU VendorDriver. The NPU side only checks and loads.
  It does not pull source, and it does not call a compiler.
- Also test evaluator-side build: after source is submitted through the six RPCs, the ArtifactBuilder inside the evaluator builds it and
  it enters VendorDriver. The ArtifactBundle, BuildProvenance, BuildEvidence, and error
  classification of the two timings agree.

**Simulation acceptance**

| Scene | What it must prove |
| --- | --- |
| control_host precompile | Submit only after the build succeeds. The ELF the NPU end receives is byte-identical to the local build. There is no compiler, git, or LLM dependency |
| evaluator-side build | source is built and executed inside the same attempt. The digest, provenance, and evidence have the same semantics as the precompiled path |
| A build failure | A precompile failure does not Submit. A build failure inside the attempt is mapped to a compile failure. It is not disguised as an infrastructure timeout or ok |
| A toolchain or profile mismatch | When the builder/probe return does not match the profile, reject before Submit/create/start |
| Artifact tampering | Changing the manifest, the ELF bytes, the blob digest, the builder version, or BuildProvenance at any link is rejected |
| Interruption and recovery | After a build or upload is interrupted, resume does not build again and does not mix in an old artifact. A result of an old attempt or fence is rejected |
| Cleanup | Build temporary files, blob references, and the device module are all cleaned on the job lifecycle. When it cannot be proved, quarantine |
| A single-path MetalSourceBuilder | A real `tcenv.evaluate` builds through `backend.artifact_builder()`. There is no `backend.compile(...)` in production, and no direct `MetalContext.compile` except inside the builder. On a real Mac, valid MSL compiles and creates a pipeline, invalid MSL is a compile failure, and the provenance and evidence are real. The old Metal/local compile, cache, report, and publication semantics are unchanged |

Acceptance must include the real six RPCs and BlobChannel, not only a test of the builder function. The compile log, the artifact
manifest, BuildProvenance, and the fake NPU's load record form a closed loop. A small file proves only the abstraction and the state machine.
It does not prove a real TX compiler ABI, cross-version compatibility, a real NPU load, or build performance.

**P1c implementation record (2026-10-28; no real device on the NPU side; the Metal side is a real Mac/Metal)**

*A unified ArtifactBuilder and the neutral model*

- `tcenv/remote/artifact_builder.py`: `ArtifactBuilder` (`probe` / `build`), `BuildProfile`,
  `BuildCapabilities`, `SourceBundle`, `BuildProvenance`, `BuildEvidence`, `BuildOutcome`,
  and `ArtifactBuilderRegistry`. A profile is a **registered identity** (the builder id/version, the build host,
  the profile name, the toolchain/SDK, and a bounded `compile_profile`). A request may name a profile. It cannot add one,
  and it cannot give a shell, a path, or a build command. Before the build, the registry checks the deadline. After the build, it rechecks the produced
  provenance field by field (builder/host/profile/toolchain/compile profile/source digest). A mismatch is
  a `toolchain_profile` rejection.
- The error classes are only `compile` (a candidate failure), `toolchain_profile` (an environment or identity mismatch, rejected before Submit/create/
  start), and `deadline` (over budget). An untyped builder crash is not written as a compile failure.
  A precompile whose deadline has expired does not start and does not Submit. A deadline inside the worker is an attempt failure, not a compile failure.
- `artifact_set_digest` still covers only the manifest and the bytes. BuildProvenance is an independent field. It enters
  the canonical request digest, the persistent request JSON, the outbox row (`build_provenance`), and the signed
  BuildEvidence. A change of the build environment (the toolchain or the profile changed) is not hidden by an identical digest.
- `tcenv/remote/artifact_bundle.py` adds `NativeExecutable`: a backend-native executable is expressed as "a live
  handle + a canonical descriptor + `SHA256(RFC8785(descriptor))`." It is not stuffed into the manifest.
  A bundle that carries native is local-only: `to_dict` / `to_worker_dict` explicitly reject it. A local pipeline cannot
  enter an NPU request. `BuildEvidence.native_document()` is a local record. The wire document's field set is unchanged.

*The contract and the two timings*

- `tcenv.remote.npu-build.{evaluator-api,evidence}.1`, `document_version=5`.
  `EvaluationRequest.build = 27` (`mode=prebuilt|evaluator` + BuildProvenance). ExecutionSpec
  adds `kernel_module` (bundle/KERNEL/SIMT/stream-event). TimingEvidence rises to v3
  (`tcenv.remote.npu-build.timing-evidence.3`) and carries a signed `build` document. The six RPC names,
  fields 1..26, the old v1–v4 documents, the digest algorithm, and HMAC do not change by a single byte. `scripts/generate_
  evaluator_proto.py --check` passed.
- prebuilt: the control_host's `FakeTsmModuleBuilder` (under tests/support, a fake TX toolchain, not a real
  ABI) compiles source into a small ELF module. The module exceeds the inline limit, so ArtifactBundle references
  a per-entry blob, which is uploaded in chunks through the real BlobChannel and committed. Before Submit, the engine leases by the descriptor
  and rechecks ready/descriptor/lease. The worker only rechecks the bytes and hands them to fake NPU vendor C to load. The NPU side does not pull
  source, does not compile, and does not need git or LLM credentials. The ledger records the `build` identity and `module_loads`.
- evaluator: inline source is submitted through the six RPCs. The worker builds with the registered profile inside **the same attempt**,
  and then enters the same driver. A compile failure writes `compile_error` / `build.status=compile_failed` (`complete=
  false`, `launches=0`, and no module load). A timeout writes `build.status=not_run` (it does not claim an artifact or a load).
  The two timings share the same Bundle role, the provenance/evidence shape, and the error classification.
- The closed loop: the request `build` → the request digest → the persistent row → the outbox `build_provenance` → the signed evidence
  `build` → the NPU ledger `builds` (including provenance and loads) agree field by field. On resume, a different provenance
  is `outbox_conflict`. A result of an old attempt or fence is rejected. A retry after a build or upload interruption does not build again.
- Lifecycle: the worker writes `<state_dir>/build/<attempt>` per attempt and rechecks the bytes. After success it deletes them and clears
  the empty parent directory. The engine sweeps orphan scratch at startup and shutdown. If it cannot delete, it records a close hazard (it does not falsely claim cleanup is complete).
  A terminal state releases the blob lease (the bytes are deleted). When device-module cleanup cannot be proved, quarantine.

*Real Metal (a production implementation, not a fake)*

- `tcenv/backends/metal/source_builder.py::MetalSourceBuilder` is the concrete production implementation: `probe` reads the real
  `MetalContext.info()` (device/family/MSL version/unified memory). `build` calls the existing
  `MetalBackend.assemble` + `MetalBackend.compile` (that is,
  `MTLDevice.newLibraryWithSource_options_error_` + `newComputePipelineState...`) and gets a real
  library/pipeline. `MetalBackend.compile` was still there at the time. It was deleted with the v1 retirement in `39c7e17`. The build now goes only through
  `ArtifactBuilder` calling `MetalContext.compile`. The report's `compile_s` / `pipeline_s` /
  `language_version`, `candidate_sha256`, and the execution and publication paths were not changed.
- The product is expressed with `NativeExecutable(kind=compute-pipeline)`: the descriptor fixes the kernel name, the MSL version,
  the math, the device/GPU family, the thread limits, the static tg bytes, the reflected bindings, the assembled digest, and
  the header line count. Timing enters only the BuildEvidence log/duration. It does not enter the descriptor digest. The SOURCE entry is
  the candidate's original MSL. Its sha256 equals the old `candidate_sha256` exactly.
- Real-device evidence (macOS 26.7.1 arm64, Apple M4 Max/Apple9, MSL 4.0): the valid MSL of relu small really
  compiled (compile_s=0.004032, pipeline_s=0.016921, duration_ms=21) and established a usable pipeline.
  One small correctness run was done (the output matched the reference, with no safety violation). The same source and the old
  `MetalBackend.compile` pipeline shape agree field by field. Invalid MSL is first thrown as `MetalCompileError` by the real
  `MetalContext.compile`, and the builder then classifies it as `compile`. A mismatch of the probe and build
  identities is rejected as `toolchain_profile`. No benchmark was run, and no speedup was published.
- The real implementation corrected the abstraction in return: Metal's compile input is "the contract header + the candidate source," while the identity must be the candidate's
  original bytes, so the SOURCE digest uses the candidate bytes, and the assembled digest enters only the descriptor. A live pipeline
  cannot be serialized, so the neutral model adds a backend-native handle, rather than forging the pipeline into a file or making
  Metal take the NPU contract.

*Tests and results (this machine is a fence environment)*

- `test_remote_npu_build_grpc.py` **24 passed**, `test_remote_npu_build_outbox.py`
  **3 passed**, `test_source_builder.py` **9 passed** (4 of them are `gpu`, on real Metal).
  P1c + the P0/P0b/P1 contract/grpc/cleanup/evidence + Go bundle conformance totaled
  **275 passed**. The old remote/gRPC/job/container/outbox group was **333 passed, 5 skipped**.
  The Metal non-gpu regression was **291 passed, 1 skipped** (`test_triton_baseline` failed because the fence forbids `ps`).
- The full safe suite: **2530 passed / 6 skipped / 32 failed**. None of the 32 items are in files P1c touched. They are
  existing fence limits: an AF_UNIX path too long in `selfcheck_bridge`, a `ps` PermissionError in `children` / `triton_baseline`,
  an unwritable authority selfcheck cache in `selfcheck` / `harness` / `kernel_agent`, and
  restricted process detachment in `run_detached`. A non-fence environment needs the parent session to rerun them.
- Mutation checks (temporarily changed, then restored; the corresponding tests turned into failures): removing the digest binding of provenance ↔ CandidateDigest/bundle;
  removing the field-by-field comparison of evidence provenance with the accepted request; excluding `build` from the request
  digest; changing an in-attempt compile failure into an infrastructure exit; removing both layers of the uncommitted-upload guard in `_lease_blob` / `attach`
  (deleting one layer is redundant defense; deleting both layers is what turns the test into a failure); accepting a result of an old attempt or fence;
  deleting the worker's build-scratch cleanup; deleting the shutdown scratch sweep; skipping the post-build provenance recheck;
  allowing a native bundle to be serialized; skipping `_require_build_profile`. Each of the above is caught by the corresponding regression.

**P1c gap fixes (after the same-day review)**

1. **placement semantics are separated from the local/remote rules:** `BuildEvidence` adds a neutral `placement`
   (`control_host` / `evaluator` / `received`, which does not enter the wire document). A producer row that the control host has just compiled may be `mode=prebuilt,status=ok`, checked by the local producer rule (
   `build_producer_evidence_document`). A prebuilt row received remotely must still be `status=reused`
   and must repeat the producer record. The strict rules of `npu_build_evidence_document` were not loosened. The outcomes of Metal and
   the prebuilt TSM builder are now both explicitly `placement=control_host`, and one real-Mac
   regression verifies "legal locally / rejected remotely" separately.
2. **Producer BuildEvidence is no longer discarded:** the build document of a prebuilt request adds
   a `producer` link record (status/mode/duration/log sha256+size/`evidence_sha256` of the whole evidence document.
   On the wire it is `BuildRequest.producer_evidence = 4`. Only the
   `BuildProducerEvidence` / `BuildLog` messages are added. The old fields are unchanged). It is authenticated by the request digest. The receiver's signed `build` must repeat that record as it is.
   The outbox, the persistent row, resume, and the comparison with `expected_build` all bind it. `BuildEvidence.producer_record()`
   generates the link from the real outcome. `matches_producer_record()` lets the control host check it before upload. The receiver records
   its own check time and load log separately (it no longer hard-codes `duration_ms=0` and has no log). The test asserts
   that the status, duration, log digest, and evidence digest of `BuildOutcome` stay closed through to the signed evidence.
3. **Only a Metal compiler error is a candidate failure:** `MetalSourceBuilder` now catches only
   `backend.compile_error()` (`MetalCompileError`), consistent with the old `tcenv/evaluate.py`.
   A device or infrastructure exception such as `RuntimeError(device lost)` is thrown as it is. It is no longer misclassified as `compile`,
   and there is a device-independent regression. Real invalid MSL is still first thrown as
   `MetalCompileError` by the real `MetalCompileContext.compile`, and then judged as `compile`.

Mutation checks: changing Metal back to a catch-all, allowing a remote prebuilt/ok, removing the producer from the signed evidence,
removing the comparison of the producer with the accepted request, letting the producer link's duration be unbound, letting a prebuilt
request no longer require a producer, and letting the receiver discard the producer log/duration again. The corresponding regressions turn into failures separately.

**P1c second-round review fixes (the same day, taking over a review that was interrupted)**

1. **The build-scratch sweep no longer follows a symbolic link (a security fix):** `<state_dir>/build` is created by the worker
   (`mkdir(parents=True)`), so its path name is not a capability boundary. The old implementation used `Path.is_dir()` /
   `iterdir()` (which follow links) to decide, and `shutil.rmtree` on a subdirectory: when the worker or a racer replaced
   `<state_dir>/build` with a link pointing outside state, the startup/shutdown sweep deleted **directories outside the root** one by one, and
   `close_error` was still empty. A real reproduction: after `state/build -> <a temporary directory outside the root>`, constructing the engine deleted the outside
   `user-data/`, and `close_error=None`. It is now descriptor-relative deletion: using the already checked `state_dir`
   as the base, open `build` with `O_DIRECTORY|O_NOFOLLOW`, decide the type of each item with `lstat`, open a subdirectory again with
   `O_DIRECTORY|O_NOFOLLOW` and check `dev/ino`, `unlinkat` an ordinary file, and after recursion
   `rmdir`. When the root is a symbolic link, an ordinary file, or an unreadable directory, **do not follow it and do not delete it**. Record a close hazard.
   A non-ordinary file or directory entry such as a symbolic link, a fifo, or a socket is always rejected and recorded (quarantine semantics).
   A tree deeper than 64 levels is also rejected (do not walk an attacker-supplied depth on the recursion stack). Normal cleanup behavior stays unchanged.
   Mutation check: after swapping the sweep back to the old implementation, the four new regressions — a root-link escape, a nested link deleted silently, `build` as an ordinary file silently
   ignored, and a tree deeper than 64 levels not rejected — turn into failures separately.
2. **Invalid Metal MSL keeps the real diagnosis and the elapsed time:** `BuildError("compile", ...)` previously had only
   `log=b""` and `duration_ms=0`. The failure path now records the real compiler diagnosis log (the identity line + the
   rewritten diagnosis the evaluator would display + the original diagnosis before rewriting + `compile_s` + the assembled sha256/header line count, capped at 64 KiB)
   and the real elapsed time (≥1 ms; 0 still means only "it did not run"). The `detail` text shape on the report surface (`type: message`)
   and the old evaluator's classification are both unchanged. The diagnosis log of real-device invalid MSL contains
   `kernel.metal:12:1: error: expected unqualified-id` and the original `program_source:20:1`,
   with `compile_s=0.002093` and `duration_ms=2`.
3. **The semantics of probe are recorded as they are:** `MetalSourceBuilder.probe` → `MetalContext.info()` →
   `language_version()` trial-compiles a probe library of a **fixed 2-line MSL** (one line `#include <metal_stdlib>` plus one line
   of a scalar write-back `kernel void k`) in order to choose the highest available MSL. It does not build a pipeline, does not look at the candidate
   source, does not launch a kernel, and is not an NPU compile path. The real-device regression uses a counting device proxy to capture the actual string sent to the compiler,
   asserts exactly 2 lines, the first line is `#include`, the second line is `kernel void k(`, it does not contain a candidate identifier, and asserts
   that one probe does only 1 `newLibraryWithSource`, 0 pipeline creations, and that the second probe hits the cache.
   (Writing "4 lines" at first was wrong. It was corrected to the actual probe source text.) probe needs the same Metal
   device access as build. When the device is unavailable it returns only `available=False` (rejected before Submit). It does not become a candidate compile failure.
4. **Assertions that a backend-native handle cannot be passed by mistake and cannot be digested by mistake:** two new regressions assert that two native executables with the same
   descriptor (different live handles) compare equal, have the same digest, that `document()` /
   `repr()` have no handle, that a descriptor trying to stuff in a live object cannot be constructed, that the producer link and the evidence document
   are byte-identical (for fields other than measurement), and that a local-only bundle has no transportable payload. The real-device regression
   compiles the same source twice and gets two different handles and the same native/artifact-set digest.
   **Strengthened after review:** `BuildOutcome` previously compared only `evidence.native != bundle.native`, while
   `NativeExecutable.handle` is `compare=False`, so "the same descriptor + two different `object()`
   handles" was accepted (the measured handles of the bundle and the evidence were not the same object). `BuildOutcome` now
   additionally requires the two to be **the same live handle object** (the handle still does not participate in the established rules of equality and the digest), and a
   regression was added: a mismatch is rejected, and different wrappers of the same handle are still accepted.
5. **Go conformance fills in the P1c fields:** a new independent Go checker path was added (the `npu_build` vector,
   `tests/support/golden/remote/npu_build_v5.json`). It rebuilds the v5 request digest document (`build`
   is the only field added beyond v4), rebuilds the provenance/producer record by a closed set, recomputes
   `producer.evidence_sha256 = SHA256(canonical(producer evidence document))`, and rechecks the reused/producer/artifacts/loaded/own duration/log rules of a received
   row. 92 mutations are each rejected for the **corresponding reason**
   (provenance version/toolchain/source sha/compile profile/build_host, build mode/schema,
   producer evidence_sha256/duration/log/status, evidence status/producer/provenance/
   loaded/log copy/duration 0/unknown field/SOURCE entry sha/a self-consistent rewritten manifest, a log size out of bounds,
   a duration out of bounds, a missing log, a producer number out of bounds, the artifact set, and the receipt).
   **Strengthened after review:** Go's `build evidence` previously did not check a closed field set, and compared only the declared
   `artifact_set_digest`, so "adding a `build.unexpected` field" and "changing the SOURCE entry
   sha of the evidence to 64 zeros" were accepted by Go and rejected by Python (respectively `build evidence fields are
   missing or unknown` and `build.artifacts artifact_set_digest does not bind its entries`).
   Go now checks `build` / `artifacts` / `log` / `loaded` by a closed set, rebuilds the canonical
   manifest from the evidence's own entries and recomputes the digest, and compares entry by entry with the accepted request's bundle (`build evidence entries
   differ from the accepted prebuilt bundle`). The two new regressions `evidence_unexpected_field` and
   `evidence_source_entry_sha256` first **wrongly passed** on the old Go implementation (reproduced with the
   Go checker of `0fab0e1`: both printed `ok build ...`). After the fix they are rejected for the corresponding reason. The third,
   `evidence_manifest_rewritten_consistently` (rewriting the declared digest as well), is used to prove that the per-entry comparison itself
   is doing the work (the old implementation rejected because "the declared digest != the candidate digest"; after the tightening, only the entry comparison can find it). Cross-language semantics were also
   unified: `0` means "it did not run," so Python's `build_evidence_document` now also rejects a `reused` row with
   `duration_ms=0` (a `not_run` row is still 0). It is not a one-sided tightening by Go.
   **Another review round (after `883cdfd`)** still had 5 surviving mutations: Go parsed `log.size_bytes` as an integer and set no
   bound, and `duration_ms` checked only `> 0`, so the two inputs `log.size_bytes=-1` and `duration_ms=3600001`
   made Go print `ok build ...` while Python rejected them (`is outside its integer bounds`). In the other direction,
   `evidence.build.log=null` was rejected by Go and accepted by Python. The fix: Go introduces
   `boundedBuildNumber`. A received row's `duration_ms` takes `[1, 3600000]`, `log.size_bytes` takes
   `[0, 1000000]`, the producer record's `duration_ms` takes `[0, 3600000]`, and an optional log uses the same closed set
   plus a 64-character lowercase `sha256` plus a `size_bytes` bound. Python's `reused` branch adds "it must record its own log"
   (consistent with the document and with Go). Five regressions were added: `evidence_log_size_negative`, `evidence_duration_over_limit`,
   `evidence_log_null`, `producer_duration_over_limit`, and `producer_log_size_over_limit`.
   The last two re-sign the producer link, `evidence_sha256`, the request canonical JSON/digest, and the receipt together,
   so only the bound can reject them (the old Go printed `ok build` for both, which was reproduced). The Python side also asserts that these five
   inputs are rejected (the old `contracts.py` accepted `log=null`, which was reproduced).
   **This round's review (after `0cc2a6b`)** found two more forks: (a) Go rejected a received row that directly copied the producer log identity with "the receiver's log is the producer's log identity,"
   while Python checked only that the log was non-empty, so setting
   `evidence.build.log` to `producer_evidence.log` was still accepted by Python. Python's reused
   branch now rejects under the same semantics (the producer log identity is already authenticated by the request digest. Repeating it as-is would make this row no longer
   prove that the bytes were really read back from the channel this time), and a Python regression was added. (b) Go's request check allowed both
   `mode=evaluator` and a producer link, and `verifyBuildEvidence` also did not check that the request and evidence modes match.
   Changing `request.build.mode` together with the digest document to `evaluator` and recomputing the canonical JSON, the digest, and the
   receipt was rejected by Python, while Go printed `ok build` (reproduced). Go now fails this prebuilt vector
   closed to `prebuilt`, requires the producer to exist and `producer.mode == build.mode`,
   `buildProvenanceDocument` carries the mode and forces the duality `prebuilt⇒control_host` / `evaluator⇒evaluator`,
   and `verifyBuildEvidence` checks again that the request and evidence modes agree. The `build_mode` mutation was changed to
   a consistent re-sign (the old implementation therefore failed only on the digest, and could not test the semantics). A re-signed `provenance_build_host` mutation was added.
   **The sixth review round** found ten more classes of semantic vectors that Go accepted and Python rejected (all consistently re-signed, not accidentally blocked by the digest):
   `buildProvenanceDocument` did not implement the value domain of identifiers, text, and the compile profile, and accepted
   `builder_id=7`, a 65-byte `builder_version`, `build_profile=7`, `toolchain.id=7`,
   `toolchain.version=[]`, `compile_profile=[]`, and seven kinds of a 17-field compile profile. It did not check
   `kernel_module`'s `source_media_type` (changing it to `application/octet-stream` was still ok). It required only
   "at least one SOURCE" rather than exactly one (a second SOURCE of the same bytes was still ok). `loaded` compared only the count and
   the members, and did not reject a duplicate path (two modules, loaded listing the first twice and missing the second, was still ok). Go now fills in:
   `buildIdentifier` (`[A-Za-z0-9._:-]{1,160}`), `buildText` (a UTF-8 byte limit),
   `buildCompileProfile` (≤16 fields, an ASCII key ≤64, a scalar value), hex64 of `source_sha256` / `artifact_set_digest`,
   the derived media type of `kernel_module`, exactly one SOURCE plus at least one
   `EXECUTABLE_MODULE`, and `loaded`'s path check, hex64, duplicate rejection, unknown-artifact rejection, and full executable coverage.
   The ten new mutations were all `rc=0 ok build` on the Go of `19e5a41` (reproduced). After the fix, each is rejected by the target rule.
   At the same time, 12 parameterized comparison tests were added that "the Python contract rejects the same vector," pinning the rejection surface of both ends on the same batch of inputs
   (note: the two ends are the same judgment of the same batch of inputs; the reason text is still phrased at each layer).
   There were two more closed-set forks: Go's `bundleManifest` extracted only five manifest fields and did not reject an unknown field of an entry,
   and the bundle object itself also did not check the field set, so adding
   `unexpected=not-in-the-contract` to the bundle or the first entry and re-signing consistently still made Go `ok build`, while Python reported
   `bundle fields are missing or unknown` and `bundle entry has unknown fields` respectively. Go now does a closed set on
   the bundle document (`schema_id` / `artifact_set_digest` / `entries`) and on the entry
   (the five manifest fields plus the `content` / `blob_ref` the contract allows). These two checks do not enter the canonical
   manifest digest (the digest still covers only the five fields). Both new mutations were `rc=0` before the fix (reproduced), and after the fix each is
   rejected by the target rule. In the same round, the same class of closed set was filled in for the other documents inside the request: `execution` (10 fields),
   `device_group` (5 fields plus two hex64 digests, an identifier, and a canonical unsigned decimal
   `resource_generation`), `resources` (3 fields plus `logical_devices` 1..8, and rank/die 1..64 or
   null), and `candidate_digest` (2 fields plus hex64). Seven consistently re-signed mutations were added (four classes of unknown fields plus
   a non-hex digest, a non-canonical decimal, and logical_devices out of bounds). Before the fix they were also all `rc=0` (reproduced).
   **The seventh review round** pointed out two more value-domain and semantic gaps: `resource_generation` checked only the decimal glyph and the length. It did not have
   `minimum=1` and the uint64 upper bound, so both `0` and `18446744073709551616` were accepted (Python reports
   `is outside its unsigned 64-bit bounds`, and the boundary value `18446744073709551615` is accepted by both ends).
   `required_timing_sources` was not checked at all. An empty array and `["HOST_WALL"]` were both accepted. The fix: Go uses
   `strconv.ParseUint` to implement 1..2^64-1 (no longer relying only on a 20-digit length), and implements the same array, non-empty, element-is-a-non-empty-string and ≤32 bytes, only `DEVICE_EVENT` allowed, and "sort and deduplicate"
   canonicalization for the timing source as Python (only the canonicalized array enters the request digest document). Four negative consistently re-signed mutations were added (generation 0 /
   2^64, empty sources, and `HOST_WALL`) and 2 positive cases (the uint64 upper bound is accepted by both ends, and a repeated source is
   canonicalized by both ends to `["DEVICE_EVENT"]` with canonical JSON consistent with the frozen value).
   **The eighth review round** filled in the remaining five classes on the Go side (all reproduced first, then fixed; the old Go was `rc=0` item by item, and the five
   vectors you measured, `kind=unknown` /
   `seed=03` / an entry `content=blob` with no `blob_ref` / an extra field at the top of the evidence / `topology=[]`, are all among them): (1) the value domain of the public request fields (`kind` / `mode` / `cache_policy` enums,
   a canonical decimal `seed`, integer `reps` and the two timeouts, the four booleans, `cases` ≤128 with elements ≤256 bytes,
   the text limits of `task` / `dtype` / `size`, identifiers of `run_id` / `session_id` / `target_id`,
   and hex64 `task_fingerprint`); (2) the `content` closed set of an entry (inline/blob), inline must not carry
   `blob_ref`, a blob must have `blob_ref`, the descriptor closed set and `content_id = blob-sha256-v1:<sha>`,
   `sha256` / `size` / `media_type` bound to the manifest, `chunk_size` 1..4 MiB, and a small file must not take the blob path;
   (3) case-alias dedup (`strings.ToLower`) and parent/child path conflicts; (4) the field closed set of complete timing evidence
   (missing and unknown are reported separately), `measurement_kind` / booleans / digests, the `topology` closed set and
   uniqueness and count agreement of `logical_devices` / `declared_devices`, the `spans` closed set and coordinate/time types,
   the `timing` closed set and types, and the `buffer` closed set and types. 22 negative mutations were added (10 public fields + 7 entry/
   alias/path + 5 evidence structures) and the corresponding Python comparisons. The old Go was `rc=0` on 21 of them (the ASCII case alias of `Kernel.tx`
   was already rejected by the old code with `strings.ToLower`. That one is a regression guard, not a new gap).
   What is still **not** filled in is an independent Go vector and a policy judgment for the three evidence forms evaluator / `compile_failed` / `not_run`
   (Go still covers only prebuilt+reused), and the alias key of NFC composition and a full casefold
   (the independent checker has no Unicode table, so it can do only a Unicode-aware simple lowercase approximation). Those two items are still Python-only.
   **The ninth review round (after `28d0c62`)** found 11 more semantic forks that Go accepted and Python rejected, and 1 in the other direction
   (a legal input wrongly rejected by Go). All were reproduced first, then fixed: the top of the evidence was not bound to the accepted request (`candidate_digest`,
   `artifact_set_digest`, and `device_group.device_group_id` could all be changed without rejection). Timing evidence checked only
   the structure and not the semantics (`timing.source=HOST_WALL`, `launches=1000001`, `diagnostics={bad:[]}`,
   `complete=false` while keeping synchronized/launches, `complete=true` with `spans=[]`,
   and `device_elapsed_ns` disagreeing with the span). The request resources lacked `_coverable_shape` (8×64×64 needs 32768
   spans). The bundle lacked the `MAX_BUNDLE_INLINE_BYTES` aggregate check (4×250000 inline items are legal individually but the total is over the limit).
   The reverse one is that the clock domain was limited to 64 bytes while the contract is 96 (65 bytes were wrongly rejected). The fix: Go binds the evidence to
   the accepted request's candidate, artifact, device group, topology, and resources item by item, fills in
   the `DEVICE_EVENT` enum, launches/buffer counts of 1..1000000, safe integers, a scalar closed set for diagnostics,
   the synchronization/coverage/clock/aggregate/buffer rules of complete and incomplete, adds `_coverable_shape`
   and the inline total limit, and changes the clock-domain limit to 96. 11 negative mutations, 1 positive 65-byte case,
   and the corresponding Python comparisons were added. The 11 negatives were all `rc=0` on `28d0c62`, and the 65-byte positive was `rc=1` on the old Go.
   After the fix, all of them are judged by the target rule.
   The same round also filled the artifact-entry value domain into Go: `bundleManifest` now checks the role closed set
   (6 public roles), the media-type regular expression (`[A-Za-z0-9!#$&^_.+*/;= -]{1,160}`), that sha256 must be
   64 lowercase hex characters, that size is in `[0, 16000000]`, that the entry count is ≤64, that the declared total bytes are ≤16 MB, and the path limits of 240 bytes /
   16 segments / control characters / leading or trailing whitespace of a segment. Seven consistently re-signed mutations were added (an unknown role, an empty media type,
   a non-hex sha, a negative size, a 17-segment path, 65 entries, and 18 MB total bytes). All were `rc=0` on `19e5a41`
   (the role one was reproduced after changing it to "keep one SOURCE and one module, and make only the extra entry's role illegal"). After the fix, each is
   rejected by the target rule. The P1c group therefore became build grpc 28 / outbox 3 / contract 11 / go conformance 163 /
   `test_source_builder.py` 15.
6. **A document-layer defect and a contract regression:** the media-type error message of `_npu_execution_document` indexed an old table.
   A wrong `source_media_type` with `task_family=kernel_module` threw `KeyError` rather than `ContractError`.
   It was fixed, and a regression was added. Other contract-layer regressions were added: a prebuilt build request must have a producer link,
   the provenance's artifact_set_digest must bind the submitted bundle (request-level consistency), and the producer
   record is a closed set. The v4 bundle dialect rejects a `build` field and the `kernel_module` family. The build
   block of v5 evidence is not accepted under the v4 dialect. The six RPC names and the field numbers `build = 27` / `producer_evidence = 4` are frozen.
7. **Worker-side profile resolution of the fake toolchain:** `builder_for_provenance` previously rebuilt the profile from the request's
   `compile_profile`, so `capabilities.matches()` inside the worker never failed. It now resolves by
   **the registered profile name** from the registry. A request that names another compile profile is rejected inside the worker as
   `toolchain_profile` (it is not silently followed). An unknown profile name is rejected by name.

This round's tests: the P1c group (build grpc 28 / outbox 3 / contract 11 / go conformance 163 /
`test_source_builder.py` 15, of which 7 are `gpu`) totaled **220 passed**. P0/P0b/P1
contract/grpc/cleanup/bundle + Go bundle conformance **214 passed**. The old remote/gRPC/
blob/conformance group **170 passed**. The job/container/outbox group **265 passed, 1 skipped**.
The Metal non-`gpu` group **449 passed, 2 skipped** (`test_triton_baseline` failed under the fence's `ps` limit).
`test_selfcheck_bridge.py` under the fence `TMPDIR` was 18 failed, and under `TMPDIR=/tmp` was 19 passed.
`scripts/generate_evaluator_proto.py --check` passed (the proto was not changed this round).

Residual risks: the parts of the Go checker that are still not equivalent to the production contract — the policy judgment of the three evidence forms of an in-evaluator build, `compile_failed`, and
`not_run` is still checked only on the Python side (Go covers only the prebuilt+reused
vector). The alias key uses only a Unicode-aware simple lowercase approximation (NFC composition and a full casefold need a Unicode table,
which the independent checker does not have). And the entry rules that depend on the actual candidate bytes (this vector does not carry bytes). The value domain of the public request fields,
the field closed set and value domain of the other documents inside the request (execution/device_group/resources/candidate_digest) and of the bundle/entry,
the entry transport and the blob-descriptor binding, parent/child path conflicts, the binding of evidence to the accepted request's
candidate/artifact/device group/topology, the value domain of timing/topology/spans/buffer, and
the complete/publication/aggregate/buffer rules are already checked independently by Go. These are known gaps. They are not a verified equivalence. The real-device evidence is still only one valid compile, one invalid compile, and two identity regressions. There is no benchmark.
The 2-line probe of `language_version` is Metal's own version probe (recorded as it is; device-permission isolation was not done).
Metal still does not enter the NPU contract, and it does not participate in a remote build. The P2a simulator, a real TX compiler/ABI/ELF, a real NPU
load and container device mapping, build performance and the cache, and cross-version toolchain compatibility are all undone.

Every result is `simulated=true` and `publication_allowed=false`. They do not enter confirmed/catalog/brief.
**Not done / not proved:** the P2a TSM simulator, a real TX compiler/ABI/ELF, a real NPU driver/firmware/load,
a real container device mapping, build performance and the build cache, cross-version toolchain compatibility, and real Metal performance and a profiler.
Metal still takes only the local execution path. It does not participate in the NPU contract.

### P2a: TSM simulation acceptance (no real device)

Position: after P1 and before P2. There is no Qingwei device in the near term, so first assume the device exists, and use a TSM simulator to simulate
the runtime/SMI/profiler and the device-resource state, and to verify GetCapabilities → Submit → Watch/GetJob →
Cancel/Retry, attempt/fence, timeout/cancel/recovery, and the evidence loop. P2a covers only communication, the state machine, and cleanup logic.
It does not verify real NPU computation, the driver ABI, container device mapping, or hardware performance. It is the prerequisite simulation of P2. **It does not replace** a real
P2. After it passes, no capability may be written as "TSM is supported" or "publishable."

The fakes of P0/P1 give a report directly inside the worker. The P2a sim sits under `VendorDriver`, which is the vendor SDK
boundary. P2a implements a real TSM adapter (`prepare` / `execute` / `close`, resource registration, error mapping, and
evidence mapping). It replaces only the SDK calls and the device state with the sim. Above it, the `VendorDriver` skeleton,
`DeviceController`, the gRPC six RPCs, `JobEngine` / `JobStore`, `AttemptSupervisor`, the worker process, and
the signature/outbox/resume are all real code. P2 replaces the sim binding with a real SDK binding and verifies again. If the real SDK
forces a change of the upper semantics, that is handled as a design change. It is not rewritten silently. The sim is not a fake function that returns fixed JSON: it maintains
handles, a device timeline, a resource ledger, and a fault state machine. An unknown or out-of-range call is always a typed failure.

**Implementation boundary**

- `tests/support/tsm_sim/` (planned, and it does not exist now): `runtime/` (module/function/launch/
  stream/event/IPC), `smi/` (probe/health/topology/reset/discovery), `profiler/` (Host and
  Device spans, correlation, a dual buffer, flush), `ledger/` (the attempt resource ledger), `faults/`,
  `clock.py` (a virtual clock), `known_good/` (the module
  bytes + manifest + digest + BuildProvenance produced by the control_host ArtifactBuilder), and `facade.py`
  (the typed protocol exposed to the driver). Also `host/` (shared runtime/device-group state, the lease, and reset)
  and `customers/` (two independent Docker software environments A and B, with images, file views, and entries). The two customer entries and the
  host entry must map to the same host device state. They must not be virtualized into three independent NPUs inside the sim.
- The injection point can only be the test composition root: reuse the test-only entry skeleton of P0/P1 and
  `tests/support/npu_sim/`, `tests/support/remote_pki.py`, and `tests/support/remotegrpc/`. The production
  composition root must not import `tests.support.tsm_sim`. That is asserted by an import/structure check, not by convention.
- Production error classification must not be modified, checks must not be loosened, and a test-only branch must not be added in order to accommodate the sim. The error-mapping test uses the production classification as
  the standard. The sim produces only vendor error codes and the original diagnosis (redacted, bounded).
- The sim does not add a vendor-specific RPC, does not add an arbitrary vendor key-value, and does not accept a path, a command, a BDF, or a rank.
- Test files are placed by the existing layers in `tests/shared/test_tsm_sim_*.py`: the driver is not a backend, and it is the same class as
  `tests/shared/test_remote_*.py`. The sim itself stays in `tests/support/`.

**State-machine coverage**

1. module: `txModuleLoad` → `txModuleGetFunction` → `txModuleUnload`. A repeated load, a launch after unload, and an invalid handle must be rejected.
2. launch: enqueue returns immediately, and the device timeline advances independently. Completion can be observed only through `txStreamSynchronize`,
   `txEventSynchronize`, or `txEventQuery`. `txDeviceSynchronize` is still marked as a future implementation in the materials.
   The sim does not provide this shortcut.
3. stream/event: the complete state transitions of create/destroy/sync/query and of event record/elapsed/query.
   Reuse across attempts must be rejected by the attempt/fence binding.
4. IPC: `txIpcGetMemHandle` / `txIpcOpenMemHandle` / `txIpcCloseMemHandle` are counted in the ledger. An open that is not
   closed is a leak.
5. Resources: a module/function/stream/event/IPC handle/device memory/profiler buffer all carry
   `attempt_id`, `lease_fence`, `generation`, and the create/destroy time. `close` releases only this attempt's.
6. probe: report the driver/firmware/runtime/SDK/profiler/OS versions, the device/die/rank shape, and the
   topology digest, for `capabilities` to judge availability.
7. The worker is already dead, and the device is still running: the sim keeps the device-side state. `DeviceController.reconcile` must check by
   attempt/fence and produce `CleanupProof`. If it cannot be proved, quarantine. It cannot report that automatic cleanup succeeded.
8. The customer environment and the host: A and B each have a Docker with an independent image, runtime configuration, and file view, but the host device group,
   the driver/firmware, and the lease are shared. Both the host entry and the Docker entry can see the same device timeline. Deleting A's container
   ends only A's worker. The host resources and B's running state are not deleted by mistake. B cannot start another formal timing
   while A holds an exclusive lease. A reset takes effect on every in-flight attempt of the A, B, and host entries. It cannot be disguised as
   a single-container reset.

**Fault injection**

Every injection must first prove the fault really happened, and then assert the result: the fault provides `assert_fired()`. If the injection did not fire, the
test fails. Writing only the error string into the expectation is not allowed.

| Injection | Where | The trigger evidence asserted first | Expected |
| --- | --- | --- | --- |
| An AP/SDK hang | Inside `prepare`, during load or before launch | The call record has entered and has no returned | The JobEngine deadline expires. An infrastructure timeout. It does not rerun automatically |
| A hang after launch | Launch has returned, and the event never signals | The state contains `launch_started` and `device_running` | A device-side timeout. Host elapsed does not enter device elapsed |
| A worker SIGKILL | execute (one more case each for prepare and close) | execute: `launch_started` already exists before the kill, and `device_running` and live resources can still be read after the kill and before reconcile | reconcile succeeds, or quarantine. One of the two, and with evidence |
| C2C down | The peer link goes up→down during execution | The link state really is down, and execution has started | An infrastructure error. It is not mapped to a candidate crash, timeout, or ok |
| A discovery failure | probe / capability computation | The discovery call was executed and failed | capabilities are unavailable. Submit is rejected before create/start |
| A version or profile mismatch | The probe return value versus the profile | The item-by-item comparison fails (driver/firmware/runtime/profiler) | capabilities are unavailable. Submit is rejected before create/start. It is not recorded as a candidate error |
| A topology generation change | generation++ in the middle of an attempt | The old and the new generation are observable at the same time | A submission or a result of the old capability/fence is rejected. If it affects measurement, a new epoch |
| An IPC/stream/module leak | close swallows close/destroy/unload | After close, the ledger's live count is still > 0 | `CleanupProof` is incomplete → quarantine |
| A missing required span | The profiler has recorded device completion and the correlation | `device_completed` and the correlation exist, but the required-span query is empty | The evidence is incomplete. Diagnosis only. Do not publish |
| A buffer that is actually dropped or overwritten | A Buffer-HW half or a Buffer-CPU ring | The drop/overwrite count is > 0, or the record sequence has a gap | The evidence is incomplete. Diagnosis only. Do not publish |
| A flush record that was not fully delivered | flush has been triggered, and records are being delivered | The flush call was recorded, but the delivered records are fewer than the written records | The evidence is incomplete. Diagnosis only. Do not publish |
| A health-probe failure | The known-good module fails on a healthy device | The probe was really executed | The device group quarantines, and new jobs are paused |
| The full-device effect of reset | A reset while running | Both the occupancy check and generation++ are recorded | Reset is rejected while something is occupied. After reset, in-flight results are void. There is no single-card or single-job semantics |
| Customer A's container disappears while B is still running | A has unfinished host resources, and B has an independent attempt | A's container has been deleted, A's host resources are still live, and B's device timeline has not changed | Reconcile only A's resources. Do not delete B by mistake, and do not claim the whole group was cleaned |
| Two customers contend for the same host device group | A holds an exclusive timing lease, and B submits from its own Docker | B really uses a different customer environment, but the host group is the same | B queues or executes under a fair policy. It cannot obtain the same timing lease in parallel |

The execute case of a worker SIGKILL must first prove the device is still executing: `launch_started` already exists before the kill, and `device_running`
and unreleased resources are still read after the kill and before reconcile. prepare and close each have one more case. They require only that the pid is gone
and that the ledger still has live resources. SIGKILL uses two variants to cover the two conclusions: when resources can still be attributed by attempt/fence,
reconcile must succeed, `CleanupProof` is complete, and the ledger is cleared. When attribution or the proof is broken, the only option is quarantine.
That way it does not always quarantine and pass empty, and deleting reconcile also necessarily makes the success variant fail.

**Timing and publication**

- `host_api_elapsed` and `device_elapsed` are separate fields. Host is only a diagnosis. It cannot be written as device elapsed time.
- The sim's "complete evidence" = synchronization complete + an event or a profiler span + the rank/die span required by the declared topology +
  flush complete + a known clock domain. A missing rank/die (only when the profile declares it is required), a missing span, a dropped buffer, an incomplete flush,
  or an unknown clock domain, any one of them, can only be a diagnosis. It must not be published.
- Every P2a result is fixed at `simulated=true` and `publication_allowed=false`: it does not enter confirmed/catalog/
  brief, it does not produce a performance number, and it does not bind the confirmation gate.

**Security negative cases**

- An agent request cannot carry `tsm-shell`, MPI, `fabric_manager`, root discovery, an arbitrary path, a raw
  BDF/rank, or an arbitrary vendor parameter. Three layers of assertions: the schema rejects, policy rejects before create/start, and this class of call in the sim
  ledger is zero.
- The simulator must not be used to allow privileged, host credentials, or host HOME. The test composition root does not relax
  the container policy. The sim rejects a privilege-escalation switch from the environment. Customer B also cannot see customer A's private files, attempt
  directory, or credentials by default. Only a host shared path or IPC that the profile explicitly allows can be accessed. "Devices in the same group may be shared" must not be
  read as "customer files may be read by each other."
- The sim interface accepts only typed values: an out-of-range path, a root operation, and an unknown API are always typed failures. They must not succeed silently.

**Falsifiability**

| Mutation | The test that must fail |
| --- | --- |
| Delete `reconcile` | Resource reconciliation after the worker is killed |
| `close` skips cleanup | Leak detection and `CleanupProof` |
| Use Host elapsed as device elapsed | Host/Device separation |
| Accept a submission of an old fence, or a result of an old fence | The fence and recovery |
| Reuse a module or a stream across attempts | Resource attribution |
| Do reset with single-card or single-job semantics | The full-device effect of reset |
| Publish even though the evidence is missing a span | The publication gate |

**What the simulation cannot prove**

- A real TX SDK/driver/firmware ABI, the real error-code values, and the AP's internal scheduling;
- whether the container `/dev/accel_drv_mgr`, `/dev/accel/dev-*`, host-hal, `--network=host`, and the `/tmp`,
  `/sys`, and `/lib/modules` mounts really work. The real file/IPC sharing mechanism of per-customer Docker, cross-customer
  isolation, and the host's final execution path also cannot be proved by the sim;
- physical-machine root discovery, fabric_manager, a real C2C link, and MPI binding;
- the real full-device effect of `tsm_smi --reset`, driver unload/reload, and collateral damage to other jobs on the same site;
- whether real device memory and handles were really released (the sim proves only that the ledger and the call sequence are consistent with themselves);
- a real clock domain, event precision, and raPTI's intercept queue, dual buffer, flush, and buffer-drop behavior;
- the compiler/ABI/correctness of source→TX ELF, and hardware performance and profiler overhead.

A real P2 must therefore re-verify all of the above. A P2a pass says only that the abstraction, the state machine, the cleanup, and the evidence judgment are consistent with themselves.

**The test list and acceptance**

| Group | Content | Source | The key assertion |
| --- | --- | --- | --- |
| G1 injection contract | The sim is injected only at the test root. An unknown API is a typed failure. There is no new RPC or field | Added by P2a (reusing the P0/P1 contract versioning) | The production-root import check is empty. The proto has no new RPC |
| G2 module/launch/stream/event | The basic closed loop of a handle's lifetime | Added by P2a | The check order, and rejection of an invalid handle |
| G3 Host returns first | Asynchronous completion semantics | Added by P2a (P1 already lists Host launch separately) | Host completion is not execution completion |
| G4 resource attribution | The ledger of module/stream/IPC/profiler buffer | Added by P2a | close releases only this attempt. A leak can be detected |
| G5 reconcile | SIGKILL in three stages. The execute path first proves `launch_started` and `device_running` after the kill | Added by P2a (reusing supervisor kill/absence) | Provable: `CleanupProof` is complete and the ledger is cleared. Not provable: quarantine, and no claim of automatic cleanup |
| G6 topology/version | probe, generation, and epoch | P1 already has the topology digest | A mismatch means unavailable. A generation change rejects the old fence |
| G7 Cancel/Retry/fence | Cancel and recovery of interrupted | P0/P1 already cover the JobEngine semantics | P2a adds only that device resources are released with cancel/retry |
| G8 timing and evidence | event/profiler/rank-die. The three injections of a missing span, a dropped buffer, and an incomplete flush are judged separately | P1 already has the completeness judgment | A missing item is diagnosis only. `simulated=true` |
| G9 security negative cases | tsm-shell/MPI/fabric/root/path/BDF/rank/vendor parameters | P0/P1 already have shell/path/feature negative cases | Rejected at three layers, and zero such calls in the ledger |
| G10 conformance and regression | Python/Go conformance, and Metal/local | Established by P1 | The old contract and the old verification are unchanged |
| G11 customer Docker/host sharing | A/B have independent software environments and the same host device group. Both the host and the Docker entries | Added by P2a | The same device timeline. Exclusive leases are mutually exclusive. Deleting A's container does not delete B by mistake. A reset affects every customer |

The parts of G7 and G9 that overlap P0/P1 are reused directly. They are not built again. P2a adds only the device-side resources, asynchronous completion, and the evidence part.

Acceptance conditions:

1. G1–G11 pass offline. They do not need an SDK, a GPU/NPU, or a real provider. They may be run with `-m 'not gpu and not llm'`.
   A virtual clock, no long sleep polling, and a deterministic result.
2. Every fault injection first proves the trigger and then asserts the result. The mutation table can reproduce a failure item by item.
3. After P2a runs, confirmed/catalog/brief match the baseline. No performance number was added.
4. The G10 regression and conformance: the following three commands pass, and the old contract and the old verification were not changed:

   ```bash
   uv run pytest -q -n 0 tests/shared/test_remote_conformance.py tests/shared/test_remote_go_conformance.py tests/shared/test_remote_grpc_tls.py
   uv run pytest -q -m 'not gpu and not llm and not slow'
   uv run pytest -q -n 0 tests/shared/test_structure.py
   ```
5. The sim call trace, the state transitions, the ledger, and the fault counts stay in the pytest tmp. No new review or report document is created.

### P2: a Qingwei single-node communication pilot (a real device needs a separate authorization)

The simulation result of P2a is not evidence of this phase: every item below must still be re-verified on a real device and a real driver/firmware/runtime.

Start with a known-good executable module provided by the vendor. Do not first assume the Triton source toolchain is already working:

- provision checks the driver/firmware/runtime, the device mapping, the topology, and the task pack;
- build the known-good module on the control_host with the registered TsmModuleBuilder, record the toolchain/SDK, the source
  digest, and BuildProvenance, and upload it through BlobChannel. The NPU end only rechecks the artifact and the build evidence. It does not compile again;
- run the known-good flow separately at the host entry and at each customer's Docker entry, and confirm they point at the same host device group.
  When two customer environments contend for an exclusive timing lease, they cannot run in parallel. Deleting one customer's container cannot clear another customer's resources by mistake;
- GetCapabilities → Submit → Watch/GetJob. Cancel and Retry cover an explicit cancel and a new capability/fence recovery of an interrupted
  attempt, respectively;
- load/launch/sync, timeout/cancel cleanup, rejection of an old fence, and a known-good health probe after an anomaly;
- after the worker is killed, DeviceController outside the worker finishes the device-side reconcile by attempt/fence. If it cannot
  prove that the module/stream/IPC/profiler was released, the only options are quarantine plus human recovery. It does not count as an automatic-cleanup pass;
- verify that the agent cannot trigger tsm-shell, MPI, fabric_manager, root discovery, or an arbitrary path.

This phase proves only communication and the lifecycle. It does not publish performance. After that, fill in the compiler/ABI/reference
implementation contract of source→module. The communication pilot must not be passed off as a kernel task that has already been adapted.

### P3: Qingwei timing and multiple dies/cards

Device event first. raPTI/profiler is not released as a whole by the HLD/LLD. Gates are set item by item by the capabilities in `tx82_profiler_hld` §3: HLD Phase 1 Host/Device time (the LLD's Phase 1 queue layer is partly done, and the raPTI log samples show
Host/API and device timing), HLD Phase 2 Intercept Queue, HLD Phase 3 dual buffer, and HLD Phase 4
memory lifetime. An item is turned on only when that capability is available on the target version, and `TimingEvidence` can check the correlation, the per-die/launch
summary, flush, and buffer drops. A vendor log sample or an HLD/LLD description is not this project's acceptance. An unchecked item
stays blocked. P3 may still be accepted independently using only the device event. After that, expand to multiple dies/cards, keep the required
device/rank/die evidence by the declared topology, and verify lease mutual exclusion, a C2C fault, cancel/recovery, and the reset scope.

### P4: a second real vendor and a multi-machine extension

The second vendor must be chosen to have a shape different from Qingwei (for example a graph-only, asynchronous service-style, or no-rank/no-die vendor), and must run the same conformance
matrix in full. The abstraction holds only if it can also reuse the control plane and the artifact/error/timing semantics, and no vendor-specific RPC leaks to the agent.
Multi-machine rank/MPI/fabric is connected last. It still keeps in-site encapsulation and a single-active lease. HA is not claimed.

## 9. The cross-vendor acceptance matrix

Every vendor must provide evidence item by item. "Another vendor already passed" is not an exemption. The simulation result of P2a (§8) cannot fill any
row: `simulated=true` says only that the abstraction, the state machine, and the cleanup logic are consistent with themselves.

| Dimension | What it must prove |
| --- | --- |
| Capability | The vendor, the device group, the version, and the topology are real. An unsupported capability is rejected before create/start |
| Artifact | Every role, size, digest, path, bundle root, and the receipt form a closed loop. A large artifact has no implicit local path |
| Execution | It takes only typed load/launch/sync. The agent has no shell, MPI, raw address, or arbitrary vendor parameter |
| Faults | timeout, cancel, a driver anomaly, and C2C or the vendor's corresponding fault are classified correctly. They are not disguised as a candidate ok |
| Cleanup | The module, graph, stream, IPC, profiler, temporary files, and the worker all have cleanup proof. A failure is quarantine |
| Recovery | It does not rerun automatically. A result of an old attempt or fence is rejected. Retry uses a new capability and fence |
| Timing | The device-side source, synchronization/flush/completeness, the calibration, and the evidence required by the declared topology are complete. A Host EXIT does not impersonate device time |
| Security | The minimum device mapping, no agent credentials, no root SSH, redacted logs, data retention, and third-party authorization |
| Compatibility | Python/Go conformance and the existing Metal/local/gRPC regression pass. There is no vendor-specific external API |
| Publication | simulated cannot be published. A real measured result still needs a signature, a site/epoch, and the confirmation gate. Caches and epochs are not mixed across vendors |

## 10. Questions that must be answered before connecting Qingwei

1. What are the formal compiler, the ABI, the grid/block/cluster contract, the correctness reference implementation,
   and the tolerance from Triton or other source to a TX ELF/bin? How are the control_host's BuildProfile, the toolchain/SDK version, the source digest, and
   BuildProvenance registered and passed into the result evidence? Without these contracts, only a known-good module communication pilot can be done first.
2. How is a stable hardware identity such as serial/UUID obtained? How is the mapping of user/mesh/soft/slot rechecked after a restart, a card swap, or a container rebuild?
3. What is the actual deployment boundary of the frontend, the worker, DeviceController, and host-hal? Which files and IPC does each customer's Docker share with the host,
   and which host component finally executes? Are `/dev/accel_drv_mgr` and dev-* each necessary?
   Of host network, `/tmp`, `/sys`, and `/lib/modules`, which need only to be read-only, and which are really not needed?
4. Can physical-machine root discovery be finished once by the device side's provision? How is a fabric change notified to the frontend?
   Can passwordless root SSH be eliminated completely by a least-privilege managed substitute?
5. What are the real scope of reset, the handling of an occupied device, and the content of the known-good probe? How does a full-card reset prevent
   collateral damage to other jobs on the same site?
6. What are the version, the overhead, the clock domain, and the flush/buffer-drop semantics of the device event and raPTI? How does a multi-rank measurement define
   a complete measurement and the aggregation?
7. What are the formal package format, the signature/compatibility check, the size, and the external blob requirement of graph/model/BPM?

Before these answers are in place, a TSM adaptation must not be written as "supported," and a performance or publication conclusion must not be produced.

## 11. Non-goals

- This plan does not implement any vendor SDK, install firmware or a driver, access a real NPU, or rewrite a kernel compiler.
- It does not unify the kernel ABI, the graph format, or the tolerance of different vendors. Those still belong to the Backend and the task contract.
- It does not introduce global multi-tenant scheduling, cross-frontend HA, automatic failover, or a unified performance ranking across vendors.
- It does not treat tsm-shell, passwordless root, MPI discovery, or device passthrough as a capability an agent can request.
- It does not use a result of a fake vendor, a known-good module, or Host wall time to claim real NPU performance or a publication permission.
- It does not force a graph-level device into the existing `Task` / `Backend` protocol: this repository's kernel-level promise covers only "a single named kernel + a launch geometry + named buffer tensors in and out + a per-element tolerance." A device that can run only a graph or an IR, and that has no kernel launch model, needs a sibling abstraction such as `GraphTask`. The search level also has to change from kernel to graph/operator. That belongs to another plan. If the safety semantics have no guard-band equivalent on the new device, they also have to be defined separately. They cannot be reused by default.
