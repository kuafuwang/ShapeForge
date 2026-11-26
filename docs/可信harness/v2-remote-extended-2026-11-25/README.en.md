[English](README.en.md) | [简体中文](README.md)

# v2 remote extended delivery shapes: real VM→Mac acceptance (2026-11-25)

## Scope and conclusion

This round completed three v2 remote delivery shapes that had not been verified before:

| Shape | Task / Track | candidate SHA-256 | Real result |
| --- | --- | --- | --- |
| MSL bundle | `affine_ramp/fp16/small`, `msl-bundle/1` | `8d265982fe191b9fc6b498571df9b2869d6f89cda83198edfbe1e1be5f1f249d` | `ok`, 1 case, correctness/safety passed |
| native Host Program | `varlen_kda/fp16/mixed`, `msl-bundle/1` + `host/tiling.c` | `5e018ca1d22285c176366a5283313b1a1b64d6dba2bffd4835326c3fc777b521` | `ok`, 9 L1 cases; native C99 planner, 4 stages |
| TileLang | `relu/fp16/small`, `tilelang-pipeline/3` | `c702520f48c0cc5a99ede4e13e0f442c52aa39b059abaae0d48ea72f7494c872` | `ok`, 6 cases (including IEEE); TileLang 0.1.15, builder version 3 |

Each request was submitted over mTLS from a real Ubuntu VM client to the Mac Metal worker, then replayed for the same request. Each request's fresh result matches its own replay item by item (`replay_identity_match=true`). Each of the three shapes has its own attempt, receipt, and lease fence (see the list under "Protocol and identity" below). The evaluator epoch is the same. Replay did not create a new attempt.

**Boundary: this is a quick/formal correctness and durable replay acceptance. It is not a performance confirmation or a speedup publication.** `cache_policy=disabled`, `measurement_kind=measured`, `publication_allowed=false`. Fresh confirmation/activation of a versioned remote envelope is not implemented yet. It is explicitly rejected by `UnsupportedContractCapability` before freeze/expected/build, and it cannot be downgraded to an unversioned candidate SHA.

## Protocol and identity

The six RPCs, Protobuf field numbers, HMAC, BlobChannel, and the task-pack schema were not changed. Local encoding, the manifest, and candidate identity for ordinary MSL source and for historical unversioned envelopes stay as they were.

The extended envelope adds an optional `taic-track-version`:

- A versioned manifest uses `tcenv.candidate.artifact-manifest.2` and binds `track_id/track_version`;
- remote extended requires a version at `ExternalEvaluationRequest` admission. An envelope without a version returns `INVALID_ARGUMENT` and creates no durable job/attempt;
- the worker, projection, lifecycle, and build keep the version throughout. The final equality is:

```text
request.candidate_sha256
== report.build.candidate_sha256
== report.build.provenance.source_sha256
```

- TileLang `/3` drops the outer version only while checking the internal `/2` DSL source-contract. The actual source-only build, the native descriptor, and the independent artifact audit still use the outer versioned candidate identity.

The final real staging identity:

- task-pack digest: `051d0d65a03797ae7305a48382fdc2e16a48d19f57d40ae884fd6bcab1da7b1e`
- worker build: `v2-extended-envelope-staging-r2`
- evaluator epoch: `ee5392d534b391139420b129ce206b30eb1221269daa4d7df5daf09947aab690`
- attempts: `attempt-1-b1b1b7b0ff82446c`, `attempt-2-6fc4133130bb4ccf`, `attempt-3-c6ff8b4868b14d3a`
- receipts: `ca3cd6a0d021121e223ac14f7adc8901baefe5952cf00c7791dd20b4b5d01e71`, `3fa20fc30dc854d0ee5aa6b29b198dbc860f0fc5cfbdc8c397b1825c6ac01bae`, `a8c1b820eeec85168b41105b4136fd9be3a85957c603f94ddaa89c21979ee4fb`

## Local and remote cross-check

The same versioned candidate bytes first passed on real local Metal, then were sent to the remote side. `native_digest` and `artifact_set_digest` match between local and remote on all three paths:

| Shape | native_digest | artifact_set_digest |
| --- | --- | --- |
| MSL bundle | `4eb4bbd390bdfd3b55068cfdb734003ab0c33da44295398b1255e3fc2a8143a8` | `09209282514119a0375bb495fb4b539559ffdd5a90a1a42be0fcb68399742440` |
| Host Program | `b17c31e7fa8f669012540d9d1c89f514b42424922cb552870e97d995edcedc12` | `aaaa62853188d1e2cc475b1bc18419e55e0b3563e31bc302f0ca848f46d767ab` |
| TileLang | `a53090c72b2936ababe6fb9f8bbe52050be5fde32d92dc98be467f8e358be874` | `41265bd80279a4243cce3359de38fe97de170c2b8f8c007091623e100257dceb` |

Field-by-field original values are in [local-remote-identity.json](local-remote-identity.json).

## Code anchors and regression

- Feature commit: `553be0fe48b8b04a5fee5fd74f7e9ecb52819dc7`; binary compatibility fix: `236010efa5ec72baa461dacdd570f90fba75ff1b`.
- The current closure is still **78 files**, digest `99acb3a63f4abceabd73ad80ef457f1a1eb7ed02e740dec95756b7497269a8c9`; the prompt is unchanged. Latest epoch: `20261125-remote-binary-source-compat.json`.
- Focused remote/track/TileLang regression: **119 passed**. Extended CPU regression: **211 passed** (except the two closure anchors that were current then, which were registered afterwards).
- One full safe suite was **5258 passed, 9 skipped, 9 failed**. Binary source and the current Qingwei replay were fixed and rechecked afterwards. The four timing items — scorecard, observe SSE, observe endpoints, and container — passed a serial recheck. Container also passed against the parent commit under the same Python. The remainder is classified as two historical trust anchors and an anchor-only worktree HEAD, and cannot be written as a fully green suite.
- The latest governance, closure, and Qingwei recheck: **47 passed**. Evidence self-check confirms that the three candidates, request/build/provenance, replay, and the native/artifact pairing are consistent.
- The final independent review is `done=true` ([review-final.json](review-final.json)), scoped to quick/formal only. The first two blockers and the later binary compatibility issue are all closed.

## Environment and cleanup

- Mac: MetalToolchain 27A266a; pinned TileLang 0.1.15 staging, package manifest `06f3b0adee7abce77af1111cb36e704b4b23c3cbe38d095dd62cce86509c11cc`.
- VM: Ubuntu 22.04.3 / aarch64, Python 3.10.12. The isolated client used grpcio 1.84.1, grpcio-status 1.71.2, protobuf 5.29.6, and tomli 2.2.1. The VM system Python was not modified, and Metal/Torch were not installed.
- The service, CA/client key, token, grant, HMAC keyring, dedicated state, and the VM client directory have all been deleted. The port is no longer listening. No worker was left behind. The VM has been stopped. See [cleanup.json](cleanup.json).

## Evidence files

- [remote-summary.json](remote-summary.json): summary and identity of the three requests/replays.
- `remote-results/`: full remote report, receipt, evidence, and provenance.
- `candidates/`: the three versioned envelopes that were actually sent, and the local summaries.
- [local-remote-identity.json](local-remote-identity.json): local/remote native and artifact digest pairing.
- [environment.json](environment.json): client, device, worker, and measurement boundary.
- [task-fingerprints.json](task-fingerprints.json) and `task-pack/`: the contract fingerprints that were actually registered.
- [client_submit.py](client_submit.py): the request/replay client script, which contains no credentials.

There was no paid model, search, real NPU, or second Metal device. Production container isolation, reuse/refresh cache, a real NPU, and performance publication remain outside the completed scope of this round.
