[English](README.en.md) | [简体中文](README.md)

# Qingwei NPU: v2 data and protocol offline simulation

This directory is the v2 successor of the old Qingwei simulation package. The old package has been retired into Git history. This package regenerates protocol evidence and does not modify any byte of the old package.

## Boundary

This package still has no Qingwei compiler, SDK, driver, or real device. All results are fixed:

```text
simulated=true
publication_allowed=false
npu_p0.status=blocked
```

It cannot prove device correctness, device timing, or speedup, and it cannot lift NPU-P0.

## Two mutually independent v2 problems

| | Data problem | Protocol fixture |
| --- | --- | --- |
| Task | v2 `sigmoid / fp16 / small / seed 7` | v2 `sem_attention_odd_scale / fp16 / small` |
| What it proves | Tensor digests, byte-for-byte ArtifactBundle round trip, single-byte tamper rejection | The existing fake vendor-A's v2 request, signature, receipt, and v2 report projection |
| Identity | Real `TaskContract` fingerprint, contract/deployment pack digest | The v2 structural binding registered by the fake service; this is not deployment evidence |
| What it cannot imply | That sigmoid is computed correctly on Qingwei | That attention is computed correctly or faster on Qingwei |

The data problem and the protocol fixture remain two independent problems. They cannot be merged into one device acceptance. `EvaluationRequest` is the shared transport envelope. This package does not read the v1 task registry, v1 specimens, or v1 task-name modules.

## Migration relative to the old package

- The report schema is upgraded from `local.qingmicro-npu-data-simulation.1` to `.2`.
- The protocol fixture is changed to v2 attention. The candidate source and request identity are regenerated.
- The report explicitly records `protocol_task.spec_version=2` and the structural fake-service identity.
- Only one current `report.json` is kept. The old `report.json` and `report.current.json` remain in the Git history of the retired package.
- The six RPCs, field numbers, HMAC, BlobChannel, and the remote EvalReport schema are unchanged.

Restore command for the old package:

```bash
git checkout c6df47a4e98dca836ed4d8182f23d6051e648bc9 -- docs/架构/清微NPU数据模拟
```

Restore is only for auditing history. It is not an input to the current protocol.

## Acceptance

Full check of the manifest, simulation boundary, and field-by-field replay:

```bash
uv run python docs/架构/清微NPU数据模拟-v2/verify.py
```

Replay only and compare with the current report:

```bash
uv run python docs/架构/清微NPU数据模拟-v2/simulate.py --replay
```

If the protocol or the task contract does change after approval, create a new evidence epoch. A closed report must not be silently rewritten to match the current code.
