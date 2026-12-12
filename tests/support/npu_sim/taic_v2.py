"""CPU-only second-backend composition for TAIC v2 tests.

Nothing in this module is discovered through production backend/target registries.  The
composition root below monkeypatches those registries for one test.  Every report is simulated,
has no device timing or speedup, and cannot enter the common publication gate.
"""

from __future__ import annotations

import hashlib
import json
from dataclasses import dataclass
from pathlib import Path
from types import SimpleNamespace
from typing import Any

from tcenv.device_identity import LocalDeviceIdentity
from tcenv.evaluate import EvalReport
from tcenv.identity import fingerprint
from tcenv.remote.job_types import DeviceGroupBinding
from tcenv.schema import PROTOCOL_VERSION
from tcenv.target import TargetProfile
from tcenv.track.adapter import LazyTrackAdapter

from ..report_build import simulated_build
from ..track_registry import write_track_registry
from .fake_backend import FakeNpuBackend

SIM_TRACK_ID = "sim-single"
SIM_TRACK_VERSION = 1
SIM_SOURCE = "npu-kernel npu_main\nnpu-launch queue=1\n"


@dataclass(frozen=True)
class SimulatedPreflight:
    stage: str
    rejection: str
    queue_depth: int

    @property
    def ok(self) -> bool:
        return not self.rejection


class SimulatedV2SubmissionOperations:
    """Backend-owned operations with deliberately different ABI/resource rules."""

    measurement_kind = "simulated"
    publication_allowed = False

    def __init__(self, backend: "SimulatedV2Backend", spec) -> None:
        self.backend = backend
        self.backend_id = backend.id
        self.spec = spec
        self.track_id = spec.track_id
        self.track_version = int(spec.track_version)
        if (self.track_id, self.track_version) != (SIM_TRACK_ID, SIM_TRACK_VERSION):
            raise ValueError("the CPU simulator only implements its explicitly registered sim-single/1 Track")
        if spec.renderer.implementation_id != "sim-npu.track.sim-single.renderer":
            raise ValueError("the CPU simulator refuses an unregistered renderer identity")

    def local_identity(self, target_id: str) -> LocalDeviceIdentity:
        digest = lambda name, value: hashlib.sha256(f"{name}:{value}".encode("utf-8")).hexdigest()
        group = DeviceGroupBinding(
            device_group_id=self.backend.instance_id,
            vendor_id="sim-npu",
            profile_digest=digest("target-profile", target_id),
            topology_digest=digest("simulated-topology", self.backend.instance_id),
            resource_generation=self.backend.resource_generation,
        )
        return LocalDeviceIdentity.physical(
            target_id=target_id, instance_id=self.backend.instance_id, device_group=group,
        )

    def presentation(self, binding):
        from tcenv.target import load_target
        from tcenv.track.abi import derive_tensor_memory_contract
        from tcenv.track.plane import TrackRenderer

        target = load_target(binding.target_id)
        abi = derive_tensor_memory_contract(binding.contract.instance, target=target)
        # interface_only is intentional here: the explicit test-only simulated composition may
        # render its interface, but the production new-run path still requires available evidence.
        return TrackRenderer.for_track(self.spec).render(
            backend_id=target.backend, instance=binding.contract.instance,
            reference_source=binding.contract.reference.source, contract=abi,
            display=binding.contract.display, track=self.spec,
        )

    def system_prompt(self, binding, *, use_tools: bool, target_id: str) -> str:
        del use_tools
        presentation = self.presentation(binding)
        return "\n".join((
            "SIMULATED CPU TEST BACKEND: no NPU/GPU device, timing, speedup or publication is available.",
            f"Target profile: {target_id}; Track: {self.track_id}/{self.track_version}.",
            presentation.statement,
            "Derived TensorMemoryContract (ABI):\n" + json.dumps(presentation.abi_document, sort_keys=True),
            "Candidate signature (simulated ABI, not MSL):\n```npu\nnpu-kernel npu_main\nnpu-launch queue=1\n```",
            "Read-only reference:\n```python\n" + presentation.reference_source + "\n```",
        ))

    def guidance_fingerprint(self, *parts: str) -> str:
        return fingerprint({"guidance": list(parts)})

    def has_candidate_declaration(self, source: str) -> bool:
        return "npu-kernel" in source

    def screen(self, source: str):
        return self.backend.screen(source)

    def preflight(self, contract, source: str, *, target):
        self.backend.calls.append(("v2_preflight", target.id))
        declared = _queue_depth(source)
        limit = int(target.raw_limits.get("queue_depth", 0))
        if declared is None:
            return SimulatedPreflight("delivery", "simulated candidate needs npu-launch queue=N", 0)
        if declared < 1 or declared > limit:
            return SimulatedPreflight(
                "resource", f"simulated queue depth {declared} exceeds target limit {limit}", declared,
            )
        if "npu-kernel" not in source:
            return SimulatedPreflight("delivery", "simulated candidate needs npu-kernel", declared)
        return SimulatedPreflight("", "", declared)

    def _report(self, contract, source: str, *, target, mode: str, seed: int) -> EvalReport:
        status = "incorrect" if "INCORRECT" in source else "ok"
        report = EvalReport(
            task=contract.op_name, dtype=contract.dtype, size=contract.size, mode=mode,
            status=status, stage="done" if status == "ok" else "correctness",
            message="simulated CPU result; no device correctness or timing evidence",
            seed=int(seed), correctness={
                "simulated": True,
                "coverage": {"kind": "simulated", "device_execution": False},
            },
            benchmark={"simulated": True, "timing_available": False},
            build=simulated_build(contract, source.encode("utf-8")),
            protocol_version=PROTOCOL_VERSION, target_id=target.id,
            backend=self.backend.id, backend_version=self.backend.version,
            device_name="CPU-only simulated backend (no physical NPU)",
            gpu_family="simulated",
            device_warnings=["simulated=true; publication_allowed=false; NPU-P0 remains blocked"],
        )
        return report

    def evaluate(
        self, locator, source: str, *, target, mode: str, seed: int,
        reps: int, cases, batch_submission: str,
    ):
        del reps, cases, batch_submission
        self.backend.calls.append(("v2_evaluate", f"{target.id}:{mode}"))
        contract = locator.load()
        report = self._report(contract, source, target=target, mode=mode, seed=seed)
        result = SimpleNamespace(report=report.to_json())
        return SimpleNamespace(result=result, record=SimpleNamespace(outcome="simulated"))

    def confirmation_expected(self, locator, source: str, *, target, batch_submission: str) -> dict:
        del batch_submission
        contract = locator.load()
        build = simulated_build(contract, source.encode("utf-8"))
        return {
            "build": {
                "candidate_sha256": build["candidate_sha256"],
                "opspec_digest": build["opspec_digest"],
                "lowering_profile_digest": build["lowering_profile_digest"],
                "provenance": build["provenance"],
            },
            "evaluation": {
                "protocol_version": PROTOCOL_VERSION,
                "target_id": target.id,
                "backend": self.backend.id,
                "backend_version": self.backend.version,
                "measurement_kind": "simulated",
                "publication_allowed": False,
            },
            "protocol_version": PROTOCOL_VERSION,
            "target_id": target.id,
            "simulated": True,
            "publication_allowed": False,
        }

    def usage_for(self, contract) -> str:
        declared = tuple(contract.instance.size_usage)
        if not declared:
            raise ValueError("the simulated contract size declares no usage")
        return "benchmark" if "benchmark" in declared else declared[0]

    def confirm(
        self, locator, source: str, *, target, guidance_digest: str,
        master_seed, batch_submission: str,
    ) -> dict:
        del guidance_digest, master_seed, batch_submission
        self.backend.calls.append(("v2_confirm", target.id))
        contract = locator.load()
        search = self._report(contract, source, target=target, mode="full", seed=7)
        fresh = self._report(contract, source, target=target, mode="full", seed=7)
        return {
            "schema_id": "tcenv.portfolio.subject-confirmation.1",
            "instance_key": f"{contract.dtype}/{contract.size}/benchmark",
            "status": "unavailable",
            "reason": "simulated_result",
            "identity": {"kind": "unknown"},
            "coverage_kind": "simulated",
            "search_seed": 7,
            "confirmation_seed": None,
            "search_report": search.to_json(),
            "confirmation_report": fresh.to_json(),
            "simulated": True,
            "measurement_kind": "simulated",
            "publication_allowed": False,
            "fresh_confirmation": False,
        }

    def activation_expectation(self, **kwargs):
        from tcenv.contract_errors import UnsupportedContractCapability

        raise UnsupportedContractCapability(
            "simulated CPU results cannot rebuild a real activation expectation or activate a manifest"
        )

    def paired_capability(self) -> dict:
        return {
            "backend": self.backend.id,
            "supported": False,
            "reason": "simulated CPU backend has no device paired timing",
        }

    def compare_sources(self, **kwargs):
        return {
            "applied": False, "supported": False, "backend": self.backend.id,
            "gpu": False, "simulated": True, "changes_seed": False,
            "reason": "simulated CPU backend has no device paired timing",
        }


class SimulatedV2Backend(FakeNpuBackend):
    """Explicitly composed second backend; never registered in production discovery."""

    default_track_id = SIM_TRACK_ID

    def __init__(
        self, registry_path: Path, *, instance_id: str = "sim-npu-cpu-instance-0",
        resource_generation: str = "1",
    ) -> None:
        super().__init__()
        self._registry_path = Path(registry_path)
        self.instance_id = instance_id
        self.resource_generation = resource_generation

    def track_registry_path(self) -> Path:
        return self._registry_path

    def track_adapter(self, track) -> LazyTrackAdapter:
        return LazyTrackAdapter(
            track, {"v2_submission": lambda: SimulatedV2SubmissionOperations(self, track)},
        )


def _queue_depth(source: str) -> int | None:
    for line in source.splitlines():
        if line.strip().startswith("npu-launch"):
            for token in line.split():
                if token.startswith("queue="):
                    try:
                        return int(token.split("=", 1)[1])
                    except ValueError:
                        return None
    return None


def install_simulated_v2_target(
    monkeypatch, root: Path, target_id: str = "sim-npu-taic", *,
    queue_depth: int = 2, instance_id: str = "sim-npu-cpu-instance-0",
    resource_generation: str = "1",
):
    """Install one explicit test-only target/backend/Track composition root."""
    registry_path = root / "sim-backend" / "tracks.json"
    write_track_registry(
        registry_path, backend_id="sim-npu", track_id=SIM_TRACK_ID,
        track_version=SIM_TRACK_VERSION, status="interface_only",
        implementation_prefix="sim-npu.track.sim-single",
    )
    backend = SimulatedV2Backend(
        registry_path, instance_id=instance_id, resource_generation=resource_generation,
    )
    profile_root = root / "targets" / target_id
    profile_root.mkdir(parents=True)
    (profile_root / "device.md").write_text(
        "CPU-only simulated TAIC target; no real device, timing or NPU-P0 evidence.\n", encoding="utf-8",
    )
    (profile_root / "experience.md").write_text(
        "simulated=true; publication_allowed=false\n", encoding="utf-8",
    )
    profile = TargetProfile(
        id=target_id, backend="sim-npu", status="active",
        display_name="Simulated TAIC CPU target", match_name_contains="",
        match_family="", calibration_device_name="",
        raw_limits={
            "queue_depth": int(queue_depth), "abi": "npu-kernel-v1",
            # Explicit simulated values for the common tensor-ABI projection, not Apple limits.
            "max_buffer_index": 3,
            "max_threads_per_threadgroup": 4096,
            "max_threadgroup_memory_bytes": 1 << 30,
        },
        root=profile_root, language="fake-npu", file_ext=".npu", backend_version="1",
    )

    import taic.target as taic_target
    import taic.v2_evaluation as v2_evaluation
    import tcenv.target as target_module
    from tcenv.backends import registry as backend_registry

    original_target = target_module.load_target
    original_backend = backend_registry.load_backend

    def load_for_test(requested=None):
        if (requested or "apple-m4-max") == target_id:
            return profile
        return original_target(requested)

    def backend_for_test(name):
        if name == "sim-npu":
            return backend
        return original_backend(name)

    monkeypatch.setattr(target_module, "load_target", load_for_test)
    monkeypatch.setattr(taic_target, "load_target", load_for_test)
    monkeypatch.setattr(v2_evaluation, "load_target", load_for_test)
    monkeypatch.setattr(backend_registry, "load_backend", backend_for_test)
    return profile, backend


__all__ = [
    "SIM_SOURCE",
    "SIM_TRACK_ID",
    "SIM_TRACK_VERSION",
    "SimulatedV2Backend",
    "SimulatedV2SubmissionOperations",
    "install_simulated_v2_target",
]
