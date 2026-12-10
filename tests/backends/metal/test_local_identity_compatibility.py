"""Offline regression for the backend-assembled local Metal identity boundary."""

from __future__ import annotations

import hashlib

import pytest

from taic.task_binding import bind_task
from taic.v2_evaluation import V2LocalEvaluator
from tcenv.evaluation import EvaluationRequest, local_provenance
from tcenv.remote.job_types import DeviceGroupBinding
from tcenv.device_identity import LocalDeviceIdentity


@pytest.mark.parametrize(
    ("dtype", "size", "track_id", "track_version"),
    [
        ("fp16", "small", "msl-single", None),
        ("bf16", "paper", "msl-single", None),
        ("fp16", "small", "msl-bundle", 1),
    ],
)
def test_backend_assembled_metal_provenance_is_identical_to_the_legacy_boundary(dtype, size, track_id, track_version):
    """D1's delegation must not silently change old Metal provenance or its epoch."""
    binding = bind_task("gemm", dtype, size)
    if track_version is not None:
        from dataclasses import replace

        binding = replace(binding, track_id=track_id, track_version=track_version)
    source = "kernel void gemm_kernel() {}\n"
    request = EvaluationRequest(
        task="gemm", dtype=dtype, size=size, source=source, mode="quick",
        seed=7, reps=3, kind="formal_eval", target_id="apple-m4-max",
        candidate_sha256=hashlib.sha256(source.encode()).hexdigest(),
    )

    previous = local_provenance(request)
    assembled = V2LocalEvaluator(binding)._provenance(request)

    assert assembled.to_dict() == previous.to_dict()
    assert assembled.epoch == previous.epoch
    assert assembled.device_id == "apple-m4-max"
    assert assembled.measurement_kind == "measured"


def test_an_explicit_physical_group_cannot_reuse_the_legacy_metal_epoch():
    """The legacy branch remains target-only; physical evidence is a separate identity."""
    group = DeviceGroupBinding(
        device_group_id="sim-group", vendor_id="sim-vendor",
        profile_digest="a" * 64, topology_digest="b" * 64,
        resource_generation="1",
    )
    physical = LocalDeviceIdentity.physical(
        target_id="apple-m4-max", instance_id="sim-device-1", device_group=group,
    )
    legacy = LocalDeviceIdentity.legacy_target("apple-m4-max")

    assert legacy.epoch_document() == {}
    assert physical.epoch_document()["epoch_schema"] == "tcenv.local-physical-instance-epoch.1"
    assert physical.epoch_document()["device_group"] == group.to_dict()
    assert physical.device_id != legacy.device_id
    assert physical.mutex_domain == "sim-group" != legacy.mutex_domain
    with pytest.raises(ValueError, match="legacy local epoch"):
        LocalDeviceIdentity(
            target_id="apple-m4-max", instance_id="apple-m4-max",
            epoch_policy="legacy-target-alias", device_group=group,
        )
