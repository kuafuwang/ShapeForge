"""Local target-profile versus physical-instance measurement identity.

``target_id`` names a configuration profile.  It is not, by itself, proof of a stable
physical instance.  The current single-instance local Metal path deliberately keeps its
historical target alias and old epoch bytes.  A caller that can actually bind a physical
instance must opt into ``physical-instance-v1``; that new epoch also covers the complete
DeviceGroupBinding.  Merely adding a group to provenance is not enough.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Mapping

from tcenv.remote.job_types import DeviceGroupBinding

LEGACY_TARGET_ALIAS = "legacy-target-alias"
PHYSICAL_INSTANCE_V1 = "physical-instance-v1"


@dataclass(frozen=True)
class LocalDeviceIdentity:
    """The trusted local executor's profile/instance and epoch compatibility choice."""

    target_id: str
    instance_id: str
    epoch_policy: str
    device_group: DeviceGroupBinding | None = None

    def __post_init__(self) -> None:
        if not self.target_id or not self.instance_id:
            raise ValueError("local device target and instance ids must be non-empty")
        if self.epoch_policy not in {LEGACY_TARGET_ALIAS, PHYSICAL_INSTANCE_V1}:
            raise ValueError(f"unknown local device epoch policy {self.epoch_policy!r}")
        if self.epoch_policy == LEGACY_TARGET_ALIAS:
            if self.instance_id != self.target_id or self.device_group is not None:
                raise ValueError("the legacy local epoch keeps device_id == target_id and has no device group")
        elif not isinstance(self.device_group, DeviceGroupBinding):
            raise ValueError("a physical-instance epoch requires a typed DeviceGroupBinding")

    @classmethod
    def legacy_target(cls, target_id: str) -> "LocalDeviceIdentity":
        """Preserve the existing local single-instance identity and epoch exactly."""
        return cls(target_id=target_id, instance_id=target_id, epoch_policy=LEGACY_TARGET_ALIAS)

    @classmethod
    def physical(
        cls, *, target_id: str, instance_id: str, device_group: DeviceGroupBinding,
    ) -> "LocalDeviceIdentity":
        """Establish a new, explicitly instance/group-scoped measurement epoch."""
        return cls(
            target_id=target_id, instance_id=instance_id,
            epoch_policy=PHYSICAL_INSTANCE_V1, device_group=device_group,
        )

    @property
    def device_id(self) -> str:
        """The value exposed through the unchanged EvaluatorProvenance.device_id field."""
        return self.instance_id

    @property
    def mutex_domain(self) -> str:
        """The physical mutex domain; the legacy path retains its target-scoped alias."""
        if self.device_group is not None:
            return self.device_group.device_group_id
        return self.target_id

    def epoch_document(self) -> dict[str, Any]:
        """Extra canonical epoch fields, empty only for the frozen legacy algorithm."""
        if self.epoch_policy == LEGACY_TARGET_ALIAS:
            return {}
        assert self.device_group is not None
        return {
            "epoch_schema": "tcenv.local-physical-instance-epoch.1",
            "physical_instance_id": self.instance_id,
            "device_group": self.device_group.to_dict(),
        }


def physical_epoch_document(
    base: Mapping[str, Any], identity: LocalDeviceIdentity,
) -> dict[str, Any]:
    """Return a canonical document useful to callers that do not use ``evaluation._epoch``."""
    return {**dict(base), **identity.epoch_document()}


__all__ = [
    "LEGACY_TARGET_ALIAS",
    "PHYSICAL_INSTANCE_V1",
    "LocalDeviceIdentity",
    "physical_epoch_document",
]
