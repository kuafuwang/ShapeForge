"""Trusted physical-instance service layout and cross-frontend device leases.

This module does not enumerate devices and cannot prove that a real NPU exists.  A trusted
composition root supplies the stable ServiceIdentity.device_id and the already validated
DeviceGroupBinding.  The target profile remains a separate id.  Independent frontends serving
one physical mutex domain must use the same lease file; merely having independent state stores
is not mutual exclusion.
"""

from __future__ import annotations

import hashlib
import os
from dataclasses import dataclass
from pathlib import Path
from typing import Iterable

from tcenv.device_identity import LocalDeviceIdentity

from .identity import ServiceIdentity
from .job_types import NpuExecutionSpec


class PhysicalResourceBusy(RuntimeError):
    """The non-blocking physical mutex is held by another frontend/process."""


class PhysicalResourceLease:
    """One owned FD for a non-blocking, process-lifetime-fenced ``flock``."""

    def __init__(self, path: Path) -> None:
        self.path = Path(path)
        self._fd: int | None = None

    @property
    def held(self) -> bool:
        return self._fd is not None

    def acquire(self) -> None:
        if self.held:
            raise RuntimeError("physical resource lease is already held by this object")
        import fcntl

        self.path.parent.mkdir(parents=True, exist_ok=True)
        flags = os.O_RDWR | os.O_CREAT | getattr(os, "O_NOFOLLOW", 0)
        fd = os.open(self.path, flags, 0o600)
        try:
            fcntl.flock(fd, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError as exc:
            os.close(fd)
            raise PhysicalResourceBusy(f"physical resource {self.path} is leased") from exc
        except BaseException:
            os.close(fd)
            raise
        self._fd = fd

    def release(self) -> None:
        if self._fd is None:
            return
        import fcntl

        fd, self._fd = self._fd, None
        try:
            fcntl.flock(fd, fcntl.LOCK_UN)
        finally:
            os.close(fd)

    def __enter__(self) -> "PhysicalResourceLease":
        self.acquire()
        return self

    def __exit__(self, exc_type, exc, tb) -> None:
        self.release()


@dataclass(frozen=True)
class PhysicalServiceResource:
    """One trusted service's target/profile, physical instance, store and mutex domain."""

    target_id: str
    instance: LocalDeviceIdentity
    state_dir: Path
    lease_file: Path

    def __post_init__(self) -> None:
        if self.target_id != self.instance.target_id:
            raise ValueError("physical service target profile and instance identity disagree")
        if self.instance.device_group is None:
            raise ValueError("physical service assembly requires an explicit device group")

    @property
    def mutex_domain(self) -> str:
        return self.instance.mutex_domain

    def lease(self) -> PhysicalResourceLease:
        return PhysicalResourceLease(self.lease_file)


def physical_service_resource(
    identity: ServiceIdentity,
    execution: NpuExecutionSpec,
    *,
    state_dir: Path,
    lease_root: Path,
) -> PhysicalServiceResource:
    """Assemble a resource without device enumeration or test-module discovery."""
    instance = LocalDeviceIdentity.physical(
        target_id=identity.target_id,
        instance_id=identity.device_id,
        device_group=execution.device_group,
    )
    # The lock name is derived from the physical mutex domain, not the target profile or
    # an enumeration index.  Two state stores for this group therefore share the same file.
    lock_name = hashlib.sha256(instance.mutex_domain.encode("utf-8")).hexdigest() + ".lock"
    return PhysicalServiceResource(
        target_id=identity.target_id, instance=instance,
        state_dir=Path(state_dir), lease_file=Path(lease_root) / lock_name,
    )


def validate_physical_service_layout(resources: Iterable[PhysicalServiceResource]) -> None:
    """Reject split-brain layouts before any service starts."""
    values = tuple(resources)
    stores: set[Path] = set()
    leases: dict[str, Path] = {}
    domain_instances: dict[str, str] = {}
    instances: dict[str, str] = {}
    for resource in values:
        store = resource.state_dir.resolve()
        if store in stores:
            raise ValueError("two physical services cannot share one JobStore state directory")
        stores.add(store)
        lease = resource.lease_file.resolve()
        previous = leases.get(resource.mutex_domain)
        if previous is not None and previous != lease:
            raise ValueError(
                f"physical mutex domain {resource.mutex_domain!r} has two lease files; "
                "independent stores would not be mutually exclusive"
            )
        leases[resource.mutex_domain] = lease
        instance_id = resource.instance.instance_id
        previous_instance = domain_instances.get(resource.mutex_domain)
        if previous_instance is not None and previous_instance != instance_id:
            raise ValueError(
                f"physical mutex domain {resource.mutex_domain!r} has conflicting physical instances "
                f"{previous_instance!r} and {instance_id!r}"
            )
        domain_instances[resource.mutex_domain] = instance_id
        signature = repr(resource.instance.device_group.to_dict()) if resource.instance.device_group else ""
        if instance_id in instances and instances[instance_id] != signature:
            raise ValueError(f"physical instance {instance_id!r} has conflicting device-group identities")
        instances[instance_id] = signature


def validate_engine_resource(
    resource: PhysicalServiceResource,
    *,
    identity: ServiceIdentity,
    execution: NpuExecutionSpec | None,
    state_dir: Path,
) -> None:
    """Cross-check a JobEngine's frozen service identity against its physical resource."""
    if execution is None:
        raise ValueError("a physical service resource requires the NPU execution binding")
    if resource.target_id != identity.target_id:
        raise ValueError("physical resource target profile differs from the service identity")
    if resource.instance.instance_id != identity.device_id:
        raise ValueError("physical instance id differs from ServiceIdentity.device_id")
    if resource.instance.device_group != execution.device_group:
        raise ValueError("physical resource device group differs from the served execution binding")
    if resource.state_dir.resolve() != Path(state_dir).resolve():
        raise ValueError("physical resource state directory differs from the JobStore directory")


__all__ = [
    "PhysicalResourceBusy",
    "PhysicalResourceLease",
    "PhysicalServiceResource",
    "physical_service_resource",
    "validate_engine_resource",
    "validate_physical_service_layout",
]
