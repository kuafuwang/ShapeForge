"""TAIC composition helpers for backend-owned Track registries.

The low-level ``tcenv.track.registry`` reader remains byte/identity stable and keeps its
Metal compatibility default.  TAIC selects a target first, loads its backend through the
trusted backend registry, and only then asks that backend for its registry and default Track.
Test doubles enter through explicit test composition roots, never through target/run JSON.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any

import tcenv.track.registry as track_registry
from tcenv.contract_errors import TaskContractError, UnsupportedContractCapability
from tcenv.track.registry import TrackRegistry, TrackSpec


def load_backend_track_registry(backend: Any) -> TrackRegistry:
    """Load and cross-check the registry owned by one trusted backend adapter."""
    backend_id = str(getattr(backend, "id", "") or "")
    try:
        path = backend.track_registry_path()
    except (AttributeError, TypeError) as exc:
        raise TaskContractError(f"backend {backend_id!r} does not provide a Track registry path") from exc
    if path is None:
        # Never let a missing backend path fall through to the low-level Metal default.
        raise TaskContractError(f"backend {backend_id!r} returned no Track registry path")
    try:
        resolved = Path(path)
    except TypeError as exc:
        raise TaskContractError(f"backend {backend_id!r} has an invalid Track registry path") from exc
    # Resolve through the module at call time: existing test composition roots replace this
    # low-level loader to provide frozen multi-version registries.
    registry = track_registry.load_track_registry(resolved)
    if not backend_id or registry.backend_id != backend_id:
        raise TaskContractError(
            f"backend {backend_id!r} cannot use a Track registry owned by {registry.backend_id!r}"
        )
    return registry


def load_target_track_registry(target_id: str | None = None) -> TrackRegistry:
    """Resolve a target through the trusted target/backend registries, then load its Tracks."""
    from tcenv.backends.registry import load_backend
    from tcenv.target import load_target

    backend = load_backend(load_target(target_id).backend)
    return load_backend_track_registry(backend)


def resolve_backend_track(
    backend: Any,
    track_id: str | None = None,
    *,
    version: int | None = None,
    require_available: bool = False,
) -> TrackSpec:
    """Resolve a Track in the selected backend's registry, including its default delivery.

    An explicit version is always exact (resume/replay); ``require_available`` is the new-run
    gate.  No Metal id or registry is hard-coded here.
    """
    registry = load_backend_track_registry(backend)
    requested = str(track_id or getattr(backend, "default_track_id", "") or "")
    if not requested:
        raise UnsupportedContractCapability(
            f"backend {getattr(backend, 'id', '')!r} has no default Track and no Track was requested"
        )
    if require_available:
        return registry.require_available(requested, version=version)
    return registry.get(requested, version=version)


__all__ = ["load_backend_track_registry", "load_target_track_registry", "resolve_backend_track"]
