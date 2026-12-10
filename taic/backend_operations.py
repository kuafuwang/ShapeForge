"""Trusted, frozen backend operations used by the TAIC v2 control loop.

The target and Track are resolved before this module is called.  A backend returns one
per-Track operation object; TAIC owns budgets, candidate selection, confirmation policy and
the sole publication predicate.  No target/run document supplies a Python entry point and no
missing operation falls back to Metal.
"""

from __future__ import annotations

from typing import Any

from tcenv.contract_errors import UnsupportedContractCapability


def resolve_v2_operations(
    target: Any,
    track_id: str,
    track_version: int | None,
) -> Any:
    """Resolve operations for exactly one target/backend/frozen Track selection."""
    from tcenv.backends.registry import load_backend

    from .backend_tracks import resolve_backend_track

    backend = load_backend(target.backend)
    track = resolve_backend_track(backend, track_id, version=track_version)
    adapter = backend.track_adapter(track)
    try:
        return adapter.resolve("v2_submission")
    except UnsupportedContractCapability as exc:
        raise UnsupportedContractCapability(
            f"backend {target.backend!r} track {track.track_id}/{track.track_version} "
            "does not implement the TAIC v2 submission operations"
        ) from exc


def operations_for_binding(binding: Any) -> Any:
    """Resolve the same operation family for an already assembled TaskBinding."""
    from tcenv.target import load_target

    target = load_target(binding.target_id)
    return resolve_v2_operations(target, binding.track_id, binding.track_version)


__all__ = ["operations_for_binding", "resolve_v2_operations"]
