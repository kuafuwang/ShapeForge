"""CPU-only backend/Track registry composition helpers; no production registration."""

from __future__ import annotations

import json
from pathlib import Path
from types import SimpleNamespace


def write_track_registry(
    path: Path, *, backend_id: str, track_version: int,
    track_id: str = "shared-delivery", status: str = "interface_only",
    implementation_prefix: str | None = None,
) -> Path:
    """Write one explicit fixture registry; status never implies real-device evidence."""
    path.parent.mkdir(parents=True, exist_ok=True)
    implementation = implementation_prefix or f"{backend_id}.test-only.{track_id}"
    document = {
        "schema_version": 2,
        "backend_id": backend_id,
        "tracks": [{
            "track_id": track_id,
            "track_version": track_version,
            "delivery": "single_source",
            "status": status,
            "candidate_roles": ["device_kernel"],
            "capabilities": ["candidate_device_kernel"],
            "renderer": {"implementation_id": f"{implementation}.renderer", "implementation_version": 1},
            "validator": {"implementation_id": f"{implementation}.validator", "implementation_version": 1},
            "build_adapter": {"implementation_id": f"{implementation}.build", "implementation_version": 1},
        }],
    }
    path.write_text(json.dumps(document, indent=2) + "\n", encoding="utf-8")
    return path


def write_interface_only_registry(
    path: Path, *, backend_id: str, track_version: int,
    track_id: str = "shared-delivery",
) -> Path:
    """Write a source/interface-only fixture with no selectable production capability."""
    return write_track_registry(
        path, backend_id=backend_id, track_version=track_version,
        track_id=track_id, status="interface_only",
    )


def backend_track_double(backend_id: str, registry_path: Path, *, default_track_id: str = "shared-delivery"):
    """A test double supplied explicitly to a composition root, never to backend discovery."""
    return SimpleNamespace(
        id=backend_id,
        default_track_id=default_track_id,
        track_registry_path=lambda: Path(registry_path),
    )


__all__ = ["backend_track_double", "write_interface_only_registry", "write_track_registry"]
