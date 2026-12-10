"""Backend-owned Track registry paths and default resolution (CPU doubles only)."""

from __future__ import annotations

import json
from dataclasses import replace
from types import SimpleNamespace

import pytest

import taic.backend_tracks as registry_module
from taic import cli
from taic.backend_tracks import load_backend_track_registry, resolve_backend_track
from taic.task_binding import bind_task
from tcenv.contract_errors import TaskContractError, UnsupportedContractCapability

from ..support.track_registry import backend_track_double, write_interface_only_registry


def test_same_track_id_stays_owned_by_each_backend(tmp_path):
    """The same public id resolves to distinct backend-owned versions and implementations."""
    first_path = write_interface_only_registry(
        tmp_path / "first" / "tracks.json", backend_id="sim-first", track_version=2,
    )
    second_path = write_interface_only_registry(
        tmp_path / "second" / "tracks.json", backend_id="sim-second", track_version=7,
    )
    first = backend_track_double("sim-first", first_path)
    second = backend_track_double("sim-second", second_path)

    first_track = resolve_backend_track(first)
    second_track = resolve_backend_track(second)

    assert (first_track.track_id, first_track.track_version) == ("shared-delivery", 2)
    assert (second_track.track_id, second_track.track_version) == ("shared-delivery", 7)
    assert first_track.renderer.implementation_id.startswith("sim-first.")
    assert second_track.renderer.implementation_id.startswith("sim-second.")
    assert load_backend_track_registry(first).backend_id == "sim-first"
    assert load_backend_track_registry(second).backend_id == "sim-second"
    # The doubles remain interface-only: this test grants no selectable production capability.
    with pytest.raises(UnsupportedContractCapability, match="interface_only"):
        resolve_backend_track(first, require_available=True)


def test_missing_backend_registry_path_cannot_fall_back_to_metal(tmp_path):
    backend = backend_track_double("sim-no-path", tmp_path / "unused.json")
    backend.track_registry_path = lambda: None
    with pytest.raises(TaskContractError, match="returned no Track registry path"):
        load_backend_track_registry(backend)


def test_backend_registry_owner_mismatch_is_refused(tmp_path):
    """A backend cannot borrow another backend's registry even when the Track id matches."""
    path = write_interface_only_registry(
        tmp_path / "tracks.json", backend_id="sim-owner", track_version=1,
    )
    borrower = backend_track_double("sim-borrower", path)
    with pytest.raises(TaskContractError, match="cannot use a Track registry owned by"):
        load_backend_track_registry(borrower)


def test_default_registry_read_uses_the_default_targets_backend(tmp_path, monkeypatch):
    """The no-argument compatibility entry is target-driven, not a fixed Metal path."""
    path = write_interface_only_registry(
        tmp_path / "tracks.json", backend_id="sim-default", track_version=4,
    )
    backend = backend_track_double("sim-default", path)
    monkeypatch.setattr("tcenv.target.load_target", lambda target_id=None: SimpleNamespace(backend="sim-default"))
    monkeypatch.setattr("tcenv.backends.registry.load_backend", lambda name: backend)

    registry = registry_module.load_target_track_registry()

    assert registry.backend_id == "sim-default"
    assert registry.get("shared-delivery").track_version == 4


def test_task_binding_track_uses_its_targets_backend(tmp_path, monkeypatch):
    """TaskBinding does not resolve a non-default target through the Metal registry."""
    path = write_interface_only_registry(
        tmp_path / "tracks.json", backend_id="sim-binding", track_version=3,
    )
    backend = backend_track_double("sim-binding", path)
    monkeypatch.setattr("tcenv.target.load_target", lambda target_id=None: SimpleNamespace(backend="sim-binding"))
    monkeypatch.setattr("tcenv.backends.registry.load_backend", lambda name: backend)
    binding = replace(
        bind_task("gemm", "fp16", "small"),
        target_id="sim-target", track_id="shared-delivery", track_version=3,
    )

    selected = binding.track

    assert selected.track_version == 3
    assert selected.renderer.implementation_id.startswith("sim-binding.")


def test_recorded_track_validation_uses_the_recorded_targets_backend(tmp_path, monkeypatch):
    path = write_interface_only_registry(
        tmp_path / "tracks.json", backend_id="sim-resume", track_version=5,
    )
    backend = backend_track_double("sim-resume", path)
    monkeypatch.setattr("tcenv.target.load_target", lambda target_id=None: SimpleNamespace(backend="sim-resume"))
    monkeypatch.setattr("tcenv.backends.registry.load_backend", lambda name: backend)
    run_dir = tmp_path / "run"
    run_dir.mkdir()
    (run_dir / "run_config.json").write_text(json.dumps({
        "task_mode": "v2", "target": {"id": "sim-target"},
        "track": {"track_id": "shared-delivery", "track_version": 5, "delivery": "single_source"},
    }), encoding="utf-8")

    assert cli._recorded_track_selection(
        run_dir, requested="shared-delivery", target_id="sim-target",
    ) == ("shared-delivery", 5)
    with pytest.raises(cli.ResumeRefused, match="does not match"):
        cli._recorded_track_selection(run_dir, requested="other-track", target_id="sim-target")


@pytest.mark.parametrize("command", ["run", "resume"])
def test_track_argparse_defers_backend_validation_without_running_the_command(monkeypatch, command):
    """Backend-unique ids pass argparse; a fake handler proves no real run/resume is started."""
    seen = []

    def fake_handler(args):
        seen.append(args)
        return 0

    monkeypatch.setattr(cli, f"cmd_{command}", fake_handler)
    argv = (
        ["run", "gemm", "--target", "sim-target", "--track", "backend-unique-track"]
        if command == "run"
        else ["resume", "unused-run-dir", "--dry-run", "--track", "backend-unique-track"]
    )

    assert cli.main(argv) == 0
    assert len(seen) == 1
    assert seen[0].track == "backend-unique-track"
