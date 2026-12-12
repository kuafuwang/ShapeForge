"""Focused validation tests for the recorded execution placement manifest."""

from __future__ import annotations

import json

import pytest

from taic.execution_manifest import ExecutionManifestError, read_execution_manifest


def _write_manifest(tmp_path, document):
    path = tmp_path / "execution.json"
    path.write_text(json.dumps(document), encoding="utf-8")
    return path


@pytest.mark.parametrize(
    "document",
    [
        {
            "schema_version": 1,
            "evaluation": "local",
            "transport": "",
            "publishable_site_ids": ["local"],
            "publishable_epochs": None,
            "observed": {},
        },
        {
            "schema_version": 1,
            "evaluation": "remote",
            "transport": "grpc",
            "publishable_site_ids": ["site-a"],
            "publishable_epochs": ["epoch-a"],
            "observed": {"site_id": "site-a", "epoch": "epoch-a"},
        },
    ],
    ids=["local", "remote"],
)
def test_valid_local_and_remote_manifests_are_returned_unchanged(tmp_path, document):
    path = _write_manifest(tmp_path, document)

    assert read_execution_manifest(path) == document


@pytest.mark.parametrize("evaluation", [[], {}], ids=["list", "object"])
def test_non_string_evaluation_is_a_manifest_error(tmp_path, evaluation):
    path = _write_manifest(tmp_path, {"evaluation": evaluation})

    with pytest.raises(ExecutionManifestError, match="valid evaluation mode"):
        read_execution_manifest(path)


@pytest.mark.parametrize("field", ["publishable_site_ids", "publishable_epochs"])
@pytest.mark.parametrize(
    "value",
    [[[]], [{}], [""], [1], "local", {"local": True}],
    ids=["nested-list", "nested-object", "empty-string", "non-string", "string", "object"],
)
def test_malformed_publication_allowlists_are_manifest_errors(tmp_path, field, value):
    path = _write_manifest(tmp_path, {"evaluation": "local", field: value})

    with pytest.raises(ExecutionManifestError, match=field):
        read_execution_manifest(path)


@pytest.mark.parametrize("observed", [1, "site-a", [], [{}]], ids=["scalar", "string", "list", "list-of-objects"])
def test_non_object_observed_identity_is_a_manifest_error(tmp_path, observed):
    path = _write_manifest(tmp_path, {"evaluation": "local", "observed": observed})

    with pytest.raises(ExecutionManifestError, match="observed"):
        read_execution_manifest(path)


def test_null_optional_fields_are_accepted(tmp_path):
    document = {
        "evaluation": "local",
        "publishable_site_ids": None,
        "publishable_epochs": None,
        "observed": None,
    }
    path = _write_manifest(tmp_path, document)

    assert read_execution_manifest(path) == document


def test_non_object_document_is_a_manifest_error(tmp_path):
    path = _write_manifest(tmp_path, [])

    with pytest.raises(ExecutionManifestError, match="must contain an object"):
        read_execution_manifest(path)


def test_missing_manifest_honours_required_without_creating_a_file(tmp_path):
    path = tmp_path / "execution.json"

    assert read_execution_manifest(path, required=False) is None
    assert not path.exists()

    with pytest.raises(ExecutionManifestError, match="execution.json is missing"):
        read_execution_manifest(path, required=True)
    assert not path.exists()
