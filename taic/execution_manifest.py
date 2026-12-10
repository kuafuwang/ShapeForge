"""Strict reads of a run's ``execution.json`` placement manifest.

The CLI performs the early resume check and the Orchestrator repeats it at the
composition root.  Both use this reader so a missing current-v2 manifest cannot
be accepted by one layer and rejected only after work has started.
"""

from __future__ import annotations

from pathlib import Path

from tcenv.schema import SchemaError, loads_strict


class ExecutionManifestError(ValueError):
    """The recorded execution placement is missing or cannot be trusted."""


def read_execution_manifest(path: Path, *, required: bool = True) -> dict | None:
    """Read and minimally validate ``execution.json`` without recreating it.

    ``required=False`` is reserved for historical pre-manifest run constructors.
    Existing but unreadable or malformed files are always rejected; optional
    compatibility never turns damaged evidence into an absent manifest.

    @param path Manifest path inside the run directory.
    @param required Whether a missing file is an error instead of legacy ``None``.
    @return The parsed manifest, or ``None`` only for an allowed historical miss.
    @raises ExecutionManifestError The required file is missing, unreadable,
        malformed, not an object, or lacks a local/remote evaluation mode.
    """
    path = Path(path)
    try:
        text = path.read_text(encoding="utf-8")
    except FileNotFoundError as exc:
        if not required:
            return None
        raise ExecutionManifestError(
            "execution.json is missing; resume requires the recorded execution placement and evaluator identity; "
            "start a new run instead of reconstructing it"
        ) from exc
    except (OSError, UnicodeError) as exc:
        raise ExecutionManifestError(f"execution.json is unreadable ({exc})") from exc
    try:
        document = loads_strict(text, what="execution.json")
    except SchemaError as exc:
        raise ExecutionManifestError(f"execution.json is unreadable ({exc})") from exc
    if not isinstance(document, dict):
        raise ExecutionManifestError("execution.json must contain an object")
    evaluation = document.get("evaluation")
    if not isinstance(evaluation, str) or evaluation not in {"local", "remote"}:
        raise ExecutionManifestError("execution.json has no valid evaluation mode")
    for field in ("publishable_site_ids", "publishable_epochs"):
        value = document.get(field)
        if value is not None and (
            not isinstance(value, list)
            or any(not isinstance(item, str) or not item for item in value)
        ):
            raise ExecutionManifestError(
                f"execution.json {field} must be null or a list of non-empty strings"
            )
    if "simulated" in document and not isinstance(document["simulated"], bool):
        raise ExecutionManifestError("execution.json simulated must be a boolean when present")
    observed = document.get("observed")
    if observed is not None and not isinstance(observed, dict):
        raise ExecutionManifestError("execution.json observed must be null or an object")
    return document
