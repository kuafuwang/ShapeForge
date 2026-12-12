# Backends

A backend is a language and a runtime. It is not a chip.

| concept | what it is | where it lives |
| --- | --- | --- |
| backend | a language plus a runtime, implemented against a protocol | `backends/<id>/` (`backend.toml`, skill notes, wiki) |
| target | one chip: names its backend and holds what was measured on that chip | `targets/<id>/target.toml` |

`metal` is the Apple GPU path: Metal Shading Language, the skill notes, and Apple's PDFs. Chip measurements do not live here.

A Track is a versioned candidate-delivery mechanism, not another backend or chip. Backend metadata also holds the formal TrackRegistry. `backends/metal/tracks.json` (`schema_version: 2`) registers delivery mechanisms keyed by `(track_id, track_version)`:

- Registered mechanisms: `single_source` (`msl-single`), `candidate_bundle` (`msl-bundle`) and `dsl_source_pipeline` (`tilelang-pipeline`, versions 1-3; `/1` stays `interface_only`, so only `/2`–`/3` are selectable).
- Loading: `tcenv/track/registry.py` loads it as `load_track_registry()`; that default path is the Metal file, so the live registry is currently Metal-specific.
- Version selection: a new run gets the highest selectable version, while a frozen reconstruction, resume or replay asks for the recorded version and a missing version is a typed refusal.
- CLI exposure: `--track` advertises only the track ids the registry reports as available; `resume` parses every registered id and checks the recorded version downstream.

## Adding a new accelerator

A new accelerator is a new directory next to `metal`, copied from `_template`, with its own `backend.toml`. A target under `targets/` then names that backend.

```mermaid
flowchart LR
  tpl["backends/_template"] -->|copy| new["backends/&lt;id&gt;"]
  new --> toml["backend.toml<br/>id + entrypoint"]
  toml --> reg["registry checks<br/>tcenv/backends/registry.py<br/>id and code version"]
  reg -->|ok| tgt["targets/&lt;id&gt;/target.toml<br/>names the backend"]
  tgt -->|active| run["tcenv loads tcenv.backends.&lt;id&gt;.*"]
```

`backend.toml` must name a repository `entrypoint` under `tcenv.backends.`; the registry (`tcenv/backends/registry.py`) checks the id and code version. The protocol itself is `tcenv.backends.base.Backend`. Skills and wiki alone do not make the backend runnable; the entrypoint has to implement the protocol.

The legacy Metal-specific `Contract` and formal-verification interface still live at `tcenv.contract` and `tcenv.verify`; they are not backend-neutral contracts. The backend protocol is `tcenv.backends.base.Backend`, and backend-specific code is imported from `tcenv.backends.<id>.*`.
