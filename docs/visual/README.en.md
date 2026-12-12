[English](README.en.md) | [简体中文](README.md)

# ShapeForge documentation viewer

This is an offline documentation reader. It follows the category home, reading page, and Mermaid display of `tx82_planner/docs/doc_visual`, but the data is generated from the current Markdown in this repository.

Open `index.html` directly in a browser. You can also use the system static server:

```bash
uv run python -m http.server --directory docs/visual 8000
```

Then open `http://127.0.0.1:8000/`. No npm dependencies are required, no CDN is requested, and no model or GPU is called.

## Pages

- `index.html`: categories, full-text search, reading paths by role, and the link to the dedicated 3D page;
- `system.html`: the dedicated 3D system atlas with nine guided scenes, 59 plain-language chapters, and 16 mechanism animations;
- `reader.html?doc=<repository-relative path>`: table of contents, body, in-document find, source-file link, and Mermaid. The body has no maximum width and stretches with the viewport. Font size can be adjusted between 12 and 24px. The left and right sidebars can be hidden or shown independently, and the choice is stored on this machine;
- `assets/`: page styles and interaction for this project;
- `data/`: document data and fingerprints produced by the builder;
- `vendor/`: local front-end libraries, loaded without a network.

## Guided reading flows

Home-page entries open a sequence, and the reader can switch among the flows that contain the current document, rather than leaving you in an isolated page. The reader sidebar lists every step and the current position, and the bottom navigation moves to the previous or next document. Free reading remains available. Eight flows are available in order: new agents (`agent`, 5 docs), kernel authors (`kernel`, 5), task authors (`author`, 4), independent reviewers (`reviewer`, 4), the Prompt/LLM workflow (`prompt`, 5), debugging (`debug`, 4), offline learning and extension (`extend`, 4), and backend/target/Track integration (`integrate`, 4). They match the [goal directory in agent-skills](../agent-skills.en.md) one for one; the six work goals in the root README lead to `author`, `kernel`, `reviewer`, `integrate`, `extend`, and `debug` respectively.

The table of contents highlights the current section while scrolling, a top bar shows page progress, and a back-to-top button appears after longer reads. Flows are defined by `readingFlows` in `assets/common.js`; every document ID in a new flow must exist in the generated index.

## Rebuild after editing documents

```bash
uv run python scripts/build_doc_visual.py
uv run python scripts/build_doc_visual.py --check
```

The builder scans project-entry Markdown, `docs/**/*.md` (excluding this directory), the backend wiki, and the explanatory docs under tests, backends, and targets. It then recursively adds repository-local Markdown reached through relative links, URL-encoded paths, HTML `href`, and Mermaid `click`. This maintenance page is included only when another document explicitly links to it. Outside paths, external URLs, and non-Markdown resources are not indexed.

`data/docs.js` and `data/manifest.json` are generated artifacts. Do not edit them by hand. `--check` only compares whether the content matches and does not write files. `tests/shared/test_doc_visual.py` uses it to prevent a missed rebuild.

## Interactive 3D system scenes

The dedicated `system.html` page uses local Three.js/WebGL to show solid nodes, curved links, and moving packets. The home page only links to it and does not load Three.js. Both pages use fluid widths with responsive gutters and no 1440px cap. Nodes are domain objects rather than interchangeable cubes: OpSpec/reports are fielded documents, candidates are chips, the Harness is a scanning gate, Varlen uses colored sequence blocks and poison padding, evidence is a digest seal, timing uses clocks, committees use people and ledgers, and the NPU is an offline sandbox labeled SIM:

- **Production pipeline**: OpSpec → candidate → Harness evaluation → evidence → fresh confirmation → publication predicate;
- **Five evaluation gates**: compile, ABI, safety, numerical correctness, interleaved timing, and the EvalReport;
- **Varlen runtime shapes**: cu_seqlens, resolved shapes, the Host Program, L2 capacity, and valid outputs;
- **Evidence identity**: candidate bytes, canonical bundle, ExecutionGeometry, artifact set, evaluation environment, and publication identity;
- **Search and recovery**: two committees, hmz sessions, ledger/checkpoints, budget, search best, and fresh confirmation;
- **Prompt assembly**: OpSpec/ABI, frozen guidance, historical feedback, and overlays form a SessionBrief and then TASK.md before the Agent and outer evaluation feed the next session;
- **Remote trust boundary**: the untrusted authoring zone, control-host outbox, trusted worker, signed result, and replay verification;
- **Shape dispatch**: ShapePlanner, specialized variants, exact one-of-N dispatch, an independent fallback, and the two speedup metrics;
- **NPU simulation boundary**: offline tensors, a protocol fixture, ArtifactBundle, simulated reports, and NPU-P0 blocked.

`STORYBOOK` in `assets/system3d.js` gives every step a real-world analogy and a mechanism type. `assets/system3d-webgl.js` uses that metadata to build the current chapter's sealing, scanning, binding, dispatch, packing, timing, signing, or replay animation. These visuals explain the existing protocol; they are not a second system specification. Adding or removing a step requires matching narration and mechanism metadata, and scene validation rejects missing entries.

The guided camera follows the current chapter by default. Previous/next, step cards, and the timeline all seek directly. Dragging or pressing an arrow key switches to free camera; select “Guided camera” to resume following. Use the wheel or `+`/`-` to zoom, Space to pause/resume, or select a node to open its authoritative document. Every step has both a technical caption and a plain-language analogy, so the explanation does not depend on animation. `prefers-reduced-motion` disables autoplay by default, a local Canvas projection remains available when WebGL cannot start, and the textual steps are always present.

## Offline use and links

- The reader renders Markdown with `marked`, sanitizes HTML with `DOMPurify`, and renders diagrams with `Mermaid`;
- Document bodies are embedded in `data/docs.js` and do not use `fetch()`, so `file://` works;
- Links that point at other Markdown are rewritten to `reader.html?doc=...`;
- Links that point at PDF, images, JSON, or source are resolved from the source document's directory;
- External HTTP links still point at the original address. Clicking them needs a network, but the page itself does not depend on them.

## Third-party libraries

- `vendor/marked.umd.js`: marked, MIT;
- `vendor/purify.min.js`: DOMPurify, Apache-2.0 / MPL-2.0;
- `vendor/mermaid.min.js`: Mermaid, MIT;
- `vendor/three.min.js`: Three.js r160, MIT. The 3D scene needs no modules beyond the vendored WebGL library.

The matching licenses are in `vendor/LICENSE-*.txt`. When upgrading, replace the library file of the same name and its license, then run the page tests. The repository has no npm build step.
