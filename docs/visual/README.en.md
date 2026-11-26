[English](README.en.md) | [简体中文](README.md)

# ShapeForge documentation viewer

This is an offline documentation reader. It follows the category home, reading page, and Mermaid display of `tx82_planner/docs/doc_visual`, but the data is generated from the current Markdown in this repository.

Open `index.html` directly in a browser. You can also use the system static server:

```bash
uv run python -m http.server --directory docs/visual 8000
```

Then open `http://127.0.0.1:8000/`. No npm dependencies are required, no CDN is requested, and no model or GPU is called.

## Pages

- `index.html`: categories, full-text search, and reading paths by role;
- `reader.html?doc=<repository-relative path>`: table of contents, body, in-document find, source-file link, and Mermaid. The body has no maximum width and stretches with the viewport. Font size can be adjusted between 12 and 24px. The left and right sidebars can be hidden or shown independently, and the choice is stored on this machine;
- `assets/`: page styles and interaction for this project;
- `data/`: document data and fingerprints produced by the builder;
- `vendor/`: local front-end libraries, loaded without a network.

## Rebuild after editing documents

```bash
uv run python scripts/build_doc_visual.py
uv run python scripts/build_doc_visual.py --check
```

The builder scans project-entry Markdown, `docs/**/*.md` (excluding this directory), the backend wiki, and the explanatory docs under tests, backends, and targets. `docs/visual/README.md` is not indexed, so the generator does not treat itself as input.

`data/docs.js` and `data/manifest.json` are generated artifacts. Do not edit them by hand. `--check` only compares whether the content matches and does not write files. `tests/shared/test_doc_visual.py` uses it to prevent a missed rebuild.

## Offline use and links

- The reader renders Markdown with `marked`, sanitizes HTML with `DOMPurify`, and renders diagrams with `Mermaid`;
- Document bodies are embedded in `data/docs.js` and do not use `fetch()`, so `file://` works;
- Links that point at other Markdown are rewritten to `reader.html?doc=...`;
- Links that point at PDF, images, JSON, or source are resolved from the source document's directory;
- External HTTP links still point at the original address. Clicking them needs a network, but the page itself does not depend on them.

## Third-party libraries

- `vendor/marked.umd.js`: marked, MIT;
- `vendor/purify.min.js`: DOMPurify, Apache-2.0 / MPL-2.0;
- `vendor/mermaid.min.js`: Mermaid, MIT.

The matching licenses are in `vendor/LICENSE-*.txt`. When upgrading, replace the library file of the same name and its license, then run the page tests. The repository has no npm build step.
