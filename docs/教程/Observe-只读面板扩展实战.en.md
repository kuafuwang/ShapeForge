[English](Observe-只读面板扩展实战.en.md) | [简体中文](Observe-只读面板扩展实战.md)

# Extend Observe with a read-only execution panel

This lab implements a small but complete extension: expose an existing `execution.json` through the dashboard's raw debugging panel so you can see whether a run used local or remote evaluation. It covers the query, cache stamp, HTTP route, page link, missing input, and tests.

The exercise deliberately requires **no index table, model call, GPU, or publication change**. It is read-only, and `evaluation=local` does not mean `publication_allowed=true`.

Read [Observability](../架构/可观测.en.md) and the original-versus-derived discussion in [Data layer](../架构/数据层.en.md). To create a temporary run, use the [offline lab](离线系统演练.en.md).

## 1. Bound the change before coding

`observe/query.py::RAW_KEYS` currently allows three raw files:

```python
RAW_KEYS = {"state": "state.json", "result": "result.json", "confirm": "confirm_report.json"}
```

`raw_panel()` already selects a file through that allowlist, computes a panel stamp, and calls `detail._load()`. `observe/app.py::api_v2_run_raw` already exposes:

```text
GET /api/v2/runs/{run_id}/raw?key=state|result|confirm
```

The new contract is deliberately small:

```text
GET /api/v2/runs/{run_id}/raw?key=execution
→ return execution.json, its path, and a stamp
→ a matching stamp short-circuits
→ an unknown key or run returns 404
→ an old run without the file does not invent a placement
```

Do not add a second `/execute` API, copy these fields into SQLite or the summary, treat requested configuration as observed identity, infer local from a missing file, add control buttons, or present raw JSON as publication approval.

## 2. Locate the authoritative fact

`taic/orchestrator.py` writes `execution.json` at start and resume boundaries. A simplified local document is:

```json
{
  "schema_version": 1,
  "evaluation": "local",
  "transport": "",
  "publishable_site_ids": ["local"],
  "publishable_epochs": null,
  "observed": {}
}
```

Fields vary by execution mode. Remote runs also carry observed evaluator identity and workspace information. Local `transport` may be empty, and `publishable_site_ids` is an allowlist, not another name for this run's placement. After a result, `observed` records actual evaluator identity. Use current code and a concrete run rather than treating this example as a universal schema.

[Execution runtime and device extension](../架构/执行运行时与设备扩展.en.md) defines the responsibilities:

- actual placement and transport;
- publication site/epoch allowlists;
- the first observed evaluator identity used for later reconciliation;
- not a replacement for user configuration or publication permission. Even `observed.publication_allowed=true` is an evaluator capability declaration, not proof that this run passed the publication predicate.

The `$LAB_DIR/run/execution.json` from the offline lab is a suitable positive fixture. Do not use real credentials, private addresses, or transcripts as teaching screenshots.

## 3. Step 1: extend only the raw allowlist

```diff
-RAW_KEYS = {"state": "state.json", "result": "result.json", "confirm": "confirm_report.json"}
+RAW_KEYS = {
+    "state": "state.json",
+    "result": "result.json",
+    "confirm": "confirm_report.json",
+    "execution": "execution.json",
+}
```

Update the `raw_panel()` and `api_v2_run_raw()` docstrings to list `state|result|confirm|execution`.

**Why is there no `INDEX_SCHEMA_VERSION` bump?** No SQLite column, table, or ingestion structure changed. The same reader is merely opening another existing run file. The derived index can still be rebuilt, and no second authoritative copy is introduced.

## 4. Step 2: reuse the cache stamp correctly

`raw_panel()` already computes:

```python
current = _panel_stamp(f"raw:{key}", [_file_stamp(path)])
```

The new key automatically gets the kind `raw:execution`, with `(mtime_ns,size)` from `execution.json` as its dependency. It does not accidentally share the `state` cache.

```text
First read              → same=False, doc and a new stamp
Same stamp next time   → same=True, no repeated original document
File replaced or grown → stamp changes and the document is re-read
```

No full-run scan or periodic refresh is needed. `_file_stamp()` only stats; `detail._load()` reads bytes when the response needs content.

A missing or unreadable file is not a new identity. `_file_stamp()` returns `0:0` for missing files or symlinks. `detail._load()` returns `None` for missing, rejected, malformed, or non-object input. An old run without `execution.json` can therefore produce `doc=None`; never fill in `evaluation=local`.

An unknown key or run returns `None` from `raw_panel()`, and the HTTP layer returns 404. This raw route has no integer `limit`, so do not copy another panel's “bad limit gives 400” test.

## 5. Step 3: test behavior before adding UI

Add this focused test to `tests/shared/test_observe_read_paths.py`, reusing its `_use_temp_runs()` and `_rich_run()` helpers:

```python
def test_execution_raw_is_scoped_stamped_and_never_invented(tmp_path, monkeypatch):
    runs = _use_temp_runs(tmp_path, monkeypatch)
    directory = _rich_run(runs)
    path = directory / "execution.json"
    path.write_text(json.dumps({
        "schema_version": 1, "evaluation": "local", "transport": "",
        "publishable_site_ids": ["local"], "publishable_epochs": None, "observed": {},
    }), encoding="utf-8")

    first = query.raw_panel("sem_attention_odd_scale/rich", "execution")
    assert first is not None and first["same"] is False
    assert first["doc"]["evaluation"] == "local"
    assert first["path"].endswith("execution.json")

    same = query.raw_panel("sem_attention_odd_scale/rich", "execution", stamp=first["stamp"])
    assert same["same"] is True and "doc" not in same

    # Modify only the temporary fixture, never a real run.
    document = json.loads(path.read_text())
    document["observed"] = {"epoch": "test-only"}
    path.write_text(json.dumps(document), encoding="utf-8")
    moved = query.raw_panel("sem_attention_odd_scale/rich", "execution", stamp=first["stamp"])
    assert moved["same"] is False and moved["doc"]["observed"]["epoch"] == "test-only"

    assert query.raw_panel("sem_attention_odd_scale/rich", "not-a-key") is None
```

Add the old-run/missing-file case and make the absence of inference explicit:

```python
    path.unlink()
    missing = query.raw_panel("sem_attention_odd_scale/rich", "execution")
    assert missing is not None and missing["doc"] is None
```

In an existing `TestClient(app)` test, add:

```python
raw = client.get("/api/v2/runs/sem_attention_odd_scale/rich/raw?key=execution")
assert raw.status_code == 200
assert raw.json()["doc"]["evaluation"] == "local"
assert client.get("/api/v2/runs/sem_attention_odd_scale/rich/raw?key=nope").status_code == 404
```

For HTTP stamp short-circuiting, send a second request with the first response's `stamp`. Assert behavior, not a wall-clock timestamp, temporary absolute path, or database hash.

## 6. Step 4: add an explicit read-only page link

`observe/static/index.html::detailSections()` builds stable detail blocks. After the handoff block, add a debugging section that uses `panelUrl()` to encode the run id:

```javascript
const executionUrl = panelUrl(doc.id, "raw?key=execution");
sections.push({
  key: "execution",
  html: `<details class="fold" data-key="execution" data-fold="execution">` +
    `<summary><span class="fold-title">Execution placement (read-only)</span></summary>` +
    `<div class="panel-body"><p>Original execution.json; publication is not re-evaluated.</p>` +
    `<p><a href="${esc(executionUrl)}" target="_blank" rel="noopener">Open execution.json</a></p></div></details>`,
});
```

Both the object key and `data-key` are `execution`, so local patching and disclosure state remain stable. The page does not copy `evaluation` into the summary and does not request the file until the reader follows the link.

A separate link in another suitable diagnostic view is also fine. Do not mislabel placement as part of a structured-proposal workflow.

## 7. Safety and boundary checks

| Check | Implementation here | Do not shortcut it as |
| --- | --- | --- |
| File selection | One fixed filename in `RAW_KEYS` | Arbitrary paths or `../` in the query |
| Reading | Continue through `detail._load()` / `safe_read` | `Path.read_text()` outside the boundary checks |
| Missing or malformed input | `doc=None`; no default placement | Showing local merely because the file is missing |
| Caching | `raw:execution` and the source-file stamp | Sharing stale state/result content |
| Original content | Local debugging only; no tokens or secrets | Publishing credentials, private addresses, or arbitrary raw text |
| Presentation | Raw, read-only, not a publication verdict | Displaying the evaluation field as publication permission |
| Side effects | No model, GPU, writes, resume, or deletion | Adding execution buttons to make the panel “more useful” |

`execution.json` should not contain raw tokens by contract. Before exposing another file, review whether its fields can include credentials, private addresses, or free-form user text. This allowlist entry is not a general safety proof.

## 8. Validate

```bash
uv run pytest -q -n 0 tests/shared/test_observe_read_paths.py
uv run pytest -q -n 0 tests/shared/test_observe_control.py
uv run pytest -q -m 'not gpu and not llm and not slow'
```

For manual inspection, open the run's read-only placement link:

```text
/api/v2/runs/<url-encoded-run-id>/raw?key=execution
```

With the offline lab, `query.raw_panel()` and `TestClient` cover the behavior without starting a dashboard process.

## 9. When this pattern is no longer enough

| Next requirement | Appropriate approach | Is this example sufficient? |
| --- | --- | --- |
| Show `eval_progress.json` raw | Add another fixed key with tests and a link | Mostly; reconsider its time semantics |
| Show placement for hundreds of runs in a list | Project a defined field at ingestion and use narrow, paged columns | No; do not read raw JSON once per card |
| Add filtering, aggregates, or rates | Write a dedicated query with explicit denominators and unknown handling | No; that needs a panel contract and tests |
| Add SQLite columns or tables | Bump `INDEX_SCHEMA_VERSION`, rebuild, and test the old database | No; this example intentionally avoids migration |
| Stop or resume a run | Use existing control/action interfaces and authorization | Not a read-only extension |
| Change evaluator, identity, or publication semantics | Return to the production contract, identity, evidence, and epoch | Not a UI task |

## 10. Completion checklist

```text
[ ] RAW_KEYS adds only execution.json; docstrings and page text are aligned
[ ] raw:execution changes its stamp when the file changes; same=true short-circuits
[ ] Unknown keys/runs return 404; missing or bad files do not invent local placement
[ ] Query, HTTP, and static entry have fixed tests without modifying real evidence
[ ] No migration, model/GPU call, or publication-semantic expansion
[ ] The safe suite passes and the diff contains only this read-only extension
```

Next, read [How a source edit changes identity](源码修改的身份影响.en.md) to recognize when a larger change touches tasks, prompts, Tracks, or evidence. For the full production path, see [Source guide: follow one candidate](源码导读：追踪一个候选.en.md).
