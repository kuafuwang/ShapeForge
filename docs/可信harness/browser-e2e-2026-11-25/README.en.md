[English](README.en.md) | [简体中文](README.md)

# Real-browser E2E: Edge layout, click, focus, and automatic reconnect (2026-11-25)

## Conclusion

**Passed.** Automated E2E used real Microsoft Edge **158.0.4370.33** (Chromium, headless) and a real Uvicorn/ASGI observe service. `safaridriver --enable` was not run, Safari settings were not changed, and there were no model or GPU calls.

This round is new automated browser evidence. It does not rewrite the existing Safari/Edge human-window acceptance in [Observability](../../架构/可观测.md). Safari was not run this round, and Chrome stable is not installed, so this cannot be written as a Safari/Chrome automation pass.

## What was actually accepted

### Real layout and clicks

At five widths, **1280, 760, 620, 480, and 320 px**:

- `scrollWidth <= innerWidth`, with no full-page horizontal overflow;
- header and main do not overlap, and the detail main column fills the width;
- clicking the `e2e/one` run row navigates the URL into that run, and the detail loads asynchronously to completion;
- `#runs-toggle`, `#detail-toggle`, and `#side-toggle` really collapse and expand, and stay in sync with `aria-expanded`.

Per-width screenshots: `layout-1280.png`, `layout-760.png`, `layout-620.png`, `layout-480.png`, `layout-320.png`.

### Real focus

- After clicking `#search-open`, the real `document.activeElement` is `#search-input`;
- Shift+Tab moves to `#search-close`, Tab returns to the input, and Escape closes the dialog and returns focus to `#search-open`;
- the run table has exactly one `tabindex=0`; ArrowDown from the first row `e2e/two` moves to `e2e/one`, and the visible focus outline is `solid 2px`.

### Real disconnect and reconnect

The test stopped and restarted the real service on the same port, keeping the browser page, URL, and derived index. Only the native EventSource was observed. `close()` was not called, and no reconnect callback was forged:

| Metric | Result |
| --- | --- |
| EventSource constructor | 1 |
| open events | 2 |
| error events | 1 |
| final readyState | 1 (`OPEN`) |
| detail GET for the same revision after reconnect | 0 |
| change frames for the new revision | 1 |
| detail GET triggered by the new revision | 1 |
| duplicate run rows after the update | 0 (still exactly 1 row) |
| page navigation | did not occur; URL unchanged |

After reconnect, a published `spent_usd: 0.20 → 0.35` really updated `#detail-budget`. The same snapshot may be repeated once on a new connection; that is the server's per-connection baseline. The assertion is that **there is no duplicate revision-driven detail request or DOM row**, not that the reconnect snapshot itself is forbidden.

## Security and expected network events

The real ASGI guard **allows only GET; HEAD is also rejected**. The four negative cases `HEAD /api/budget/reset`, `HEAD /api/stop`, `POST /api/budget/reset`, and `POST /api/stop` all return 403. Controls for adding budget, stopping, deleting, saving settings, and review/promote were not clicked, and search, hmz, paid review, and GPU were not started.

Only two expected network events are classified. Any other console or page error is a failure:

1. a 404 for `/favicon.ico`, unrelated to the flow under test;
2. `ERR_INCOMPLETE_CHUNKED_ENCODING` on `/api/v2/stream` caused by the intentional service stop, which is this round's real disconnect condition. Accept only the exact stream URL, the exact text, and exactly once. Each console error records `restartWindow` at capture time. The same error before the stop, and after reconnect is confirmed, is not accepted.

Real navigation counts before and after restart are both 4 (initial load and normal pushState), with no extra navigation. The final result is `console_errors=[]` and `page_errors=[]`. Per-item results are in [evidence.json](evidence.json).

## Rerun

```bash
TAIC_BROWSER_E2E=1 \
NODE_PATH=/tmp/shapeforge-browser-e2e/node_modules \
TAIC_BROWSER_E2E_EVIDENCE_DIR="$PWD/docs/可信harness/browser-e2e-2026-11-25" \
uv run pytest -q -n 0 tests/shared/test_observe_browser_e2e.py
```

`playwright-core` is installed only under `/tmp/shapeforge-browser-e2e`. It does not enter project dependencies or the system Python. The test entry is `tests/shared/test_observe_browser_e2e.py`, the real service and read-only guard are in `tests/support/observe_e2e_server.py`, and the browser driver is `tests/support/observe_e2e.js`.

When `TAIC_BROWSER_E2E=1` is unset, that environment-specific node skips explicitly. This run actually executed **1 passed / 27.73s**; the pass is not produced by a skip. An independent read-only review already returned `done=true` ([review.json](review.json)).
