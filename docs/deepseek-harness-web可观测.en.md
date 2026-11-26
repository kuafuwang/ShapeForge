[English](deepseek-harness-web可观测.en.md) | [简体中文](deepseek-harness-web可观测.md)

# Web observability of DeepSeek Harness

## What this page is about

This page records how the web page of another project, DeepSeek Harness, sees one session. It is not this repository's board.

This repository's board is still `observe` reading directories under `runs/`. Live updates use its own SSE (`/api/v2/stream`) plus turn polling. It does not have their reused WebSocket.

Fact baseline: the content below was checked against the local checkout `/Users/kuafu/workspace/deepseek-harness` at `687f282e86` (2026-10-17, `dsh` 0.2.1-rc.2). That checkout is not in this repository. The browser entry is `apps/web`. `packages/web/web` is search and fetch. It has no page event channel.

## Architecture

The page is opened over HTTP. Events travel on one WebSocket, not SSE.

| Channel | Path | Role |
| --- | --- | --- |
| Page | `GET /` | A static page. Default `127.0.0.1:3080`. Host and port can be changed by configuration. Binding `0.0.0.0` / `::` is refused |
| Live | WebSocket `/api/remote.mux` | One physical connection, with several logical streams multiplexed on it |
| Unary call | `POST /api/<namespace>/<method>` | Paging earlier history goes here, not over the WebSocket |

### Authentication and origin check

The start URL carries `?token=`. After the check passes, a `dsh-auth-*` cookie is set, then a 303 goes to the page. Later WebSocket and `POST /api` rely on that cookie. The request also has to pass Host / Origin: loopback, the listen address itself, or a trusted host in the configuration. `sec-fetch-site: cross-site` is refused.

### One event from disk to the screen

The path of a session event that has already been written to disk is:

1. The agent loop `session.append` writes the session log.
2. After the log commits, it emits `session/event`.
3. If this session's `follow` matches `session.id`, it `yield`s this event.
4. The gateway writes the frame into `/api/remote.mux`.
5. The journal stream in the browser collects it as `append`, and the session window `appendLive`s.
6. Conversation assembly subscribes to this window. `useSyncExternalStore` notifies only the nodes that changed.

```mermaid
sequenceDiagram
    participant AgentLoop as agent 循环
    participant Log as 会话日志
    participant Follow as follow 流
    participant Mux as WebSocket /api/remote.mux
    participant Web as 浏览器
    AgentLoop->>Log: session.append
    Log-->>AgentLoop: 提交完成
    AgentLoop->>Follow: 发出 session/event
    Follow->>Mux: session.id 匹配则 yield
    Mux->>Web: 写入帧
    Web->>Web: journal stream 收成 append，appendLive 更新窗口
    Web->>Web: useSyncExternalStore 只通知变更节点
```

Streaming tokens that have not been written to disk do not enter the log. The loop sends `agent/assistant-stream`. The same `follow` also sends a `{type:'assistant-stream'}` frame.

### The follow stream and reconnect after a drop

Each `follow` follows only one session address. The first frame is a snapshot of the current tail window (header, cursor, one page of records, `hasMore`, the projection, and the assistant baseline). After that, durable events arrive incrementally by `seq`. Assistant streaming frames do not occupy `seq`. The whole page also has one `$events` stream for the session list. The client then splits it by `sessionId`.

Opening again after a drop does not resume from the last `seq`: the `follow` request has no resume cursor. On reconnect it reads the current log, sends one new tail-window frame, and the client replaces the whole window. Events that fall inside this tail window are therefore filled in. Earlier ones rely on `hasMore` and page backward with HTTP `session.page`. Pages that had already been paged in earlier are cleared by this replacement. Consecutive missed heartbeats disconnect. Reconnect backoff starts at at most 500 milliseconds, multiplies by 2, and caps at 10000 milliseconds.

| Scene | Behavior |
| --- | --- |
| First open | Pull the tail-window snapshot |
| Switch back to a session that is already open | Do not request again |
| Reconnect after a drop | Replace the whole window. Do not resume from `seq` |
| Earlier history is needed | HTTP `session.page` pages backward by `hasMore` |
| The window revision did not change | The subscriber returns directly |

## Data structures

Persistence is one directory per session. The current-generation file is `session.v4.jsonl`, which can be compressed further to `.zstd`. The first line is the header. Each later line is one object.

Header: `{ type:'session', version, id, createdAt, isSeeded, delegationDepth, cwd?, parentSession?, origin?, agentPreset? }`.

Event envelope: `{ type, seq, time, data, ignorable?, surfaceOp?, sourceEventSeqs? }`.

`data` that the page cares about:

| Event | What the page uses it to see |
| --- | --- |
| `turn/start`, `turn/end` | The boundary of one turn. End reasons include `completed`, `aborted`, `blocked`, `error`, `max-tokens`, `interrupted`, `forked` |
| `step/start`, `step/end` | One step inside a turn |
| `user/message`, `assistant/message` | Conversation body. An assistant item carries `message`, a compressed `stream`, optional `usage`, and `interrupted` |
| `assistant/attempt` | Failure, retry, and cancellation: an attempt that did not reach the screen |
| `tool/call`, `tool/result` | Tool name, the model's original argument string, the result, `isError`, `error` |
| `request/header` | This request chain's `provider`, `model`, and tool list |
| `llm/retry`, `llm/retry-started` | Transport retry and the failure reason |
| `compaction/start`, `summary`, `end`, `prune` | Compaction. The summary has the model and a token estimate |

`assistant/live-chunk` lives only in the browser window. It is not written to the log.

The browser does not store a second message document. Both the Chat page and the trace page project from events. The shell puts only a draft and the current view in `localStorage` at `dsh.conversation.<sessionId>`.

### Shapes that come out of the projection

| Object | Fields related to observability |
| --- | --- |
| User message | `seq`, `time`, `content`, `source` |
| Assistant message | `turn`, `step`, `blocks` (`text` / `reasoning` / `tool-call`), `usage`, `interrupted` |
| Tool | In progress it is `preparing` or `start`. The result is `content`, `isError`, `error`, `meta`, and child calls |
| One turn | Position, status, steps. The footer has a token total. The process bar has message count, tool count, and sub-agent count |
| Trace | System prompt, nodes, assistant, tools, request headers, compaction, turn end. A cell also has input / output / cache / think |

### Things that do not enter the picture

- The thinking signature stays in the log's `replayState`. The projection copies only `reasoning.text`.
- Streaming tool-argument deltas do not enter the assistant block. They go to the tool node. A process-line summary is cut at 160 graphemes.
- JSON display is truncated past 20000 characters.
- An `AUTH` error keeps only the error code on the page. The message is cleared.
- Redaction of user text changes only the drawing. The node still holds the original text. The log itself is not redacted.
- The session structure has no money amount. Tokens are in `usage`. The model name is in `request/header` and in the assistant message's `source`.

## Dynamic updates

Streaming output does not redraw the whole page on every token.

- Except for `usage` and `finish`, assistant deltas are published on animation frames. Assembly nests `requestAnimationFrame` 3 times before flushing. There is no millisecond throttle.
- After a flush, only dirty nodes are published. An unchanged reference is skipped. An unchanged order keeps the original array. Each row subscribes only to its own key.
- Markdown is parsed incrementally. Blocks that are already frozen stay. Only the tail is redrawn.
- Tool-argument deltas use the same three-frame batching. `tool/call` and `tool/result` flush immediately and cancel a frame that has not flushed yet. In progress and the result land on the same `tool-call` node. The message list is not reordered.

### Lists and folding

| List | Approach |
| --- | --- |
| Messages | There is no virtual list. Everything already loaded is drawn. The first screen and "load earlier" share one window: at least 50 user/assistant items, and at least 2 turns, with a hard cap of 500 items. What was paged in stays in the window. It is not trimmed |
| Turn rail | A virtual list is used when there are at least 2 items. A question preview is 50 characters. An answer preview is 120 characters |
| Session list | There is no virtual list. Each group defaults to 5 rows, and one more expand adds 5. The automatic watermark is at most 50 |

Reconnect replaces the whole window with the tail page. It does not fill a gap. If the window's revision did not change, the subscriber returns directly. Switching back to a session that is already open does not request again. Only the first open pulls the tail page.

A large tool output is folded by default and drawn only when opened. Line caps after expand: read 8, search 8, diff 9. Past that, the head and the tail each keep half and the middle is collapsed. A terminal expanded inside the conversation does not collapse the middle. Unknown JSON is folded by default and truncated past 20000 characters after expand.

## What to look at

What opens by default is the "conversation" page. The left column is the session list, the middle is the conversation and the input, and the right column is collapsed by default. After the right column expands it is guide, files, and terminal. It is not a turn inspector. Tool detail is opened on that row inside the conversation, not in the right column. "Inspect" is what jumps to the trace page.

The web default is "detailed," and "collapse after the answer ends."

| What a person wants to see | On the page |
| --- | --- |
| Generating now | A status at the end, "DeepSeek is working, elapsed …". The input button becomes stop. Tools and thinking of the current turn are laid out. They are not collapsed into a group |
| Body | Markdown. After it is finalized it stays outside the fold |
| Thinking | A heading "Thinking," folded by default. When detailed mode is collapsed, the first line shows |
| Tool | One line: icon, name, summary, folded by default. On failure the summary is replaced by the first line of the error |
| Normal end | Collapsed into one line "Completed, elapsed …". Steps are visible only when opened |
| User cancel | The process header becomes "Stopped." "Stopped" is written again at the end of the truncated body. A failure row is not drawn |
| Transport retry | One line in the conversation, "Retrying / waiting to retry (n/m)." The reason is folded in `<details>` by default |
| This turn failed | One line in the conversation, "This turn failed," with a message and an optional error code |
| Output hit the cap | A warning line in the same place. It is not treated as a failure |
| Tokens | A pill above the input bar. The breakdown appears only when opened. Each turn's tail also has "consumed." There is no money amount |
| Context occupancy | A ring on the input bar. The split into system, tools, and messages appears only when opened |
| Quota exhausted | A full-screen overlay. It does not enter the conversation |

Deliberately not drawn into the conversation stream: the system prompt, ordinary context, and a command named `permission`. The system prompt has its own page only after a request is selected on the trace page. Earlier completed turns are folded behind "Completed." Only settings can change how detailed the work steps are, when they collapse, and performance and usage.

The trace is another page in the top bar. It is not open by default. Most of the plugin market and the settings page has nothing to do with turn observability. Session Log is only an upload switch in settings. The conversation does not display the log.

## This page does not change this repository's board

This repository's board is still `observe` reading run directories. Live updates are one-way SSE plus turn polling, not their multiplexed WebSocket. The above is DeepSeek Harness's web approach at `687f282e86`.
