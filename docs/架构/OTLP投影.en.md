[English](OTLP投影.en.md) | [简体中文](OTLP投影.md)

# When you ask, turn one search's session log into a record other tools can read

You name one search directory. The command reads only that directory's session log and writes a call record in a public standard format. The log file itself stays as it was. Nothing runs this command unless you do. The board does not run it for you.

Three sentences are enough. Export happens only when someone runs the command. What goes out is the session name, the model, the token counts, and whether the session failed. Dollars, message text, and the published speedup stay in the original files. The published number is still recomputed by `conclusion_of_run`.

| Word | What it means here |
| --- | --- |
| Session log | `transcript.jsonl` in the run directory. The search appends one record per line |
| Call record | One segment in the exported file. The standard calls it a span. It has a start, an end, a success or failure, and named fields |
| OTLP | The file format of that call record. This command writes it as JSON text |
| OpenTelemetry | The public standard for how a program records what it did. OTLP is the format it uses to send those records |
| Field-name rules | The part of the standard that says which key holds the model name and which keys hold token counts. This command uses the generative-AI section, version v0.1.0, called GenAI v0.1.0 below |

| Who | What they do | What they can ignore |
| --- | --- | --- |
| Someone handing records to an outside observability tool | Run the command below on one run and give that tool the output | No search setting and no board change |
| Someone who only uses this repository's board | Nothing | The board does not start reading this standard on its own |
| The search process | Keep writing the session log as it does now | It does not need to know OTLP |

The command already runs. The implementation is `taic/otel_export.py`. Field names are pinned to GenAI v0.1.0. Those names can still change upstream. A rename means changing the exporter again. It does not follow along by itself.

Check two things. On a directory that already has `transcript.jsonl`, the command's standard output is JSON that contains a call record named `invoke_agent`, and the bytes of that log file are unchanged. If the directory is missing, or the log is missing, the command exits 5 and creates no file.

## One command puts JSON on the screen or in a file outside the run

Both commands below only read the log. The first prints JSON on the screen and prints the counts on standard error. The second writes the JSON to the path you name.

```bash
uv run python -m taic.cli otel runs/<target>/<run>
uv run python -m taic.cli otel runs/<target>/<run> --out /tmp/trace.json
```

If `--out` points inside the run directory, the command refuses to write. A line that cannot be parsed increments `dropped_lines` in the summary, and the command continues. A line with no standard field to write increments `unconverted`, and the command continues. Neither case fails the command.

The left side of the picture is what a search leaves behind anyway. The right side appears only after you run the command, and it is not written back into the run directory.

```mermaid
flowchart LR
  S["search process<br/>writes the run directory only"] --> T["session log<br/>transcript.jsonl"]
  T --> B["board and taic query"]
  F["confirmation reports"] --> P["conclusion_of_run<br/>published speedup"]
  T --> O["taic otel<br/>reads only when you run it"]
  O --> J["OTLP JSON<br/>the screen, or a file outside the run"]
```

## OpenTelemetry says what to record; OTLP says how that record is written as a file

OpenTelemetry says how a program records what it did. The records come in three kinds: how one call sits inside another (a trace), a set of numbers (metrics), and a line of text (a log). It also names the fields. That naming is the semantic conventions. OTLP only encodes those records as bytes in a file or on the network. Jaeger, Prometheus, Grafana, and commercial systems accept those bytes and then store and draw them themselves. The standard does not ship a page.

This command writes a trace only. It writes no metrics and no logs.

```mermaid
flowchart LR
  N["field-name rules<br/>which key holds the model and the tokens"] --> G["the records<br/>traces, metrics, logs"]
  G --> P["OTLP<br/>how a record becomes a file"]
  P --> BE["outside tools<br/>store and display on their own"]
```

One search is one trace in the file. Each segment of that trace is a call record. Segments of one trace share a `traceId`. Each segment has its own `spanId`. A child segment points at its parent's `spanId`.

The next table is for someone checking the bytes. Some integers must be strings. That is the OTLP JSON rule, not a rule invented here.

| What you see in the file | What it means |
| --- | --- |
| `traceId` | 32 hex characters. Computed from this run's directory path. The same directory exports the same value again |
| `spanId` | 16 hex characters. Identifies one call record |
| `startTimeUnixNano`, `endTimeUnixNano` | Start and end, as decimal integer strings, in nanoseconds |
| `{"intValue": "11"}` | The integer 11. OTLP JSON writes integers as strings |
| `kind` of 1 | This segment happened inside this process |
| `kind` of 3 | This segment is a request this process sent outward |
| `status.code` of 1 | Success |
| `status.code` of 2 | Failure |

The file also names its source. `service.name` is `shapeforge`. The library that chose these fields is `taic.otel_export`, version `genai-0.1.0`.

## An agent session becomes invoke_agent, and a chat becomes chat

GenAI v0.1.0 names three operations that this log can fill: one agent session (`invoke_agent`), one chat completion (`chat`), and one tool execution (`execute_tool`). The rules also cover retrieval, embeddings, planning, MCP, A2A, and metrics. The log has none of those, and the export does not invent them. The rules have no field for dollars.

The picture is what happens to one line.

```mermaid
flowchart TD
  L["one session-log line"] --> OK{"does it parse as one record?"}
  OK -->|no| DROP["skip it, count dropped_lines"]
  OK -->|yes| EV{"what is this line"}
  EV -->|one agent session| AG["write invoke_agent"]
  EV -->|one chat| CH["write chat"]
  CH --> TOOL{"does the reply name a tool?"}
  TOOL -->|yes| EX["also write execute_tool"]
  TOOL -->|no| NONE["no tool segment"]
  EV -->|an error whose label matches a segment| MARK["mark that segment failed"]
  EV -->|anything else| LEFT["keep the original line, count unconverted"]
```

One search looks like this in the file. The outer segment only groups the others from the same run. It carries no GenAI fields.

```mermaid
flowchart TD
  ROOT["outer segment<br/>named after the run directory"] --> AG["one agent session<br/>invoke_agent"]
  ROOT --> CH["one chat<br/>chat"]
  CH --> EX["one tool<br/>execute_tool<br/>only when the reply names a tool"]
```

The table lines up a log line with the fields written into the file. The key names are the GenAI v0.1.0 names.

| A line in the log | Written as | What goes into the fields |
| --- | --- | --- |
| A session whose `event` is `agent` | An in-process `invoke_agent`, named with the session label | Session name, provider and model when the line has them, token counts above 0. If the outcome is `agent_failed`, `provider_failed`, `agent_no_submission`, or `cost_incomplete`, the segment is a failure and the failure type is that outcome |
| A chat whose `event` is `chat` | An outward `chat`, named with the model | Model name, provider when the line has it, tokens split from `usage`, finish reason |
| A chat line that kept its reply, and the reply names a tool | An `execute_tool` under that chat | The tool name only |
| An `error` with the same label, after that record | No new segment | Marks the existing segment failed. An integer `status` becomes the failure type. Otherwise the failure type is `error` |

Tokens on a session line follow the log's own keys. `input` is written as input tokens, `output` as output tokens, and `cache_read` and `cache_write` as the matching cache counts. That `input` is the uncached input this repository already bills. The export does not add the cache counts to it. A chat line is the other way around: input tokens are the whole prompt, the sum of cache hit, cache miss, and cache write, and the cache fields are the split of that total. A count of 0 is left out.

The times are laid out by the exporter. They are not a clock the session recorded. The start is the log file's modification time. A chat line uses its own `seconds` as the duration, at least 1 millisecond. A session line has no duration, so it takes 1 millisecond and the next line starts after it. The start and end in the file are then legal numbers.

## The current log can fill the model and the tokens, not the message text or the published number

A production search log is mostly one agent session per line. A line has a session label, a provider, a model, four token counts, and an outcome. That is enough to write one `invoke_agent` segment. The table checks the GenAI v0.1.0 fields that apply to this path.

| The standard wants recorded | Is it in the log | Does the export write it |
| --- | --- | --- |
| What kind of operation this is, and the agent's name | The session label | Yes |
| Provider | Present on session lines; usually absent on chat lines | Lowercased when present. A missing chat provider is left missing |
| Model name | Yes | Yes |
| Input, output, cache-read, and cache-write tokens | `tokens` on a session line, or `usage` on a chat line | Only when greater than 0 |
| Finish reason | Only on a chat line | Written as an array when present |
| Failure type | A failure outcome, or an integer status on an error line | Yes. An error line with a matching label updates the existing segment |
| Tool name | Only when a chat line kept its reply and that reply has a tool call | The name only. A production search does not keep reply text, so a tool segment is usually absent |
| Tool arguments and tool results | Possible when the reply text was kept | Not written |
| Input and output message text | By default only a digest and a byte count. The text exists only when keeping it was requested | Not written. The rules mark message text optional, and this export leaves it off |
| Conversation id | There is no separate conversation id | Not written. The rules do not allow `traceId` to stand in for one |
| A real start clock | A chat line has a duration only. A session line has none | The file modification time, then each segment follows the last. See the previous section |
| Metrics and logs | No | Not written. This command writes a trace only |
| Retrieval, embeddings, MCP, A2A | Not in the log | Not written |

The picture splits what leaves from what stays. The left side is for an outside tool. The right side is still what this repository's board and publication check use.

```mermaid
flowchart LR
  TR["session log"] --> OUT["sent out<br/>name, provider, model, tokens, failure"]
  TR --> STAY["kept here<br/>dollars, committee, self-checks, message text, published numbers"]
  OUT --> BE["outside observability tool"]
  STAY --> BOARD["board and conclusion_of_run"]
```

An outside tool can tell that this was one agent session, which model it used, and how many tokens it spent. It does not see message text, the arguments of each tool call, a real timeline, metrics, or a conversation id. The tool-call count inside one hmz session lives only in a diagnostics count. The export does not read that count, because a tool segment is legal only when it has a tool name.

The standard has no field for the facts below, so they stay where they are:

| Fact | Stays in |
| --- | --- |
| What the session cost in dollars, and the ledger total | The session log and `ledger.json` |
| Committee, self-check counts, feedback summary | The session line, plus `self_checks.jsonl` and `feedback.jsonl` |
| Resume, retry, warning, provider retry | The original line. `unconverted` in the summary counts them |
| Candidate identity, confirmation reports, published speedup | `candidates/` and `confirmations/`. Published speedup is recomputed by `conclusion_of_run` |

An outside tool can draw the model and the tokens. It does not replace the board, and a number in the file is not a published result.
