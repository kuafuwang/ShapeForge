[English](opencode编排与异常.en.md) | [简体中文](opencode编排与异常.md)

# OpenCode 2.0.32: how one round is orchestrated, and how an interaction failure is closed

## What this page is

This page records another project, the coding agent OpenCode: how it orchestrates one round of conversation, and how it closes when the interaction goes wrong. It is not this repository's search loop.

A reader of this repository only needs to take away four sentences:

- a direct call inside an experiment script is received as a stream;
- there is an (idle) timeout limit;
- when it has not finished, or the body is empty, the whole message is sent again;
- a truncated tool call is not executed.

OpenCode's "continue writing from the interruption", and compressing the whole history into a summary first, were not brought in. The detail is at the end of this page.

Fact baseline: the content below was checked against `/Users/kuafu/workspace/opencode-2.0.32`, package version `2.0.32`. That checkout is not in this repository. The paths, retry counts, and compaction window below are OpenCode's.

## Three layers

OpenCode is a coding-agent framework: the user sends one sentence, the framework calls a model; the model may call a tool again; the tool result returns to the same session, until this round no longer needs the model. One interaction is split into three layers:

| Layer | Directory | Where this layer stops when it is done |
| --- | --- | --- |
| Request | `packages/ai` | Collect the vendor's HTTP / SSE / WebSocket into an event stream. A failure is collected as `AIError`. There is no retry here |
| Loop | `packages/core/src/session/runner` | One model request per step. Tools run in parallel inside the same step. A transient failure, a truncated output, and an overflow compaction stay inside the same step |
| Session | `packages/core/src/session` | The inbox, compaction, and model selection. After a failure it does not automatically switch to the next directory model |

The only finish reasons inside a session are: `stop`, `length`, `tool-calls`, `content-filter`, `error`, `unknown` (`packages/schema/src/llm.ts`). Whether the loop asks again depends on whether there is an unfinished local tool. It does not look at the string `tool-calls` itself.

## How one round goes

The entry is `Session.prompt` in `packages/core/src/session/session.ts`. It prepares attachments first, then puts one user message into the inbox, then `execution.wake`. The same session has only one execution fiber at a time: when it is busy it records the doorbell only once, drains again after the current drain ends, and does not open a second parallel execution (`packages/core/src/session/run-coordinator.ts`).

A message sits only in the inbox at first. `SessionRunner.drain` (`packages/core/src/session/runner/llm.ts`) writes the input that can be promoted as a session message, then enters the loop. The default delivery is `steer`, inserted into the current intent. `queue` is the next round. It is promoted only after this continuation ends. Compaction is inserted in front of an earlier steer at the same boundary.

### Four steps before each request

1. Try automatic compaction first. If it succeeds, switch to a new assistant id and go around again. If it fails, this step is a direct `StepFailedError`, and the main model is not called.
2. `SessionModelRequest.baseTranscript` assembles the system and the messages. History is lowered by `toLLMMessages` into a format the model can see.
3. The `session.context` hook may change system, messages, tools, and `maxTokens`. Unsupported media is replaced with error text. When inline images exceed 25 MiB, they are deleted from old to new down to about 15 MiB.
4. `LLM.stream` compiles the request and sends it. The main loop uses the stream. It is not a side path that folds the stream into one `generate`.

### How the step count increases

`step` starts at 1. A new round of user input sets it back to 1. The outer `while (true)` does `step++` when `runStep` returns "continue". Automatic compaction, a retry, a continuation after a truncated output, and an overflow compaction all stay inside the same `runStep`. They do not increase `step`.

### After the assistant comes back

| Condition | What happens next |
| --- | --- |
| This step has a local tool call, and `toolChoice` is not `"none"` | The outer loop takes another step and hands the tool result to the model |
| `finish` is `length`, and there is still an unfinished local tool | The same as above. It counts as a new step. A half tool is not executed |
| `finish` is `length`, and there is no unfinished tool | Inside the same step, insert one synthetic that asks the remaining work to be split smaller, switch to a new assistant id, and ask again |
| Among the most recent 3 user/assistant messages, every assistant finish is `length` | Stop. The wording is that it is still truncated after two continuations |
| The stream is interrupted after there is already output, and it is judged retryable | This assistant is marked failed. After backoff, insert "continue from where you were interrupted", and switch to a new assistant |
| There is not yet any output, and it is retryable | Send the same assistant and the same message again |
| Overflow, and this compaction succeeds | Start the same step over. Overflow compacts only once inside this step |
| `content-filter` | The assistant is marked failed. This step ends |
| A normal `stop`, and there is no local tool | Return to the inbox. If there is nothing waiting to be promoted, this round ends |

```mermaid
flowchart TD
    A["assistant returns"] --> B{"this step has a local tool call and toolChoice is not none"}
    B -->|yes| C["take another step and hand the tool result to the model"]
    B -->|no| D{"finish is length"}
    D -->|yes and an unfinished local tool remains| C
    D -->|yes and no unfinished tool| E["insert a synthetic in the same step, switch to a new assistant, and ask again"]
    D -->|no| F{"the stream was interrupted and it is retryable"}
    F -->|output already exists| G["mark failed, and after backoff insert continue-from-interruption"]
    F -->|no output at all| H["send the same assistant and the same message again"]
    F -->|no| I{"finish is content-filter"}
    I -->|yes| J["mark the assistant failed and end this step"]
    I -->|no| K["a normal stop and no local tool, return to the inbox"]
```

### The step cap and tool concurrency

There is no process-level step cap. `Agent.Info.steps` is an optional positive integer. A built-in agent does not hard-code it. When `steps: N` is configured, step N still carries the tool definitions (for the cache prefix), but `toolChoice` is set to `"none"`, and one sentence is added that allows only a text summary. If the model still emits a tool call, the execution function returns a tool error and does not continue.

Tools start in parallel inside the same step's stream: every unmanaged `tool-call` forks one fiber. The runner has no concurrency cap. The next request waits for `Fiber.awaitAll`. A managed tool (`providerExecuted`) is accounted by the `tool-result` in the stream. It is not executed locally. When the stream is interrupted, the tool fibers that are still running are interrupted together.

## How the model is handed to this request

Every step resolves the model again. The previous step's model object is not cached.

| Situation | Result |
| --- | --- |
| The session has not selected a model | Use the default model. If there is still none, `ModelNotSelectedError` |
| A model was selected but cannot be found in the current directory | `ModelUnavailableError`. It will not switch to another one that works |
| The variant does not exist | Fail directly. It does not fall back to default |

The thinking tier and the effort come from the variant. They are stacked into the model's settings / headers / body. The runner does not pass a separate parameter on every request. What the session layer explicitly puts into generation on each request is mainly `maxTokens`: clamped between the directory output cap, 1 024, and 256 000, then shrunk by the remaining context space.

Switching models is the explicit `Session.switchModel`. If provider, id, and variant are all unchanged, it returns directly. The next `load` reads the new `session.model`.

After a failure it does not automatically switch to the next directory model. The only nearby thing is a transport downgrade: the WebSocket connection fails, or the same socket drops the exchange 5 times in a row, and this session switches to HTTP until a restart or a move. The same socket rotates once every 55 minutes, and it is closed after 30 minutes idle. What changes is the connection, not the model.

## How errors are classified, and what retries

Classification is `classifyProviderFailure` in `packages/ai/src/provider-error.ts`. The evidence is not prioritized by source: the classifier judges class by class, "context overflow → request body too large → content policy → quota → authentication → rate limit → server → invalid request". Inside each class, an HTTP status, a code / type inside JSON, and a wording regex may each hit on their own. So a 402, a quota code, or quota wording on a 429 lands in `QuotaExceeded` first. It does not land in rate limit first. `x-should-retry` does not take part in classification. It only overrides inside `isRetryable`: `true` forces retryable, `false` forces not retryable.

| Class | Result | Session layer |
| --- | --- | --- |
| Rate limit | `RateLimit` (429, or a rate-limit code / wording; quota wording on a 429 is collected as quota first) | Retry |
| Transient server failure | `ProviderInternal` (408, 409, 5xx, or overload wording when there is no status) | Retry |
| Transport | `Transport`. Not sent, or accepted but the read failed, is retryable. A refusal by the peer is not | Follow the row above |
| The stream never received a terminal state | `InvalidProviderOutput` + `incomplete-stream` | Retry |
| Unrecognized | `UnknownProvider` | Retry. The comment states: an unrecognized shape is treated as a transient failure by default |
| Authentication | `Authentication` (401, 403, or wrong-key wording) | Stop |
| Quota | `QuotaExceeded` (402, or a quota code; only a 429 plus quota wording) | Stop |
| Content policy / refusal | `ContentPolicy` | Stop |
| Invalid request, context overflow, request body too large | `InvalidRequest` | Stop. Overflow takes the compaction path separately |
| Caller deadline | the `Timeout` tag | Stop. This is the media-polling deadline, not an HTTP idle timeout |

### Retry budget

The HTTP layer sends once and stops. There is no LLM `maxRetries` inside `packages/ai`. A retry happens after this round's stream ends, and it is decided by `packages/core/src/session/runner/retry.ts`.

| Item | Value |
| --- | --- |
| After the first request, at most this many more tries | 10 (`Schedule.recurs(10)`) |
| Backoff | 2 seconds, 4 seconds, 8 seconds, then capped at 10 seconds each time |
| Jitter | `Schedule.jittered`, landing at about 0.8 to 1.2 of the nominal interval |
| `Retry-After` | Only for rate limit and server errors. Take the larger of the exponential interval and this header, capped at 15 minutes. The 10-second interval cap does not hold this header down |
| Transport and `code === "Timeout"` | At most 3 more approvals |
| Turn one off | The `session.retry` hook can change `decision.retry` to false |

The idle-timeout defaults: 300 000 milliseconds to wait for response headers, 900 000 milliseconds between SSE chunks (`DEFAULT_HTTP_TIMEOUT_MS` and `DEFAULT_CHUNK_TIMEOUT_MS` in `packages/ai/src/schema/options.ts`). If the whole request's `timeout` is not set, there is no wall clock. The one that separately gets "at most 3 times" is the kind that is `Transport` and `code === "Timeout"`.

### A retry when nothing has been emitted

When there is not yet any text, reasoning, or tool output, a retryable failure reuses the same assistant and sends the same message again. During the wait the error is recorded on `assistant.retry`. The next `step.started` clears error / finish / retry. This one was empty at the time. When the request is assembled, the model does not see this failure.

### A retry after something has already been emitted

A retryable failure after something has already been emitted: the half stays on this assistant and is marked failed. After backoff, a synthetic is inserted:

> The previous response was interrupted. Continue from where you left off without repeating completed content.

Then a new assistant is used. This asks the model to continue writing. It is not a resume from the last SSE event. A rate limit that appears after a half output also takes this path.

When an OpenResponses WebSocket resume is refused, there is one immediate resend: `previous_response_not_found` is recorded as `retry-full`, and a connection count that is full is recorded as `rotate-and-retry-full`. When nothing has been emitted yet, there is no backoff. The whole package is resent immediately, the checkpoint is cleared, and this socket is closed. This step allows this only once. If it is refused a second time it fails. It does not enter those 10 backoffs.

## Cancellation and a half message

A user cancel is a fiber interrupt, not an `AIError`. Before `Step.Started`, and when the starting snapshot is not ready either, nothing is recorded. After the assistant has already started to be written:

- published text / reasoning / tool input stays in the session;
- an unsettled tool is written as `Tool execution interrupted`;
- the assistant is written as `Step interrupted`.

The default interrupt does not `resume`. The model is not run again automatically. A cancel in the middle of a backoff sleep does not send the next request.

The next user request carries this already-finished half assistant. When it carries `error`, the thinking body is changed into ordinary text before it is sent to the model. Provider metadata is not reused. A tool error is still a tool result.

A tool that is still streaming / running after the process dies is written, at the start of the next `drain`, as `Tool execution interrupted: <name>`. Before the request is assembled, `normalizeToolHistory` (`packages/ai/src/tool-history.ts`) fills an error result for a local call that still has no result. The body is `Tool result missing`. A managed tool is not filled. Empty output is changed to `(no tool output)`.

## Context and truncation

Overflow detection is inside the classifier: a code such as `context_length_exceeded`, `model_context_window_exceeded`, `request_too_large`, or wording of the kind "prompt too long / context length", is collected as `InvalidRequest` + `context-overflow`. A rate limit, and a `too many tokens` of "`max_tokens` set larger than the model cap", are not collected as overflow. `packages/ai` only tags. It does not compact.

Compaction is in `packages/core/src/session/compaction.ts`. The runtime initial value is automatic compaction on, and the most recent original text keeps 15 000 tokens. Configuration can change `auto`, `keep.tokens`, and `buffer`.

### How the compaction ceiling is computed

Usage is looked at before each step's model call. The ceiling is:

- `buffer` is configured: the window minus `buffer`.
- not configured: when the window is at least 32 000, reserve `max(10% of the window, 16 000)`; a smaller window reserves only 10%.
- the window is unknown (both the input cap and the context are ≤ 0): the ceiling is infinity. Automatic compaction does not fire. It can only wait for the vendor to refuse.

The estimate uses the input, cache, output, and reasoning of the most recent assistant message of this vendor that has no error, plus the text estimate after that. If the last one is already a completed compaction, it is skipped, so that compaction does not run back to back.

When `auto: false`, neither automatic compaction nor overflow compaction is done. Only the user's `/compact` remains.

### Overflow and the summary

The vendor returns overflow when there is not yet any visible output: inside the same step, `compact({ reason: "overflow" })` once. On success, start over. A second overflow inside this step is not compacted. The error is written onto the assistant message. After reasoning or body text has already been written, this overflow is not compacted. Overflow itself does not enter those 10 retries.

The summary uses the current session model by default. The hidden agent `compaction` is used only if it is configured with its own model and that model can be resolved. A local summary requires the reply to carry the `##` headings in the template: if the first time does not, one reminder is sent, and only that once. If the second time is still wrong, the body is empty, it is `length`, or it is content-filtered, one `failed` is recorded. A half summary is not entered into the library. A retryable vendor error inside the compaction send loop uses the same 10 backoffs. When the compaction request itself is refused again for overflow or a request body that is too large, it is shrunk to 70%, 50%, and 35% of the estimate of the first refused request. After three shrinks, another refusal gives up.

Compaction does not delete `session_message` rows. Later model requests start reading from the most recent completed compaction. A local summary becomes one user message. Inside it is `<summary>`, and optionally `<recent-context>` (the most recent original text inside the `keep` range, serialized as text). The original rows stay in the table.

### Output truncation

`finish === "length"` does not take compaction. The half body has already been written into the current assistant message. When there is no unfinished local tool, a synthetic is inserted that asks the remaining work to be split smaller, and the same step asks again. Only two such continuations are allowed. If the third assistant message is still `length`, it fails. A half tool call is not executed. It is marked `tool.input-incomplete`, with a parameter excerpt of at most 2048 characters, then the next step hands the failed tool result to the model. The split-smaller synthetic is not inserted.

### An empty reply and reasoning only

An empty successful `stop` is treated as a normal end. The main conversation does not request again because of it. Reasoning only, ending in `stop`, is also treated as this step complete. Reasoning has already set `outputStarted` to true, so it cannot take the "transparent retry when nothing has been emitted" path. If compaction has only reasoning and no template body, it fails as "no summary" after one reminder.

Anthropic's `stop_reason === "refusal"` is mapped to `content-filter` before it enters the session. An OpenAI refusal delta is written as ordinary text. `content-filter` marks the assistant failed. This step ends. It does not continue, and it does not retry.

## Tool failure, permission, and a sub-agent

An unknown tool, arguments that are not legal JSON, JSON that is legal but does not match the schema, a tool that throws, and a rule `deny` are all written as a tool result with `status: "error"`, and the next step asks the model again. Before it is sent, one round of deterministic type repair is done (a numeric string, an extra field). Only when the repair fails does it fall to a schema error.

The user refuses and there is no feedback: the tool is recorded as "The user declined this tool call", the assistant is marked `Step interrupted`, then this round is interrupted. The model is not asked again immediately. A refusal with feedback is collected as a tool error, and the model continues.

A non-zero shell exit and a command timeout are a successful tool result. The body carries the exit code or the timeout explanation. Only when a job becomes `error` or `cancelled` is it a tool failure.

A sub-agent is another session. The foreground waits for it to end: a failure or a cancel is written as the current tool's error result, carrying the child's session id. The parent turn continues. There is no automatic rerun inside the tool. The background returns "working in the background" immediately, and writes one synthetic into the parent session when it ends. When the parent tool is cancelled, the child is interrupted. On process restart, a background child that is still running may resume, at most 10 times. Over the limit, the parent session is notified that it will not be restored automatically. This reconnects an execution that was suspended. It is not running the child again after it failed.

## One summary table

| What happened | What is left in the session | What happens next |
| --- | --- | --- |
| A rate limit, a 5xx, an incomplete stream, or an unrecognized error, before any output | The same empty assistant, with the error recorded on `retry` | Send the same request again, at most 10 times, 2s / 4s / 8s then capped at 10s |
| The same kind of error after output has already been emitted | The half is marked failed | After backoff, add one sentence "continue from the interruption", and switch to a new assistant |
| Authentication, quota, content filter, invalid request | A failed assistant | This round ends |
| Context over the window, and there is not yet any visible output | History is read from the new summary checkpoint. The old rows are still in the table | Compact once inside the same step and request again. Another overflow stops |
| Usage crosses the ceiling | Likewise replaced by a summary plus the most recent original text | This step compacts before the main model is called |
| Output hits `length`, and there is no unfinished tool | The half stays | Ask again inside the same step, at most twice. A third truncation stops |
| `length` and the tool arguments were truncated | A tool error result. It is not executed | The next step hands the result to the model |
| The tool throws, the arguments are wrong, an unknown tool, a rule refusal | One error tool result | The next step asks the model again |
| The user refuses with no feedback, or presses stop | The half assistant is marked `Step interrupted` | This round ends, and it waits for the next user message |
| An orphan tool call | The session may still lack a result | The next time the request is assembled, fill `Tool result missing` |
| WebSocket cannot connect, or it fails 5 times in a row | The model does not change | This session switches to HTTP |

## The part this repository later adopted

The above is what OpenCode does on 2.0.32. Current search writes kernels only through `hmz` → `pi`. The adoption below applies only to a direct call inside an experiment script.

On 2026-10-20, a direct call in `taic/llm.py` adopted the few items that can fit inside one chat request:

- receive as a stream;
- an idle timeout;
- when there is not yet a finish reason, or the body is empty, send the same message again;
- a truncated tool call is not executed.

Automatic model switching, a summary of the whole history, and "continue from the interruption" were not brought in. The current rule is in "experiment-script direct call (not search)" of [直调与hmz取舍.md](直调与hmz取舍.md). This page does not approve a new paid search.
