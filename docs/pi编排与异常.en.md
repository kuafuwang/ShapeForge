[English](pi编排与异常.en.md) | [简体中文](pi编排与异常.md)

# Pi: how one turn is orchestrated, and how interaction failures are closed

## What this page is about

This page records how another project — the coding agent Pi — organizes one turn of conversation, and how it closes when the interaction fails (retry, cancel, timeout, context overflow). It is not this repository's search loop.

A reader of this repository needs to take away only three sentences:

- A direct call inside an experiment script is received as a stream, with an idle timeout;
- An empty reply is resent in full;
- A truncated tool call is not executed.

Pi's automatic model switch, compressing history into a summary, and the kind of cancel a coding agent uses were not brought into this repository. The details are at the end of this page. The current rules are in "Direct calls from experiment scripts (not search)" in [Direct calls and the hmz tradeoff](直调与hmz取舍.md).

Fact baseline: the following was checked against the local checkout of `/Users/kuafu/workspace/pi` at `73f8de80bc87` (2026-10-19, `fix(ai): recover from Copilot request-size overflow`). That checkout is not in this repository. The paths and counts below are Pi's. Do not treat them as `taic` defaults.

## Three layers

Pi is a coding-agent framework: the user sends one sentence, and the framework calls a model; the model may call tools again; tool results return to the same session until this turn no longer needs a model. One interaction is split into three layers, each owning one thing:

| Layer | Directory | Where this layer stops when it is done |
| --- | --- | --- |
| Request | `packages/ai` | Collect the vendor's HTTP / SSE into one assistant message, with `stopReason` and an optional `errorMessage` |
| Loop | `packages/agent` | Decide whether to ask again, with tools inserted between two requests. The loop has no step limit, and it does not retry |
| Session | `packages/coding-agent` | Choose the model, automatically retry a transient failure, and compact when the context is too long. After a failure it does not automatically switch to the next model in the catalog |

`stopReason` has only these values: `pending`, `stop`, `length`, `toolUse`, `error`, `aborted`, `deferred` (`packages/ai/src/types.ts`). A refusal, a safety filter, and an unknown end reason are all collected as `error`, and then distinguished by `errorMessage`.

## How one turn proceeds

The entry is `prompt()` in `packages/agent/src/agent.ts`. If a turn is already running, it throws immediately. The caller then uses `steer()` or `followUp()` to put the message on a queue. Each run creates its own `AbortController`. What the loop receives is a shallow copy of `messages` and `tools` at that moment. Only `message_end` appends the message into `Agent.state.messages`.

Before each send to the model, four steps run in this order:

1. Take the steering queue first. coding-agent defaults to `one-at-a-time`, so one turn takes only the oldest item. Steering that arrives during `prepareRequest` waits until this turn ends.
2. `prepareRequest` may replace this request's context, model, and thinking level. It does not read the queue.
3. `transformContext` lets an extension change the messages. `convertToLlm` keeps only `system`, `user`, `assistant`, and `toolResult`.
4. The injected `streamFn` actually sends the request. coding-agent connects it, in `packages/coding-agent/src/core/sdk.ts`, to `modelRuntime.streamSimple`, with a timeout and the provider retry count.

`start` on the stream pushes the partial assistant into this snapshot, and later deltas replace the last item. `done` and `error` both take the final message of `result()` and emit `message_end`. A request failure is written, by contract, as an `error` event on the stream. The loop does not represent a vendor failure by throwing. If `prepareRequest`, `transformContext`, `convertToLlm`, or `streamFn` really throws, `handleRunFailure` adds an empty-text assistant: if the caller's signal is already aborted, `stopReason` is `aborted`; otherwise it is `error`.

After a normal assistant returns:

| Condition | What happens next |
| --- | --- |
| `stopReason` is `error` or `aborted` | `finishTurn` still runs, and the return value is discarded. Emit `turn_end` and `agent_end`. Do not execute the tools in this message, and do not read steering / follow-up again |
| `length`, and the body contains a tool call | Execute none of them. Write each as an error tool result saying the output hit the limit, the arguments may be truncated, and asking for a resend. The loop then continues and hands these results to the model |
| There is a tool call, and this batch is not entirely `terminate: true` | Request once more |
| `finishTurn` returns `{ action: "end" }` | End immediately after `turn_end`, without reading the queue |
| It returns `{ action: "continue" }`, and there is no unfinished tool and no steering | Do not append a user message; call the model once more |
| The inner layer has already stopped, and the follow-up queue still has messages | The outer layer goes around once more |

```mermaid
flowchart TD
    A["assistant 消息返回"] --> B{"stopReason 是 error 或 aborted"}
    B -->|是| C["finishTurn 仍运行、丢弃返回值，发 turn_end 与 agent_end"]
    C --> D["不执行工具，不读 steering 与 follow-up"]
    B -->|否| E{"length 且正文里有 tool call"}
    E -->|是| F["每条写成错误 tool result，循环继续"]
    E -->|否| G{"有 tool call 且这一批不全为 terminate true"}
    G -->|是| H["再请求一次模型"]
    G -->|否| I{"finishTurn 返回什么"}
    I -->|end| J["turn_end 后立刻结束，不读队列"]
    I -->|continue 且无未结束工具也无 steering| K["不追加用户消息，再打一次模型"]
    I -->|continue 且 follow-up 队列有消息| L["外层再转一圈"]
```

The outer layer of `packages/agent/src/agent-loop.ts` is `while (true)`, and the inner layer is `while (hasMoreToolCalls || pendingMessages.length > 0)`. As long as the model keeps returning tools, follow-up keeps having items, or `finishTurn` returns `continue` every time, the loop does not stop by itself.

### How tools execute

Tools default to parallel (`toolExecution: "parallel"`). If any tool in a batch declares `executionMode: "sequential"`, the whole batch switches to sequential execution. `beforeToolCall` runs after argument validation and before the real execution, and it can block this call. An unknown tool, a failed argument check, a tool that throws, and a hook rejection are all written as a tool result with `isError: true`, and the result is then handed to the model. If the signal is already aborted in the middle of sequential execution, the loop `break`s, and calls that have not started do not get a filled-in result.

### Session close after a turn

After `agent.prompt()` returns, the session enters `AgentSession._handlePostAgentRun()` (`packages/coding-agent/src/core/agent-session.ts`). If the user has already asked to stop, it ends. Otherwise it first checks whether this assistant is a retryable transient error; if it is, it backs off and then `agent.continue()`. It then checks whether to compact. If neither applies, it continues only when the queue still has messages.

## How the model is handed to this request

At startup, `createAgentSession()` picks a model and writes it into the initial state of `Agent`. An existing session prefers the choice recorded on the branch, provided the catalog still has that model and the provider already has authentication configured. If it cannot be restored, it records fallback text and then takes `findInitialModel()`: first the default model in settings, then an available model that has a key.

Each later request reads `agent.state.model`. `setModel()` and `cycleModel()` change this state. The next `prompt()` is what copies it into the loop. Changing state directly inside the same run does not enter the config that has already been copied out. To switch models inside a run, use `prepareRequest` (this request) or `prepareNextTurn` (the next turn).

After a session fails, it does not automatically switch to the next model in the catalog. The only thing named fallback is, at startup, "the old session's model is gone, or it has no authentication." A virtual model may switch the physical model per request inside an extension's `route()`. `reason` may be `user`, `continuation`, `retry`, or `direct`. If routing throws, or the target has no credential, this request ends as error. That routing is written by the extension itself.

Anthropic requests have a separate vendor-side `fallbacks`: when `allowedFallbackModels` in the model compat is non-empty, `buildParams` writes it into the request (`packages/ai/src/api/anthropic-messages.ts`); when empty, it is omitted. This is not the session's own primary/backup chain.

Authentication is checked only before the request is sent. If there is no model, or the provider has no configured key, prompt fails immediately. OAuth prompts to `/login` again. After the request has been sent, and a 401 or "model does not exist" has been written into `errorMessage`, the session decides from the string alone whether to compact, retry, or end this turn.

## Two layers of retry

Retry is split into two layers. The budgets are not shared.

| Layer | What it covers | The criterion | Default budget |
| --- | --- | --- | --- |
| Layer one: the vendor request | Before the response headers return, wrapping the one call that creates the stream | HTTP status / `x-should-retry` / specific failure types | `retry.provider.maxRetries` defaults to 0, which means no automatic retry |
| Layer two: a whole-turn retry | After a whole assistant turn ends | Whether the `errorMessage` string looks like a transient fault | At most 3 more tries after the first request |

### Layer one: before the response headers return

`retryProviderRequest` in `packages/ai/src/utils/provider-retry.ts` wraps the one call that creates the stream. Chat adapters turn off the SDK's own retry (`maxRetries: 0`) and use this path instead, so the backoff sleep can be cancelled. SSE reads after the stream has started are not in this loop. A break does not resume from the last event, and there is no `Last-Event-ID`.

Cases that try again:

- response header `x-should-retry: true`;
- `status` is empty (connection-class SDK errors take this path);
- `408`, `409`, `429`;
- every `>= 500` (including 529).

Cases that fail immediately: `x-should-retry: false`, `400` / `401` / `403` / `404`, and an ordinary `Error` that has neither a `status` nor a `headers` field.

Backoff prefers `retry-after-ms` and `retry-after`. When those two headers are absent, it is `min(0.5 × 2^n, 8)` seconds, then multiplied by jitter from 0.75 to 1. If the wait the server requires exceeds the cap (60 seconds by default), it fails immediately and does not sleep. When the caller's signal aborts, including in the middle of sleep, the next attempt is not sent.

coding-agent's documentation writes the default of `retry.provider.maxRetries` as 0 (`packages/coding-agent/docs/settings.md`). When settings omit this field, the code passes `undefined`, and `retryProviderRequest` uses `?? 0`, so there is also no automatic retry before the response headers. The documentation requires keeping 0, so a quota-class error is not consumed by this layer first.

### Layer two: after a whole assistant turn ends

The session looks at the string of `errorMessage`, not at the HTTP status code. The classification is `isRetryableAssistantError` in `packages/ai/src/utils/retry.ts`: `stopReason` must be `error`, and the text must match a transient fault (overload, rate limit, 429, 500/502/503/504/520/524, timeout, connection reset, `fetch failed`, the stream ending before `message_stop` or a terminal event, and so on).

The following are not retried even if the text contains 429: quota, billing, `insufficient_quota`, `quota exceeded`, OpenCode's Go/Free usage limit, and a ChatGPT subscription's shared quota. `aborted` does not enter this function. Context overflow is excluded by the session first and handed to compaction.

Session defaults (`packages/coding-agent/src/core/settings-defaults.ts`):

| Item | Default |
| --- | --- |
| `retry.enabled` | on |
| Additional tries after the first request | 3 |
| Backoff | 2 seconds, 4 seconds, 8 seconds (`baseDelayMs × 2^(attempt-1)`) |
| Cap on a single backoff | 60 seconds |
| Jitter | The comment writes jitter; `retryDelayMs` does not have it |
| Turned off | `settings.retry.enabled: false`, or the RPC `set_auto_retry` |

A projection is a model-context view computed live from the session record: both `context_edit` and compaction take effect only on this view. The record itself is append-only and is not rewritten. The view is recomputed every time. Before a retry, the original session keeps the failed assistant. The projection removes it with `context_edit`, then replaces `agent.state.messages` with the projection, and then `continue()`. It is removed because `continue()` throws when the last item is still an assistant and the queue is empty. The backoff sleep uses a separate `AbortController`. The RPC `abort_retry`, or Escape during this interval, interrupts only the sleep. The text sent is `Retry cancelled`. The switch is not changed. A successful assistant (`stopReason` is not `error`) clears the retry count. When the count is exhausted, it emits `auto_retry_end`, and the failed message stays in the projection. The next time the user speaks and the request is assembled again, `transformMessages` still drops the whole of it.

A stream that breaks halfway takes layer two: the text, thinking, and tools that already streamed stay on this error assistant. If the session judges it retryable, it removes the whole segment and replays this turn. It does not continue writing from the halfway point. `agent_settled` is what means automatic retry, overflow recovery, compaction, and the queue are all no longer continuing.

A summary request (compaction, a branch summary) does not go through the Agent loop. It goes through `retryAssistantCall()`, with the same budget and backoff as `settings.retry` above. The event names are `summarization_retry_*`. When the summary itself is `error` or `length`, it is not treated as a checkpoint.

## Cancel, timeout, and a partial message

User cancel and timeout depend on "whether the caller's signal has already aborted," not on the error type. The chat catches of Anthropic, OpenAI, and Google are the same sentence: if `signal.aborted` then `stopReason: "aborted"`, otherwise `"error"`. Body text that already streamed stays in `content`. The streaming draft field `partialJson` is deleted. If the failure is before `start`, the body is still empty.

### Two timeout clocks

Both default to 300000 milliseconds:

- undici's `headersTimeout` and `bodyTimeout` (`DEFAULT_HTTP_IDLE_TIMEOUT_MS` in `packages/coding-agent/src/core/http-dispatcher.ts`). These are idle time for response headers and idle time for the response body. Setting 0 turns them off.
- When `retry.provider.timeoutMs` is not set separately, the same number is written into `timeoutMs` of this provider request. When it expires and the caller's signal has not aborted, it is collected as `error`. If the text looks like a timeout, the session layer may retry.

### Which layer a cancel hits

`session.abort()` stops the current run, stops a retry that is sleeping, and stops compaction. It does not stop a `!` bash the user typed. That one uses a controller the session keeps separately. The RPC `abort_bash` hits only that group. An abort during tool execution is written as a tool result (`"Operation aborted"` / bash's `"Command aborted"`), not as the assistant's `stopReason: "aborted"`. When the lower loop sees that the assistant is already `aborted`, it ends and does not execute the tools in this message.

### How a partial message is handled

A partial reply is written into the session, and the UI can draw it. The next time a request is assembled, `packages/ai/src/api/transform-messages.ts` drops the whole assistant whose `stopReason` is `error` or `aborted`. Partial text, a halfway thinking block, and an unfinished tool call do not enter the payload. A later new user message is sent. So when "please continue" is sent, the model sees the old complete history plus this new sentence. It does not see the interrupted halfway text.

An orphan tool call is filled only when the request is assembled. It is not written back into the session. The second pass of `transformMessages` adds, for a call that still has no result, a result with `isError: true` and the body `No result provided`. An `error` / `aborted` assistant has already been dropped as a whole, so the tool calls on it are not filled. The path of a real execution failure is different: a failed check and a tool that throws are written as a persistent error tool result, which the next model step can see.

## Context and truncation

Overflow detection is `isContextOverflow` in `packages/ai/src/utils/overflow.ts`. `packages/ai` only detects. It does not compact. There are three criteria:

1. `stopReason === "error"`, and `errorMessage` matches a vendor's over-window / request-too-large text (Anthropic `prompt is too long`, OpenAI `exceeds the context window`, Google's input token count, HTTP 413, and so on). Rate limiting and Bedrock's `Throttling error:` prefix are excluded first, so `"Too many tokens, please wait"` is not treated as over-window.
2. Silent overflow: `stopReason === "stop"`, and `usage.input + cacheRead` is greater than the window. The comment points at z.ai.
3. Truncation-style overflow: `stopReason === "length"`, output tokens are 0, and input has reached at least 0.99 of the window. The comment points at Xiaomi MiMo.

The session splits three automatic cases in `_checkCompaction()`. When the compaction master switch is off, overflow recovery is also not done.

| Case | What it does |
| --- | --- |
| An over-window error, or a recoverable `length` (output tokens below the model's original `maxTokens`, `isRecoverableLength`) | Remove this assistant and its tool results, compact, and `continue()` once |
| A successful `stop`, but usage has already exceeded the window | Compact, and do not retry. `continue()` cannot be called on an assistant that has already finished |
| Usage crosses the threshold `contextWindow - reserveTokens` (16384 reserved by default) | Compact, and do not retry. The tail keeps about 20000 tokens (`keepRecentTokens`) |

Inside the same user turn, compact-and-retry is allowed only once. Another overflow emits a fixed error and stops: `Context overflow recovery failed after one compact-and-retry attempt`. This flag is cleared on the next user message, or on an assistant that is neither error nor length. An old error from a model that has already been switched is not used to compact the new model. An assistant earlier than the most recent compaction is skipped directly.

Compaction calls the summary model once more, and again does not go through the Agent loop. The summary split may send twice. A summary failure (`error` or `length`, budget exhausted, not retryable, or cancelled) emits only `compaction_end` / `session_compact_failed`. It does not automatically retry this turn. When the end of a branch is already a compaction, `prepareCompaction()` returns directly, to avoid spinning empty.

`length` is not a hard exit inside the loop. When it carries a tool call, it is first written as an error result as in the previous section, and then continues. A `length` with no tool call ends the lower loop. If the session judges it recoverable, it takes compact-and-retry once. Anthropic's `max_tokens`, OpenAI's `length` / `max_output_tokens`, and Gemini's `MAX_TOKENS` all map to `length`. Bedrock also maps `model_context_window_exceeded` to `length`. Criterion 1 looks at the text only when `stopReason === "error"`. After the mapping to `length`, that text is unused, so this case can rely only on criterion 3, the usage criterion.

An empty successful `stop` is a normal end. The loop does not request again because of it. Each converter skips an empty assistant on replay, so a vendor does not reject empty content.

A refusal and a safety block are both collected as `error`. The text is not in the retry regex, so there is no automatic retry: Anthropic `refusal` / `sensitive`, OpenAI Completions' `content_filter`, Gemini's `SAFETY`, and so on. The message stays in the session. The next send drops the whole of it. Anthropic's `pause_turn` maps to `stop`, and the comment writes resubmit. The agent loop has no branch that sends another request because of that.

## How history changes when the model changes

Every formal API goes through `transformMessages` before sending a request.

| Situation | Handling |
| --- | --- |
| The same `provider + api + model.id` | Keep thinking. A signature and encrypted reasoning stay even when the body is empty, so the original model can replay them |
| A model change | Delete the thinking block as a whole: a signature is valid only for the original model, and plaintext thinking would be treated by the new model as its own visible reply |
| A model change | Delete `thoughtSignature` on a tool call |
| Anthropic / Bedrock | Collect a tool-call id down to alphanumerics and `_`, `-`, truncate to 64, and then rewrite the later `toolResult.toolCallId` |
| The target model does not accept images | Replace a user image and a tool image with placeholder text. An Anthropic error tool result cannot carry an image. The image is split into the user message after that turn's tool result |

Tool arguments use `parseStreamingJson` on the stream. A failure does not throw. It falls back to `{}`. After the end, `parseToolCallArguments` requires a JSON object. On failure, `arguments` is `{}`, and `argumentsError` carries the original text. `validateToolArguments` throws when it sees `argumentsError`. The loop collects that into an error tool result and hands it to the model on the next step. If OpenAI Responses ends `toolUse` while the tool arguments are still halfway JSON, the whole segment becomes `error`. That sentence is not in the retry regex. The sentence for a stream that breaks before a terminal event is in the regex, and the session removes it and tries again.

## One summary table

| What happened | What stays in the session | What happens next |
| --- | --- | --- |
| A 408 / 409 / 429 / 5xx before the response headers, and the provider retry count was raised | That failure does not enter the context | Send the same request again; the default count is 0 |
| The stream breaks after it has started, overload, or a timeout, and the text looks like a transient fault | The original record keeps the failed assistant; the projection removes it | Retry the whole turn, at most 3 times, 2s / 4s / 8s |
| 401, quota, billing, the model does not exist, or a refusal | The failed assistant stays in the session | This turn ends. The next time a request is assembled, the whole segment is not sent to the model |
| Context is over the window, or the output was truncated before the model's limit | Remove this failure and its tool results, and replace the history with a summary | Request once more after compaction; if it fails again, stop |
| A successful reply has already exceeded the window or the threshold | The finished reply is kept, and earlier history is replaced with a summary | Do not retry this turn |
| `length` with a tool call | One error result per tool, asking for a resend | The loop continues and hands the results to the model |
| A tool throws, the arguments are not a JSON object, or the tool is unknown | One persistent error tool result | Ask the model again on the next step |
| The user cancels | A partial assistant, `stopReason: aborted` | This turn ends. The next send does not send the whole segment to the model |
| Cancel in the middle of tool execution | Calls that already ran are written as aborted tool results; holes for calls that have not run stay in the session | If the assistant is already a normal toolUse, the lower loop may request again; when the request is assembled, a hole is filled with `No result provided` |

## The part this repository later adopted

The above is what Pi does at `73f8de80bc87`. Current search writes kernels only through `hmz` → `pi`. The adoption below applies only to direct calls inside experiment scripts.

On 2026-10-20, the direct call in `taic/llm.py` adopted the few items that fit inside one chat request:

- receive as a stream;
- an idle timeout;
- an empty reply, and a stream with no end reason, resend the same message;
- a truncated tool call is not executed.

Automatic model switching, summary compaction, and a coding agent's cancel were not brought in. The current rules are in "Direct calls from experiment scripts (not search)" in [Direct calls and the hmz tradeoff](直调与hmz取舍.md). This page does not approve a new paid search.
