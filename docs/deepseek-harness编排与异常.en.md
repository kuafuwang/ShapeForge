[English](deepseek-harness编排与异常.en.md) | [简体中文](deepseek-harness编排与异常.md)

# DeepSeek Harness: how one round is orchestrated, and how an interaction failure is closed

## What this note is about

This note records another project — the programming agent DeepSeek Harness — how it orchestrates one round of conversation, and how it closes when the interaction goes wrong. It is not this repository's search loop.

This repository's turns, budget, and evaluation are still scheduled by `taic`. The experiment scripts' direct calls adopted four rules:

- receive by stream;
- a 900-second idle timeout between chunks;
- resend the whole request on an empty reply;
- when the output hits the limit, keep the body, and do not execute a truncated tool call.

Their retry count, compaction ratio, and cancel protocol were not brought in.

Fact baseline: the following is checked against the local checkout `/Users/kuafu/workspace/deepseek-harness` at `687f282e86` (2026-10-17, merged into `dsh` 0.2.1-rc.2). That checkout is not in this repository. Line numbers refer to that version.

The “model” below is the service called by that framework. The user sends one sentence. The framework calls the model. The model may call tools again. Tool results return to the same conversation until this round no longer needs the model.

## How one round proceeds

The entry is `packages/core/agent-loop/src/agent.ts`.

A user message goes through `followup`. It is placed in the next round's queue and wakes the driver. The driver starts work only when it is idle. If it is already running, it does not start a second one. The driver's `kick` calls `turn` repeatedly. `turn` calls `step` one step at a time.

### What one step does

1. `preStep` takes messages from the inbox. The first step of a round takes every already queued “next” message, then adds one new user turn. Later steps take only “next.”
2. Assemble the system prompt. `pre-step` may refuse this step. A refusal ends the round as `blocked` and does not call the model.
3. Write the system prompt and the accepted user messages into the session, then export this request's messages from the session surface (term: an ordered view above the session log that lists only events that become LLM messages. Compaction changes only this view. The log itself remains append-only).
4. `prepareCall` finds the adapter from the provider string, then only consumes the stream. The DeepSeek adapter writes the wire protocol as `stream: true` (`packages/llm/llm-deepseek/src/serialize.ts`).
5. When the stream ends normally, the whole segment is compressed into one `assistant/message` and written into the session. Each chunk on the stream is broadcast only inside the process. It is not written to disk chunk by chunk.
6. A `tool-call` in the body is handed to `executeToolCalls`. Each result is written as `tool/result`. When the next step exports messages, they become `role: 'tool'`.
7. If there are still tool calls, and no tool declares `concludesTurn`, the same `turn` takes another step. If there is no tool call, or some tool declares that this round ends here, and the “next” queue is empty, the round ends. The reason is `completed`.

```mermaid
flowchart TD
    A["用户消息 followup"] --> B["放进下一轮队列，唤醒驱动器"]
    B --> C{"驱动器空闲"}
    C -->|是| D["turn 开始"]
    C -->|否| E["不另开第二个驱动器"]
    D --> F["step：preStep 领消息"]
    F --> G{"pre-step 是否拒绝"}
    G -->|是| H["本轮以 blocked 结束，不调模型"]
    G -->|否| I["组装并写入会话，导出请求消息"]
    I --> J["prepareCall 找适配器，消费流"]
    J --> K["流正常结束则写 assistant/message"]
    K --> L["执行工具，写 tool/result"]
    L --> M{"还有工具调用且无 concludesTurn"}
    M -->|是| F
    M -->|否| N{"下一步队列为空"}
    N -->|是| O["本轮 completed"]
    N -->|否| F
```

### Step count, concurrency, and tool failure

The loop has no step-count cap. The only scheduling-related default in `packages/core/agent-loop/src/constants.ts` is the parallel-tool cap: at most 10 in flight at once (`DEFAULT_MAX_PARALLEL_TOOL_CALLS`). That is the size of the parallel pool. It is not a cap on the number of tool calls in one reply.

Whether a tool runs in parallel depends on the tool's own `isConcurrencySafe`. A return value that is not strictly `true`, or a classifier that throws, is treated as exclusive. An exclusive call first waits for the parallel pool in front of it to drain.

A tool throw, a parameter-validation failure, an unknown tool name, and a permission refusal are all written as a tool result with `isError: true`. The body starts with `Error:`. After the same step ends, the model is requested again. These failures do not switch models, and they do not resend that model request.

### How the system prompt, history, and tool list enter the request

| Content | How it enters the request |
| --- | --- |
| System prompt | After `SystemPrompt.assemble` it is written as `system/message`, then enters `messages`. An empty system message does not enter model history |
| History | It comes only from system, user, assistant, tool, and developer on the session surface. A failed attempt `assistant/attempt` does not enter history |
| Tool list | It is placed in the request's `tools` field. Adding or removing a tool is recorded as a separate developer message. It is not written into the system-prompt body |

The orchestration layer does not import a concrete vendor. Every step calls `prepareCall` again. Whichever `stream()` the provider string in the registry points at is the one used. `llm-deepseek` and `llm-pi-ai` are both adapters. The loop itself does not store a “current model” override. Switching models is `installModelSelection` in `packages/core/agent/src/model-selection.ts`. It changes the provider / model of the next request. The names in `DEFAULT_MODELS` are a catalog. They are not a default model the loop selects automatically.

## Transport failure: what retries, and what stops immediately

The retry plugin is `packages/llm/llm-retry`. The numbers of the default policy `normal` are in `packages/llm/llm/src/retry-policy.ts`:

| Item | Default |
| --- | --- |
| Further tries after the first request | 5 (6 requests in total) |
| Local backoff start | 500 milliseconds |
| Local backoff cap | 10000 milliseconds |
| Jitter | ±0.1 |
| Retryable codes | `EMPTY_RESPONSE`, `RATE_LIMIT`, `SERVER`, `TIMEOUT`, `TRANSPORT` |

The counter is cleared at `step/start` or `turn/end`. The `always` policy retries every code except a caller cancel and a destroyed plugin, and it has no count cap.

Backoff is exponential, and the exponent is capped at 1024. The provider's `Retry-After` is read only from DeepSeek's HTTP header: a pure number is seconds, otherwise a date. If the parsed wait falls within 10000 milliseconds, wait that long as-is, with no jitter. If it is longer than the cap, `normal` does not retry again. A failure object from `llm-pi-ai` has no such wait. Retries use only local backoff.

### DeepSeek HTTP classification

Classification is in `packages/llm/llm-deepseek/src/transport.ts`. The first match wins:

| Condition | Code | Under `normal` |
| --- | --- | --- |
| 401, 403, or an authentication / permission error | `AUTH` | Stop |
| 402, or balance / quota wording | `QUOTA` | Stop. A 429 whose body is insufficient balance also goes here, not to rate limiting |
| 429, or a rate-limit error | `RATE_LIMIT` | Retry |
| Context-window wording | `CONTEXT_WINDOW_EXCEEDED` | Stop, and hand it to the compaction plugin |
| 400, 413, or an illegal request | `INVALID_REQUEST` | Stop |
| 5xx, or overload | `SERVER` | Retry |
| An error event in the stream that matched nothing above | `SERVER` | Retry |
| Anything else, for example a bare 404 | `HTTP_<status>` | Stop. Do not switch models |

Neither adapter changes the model or the endpoint after a failure.

### There is only one stream-idle watchdog for timeout

The DeepSeek transport has no separate connect timeout, time-to-first-byte timeout, or whole-request timeout. `fetch` carries only a cancel signal. The real clock is the stream-idle watchdog: it keeps timing until this `next()` hands over the next chunk. Connecting, waiting for response headers, waiting for the first chunk, and silence between chunks all count.

The default is `300000` milliseconds (`DEFAULT_STREAM_IDLE_TIMEOUT_MS` in `packages/llm/llm-deepseek/src/defaults.ts`). An SSE event and a comment restart the timer. When it fires, the code is `TIMEOUT`, which is retryable by default. `llm-pi-ai` likewise has only this idle watchdog, and the default is also 300000 milliseconds. Images going through the Files API have a separate 60000-millisecond deadline. After a timeout the same request switches to base64. It does not enter llm-retry.

### What counts as a successful turn

The stream must reach `finish`, and the reason must not be `error` or `aborted`, before it counts as a successful turn. A failure writes `assistant/attempt`. It is not written into the history the model can see, and tools are not executed. On retry, messages are exported from the session surface again. The request body is the same as the previous one. A half-finished output is not stuffed back in.

Differences among several disconnects:

| Phenomenon | Code | Default |
| --- | --- | --- |
| Socket cut, connection reset | `TRANSPORT` | Retry |
| The peer ends cleanly, but there is no `message_stop` yet | `STREAM_CLOSED` | Do not retry |
| SSE frame JSON is illegal, or a field is bad | `MALFORMED_RESPONSE` | Do not retry |
| It already ended normally, but tool arguments are not legal JSON | `MALFORMED_RESPONSE` | Drop the whole call. Do not write a tool result |
| A normal `stop` with no content | `EMPTY_RESPONSE` | Retry |
| The user cancels | `ABORTED` | Do not retry |

The idle timeout is judged before the cancel signal. When the signal has already aborted, a user cancel is not collected as `TRANSPORT` and retried. If the user cancels during backoff, the next request is not sent.

## Context and this round's body

### Over the window

Both paths exist. The implementation is `packages/compaction/compaction-basic`.

Before the request, `pre-step` decides whether to compact from pressure. Defaults:

| Item | Default |
| --- | --- |
| Pressure threshold | `min(0.8 of the window, window − this request's maxTokens − 65536)`. Here `maxTokens` is the output cap of this main request. The DeepSeek default (window 1000000, output cap 256000, margin 65536) is actually 678464, about 0.678× the window |
| Extra margin | 65536 tokens |
| Tail kept | about 0.16 |
| Summary call `maxTokens` | 65536 |
| Source of the token count | Prefer the usage of the last successful request, otherwise an estimate |
| Summary retries | `compactionRetries = 1`, two times including the first |

Below the threshold, do not compact. When it is still over the threshold, the middle of tool results can be trimmed first, then measured again. If it is still over, call the summary model (`purpose: 'compaction'`). If the summary itself is truncated, has no body, carries an image, or is not shorter than the span it replaces, it is not landed. A failure on this path is only logged. The turn continues and requests the model.

After the provider explicitly returns `CONTEXT_WINDOW_EXCEEDED`, the compaction plugin ignores the threshold, compacts once more, and retries the original request. `maxOverflowRetries` defaults to 1: if the window is exceeded again after a successful recovery, the original error is thrown and the turn ends as `error`. When the surface has not changed at all, this retry quota is not consumed.

Compaction changes the session surface: the replaced span becomes one summary user message. The old events stay in the log. The view sent to the model next time no longer carries them. If a system message is item 0 of the surface, it is not in the replaced range. The tail keeps at least 1 node, and one tool call is not split from its result.

```mermaid
flowchart TD
    A["pre-step 看用量"] --> B{"越过阈值"}
    B -->|否| C["请求模型"]
    B -->|是| D["先剪工具结果中间，再量一次"]
    D --> E{"仍超阈值"}
    E -->|否| C
    E -->|是| F["调用摘要模型，最多两次"]
    F --> G{"摘要可用"}
    G -->|否| H["只记日志，回合继续请求模型"]
    G -->|是| I["表面换成摘要加尾部"]
    I --> C
    C --> J{"服务商返回超窗"}
    J -->|是| K["不看阈值再压一次并重试原请求"]
    K --> L{"恢复后再次超窗"}
    L -->|是| M["抛出原错误，回合 error 结束"]
```

### Output truncated by max_tokens

The half body and the reasoning are written into `assistant/message`. This step ends directly as `max-tokens`. It does not continue automatically, and it does not execute tools. Every tool-call block, including ones that are already complete, is dropped from the body written to disk. If the body is empty after the drop, the item remains in the log, but the next request cannot see it.

### An empty reply, and reasoning only

An empty reply is `EMPTY_RESPONSE`. It takes the transport retry above, at most 5 further tries. “You did not speak just now” is not written back to the model. After the tries are used up, the turn ends as `error`.

Reasoning only, with no body, counts as a successful `stop`. If there is no tool call, this round ends. It will not ask again. When the body is prose and not a tool call, it is likewise an ordinary completion.

When tool arguments fail `JSON.parse` at this layer, the raw string is kept. After validation fails, it is written as a tool result `Error: invalid arguments: ...` and sent to the model on the next step. When DeepSeek's tool JSON is illegal and the reason is not `max_tokens`, it is `MALFORMED_RESPONSE`. The turn ends in error directly. It is not written as a tool result.

### A tool result that is too long

Three sets of thresholds are written separately:

| Mechanism | Default | What is kept |
| --- | --- | --- |
| Character pruning before compaction | Prune only past 8192 code points; head 4096, tail 1024 | The middle is replaced by `[... tool result middle pruned ...]`. What changes is the session surface |
| spill | Base deployment `maxInlineTokens: 12500`. If it is not configured, it is not attached | The full text is written to disk. The context keeps the head and tail, and writes the file location. If the write fails, the original text is kept |
| Image budget | DeepSeek default context window 1000000, output cap 256000, a single inline base64 of 20MiB, at most 600 images | Over budget, the oldest still-kept image is replaced by placeholder text and then retried |

`read` does not go through spill.

## A person pressing stop, permission, subagents, and commands

### The user presses stop

A user cancel calls `cancel({ kind: 'user' })`: clear the inbox and abort the current signal. A non-empty body and reasoning that have already been generated are written into `assistant/message` and marked `interrupted: true`. A half tool call is dropped. When nothing has been generated yet, only an `assistant/attempt` that does not enter model history is written.

A tool that has already started receives abort. The scheduler waits for it to stop before submitting the result. A successful return is replaced by `Error: tool call aborted`. One that has not been dispatched is written as `Error: tool call aborted before dispatch`. A foreground shell kills the process. This turn ends here. It will not request the model again because of this stop. The user's next message opens a new turn and carries the prefix and tool results that were left.

### Permission

Permission is in `packages/interaction/user-approval`, not in `packages/guard`. A refusal is a tool result. The turn continues, and the next step calls the model again:

| Situation | Body the model sees |
| --- | --- |
| The user refuses, or the policy is `never` | `the user rejected tool "..."` |
| There is no reply channel | `tool "..." requires approval, but no approval channel is available` |
| The approval service is not installed | `tool "..." requires approval (not yet supported)` |
| The reply is cancelled, and the whole turn has not aborted | `approval for tool "..." was cancelled` |
| The whole turn has already stopped | `tool call aborted before dispatch`. This turn does not call the model again |

An approval question has no “timeout if unanswered.” The timed mode of `ask_user_question` waits 120 seconds by default. A timeout is a successful result. The body says this is not yet answered. It is not permission.

When `packages/guard/timeout-policy`'s own timer wins, it replaces the tool result with `Error: tool call timed out after ${timeoutMs}ms`. On a repeated identical call, `repeat-tool-reminder` does not intercept. It only inserts a reminder before the next step.

A shell's nonzero exit, a command timeout, and output that is too long are all ordinary successful tool results. The body carries `[exit code: ...]`, `[timed out after ...]`, or `[output truncated; ...]`. The model reads these marks itself. Only a spawn failure or a caller abort is `isError`.

### Subagents

A subagent is another `Agent` and another session. The delegation tool returns `started subagent <id>` immediately. Completion does not change that result. A separate user message is sent afterwards. By default it inherits the parent turn's provider and model. The route changes only when the call gives both. `spawn` is an empty context. `fork` seeds only rounds of the parent session that have already ended.

A start failure (for example depth over the limit) becomes an error result of the current tool. The parent turn continues. After the child is running, stopping the parent turn does not automatically kill the subagent. An explicit `interrupt` is required. There is no automatic rerun of a subagent. A child failure, a stop, a context overflow, and a refused task are all written as later user messages, for example `Background subagent <id> failed before it finished.` When the parent turn is already idle, this message opens another round. If the parent turn is still running, it is inserted into the next step. A subagent runtime timeout was not found on the path read this time.

### Crash recovery

Crash recovery fills in results for dangling tool calls. One that has not yet been recorded as started has the body `The tool call was interrupted before the Harness recorded it as started. Retry it if it is still needed.` One that has started but has no persistent result writes `Its outcome is unknown.` and asks not to retry blindly (`packages/core/session/src/repair.ts`).

## One summary table

| What happened | What is left in model history | What happens next |
| --- | --- | --- |
| 5xx, rate limit, stream idle timeout, connection reset, empty reply | No half is kept | Retry the same request, at most 5 times |
| Authentication failure, insufficient balance, illegal request, model 404 | No half is kept | The turn ends as `error` |
| Context over the window | If compaction succeeds, the history surface is replaced by a summary | Request once more. If it is over the window again, end |
| Output hits max_tokens | Keep the half body. Drop tool calls | This round ends. Do not continue automatically |
| A tool throws, arguments are wrong, the user refuses permission | One `Error:` tool result | Ask the model again on the next step |
| A shell nonzero exit or a command timeout | One ordinary tool result with a mark | Ask the model again on the next step |
| The user presses stop | Keep the body already generated. Mark interrupted | This turn ends. Wait for the next user message |
| A subagent fails afterwards | Send a separate user message | When the parent turn is idle, open another round |

## Things this repository has already run into

This repository's search is still scheduled by `taic` for turns, budget, and evaluation. Kernel writing now goes only through `hmz` and then `pi`. It does not go through a direct call.

On 2026-10-20, the direct call in the experiment script `taic/llm.py` adopted the items below. Idle was changed to 900 seconds. It is written in [直调与hmz取舍.md](直调与hmz取舍.md) under “experiment-script direct call (not a search).” These rules do not describe an `hmz` session.

- The stream-idle watchdog restarts the timer when a new chunk arrives. The whole reply no longer has a separate shorter wall clock.
- An empty reply is retried. A half is not written into the next request.
- When the output hits the limit, the body is kept. A truncated tool call is not executed.

A tool failure and “the file handed back is verbatim identical to the current seed” are two different things. A tool error is written as a result and then the model is asked again. Being verbatim identical to the current seed takes the `unchanged` path in `Orchestrator._eval`: it is not evaluated, this conclusion is not put in the cache, and the previous speedup is not reported again. A source hash that differs from the seed but has already been measured reuses the old score. That is the evaluation cache.
