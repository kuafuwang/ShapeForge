[English](cursor-agent-http2-ping-timeout-20261122.en.md) | [简体中文](cursor-agent-http2-ping-timeout-20261122.md)

# Cursor Agent `[unavailable] PING timed out` investigation (2026-11-22)

> **Snapshot note**: this is the network investigation of 2026-11-22. The added guide does not change that day's CLI version, proxy state, or failure attribution; the conclusion that no single responsible party was identified remains intact.

## Guide: a successful short request does not prove a healthy long-lived connection

| Term | One-sentence meaning |
| --- | --- |
| HTTP/2 | A network protocol that interleaves streams on one persistent connection; this issue concerns long-connection liveness, not whether an ordinary page opens |
| PING / keepalive | A control frame that checks whether a connection is alive / the mechanism that maintains and detects long-lived connections |
| Worker bridge | The bridge between the Cursor CLI and the background agent worker |
| `ECONNRESET` | A low-level error in which the peer or an intermediary resets a connection abnormally |
| ACP | Agent Communication Protocol; this note records a long-connection retry gap, not a proven root cause |
| RLAR | A loop where an actor writes and a reviewer reviews read-only each round; a network failure is not a completed review |

```mermaid
flowchart TD
  A["The actor produces no answer for a long time"] --> B["Save PING timeout, reset, and request id"]
  B --> C["Confirm login, model catalog, and ordinary HTTPS work"]
  C --> D["Upgrade and fully restart the CLI and worker"]
  D --> E{"Does the long connection still fail?"}
  E -->|No| F["Before recovery, still require one complete review artifact"]
  E -->|Yes| G["Try HTTP/1.1 under official guidance; shorten turns and reduce parallelism"]
  G --> H{"Does it still reproduce?"}
  H -->|Yes| I["Contact Cursor support with logs and the time window; no answer is not a pass"]
  H -->|No| F
```

| Investigation order | Observation at the time | What was excluded or kept open |
| --- | --- | --- |
| Check account and model first | Login, subscription, model name, and ordinary HTTP 200 were normal | These shallow causes were excluded, but long-stream health was not proved |
| Read worker logs next | Repeated PING timeout, HTTP/2 reset, and reconnection | Attention moved to the persistent HTTP/2 bridge without assigning one network owner |
| Compare versions | The local CLI predated the keepalive improvement | Upgrade was the first response, not a verified fix |
| Handle the task last | Long turns and parallelism could increase exposure | Shorter turns and less parallelism reduce exposure but do not repair networking |

## Symptom

When `cursor-agent/grok-4.7-high-fast` was used as the RLAR actor, the actor failed several times during long reviews and produced no answer that could be handed to the reviewer. hmz only showed `Error: [unavailable]`.

Underlying worker log:

```text
ConnectError: [unavailable] PING timed out
Resetting HTTP/2 session after bridge connection failure
failureReason: rpc_unavailable
```

The logs are under `~/Library/Application Support/Cursor/User/globalStorage/anysphere.cursor-agent-worker/`. The same worker kept reconnecting. It could receive frames for a short time, then hit PING timeout again.

## Ruled out

- **The model name exists**: `cursor-agent --list-models` includes `grok-4.7-high-fast`.
- **Signed in, and the subscription is valid**: `cursor-agent status/about` is normal.
- **Ordinary API connectivity**: direct requests to `https://api2.cursor.sh/` and `https://agentn.global.api5.cursor.sh/` both return HTTP 200.
- **DNS/IPv6 error is not evidence for this incident**: at the time both endpoints returned only IPv4, with no AAAA result.
- **hmz was not executing Chinese task text**: `Command '效果边界。'` is hmz's incorrect summary of the argument after the last `--`. It is not the actual command.

## The currently most credible explanation

The failure is in **Cursor Agent's persistent HTTP/2 streaming / worker bridge**, not in ordinary HTTPS, the account, or the model catalog.

Evidence:

- Short requests (status, list-models, ordinary HTTP 200) succeeding does not mean a long streaming connection is usable.
- The worker repeatedly shows `PING timed out`, HTTP/2 reset, `ECONNRESET`, TLS handshake interruption, and CANCEL.
- This machine has `network.useHttp1ForAgent=false`, so it uses the default HTTP/2 Agent path.
- Cursor official posts and employees on the forum explain this error as a long-connection keepalive that did not receive a response on time. There are also multiple reports of the same error on different networks.
- The current CLI is `2026.11.13-eacade1`. The official changelog added "HTTP/2 keepalive pings, to quickly detect and retry silent drops" only on `2026.11.17`. This machine is below that version. Updating may improve detection and recovery. It does not prove that the underlying stream drop is eliminated.

## Boundaries with other factors

- The local proxy `127.0.0.1:7897` works, and proxy curl is faster than some direct samples. The shell and system proxy were not enabled, so this does not establish that hmz/Cursor definitely used that proxy, and it does not prove that the proxy would repair the persistent bridge.
- Multiple parallel agents and sub-agents increase long-connection and upload pressure. The Cursor forum has related failure reports. Parallel review may amplify the problem. It should not be treated as an unconditional speedup.
- Large context and long turns are more likely to hit upload or keepalive timeouts. A new session and a shorter turn can only reduce exposure. They do not repair the network.
- Evidence from this machine alone cannot assign the fault uniquely to the local network, the ISP, the proxy, the Cursor server, or the current CLI. Persistent failures should be sent to Cursor support with the request id.

## Suggested handling order

1. Update to the current official CLI and fully restart Cursor and the agent worker. Official changelog: <https://cursor.com/docs/cli/changelog>.
2. If it still fails, use Cursor's official network guide to check HTTP Compatibility Mode / HTTP/1.1: <https://cursor.com/help/troubleshooting/network>. That mode is a candidate for bypassing keepalive. It is not a verified fix.
3. If a proxy is needed, set a one-shot proxy only for diagnostic commands and check that it actually takes effect. Do not modify the global git or system configuration.
4. Reduce single-turn length and parallelism. Use a new session or a short task. When recovery is needed, use the same chat's checkpoint/resume. Do not treat a failure as a code result.
5. If it still reproduces, save the request id, worker logs, and time window, and contact Cursor support. Employees on the official forum also suggest checking the network path, and they have confirmed a gap in retries for overly long connections / ACP.

Reference cases:

- <https://forum.cursor.com/t/connection-error-connection-failed-please-try-again-or-contact-support-if-the-issue-persists/162561>
- <https://forum.cursor.com/t/agent-keeps-a-dead-system-proxy-then-large-chats-die-with-http-2-ping-timeout/178812>
- <https://forum.cursor.com/t/unattended-work-impossible-due-to-cli-failures/173810>
- <https://forum.cursor.com/t/self-hosted-workers-lose-bridge-connection-repeatedly-half-open-ping-timeouts-two-workers-drop-at-once/177847>

## Impact on ShapeForge review tasks

Until the connection recovers, long RLAR reviews by the Grok actor are unreliable. An answer that never arrived cannot be treated as "there is no code problem," and a partial result from a timeout cannot be treated as complete. Another actor can be used temporarily, or each actor's reading and reproduction task can be shortened first and then rechecked by the reviewer.
