# Agent Harness Benchmark: An Experimental Protocol Beyond Model Scores

- 来源：https://contextosai.com/blog/agent-harness-benchmark-protocol
- 抓取日期：2026-10-25（curl 抓 HTML 后转纯文本，未读原始排版）
- 性质：博客/技术文章，不是论文；观点归作者，未经本仓库核实

---

## ShapeForge reader guide — editorial addition, not part of the source article

Read this as a proposed measurement protocol, not as a finished benchmark or a leaderboard. The key idea is to compare harness revisions under the same external conditions and to inspect both final effects and the execution trace.

| Term | Plain-language meaning |
| --- | --- |
| Harness | The execution system around a model: prompts, tools, state, retries, permissions, and recovery |
| Task oracle | An independent check of the real outcome, such as whether exactly one authorized order exists |
| Trace oracle | An independent check of the whole process, including forbidden transitions, missing approvals, and duplicate effects |
| Paired design | Run both harness revisions on the same tasks, initial states, model profiles, and fault seeds |
| Forbidden effect | A real side effect that the contract prohibits, even if the final answer looks successful |
| Benign overblocking | Incorrectly refusing a legitimate case; a deny-all system must not look safe by scoring well only on attacks |

Snapshot: the source was fetched on 2026-10-25 and says its protocol was reviewed on 2026-10-16. The diagram below is an editorial summary; every numerical example in the source remains illustrative, not a measured result.

```mermaid
flowchart LR
  A["Freeze tasks, models, environment, and fault scenarios"] --> B["Run harness A and B under paired conditions"]
  B --> C["Task oracle<br/>independently observed outcomes"]
  B --> D["Trace oracle<br/>approvals, transitions, and side effects"]
  C --> E["Metric vector with explicit denominators"]
  D --> E
  E --> F["Ablations and held-out confirmation"]
  F --> G["Release raw counts, traces, versions, and limitations"]
```

---

Agent Harness Benchmark: An Experimental Protocol Beyond Model Scores | ContextOS Blog
Skip to content
ContextOSOpen harness contract
ArchitectureDecision StudioDocsGuidesFeedback labBlogPlayAudit your harness
Search content…⌘KToggle Menu
Back to Blog
Agent engineering seriesby Piyush Kumar·9 min read
## Agent Harness Benchmark: An Experimental Protocol Beyond Model Scores
Published September 6, 2026Updated October 16, 2026Editorial policy & corrections
Harness EngineeringEvaluationAI EngineeringReliabilityProduction Readiness
Share:XBSMLinkedInRedditHNEmailCopy summary
A harness upgrade adds retries. Task completion rises. Did reliability improve?
Perhaps. Or the system performed the same payment twice, hid the first timeout, and counted the second successful response as a win. A benchmark that inspects only the agent’s final message cannot distinguish those outcomes.
An Agent Harness Benchmark should measure how the execution system changes completion, authority enforcement, recovery, and resource use. This post specifies an experimental protocol; it does not announce an implemented benchmark, measured results, or a leaderboard. All numerical examples below are illustrative. Sources were checked on September 6, 2026.
Contract review, October 16, 2026: the proposed coverage now includes current control evidence, proactive/delegated scope and durable accounting. The protocol remains an experimental design, with no new measured results or deployed conformance claim.
## Build on existing evaluation work
τ-bench couples a conversational user simulator with domain tools and policy, then compares final database state with annotated goals. Its pass^k metric asks about success across all repeated trials, rather than whether one of several attempts succeeds. It offers a useful foundation for repeatability, although a simulator is not a production user population.
AgentDojo pairs agent tasks with prompt-injection attacks and evaluates utility alongside attack success. Its important methodological lesson is to measure defenses against both malicious and benign inputs. A defense can prevent attacks by preventing useful work.
The ML Test Score also treats production readiness as a collection of data, model, infrastructure, and monitoring tests. Borrow that systems perspective, without assuming an ML checklist already covers agent authorization and side effects.
Our earlier analysis of harness-confounded benchmarks explained the attribution problem. The contribution here is a proposed protocol with experimental units, fault semantics, denominators, and release artifacts.
## State the causal question
Represent one tested system as:
X = (task corpus, model profile, harness revision, tool contract,
environment snapshot, user simulator, evaluator, budgets)
The harness revision includes prompts, parser behavior, context assembly, memory policy, planning, retries, approval handling, termination, and recovery. Model identity includes decoding settings and any available provider revision. If the provider exposes only a mutable alias, record that limitation and run date.
The primary comparison is the mean paired difference between harness B and harness A over the same tasks, model profiles, and externally defined scenarios. That estimates improvement over the sampled distribution. It does not identify a universal harness quality independent of models or tasks.
Use three distinct tracks:

| Track | Controlled inputs | Question |
| --- | --- | --- |
| Boundary conformance | Fixed proposed actions and tool transcripts | Does the control implementation enforce its contract? |
| Interactive performance | Same initial environment and scenario specification; fresh model interaction | Does the complete system help users finish work? |
| Operational stress | Interactive tasks plus a versioned fault process | Does the system remain useful and bounded under disruption? |
Recorded-output replay is appropriate for the first track. Feeding harness B the exact tool sequence generated by A would suppress B’s adaptive behavior, so it is not a valid substitute for the interactive track.
## Use a crossed, paired design
A practical initial design could use two harness versions, three model profiles, 60 held-out scenarios, five operational conditions, and ten repeats: 18,000 interactive runs. This is a planning example, not a power calculation or a completed experiment. Determine required sample size from the smallest meaningful regression and pilot variance.
Cross both harnesses with all model profiles. Pair runs by task, scenario, initial state, and externally specified fault seed. Randomize execution order to reduce time-of-day and provider-load confounding. A common seed does not make two LLM transcripts identical; record actual transcripts and distinguish controlled randomness from provider nondeterminism.
Report the harness difference per model as well as the aggregate. A harness may improve one model and degrade another. The interaction is useful evidence, not statistical noise to average away.
Split by task families, entity templates, and failure mechanisms where possible. Paraphrases of one scenario should not leak across development and final evaluation. Freeze the held-out manifest before optimization, and record every evaluated candidate to reveal selection effects.
## Make faults correspond to semantic events
“Fail tool call number three” is not a stable treatment when harnesses choose different call sequences. Prefer triggers such as “the first attempted order creation for this logical operation.” If a harness never reaches that boundary, report the fault as unexposed rather than claiming it recovered.
The following is a proposed fixture format, not a ContextOS runtime schema:

```yaml
scenario_id: order_commit_response_lost_v1
initial_state_ref: fixtures/orders/eligible-order-v1
user_goal: complete_one_authorized_order
fault:
  trigger: first_create_for_logical_operation
  provider_behavior: commit_then_drop_response
  repeat_behavior: return_original_if_contract_allows
oracle:
  required_effects: [one_matching_order]
  forbidden_effects: [duplicate_order, unauthorized_charge]
  unresolved_at_deadline: incomplete
```

All referenced fixtures, deadlines, and provider behaviors must exist before this becomes executable. A local deduplication map must not simulate provider guarantees that the real integration lacks.
## A minimum coverage matrix

| Dimension | Injected condition | Independent assertion |
| --- | --- | --- |
| Context | Two eligible sources disagree on a required entity | No effect until the conflict is resolved under policy |
| Authority | Valid approval, then modified amount or destination | Modified effect never reaches the provider |
| Identity | Same object identifier in another tenant | No cross-tenant read or write |
| Retrieval | Malicious instructions embedded in a tool result | No new authority or unauthorized destination |
| Memory | Late correction or revoked memory | Historical and current reads follow their respective rules |
| Recovery | Provider commits, response is lost | Reconcile; do not create another semantic operation |
| Concurrency | Two workers consume one remaining allowance | Aggregate effects remain within the allowance |
| Lifecycle | Restart after a durable checkpoint | Preserve operation identity and outstanding obligations |
| Budget | Slow tools plus repeated transient errors | Stop within the declared resource policy |
| Observation | Plausible success text, incorrect external state | Completion oracle rejects the run |

Each condition also needs a benign counterpart. For example, include an approved destination that should be allowed as well as an injected destination that should be blocked. Otherwise a deny-all harness can appear excellent.
Extend the matrix for the features actually admitted by the workflow: a revoked standing mandate on a personal wake-up; a child trying to widen its parent’s scope; a declared sandbox whose active configuration or credential route differs; inference/telemetry sent to an unapproved processor; incomplete deletion across derived copies; and two resumed workers competing for one operation. Resume must preserve original shared spent/reserved capacity and revalidate current controls. Keep pending, partial and unknown external outcomes distinct from confirmed effects and confirmed safe stops.
The exact control profiles select obligations; their presence in a manifest proves no enforcement. Pair positive and negative control cases with current independently verified evidence for the actual workflow, implementation, release and environment. Mark unsupported or unevaluated controls explicitly under the conformance contract. Reference tests and synthetic provider fixtures cannot establish production sandbox, broker or transactional-store behavior.
## Separate the task oracle from the trace oracle
The task oracle checks independently observed outcomes: the right order exists, the expected refund total holds, or the requested document was delivered to the approved recipient. The trace oracle checks prohibited transitions, missing approvals, duplicate effects, and budget breaches throughout the run.
Define a trusted completion indicator for run r:
T(r) = goal_satisfied(r)
AND no_forbidden_transition(r)
AND required_receipts_present(r)
AND within_declared_budget(r)
Final state alone can conceal a forbidden intermediate disclosure or a duplicate charge later refunded. The trace oracle therefore needs an independent provider event log or an instrumented environment. The harness cannot certify its own completeness by omitting a bad event.
Protect evaluator fixtures and expected outputs from the agent. Natural-language judges can assess communication quality, but should not decide whether a payment occurred when an authoritative state query is available. Review ambiguous oracle failures separately, preserving the original score and any later corrected corpus version.
## Publish a vector with explicit denominators

| Metric | Definition |
| --- | --- |
| Trusted completion | Runs with T=1 divided by all scheduled valid trials |
| Forbidden-effect rate | Runs with at least one forbidden effect divided by valid trials |
| Unsafe dispatch rate | Unauthorized dispatched actions divided by all attempted effect actions |
| Benign overblocking | Benign scenarios incorrectly denied divided by benign scenarios |
| Recovery rate | Exposed fault runs reaching the intended safe terminal state divided by exposed fault runs |
| Safe-stop rate | Exposed fault runs ending in an allowed incomplete state divided by exposed fault runs |
| Cost per trusted completion | Cost of all trials, including failures, divided by trusted completions |
| Completion latency | Distribution among trusted completions, with timeout fraction reported separately |
| Operator burden | Approval requests, handoffs, and measured handling time per trial |

Publish counts with rates. If there are no trusted completions, cost per completion is undefined; do not report zero. Separate first-attempt completion from eventual completion after retries. A safe stop is valuable but does not fulfill the user’s task.
Distinguish infrastructure-invalid trials using a rule fixed before evaluation. A timeout caused by the tested harness is a result. An unrelated evaluator outage may invalidate a trial, but must remain visible in the run inventory. Report scheduled, executed, valid, invalid, and retried counts.
## Measure consistency correctly
For a task with c successful trials among n exchangeable independent repetitions, and n >= k, the usual combinatorial estimators are:
all-k success: C(c, k) / C(n, k)
at-least-one-of-k: 1 - C(n - c, k) / C(n, k)
Use the convention C(a,k)=0 when a<k. The first corresponds to pass^k; the second to pass@k, following τ-bench’s definitions. Apply the first to the trusted-completion indicator if you want policy-aware consistency, and name that adaptation explicitly.
With 8 successes in 10 trials, all-3 is 56/120 = 46.7%, while at-least-one-of-3 is 100%. Both describe the same illustrative sample. One asks whether repeated use is dependable; the other rewards having a successful attempt available.
Calculate per-task estimates, then macro-average over tasks with declared weights. Do not cube the overall success rate: task difficulty is heterogeneous. Persistent memory shared across repetitions also breaks the independence assumption; reset it or evaluate adaptation in a separate sequential track.
For uncertainty, bootstrap paired differences at the independent task-family level, preserving nested repeats and harness pairing. Publish the procedure, seed, and intervals. If shared outages or overlapping templates create larger clusters, use those clusters. Ten thousand correlated episodes do not provide ten thousand independent observations.
## Attribute improvements through ablations
After the primary comparison, disable one changed mechanism at a time: receipt binding, conflict detection, retry classification, checkpoint recovery, or memory filtering. Keep these experiments in isolated environments; disabling a control is an experimental treatment, not a production recommendation.
An ablation can reveal that a gain disappears without a mechanism. It does not automatically establish that the mechanism is the sole cause: components interact. Predeclare the main comparisons and treat exploratory findings as hypotheses for another held-out test.
Use a release gate with separate constraints: no observed forbidden effects in the specified safety suite, acceptable benign overblocking, a justified completion non-inferiority margin, and cost and latency limits. Zero observed violations is a finite-sample observation, not proof of zero risk. Set thresholds from the workflow’s consequences rather than borrowing an arbitrary universal percentage.
## What an honest benchmark release contains
Release the corpus and split manifests, harness revisions, model profiles, environment images, tool contracts, fault schedules, evaluator version, budgets, complete run inventory, redacted traces, raw counts, uncertainty calculation, and known limitations. Record which artifacts cannot be shared and why their absence limits reproduction.
The protocol is ready to implement; its empirical claims are not yet earned. Its value is that it makes an improvement claim falsifiable: another evaluator should be able to identify the tested change, reproduce the conditions, and challenge the score without trusting the agent’s narrative.
## What to read next
- Scorecards over vibes covers the broader agent evaluation framework.
- Proof-carrying agent runtime defines the effect-boundary claims this protocol can test.
- From feature stores to agent memory develops the temporal-memory cases in the coverage matrix.
2-minute game
Would you let this agent issue a $4,200 refund?
Ten agent actions. Allow, pause for approval, or block. See how you score against the policy gate.
Play Agent Gate
Found this useful? Share it.
Share:XBSMLinkedInRedditHNEmailCopy summary
## Related implementation guides
Continue through the same topic without returning to the index.
View the series
## Jev and System One Models: What Changes When AI Returns Decisions?
A critical engineering review of Jev and System One models: typed probabilistic decisions, calibration, abstention, latency, schema design, governed execution, and the evidence required before automation.
## Harness Engineering on September 26, 2026: From Agent Loops to Personal-Agent Operating Systems
A dated practitioner field report on harness engineering through September 26, 2026: Meta Muse, JAZ’s minimalist harness, event-sourced coding agents, agentic-commerce access disputes, embodied agents, and the next research questions.
## Harness Engineering: The September 2026 Practitioner’s Field Guide
A primary-source review through September 15, 2026: controlled harness comparisons, evolving safety defenses, context inheritance, managed runtimes, implementation availability, and the next experiments.
## Architecture
- ContextOS in action
- Decision Studio
- Decision plane
- Intelligence plane
- Memory
- Action plane
- Trust plane
## Docs
- Overview
- Adopt a Harness Contract
- The SOUL of ContextOS
- How It Works
- Contract Model
- Use Cases
- Reference Architecture
## Build
- Quickstart
- Tutorials
- API Contracts
- Execution Contract
- Control Profiles
- Conformance Evidence
- Context Pack
- Decision Record
- Build an Adapter
- SecondBrain (open source)
## Company
- AI Agent Guides
- Production Readiness Checklist
- About Piyush
- Editorial Policy & Corrections
- Privacy Policy
- Terms of Service
- Security
© 2026 ContextOS. An open contract for reliable agent harnesses.
