[English](trustworthy-llm-harnesses-笔记.en.md) | [简体中文](trustworthy-llm-harnesses-笔记.md)

# Notes on *Trustworthy LLM Harnesses*: source, abstract, and acquisition status

Search and collation date: 2026-10-25. **These notes rely only on publisher/aggregator metadata and the full abstract. The full text has not been read.**
Anywhere a claim, proof, or experimental detail from the body is involved, it is marked "abstract-level." It cannot be cited as verified content.

## What to read here, and what the abbreviations mean

These notes primarily record what was found, what the abstract says, and why the full text still cannot be cited. Section 4 is abstract-level interpretation only; section 6 covers neighboring materials, not content from this paper's body.

| Abbreviation or term | One-sentence meaning |
| --- | --- |
| LLM | Large language model. The article discusses behavior produced jointly by the model and an external execution system within an agent |
| Harness | The execution layer that assembles context, exposes tools, manages state and retries, and checks intermediate results |
| Trajectory | The complete run from context, actions, and tool results to final state, not just the final answer |
| Paired contrast | Compare two harnesses on the same tasks, model, environment, and budget |
| Pareto profile | Report correctness, efficiency, safety, and other dimensions side by side instead of one leaderboard score |
| Preprint / DOI | Preprint / digital object identifier. Having a DOI does not imply peer review |

> Snapshot note: metadata, citation count, and PDF availability are snapshots from 2026-10-25. The diagram below is an editorial sketch of the measurement idea in the abstract, not an experimental flow copied from the full text.

```mermaid
flowchart LR
  F["Fix model, task distribution, environment, budget, and evaluator"] --> A["Harness A"]
  F --> B["Harness B"]
  A --> R["Paired runs on the same tasks"]
  B --> R
  R --> O["Independently evaluate outcomes and full trajectories"]
  O --> V["Compute paired differences per metric"]
  V --> P["Report a multidimensional Pareto profile<br/>not one aggregate score"]
```

## 1. How I learned of it

While searching the literature for this repository's "trusted harness" direction, the first-round query
`trustworthy agent harness scaffolding LLM agents evaluation paper 2025 2026` returned this record,
with a title, a date, and a DOI. I then failed to download the PDF (see section 5), so the paper index kept only the link and marked it "original unread."
This pass also added checks of the author, the abstract, and secondary literature.

## 2. Verified metadata

| Field | Value | Source |
| --- | --- | --- |
| Title | Trustworthy LLM Harnesses: A Measurement Framework for Correctness, Quality, Efficiency, Reliability, Robustness, Safety, and Fairness | OpenAlex / preprints.org |
| Author | Shudong Sun (single author) | OpenAlex `authorships` |
| Affiliation | Statistics and Data Science GIDP, University of Arizona (page abstract signed shudongsun@arizona.edu) | preprints.org page abstract |
| Publication date | 2026-10-14 | OpenAlex `publication_date` |
| Type / status | preprint, **not peer-reviewed** | OpenAlex `type=preprint`; preprints.org marks "Not peer-reviewed version" |
| Citation count | 0 (queried 2026-10-25) | OpenAlex `cited_by_count` |
| DOI | 10.20944/preprints202610.1366.v1 | Search result and OpenAlex |
| Keywords | large language model agents; AI harness evaluation; trustworthy AI; robustness; fairness; reproducibility | preprints.org page abstract |

## 3. Full abstract (returned by OpenAlex, original English)

> Large language model (LLM) agents are no longer deployed as bare models. They run inside an execution
> harness, the control layer that assembles context, exposes tools, manages memory and state, schedules
> retries, and verifies intermediate results. Because the harness determines what the model sees and what its
> outputs are allowed to do, observed agent behavior is jointly produced by the model and the harness, yet
> prevailing benchmarks attribute it to the model alone. We study the problem of harness evaluation: holding
> the model, task distribution, environment, budget, and evaluator fixed, how can the contribution of the
> harness be isolated, and what does it mean for a harness to be trustworthy? We formalize the harness as a
> trajectory-generating policy and define the harness effect as a paired, metric-indexed contrast. We then
> develop measurement principles along seven dimensions—outcome correctness, quality, efficiency, reliability
> and reproducibility, robustness, safety, and fairness—each targeting the specific mechanisms through which a
> harness influences agent behavior, and grounded in established results from statistical evaluation,
> efficient inference, certified robustness, and fair learning. A set of elementary propositions clarifies when
> paired designs reduce variance, how approximate verification bounds correctness loss, why marginal subgroup
> gaps can mislead, and how differential evaluator bias contaminates harness comparisons. We conclude with a
> reference protocol and argue that harness quality should be reported as a Pareto profile rather than a single
> leaderboard score.

## 4. Abstract-level points (not conclusions of the full text)

1. **The problem definition matches this repository**: observed agent behavior is a joint product of "model × harness," but common benchmarks assign both the credit and the blame to the model.
2. **Isolation method**: hold the model, task distribution, environment, budget, and evaluator fixed, formalize the harness as a trajectory-generating policy, and **define the harness effect as a paired, metric-indexed contrast**. This points the same way as plan-02's "same-seed pairing + frozen configuration."
3. **Seven measurement dimensions**: outcome correctness, quality, efficiency, reliability and reproducibility, robustness, safety, and fairness.
   Each dimension targets a concrete mechanism by which the harness influences behavior, rather than stacking one total score.
4. **Several propositions (the abstract only gives the topics)**: when a paired design reduces variance; how approximate verification bounds the loss of correctness;
   why marginal subgroup gaps can mislead; **how differential evaluator bias contaminates comparisons between harnesses**.
5. **Report form**: give a reference protocol, and argue for a **Pareto profile** rather than a single leaderboard score.

Below, `plan-01/02/05/08` are repository work-package identifiers, not sections or conclusions of the paper; an arm is one configuration branch of a controlled comparison. These mappings remain abstract-level transfer hypotheses.

The connections most useful to this repository (abstract-level inference; the details can be confirmed only by reading the full text):

- **"Differential evaluator bias contaminates the comparison"** corresponds directly to plan-05: if the judge, self-check, and evaluation paths of the two groups are inconsistent, the harness effect that comes out contains a judge difference. Our `reviewer`, self-check, and remote evaluation endpoint should all be treated as potential bias sources.
- **A Pareto profile rather than a single score** is the external basis of plan-08's "five-axis metrics are not composed into a score".
- **"Approximate verification bounds the loss of correctness"** corresponds to plan-01: sampled differential checking is not a proof. It has to be able to give an error bound.

## 5. Acquisition status of the full text and other introductions

**The PDF is still not obtained.** Attempt log (all ordinary HTTP requests; no bypass of anti-bot, captcha, or a paywall):

| Attempt | Result |
| --- | --- |
| `https://www.preprints.org/manuscript/202610.1366/v1/download` | 403 (Akamai) |
| `https://www.preprints.org/manuscript/202610.1366/v1` (with a browser UA) | 403 |
| `https://www.preprints.org/frontend/manuscript/f14d1abba2f739cb110f1a94fa191eb1/download_pub` | 403 |
| OpenAlex `locations` | Only the DOI landing page, `pdf_url=None`, no other mirror |
| Semantic Scholar Graph API | 429 rate limit; retries were not continued |

**No independent blog or technical article introducing it was found.** The queries used include:
`"Trustworthy LLM Harnesses" measurement framework`, `"preprints202610.1366" OR "10.20944/preprints202610.1366"`,
`"Trustworthy LLM Harnesses" correctness quality efficiency reliability robustness safety fairness author`,
`LLM harness measurement framework … blog 2026`, `Shudong Sun University of Arizona harness LLM agents preprint`,
`"harness effect" "trajectory-generating policy"`.
Every hit was a preprints.org page, the DOI, or the aggregator itself. There was no commentary by another author, institutional news, tutorial, or citation (OpenAlex citation count 0).
This only shows that "this search did not find any." It does not prove that none exist.

## 6. Adjacent material added because of that (not an introduction of this paper)

These materials discuss the same problem domain (measurement and audit of a harness), and they are easier to read or obtain:

| File | What it is |
| --- | --- |
| `2605.14271_auditing-agent-harness-safety.pdf` | HarnessAudit: audits boundary compliance, execution fidelity, and system stability of a full execution trajectory; 210 tasks, 8 domains; points out that "task completion" and "safe execution" disagree, and that violations accumulate as the trajectory grows |
| `2605.27922_harness-bench.pdf` | Harness-Bench: compares **configuration-level** harness effects under a shared task environment, budget, and protocol; 106 sandbox offline tasks, 5,194 trajectories |
| `2609.05736_beyond-prompts-tool-agent-harness.pdf` | Resource-constrained harness selection under a fixed model; reports held-out lift, worst-condition improvement, repeatability, and RelLift95(B). Closest to this repository's "effects should be estimated conservatively". Here, held-out lift is improvement on held-out tasks, and RelLift95(B) is a conservative lower-bound estimate of the selected harness's gain under budget B |
| `articles/contextos_agent-harness-benchmark-protocol.md` | Blog: the Agent Harness Benchmark protocol, requiring explicit denominators (trusted completion, forbidden-effect rate, benign overblocking, and so on) |
| `articles/hugobowne_how-evals-are-central-to-harness-engineering.md` | Blog (Antaripa Saha / Hamel Husain / Hugo Bowne-Anderson, 2026-09-01): evals are the core feedback mechanism of harness engineering |

The three closest items already in the index are still `2604.25850` (Agentic Harness Engineering, AHE), `2609.00006` (harness source anatomy), and `2510.11977` (Holistic Agent Leaderboard, HAL).

## 7. Citation advice

- It can be cited as a reference for the formalization of "the harness as an independent measurement object." **Do not** treat it as experimental evidence or as a basis that the method has been validated.
- It is a single-author, not-peer-reviewed preprint with zero citations within 11 days of publication. Claims and proofs can be used only after the full text has been read and checked.
- If the full text is obtained later, first check the actual assumptions and proofs of the four propositions listed in section 4, then decide whether to write them into any design under `docs/可信harness/`.
