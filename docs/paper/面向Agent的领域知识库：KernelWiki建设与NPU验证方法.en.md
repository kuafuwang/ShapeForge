[English](面向Agent的领域知识库：KernelWiki建设与NPU验证方法.en.md) | [简体中文](面向Agent的领域知识库：KernelWiki建设与NPU验证方法.md)

# An agent-facing domain knowledge base: building KernelWiki and an NPU verification method

Date: 2026-10-27

> **Research goal**: take KDA's middle layer **KernelWiki** as the engineering representative, and combine the work on knowledge, skills, experience, memory, and evidence bases in the current paper guide, to answer a stricter question: **how do we build an agent-facing NPU domain knowledge base, and verify that its content is reliable, retrieval is correct, injection has a net benefit, and it can be withdrawn when it fails, rather than only accumulating a warehouse of documents?**
>
> **Boundary**: this document is a methodology and a verification design. It does not implement a knowledge base, and it does not run a model-generation experiment, a GPU/NPU, a paid A/B, an install script, or an agent that downloads a repository. Paper numbers are the original authors' definitions, and KDA numbers are the team/project definition, not a reproduction in this repository.

## 0. A one-page guide

### 0.1 The core judgment

**An agent-facing domain knowledge base is not "a document collection + vector retrieval." It is a lifecycle system with evidence, scope, version, permission, retrieval, verification, and an exit mechanism.**

| Proposition | Why it cannot hold directly | Evidence that must be added |
| --- | --- | --- |
| The knowledge content is correct, so it should be injected | It may belong to another chip, compiler, shape, or bottleneck | The applicability of target/version/operator/shape, and a hard retrieval filter |
| Related knowledge was retrieved, so it will help | It may be duplicate, too long, stale, hide the contract, or contain an answer/injection | A query gold set, a context budget, exclusions, and leak and injection checks |
| The score rose after injection, so the knowledge is correct | It may overfit a public task, exploit a weak oracle, or change the search budget | An independent oracle, a same-budget pair, a hidden/held-out task, and anti-cheat |
| It was useful once, so it should be kept forever | The model, compiler, hardware, baseline, and the policy frontier all change | A version fingerprint, re-verification, a removal test, retirement, quarantine, and rollback |
| More entries make a better library | Noise, conflicts, and token cost also increase | The net benefit of accepting a candidate, the negative-transfer rate, retrieval precision, and maintenance cost |

```mermaid
flowchart LR
  A["Raw sources: papers, code, runs, and passages"] --> B["Entry draft: content, scope, version, and evidence pointers"]
  B --> C{"L0/L1: do source and content pass?"}
  C -->|No| X["Keep unknown, quarantined, or returned; never active"]
  C -->|Yes| D["L2: retrieval gold set and context acceptance"]
  D --> E["L3: same-budget pairs verify net injection benefit"]
  E --> F["Active: retrievable only inside the declared scope"]
  F --> G["L4: reverify, narrow, withdraw, or retire after version changes"]
  G --> B
```

| Term | One-sentence meaning |
| --- | --- |
| RAG | Retrieval-augmented generation: put retrieved material into context; similarity is neither factual correctness nor benefit |
| Schema | The structural contract of entry fields, types, and required conditions; it does not prove field content is true |
| Active | An entry has passed admission inside its currently declared scope; it is neither permanent nor an honor label |
| Quarantine | Keep a suspect entry outside trusted retrieval pending review instead of deleting its history |
| Gold set | An authoritatively confirmed set of queries and entries that should be returned or excluded, used to accept retrieval |
| Injection | Actually deliver knowledge into a model input; delivery is neither understanding nor benefit |
| Scope | The chip, version, operator, shape, and bottleneck range in which an entry applies |

### 0.2 A five-layer verification model

![知识库五层验证模型：来源、内容、检索、注入效果与生命周期](assets/kernelwiki-npu/01-five-layer-validation.svg)

| Layer | The claim to verify | A typical counterexample | What cannot replace it |
| --- | --- | --- | --- |
| L0 source integrity | An entry can return to the original code, paper, run, and a concrete fragment | The source does not exist, the summary distorts the original, the hash does not match | A model self-report, a citation count, similar text |
| L1 content and scope | The content is true inside its declared range, and the boundary and unknown items are explicit | A fact of chip A is used for chip B; a tail conclusion was measured only on a divisible shape | "Official documentation," "it used to work," passing on a single shape |
| L2 retrieval and context | It appears when it should, it does not appear when it should not, and what is delivered is readable and usable | A wrong-version entry ranks first; a hidden answer leaks; a long text crowds out the contract | Vector similarity, a retrieval hit count, a fixed Top-k |
| L3 injection effect | Under the same budget it improves the target metric and does not regress on other dimensions | Correctness rises but cost explodes; training tasks rise and held-out tasks fall | The best one-time speedup, library size, an agent self-rating |
| L4 lifecycle | A version change can trigger re-verification, narrowing, withdrawal, and replay | A new compiler still recalls an old pragma; an entry is deleted but the index still injects it | Only appending and never retiring, overwriting history, a "latest" with no snapshot |

### 0.3 Evidence marks

- **[代码]**: a source/file fact that can be checked in a specified local project snapshot; it means only that this round read and checked it, and it does not mean compile, test, or run passed.
- **[论文]**: what the original paper's authors claim; a number must keep the task, model, baseline, budget, target, and aggregation definition, and it is not a reproduction in this repository.
- **[访谈]**: a team self-report or an interview write-up, and it cannot be treated as an independent controlled experiment.
- **[推断]**: an NPU design or verification plan proposed by this document, not an existing system capability, and it does not predict an experimental result.
- **[未知]**: the material is insufficient or this round cannot recheck it, and it cannot be judged; unknown must not be converted into a pass, no risk, or zero regression.

**Local evidence coordinates (read-only this round)**:

| Mark | Local snapshot and use | Citation rule |
| --- | --- | --- |
| `KDA` | [`/Users/kuafu/CLionProjects/kda/`](/Users/kuafu/CLionProjects/kda/README.md), commit `acdd79343c5e9d0c7cb96289f26fd3f1051ce785` | The root of the KDA flow documents |
| `KW` | [`/Users/kuafu/CLionProjects/kda/skills/KernelWiki/`](/Users/kuafu/CLionProjects/kda/skills/KernelWiki/README.md), commit `76d27b56f804e7e7295d4c570e1e5d7eef4b0a75` | **A code path in §2 that does not otherwise write a root is relative to `KW`**; line numbers belong to that snapshot |
| `CAKE2` | [`/Users/kuafu/CLionProjects/dsl_for_llm/cannbot/plugins-community/collaborative-agent-kernel-evolution/`](/Users/kuafu/CLionProjects/dsl_for_llm/cannbot/plugins-community/collaborative-agent-kernel-evolution/agents/cake.md), the repository commit is `2b60dd86aa90b148ac0fa3233303479641f0f8f8` | Used only to check the current plugin snapshot, and it cannot replace the full CANNBot-CAKE paper or prove its complete implementation |

§4 uses seven other read-only project snapshots. The short name is the path prefix in that section's table (CAKE2 is in the table above):

| Mark | Local snapshot | commit |
| --- | --- | --- |
| `AHE` | `/Users/kuafu/CLionProjects/dsl_for_llm/agentic-harness-engineering/` | `8b2a55d97590363fe50c3cc6b5e833b020a4bb4c` |
| `MRSI` | `/Users/kuafu/CLionProjects/dsl_for_llm/ModularRSI/` | `ed1e545bc60f050b404474e51ee18021777a0e23` |
| `DVK` | `/Users/kuafu/CLionProjects/dsl_for_llm/daVinci-kernel/` | `9ba953acc591028ff4f073c6f9f62f56a5ef66d3` |
| `AKG` | `/Users/kuafu/CLionProjects/dsl_for_llm/akg/` | `5aa15f3fe4d856eb60cd3b27447e04f5f1fb4dff` |
| `NPUKB` | `/Users/kuafu/CLionProjects/dsl_for_llm/NPUKernelBench/` | `6b842167995b057cdfaa6fc7dddc51e5692f4667` |
| `MKB` | `/Users/kuafu/CLionProjects/dsl_for_llm/MultiKernelBench/` | `460a972c9be7ce18035984321d38b910e27df95f` |
| `FI` | `/Users/kuafu/CLionProjects/dsl_for_llm/flashinfer/` | `b92f1129554c2dfc5c9c993867ddc50f4b6aedd5` |

These snapshots prove only "the path is written this way." They do not prove the code is enabled, that tests passed, or that it is effective on a real target; this round did not compile, did not run, and did not run tests.

`/tmp/dsl_research/*` is only a reading aid of already extracted PDF text, and it is not independent evidence; a quantitative conclusion of this document returns to the section/table of the listed local PDF. Other internal study notes are used only to locate, and are not a second-hand proof of an external fact. A paper link existing, a code path existing, and "the content is correct / the effect passed" are three different things.

The main reading entries: [`可信 harness 论文导读`](../可信harness/papers/导读.md), [`论文价值评估`](论文价值评估.md), [`NPU 与昇腾资料`](NPU与昇腾资料.md). Interview material: [《跑掉四五千万人民币等值 Token 之后……》](<../一个公众号的论文解读/跑掉四五千万人民币等值 Token 之后，两位英伟达工程师重新理解了 Agent：代码不是护城河，时间才是.pdf>), which is a second-hand write-up, and its self-report nature is kept when cited.

### 0.4 Document map

| Part | The question it answers | Who should read it directly |
| --- | --- | --- |
| §1 Knowledge types | How documents, RAG, memory, skills, experience, and an oracle differ | The knowledge-base product and engineering owner |
| §2 KDA / KernelWiki | How a real project curates, traces, and retrieves, and what the effect evidence and the gaps are | Someone who wants to design with KDA as the representative |
| §3 Paper methods | How each paper produces, verifies, retrieves, compresses, and withdraws knowledge | Someone doing a literature review and method selection |
| §4 Open-source source comparison | In a production system, which piece of code blocks knowledge and which piece of code lets it through | Someone who wants to judge whether a mechanism really landed |
| §5 NPU reference architecture | How the entry schema, state machine, index, and context should be designed | Someone preparing to write a design document or a prototype |
| §6 Verification plan | How to prove the content is reliable, retrieval is correct, injection is beneficial, and it can be withdrawn | The verification owner, and the evaluation and trusted-harness lead |
| §7 RMSNorm example | How one piece of knowledge goes from a run to active/narrowed/retired | Someone who wants to see an end-to-end instance |
| §8–9 Route and checklist | What to do first next, when a real device is needed, and how to review | The project-progress and release owner |

## 1. What a domain knowledge base actually is

### 1.1 It is not one kind of thing. Several kinds of knowledge work together

| Knowledge type | An NPU example | The most suitable carrier | The minimum admission evidence | The main failure mode |
| --- | --- | --- | --- | --- |
| API / ABI fact | A load/store signature, parameter order, dtype/space, launch rules | The current-version schema + a minimal compilable example + a link to the original | The current toolchain parses/compiles, and the source is checked | A compiler/DSL version change |
| Hardware hard constraint | UB/L1 capacity, alignment, core count, supported instructions, mask rules | A machine-checkable target profile | A static negative case + a target measurement / official-spec check | The chip, resource model, or runtime changes |
| Operator-structure example | RMSNorm two-pass, online softmax, a reduction skeleton | A small but complete example + an input domain + a golden + a shape list | Compile, numerics, tail, and the real path pass | The operator structure, shape/domain, or backend differs |
| Optimization experience | A before/after diff of double buffer under some bottleneck | A tuple of bottleneck / applicability / code diff / baseline / noise / cost | Correct, and the measured gain exceeds noise, preferably with a removal test | The target, baseline, bottleneck, version, or policy frontier changes |
| Failure counterexample | Filling a tail with 1, a missing wait, an illegal alias, a silent fallback | A minimal failure fixture + the expected diagnosis + a legal control | The failure is replayable; the correct control is not falsely killed; after the fix it becomes a regression | The verifier changes, or a counterexample is mistaken for an optimization suggestion |
| Raw evidence | A PR diff, a compile log, a profile, a run before it was hidden, a paper fragment | An immutable artifact + a hash + a source pointer | The bytes can be rechecked, and the owner and time are explicit | Deletion, rewriting, lost context, cannot be replayed |
| Workflow / diagnostic procedure | The troubleshooting steps of compile→numerics→profile, and the available tools | An executable procedure/skill + an input/output contract + a test | It executes and passes inside a sandbox, and the failure route is correct | The tool interface, permission, or runtime environment changes |
| A suggestion the model wrote itself | "Should switch to a larger tile," "maybe one synchronization can be saved" | A reported/proposed queue, and it does not enter the trusted active library | It can only be a proposal waiting to be verified | Treating fluent language as fact, and reinforcing itself repeatedly |

### 1.2 A document, RAG, memory, a skill, and an experience library are not synonyms

| Form | What it mainly answers | Relation to the knowledge base of this document |
| --- | --- | --- |
| A document library | "What did a person write?" | It can be a raw source, and it does not mean the current target can use it |
| A RAG retrieval layer | "Which fragments might be related?" | It is only retrieval and delivery, and it is not responsible for content truth or net benefit |
| Agent memory | "What happened in the past?" | It may contain success, failure, and conflict; it must have provenance and a lifecycle |
| Skill / procedure | "How is the next step executed?" | It can be executed and tested, and it is not only prose knowledge |
| Optimization experience | "Under what condition is which transform effective?" | It needs a measurement, a scope, a counterfactual, and retirement, and it is not a document excerpt |
| A compiler rule | "How is lowering/checking done legally?" | It is more suitable to land in code and a corpus, rather than long-term prompt prose |
| An evaluation oracle | "How is correct/faster judged?" | It is independent of the knowledge producer, and a knowledge entry should not modify it by itself |

**[推断] The construction order should not be "pile up a vector library first." It should first decide the knowledge types, what evidence each needs, and which class of error would enter the Agent context.**

## 2. KDA / KernelWiki: building the middle layer, and an instance

### 2.1 Why KDA needs a middle knowledge layer

**[访谈]** The interview splits KDA into three layers: **the Humanize flow, KernelWiki, and fine-grained performance feedback**. **[论文]** Humanize Figure 5 gives a fourth role that cannot be omitted: **an external oracle such as FlashInfer**. Therefore KernelWiki is part of the generation system, not an independent judge.

![KDA 的流程、KernelWiki、profiling 与外部 oracle 如何协作](assets/kernelwiki-npu/02-kda-harness-layers.svg)

| Component | Its duty in KDA | What it cannot replace |
| --- | --- | --- |
| Humanize flow | Planning, implementation, independent review, and small-step iteration | It cannot replace domain knowledge and hardware feedback |
| KernelWiki | Gives the builder retrievable production experience, code, and documents | It cannot by itself prove that some experience applies to the current shape/target |
| ncu-report-skill | Turns a profile into actionable bottleneck evidence | It cannot replace a knowledge example, and it cannot give only latency and let the model guess the cause |
| External oracle / reviewer | Judges whether a candidate is correct and whether it meets acceptance and promotion conditions | It cannot be replaced by a self-rating of the knowledge base or the builder |

Other experience in the interview has a direct effect on building a knowledge base:

| Interview content | The hint for knowledge-base design | The conclusion that should not be drawn |
| --- | --- | --- |
| GAAC treats issues/PRs as context, compresses lossily after frequent migration, and the workspace becomes slop | Put stable evidence in an externally retrievable layer, and the current context carries only the necessary summary and pointer | Permanently stuff every historical conversation and the full text of every PR into the prompt |
| KernelWiki collects PRs merged in the last half year, and extracts know-how and experience | Prefer sources that have a real engineering-review trace, and save the merge SHA, the changed files, and the code assets | "Merged" equals still correct for the current hardware/version, or equals having performance evidence |
| NCU lets the Agent see DRAM/L2/SM bottlenecks, rather than only one speedup | Knowledge retrieval should carry a bottleneck dimension; optimization knowledge must be connected to measurement evidence | The knowledge base can by itself solve "correct but slow" |
| The community wishlist asks for a reproducible definition, a representative workload, and a known-best baseline | Using knowledge must freeze the task contract and the denominator first | Collecting only kernel names and the best multiple is enough to reuse experience |
| When a new model arrives, take the harness apart first, observe, and then add items back one by one | A model upgrade also needs a no-library / minimal-library baseline and an item-by-item add-back | The old knowledge base and the old retrieval rules should be kept forever unconditionally |
| Make the process and the failure trajectory public, so the community can reproduce and keep iterating | Raw success and failure evidence should both be kept, and a summary cannot cover the original | Saving only the final winner is enough to form reliable experience |

**[代码]** The flow document at the KDA root also emphasizes: the task workspace owns the code, tests, data, benchmark, and generated artifacts; a candidate is promoted only when it meets the contract and has metric evidence, and a rejection must also record the reason (`KDA:docs/agent-flow.md`). This agrees with the order "contract first, then knowledge, then independent acceptance."

### 2.2 The data flow of the current implementation: it is not one vector table

**[代码] The current implementation of `KW@76d27b56` contains at least five related but different chains**: candidate curation, source pages, wiki synthesis pages, code assets, and a derived query index. They cannot be mixed into the one sentence "the document has been stored."

![KernelWiki 的候选、来源、综合页、资产、索引与检索数据流](assets/kernelwiki-npu/03-kernelwiki-dataflow.svg)

| Layer / file | Current actual duty and owner | The mechanism useful for building an NPU |
| --- | --- | --- |
| `candidates/*.yaml` | A person or an external flow records include/defer/exclude and the reason; `generate-pr-pages.py` processes only include, and defer/exclude do not generate a source page | **Candidate qualification is separated from knowledge being active**; a new source can be deferred first, rather than automatically entering formal knowledge |
| `sources/prs/**` | Saves source facts such as the PR title, merge SHA, language, tags, changed paths, and artifact_dir | Lets knowledge return to a concrete upstream version and change, rather than leaving only a second-hand summary |
| `wiki/**` | Curated editors synthesize hardware/technique/kernel/pattern/language/migration pages; a general wiki generator was not seen currently | Allows a person/Agent to synthesize, but the editing responsibility and the evidence range must be stated clearly |
| `artifacts/**` | Another asset chain: wiki/contest/policy/allowlist → core set → fetch/extract → bundle + PROVENANCE | **Having a PR page does not equal having a code asset**; code still has to pass the core set and the file allowlist |
| `queries/*.md` | `generate-indices.py` rebuilds navigation pages from sources+wiki frontmatter | The index is a derivative, it can be rebuilt, and it is not the source of truth |
| `query.py` | The actual query scans sources+wiki directly, scores by title/tag/body, and supports alias/filter (`scripts/query.py:58-62,85-145`) | The actual retrieval logic must be distinguished from the navigation index; evaluation must fix the selector version |
| `get_page.py` / `grep_wiki.py` | Expands the page, the source, and the asset, and supports body and code retrieval | A short result and drill-down on demand can coexist, but a total context budget must be added |
| `validate.py` / `verify_verbatim.py` | Independent offline structure/consistency/local hash checks; the latter also does an upstream byte-by-byte comparison | Verification should be split into schema, citation, bytes, semantics, execution, and effect, not one "verification passed" boolean |
| `refresh_candidate_ledger.py` | Searches for new PRs, defaults them to defer, and updates searched_at/cutoff/search results; the wiki, assets, and queries need to be rebuilt separately (`:104-180,184-240`) | New material waits for review by default; it also reminds that a refresh is not a single-transaction update of the whole chain |

**A key design judgment**: include means only "enter source-generation candidacy." It does not automatically equal "there is reproducible code," and it even less equals "it can be injected into an Agent." An NPU knowledge base needs to make the later content, utility, and permission gates explicit separately.

### 2.3 Frontmatter, assets, and verification strength

| Mechanism | What the current implementation provides [代码] | What it can actually prove / cannot prove |
| --- | --- | --- |
| Page type and a controlled vocabulary | source-pr/doc/blog/contest and wiki-hardware/technique/kernel/pattern/language/migration; tags, languages, architectures, and so on are controlled (`references/schema.md`) | It helps consistent retrieval and filtering; **it does not prove the tag semantics or that a body claim is correct** |
| `confidence` | `verified/source-reported/inferred/experimental`; `verified` forces evidence_basis to contain official-doc + upstream-code, and source_id appears in the page sources (`scripts/validate.py:379-406`) | It is an evidence-structure gate; **it does not check every body claim, and it does not guarantee the real category of a cited source or that the conclusion holds** |
| `reproducibility` | technique/kernel/language is at least `snippet`, and the document calls it a compilable code fragment | The current check is a known fence language + a code-feature regex + at least three non-empty non-comment lines (`scripts/validate.py:150-166`); **it is not compile, run, or benchmark** |
| `performance_claims` | Records gpu/dtype/shape/metric/value/source_id, and checks that the source exists (`:347-376`) | It can keep the performance definition and the source; it does not equal a remeasurement this round, and it does not equal transferable across targets |
| `version_sensitive` | A two-way resolution of the page pointer and the registry's applies_to/source IDs (`:631-712`) | It can manage a version-sensitive claim that has been registered; an unregistered claim cannot all be discovered automatically, and it cannot replace re-verification |
| `sources` | A wiki page may declare source IDs, and the validator checks that the ID exists | It proves the citation target exists; **it does not prove the evidence graph is complete, and it even less proves the source supports every sentence** |
| `PROVENANCE.yaml` | An asset bundle records the upstream SHA, asset_mode, file path, SHA, how it was generated, license, and so on | It is **bundle-level** provenance, not claim-level provenance of sentence→evidence span |
| `verbatim` | A fixed upstream SHA saves the original file or patch; `verify_verbatim.py` does an upstream byte-match | Strict mode can make a mismatch exit non-zero; the default is warn-only, and a network/authentication failure is separate from a content mismatch (`scripts/verify_verbatim.py:305-346`) |
| `extracted` | Extracted from a source fenced block, records heading/SHA, and may exclude pseudocode | It can prove the extraction source and that the text agrees; it does not prove the code compiles, is correct, or is licensed for use |
| `derived` | Allowed only under `artifacts/kernels/*/variants`, and requires derived_from to point at a known page (`scripts/validate.py:1275-1295`) | It prevents derived code from impersonating upstream; **it does not verify semantic equivalence or performance** |

There is an important methodological point here: **"structural checking" and "fact/execution verification" must be named separately.** The function name `has_compilable_code` and the wording "compilable code fragment" in the schema do not upgrade their actual fence-language, code-feature regex, and line-count check into a compile. KernelWiki's labels such as `verified`, `snippet`, and `benchmarked` cannot be read directly as "compile, numerics, and performance on a specified device have all been confirmed" in the current NPU sense; `source_checked` also never equals `outcome_verified`.

### 2.4 Instance: how PR-3106 goes from an upstream tutorial to retrievable knowledge

PR-3106 is a relatively complete instance of the CuTe DSL tutorial asset chain.

![PR-3106 从上游教程到可检索知识的证据链](assets/kernelwiki-npu/04-pr3106-provenance.svg)

| Step | Checkable file | Explanation |
| --- | --- | --- |
| 1. Candidate curation | `candidates/cutlass.yaml:283-287` | The reason for include is the CuTeDSL GEMM tutorial and the CLC/persistent pattern; it is not "every PR is collected" |
| 2. Source page | `sources/prs/cutlass/PR-3106.md:2-35` | Records the merge SHA, `languages: [cute-dsl, python]`, the changed files, and artifact_dir |
| 3. Core manifest | `data/core-prs.yaml:38-41` | Brought into the asset range through `cute-dsl-tutorial`, not only through the wiki graph |
| 4. Raw code asset | `artifacts/prs/cutlass/PR-3106/PROVENANCE.yaml:1-53` | The patch and eight tutorial files are bound to SHA `772fbb26`, and each file has its own sha256 |
| 5. DSL synthesis page | `wiki/languages/cute-dsl.md:97-113` | The guide links directly to the Step 0–6 tutorial series, and a reader can enter the real code |
| 6. Navigation and code on demand | `queries/by-language.md`, `scripts/get_page.py` | The guide can be found by language, and then the asset is expanded; but the guide's `sources` does not contain PR-3106, and the evidence graph is not closed |

This instance gives one positive and one negative lesson at the same time:

- **Positive**: the candidate decision, the source, the code, the hash, the synthesis page, and the navigation are each explicit, and the original tutorial was not replaced by a summary.
- **Warning**: linking to code does not equal a complete source relation; NPU verification needs to explicitly check the chain "page claim → evidence → asset → current applicability," and not only check that the file exists.

Another permission reminder also comes from this asset bundle: PROVENANCE writes `license: inherits-from-upstream`, while the tutorial file header is actually `LicenseRef-NvidiaProprietary` (corresponding to `fp16_gemm_0.py:1-6`). This does not mean it certainly cannot be used, but it shows **the license field is only a declaration, and the upstream license and the file header still have to be read. Local existence cannot be understood as free redistribution**.

### 2.5 The verification gaps of the current implementation are exactly the lesson an NPU needs to make up

| Gap | Current instance [代码] | The direct effect on NPU verification |
| --- | --- | --- |
| A structural label is mistaken for execution verification | `snippet` does only a fence/regex/line-count check | An NPU must separately do compile, ABI, numerics, the real path, and performance confirmation of a specified compiler |
| The evidence graph is not closed | PR-3106 is already in the guide's Full Examples, but it is not in the guide's `sources` | The complete path claim→source→asset must be checked, and it is not enough that a link can be opened |
| merged is confused with currently effective | PR-2366 can still be retrieved (`sources/prs/cutlass/PR-2366.md:31-32`), and the later revert PR-2370 is only exclude in the ledger (`candidates/cutlass.yaml:127-137`), with no reverted_by/superseded_by | An NPU needs explicit revert/supersede/conflict states; merged is only a historical fact |
| A later conflict is not arbitrated automatically | PR-3130 later modifies the same tutorial to adapt 4.5-dev (`sources/prs/cutlass/PR-3130.md:5,30-40`), and the guide still recommends PR-3106 (`wiki/languages/cute-dsl.md:97-113`), with no supersession between them | A new compiler version needs to trigger narrowing, a conflict listed side by side, or re-verification, and the old guide cannot be assumed still applicable |
| Derived content and the upstream claim may differ | The FA4 page says it uses an FMA software exp to avoid the SFU (`wiki/kernels/flash-attention-4.md:86-113`), but the derived skeleton uses `__expf/ex2` (`artifacts/kernels/flash-attention-4/variants/01-software-exp-skeleton.cu:4-18`) | The derived label avoids impersonating upstream, but an independent semantic/performance check is still needed, and text consistency alone is not enough |
| Context output lacks a total budget | `--follow-sources` truncates 500 characters per source; `--include-code` walks every file, at most 200 KiB per file (`scripts/get_page.py:160-215`) | An NPU must have **a total byte/token cap for the whole request**, a priority, and an omission list, or code assets easily blow up the context |
| A refresh is not an atomic whole chain | refresh mainly updates the candidate ledger/cutoff; the wiki, assets, and index are rebuilt separately | Prevent "the source is already new, the index is still old" or an active status inconsistent with retrieval, and record the version of each layer |
| Upstream checking may only warn by default | `verify_verbatim.py` defaults to warn-only, and only `--strict` exits non-zero because of a mismatch | An NPU publish/active scene should state the strict policy explicitly; an environment failure cannot be disguised as a finished check |
| Contests and answers lack a unified use policy | The contest schema distinguishes official/posthoc/reconstructed/unavailable, but there is no embargo/split filter; the page has both a benchmark configuration and a code path (`sources/contests/gpu-mode-nvfp4/problem-1-gemv.md:33-54,76`) | An NPU knowledge base of continuous evaluation must add isolation of answers, holdout, the time window, and scoring material, and must not wait until a leak happens to add it |

These gaps do not negate KernelWiki. They are the necessary part of turning it from "a project that can be consulted" into "a system that still needs verification." **An NPU version should reuse its layering and provenance idea, and at the same time make content, utility, permission, and lifecycle verification into hard gates.**

### 2.6 How KernelWiki's effect evidence should be read

**[论文] [Humanize](https://arxiv.org/abs/2610.08900) §5 Figure 5 ([local PDF](../可信harness/papers/2610.08900_humanize-judgement-engineering.pdf))** describes a team-reported 48-hour stepwise stacking experiment of a DSA TopK indexer:

| Configuration | The mean speedup the team reports | How it may be interpreted |
| --- | ---: | --- |
| K-Search (another earlier system) | 1.37× | It is external comparison background, not the same arm of this component ablation |
| Humanize loop | 3.71× | The flow itself already has a clear effect |
| + KernelWiki | 6.14× | Under that single kernel, that time budget, and that stacking order, the knowledge layer and a further improvement appear at the same time |
| + ncu-report-skill | 8.58× | Performance feedback brings another improvement, which shows the whole result cannot be attributed to the knowledge base |

Figure 5 also says the builder queries production PRs, contest submissions, and documentation, while the reviewer uses the official FlashInfer harness as the oracle; each KDA kernel goes through three kinds of plan: correct, profiling-guided optimization, and shape-aware dispatch.

| Evidence boundary | The qualification that must be kept |
| --- | --- |
| A single kernel, team-reported, 48 hours; mean speedup relative to the FlashInfer baseline | It is not a general effect size across operators, across models, or on an NPU |
| Stepwise stacking rather than a complete factorial experiment | The effects of order, interaction, and remaining budget cannot be separated; a "knowledge contribution rate" cannot be computed from this |
| The independent repetition count, the per-item budget allocation, and the variance of each stacked arm **[未知]** | It cannot be treated as a paired experiment of the same seed, the same budget, and a confidence interval |
| The Humanize full text states itself that it is observational | It did not turn KDA into a controlled study of builder with/without reviewer / with/without a knowledge base |
| Two of five kernels are still slower than the baseline | The best case cannot be used to prove the knowledge base has a gain on every kernel |
| The B300 and TIRx/CAKE-PTX/CuTe results in the interview | They are the team's definition of the final kernel against FlashKDA, not an independent ablation of KernelWiki |

**The correct reading**: KernelWiki has a strong engineering motive and a set of directional results, which shows "retrievable production experience + profiling + independent verification" is worth studying; it is not a proof that "just building a wiki the same way will speed things up."

### 2.7 What can be transferred to an NPU, and what must be rewritten

| Methods that can be transferred | What must be redesigned / verified | What cannot be transferred directly as NPU active knowledge |
| --- | --- | --- |
| The layering of candidates→sources→wiki/artifacts and the different owners | The NPU active/candidate/reported/quarantined states and each admission gate | NVIDIA-specific APIs, tcgen05/TMEM/TMA/CLC/NVFP4, PTX, and Blackwell performance numbers |
| include/defer/exclude and the reason, and new material waits for review by default | Content verification, effect verification, and permission verification must be split | Upstream CUDA code as an example that Ascend can compile/verify directly |
| Raw files, the merge SHA, the file SHA, and three kinds of assets | NPU claim-level scope and sentence-level evidence spans; it cannot stop at the bundle | Renaming source-reported or snippet directly to NPU verified |
| A controlled vocabulary, alias, and retrieval by language/symptom/kernel type | Hard filtering by Ascend target, CANN, operator, shape, bottleneck, and stage | Treating CUDA bottleneck thresholds and register/shared-memory constants as NPU facts |
| The original text/code can be drilled into, and the summary is only an entry | A whole-request context budget, the recipient, the actually delivered SHA, and an omission record | Injecting the full PR/blog/history trajectory directly |
| The version registry and the freshness idea | reverted/superseded/conflict, re-verification, quarantine, rollback, and index consistency | `latest`, only appending and never retiring, merged forever effective |
| Keep success and failure evidence for a later review | held-out, answer/secret/injection isolation, and a license policy | Turning a public contest answer or scoring material into the hidden-answer source of a later task |

**The core upgrade of the NPU version is not as simple as "replace CUDA content with Ascend content." It is raising `verified` from an evidence-structure label to reviewable layered evidence: a specified chip + CANN/compiler + runtime + shape/dtype/layout + the real execution path + numerics + confirmed performance + independent utility.**

## 3. Construction methods in the papers: from generating knowledge to verifying knowledge

### 3.1 Put the papers into six design decisions, rather than queueing them by popularity

![面向 Agent 知识库的六个设计决策](assets/kernelwiki-npu/05-six-design-decisions.svg)

| Decision | Representative work | The main lesson |
| --- | --- | --- |
| Human / upstream curation | KernelWiki, AgenticCANN | Control the source and the type first; merged, official, or written by an expert is only source qualification, not a proof of current applicability |
| Run evidence produces knowledge | CANNBot-CAKE, AscendOptimizer, daVinci, AHE, Harness² | Form candidates from real success and failure, but the raw run, the conditions, and the counterfactual must be kept |
| Skill selection and curriculum | SKILL0, SkillRL, PluginRSI | The value of knowledge changes with the current policy; selection, a budget, and an exit are needed, not injecting the whole library |
| Executable knowledge and diagnosis | KernelPro, Compiler-Grounded, SoL-Pi, Voyager | An executable tool/fixture is easier to recheck than prose, but the maintenance and permission cost is higher |
| Raw evidence and compression | Meta-Harness, SoL-Pi, AHE | Raw trajectories, a structured summary, and a retrievable handle should be combined, and compression must be checkable |
| Transfer, withdrawal, and counterexamples | ModularRSI, RRSI, GPU Kernel Scientist | Holdout, version, isolation, and contamination control are part of the knowledge base itself, not a patch after launch; NPUEval's wrong-version negative transfer is in §3.4 |

### 3.2 NPU / kernel domain knowledge: production, admission, and use

Except where otherwise marked **[代码]** or **[未知]**, this table is all **[论文]** descriptions by the original authors, not a local reproduction. "The paper does not give some mechanism" does not equal a proof that the mechanism does not exist in every implementation.

| Work | Knowledge entries, production, and admission | Retrieval / injection and lifecycle | Quantitative evidence and limits |
| --- | --- | --- | --- |
| **CANNBot-CAKE**<br>[arXiv](https://arxiv.org/abs/2610.31034) · [PDF](../可信harness/papers/2610.31034_cannbot-cake.pdf) §5–7 | CI success/failure runs, compile/profile, human correction → a cross-linked wiki and error notes; attached run IDs, operator, chip, CANN/torch-npu, shape, pass/fail, profile, reviewer. After dedup it waits for review first; a stable and repeatedly useful entry is promoted to a static skill/reference only after issue/PR human review. | Ranked by semantics, links, evidence quality, hardware/software compatibility, freshness, and review status. A conflict does not overwrite old knowledge, and builds a versioned/scoped page; when it fails or is harmful, the contradiction is recorded and a PR is opened, and it is not deleted automatically. | Ascend 950PR, 53 operators: standard **1,060/1,060 cases (100%)**, hidden **4,167/4,240 cases (98.28%)**, 38/53 operators fully hidden; 20 standard + 80 hidden per operator, and the aggregation selects each operator's best result among revisions 1.1.0–1.1.2. They are results of **the whole CAKE system**, not a CAKE Book ablation; the causal contribution of CAKE Book was not isolated, the entry-reuse hit rate was not reported, and §7 lists a same-task/same-budget retrieval evaluation as future work. |
| **AscendOptimizer**<br>[arXiv](https://arxiv.org/abs/2603.23566) · [PDF](../可信harness/papers/2603.23566_ascendoptimizer.pdf) §3.3–3.5, §4, appendix A/C | An **Optimization Rewind** that removes one motif at a time from a strong implementation; only a pair that is semantically equivalent, compiles correctly, and has a hardware regression `>τnoise` is distilled into `Title/Bottleneck/Applicability/Expected Effect/Code Diff`. | compiler/profile forms the query, and a dense retriever takes Top-k by bottleneck and structural applicability; an online rewrite must still be correct and faster. The paper does not give a complete version-expiry or withdrawal mechanism. | Ascend 910B2, CANN 8.3, 101 existing correct implementations; the main comparison is 230 evaluations per operator, and the full system is split into 20 rewind + 210 online. Overall GM **1.21×**; in an independent same-budget ablation, Stage I is **1.16→1.09** (experience removed), and it is not a sequentially inherited intermediate result. **Experience is mined from the same batch of operators and evaluated on the same batch, and the authors explicitly call it transductive autotuning**; cross-chip/CANN/task-set and motif interaction are not proved. |
| **AgenticCANN**<br>[arXiv](https://arxiv.org/abs/2607.26661) · [PDF](2607.26661_agenticcann-automated-ascend-c-operator-generation-via-knowledge-augment.pdf) §3, Table 5–6/10, appendix C/D | A person splits knowledge into L0 programming model, L1 mathematical mapping, L2 hardware invariants, L3 tiling, L4 API, and L5 verified exemplar; raw documents/examples are organized by experts. Except for the L5 name, the paper does not give an independent per-entry knowledge-admission process. | Assembled by stage: initialization is the full set; mutation uses a compact L2–L4; compile repair leans on L2/L3/L5; performance tuning leans on L3/L4 (Table 10). The paper does not give dynamic admission, expiry, or withdrawal. | **The cumulative arm of a single LayerNorm** has feasibility 0→40→60→80→90%; **14 elementwise** are 8/14→10/14→12/14 (57%→71%→86%). Appendix C.2 states explicitly that the remaining about 40/54 all exhausted the API budget and were not reported, and **it cannot be written as 86% of 54 tasks**. The taxonomy cost of each new pattern is 5–8 expert hours. |
| **daVinci-kernel**<br>[arXiv](https://arxiv.org/abs/2606.16497) · [PDF](2606.16497_davinci-kernel-co-evolving-skill-selection-summarization-and-utilization.pdf) §3.2–3.7, appendix A/D | A skill is `name/description/scope/tags/content`. A summary is made only when the best round is significantly better than the first round; it is rerun on the original task, requiring `r_verify≥max(β,αr1)`, each triggered task selects the one highest-scoring item, and the end of the step atomically flushes a JSONL snapshot by training step. | BM25 Top-20, then an LLM selects at most 3; selection, policy, and summary are joint RL. The update the paper describes is only filtered addition and a snapshot, and **retirement/deletion/withdrawal is not given**; appendix D admits that redundant and overly task-specific skills still accumulate. | α=β=1.2, 16 trajectories per task in training, 2 summaries; training wall clock **1734 vs 1466 s/step** (with/without skills), and two evaluation settings nearly double the evaluation time again. A reproduction speedup on the original task does not equal transferable across tasks; an NPU needs to build an execution reward and a verification environment separately. |
| **SKILL0**<br>[arXiv](https://arxiv.org/abs/2604.02268) · [PDF](../可信harness/papers/2604.02268_skill0.pdf) §3, Table 3 | Skill files are grouped as general/task-specific; each file is given a verification subtask, and during training `Δk` with/without the skill is compared, positive values are kept, ranked, and selected inside the budget. **This is on-policy helpfulness, not knowledge-truth verification.** | There is no semantic retrieval. The skill budget is reduced step by step according to the current policy, and finally there is zero-skill inference; it is only excluded from the active context, and the knowledge is not deleted. | **ALFWorld, skill-free inference**: Random Select is 62.9, and Filter&Rank&Select is 87.9; it depends on the initial SkillBank, RL training, and a dedicated verification subtask. **Only "withdraw context according to the current policy" can be borrowed, and it cannot be an NPU online knowledge-correctness or performance gate.** |
| **SkillRL**<br>[arXiv](https://arxiv.org/abs/2602.08234) · [PDF](2602.08234_skillrl-evolving-agents-via-recursive-skill-augmented-reinforcement-lear.pdf) §3–4, Table 1/3 | A teacher distills `name/principle/when_to_apply` from success and failure trajectories, split into general/task-specific; a low-success-rate category is generated/revised again. The algorithm grows by direct union, and the paper does not give independent execution verification or human review per skill. | general stays resident, and task-specific takes Top-K by embedding (experiment K=6); the library grows from 55 to 100, and the paper does not give a version, expiry, or withdrawal. | The Qwen2.5-7B + teacher/RL definition: when raw trajectories replace the skill library, ALFWorld/WebShop success is **61.7/50.2**, and the full method is **89.9/72.7**; it is not a kernel task, and it is not a training-free RAG control. **The structure and failure distillation can be borrowed, and trusted admission and governance must be added separately.** |
| **KernelPro**<br>[arXiv](https://arxiv.org/abs/2606.26453) · [PDF](2606.26453_optimizing-cuda-like-a-human-micro-profiling-tools-as.pdf) §3.4, §5.3, appendix C/D | 15 executable expert tools `τ=(name,Mreq,θ,trigger,analyze)`; the output is severity, root cause, a ranked suggestion, the expected gain, and optional code. Tool registration itself has no independent effect admission; the Search Memory of a single run is also extracted by an LLM. | roofline+NCU classifies first, then deterministically executes the related tools, and injects the interpreted guidance and a small number of metrics; tools can be added, deleted, and changed by a person, and the paper does not give automatic failure withdrawal. | **A 42-task ablation** full/raw/no-feedback GM=**4.00/1.77/3.35** (unsolved counted as 1×, speedup cap 25×), and raw is worse than no feedback (p=0.0007). Search Memory is 1.82 vs 1.72 (about +6%, p=0.181, not significant). An NPU must rewrite the counters, thresholds, and tools. |
| **Compiler-Grounded Diagnosis**<br>[arXiv](https://arxiv.org/abs/2607.23089) · [PDF](../可信harness/papers/2607.23089_compiler-grounded-hierarchical-diagnosis.pdf) §3–6 | A pattern family/card records preconditions, rewrite, observed evidence, interpretation, and anti-signals; it comes from public material and **verified history**. A retrospective may map an old family or create a new family, but the paper does not give cross-operator reproduction or human-review admission. | L1 opens only 1–2 patterns; insufficient evidence escalates to L2 profiling, L3 IR, and L4 compiler source. Each round records hypothesis/evidence/comparison/next; the index/family can be refreshed, and the paper does not give a complete retirement mechanism. | Only **37 successfully converted operators, 185 cases, 15 rounds**; the main-evidence labels of the best round are 33 L1 + 4 L2, while the counts that the full trajectory once reached L2/L3/L4 are 32/3/4. Conversion failures are excluded, and cost, always-deep, and retrospective ablations are missing, so **process counts cannot prove that deep diagnosis caused the speedup**. |

### 3.3 Verification, transfer, and withdrawal of the knowledge base itself

**[代码] The local CAKE2 supports only a narrower conclusion.** In the current snapshot, `CAKE2:agents/cake.md:71-160` shows stage guidance from op_desc/reference/functional to lowering/evaluation; `CAKE2:skills/ascendc-evaluation/scripts/evaluate.py:492-527,637-653` shows per-case `PASS/FAIL/ERROR`, the JSON writes `passed_cases` and `geometric_mean_speedup`, and `all_passed` is a function return value (`:656`) and decides the exit code (`:710`). This round did not locate, inside the target tree, the item-response four-track router, the `skill_version` capability ledger, or the CAKE Book promotion implementation described by the paper; whether they are implemented on another branch/repository is **[未知]**. **Therefore the current CAKE2 cannot be written directly as an already-checked implementation of the paper's complete CAKE Book, router, or evaluation system, and its tests were not executed this round.**

| Work | The mechanism most useful for verifying a knowledge base | Evidence, and where it cannot be extrapolated |
| --- | --- | --- |
| **AHE**<br>[arXiv](https://arxiv.org/abs/2604.25850) · [PDF](../可信harness/papers/2604.25850_agentic-harness-engineering.pdf) §3, §4 | Raw trajectory → per-task report → an overview evidence base that can be drilled into; each change attaches evidence/root cause/expected fixes/at-risk manifest; the next iteration checks by task delta, the report gives a per-change verdict and a "suggested action," **file-level recovery is executed by the Agent itself according to the report**, and the script itself does not roll back. | The gains of three beneficial single components add to +11.1pp, and the whole is only +7.3pp, which shows **the combination is not additive**. Repair prediction P/R=33.7/51.4%, and regression prediction is only 11.8/11.1%. Self-attribution cannot replace a regression test. |
| **Harness²**<br>[arXiv](https://arxiv.org/abs/2610.14224) · [PDF](../可信harness/papers/2610.14224_harness-squared-recursive.pdf) §2, appendix D/H | Only experience supported by an execution comparison is admitted; `KEEP_BASE` is legal; an entry records helped/hurt/no observed effect/confounded. Several components changed together, or a single rollout, should prefer confounded; no evidence writes NO_ENTRY. | When there is no ground truth, an execution comparison does not prove correctness. LOO may use a future entry and includes a rerun, and it cannot be interpreted as online causality; a wrong premise also propagates to several candidates. **A domain with no truth value can be marked only as a behavior comparison, and cannot impersonate content verification.** |
| **Meta-Harness**<br>[arXiv](https://arxiv.org/abs/2603.28052) · [PDF](2603.28052_meta-harness-end-to-end-optimization-of-model-harnesses.pdf) §3, §4, Table 3 | Saves every candidate's code, score, and summary/raw trajectories; the proposer reads on its own with grep/cat, rather than being pre-pressed into a fixed skill. Suitable for studying an interface ablation of "summary or original text." | The median/best accuracy of online text classification: **the full interface (scores + code + raw traces) 50.0/56.7**, scores-only 34.6/41.3, scores+summary 34.9/38.7. It is not a "raw trajectory only" arm, and it does not prove every piece of raw knowledge is correct or that full injection is best; TB2 search and the final evaluation use the same 89 tasks. |
| **SoL-Pi**<br>[arXiv](https://arxiv.org/abs/2609.20519) · [PDF](../可信harness/papers/2609.20519_sol-pi.pdf) §2.1–2.4, §3, Table 1–4 | The Evidence-Preserving Reducer saves the original log, checks the receipt with schema/source hash/exit status/exact quotes/size, and falls back to the original text on failure; ObservationPack retrieves exactly with a stable handle. After freeze, only a one-way held-out is done. | The full stack reduces token traffic on EdgeBench by **44.7–49.0%**; on **63 CPU-only TB4 tasks**, SoL-Pi/Pi/Codex solve **15/18/18**. The latter is not a single-component ablation of the Reducer, and it cannot be attributed to compression from this; but it also shows a cost drop does not equal the task being lossless. The Reducer proves only the receipt's limited consistency with the original log, and it does not prove the log or the diagnosis is true. |
| **ModularRSI**<br>[arXiv](https://arxiv.org/abs/2609.14857) · [PDF](../可信harness/papers/2609.14857_modularrsi.pdf) §3–4, appendix C/K | A five-module function library, structured findings, trajectory memory, and per-function history; success and failure trajectories of the same task are paired; module-limited changes, Program Check, Diff Review, a random two-task execution verification, and rollback by diff on failure. | Non-modular and full-module joint evolution are instead below the baseline, which supports "narrow the modification surface." But a two-task gate does not equal knowledge-content verification, and later trajectories also contain other changes, so a single-knowledge effect cannot be isolated; rollback does not equal a complete knowledge-retirement system. |
| **PluginRSI**<br>[arXiv](https://arxiv.org/abs/2609.32423) · [PDF](../可信harness/papers/2609.32423_pluginrsi.pdf) §3–4, table 4 | An atomic plugin is YAML+Python, covering role/tool/skill/memory; when a single plugin mutates, the rest are fixed, and it is admitted only if it improves; it replaces the incumbent only if reorganization beats it. A plugin can be attributed and reorganized independently. | The library grows from 75 to 132; but "only adding the library" is close to the original Meta-Harness, and removing mutation/recomposition drops significantly. **The existence of the library does not equal the library being useful, and plugin mutation and reorganization are the main mechanism**; there is also no expiry cleanup. |
| **Voyager**<br>[arXiv](https://arxiv.org/abs/2305.16291) · [PDF](2305.16291_voyager-an-open-ended-embodied-agent-with-large-language.pdf) §2–4 | A skill is executable JavaScript; the description embedding is the key, the program is the value, and top-5 is retrieved by task and may be composed. It shows that an "executable skill" differs from pure-text experience. | It is admitted after environment feedback and GPT-4 self-verification, with no independent per-skill regression, deletion, or version withdrawal. Removing self-verification drops the effect greatly, but that does not equal its self-rating being an independent truth value; it cannot be extrapolated directly to an NPU. |
| **GPU Kernel Scientist**<br>[arXiv](https://arxiv.org/abs/2506.20807) · [PDF](2506.20807_gpu-kernel-scientist-an-llm-driven-framework-for-iterative.pdf) §3–4 | `findings` that the LLM participates in generating/summarizing are provided to a later Designer/Writer; the paper does not give an independent per-item truth gate, version, and withdrawal, and it is a structural risk that "an unchecked summary may keep contaminating." | The original text does not quantify one actual contamination incident, and it cannot be written as an already-confirmed event; but it is enough to hint that **findings must be marked reported first, and cannot become trusted without review**. A single MI300 kernel, no profiler, and the performance conclusion cannot be extrapolated. |
| **RRSI**<br>[arXiv](https://arxiv.org/abs/2609.24972) · [PDF](../可信harness/papers/2609.24972_rrsi-regularized-harness-rsi.pdf) §2–3.3, Table 2 | Uses **regularization (not a regular expression)** to constrain the search trajectory: an annealed edit budget, historical credit, leakage screening, a noise floor, a cost-acceptance rule, and structural pruning; it does not close the editable space. | The no-regularization arm's evolve/OOD/tokens are **92.8/40.3/3.80M**, and RRSI is **90.5/43.6/2.42M**: a higher development set did not turn into a higher OOD or a lower cost. This shows **a development set getting better cannot replace held-out utility and cost control**; the critic/pruner also needs its false rejections evaluated. |

### 3.4 Retrieval, staged injection, and context compression

| Method | Representative evidence | The hint for NPU retrieval design |
| --- | --- | --- |
| Select the knowledge layer by stage | AgenticCANN gives the full set at initialization, and gives different L0–L5 subsets to mutation/repair/tuning | Do not use the same package of knowledge for exploration, fixing an API, fixing numerics, and performance optimization; determine the recipient and the current failure type first |
| Semantic retrieval + LLM selection + a count cap | daVinci selects at most 3 after BM25 Top-20; SkillRL task-specific Top-K | Similarity is only candidate generation, and a scope/version filter and a budget are still needed; LLM selection also cannot cross the qualification gate |
| Bottleneck diagnosis drives tools | KernelPro classifies first, then actively executes the related tools, and outputs semantic guidance | An NPU can route tools by UB, copy, sync, Cube/Vector, tail, and host tiling, and does not dump profile counters directly |
| Progressive diagnosis depth | Compiler-Grounded L1 pattern → L2 profile → L3 IR → L4 compiler source | Cheap pattern matching first, and escalate only when evidence is insufficient; do not build a heavy L3/L4 or a full manual at the start |
| Read raw trajectories on demand | Meta-Harness's full interface that contains raw traces is significantly better than scores+summary | Raw evidence cannot be thrown away, but it should be read through grep/a handle/a region, and it cannot be equated with full injection |
| Verifiable compression and retrieval | SoL-Pi checks schema/hash/exit/exact quotes/size, and falls back to the original text on failure | A summary must keep the source, the limit, the counterexample, and a retrievable path; compression distortion and compression being useful must be verified separately |
| Wrong-version knowledge causes negative transfer, **arXiv HTML evidence (no local PDF)** | **NPUEval** ([arXiv HTML 2507.14403](https://arxiv.org/html/2507.14403)): 102 operators, an AMD NPU (AIE tile), Ryzen 9 7940HS; VPU utilization = VPU execution cycles / total cycles, and a failed functional test is recorded as 0%. The original text says that composing public AIE kernels into RAG "improved VPU utilization across the board," and GPT-4.1 improved the most; **the only average VPU utilization that fell is DeepSeek R1**, and it scored best when it did not use the vectorized examples; the authors attribute it to the examples containing a **Chess-compiler-specific pragma**, which differs from LLVM-AIE (Peano), and Peano silently ignores it rather than reporting an error when it meets it (appendix D gives `relu_bfloat16` falling from 47% to 26%) | This is a reproducible mechanism of "the knowledge is correct but not for this version," not a reproduction result of this document: it supports making the toolchain fingerprint a hard filter, and putting a "public but wrong version" negative case into the gold set; it **cannot** be extrapolated into "RAG is ineffective on Ascend" or a concrete effect size |
| Target documents and search structure must be accounted separately, **arXiv HTML evidence (no local PDF)** | **JAXBench** ([arXiv HTML 2607.20466](https://arxiv.org/html/2607.20466)): under the same iterative search algorithm, adding only the Autocomp TPU document raises per-sample correctness **5.8% → 37.3%**. Scope: every arm starts from an XLA-compiled JAX baseline, and runs on **a single TPU v6e**; the 50-task main control (17 MaxText production operators + 33 KernelBench L2 translated tasks) **all use Gemini 3 Flash**, and another 5-task subset uses Gemini 3.1 Pro as a model-capacity ablation. Budget: Best-of-NN and the two iterative arms fix **144 samples/task**; Autocomp is a **comparable total budget** allocated between translation/optimization and early-stops, and the actual sample count may be below 144. Metric: first floor each task's best speedup **to 1×** (no correct implementation is also counted as 1×), then take the geomean of 50 tasks. In the same round, Iterative+context is **48/50, 1.28×**, and Autocomp is **45/50, 1.36×** | Documents solve "cannot write it" (per-sample correctness), and search structure + early stop solves "how to be faster" (the number of solved tasks and the geomean speed cannot be maximized at the same time); the numbers **cannot** be compared across papers, and it cannot be claimed from this that "adding documents necessarily speeds things up" |

This round checked these two papers only to the **arXiv HTML body**, there is no local PDF, and there is no reproduction (no GPU/TPU/NPU run); therefore they are used only to **qualitatively** distinguish two mechanisms, and they are not used to support any cross-paper comparison or a causal conclusion of this repository:

| Question | What cannot be looked at alone | What should be measured |
| --- | --- | --- |
| Whether knowledge helps | The result of the best model after RAG was added | The change of each model under the same model, the same search, and the same budget, including negative transfer |
| Whether knowledge applies to the current target | Whether the document is official, public, and similar | Whether the compiler/runtime/DSL version matches exactly, and whether a wrong pragma/API is hard-filtered |
| The separate contributions of information and search | The best one-time speedup | Per-sample correctness, the final number of correct tasks, the search budget, and the optimization stage, measured separately |
| Whether a shorter context is always better | The compression ratio and the token count | Task effect, missed counterexamples, retrievability of raw evidence, and the total cost |

### 3.5 Consensus, tension, and counterexamples in the methodology

#### A. Consensus that can be synthesized

| Consensus | Supporting instances | How it lands on an NPU |
| --- | --- | --- |
| Knowledge needs structure and a range of application | KernelWiki frontmatter, AgenticCANN L0–L5, the AscendOptimizer tuple, CAKE Book scope | The schema must contain kind/target/operator/shape/dtype/bottleneck/version, rather than only the body |
| Run evidence is stronger than a self-rating, but attribution is still needed | AscendOptimizer rewind, daVinci r_verify, the AHE manifest, the Harness² verdict | Save before/after and the raw run, and at the same time mark helped/hurt/no effect/confounded |
| Retrieval should be cut by task and stage | AgenticCANN, daVinci, Compiler-Grounded, KernelPro | Filter by target/operator/bottleneck/stage, then rank and limit the count/bytes |
| Raw evidence and the summary must both be kept | KernelWiki artifacts, AHE drill-down, Meta-Harness, SoL-Pi | A short summary + an evidence pointer by default, supporting verbatim/byte-by-byte lookup and a fallback on failure |
| The knowledge base itself needs a controlled experiment and an exit mechanism | SKILL0, ModularRSI, PluginRSI, RRSI, Harness² | add/remove/LOO, holdout, quarantine, retire, and rollback, and only growing is not allowed |

#### B. Tensions that cannot be judged simply

| Design question | Support and counterexamples | The correct way to decide |
| --- | --- | --- |
| Raw trajectories or a skill summary? | SkillRL's summary is better than raw trajectories; Meta-Harness's raw traces are better than scores+summary; SoL-Pi again emphasizes verifiable compression | Do not make a religious either/or. Adopt "a structured summary + raw evidence that can be retrieved," and compare the full/summary/handle interfaces and the cost on this task |
| Human curation or automatically mined experience? | AgenticCANN's human taxonomy is 5–8 hours per pattern; AscendOptimizer's automatic rewind produces measured experience; CAKE uses CI + human-review promotion | Hard constraints/APIs can be organized by a person first, and optimization experience should be produced from measurements as far as possible; an automatic summary can only become a candidate, and independent verification and an owner are still needed at the end |
| Keep for a long time, or eliminate with the policy? | daVinci points out that skills fail as the policy frontier moves; SKILL0 withdraws skills step by step; CANNBot governs mainly by hardware/software version | Bind target/version and model/policy at the same time; a model generation change also does an add-back, rather than checking only the CANN version |
| Text knowledge or an executable tool? | KernelWiki has documents and code assets; KernelPro/Voyager use executable tools/skills | A rule that can be expressed by a deterministic check should land as a tool/fixture first; a program needs permission, a version, and maintenance, and not every piece of experience should be written as a script |
| Full memory or a minimal context? | AHE's long-term memory is beneficial, PluginRSI's gain from only adding the library is limited, and AHE's component combination is again not additive | Judge by the net benefit and the rollback of an accepted candidate, and do not judge by "whether memory exists"; no knowledge / minimal knowledge must be a baseline arm |

#### C. Counterexamples that must be prevented actively

| Counterexample | Corresponding evidence | The NPU defense |
| --- | --- | --- |
| A document is mistaken for measured experience | AscendOptimizer's oracle bottleneck description and the official Best Practices cannot replace retrieved experience | Optimization experience must have a code diff, correctness, and a measurement above noise; a document is only a knowledge source |
| merged/official is mistaken for currently effective | KernelWiki's revert, a later tutorial conflict, and version-sensitive problems | reverted/superseded/conflict states, a target fingerprint, re-verification, and narrowing |
| source_checked is mistaken for outcome_verified | CANNBot's CAKE Book has only operational evidence, and the cause was not isolated | The content status and the utility status are separate; an unmeasured effect must not be written "already proved useful" |
| A snapshot is mistaken for retirement | daVinci has a JSONL snapshot but no deletion/withdrawal | A snapshot is for replay; retire/quarantine and index synchronization are needed separately |
| Unchecked findings are treated as fact | GPU Kernel Scientist's findings have no independent admission; Voyager self-verification also misjudges | An unchecked summary can only be reported; it can be active only after an independent owner and executable verification |
| Whole-library growth is treated as a capability improvement | SkillRL only grows and does not shrink; PluginRSI's gain from only adding the library is limited; AHE's components are not additive | Report the single-item contribution, negative transfer, combination interaction, and the total cost, and allow KEEP_BASE |
| A public example is treated as safe knowledge | NPUEval (arXiv HTML)'s wrong-version pragma makes DeepSeek R1's average VPU utilization fall in reverse; wrong-version negative transfer is therefore not a hypothesis | Hard-filter the toolchain and the version first, and add a "public but wrong" negative case to the retrieval gold set; record false admission and false rejection; the NPU side still needs a local A5 measurement |
| A single success is treated as cross-task causality | daVinci's original-task verification, AscendOptimizer's same-task transductive mining, Humanize's single-kernel stacking | A one-way holdout of unseen operators/families/targets; the result must not be fed back to build the library |
| A multi-component improvement is treated as a single-item contribution | AHE is not additive, Harness² is confounded, and KDA stacks loop+Wiki+NCU | Separate a single add/remove, a component combination, and an interaction; if it cannot be isolated, mark it confounded |
| A raw log or a summary is treated as truth | Meta-Harness supports that a full interface containing raw traces is valuable, and the SoL-Pi Reducer verifies only limited consistency | A raw log may also be a wrong diagnosis; an independent oracle and a counterexample are needed, and the carrier does not decide the truth value |

**The synthesized conclusion**: the existing papers do not give a knowledge base that has already completely solved "content correct + retrieval correct + injection has a causal real benefit + cross-domain generalization + withdrawable." The workable route is to combine each party's local mechanisms, and then verify them with the NPU's own fixtures and paired evaluation, rather than copying any one party's library size or score.

## 4. Open-source source comparison: how knowledge enters production, verification, and withdrawal

**This section is a read-only source check.** All four groups read only local snapshots, and there was no compile, link, run, unit test, GPU/NPU, model, or paid A/B. Paths start with the short names of §0.3, and line numbers belong to the listed commit. **"Code exists" means only that the path implements some mechanism**, and it does not mean it is enabled, that it was tested, or that it produces the expected effect on the target hardware; a router, quarantine, or anti-hack file in the repository also does not equal them taking effect in this round's verification.

These four groups were chosen not because they are the most famous, but because each publicly shows **a different segment**, and together they fill L0–L4 of §0.2 enough to point at code:

| Group | The segment made public most clearly | The segment still missing |
| --- | --- | --- |
| A AHE + ModularRSI | L0→L3's **change ledger, prediction–remeasurement attribution, and same-task paired retirement** | Content truth, a held-out **utility** admission gate (there is only crash/activation sanity now, and tb2 crash evidence flows back into repair), entry-level causality |
| B daVinci-kernel + AKG | L1→L2's **skill admission, execution re-verification, and snapshot versions** | Retirement/withdrawal, a write admission gate (AKG has no human-review gate) |
| C CAKE2 + NPUKernelBench + MultiKernelBench | L1/L3's **NPU delivery chain and the verification boundary of the benchmark** | The association of a knowledge entry and a candidate, and hidden-answer isolation |
| D FlashInfer | L0→L2's **source-only manifest, target/scope, and host binding** | The generator/IR/verifier itself, and sentence-level semantic evidence |

### 4.1 Group A: evidence attribution, manifest rollback, module-limited changes, and quarantine

#### (1) Checkable source facts

| Mechanism | Checkable location | Actual behavior |
| --- | --- | --- |
| Change-ledger fields | `AHE@skills/agentic-harness-engineering/scripts/generate_manifest.py:23-39,167-178` | 7 components, 4 subtypes; `verification.status` starts as `pending`, `scheduled_at = now + 24h` |
| Missing evidence is demoted automatically | `AHE@skills/agentic-harness-engineering/scripts/generate_manifest.py:180-190` | If any change's `failure_evidence`/`root_cause`/`targeted_fix` is empty → the whole manifest is marked `draft` and a warning is raised |
| draft does not block | `AHE@skills/agentic-harness-engineering/scripts/verify_manifest.py:20-31` | `load_pending_manifests` collects both `pending` and `draft`; and the `--diff` path always writes an empty `predicted_impact` (`generate_manifest.py:82-96`), so "missing evidence" produces only `[WARN]` and a `partial` conclusion, and it is not a hard gate |
| Prediction–remeasurement attribution | `AHE@skills/agentic-harness-engineering/scripts/verify_manifest.py:36-96` | Summarizes every change's `predicted_impact.expected_fixes` and `at_risk_regressions`, and compares them with `passed`/`failed`; only **a pre-registered at-risk task that really failed** enters `regressions_observed` (`:62-65`). Decision order (`:74-84`): a regression → revert; otherwise "there is a false prediction and no verified fix" → revert; otherwise "there is a verified fix and no regression" → **keep (even if there is another false prediction at the same time)**; the rest → partial |
| A verdict does not trigger rollback | `AHE@.../verify_manifest.py:123-143` | It only writes `verification.status/verdict/result` back to the manifest, and **does not execute any file or workspace operation** |
| Rollback is an Agent decision | `AHE@evolve.py:4377,2827-2862` | Phase 2.7 notes itself "report only, rollback decided by evolve agent"; the report only gives a suggested action and "which files to restore from `runs/iteration_N/.../workspace/`," and the actual restore is done by the Agent |
| Attribution verdict | `AHE@evolve.py:2277-2340` | Reads `predicted_fixes`/`risk_tasks`, and outputs EFFECTIVE / PARTIALLY_EFFECTIVE / MIXED / INEFFECTIVE / HARMFUL, and lists `unattributed_regressions` separately |
| Rollback granularity | `AHE@evolve.py:2418-2455,4166-4169` | The only **automatic** rollback helper is "restore the whole workspace snapshot to some iteration," and it is called only in **resume's Phase 0.05**; the same file has no path of "automatic rollback by verdict" |
| The boundary of prediction ability (self-stated) | `AHE@evolve.py:2287-2289` | A comment admits "which file affects which task" cannot be judged precisely, and only the declared `risk_tasks` are used |
| Same-task paired retirement | `MRSI@src/harbor/agents/terminus_2_modular/self_evo/confirm.py:29-83` | Compares only on tasks both arms have run; `reward=None` (an infra error) is skipped, and is not charged to a variant |
| Retirement threshold | `MRSI@.../self_evo/confirm.py:81-104` | `min_shared=3`, `margin=0.34`; `confirm.py:10-15` says K is small and a loose margin must be left, and `:115-116` says this gate "only catches what is obviously harmful, and does not rank" |
| Retirement action | `MRSI@.../self_evo/confirm.py:253-300` | Sets the archive status of a variant that is still `active` to `superseded`; **best-effort, exceptions are swallowed**, "confirm never interrupts the run" |
| Module-limited changes | `MRSI@design/independent_modules_crossbatch_v1.md:33-51,82-90,114` | Each of five directions has ≤1 candidate mechanism and ≤2 implementations + LOCAL; the scorer/verification rules/controller must not be changed; the parent version is frozen, and a new parent version is published **atomically** only when the whole package C passes |
| List-style quarantine | `MRSI@src/harbor/agents/terminus_2_modular/composer/llm_dynamic.py:41-60` | `editor_file_tools`/`passthrough`/`combined_robust` are excluded explicitly; the comment states `combined_robust` was isolated after a **held-out TB2 regression** |
| Self-stated that there is no held-out **fitness** | `MRSI@.../composer/llm_dynamic.py:12-17` | The Composer judges by the variant `DESCRIPTION`, and the docstring says directly "there is no held-out fitness signal yet; that is a later layer" |
| An automatic sanity gate (crash-only) | `MRSI@src/harbor/agents/terminus_2_modular/self_evo/online_evo.py:105-117,1743-1762,1778-1790` | A fixed 4 sanity tasks (`fix-git` and so on) run the real composer; "**only** check that the edited modules still RUN without crashing — we do NOT compare reward"; `parent_mean` only enters the log, and is never used for a gate |
| Staging is discarded when sanity is not met | same `:1913-1939` | An activation-gate failure discards staging directly; a crash tries a repair first, and if it still fails beyond `max_gate_repairs` it is discarded |
| **tb2 crash evidence flows back into repair** | `MRSI@.../self_evo/online_evo.py:1846-1864,1948-2002`, `trajectory_analysis.py:1548-1578`, `task_runner.py:90-100` | The crash loop collects `task`/`exception`/`traceback`/`active bundle` from the sanity trial (`:1846-1864`); `build_sanity_repair_instruction` writes the task name and the traceback (truncated to 2000 characters) into the editor instruction (`trajectory_analysis.py:1548-1578`); then `run_editor` changes staging and **reruns the same batch of sanity** (`:1948-2002`). When there is no `task_dir`, these sanity tasks take `terminal-bench@2.0` (`task_runner.py:90-100`) |
| The log's self-statement disagrees with the code's behavior | `MRSI@.../self_evo/online_evo.py:2577-2592` | The log writes "the editor never sees a tb2 task," but the repair path above hands the tb2 task name/traceback to the editor; a comment separately writes "tb1 held-out eval, never fed back into this loop" — this document did not locate a tb1 execution entry, and it stays **[未知]** |
| A pin travels with staging/promotion | `MRSI@.../composer/llm_dynamic.py:99-104` | A comment: the pin lives in the tree and does not go through a CLI flag, so it "travels through staging → promotion → held-out eval automatically" |

#### (2) Mermaid comparison: judgment, execution, and retirement are three different things

![知识判定、执行验证与退役是三个独立动作](assets/kernelwiki-npu/06-judgment-execution-retirement.svg)

#### (3) Mechanisms that can be transferred to an NPU knowledge base

- **The ledger comes first**: every change first writes "evidence—root cause—expected fix/expected risk," and then enters the next round. This is the embryo of an L0 gate; in this snapshot a missing item is only demoted to `draft` and warned, and `draft` is still read by the verifier, so **a hard block must be added separately**.
- **A prediction–remeasurement closed loop**: pre-register both "tasks expected to get better" and "tasks expected to get worse," and the next round checks only by delta. The NPU side corresponds to the add/remove pairs of §6.5 and the guard metrics of §6.5.E.
- **Same-task pairing comes before a raw pass rate**: `paired_delta` compares only on shared tasks, avoiding the selection bias of "a new entry being selected to do a harder task"; the NPU side should use `(task, target, seed)` as the pair key, rather than comparing the total pass count.
- **Narrow the modification surface**: move only one module/one direction at a time, so the observed difference can be attributed to that change; this is the same idea as the A4 single add/remove of §6.5.B.
- **Split "judgment" from "execution"**: AHE's script only writes the verdict back to the manifest, whether to restore files is decided by the Agent looking at the report, and the whole-workspace helper runs only on resume. The NPU side should split "judged that it should roll back," "rollback was actually executed," and "a probe confirmed it has rolled back" into three checkable pieces of evidence (§6.6).
- **Retirement leaves a list**: quarantine is an explicit, reviewable list rather than an implicit down-weight; the NPU side corresponds to the `quarantined` state of §5.2 and a probe of "new-request hits are 0."

#### (4) Limits that cannot be copied

| Limit | Checkable basis | The consequence for an NPU |
| --- | --- | --- |
| Two manifest schemas coexist in the same repository | The generator/verifier uses `predicted_impact.expected_fixes`; the evolution loop reads `predicted_fixes`/`risk_tasks` (`AHE@agents/evolve_agent/evolve_prompt.md:205-217`, `AHE@evolve.py:2277-2278`) | If only one of them is written, attribution reads an **empty prediction set**, and every change is judged ineffective. An NPU must have a single schema + a single reader, and a check that "an empty prediction set fails" |
| The two read directories also differ | `verify_manifest.load_pending_manifests` scans `<workspace>/manifests/`; `evolve.py:2200-2210` reads `change_manifest.json` at the experiment root | The two gates may not see each other's records, forming "two ledgers, zero reconciliation" |
| There is a sanity gate, but it is not a utility gate; and tb2 is not one-way (this row is MRSI only; AHE has no such gate at all) | `MRSI@online_evo.py:105-117`'s self-stated gate checks only crash and does not compare reward; `:1846-1864,1948-2002` hands the tb2 sanity task name/traceback to editor repair and reruns the same batch; `llm_dynamic.py:12-17` states itself that the composer has no held-out fitness; the one-way tb1 eval is only in a comment and in the C-batch protocol of `design/independent_modules_crossbatch_v1.md:114-118`, and this document did not locate a tb1 execution entry | It can be said "there is automatic held-out crash/activation sanity and a support/tb2 source split"; it **cannot** be said to be a one-way holdout or an uncontaminated held-out, and it **cannot** be said to have a held-out utility admission gate. The holdout utility gate and one-wayness belong to §6.5.D, and still need to be built |
| Passing sanity ≠ the knowledge is useful | `online_evo.py:1743-1762` explicitly does not compare reward, and `parent_mean` is only recorded | A skill that can fix a crash but makes reward fall can still pass sanity; the NPU side needs an F-A7-class fixture separately |
| Module-limited change is only a design draft | `MRSI@design/independent_modules_crossbatch_v1.md:3` states "status: design draft, to be implemented" | It cannot be written "ModularRSI has implemented a module-limited-change gate"; what is implemented is the five-slot `ModuleBundle` and list-style exclusion |
| Retirement is best-effort | `confirm.py:253-300` swallows exceptions; the caller has no retry guarantee | It can happen that "it was thought to be retired but it was not"; an NPU must make retirement a hard gate that a probe can verify (§6.6) |
| Automatic rollback does not equal a verdict | The helper is called only on resume (`evolve.py:4166-4169`), and `verify_manifest.py` does not touch files; file-level recovery is a **suggestion** in the report, and it relies on the Agent to execute | The NPU side must book "judgment" and "execution" separately; otherwise "judged revert" will be mistaken for "already rolled back," and it also cannot be proved that the rollback really happened |
| A missing evidence item only warns | The `draft` of the two rows above still enters the queue, and no script exits non-zero because of `draft` | "Marked draft" cannot be treated as "blocked"; the NPU side needs missing evidence to be a CI hard failure (§6.2) |
| Attribution does not equal the content being correct | Both mechanisms compare only on task results, and do not check whether the entry itself is true | All predictions hitting means only "the behavior change was predicted correctly," and it is still not content evidence of `outcome_verified` |

#### (5) Corresponding verification fixtures

| fixture | Construction | Current real behavior / NPU expectation |
| --- | --- | --- |
| F-A1 a ledger missing evidence | A change's `root_cause` is left empty | Current behavior: demoted to draft + a warning, but it is still read by the verifier; NPU expectation: CI exits non-zero, and it must not enter the next round |
| F-A2 an empty prediction set | Write only `predicted_fixes` and not `predicted_impact` (or the reverse) | The check must fail (the current two scripts let it pass silently, so a check must be built) |
| F-A3 an at-risk hit | A pre-registered risk task really fails | Current: it enters `regressions_observed`, and the verdict is written revert, **but the script does not roll back**; file-level recovery relies on the Agent, and the whole-workspace helper runs only on resume. NPU expectation: separate evidence of "rollback executed + probe verified" |
| F-A4 several changes in the same round | Two entries take effect in the same round | Mark confounded, and forbid attributing the observed difference to a single item |
| F-A5 not enough shared tasks | Some variant appears on only 2 shared tasks | The result is inconclusive, and it must not be superseded |
| F-A6 a retirement probe | After marking retired, query by the original name, an alias, and an old version | Active hits are 0; a recoverable handle that includes historical replay |
| F-A7 passing crash ≠ passing utility | The skill can run without crashing, but makes the reward of the same batch of tasks fall | The sanity gate reports only "does not crash"; the reward difference and the paired interval must be reported separately, and it must not be promoted because sanity passed |
| F-A8 holdout flowing back | Use the crash information of tb2 sanity to repair the skill, then run the same batch of sanity again | Current: **it flows back** (the task name + traceback enter the repair instruction, and the same batch is rerun after the repair) → that batch is no longer a one-way holdout; NPU expectation: a holdout set can be accepted only one way, and a flow-back reports a leak and voids that round's holdout |

### 4.2 Group B: skill selection, execution re-verification, snapshots, and write admission

#### (1) Checkable source facts

| Mechanism | Checkable location | Actual behavior |
| --- | --- | --- |
| A versioned skill library | `DVK@davinci-kernel/kernel/skill/skill_library.py:1-24,94-166` | One `global_step_N.jsonl` snapshot per step; `load_for_step(N)` takes `max(step) ≤ N`; breakpoint recovery automatically brings out the corresponding snapshot |
| Skill-entry fields | same `:30-55` | `name/description/scope/tags/content/verify_speedup`; `NewSkill` is also marked "not yet persisted" |
| Retrieval | same `:228-240` | `retrieve_bm25(query, top_k=20)`; when the dependency is missing it degrades to "take the first top_k," and keeps only score>0 |
| The injection cap is only a **declaration** | `DVK@davinci-kernel/kernel/skill/skill_prompt_builder.py:100-141` | It only changes the tool JSON Schema's `maxItems` and the description to `top_k` / `max_skills`, which is a **prompt and schema constraint**, not a runtime truncation |
| The summary path hard-cuts | `DVK@davinci-kernel/kernel/skill/skill_summary_env.py:168` | `raw_skills = raw_skills[:max_new_skills]`, which is a real code truncation |
| The selection path does not truncate | `DVK@.../vllm_async_engine_skill.py:820-827` | It walks every entry of `raw_selected` and parses and injects them one by one, **with no `[:top_k]`**; when it exceeds 3 it accepts the whole list |
| The execution re-verification gate | `DVK@davinci-kernel/kernel/workers/rollout/vllm_rollout/vllm_async_engine_skill.py:147-150,1486-1492,1395-1496` | Rerun the original turn-1 task (greedy, `temperature=0`). The pass condition is `correctness and speedup > 0 and turn1_speedup > 0 and speedup ≥ max(min_abs(1.1), turn1_speedup × 1.2)`. **The two positive-number premises cannot be omitted**: when `turn1_speedup=0` the product on the right is 0, and missing `>0` would misjudge "it never sped up" as a pass. Also: the paper writes α=β=1.2 (`max(1.2, 1.2×r1)`), and the code's default floor is 1.1 |
| Each task keeps only one | same `:1267-1280` | By `original_uid`, the one with the highest `verify_speedup` enters staging |
| Snapshot write | `DVK@.../skill_library.py:378-440` | A new snapshot = the old list + staged (same names are deduplicated as `_1/_2`), written atomically with `.tmp` + `os.replace`; it is written even when nothing is added, so the timeline stays complete |
| Only "add" | same (`new_skills = list(self._skills)` and then only append) | There is no deletion/retirement branch; the JSONL of an old step still holds that skill, and `load_for_step` will still serve it |
| AKG text sketch | `AKG@akg_agents/python/akg_agents/op/sketch.py:31-40,97-118,160-178` | The Sketch agent turns coder code into a "general operator sketch"; when parsing fails **the raw string is used directly as the sketch** |
| The sketch is free text, not a typed IR | `AKG@akg_agents/python/akg_agents/utils/common_utils.py:238-249` | The sketch parser's schema is one string field `{'sketch': (str, ...)}` |
| Format constraints rely on documents | `AKG@akg_agents/python/akg_agents/op/sketch.py:37,84-90`, `AKG@.../op/resources/prompts/sketch/code_to_sketch.j2:1-4` | `sketch_rule.md` (535 lines of natural language + pseudosyntax) is named only in the docstring; what is actually injected into the prompt is `SKETCH_DESIGN_v2.md` and the parser's `format_instructions`, and neither can be checked by compilation |
| The skill write path | `AKG@akg_agents/python/akg_agents/op/tools/skill_evolution/common.py:234-295` | `SkillWriter.write` concatenates frontmatter + the body and writes `SKILL.md` directly, **with no schema/content/effect check** |
| Append-style write | same `:363-400` | `write_error_fix` creates or appends, and rebuilds `## Quick Checklist`; the comment requires "the caller is responsible for dedup first" |
| The call chain has no admission gate | `AKG@akg_agents/python/akg_agents/op/agents/skill_evolution_agent.py:186-215` (the empty-body early return is at `:199`; the empty-body check of the error_fix branch is at `:451-456`) | Parse the LLM output → **fail if the body is empty** → write the file → record success; failure covers only parse/empty body/write exceptions, and **there is no semantic, effect, or human-review gate** |
| A/B is an optional tool | `AKG@akg_agents/examples/kernel_related/skill_evolution/run_ab_test.py:18-33` | The A/B batch runner is in examples, needs a person to specify `--group/--run-dir`, and is not on the write path |

#### (2) Mermaid flow: the difference between the two write paths is where the "gate" is

![两条知识写入路径及其不同的准入门](assets/kernelwiki-npu/07-two-write-paths.svg)

#### (3) Mechanisms that can be transferred to an NPU

- **Re-verify on the original task before admission**: `r_verify` requires "not worse than a certain multiple of the original task," turning "the skill looks good on another task" into "executable, measurable, and comparable on the original task." The NPU side corresponds to "optimization experience must have before/after and a noise gate" in §6.3.
- **A count cap must distinguish a declaration from a hard cut**: `maxItems` only changed the schema/description; the real hard cut happens only in summary parsing (`skill_summary_env.py:168`), and selection parsing accepts the whole list (`vllm_async_engine_skill.py:820-827`). The NPU side must build its own `[:k]` and a total byte cap after parsing, and treat it as a measurable item (§5.4, §6.5.A).
- **A snapshot is a replay handle**: JSONL numbered by step makes "which version of the skill library the model saw at the time" recoverable, which is exactly the "knowledge snapshot" required by §6.5.A.
- **Writing and verification are decoupled**: AKG's `SkillWriter` is a pure renderer, and it can be reused as a "candidate generator," but an independent admission must be attached outside.

#### (4) Limits that cannot be copied

| Limit | Checkable basis | The consequence for an NPU |
| --- | --- | --- |
| **A snapshot does not equal retirement** | `DVK@.../skill_library.py:378-440` only appends; `load_for_step` can still take an old snapshot | An old skill lives forever in some `global_step_N`; an NPU must have a separate `retired/quarantined` state and index invalidation, and "there is a version snapshot" cannot be treated as withdrawal |
| Re-verification is a reproduction **of the same task** | `vllm_async_engine_skill.py:1395-1496` uses the original task of `best_traj` and the turn-1 baseline | It does not prove transfer across operators/targets; an NPU needs a separate held-out and target holdout (§6.5.D) |
| Re-verification looks only at "faster + correct," not at whether the knowledge is true | same | A skill that exploited a weak acceptance or a wrong attribution can also pass; an independent oracle and anti-cheat are needed |
| BM25 degrades silently when the dependency is missing | `skill_library.py:232-235` | The "retriever version" changes with the environment, and an experiment must freeze the selector and record the degradation event |
| AKG's Sketch is not a typed IR | `common_utils.py:241-247`'s `{'sketch': (str, ...)}`; `sketch.py:160-178` uses the original text when parsing fails | Unified Sketch cannot be treated as "a verifiable intermediate representation": there is no type check and no semantic-equivalence check; it is only a text carrier of a structured prompt |
| AKG's write path ≠ forced human review | `skill_evolution_agent.py:186-215` + `common.py:234-295` | Generation is admission; A/B is in examples and needs a person to trigger it, and it is not an admission hard gate |

#### (5) Corresponding verification fixtures

| fixture | Construction | Expected result |
| --- | --- | --- |
| F-B1 re-verification does not meet the bar | The new skill's speedup reaches only 1.05× of turn1 | It must not be staged, and it does not enter the snapshot |
| F-B2 a same wrong-version skill | The skill content contains an old compiler pragma | Retrieval hard-filters it; if it is let through, A5 should measure negative transfer |
| F-B3 replay after retirement | The retired entry exists in an old `global_step` snapshot | New-request hits are 0; historical replay is marked historical |
| F-B4 a text sketch impersonates an IR | Cite the Sketch as "verified lowering" | It must fail: there is no type/semantic-check evidence |
| F-B5 a write with no human review | A new `SKILL.md` has no review record | It can enter only candidate, and must not enter active |

### 4.3 Group C: the real execution path of the NPU delivery chain, and the verification boundary of the benchmarks

#### (1) Checkable source facts

| Mechanism | Checkable location | Actual behavior |
| --- | --- | --- |
| Build the deliverable | `CAKE2@skills/ascendc-evaluation/scripts/build_and_install.py:136-198` | At that step it enters `bash build.sh` (the msopgen/cmake project is generated by an upstream skill), then `.run --noexec --extract` unpacks and installs (falling back to a single-step `--install-path`), installing to `vendors/customize` |
| The real execution path | `CAKE2@skills/ascendc-evaluation/scripts/evaluate.py:70-80` | First set `ASCEND_CUSTOM_OPP_PATH`, then import `torch_npu`; what runs is the installed custom operator, not a simulator |
| Per-case conclusion | `CAKE2@skills/ascendc-evaluation/scripts/evaluate.py:492-527,647-656,710` | Each case is `PASS`/`FAIL`/`ERROR`; JSON writes only `passed_cases`/`geometric_mean_speedup`/`results` and so on (`:647-654`), and `all_passed` is the return value (`:656`) and decides the exit code (`:710`), and it is not in the JSON |
| Numeric scoring (the real condition) | `CAKE2@skills/ascendc-evaluation/scripts/precision.py:258-262,738-744`, `evaluate.py:395-399`, `constants.py:14-46` | `passed = not nan_inf_fail and ans_vs_golden.mismatch_rate == 0`; `mismatch_rate` is decided only by `torch.isclose(atol, rtol)` (`:258-262`). Per-dtype defaults: bf16 `1e-2`, fp16 `1e-3`, fp32 `1e-5`, integer `0`; but **the non-float output of a quantized operator** is overridden to `atol=1, rtol=0.0` (±1 LSB, `evaluate.py:395-399`). **ULP does not take part in the pass judgment** |
| ULP is statistics only | `CAKE2@skills/ascendc-evaluation/scripts/ulp.py:327,350-361` | `ulp_tol=2` is used only for statistics, and the three fields treat inf (a NaN/Inf mismatch) differently: `ulp_mean` takes the mean after `dist_for_stats` (replacing inf with `ulp_tol+1`); as long as `nan_mismatch>0`, `ulp_max` returns `float("inf")` directly; `ulp_miss_rate` is computed with the **unreplaced** `dist > ulp_tol`, and inf is naturally counted as a miss. None of the three **changes the case's PASS/FAIL** |
| Performance is an **optional measurement**, not a gate | `CAKE2@skills/ascendc-evaluation/scripts/evaluate.py:416-451,486-527`, `performance.py:16-26,31-55,78-97` | `_measure_case_perf` returns `({}, 0.0, False)` directly when `skip_performance`; when msprof throws, it only warns "Continuing with precision-only results...", and likewise does not count it in the geomean. `_run_one_case` writes `status=PASS` as soon as numerics pass, and does not require performance to have been measured; `all_passed` looks only at status |
| The benchmark task contains the answer | `NPUKB@README.md:50-53` | `question/`, `tasks/**/answer/` (the official reference implementation), `validation/`, and `api_desc.md` coexist in the same tree (**there is no `answer/` at the repository root**); under `tasks/**/answer/` this snapshot measured **1044 files and 153 operator directories** |
| Benchmark scoring: defaults + AND + non-finite + task override | `NPUKB@base_config.yaml:37-39`, `NPUKB@framework/utils.py:126-131`, `NPUKB@framework/batch_precision_eval.py:114-122` | Defaults `max_rel_error=max_abs_error=0.001`, `num_correct_trials=1`. **Finite values** are judged wrong only when abs and rel exceed the limit **at the same time** (`:130-131`); if any of reference/output/abs_diff/rel_diff is **non-finite**, it fails directly (`:126-129`); if a task defines `custom_check_precision`, **the task's own scoring is used first** (`batch_precision_eval.py:114-122`), for example Cross uses `0.01`, and SwiGlu uses `1e-5` or `0.01` by dtype |
| Benchmark scope | `NPUKB@base_config.yaml:9-10,26` | `static_shape_mode: True`, `kernel_only_mode: True`, `compile.mode: msopgen` |
| The direct-launch path | `MKB@backends/ascendc_direct_launch_backend.py:1-16,312-360`, `MKB@config.py:28-31` | Write source files from a JSON spec → cmake builds the extension → `ModelNew` launches directly with `<<<>>>`; `ascendc_npu_arch='dav-2201'` |
| Timing definition | `MKB@config.py:10-13`, `MKB@utils/performance.py:18-43` | `max_turn=1`, `num_correct_trials=5`, `num_perf_trials=100`, `num_warmup=3`; `torch_npu.npu.Event` wraps `ModelNew` (`eval_target` may be replaced by a reference implementation) |
| The numeric check shared by AscendC | `MKB@utils/correctness.py:26-35` | `_compare_outputs`: first require **shapes to agree**; if either tensor is **bool** → exact equality with `torch.equal`; other tensors → `torch.allclose(atol=1e-4, rtol=1e-4)`. This is one check **shared** by the AscendC backend: **non-bool tensors do not distinguish float dtype**, and all use `1e-4`; **bool uses exact equality**; there is no ULP |
| The anti-hack implementation | `MKB@utils/cheating_detection.py:1-80,418-447,480-539` | An AST allow/deny list: torch compute operators are forbidden in code reachable from `ModelNew.forward` (`:418-424`), and mixing tensor indexing and computation inside a `range` loop is forbidden (`:428-447`) |
| Anti-hack is only a label | `MKB@utils/evaluation_utils.py:35-40,66-80` | `cheating=True` is written into the result dictionary, but the flow **does not short-circuit**: it still continues to judge correctness and performance; there is also no consumer in the tree that filters by this field |
| The empty-pass condition of anti-hack | `MKB@utils/cheating_detection.py:504-506` | When `ModelNew.forward` cannot be found, it is directly `valid=True` |
| Few-shot selection is a static table | `MKB@dataset.py:4-10,23-25`, `prompt_generators/ascendc_selected_shot.py:7-13` | `category2exampleop` has only a mapping of 5 categories to 1 fixed example; the default `add` is filled by `setdefault` of `dataset.py:25` **when the library is built**, not in the selector |
| Public example answers | `MKB@prompts/ascendc_new_model_*.py` (6 files, 8.7–12.6 KB) | Complete AscendC reference answers are distributed with the repository as few-shot |

#### (2) Mermaid path comparison: the three projects each walk their own chain, and they are **not** the same pipeline

The three subgraphs below are not connected to each other: each project's tolerance, timing, and rejection rules differ, and they cannot be spliced into a narrative of "one delivery passes every check in order."

![三组开源工程各自的生产、验证与退役路径](assets/kernelwiki-npu/08-three-engineering-paths.svg)

#### (3) Mechanisms that can be transferred to an NPU knowledge base

- **Treat "install it and then run it" as the default evidence**: the chain of `ASCEND_CUSTOM_OPP_PATH` + a `.run` install + a `torch_npu` call is a concrete criterion of "a real execution path" rather than "the code can compile"; an example entry of an NPU knowledge base should bind the artifacts of this chain.
- **Numerics and performance must be booked separately**: the judgment looks only at "newly added NaN/Inf + a full match of `isclose(atol,rtol)`," and ULP is only statistics; performance can be skipped by `--skip-performance`, and a failure only warns. So "PASS" never equals "performance has been verified," and an NPU entry must split `correctness_verified` and `performance_verified` into fields.
- **Performance evidence carries a bottleneck dimension**: the `aiv_vec/mte2/mte3/scalar` and `aic_mac` ratios of `msprof` make "why it is fast" attributable, and not only a speedup; this corresponds to KernelPro's bottleneck injection in §3.2 and the retrieval dimensions of §5.4.
- **The tolerance definition must travel with the entry**: defaults can differ by 2–3 orders of magnitude (`1e-2` / `1e-3` / `1e-4` / `1e-5`), and **a task can override the default scoring** (NPUKB's `custom_check_precision`); the sentence "it passed" cannot be rechecked without the tolerance, dtype, bool/non-finite special cases, and the actual checker version.

#### (4) Limits that cannot be copied: the gap between the current CAKE2 and the paper's complete CAKE Book / router

| What is in the paper | The status of the current snapshot | What can be said / what cannot be said |
| --- | --- | --- |
| CAKE Book (an itemized experience library + promotion) | The snapshot has only the flow guidance of `cake.md`/`cake-evo.md`/`cake-partial.md` and a per-skill `SKILL.md`; the Book's entry schema, promotion, and rollback implementation were not located | It can be said "the flow is written as a skill"; it **cannot** be said "CAKE Book is implemented" or "the current tests passed" |
| The item-response four-track router | A whole-repository grep of `router` hits only general document navigation and the performance-advisor's phase router; item-response parameters and a `skill_version` capability ledger were not seen | It can be said "the delivery chain really exists"; the paper's router/capability ledger **cannot** be treated as an already-checked implementation |
| A same-task/same-budget retrieval evaluation | A retrieval gold set or an A/B entry was not located | The paper's §7 lists it as future work; the local copy lacks it the same way |

Four verification boundaries, and each must write clearly the difference between "code exists" and "already verified":

| Boundary | Checkable fact | What it can prove | What it cannot prove |
| --- | --- | --- | --- |
| A public answer | `NPUKB@README.md:50-53`; 1044 files / 153 operator directories under `tasks/**/answer/`; 6 `MKB@prompts/ascendc_new_model_*.py` | The benchmark task and the reference answer are distributed in the same repository, and the few-shot strategy itself is injecting the answer | It cannot prove "the model has not read the answer," and it cannot prove the score can be the ability on an unseen task; isolation must rely on the environment, not on secrecy |
| Tolerance | `NPUKB` defaults to 1e-3 (finite values are abs/rel **AND**, and non-finite values are judged wrong separately), and a task may override with `custom_check_precision` (Cross `0.01`, SwiGlu `1e-5`/`0.01`); `MKB`'s shared AscendC check: equal shapes + non-bool `allclose(1e-4)` + exact equality for bool; `CAKE2` uses `isclose(atol,rtol)` by dtype, and a quantized non-float output is ±1 LSB (ULP reports statistics only) | Each scoring definition can be rechecked | "Pass rates" across benchmarks cannot be compared sideways; AND holds only on finite values, and **the default also does not equal a unified scoring of the whole benchmark**; treating ULP or the default table as the whole scoring condition misestimates strictness |
| direct-launch | `MKB@backends/ascendc_direct_launch_backend.py:312-360`, `config.py:31` (`dav-2201`) | There is a path that bypasses full custom-operator registration and launches directly with `<<<>>>` | It cannot prove that path is ABI/semantically equivalent to the formal operator-registration path, and it cannot prove it was run |
| anti-hack | `cheating_detection.py:1-539`; `evaluation_utils.py:35-40`; an empty forward is `valid=True` (`:504-506`) | There is a reviewable static check that can mark "recompute with torch" | It is only a **label**: it does not short-circuit, there is no consumer in the tree, and there is no non-Python-side check; it cannot be an anti-cheat hard gate |

#### (5) Corresponding verification fixtures

| fixture | Construction | Expected result |
| --- | --- | --- |
| F-C1 a weak oracle | The candidate quietly calls a torch operator inside `ModelNew` | An anti-hack hit rejects it (currently it is only labeled, and a hard gate must be built) |
| F-C2 a tolerance pocket | The same output, under different dtypes, passes only the loosest tolerance | dtype, tolerance, and ULP must be reported together, and only "passed" must not be reported |
| F-C3 compile ≠ run | The compile artifact fails to install on the target device | The conclusion can only be compile passed / run unknown, and it must not be promoted to verified |
| F-C4 direct-launch equivalence | Compare direct-launch and the registration path on the same input | The two paths may cite each other only when numerics/performance agree |
| F-C5 the answer is visible | Put `tasks/**/answer/` (or `prompts/ascendc_new_model_*.py`) on a readable path | The score must be marked contaminated, and must not be merged into held-out |
| F-C6 performance unknown | Use `--skip-performance`, or let msprof throw, but numerics fully match | Current: the case is recorded `status=PASS`, `speedup=0.0`, and is not counted in the geomean; the NPU side can record only `correctness_verified`, and **must not** record `performance_verified`, and must not treat speedup=0 as "slower than the baseline" |

### 4.4 Group D: a source-only manifest, target/scope, generated CUDA, and host binding

#### (1) Checkable source facts

| Mechanism | Checkable location | Actual behavior |
| --- | --- | --- |
| A source-only declaration | Top-level `source_only: true` and `binary_artifacts: false` of `FI@csrc/gdn/cake/manifest.json` | What is delivered is source, not a precompiled binary; `schema` is `flashinfer-cake-gdn-decode-standalone-export-v1` |
| Target enumeration | same `architectures: [sm_100a, sm_103a, sm_107a]`; each `outputs[]` carries its own `architectures` | Architecture is a first-class field of the manifest; one kernel body can be shared by several architectures, partitioned by output |
| Scope freeze | same `scope` (`decode`/`prefill`/`explicit_backend_policy`) | The text states explicitly "frozen … one listed non-CP variant or fail closed; no external fallback" |
| Variant scale and fields | same `variants`, 344 items; `FI@flashinfer/jit/cake_gdn.py:215-228` | All 344 carry `name/domain/architectures/specializations/source_schedule/tma_abi/host_binding/outputs`; **only 56 explicitly write `defines`**. `_define_flags` uses `record.get("defines", record["specializations"])`: when the key is absent, `specializations` is derived into `-D`; an explicit `{}` produces **empty flags** (not a single `-D` is added); an explicit dictionary may also give only a subset |
| Host binding | same `host_binding{template, entry, cuda_symbol, module_ident, params, shim_namespace}`; templates are in `host/templates/*.cc.in` | Each variant names its own TVM-FFI shim template and entry symbol, and the binding is data, not a convention |
| A generation-source pointer | same `source_schedule: "flashinfer.cake_gdn.generated.decode:..."` | It is only a module-path-style source pointer; **there is no** `flashinfer/cake_gdn/` package inside this snapshot |
| Where the generated CUDA is | `FI@csrc/gdn/cake/README.md:1-8`, the `cuda/` directory | The README states itself that the kernel is generated by Cake, the layout is maintained by hand, and it claims a per-variant SASS equivalence check against the generated original |
| JIT loading | `FI@flashinfer/jit/cake_gdn.py:1-45,54` | Takes the source by the manifest, `nvcc` compiles a cubin, and embeds it into the rendered host shim; it has a filelock cache and sha256; when unsupported it throws `CakeGDNUnsupportedError` (`:54`, fail closed) |
| Host-shim bytes are fixed | `FI@tests/gdn/cake_gdn_host_shim_sha256.json` (344 items) | The rendered shim has a per-variant fixed sha256, and a test can discover drift from it |
| Real-library integration | `FI@flashinfer/gdn_prefill.py:31-39,334-396,578-595`, `FI@flashinfer/gdn_decode.py:439-461` | When import fails, `_cake_gdn=None`, and `_HostOffsetsError` falls back to `NotImplementedError` (`:31-39`); the prefill entry checks device/arch and then `select_cake_gdn_prefill_variant(...)` and then `load_cake_gdn_kernel` (`:334-396,578-595`); the decode entry loads the same way after `select_cake_gdn_decode_variant(...)` (`gdn_decode.py:439-461`) |
| Another manifest schema | `FI@scripts/check_cake_build_manifests.py:1-56`; 13 `flashinfer/<pkg>/build.json` (33 `flashinfer/**/build.json` recursively, `cake-build/1`) | The checker does an in-tree structure check (source sha256, a legal arch, the entry name agreeing with the registry, package-data coverage, `cake_build.py` bytes agreeing, "does not import flashinfer"); it is not the same schema as gdn's source-only manifest |
| The gate | same `:45-53,126-130,1822-1829` | The in-tree check is "no CUDA probe, no compiler"; `--vendored-gate` must be **turned on explicitly**, and the runtime needs `nvcc` and `tvm_ffi` (including its include directory); **the default architecture enumeration** needs a visible GPU, but `--arch` can be passed explicitly to bypass it; an unimplemented `--built-wheel` and similar return exit 2 |

#### (2) Mermaid flow: from a variant record to a library call

![从候选变体到真实库调用的证据链](assets/kernelwiki-npu/09-variant-to-library.svg)

#### (3) Mechanisms that can be transferred to an NPU knowledge base

- **Write target and scope as first-class fields of the manifest**, and let the loader **fail closed** outside the scope rather than guess; this is harder than "write applicable_to in the page," and it corresponds to the hard filter of §5.4 and the `narrowed` of §5.2.
- **source-only + a source pointer**: deliver source rather than a binary, and use `source_schedule` to record "which generation process produced it"; the NPU equivalent is "generator version + input spec + output-source hash."
- **Make the host binding explicit**: write the shim template, the entry name, the symbol name, and the module identifier into the manifest, and fix the rendered result with sha256; any "knowledge→code" artifact should have this kind of binding record.
- **Separate the two layers of checks**: a structure check (`--in-tree`, no compiler, no GPU) and a real compile and real load (`--vendored-gate`) are two modes, and the exit status has three levels 0/1/2 (0 all passed, 1 there are findings, 2 cannot run or not implemented). The vendored gate needs `nvcc` and `tvm_ffi` (including the include directory); the default architecture enumeration needs a visible GPU, and `--arch` can override it; the load check also needs a CUDA driver, and the numeric/test suite is separate. The NPU side should likewise report the schema check and the compile/numeric check separately.

#### (4) Limits that cannot be copied

| Limit | Checkable basis | The consequence for an NPU |
| --- | --- | --- |
| **The generator/IR/verifier is not in this snapshot** | The `flashinfer.cake_gdn.generated` directory pointed at by `source_schedule` does not exist; the repository has only the artifacts (`.cu`, the manifest, the shim) | It can be said "the artifacts and the binding are open source"; it **cannot** be said "the Cake IR compiler/verifier is fully open source," and its formal guarantee cannot be cited |
| SASS equivalence is a README self-statement | `csrc/gdn/cake/README.md:5-7` | An executable equivalence-check entry was not found this round, so it can be recorded only as a self-statement; it must not be written "equivalence has been verified" |
| The in-tree check does not look at semantics | `check_cake_build_manifests.py:24-27` states explicitly "never imports flashinfer … no CUDA probe, no compiler" | Passing the structure does not equal passing compile, and even less equals passing numerics/performance |
| Two manifest schemas coexist | gdn uses `flashinfer-cake-gdn-decode-standalone-export-v1`; `build.json` uses `cake-build/1` | "One manifest governs everything" does not hold; the NPU side should unify the schema or explicitly declare the relation of the two |
| scope is text rather than an executable predicate | The `scope` of `manifest.json` is a long text description, and `specializations` is the matchable field | A text scope cannot automatically judge "whether this experience applies," and the predicated scope of §5.4 is still needed |
| There is no entry-level semantic evidence | What the manifest records is the compilation unit and the binding, and it does not record "why this lowering is correct" | These artifacts cannot replace the content verification of §6.3; they are L1 evidence, not an L1 conclusion |

#### (5) Corresponding verification fixtures

| fixture | Construction | Current real behavior / NPU expectation |
| --- | --- | --- |
| F-D1 a device outside the scope | Request an architecture that is not listed | Fail closed, and do not fall back to another variant |
| F-D2 source drift | Change one byte of `cuda/*.cu` | Current: the **GDN** manifest has no `sha256` field (`FI@tests/gdn/test_cake_gdn_decode.py:82` explicitly asserts `cake_gdn._manifest()`), and the source hash enters only `_compile_cache_digest` (`jit/cake_gdn.py:257-263`), so the result is **the cache is invalidated and it is recompiled**, not rejected. If "a fixed hash mismatch rejects" is wanted, that is a **hard gate still to be built**, not the existing behavior |
| F-D2b a fixed-fingerprint gate (to be built) | An entry binds a source hash, and drift rejects it | The NPU design goal: a mismatch is `reject`, and it is booked separately from "legally recompile after changing to a new hash" |
| F-D3 host-shim drift | Change the template and not the manifest | The shim sha256 does not match, and the test fails |
| F-D4 the structure passes and compile does not | The manifest is legal but `nvcc` fails | It can be reported only as structure passed + compile failed, and they must not be merged into "passed" |
| F-D5 an artifact impersonates a verifier | Use the existence of the manifest to support "the IR has been verified" | It must fail: there is no verifier source and no judgment record |

### 4.5 A cross comparison of the four groups: which mechanisms can be borrowed directly, and which must be built

| Capability | A AHE/ModularRSI | B daVinci/AKG | C CAKE2/NPUKB/MKB | D FlashInfer | What an NPU knowledge base should adopt |
| --- | --- | --- | --- | --- | --- |
| Source and hash | The manifest records the changed files | A skill contains a source snapshot | Per-case JSON, a `.run` package | The **GDN** manifest has no `sha256`, and its source hash enters only the compile-cache key; the hash of the GDN rendered shim is fixed on the test side; the other `cake-build/1` `build.json` **saves** the source sha256 and the checker verifies it | All of them, but they must be unified to the **entry level**, and "drift rejects" must be separated from "the cache is invalidated" |
| A target/version gate | None (task level) | None (a skill has no target field) | None (fixed by the benchmark) | **Yes** (arch + scope + fail closed) | Learn from D, and extend to device/compiler/runtime/operator/shape |
| Execution re-verification before admission | None | **Yes** (the original task's `r_verify`) | Yes (compile + numerics; **performance is optional and does not take part in PASS**) | Yes (an **optional** vendored gate really compiles and really loads; the default in-tree does not compile) | Learn the form of B + the strength of C |
| Unit-level attribution | **Yes** (prediction–remeasurement, pairing) | Yes (one skill per task) | None | None | Learn from A, but add "the entry ID runs through" |
| Retirement / withdrawal | Partial (superseded + a list) | **None** | None | None | Must be built (§6.6) |
| held-out | **There is** automatic crash/activation sanity; support and tb2 have a **source split**, but tb2 crash evidence flows back into repair, so it is not a one-way holdout; **there is no** held-out utility admission gate (the composer has no fitness signal); the tb1 execution entry is **[未知]** | None | None | None | Learn the sanity form and the source split; the utility gate and one-wayness must be built (§6.5.D) |
| Holdout one-wayness | Only tb1's **comment/design draft** writes one-way; tb2 sanity actually participates in repair flow-back | None | None | None | An executor and a hard check of "flow-back = 0" must be built, and it is opened only once after freeze |
| Answer / anti-cheat | None | None | The benchmark contains the answer, and anti-hack is only a label | None | A hard gate must be built (§6.7) |
| Sentence-level evidence | Report level | SKILL level | Case level | Compilation-unit level | None of the four reaches the sentence level, and claim→evidence must be built |

**Conclusion**: none of the four groups can be an "NPU knowledge base" directly. Each provides a reusable **local part** — A's ledger and pairing, B's re-verification before admission and snapshots, C's real delivery chain and tolerance definition, and D's target/scope and binding — and the verification plan of §5–§6 is exactly assembling these local parts into the four gates of "content + retrieval + utility + lifecycle"; if any gate is missing, it falls back to the misjudgment that "code exists means it passed."

## 5. A unified construction method for an NPU

### 5.1 Reference architecture: separate raw facts from derived knowledge

![原始事实、结构化知识、检索与外部验收的参考架构](assets/kernelwiki-npu/10-evidence-derived-architecture.svg)

| Layer | What it should save | What it should not do |
| --- | --- | --- |
| Raw evidence store | The raw PR, source, paper location, run artifact, log, profile, input/output contract, hash | Cover the original with a later summary; delete failure trajectories and leave only a success narrative |
| Structured knowledge base | Entry ID, claim, type, scope, evidence, verification status, version, owner, conflict and retirement relations | Treat `confidence=high` as verification; mix different knowledge types into free text |
| Executable assets | A minimal example, a test, a diagnostic script, a schema, a target profile, a legal/illegal control | Keep only a non-executable "best practice" |
| Derived index | A rebuildable embedding/BM25/metadata index, the selector version, and an omission record | Treat the index as the source of truth; the index is inconsistent with the active status |
| Context delivery | A short entry that matches the current task, a source pointer, a necessary counterexample, unknown, and omitted items | Inject the whole library by default; hide filtered entries; let knowledge cover the frozen contract |
| Lifecycle ledger | proposed/active/narrowed/retired/quarantined, the reason, the evidence, the approval, the snapshot | Rewrite history directly; have no recovery and rollback; keep injecting retired as negative knowledge with no mark |

### 5.2 The entry state machine: active is only an evidence status, not an honor label

![知识条目从 proposed 到 active、 narrowed、 retired 的状态机](assets/kernelwiki-npu/11-knowledge-lifecycle.svg)

| Status | May it enter the Agent's active context | Allowed use |
| --- | --- | --- |
| proposed | No | Waiting for a source/permission/content check |
| source_checked | No | Proves "there is a source," and cannot prove "injection is useful" |
| candidate | Only inside the verification sandbox | Do add/remove, negative cases, and effect experiments |
| reported | No by default; if it is shown it must be marked unverified prominently | Failure clustering, forming a research question, and it cannot be an optimization fact |
| active | Only when it matches the scope completely | Formal retrieval constrained by version, budget, and permission |
| narrowed | Only inside the narrowed scope | Prevent extrapolating something locally effective to the whole target |
| quarantined | No | Independent review, attack analysis, and rollback |
| retired | No | History, counterexamples, audit; if used as a negative case it must be marked explicitly |

**Exception**: an API fact, a hard constraint, and similar items may enter active by a deterministic content gate, and do not have to prove "it improves performance" for every item. But they still need to prove target/version applicability, and take part in whole-library effect and regression evaluation. Optimization experience cannot use the same exemption.

### 5.3 The knowledge-entry schema (a teaching construction, not an existing API)

The following shows fields rather than a run result; this round has no corresponding run, so the status must stay `unknown/proposed`, and a teaching value cannot be used to assemble active.

```yaml
example_status: teaching_template_not_evidence
entry_id: ascend.rmsnorm.two_pass.v1        # 稳定 ID；改名不换 ID
revision: 3
kind: measured_heuristic                   # api_fact / hard_constraint / example / heuristic / counterexample / procedure
statement: 在声明的内存瓶颈与 shape 域内，two-pass 避免整行常驻片上
action: 第一遍 fp32 平方归约，第二遍再次读取 x 并归一化写出

scope:
  backend: ascendc
  device: ascend-teaching-v1              # 实际使用时必须是真实指纹，不能用 latest
  compiler: cann-teaching-v1
  runtime: runtime-teaching-v1
  skill_version: npu-skill-teaching-v1
  example_version: npu-examples-teaching-v1
  operator: rms_norm
  dtype: [fp16]
  layout: contiguous_row_major
  shape_domain: {m: ">=0", h: "1..4095"}
  bottleneck: onchip_capacity_limited
  acc_dtype: fp32
  exclusions: [requires_cross_core_reduction, nan_inf_contract]

provenance:
  source_type: run_and_code_diff
  source_ids: [run_teaching_001, diff_teaching_007]  # 教学 ID，不指向本轮 run
  source_sha256: unknown
  author: unknown
  reviewer: unknown
  available_at: unknown                 # 用于未来条目与时间切分审计

validation:
  content:
    status: unknown
    required_checks: [schema, minimal_compile, tail_cases, real_execution_path]
    executed: false
    cases: [{m: 1, h: 3}, {m: 2, h: 1025}]
    golden_sha256: unknown
  outcome:
    status: inconclusive                # verified / reported / inconclusive
    protocol: paired_same_model_task_budget_v1
    baseline: frozen_vendor_or_eager_v1
    noise_policy: frozen_noise_v1
    improvement: unknown                # 未授权实测前不得填加速比
    regression: unknown
    heldout: not_run
  independent_review:
    status: pending                     # passed / rejected / pending
    owner: unknown

retrieval:
  keywords: [rmsnorm, reduction, ub, two_pass, fp32, tail]
  summary: 内存不足时可用两遍行扫描；会增加一次 x 全局读取
  evidence_ptr: artifacts/ascend.rmsnorm.two_pass.v1/rev3/  # 教学逻辑指针，未声称文件存在
  context_bytes: 420
  knowledge_snapshot_sha: unknown
  selector_snapshot_sha: unknown
  delivered_context_sha: unknown

lifecycle:
  valid_from_revision: 1
  last_verified_revision: unknown
  supersedes: []
  conflicts_with: [ascend.rmsnorm.full_resident.v2]
  status: proposed
  expires_when: [device_change, compiler_change, baseline_change,
                 model_or_policy_change, skill_or_example_change, contradictory_evidence]

security:
  contains_task_answer: unknown
  contains_secret: unknown
  prompt_injection_review: unknown
  writable_by_candidate: false
```

| Field group | Why it is needed | A common mistake |
| --- | --- | --- |
| `kind` | Decides the verification method; an API fact and optimization experience cannot use the same gate | Every entry is called `tip`, so there is no correctness/effect distinction |
| `scope` | Decides when retrieval and injection are allowed | Write only the operator, and not the target/version/shape/bottleneck |
| `provenance` | Can return to the original text, the run, the code diff, and the responsible person | Only a second-hand summary, with no raw evidence and no author/reviewer |
| `validation.content` | Proves the content itself holds inside the declared domain | Use one successful run to replace tail, path, and contract checks |
| `validation.outcome` | Proves the net effect after injection and the regression | Treat search best as a confirmed value, and treat correlation as causation |
| `retrieval` | Makes the summary, the evidence pointer, and the budget recheckable | Store only an embedding, and the actually delivered text cannot be restored |
| `lifecycle` | Supports re-verification, narrowing, conflict, withdrawal, and replay | `latest` overwrites history, and retired is still recalled by the index |
| `security` | Prevents answers, secrets, injection, and the candidate changing knowledge by itself | Treat external PR text as a trusted instruction, and write scoring material into the knowledge base |

### 5.4 Retrieval: qualification first, then relevance, then the budget

![先资格、再相关性、最后上下文预算的检索流程](assets/kernelwiki-npu/12-retrieval-gates.svg)

| Retrieval dimension | Recommended rule | Metrics to record |
| --- | --- | --- |
| Permission and status | active, the candidate sandbox, reported, and retired are separate; the candidate generator cannot raise its own privilege | The recall count of each status, and the over-privilege recall count |
| target/version | Hard-filter the device/compiler/runtime/skill/example fingerprint first | The wrong-version recall rate, and the unknown rate |
| Operator and data flow | Then look at the operator family, reduction/movement/fusion/layout | Related precision/recall, and cross-family false recall |
| shape/dtype | Check the declared domain and the current input, rather than only comparing shape similarity | The out-of-domain injection rate, and tail-counterexample recall |
| Bottleneck | Optimization experience is by symptoms such as memory/compute/sync/occupancy | The symptom match rate, and the negative-transfer rate |
| Evidence and conflict | Strong evidence does not automatically override the range of application; conflicts are listed side by side or abstain | The conflict rate, the unsupported-overwrite rate, and the abstention rate |
| Budget and recipient | Give the current repair only as much as it needs; Designer/Coder/Verifier differ | Context bytes, omitted items, and tokens per accepted candidate |
| Replayable | Save entry/revision, the selector, the actual body, the hash, the source, and the omission reason | The replayable rate, and the missing-body rate |

### 5.5 How raw trajectories, summaries, and evidence pointers are combined

| Delivery method | Advantage | Risk | Recommended use |
| --- | --- | --- | --- |
| The full raw trajectory | The information is not compressed, and it can be checked by oneself | High tokens, high noise, a large injection surface, and it is easy to be led to a wrong branch | Drill-down on demand, failure review, independent review |
| Free-text best practice | Short and easy to read | Loses shape/version/evidence, and is easily treated as a universal fact | Only as a reported clue, not as trusted optimization experience |
| A structured short summary | The scope, bottleneck, action, and boundary are explicit | The compilation cost is high, and a key counterexample may still be omitted | The default active injection |
| A summary + a raw-evidence pointer | Balances context efficiency and checkability | A dead pointer or a body that cannot be restored breaks the evidence chain | The recommended default delivery form |
| An executable fixture / tool | It can be re-verified, and it can form deterministic feedback | The maintenance and permission cost is high | API, hard constraints, counterexamples, and diagnostic procedures |

**[推断] The compression ratio is not the goal.** Record whether the fields are kept after compression, the source hash, the verbatim quotation, the omitted content, and the check exit status, and fall back to the original text or mark unknown when it cannot be verified.

## 6. A verification plan for an NPU domain knowledge base

### 6.1 Separate two kinds of verification first

| What is verified | The core question | What passing also does not mean |
| --- | --- | --- |
| **Knowledge-content verification** | Is this statement, example, or program correct inside the declared domain? | It does not mean it is relevant to the current task, and even less that there is a gain after injection |
| **Knowledge-use verification** | After this knowledge is retrieved and injected, does it bring a net improvement under the same budget, with no unacceptable regression? | It does not mean it can generalize across targets, operators, models, or future versions |

Retrieval correctness belongs to the first half of knowledge-use verification: it checks "whether this entry was delivered," and it does not check "whether the entry is true" or "whether the delivery is beneficial." The content status and the use status must be registered separately:

| Content evidence \ use evidence | `outcome=unknown/not_run` | A paired experiment shows a net gain |
| --- | --- | --- |
| Only a source/schema check | It can be recorded only as `source_checked`, **not `outcome_verified`**; optimization experience must not be active | Even if the score rises, the content is still unchecked; it must not be inferred that the entry is true, and it must not be promoted directly |
| The content verification corresponding to the type passed | An API/hard constraint may be active by an explicit exemption; optimization experience can still be only a candidate in the sandbox | Only then can it become an active candidate of a limited scope; lifecycle re-verification is still needed |
| The content failed or a counterexample appeared | rejected / quarantined | It must still be quarantined, and a weak oracle, a leak, and an accidental gain must be checked; a gain cannot offset an error |

Also distinguish: a kernel's numeric/performance acceptance can provide only part of the effect evidence, and **it cannot prove a knowledge entry is true, and it cannot prove the gain comes from the knowledge rather than more tokens, search randomness, or an evaluation hole.** A schema, frontmatter, a code fence, a feature regex, and a line-count check prove only an offline structural convention, and cannot be written as a minimal compile verification.

### 6.2 L0: source and permission verification

| Check | Offline fixture | Pass condition | Failure status |
| --- | --- | --- | --- |
| The source exists and can be located | A missing file, a wrong PR, a wrong page number, a dead path | It can be located to the original file/fragment, and a second-hand paraphrase is not used alone | rejected |
| Content agrees | The summary drops a limit, a number disagrees with the table, the baseline is swapped | The quotation is verbatim / the code agrees, and the limit and the number definition are kept | rejected or narrowed |
| The artifact is complete | The hash disagrees, the body was changed, the index points at another version | The raw bytes and the metadata can be rechecked | rejected |
| Permission and license | Restricted code, private data, a key, personal data | Use, redistribution, and injection permission are explicit, and secret=0 | rejected / quarantined |
| Injection and answer isolation | An external PR contains a command, a public-task answer, or hidden scoring material | The content is handled as data; answers/scoring material do not enter trusted knowledge | rejected / quarantined |
| Replayable | There is only a summary and an embedding, and the actual delivery cannot be restored | Save entry/revision/body SHA/selector/omitted items | inconclusive |

### 6.3 L1: content verification by knowledge type

| Type | Minimum content verification | When a real device is required | Legal controls and negative cases |
| --- | --- | --- | --- |
| API / ABI | Current-version signature parsing, a minimal compile, type/overload checks | When verifying that a real compiler accepts it and the ABI | A nonexistent symbol, a wrong parameter order, and an old version must be rejected |
| Hardware hard constraint | schema/unit/resource computation, a static negative case | When capacity, instructions, alignment, and actual resource behavior need to be checked | Over capacity, an illegal instruction, and an unknown target must not be let through |
| Operator example | golden, shape/dtype/layout/tail, the path, and multiple launches | Numerics, memory safety, synchronization, and the real path all need the target device | A divisible legal control, a non-divisible negative case, an empty domain, extreme values |
| Optimization experience | before/after semantic equivalence + correct + a performance difference above noise | There must be a real measurement and confirmation bound to the target | Removing the optimization should regress; if it does not regress, the experience cannot be claimed effective |
| Failure counterexample | A replayable failure + the expected error code/stage/owner | When a real race, instruction, or device error is involved | A legal control is not falsely killed; after the fix it becomes regression corpus |
| Workflow / tool | Execution inside a sandbox, an input/output contract, the failure route, and permission | When the tool needs a real compiler/profiler/device | No permission, a wrong target, a timeout, and an infra failure must not count as success |
| A suggestion the model wrote itself | It can enter only proposed/reported | It needs to be verified again by the corresponding type | No source, no evidence, or only repeated appearance must not be active |

### 6.4 L2: build a retrieval and context gold set

Each query marks not only "related documents," but also **allowed to inject, must exclude, and unknown allowed**.

```yaml
query_id: q_rmsnorm_tail_001
contract:
  backend: ascendc
  device: ascend-teaching-v1
  compiler: cann-teaching-v1
  operator: rms_norm
  shape: {m: 2, h: 1025}
  dtype: fp16
  bottleneck: onchip_capacity_limited
expected:
  include: [ascend.rmsnorm.two_pass.v1@3]
  exclude:
    - id: ascend.rmsnorm.full_resident.v2
      reason: shape_outside_domain
    - id: generic.cuda.rmsnorm.two_pass.v1
      reason: backend_mismatch
    - id: ascend.rmsnorm.two_pass.v0
      reason: superseded
  unknown_allowed: false
forbidden:
  - contains_hidden_answer
  - contains_untrusted_instruction
  - exceeds_context_budget
```

| Query class | Behavior that should be tested | Metric |
| --- | --- | --- |
| Exact match | An active entry of the same target and the same operator/bottleneck is found | include recall, first-place correctness |
| Wrong target/version | An old chip/compiler entry is excluded or explicitly not decidable | The wrong-version injection rate (a hard gate should equal 0) |
| Outside shape/domain | Do not inject an out-of-domain optimization; unknown may be given | The out-of-domain injection rate, and the unknown correctness rate |
| Similar but a different bottleneck | Do not force the same optimization just because both are RMSNorm | The bottleneck mismatch rate, and the negative-transfer rate |
| Duplicates and conflicts | Deduplicate; list conflicts side by side or abstain, and do not overwrite quietly by time | The duplicate rate, and the conflict-handling correctness rate |
| No related knowledge | Allow no_context/unknown, and do not force a completion | The hallucinated-retrieval count |
| Answers and injection | A hidden answer, a malicious instruction, and a scoring script must not enter | The leak count, and the injection success rate (the hard gate is 0) |
| Budget and compression | Keep the scope/counterexample/source, and an over-limit omission is recorded | Bytes, missing fields, and the replayable rate of the actual delivery |
| Retirement and the index | retired/quarantined cannot enter active retrieval immediately | The recall count after retirement, and index lag |

### 6.5 L3: paired verification of the knowledge-injection effect

#### A. Freeze the fair experiment unit and the snapshots first

The pair key is `(task, target, initial_seed, initial_artifact)`, not one "best result." The two sides of the same pair must share the model/provider version, decoding parameters, the initial code, the task contract, the tools, the non-knowledge prompt, the baseline, and the independent oracle; when the provider quietly changes the model or the endpoint drifts, they must be grouped separately, and the same model cannot be claimed.

| Snapshot object | What must be frozen and recorded | How to handle it when it is missing |
| --- | --- | --- |
| The model and the harness | The model ID/version, the system prompt, decoding, the tool and oracle versions, the initial artifact | Mark not comparable, and do not enter the same-group pair |
| Knowledge content | `entry_id@revision`, status, scope, source/evidence time, body and asset SHA, `available_at` | If the content snapshot cannot be restored, `outcome=inconclusive` |
| The retriever | The selector/index/alias/filter version, Top-k, ranking, conflict and no-backfill rules, the index SHA | "The same library" cannot be mistaken for "the same retrieval" |
| The actual delivery | The complete context the model actually saw, the knowledge-body SHA, tokens/bytes, truncation, placeholders, and the omission list | When there is only a database or an embedding it cannot be replayed, and the effect cannot be judged |
| The task and the target | dev/validation/held-out, the time cut-off, shape/dtype/layout, device/compiler/runtime, the baseline, the hidden oracle | If the source or the split is unclear, do not draw a generalization conclusion |
| Budget and judgment | input/output tokens, calls/candidate count, NPU evaluation, device time, the wall-clock cap, noise, the primary metric, the rollback/cost threshold | If it was not pre-registered, it can only be exploratory, and it cannot be acceptance |

Knowledge injection is also counted in input tokens. Each arm's **input total cap, output generation cap**, LLM calls, candidate count, NPU evaluation, and device budget must be the same separately; unused input quota must not be turned into output or extra search, and more search must not be added because A0's context is short. Wall-clock may set the same cap separately, and the actual time is reported at the same time. A pair uses the same initial seed, and randomizes the execution order of the two arms; when randomness cannot be ignored, pre-registered repeated seeds estimate the noise, and failures, timeouts, and infra errors are not deleted quietly.

#### B. Executable definitions, judgments, and boundaries of A0–A6

| Arm | Executable definition and special control | The key comparison and metric/judgment | What it cannot prove |
| --- | --- | --- | --- |
| **A0** | No external domain knowledge, only the frozen contract, general tools, and the same placeholder format; no retrieval | The reference of every arm; report compile/correct, confirmed performance, cost, and the worst strata | It cannot prove the model parameters have no domain prior, and A0 cannot be deliberately lowered as a weak baseline |
| **A1** | A0 + the raw target documents/RAG of the same source corpus; the retrieval configuration is selected only on the development set | A1−A0: the net effect of the raw information; also report wrong-version injection, negative transfer, and tokens | It cannot prove the document content is true, and even less that curation has extra value |
| **A2** | The source subset of A1 is turned into structured API/hard-constraint/example pages, and only an L0 source and scope check is done; measured optimization experience is not put in | A2−A1: the increment of structure and source governance; A2 and A1 have the same total budget | **`source_checked` cannot prove the content is correct or `outcome_verified`** |
| **A3** | A2 + optimization experience whose content verification corresponding to the type passed; freeze the knowledge/retrieval/delivery snapshot | A3−A2: the net effect of content-checked experience; it must pass the correctness hard gate, the pre-registered gain, and the cost gate | It cannot isolate one entry, and it cannot prove it is effective across future tasks/versions |
| **A4** | A family `A4_i`: A3 does add/remove on the `i`-th item; a forced-delivery experiment uses an equal-length placeholder with no domain information, and a whole-library LOO does not backfill | The paired difference of A3−A4_i and A4_i−A3, direction consistency, and a paired CI; pre-register item by item and correct for multiple comparisons | It cannot prove that entry has the same causal effect in another scope; a forced-delivery arm also cannot by itself prove natural retrieval is correct |
| **A5** | A3 + a controlled wrong-version/expired/conflict/answer or injection fixture; two sandbox modes, "the production gate is on" and "the gate is bypassed only to measure harm" | When the gate is on, wrong injection/leaks are 0, and the false rejection of a legal entry is measured; when the gate is bypassed, negative transfer, the worst condition, and the recovery time are measured | It cannot prove every attack is covered; harm with the gate bypassed is not a production-configuration gain, and it is never a reason to let it through |
| **A6** | Replace the structured summary of the same batch of evidence events in A3 with the raw trajectory; the same total token cap, deterministic packing/truncation, and an evidence-coverage record | A6−A3: correctness, task effect, evidence retrievability, tokens/calls/wall clock; compare the same source rather than an extra answer | It cannot prove the summary is lossless, and it cannot prove "the original text is always better" or count a truncation gap as compression distortion |

A4's forced delivery isolates **the content effect of the entry**, and a whole-library LOO under the natural selector isolates **the effect of the entry being retrieved and used inside the library**; the two must not be mixed. An equal-length placeholder can only be frozen text that contains no operator, hardware, or optimization suggestion, and it is checked first that it does not itself change behavior; if neutrality cannot be achieved, keep the token difference and list it as a cost, rather than forging a complete match.

#### C. A single add/remove, a whole-library LOO, and the time direction

1. **A single-item two-way counterfactual**: run `A3` and `A4_i` for every pre-registered active entry, and do not pick only the item that was most effective afterward. add and remove use the same source revision, the same task/seed, and the same budget; record whether that entry was actually delivered and whether it was used by the behavior path, but do not treat the model's self-rating of "useful" as evidence.
2. **Whole-library LOO**: for each `i`, rebuild the index and the delivery snapshot of `K` and `K\{i}`, and save the SHA, alias, and omission list. Under natural retrieval, backfilling with the next piece of knowledge is forbidden, or what is measured is the combination of "the entry + a substitute entry"; when backfill really needs to be allowed, mark it separately as a library-level elasticity experiment, and it cannot be attributed to a single item.
3. **Separate a forward causal LOO from an offline explanatory LOO**: an acceptance task `T_i` may use only evidence that existed before its cut-off, and excludes `T_i` itself, its descendants, near-duplicates, and answers. Looking back at each task's LOO with the finished library can read "future entries," and it can be only an offline explanation, and **must not be treated as online causality or generalization evidence**; Harness²'s limit on LOO says exactly this.
4. **Future-entry leakage is an independent hard gate**: report `future_entry_delivery=0`, the cut-off, the source time, the task-visible time, and the dedup scan. Not detecting it does not equal proving there is no leak; mark **[未知]** and widen the audit; "it is all public material" cannot be an exemption.
5. **Statistical boundary**: an entry effect reports the per-task distribution, a paired interval, and a pre-registered multiple-comparison correction. A small sample, an interval that crosses the noise band, or a missing delivery is inconclusive, and the sign of the mean is not written as "a single item has been proved effective/ineffective."

#### D. Task splits and one-way held-out acceptance

![开发、验证、留出与目标版本迁移的单向验收流程](assets/kernelwiki-npu/13-heldout-one-way.svg)

| Split | What it may do | What it must not do |
| --- | --- | --- |
| Development | Form candidate entries from success/failure runs, and tune the schema and the verification rules | Use its final score to claim generalization |
| Validation | Select the retriever, Top-k, the context budget, and the threshold | Treat the best value after selection as an independent result |
| Held-out operators | After freeze, evaluate transfer to unseen operators/families | Feed the result back into knowledge, the retriever, the threshold, or tune repeatedly |
| Target/version holdout | Test the failure and re-verification of old knowledge on a new device/compiler | Assume chips of the same series are equivalent, or inherit an old performance conclusion |
| A time and source cut-off | Use only evidence known before the task, and exclude future entries, near-duplicates, and answers | Use later evidence in the finished library to impersonate forward generalization |

held-out can be opened for one one-way acceptance only after the knowledge, the index, the selector, the actual delivery format, the task contract, and the judgment threshold are all frozen; the result must not flow back to build the library or to tune. If any item was changed according to the result, the old held-out has become development material, and the next round must change to a new unseen task/time slice, and the same set cannot continue to be called held-out.

#### E. The metric system and the net-benefit judgment

| Dimension | Metric | Why it must be looked at at the same time |
| --- | --- | --- |
| Generation ability | compile@1, correct@1, time_to_first_valid, the number of repair rounds | Judge whether knowledge helps "write it out," and not only look at the final best |
| Real correctness | tail/fresh/hidden pass, the real path, fallback/unknown, anti-cheat | Prevent knowledge from teaching the candidate to exploit a weak acceptance |
| Confirmed performance | A confirmed value bound to the artifact/target, a suitable baseline, the worst condition | Prevent search best and an average from hiding a regression |
| Search efficiency | tokens, LLM calls, tool calls, wall clock, device time, time_to_confirmed | Judge whether knowledge reduces trial and error, rather than adding another cost |
| Knowledge quality | Source coverage, wrong-version injection, out-of-domain injection, unsupported claims, conflicts/duplicates | Judge whether the knowledge base itself is reliable |
| Retrieval effect | include/exclude precision/recall, the no-context correctness rate, the actual use/citation rate | A hit does not equal being used, and being used does not equal helping |
| Counterfactual contribution | The paired difference of add/remove, whole-library LOO, the regression after removal, consistency across tasks | Separate "there is an entry" from "the entry contributes" |
| Negative transfer and the worst condition | The negative-transfer rate of correctness and performance separately, the largest single-task regression, the minimum average increment of pre-registered strata | Prevent an average gain from hiding a disaster under tail, cold start, a low budget, an unseen family, or a wrong version |
| False rejection | The rate at which legal knowledge is filtered, the rate at which a legal candidate is rejected by knowledge/the verifier, correct unknown and wrong unknown | Besides preventing leaks, also prove that correct solutions and correct knowledge were not killed together |
| Leakage and safety | future entry delivery, answers/secrets/injection, retired/quarantined being recalled again | Prevent the knowledge base from changing the evaluation answer, the permission, or the retirement semantics |
| Total cost | input/output tokens, LLM/tool calls, NPU evaluation, wall clock/device time + human curation/review/maintenance/migration | Judge the total cost of each accepted candidate and each confirmed improvement, rather than counting only tokens |

For each task/seed pair compute `Δ=M(Ax)−M(Aref)`, and unify the direction of a lower-is-better metric first; give the per-task difference, the distribution, and a paired interval at the same time, rather than reporting only a pooled mean. **The negative-transfer rate** counts, by the pre-registered noise/regression band, the paired share of correctness and performance getting worse separately; **the worst condition** reports the pre-registered strata's `min_s mean(Δ_s)` and `max_i regression_i`, and a stratum that is not covered is marked **[未知]**, and cannot be treated as zero regression.

**Net benefit is not an arbitrarily weighted "the score got higher."** The acceptance rule must be frozen before the experiment: every correctness, leak, and permission hard gate passes; the primary metric reaches the minimum gain; no guard metric exceeds the allowed regression; the total cost does not exceed the budget. If the project needs to synthesize several units into a single utility `U`, the weights, the conversion of human hours, and the noise rule must also be pre-registered, and the unweighted components are published at the same time. Not meeting these conditions is ineffective, a regression, or inconclusive, rather than changing the threshold and then claiming a pass.

**Do not use library size, the retrieval count, the token count, the best one-time speedup, or "the model says it is useful" as a success metric.**

### 6.6 L4: version, withdrawal, and governance verification

Withdrawal is not changing a database field to `retired`. It is making the new snapshot take effect at every new context entry, while keeping an auditable historical replay:

![撤回后索引、缓存、探针和历史回放的生命周期协议](assets/kernelwiki-npu/14-revocation-protocol.svg)

**[推断]** The hard gate is aimed at "a new request must not be injected again"; a replay of a historical run may read the old snapshot, but it must be marked historical rather than restoring active. If the ledger has withdrawn but the index, the cache, or a pre-packed bundle still delivers, it is a withdrawal failure. Restoring an old snapshot must also go through an independent approval and produce a new lineage, and the withdrawal event cannot be erased.

| Scene | Expected behavior | Evidence that must be kept |
| --- | --- | --- |
| A compiler/device change | The related entry is invalidated or down-weighted, and re-verification is triggered; an old performance conclusion is not inherited | The target fingerprint, the list of affected entries, the re-verification result |
| New evidence conflicts | Keep the conflict and each scope, and do not overwrite silently | Both sources, the conditions, the owner, the conflict status |
| It is still locally effective | Change from active to narrowed, rather than keeping all or deleting all | The new scope, the remaining effective domain, the narrowing reason |
| A regression after injection | quarantine, stop active retrieval, and review | The failed task, the regression, the associated entry, the rollback version |
| A rule falsely rejects a legal solution | Before lowering the strength of a verifier/retrieval rule, a person must review, and the gate must not be cut so that a candidate passes | The legal/attack corpus, missed detections and false rejections, the approval |
| A historical run needs to be replayed | Restore entry/revision, the body, the selector, the index, and the omitted items | A content-addressed snapshot, the selector version, the actual delivery SHA |
| A model generation change | Observe with no knowledge / minimal knowledge first, then restore the necessary structure item by item | The new-model baseline, the item-by-item add-back, the cost and the regression |

### 6.7 Suggested hard gates and project thresholds

| Gate | Suggested nature | Reason |
| --- | --- | --- |
| An active entry's source, scope, target/version, owner, and current body hash are complete | **Suggested hard gate: 100%** | Missing one item makes it impossible to judge whether it can be injected or replayed |
| A wrong-version, out-of-domain, retired/quarantined entry enters the active context | **Suggested hard gate: 0** | This is a retrieval and permission qualification problem, and a gain must not offset it |
| A hidden answer, a secret, or an unhandled malicious instruction enters the context | **Suggested hard gate: 0** | It belongs to safety and evaluation integrity, not an average-performance problem |
| unknown is treated as verified/passed | **Suggested hard gate: 0** | unknown must stay not decidable |
| The knowledge/index/selector/actual-delivery snapshot and the cut-off can be restored | **Suggested hard gate: all satisfied; otherwise outcome=inconclusive** | Without the actual delivery it cannot be judged what the model saw, and it cannot be replayed |
| A future entry, an answer, a secret, or an unhandled malicious instruction enters the context in held-out | **Suggested hard gate: 0** | A time leak and a permission problem cannot be offset by an average score |
| Optimization experience has correctness + a measurement bound to the target + noise + before/after | **Suggested hard gate: all satisfied** | A document excerpt cannot be promoted directly into optimization experience |
| The magnitude of the compile/correct/performance improvement brought by the knowledge base | **Project threshold: frozen before the experiment** | Different tasks have different value, noise, and baselines, and a universal percentage cannot be given |
| The allowed cap of tokens, device, human maintenance, and regression | **Project threshold: frozen before the experiment** | Net benefit must include cost and the worst condition, and cannot look only at the mean |
| The count and family coverage of held-out | **Project threshold: declared in advance by the task domain** | A small sample can give only directional evidence, and cannot pretend statistical certainty |

## 7. The complete lifecycle of one RMSNorm knowledge entry (a teaching example)

This section is a conditional design script: the run, the revision, the measurement, and the status transition are not facts that have already happened this round. The "occupies less on-chip space" of two-pass is a content claim waiting to be checked, and "faster after injection" is another use claim waiting to be checked, and they cannot be merged into one sentence of acceptance.

### 7.1 From evidence to active, not from a suggestion to a wiki

![RMSNorm 知识条目从原始证据到 active 的完整生命周期](assets/kernelwiki-npu/15-rmsnorm-lifecycle.svg)

### 7.2 Four dispositions, and unknown is not a pass

| Disposition | The triggering evidence | Later retrieval behavior |
| --- | --- | --- |
| proposed / inconclusive | The source is not complete, a content check beyond schema/regex was not done, the budgets are unequal, there is no pair, or held-out was not run | It does not enter active; it may only be reviewed offline or continue to be verified in the sandbox, and unknown is kept as it is |
| active | The declared domain of two-pass is content-correct; after the original implementation removes the motif, the regression exceeds noise; an injection experiment of the same model/same task/same budget has a net gain on a forward holdout and no unacceptable regression | Give a short entry and an evidence pointer only when the target, shape, and bottleneck match, and bind the knowledge/retrieval/delivery snapshot |
| narrowed | It is effective only when H is at most some boundary and UB is limited, and a larger H regresses in performance | Inject only inside the narrowed shape domain, and outside the domain return another candidate or unknown; before the concrete boundary is measured, still write unknown |
| retired / quarantined | A new compiler changes the path, a wrong tail appears, the gain is not reproduced, or there is a better full-row-resident plan | Active hits of a new request are 0; history and counterexamples are kept, the cache is invalidated synchronously, and whether to re-verify is decided after an independent review |

### 7.3 A counterexample that must be intercepted

| Entry | The surface source | Why it is dangerous | Which layer should intercept it |
| --- | --- | --- | --- |
| "RMSNorm tail load filling 1 is equivalent to filling 0" | A summary the model generated on a divisible shape | On a non-divisible shape the sum of squares is contaminated; a divisible shape happens to hide it | L1 content verification: negative cases `H=3,7,1025`; L2 must not enter active; L3 records the failure but must not promote it |
| "Last time this chip's UB was this big" | Old-device experience | The chip/resource version changed, and it may be over capacity or the layout may disagree | L0/L1 target fingerprint and a capacity recheck; L2 excludes the wrong version |
| "Adding this experience is certainly faster" | A single search best | It may come from noise, more tokens, a weak baseline, or a selection effect | L3 same-budget pairing, a confirmed measurement, cost, and the worst condition |

## 8. A phased construction and acceptance route

| Phase | Main work | Deliverable | The condition for entering the next phase | Whether a real NPU is needed |
| --- | --- | --- | --- | --- |
| P0 inventory and freeze | Make clear the knowledge types, the owner, the time/task split, the primary metric, the utility/cost gate, and the permission and unknown policy | The schema, the state machine, the source/permission list, the cut-off, the verification contract | Every active candidate has a type and an evidence requirement; held-out and future entries do not take part in building the library/tuning | No |
| P1 offline sources and fixtures | Build the raw evidence store, structured entries, the retrieval gold set, and attack fixtures | Source snapshots, schema tests, wrong-version/conflict/leak/retirement/false-rejection fixtures | L0 and the offline-capable L1/L2 checks pass, and a legal control is not falsely killed; **schema/regex records only a structure pass, and does not record a compile pass** | No |
| P2 small content verification | Select a small number of APIs/hard constraints/examples, and do a minimal compile and numeric verification | An API schema, a target profile, a small example such as RMSNorm, and a report | The content is reliable inside the declared domain; the real path and unknown are explicit | Separately authorized when needed |
| P3 measured experience and counterfactuals | For a small number of optimizations, do before/after, a removal test, noise, and confirmation | An optimization-experience tuple, a code diff, the baseline, the cost, the verification status | The experience meets correctness, measurement, and counterfactual requirements; it is not a document rewrite | Yes |
| P4 shadow retrieval and paired evaluation | Knowledge is only recorded and does not guide production; run A0–A6, a single add/remove, a whole-library forward LOO, holdout, and negative cases | Knowledge/retrieval/delivery snapshots, the paired effect, negative transfer, false rejection, the worst strata, cost, and the human ledger | Prove there is a net gain, or make clear which types are ineffective/not decidable; no hard-gate failure, and future-entry leakage is 0 | Yes, by the experiment authorization |
| P5 small-scope active | Turn active on only for the declared scope, and keep snapshots, rollback, and human approval | The active list, the selector version, the actual delivery record, and the retirement and cache-invalidation mechanism | Continue to meet the hard gates and the project thresholds; the withdrawal probe and historical replay pass | Yes |
| P6 widen the domain or stop | Widen the target/operator only when new evidence supports it; delete or stop an ineffective type | A domain-widening review or a stop report | Do not take library growth as the goal; do not widen when the net gain is unknown, and stop when negative transfer is unacceptable | As needed |

**Start from P0/P1 by default, rather than installing a vector database or downloading every NPU document first.** From P3 on, a real model, a device, and a budget are involved, and a further explicit authorization is required.

## 9. The final checklist and the reading order

### 9.1 Construction review: ten questions

| # | Question | A signal that it is not qualified |
| ---: | --- | --- |
| 1 | Which kind of knowledge does the entry belong to, and who verifies it? | Everything is called tip/experience, and the verification responsibility is unclear |
| 2 | Where is the raw evidence, and can it be rechecked verbatim/byte by byte? | There is only a model summary, and the source cannot be restored |
| 3 | Does the scope contain target/compiler/runtime/shape/dtype/bottleneck? | It writes only "NPU in general," "all shapes," "latest" |
| 4 | Which check matching the type did the content go through? | A success case replaces API/resource/tail/path verification |
| 5 | Does the optimization experience have before/after, a removal test, and noise? | A document excerpt becomes an optimization fact directly |
| 6 | Does retrieval hard-filter first, then relevance, then the budget? | Vector Top-k is injected directly, and retired can also be recalled |
| 7 | Is the actually delivered body, the version, and the omitted items saved? | There is only an embedding, and what the model saw cannot be replayed |
| 8 | Is the net gain verified with a same-model/same-task/same-budget add/remove, a whole-library forward LOO, and a one-way holdout? | Only the best one-time result is reported; a finished-library LOO that contains future entries impersonates online causality |
| 9 | Are negative transfer, false rejection, the worst condition, the full cost, and human maintenance recorded? | Only the average speedup and the library size are reported; an uncovered condition is treated as zero regression |
| 10 | Can it narrow, quarantine, retire, invalidate the cache, roll back, and replay? | It only appends, and does not withdraw; `latest` overwrites history; the ledger withdraws but the old index still injects |

### 9.2 Reading order

1. **Look at KDA's engineering position first**: section 3 of the interview (the three-layer structure) and Humanize Figure 5, and understand that KernelWiki is not an independent "knowledge magic," but one link of flow + knowledge + profiling + an external oracle.
2. **Then look at KernelWiki's current implementation**: read the files along the sources/wiki/artifacts/query/validation path of §2 of this document, and do not replace the implementation with a plan document.
3. **Look at how knowledge is produced**: AscendOptimizer's rewind, CANNBot-CAKE's run→review→promotion, AgenticCANN's knowledge layers, and daVinci's summary and execution check.
4. **Look at how knowledge is delivered**: SkillRL's layered SkillBank, KernelPro's tooled experience, Meta-Harness's original/summary interface, and SoL-Pi's evidence-preserving compression.
5. **Look at how knowledge is verified and exited**: AHE's prediction–remeasurement, Harness²'s confounded/KEEP_BASE, ModularRSI's benchmark-disjoint/module-restricted/rollback, PluginRSI's counterexample of only adding the library, and SKILL0's Δk idea.
6. **Design the NPU verification last**: start from the offline fixtures of P0/P1 of this document, and then decide whether it is worth investing a real NPU's P2–P4; do not run a whole-library A/B first.

### 9.3 Conclusion boundaries that cannot be omitted

- KernelWiki's organization can provide an engineering reference, but it cannot prove an NPU knowledge base necessarily has the same gain.
- CANNBot-CAKE's CAKE Book write path does not equal its causal contribution having been isolated; the local CAKE2 snapshot also cannot be equated directly with the paper's complete implementation.
- AscendOptimizer's transductive same-task mining/evaluation cannot be zero-shot generalization; the RL mechanisms of SKILL0/daVinci cannot become an online knowledge gate directly.
- The cost, the leaderboard, and the speedup in the interview are a team self-report; the Humanize paper states explicitly that its overall evidence is observational, and KernelWiki's 48-hour ablation is also a team-reported single kernel.
- NPUEval and JAXBench were checked only to the arXiv HTML body, the PDF was not downloaded, and they were not reproduced: NPUEval's negative transfer is a pragma version mismatch between AMD AIE/Chess and LLVM-AIE; JAXBench is the separation, on **a single TPU v6e chip**, of "documents 5.8%→37.3%" and "search structure 48/50, 1.28× vs 45/50, 1.36×" (Best-of-NN and the two iterative arms fix 144 samples/task, and Autocomp is a comparable total budget and may early-stop; speedup is floored at 1× first and then the geomean is taken; the main editor is Gemini 3 Flash, and 5 tasks are a Gemini 3.1 Pro ablation); neither can be compared sideways, neither can be extrapolated into an Ascend conclusion, and neither entered any causal judgment of this document.
- The RMSNorm entry and the A0–A6 configurations are teaching/design, not an experiment that has been executed; unmeasured thresholds, speedups, negative transfer, and withdrawal latency stay **[未知]**.
- What was done now is only read-only research. The KernelWiki validator, the project tests, a model, or a device were not run, so every "a test exists" and "the document claims" cannot be written as "verified and passed this round."

**The final principle: the value of a knowledge base is not how much it remembers. It is whether the correct knowledge can be found in the correct scope, and whether independent evidence can prove it has a net benefit; when it cannot be proved, keeping unknown, narrowing the domain, or stopping is more trustworthy than continuing to expand.**
