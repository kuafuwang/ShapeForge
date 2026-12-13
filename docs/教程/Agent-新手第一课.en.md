[English](Agent-新手第一课.en.md) | [简体中文](Agent-新手第一课.md)

# First lesson for a new agent

This is for someone using a coding agent in ShapeForge for the first time. After this page you should be able to answer three things: whether you are changing a candidate or the harness; which files you must not touch; and how to leave a minimal change that someone else can review.

Editing repository files does not itself require GPU or model authorization. The default is read-only investigation and CPU tests. Any real GPU check, paid model, `taic run`, or `taic resume` still requires the user to ask for it explicitly; not starting a search is not permission to run a GPU test.

## Separate the two kinds of work first

The easiest mistake in ShapeForge is mixing "make this kernel faster" with "change how the harness evaluates it."

A candidate is the kernel implementation being changed. The harness is the independent repository machinery that loads the task, checks safety and correctness, measures performance, and records evidence.

| Work | What you change | Who accepts it |
| --- | --- | --- |
| Candidate work | Algorithm, fusion, tiling, Host Tiling, execution geometry, candidate source | The task contract, ABI, and the safety and measurement boundary |
| Harness work | Task loading, evaluation, dispatch, evidence, the index, whether a speedup may be stated externally, docs, and tests | The repository's fixed tests, historical evidence, and a human authorization |

### Words you will meet immediately

| Term | Plain meaning here |
| --- | --- |
| ABI | The application binary interface: buffer slots, dtypes, access rights, scalar arguments, and launch geometry expected by the evaluator |
| EvalReport | The schema-4 evaluation result. `status` says whether this mode passed; `stage` says where it stopped; correctness and timing details are separate fields |
| SHA / digest | A content-derived identity for exact bytes or a proposition. Matching it supports identity; it does not prove that code ran |
| Artifact | A concrete recorded object such as candidate source, a bundle entry, frozen geometry, or a report—not a vague claim that "something was produced" |
| Epoch | A named evidence boundary. A closed epoch is not edited to accommodate a new result |
| Typed failure | A stable `code=` or testable refusal that tells you what was rejected and what to inspect next |

A newcomer should remember this: **do not change the harness just to make an evaluation turn green.** If the candidate is wrong, fix the candidate. If the evidence is insufficient, mark it `unknown`, `blocked`, or "not authorized." Do not move the gate.

## Reading order for the first hour

Do not start with the largest design document. Read in this order: learn what is true today, then read the history.

1. `AGENTS.md`: project boundaries, current status, and evidence that must not be rewritten.
2. `README.zh-CN.md` or `README.md`: the public project boundary. Do not treat the old Triton description as the current state.
3. [agent-skills.md](../agent-skills.md): which skill to load, and where the authoritative skill source lives.
4. One architecture document that is directly related to the task, for example search, evaluation, the data layer, or Scratch.
5. `tests/README.md`: which tests you may run, and where to read when one fails.

When a historical document is dated, its numbers, run paths, test counts, and conclusions hold only for that day. They can explain why the current design looks like this. They cannot prove that today is still the same.

## A safe reading checklist

Before editing, write five sentences:

1. **Whether this belongs to the candidate or the harness.**
2. **Which file is authoritative.** Do not guess the implementation from a retelling in another document.
3. **Which identities will move.** That includes the candidate SHA, geometry, build products (artifacts), content digests, the prompt fingerprint, and the task-file list locked when the run starts (the task-pack closure).
4. **Which checks are allowed.** CPU tests are allowed. GPU, paid search, and a real device need a separate authorization.
5. **What will prove success.** A test node, a diff, a report field, or a judgment explicitly marked unverified.

If you cannot write those down, stay read-only. Putting "I am not sure yet" in the report is better than adding a sentence that only sounds complete.

## How a minimal change lands

```mermaid
flowchart TD
  A["Confirm the work boundary"] --> B["Read authoritative sources and related tests"]
  B --> C["List the evidence surfaces that must not change"]
  C --> D["Make the smallest edit"]
  D --> E["Run directly related CPU tests"]
  E --> F{"Does the edit change behavior or evidence identity?"}
  F -->|no| G["Report an explanation or formatting-only change"]
  F -->|yes| H["Add fixed tests or obtain separate authorization"]
  G --> I["Provide the diff, checks, and uncertainties"]
  H --> I
```

### Which files to touch first

- Fixing a clearly wrong explanation: edit the document that states it, and link to the current code or the authoritative document.
- Fixing a clear bug: change the smallest code path, and add a test that catches that bug.
- Changing a public contract, publication, tolerance, budget, permission, or trust: do not do it in passing. Ask first.

### Leave these alone by default

- Frozen evidence under `tests/support/golden/**`;
- `targets/*/{experience,device}.md`;
- Prompt surfaces in `backends/*/skills/**` and `taic/flows/**/SKILL.md`;
- Completed epochs, acceptance packages, manifests, and historical runs;
- Credentials, raw model transcripts, and vendor materials.

If those surfaces need to change, stop and tell the user why, and which fingerprints will move. Do not edit first and ask later.

## Checks you will use

| I need to… | Command | May it use a GPU or paid model? |
| --- | --- | --- |
| List current v2 tasks | `uv run python -m tcenv.cli tasks` | No; CPU-side discovery |
| Run the standard safe suite | `uv run pytest -q -m 'not gpu and not llm and not slow'` | No; CPU only |
| Check documentation | `uv run pytest -q -n 0 tests/shared/test_docs_integrity.py tests/shared/test_doc_visual.py` | No; CPU only |
| Evaluate a candidate, even with `--quick` | `uv run python -m tcenv.cli eval-v2 OP KERNEL --quick` | Real Metal GPU; explicit authorization required |
| Start or resume a search | `uv run taic run` / `uv run taic resume` | Can use both a paid model and the GPU; explicit authorization required |

The safe CPU suite:

```bash
uv run pytest -q -m 'not gpu and not llm and not slow'
```

When you change docs or a skill entry, run this first:

```bash
uv run pytest -q -n 0 tests/shared/test_docs_integrity.py
```

When you are looking at one failure, reproduce it in a single process:

```bash
uv run pytest -q -n 0 <nodeid>
```

Read the failure report at `logs/pytest/triage/triage_summary.md` first. The JSON between `BEGIN_AI_FAILURE_HANDOFF` and `END_AI_FAILURE_HANDOFF` is the reproduction basis. Do not delete an assertion, add a skip to a GPU test, or loosen a tolerance just to make a test pass.

## Eight sentences a newcomer is most likely to get wrong

| Do not say | Say this instead |
| --- | --- |
| Triton→Metal is still the current comparison path | That comparison baseline is retired; Triton survives only in historical text |
| The search best is the confirmed speedup | Only a new-seed remeasurement after search, still on the same candidate, can enter a confirmation conclusion |
| A CPU or protocol pass is a GPU pass | Write CPU, real Metal, simulation, and unauthorized separately |
| NPU simulation means the real device works | Qingwei NPU currently has only offline simulation; it cannot support real-device correctness or performance |
| This test used to have 126 cases, so it still does | A historical test count holds only for that time; collect again today or cite a new epoch |
| The document says it exists, so the code must have it | Open the current code and check; a document is only a clue |
| Historical evidence can be updated in passing | Frozen evidence stays frozen; new evidence goes in a new phase or a new epoch |
| This command only reads | Check whether it writes an index, spends money, calls a model, or touches a GPU |

## How to write a task for an agent

A good task for a coding agent is more useful than a large goal. Include five parts:

1. **Goal:** which specific behavior or which sentence to change.
2. **Evidence:** the current code location, the failing node, or the document contradiction.
3. **Boundary:** which files may be edited, and which are read-only.
4. **Checks:** which test to run, and what must not be run.
5. **Report:** the actual diff, the check output, and what is still uncertain.

A poor prompt is "look through the whole repository and fix things along the way." That produces a wide, hard-to-review set of changes that conflict with each other.

## Keep reading

- Writing a kernel for the first time: [First lesson for generating a kernel](Kernel-生成新手第一课.md).
- Reading a performance or confirmation result for the first time: [Introduction to kernel measurement and evidence](Kernel-测量与证据入门.md).
- Sorting free-text feedback: `.pi/skills/harness-feedback/SKILL.md`.
