[English](NPU与昇腾资料.en.md) | [简体中文](NPU与昇腾资料.md)

# NPU / Ascend operator-generation materials

This document is a supplementary search record for a public-account paper-download task. It answers two questions: whether AscendCraft's DSL engineering is public, and whether the current materials contain only GPU work. The conclusion is: **no official AscendCraft implementation was found, but NPU/Ascend-related work is far more than one paper; CANNBot-CAKE, AscendKernelGen, AKG, and others have real engineering that can be read.**

This round downloaded only papers and source. It did not run GPU/NPU, install CANN, or execute these agents. Paper numbers are the original papers' figures. They are not reproduction results of this repository.

## 1. Distinguish two names first

### AscendCraft: the paper exists; official code was not found

- Paper: [AscendCraft: Automatic Ascend NPU Kernel Generation via DSL-Guided Transcompilation](https://arxiv.org/abs/2601.22760).
- Local: [English PDF](2601.22760_ascendcraft-automatic-ascend-npu-kernel-generation-via-dsl-guided.pdf).
- Method: the LLM first writes an Ascend DSL similar to Triton, then generates AscendC through four lowering passes: host, kernel initialization, kernel compute, and alignment/padding.
- Code check: the paper and the arXiv HTML have no code link. A GitHub repository search for `AscendCraft` returned 0. As of this search round, **no official AscendCraft repository published by the authors or Huawei was found**. That does not prove it will never be public, and a same-name or third-party project cannot be treated as the official implementation.
- Currently usable material: the DSL definition in section 3 of the paper, the Softmax example, and the multi-pass lowering and compile feedback in section 4. There is no runnable AscendCraft project locally.

### KernelCraft: an empty repository is not AscendCraft

- Paper: [KernelCraft: Benchmarking for Agentic Close-to-Metal Kernel Generation on Emerging Hardware](https://arxiv.org/abs/2603.08721).
- Local: [English PDF](2603.08721_kernelcraft-benchmarking-for-agentic-close-to-metal-kernel-generation.pdf).
- Platforms: PLENA, AMD NPU, Coral NPU, plus a Sonic BOOM CPU control. It is not Huawei AscendCraft.
- Code check: at clone time `https://github.com/AICrossSim/KernelCraft` had no Git refs. Locally there was only an empty `.git`, so the empty directory was deleted. The project page is <https://kernelcraft-cam.github.io/>. This round did not find a complete implementation after any move.
- Related code that is kept: `/Users/kuafu/CLionProjects/dsl_for_llm/PLENA_Compiler` and `PLENA_Simulator` are kept, but they are the PLENA toolchain. **They are not a complete KernelCraft benchmark/agent implementation.**

## 2. NPU / Ascend papers and projects that have been located

| Work | Main value | Paper | Engineering status and local location |
| --- | --- | --- | --- |
| **CANNBot-CAKE / CAKE2** | Multi-DSL routing, Generation/Evolution, deployment-level CANN operators, verification records, and experience reuse. One of the most complete Ascend agent engineering chains available now | [arXiv:2610.31034](https://arxiv.org/abs/2610.31034) · [local PDF](../可信harness/papers/2610.31034_cannbot-cake.pdf) | **Official, with real content**: `/Users/kuafu/CLionProjects/dsl_for_llm/cannbot` and `cannbot-skills`. The CAKE2 entry is `cannbot/plugins-community/collaborative-agent-kernel-evolution/` |
| **AscendKernelGen** | Ascend-CoT, domain-model SFT+RL, generation and evaluation together. Directly studies low-corpus AscendC generation | [arXiv:2601.07160](https://arxiv.org/abs/2601.07160) · [local PDF](2601.07160_ascendkernelgen-a-systematic-study-of-llm-based-kernel-generation.pdf) | **Official, with real content**: `/Users/kuafu/CLionProjects/dsl_for_llm/NPUKernelBench`. Models and datasets are links only. Weights were not downloaded |
| **AKG kernel Agent** | Designer/Coder/Verifier/Conductor, multi-DSL, multi-backend, Unified Sketch. Suitable for comparing an intermediate representation across GPU/NPU | [arXiv:2512.23424](https://arxiv.org/abs/2512.23424) · [local PDF](2512.23424_akg-kernel-agent-a-multi-agent-framework-for-cross.pdf) | **Official, with real content**: `/Users/kuafu/CLionProjects/dsl_for_llm/akg`, of which `akg_agents/` is the agent subproject |
| **AgenticCANN** | Layered knowledge injection + stage-adaptive evolution, aimed directly at low-corpus generation on Ascend 910B | [arXiv:2607.26661](https://arxiv.org/abs/2607.26661) · [local PDF](2607.26661_agenticcann-automated-ascend-c-operator-generation-via-knowledge-augment.pdf) | **Paper only**. As of this search round no official repository was found. A third-party repository was not used as a stand-in |
| **AscendOptimizer** | Host-tiling evolutionary search + optimization rewind to manufacture verifiable experience. Useful as a reference for the experience lifecycle | [arXiv:2603.23566](https://arxiv.org/abs/2603.23566) · [local PDF](../可信harness/papers/2603.23566_ascendoptimizer.pdf) | `KernelHive/AscendOptimizer` currently has only a release notice that "code, experiments, and docs are not yet public." **The placeholder clone was deleted. Only the paper is kept** |
| **AscendCraft** | An AI-friendly Ascend DSL + constrained multi-pass transcompilation | [arXiv:2601.22760](https://arxiv.org/abs/2601.22760) · [local PDF](2601.22760_ascendcraft-automatic-ascend-npu-kernel-generation-via-dsl-guided.pdf) | **Paper only**. No official project was found |
| **AscendOpGenAgent** | Triton/AscendC operator generation, Benchmark, multi-round optimization. Can be compared as an independent project | This round did not bind a unique paper | **Independent implementation, not the official AscendCraft implementation**: `/Users/kuafu/CLionProjects/dsl_for_llm/AscendOpGenAgent` |
| **MultiKernelBench** | Same-task generation evaluation for CUDA, AscendC, TileLang-Ascend, Pallas, MUSA, SYCL, and others | [arXiv:2507.17773](https://arxiv.org/abs/2507.17773) · [local PDF](2507.17773_multikernelbench-a-multi-platform-benchmark-for-kernel-generation.pdf) | Kept: `/Users/kuafu/CLionProjects/dsl_for_llm/MultiKernelBench`. Includes AscendC direct-launch and anti-hack checks |
| **KernelGenBench** | Multi-chip LLM/agent generation evaluation, covering Ascend NPU, NVIDIA, MUSA, Hygon, Iluvatar, MetaX | This round did not bind a unique paper | Kept: `/Users/kuafu/CLionProjects/dsl_for_llm/KernelGenBench` |
| **KernelCraft** | New-ISA assembly generation, tool calls, simulator/real-device feedback. Covers AMD NPU and Coral NPU | [arXiv:2603.08721](https://arxiv.org/abs/2603.08721) · [local PDF](2603.08721_kernelcraft-benchmarking-for-agentic-close-to-metal-kernel-generation.pdf) | The official main repository is empty. Only the PLENA compiler and simulator are kept |

**Name warning**: CANNBot-CAKE (arXiv:2610.31034, Ascend NPU) is not the GPU paper CAKE (arXiv:2608.12629, Compiler–Agent Co-Design). The two can be compared. They cannot be mixed into the same system or the same set of results.

## 3. What the CANNBot / DSL materials actually contain

Downloaded:

- `/Users/kuafu/CLionProjects/dsl_for_llm/cannbot`
  - The official CANN agent application and plugin entry.
  - CAKE2: `plugins-community/collaborative-agent-kernel-evolution/`.
  - That plugin's documentation explicitly includes AscendDSL/AscendC generation, project build, correctness/performance evaluation, and evolutionary optimization.
- `/Users/kuafu/CLionProjects/dsl_for_llm/cannbot-skills`
  - Skills, evaluation, design, debugging, and experience workflows.
- `/Users/kuafu/CLionProjects/dsl_for_llm/cannbot-dsl`
  - A **sample collection, documentation, and precision tests** for an agent-friendly DSL, including DeepSeek V4.1, Sparse Flash Attention, and other samples.
  - The README says the compiler backend is distributed as a `cannbot-dsl` wheel. This repository should not be miswritten as "the complete DSL compiler source."

Related official materials:

- [CANNBot application repository](https://gitcode.com/cann/cannbot)
- [CANNBot skills](https://gitcode.com/cann/cannbot-skills)
- [CANNBot-DSL samples and docs](https://gitcode.com/cann/cannbot-dsl)
- [CANNBot-DSL API docs](https://cannbot-dsl.gitcode.com/api/)
- [CANN-Bench](https://gitcode.com/cann/cann-bench) (not cloned this round)
- [Official AscendC programming materials](https://www.hiascend.com/cann/ascend-c)
- [CANN open-source project list](https://www.hiascend.com/cann/open-map)

## 4. Which are most worth reading first

1. **To see "how an AI-friendly DSL is designed"**: AscendCraft §3–4 + CANNBot-DSL samples + GPU CAKE's Cake IR. Compare what each hides, what each keeps explicit, and how promises are verified.
2. **To see "a complete NPU generation project"**: CANNBot-CAKE/CAKE2, then AscendKernelGen + NPUKernelBench. The former leans toward the agent workflow and deployment-level delivery. The latter leans toward data, a domain model, and generation evaluation.
3. **To see "a representation and backends across GPU/NPU"**: AKG kernel Agent + MultiKernelBench/KernelGenBench. Do not merge scores of the same DSL on different backends directly.
4. **To see "how experience is produced from measurement"**: CANNBot-CAKE's CAKE Book + the AscendOptimizer paper. AscendOptimizer currently has only the paper. It cannot be claimed that runnable code exists.
5. **To see "a new ISA/assembly rather than AscendC"**: KernelCraft + the PLENA toolchain. The complete KernelCraft agent repository is currently empty.

## 5. Data, weights, and run boundaries

- Model and data entries for AscendKernelGen: [KernelGen-LM-8B](https://huggingface.co/AscendKernelGen/KernelGen-LM-8B), [KernelGen-LM-32B](https://huggingface.co/AscendKernelGen/KernelGen-LM-32B), [Ascend-CoT-v3-json](https://huggingface.co/datasets/AscendKernelGen/Ascend-CoT-v3-json). This round did not download model weights or large datasets.
- CANNBot/CAKE, AscendOpGenAgent, AKG, and others all need the corresponding CANN/Ascend environment. The local macOS directories are source references only. **No real-device verification was done.**
- Running any NPU/GPU experiment, installing a driver, or pulling a large model needs a separate explicit authorization.

## 6. Representative DSLs that "were originally for people, and were later used by agents" (recorded only; not downloaded this round)

This class is not large enough that everything has to be collected. The representatives that form a closed loop of "DSL + agent generation + compile/numeric/performance feedback" are mainly the ones below. They differ from AscendCraft/CANNBot-DSL: **the DSL itself was aimed at human developers first. The agent workflow was added later.**

### 6.1 DSLs and projects

| DSL / programming surface | Hardware | Which agents or papers already use it | Status this round (not downloaded does not mean it does not exist) |
| --- | --- | --- | --- |
| **AscendC** | Huawei Ascend | CANNBot-CAKE, AscendKernelGen, AgenticCANN, AscendOpGenAgent, and others | Papers and some agents have been downloaded. `asc-devkit` was not cloned. Only the [official materials](https://www.hiascend.com/cann/ascend-c) and the [open-component entry](https://gitcode.com/cann/asc-devkit) are kept |
| **Triton-Ascend** | Huawei Ascend | AKG, AscendOpGenAgent, MultiKernelBench, CANNBot `triton-op-generator` | [`triton-lang/triton-ascend`](https://github.com/triton-lang/triton-ascend) and [`Ascend/triton-ascend-kernels`](https://gitcode.com/Ascend/triton-ascend-kernels) were not cloned. Some projects that use them are already local |
| **TileLang-Ascend** | Huawei Ascend | CANNBot's TileLang orchestration, `tilelang2ascendc-ops-generator`, and CAKE's multi-DSL route | [`tile-ai/tilelang-ascend`](https://github.com/tile-ai/tilelang-ascend) was not cloned. The related CANNBot plugins were downloaded with the repository |
| **PyPTO** | Huawei Ascend | CANNBot `pypto-op-orchestrator` / `pypto-pro-op-orchestrator`, PyPTO-Gym, `pypto-skills` | [`hw-native-sys/pypto`](https://github.com/hw-native-sys/pypto), [`pypto-lib`](https://github.com/hw-native-sys/pypto-lib), [`pypto-skills`](https://github.com/hw-native-sys/pypto-skills), and [`cann/pypto-gym`](https://gitcode.com/cann/pypto-gym) were all not cloned. The CANNBot orchestration is local |
| **EasyAsc** | Huawei Ascend | `ops-easyasc-dsl`: Python DSL → instruction IR → simulator/AscendC, aimed at agent skills | **Not completely undownloaded**: the plugin was obtained with `cannbot-skills/plugins-community/ops-easyasc-dsl`. runtime/docs/examples under `agent/assets/` have not been expanded with `init.sh`, and no separate repository was cloned |
| **NKI (Neuron Kernel Interface)** | AWS Trainium / Inferentia | NKI-Agent, ATX Custom NKI Agent, AWS Neuron Agentic Development | [`aws-neuron/neuron-agentic-development`](https://github.com/aws-neuron/neuron-agentic-development) and [`aws-samples/sample-ATX-custom-NKI-Agent`](https://github.com/aws-samples/sample-ATX-custom-NKI-Agent) were not cloned. The NKI-Agent paper was not downloaded |
| **AMD AIE C++ API / IRON / MLIR-AIE** | AMD NPU (Ryzen AI) | NPUEval: an LLM generates AIE C++ kernels, then uses the open-source compiler and real-device feedback | [`AMDResearch/NPUEval`](https://github.com/AMDResearch/NPUEval) and [`Xilinx/mlir-aie`](https://github.com/Xilinx/mlir-aie) were not cloned. The NPUEval paper was not downloaded. This is domain-specific C++/intrinsics, not a Python DSL |
| **Pallas** | Google TPU (strictly speaking not an NPU, but the problem is isomorphic) | JAXBench, MaxKernel, and Autocomp generate Pallas kernels | [`AI-Hypercomputer/accelerator-agents`](https://github.com/AI-Hypercomputer/accelerator-agents) was not cloned. The JAXBench and MaxKernel papers were not downloaded |

### 6.2 Representative papers that were only registered, not downloaded

| Paper | Why it is worth keeping as a representative | Status |
| --- | --- | --- |
| [NKI-Agent (arXiv:2607.04395)](https://arxiv.org/abs/2607.04395) | NKI generation for AWS Trainium/Inferentia; an SFT + compile-verify-fix tool loop, corresponding directly to "a low-corpus NPU DSL" | **PDF not downloaded; the arXiv HTML was read**. Numbers in Table 1/3 are cited in the study notes and marked `[arXiv HTML]` |
| [NPUEval (arXiv:2507.14403)](https://arxiv.org/abs/2507.14403) | AMD NPU, 102 operators, real-device functional and vectorization-efficiency evaluation. Shows that compiler feedback and RAG are still not enough to solve every problem | **PDF not downloaded; the arXiv HTML was read** (abstract, §4, Appendix A/D) |
| [JAXBench (arXiv:2607.20466)](https://arxiv.org/abs/2607.20466) | A 50-task benchmark for TPU/Pallas. Used to compare document injection, an iterative agent, and Autocomp | **PDF not downloaded; the arXiv HTML was read** (§3.2, §3.3, §4) |
| [MaxKernel (arXiv:2609.04523)](https://arxiv.org/abs/2609.04523) | Multi-agent generation and search for TPU/Pallas, with HITL, Autonomous, and Graph Search paths | Not downloaded |
| [CANN Bench (arXiv:2607.20518)](https://arxiv.org/abs/2607.20518) | CANN's official agent-generated kernel benchmark; 53 L1–L4 operators. The specification plan covers Triton, PyPTO, TileLang, and other DSLs | Not downloaded. [`cann-bench`](https://gitcode.com/cann/cann-bench) was also not cloned |
| [EvoKernel (arXiv:2603.10846)](https://arxiv.org/abs/2603.10846) | Value-driven memory for cold start and continued optimization of NPU kernels. Directly related to experience retrieval and the lifecycle | Not downloaded. The [project page](https://evokernel.zhuo.li) and the [dataset](https://huggingface.co/datasets/noahli/EvoKernel) are links only |

### 6.3 A judgment on "whether Ascend is the hottest"

From the density of public material in this round, **Huawei Ascend is indeed the most concentrated branch of LLM-for-NPU-kernel**: AscendC, Triton-Ascend, TileLang-Ascend, PyPTO, EasyAsc, and the CANNBot series all have public material. AWS Trainium's NKI, AMD NPU's AIE/NPUEval, and Google TPU's Pallas each have representative work, but the quantity and the degree of integration are currently more scattered.

This is only a judgment of "visibility of public papers and open-source projects." **It is not market share, hardware sales, or a performance ranking.** For our engineering, what is more worth comparing first is the abstraction level of Triton-Ascend / TileLang / PyPTO, whether an agent can obtain deterministic verification, and whether the DSL's hardware promises can be checked statically, rather than simply chasing the label "NPU is popular."

## 7. Further study: why a DSL is chosen, and how to design it for an LLM

A separate study note has been written: [LLM and NPU DSL: why they are chosen, and how to design them for an LLM](LLM与NPU-DSL：为什么被选中、如何为LLM设计.md).

The note focuses on the engineering reasons a human DSL is chosen by an agent, and on how an LLM/agent-facing DSL lowers generation difficulty through a canonical representation, explicit hardware promises, layered lowering, local diagnosis, a simulator, and independent verification.

The note has two other places that connect directly to this document. One splits "dealing with a low corpus" into four levers (change the representation / give context / train a model / mine experience) and pairs each with evidence that can be checked, used to decide which one to invest in first. The other unifies source labels: `[本地 PDF]` and `[arXiv HTML]` are written separately, and every cited number is recorded together with the baseline, the model, and the problem set — because in this batch of work the effect of the measurement convention is generally larger than the effect of the method.
