# 公众号解读与 NPU 补充资料：论文下载索引

本目录是 `docs/一个公众号的论文解读/` 的论文下载区，并含 5 篇 NPU/昇腾补充资料；不替代 `docs/可信harness/papers/导读.md` 的可信 harness 书目。arXiv 元数据通过 API 核验；56 篇均可读取，53 篇新下载，3 篇复用已有文件。价值排序见[论文价值评估](论文价值评估.md)，NPU 专题见[NPU/昇腾资料](NPU与昇腾资料.md)。

## 这篇读什么，这些缩写是什么

这是文件索引，不是价值排行榜。按 arXiv 编号或来源 PDF 查文件；后续对照论文单列，避免改变原先 56 篇的统计口径。

| 缩写或术语 | 一句话意思 |
| --- | --- |
| arXiv | 预印本平台；编号用于唯一定位论文，不代表同行评审或结果复现 |
| PDF 01–11 | 公众号来源文章的编号，用来追溯下载来源，不是论文质量排名 |
| NPU / Ascend | 神经网络处理器 / 华为昇腾平台；这里收录的是外部论文，ShapeForge 清微 NPU 仍只有离线模拟 |
| DSL | 领域特定语言，用较专门的语法描述 kernel 或调度 |
| 相关对照 | 为后续调研补入的直接对照材料，不属于原先 11 份 PDF 的 56 篇计数 |
| SHA-256 | 文件内容指纹，用于确认读到的是同一份 PDF；不是质量或可信度的评分 |

> 快照说明：56 篇、53 篇新下载、3 篇复用及“25 个研究工程”是索引建立时的记录；后续对照条目单独累加。当前文件是否存在以工作区为准，历史计数不回填成新总数。

```mermaid
flowchart TB
  A["11 份公众号 PDF"] --> B["定位并核验 arXiv 标识"]
  B --> C["下载或复用论文文件"]
  C --> D["原先 56 篇索引<br/>含 5 篇 NPU 补充"]
  E["后续 K-Search、EAT、ForgeKernel 等对照"] --> F["相关对照区<br/>不计入原 56 篇"]
  D --> G["按主题进入调研笔记"]
  F --> G
  G --> H["保留来源、版本与未复现边界"]
```

## 论文清单

| arXiv | 论文 | 本地 PDF | 来源 PDF | 状态 |
| --- | --- | --- | --- | --- |
| [2305.16291](https://arxiv.org/abs/2305.16291) | Voyager: An Open-Ended Embodied Agent with Large Language Models | [PDF](<2305.16291_voyager-an-open-ended-embodied-agent-with-large-language.pdf>) | PDF 10 | 新下载 |
| [2311.00176](https://arxiv.org/abs/2311.00176) | ChipNeMo: Domain-Adapted LLMs for Chip Design | [PDF](<2311.00176_chipnemo-domain-adapted-llms-for-chip-design.pdf>) | PDF 02 | 新下载 |
| [2404.18249](https://arxiv.org/abs/2404.18249) | Tenspiler: A Verified Lifting-Based Compiler for Tensor Operations (Extended Version) | [PDF](<2404.18249_tenspiler-a-verified-lifting-based-compiler-for-tensor-operations.pdf>) | PDF 02 | 新下载 |
| [2502.10517](https://arxiv.org/abs/2502.10517) | KernelBench: Can LLMs Write Efficient GPU Kernels? | [PDF](<2502.10517_kernelbench-can-llms-write-efficient-gpu-kernels.pdf>) | PDF 02、PDF 04、PDF 08、PDF 10 | 新下载 |
| [2502.14752](https://arxiv.org/abs/2502.14752) | TritonBench: Benchmarking Large Language Model Capabilities for Generating Triton Operators | [PDF](<2502.14752_tritonbench-benchmarking-large-language-model-capabilities-for-generatin.pdf>) | PDF 02、PDF 08 | 新下载 |
| [2505.09388](https://arxiv.org/abs/2505.09388) | Qwen3 Technical Report | [PDF](<2505.09388_qwen3-technical-report.pdf>) | PDF 10 | 新下载 |
| [2505.22954](https://arxiv.org/abs/2505.22954) | Darwin Godel Machine: Open-Ended Evolution of Self-Improving Agents | [PDF](<../可信harness/papers/2505.22954_darwin-godel-machine.pdf>) | PDF 01 | 复用已有 |
| [2506.09092](https://arxiv.org/abs/2506.09092) | CUDA-LLM: LLMs Can Write Efficient CUDA Kernels | [PDF](<2506.09092_cuda-llm-llms-can-write-efficient-cuda-kernels.pdf>) | PDF 10 | 新下载 |
| [2506.20807](https://arxiv.org/abs/2506.20807) | GPU Kernel Scientist: An LLM-Driven Framework for Iterative Kernel Optimization | [PDF](<2506.20807_gpu-kernel-scientist-an-llm-driven-framework-for-iterative.pdf>) | PDF 10 | 新下载 |
| [2507.05687](https://arxiv.org/abs/2507.05687) | AutoTriton: Automatic Triton Programming with Reinforcement Learning in LLMs | [PDF](<2507.05687_autotriton-automatic-triton-programming-with-reinforcement-learning-in-l.pdf>) | PDF 02、PDF 10 | 新下载 |
| [2507.17773](https://arxiv.org/abs/2507.17773) | MultiKernelBench: A Multi-Platform Benchmark for Kernel Generation | [PDF](<2507.17773_multikernelbench-a-multi-platform-benchmark-for-kernel-generation.pdf>) | PDF 04 | 新下载 |
| [2507.23194](https://arxiv.org/abs/2507.23194) | Geak: Introducing Triton Kernel AI Agent & Evaluation Benchmarks | [PDF](<2507.23194_geak-introducing-triton-kernel-ai-agent-evaluation-benchmarks.pdf>) | PDF 02 | 新下载 |
| [2509.07506](https://arxiv.org/abs/2509.07506) | Astra: A Multi-Agent System for GPU Kernel Performance Optimization | [PDF](<2509.07506_astra-a-multi-agent-system-for-gpu-kernel-performance.pdf>) | PDF 07 | 新下载 |
| [2510.26692](https://arxiv.org/abs/2510.26692) | Kimi Linear: An Expressive, Efficient Attention Architecture | [PDF](<2510.26692_kimi-linear-an-expressive-efficient-attention-architecture.pdf>) | PDF 11 | 新下载 |
| [2511.01884](https://arxiv.org/abs/2511.01884) | CudaForge: An Agent Framework with Hardware Feedback for CUDA Kernel Optimization | [PDF](<2511.01884_cudaforge-an-agent-framework-with-hardware-feedback-for-cuda.pdf>) | PDF 07 | 新下载 |
| [2511.18868](https://arxiv.org/abs/2511.18868) | KernelBand: Steering LLM-based Kernel Optimization via Hardware-Aware Multi-Armed Bandits | [PDF](<2511.18868_kernelband-steering-llm-based-kernel-optimization-via-hardware-aware.pdf>) | PDF 02 | 新下载 |
| [2511.20100](https://arxiv.org/abs/2511.20100) | QiMeng-Kernel: Macro-Thinking Micro-Coding Paradigm for LLM-Based High-Performance GPU Kernel Generation | [PDF](<2511.20100_qimeng-kernel-macro-thinking-micro-coding-paradigm-for-llm.pdf>) | PDF 02 | 新下载 |
| [2512.22147](https://arxiv.org/abs/2512.22147) | GPU Kernel Optimization Beyond Full Builds: An LLM Framework with Minimal Executable Programs | [PDF](<2512.22147_gpu-kernel-optimization-beyond-full-builds-an-llm-framework.pdf>) | PDF 02 | 新下载 |
| [2512.23424](https://arxiv.org/abs/2512.23424) | AKG kernel Agent: A Multi-Agent Framework for Cross-Platform Kernel Synthesis | [PDF](<2512.23424_akg-kernel-agent-a-multi-agent-framework-for-cross.pdf>) | NPU补充 | 新下载 |
| [2512.24880](https://arxiv.org/abs/2512.24880) | mHC: Manifold-Constrained Hyper-Connections | [PDF](<2512.24880_mhc-manifold-constrained-hyper-connections.pdf>) | PDF 04 | 新下载 |
| [2601.07160](https://arxiv.org/abs/2601.07160) | AscendKernelGen: A Systematic Study of LLM-Based Kernel Generation for Neural Processing Units | [PDF](<2601.07160_ascendkernelgen-a-systematic-study-of-llm-based-kernel-generation.pdf>) | NPU补充 | 新下载 |
| [2601.22760](https://arxiv.org/abs/2601.22760) | AscendCraft: Automatic Ascend NPU Kernel Generation via DSL-Guided Transcompilation | [PDF](<2601.22760_ascendcraft-automatic-ascend-npu-kernel-generation-via-dsl-guided.pdf>) | PDF 04 | 新下载 |
| [2602.05885](https://arxiv.org/abs/2602.05885) | Dr. Kernel: Reinforcement Learning Done Right for Triton Kernel Generations | [PDF](<../可信harness/papers/2602.05885_dr-kernel.pdf>) | PDF 10 | 新下载 |
| [2602.08234](https://arxiv.org/abs/2602.08234) | SkillRL: Evolving Agents via Recursive Skill-Augmented Reinforcement Learning | [PDF](<2602.08234_skillrl-evolving-agents-via-recursive-skill-augmented-reinforcement-lear.pdf>) | PDF 10 | 新下载 |
| [2602.24286](https://arxiv.org/abs/2602.24286) | CUDA Agent: Large-Scale Agentic RL for High-Performance CUDA Kernel Generation | [PDF](<../可信harness/papers/2602.24286_cuda-agent.pdf>) | PDF 06、PDF 10 | 新下载 |
| [2603.02637](https://arxiv.org/abs/2603.02637) | StitchCUDA: An Automated Multi-Agents End-to-End GPU Programing Framework with Rubric-based Agentic Reinforcement Learning | [PDF](<2603.02637_stitchcuda-an-automated-multi-agents-end-to-end-gpu.pdf>) | PDF 02 | 新下载 |
| [2603.08721](https://arxiv.org/abs/2603.08721) | KernelCraft: Benchmarking for Agentic Close-to-Metal Kernel Generation on Emerging Hardware | [PDF](<2603.08721_kernelcraft-benchmarking-for-agentic-close-to-metal-kernel-generation.pdf>) | PDF 02、PDF 08 | 新下载 |
| [2603.21465](https://arxiv.org/abs/2603.21465) | DRTriton: Large-Scale Synthetic Data Driven Reinforcement Learning for Triton Kernel Generation | [PDF](<../可信harness/papers/2603.21465_drtriton.pdf>) | PDF 10 | 新下载 |
| [2603.23566](https://arxiv.org/abs/2603.23566) | AscendOptimizer: Episodic Agent for Ascend NPU Operator Optimization | [PDF](<../可信harness/papers/2603.23566_ascendoptimizer.pdf>) | NPU补充 | 新下载 |
| [2603.28052](https://arxiv.org/abs/2603.28052) | Meta-Harness: End-to-End Optimization of Model Harnesses | [PDF](<2603.28052_meta-harness-end-to-end-optimization-of-model-harnesses.pdf>) | PDF 09 | 新下载 |
| [2604.02268](https://arxiv.org/abs/2604.02268) | SKILL0: In-Context Agentic Reinforcement Learning for Skill Internalization | [PDF](<../可信harness/papers/2604.02268_skill0.pdf>) | PDF 10 | 新下载 |
| [2604.25850](https://arxiv.org/abs/2604.25850) | Agentic Harness Engineering: Observability-Driven Automatic Evolution of Coding-Agent Harnesses | [PDF](<../可信harness/papers/2604.25850_agentic-harness-engineering.pdf>) | PDF 09 | 复用已有 |
| [2605.04956](https://arxiv.org/abs/2605.04956) | KernelBenchX: A Comprehensive Benchmark for Evaluating LLM-Generated GPU Kernels | [PDF](<../可信harness/papers/2605.04956_kernelbenchx.pdf>) | PDF 02 | 新下载 |
| [2605.05023](https://arxiv.org/abs/2605.05023) | CuBridge: An LLM-Based Framework for Understanding and Reconstructing High-Performance Attention Kernels | [PDF](<2605.05023_cubridge-an-llm-based-framework-for-understanding-and-reconstructing.pdf>) | PDF 02 | 新下载 |
| [2605.26118](https://arxiv.org/abs/2605.26118) | Xe-Forge: Multi-Stage LLM-Powered Kernel Optimization for Intel GPU | [PDF](<../可信harness/papers/2605.26118_xe-forge.pdf>) | PDF 02 | 新下载 |
| [2605.26329](https://arxiv.org/abs/2605.26329) | JobBench: Aligning Agent Work With Human Will | [PDF](<2605.26329_jobbench-aligning-agent-work-with-human-will.pdf>) | PDF 01 | 新下载 |
| [2606.04847](https://arxiv.org/abs/2606.04847) | MusaCoder: Native GPU Kernel Generation with Full-Stack Training on Moore Threads GPU | [PDF](<2606.04847_musacoder-native-gpu-kernel-generation-with-full-stack-training.pdf>) | PDF 02 | 新下载 |
| [2606.07665](https://arxiv.org/abs/2606.07665) | AgentCompile: An LLM-Guided Compiler for Direct CUDA Inference | [PDF](<2606.07665_agentcompile-an-llm-guided-compiler-for-direct-cuda-inference.pdf>) | PDF 03 | 新下载 |
| [2606.16497](https://arxiv.org/abs/2606.16497) | daVinci-kernel: Co-Evolving Skill Selection, Summarization, and Utilization via RL for GPU Kernel Optimization | [PDF](<2606.16497_davinci-kernel-co-evolving-skill-selection-summarization-and-utilization.pdf>) | PDF 10 | 新下载 |
| [2606.20128](https://arxiv.org/abs/2606.20128) | The Correctness Illusion in LLM-Generated GPU Kernels | [PDF](<../可信harness/papers/2606.20128_correctness-illusion.pdf>) | PDF 02 | 新下载 |
| [2606.26383](https://arxiv.org/abs/2606.26383) | SOLAR: AI-Powered Speed-of-Light Performance Analysis | [PDF](<2606.26383_solar-ai-powered-speed-of-light-performance-analysis.pdf>) | PDF 02 | 新下载 |
| [2606.26453](https://arxiv.org/abs/2606.26453) | Optimizing CUDA like a Human: Micro-Profiling Tools as Expert Surrogates for LLM-Based GPU Kernel Optimization | [PDF](<2606.26453_optimizing-cuda-like-a-human-micro-profiling-tools-as.pdf>) | PDF 02 | 新下载 |
| [2606.26758](https://arxiv.org/abs/2606.26758) | EGG: An Expert-Guided Agent Framework for Kernel Generation | [PDF](<2606.26758_egg-an-expert-guided-agent-framework-for-kernel-generation.pdf>) | PDF 02 | 新下载 |
| [2607.04454](https://arxiv.org/abs/2607.04454) | Correct but Slow: An Empirical Study of the GPU Kernel Evaluation Gap in Modern Domain-Specific Languages | [PDF](<2607.04454_correct-but-slow-an-empirical-study-of-the-gpu.pdf>) | PDF 02 | 新下载 |
| [2607.16241](https://arxiv.org/abs/2607.16241) | KernelBench-Verified: Do LLM-Generated Kernels Actually Beat PyTorch? | [PDF](<../可信harness/papers/2607.16241_kernelbench-verified.pdf>) | PDF 02 | 新下载 |
| [2607.20501](https://arxiv.org/abs/2607.20501) | MKEvolve: A Modular Multi-Agent Framework for Kernel Code Generation | [PDF](<../可信harness/papers/2607.20501_mkevolve.pdf>) | PDF 02 | 新下载 |
| [2607.23089](https://arxiv.org/abs/2607.23089) | Compiler-Grounded Hierarchical Diagnosis for LLM-Based Triton Kernel Optimization | [PDF](<../可信harness/papers/2607.23089_compiler-grounded-hierarchical-diagnosis.pdf>) | PDF 02 | 新下载 |
| [2607.24762](https://arxiv.org/abs/2607.24762) | Kernel Forge: An Agent Harness for LLM-based Generation and Optimization of CUDA Kernels | [PDF](<2607.24762_kernel-forge-an-agent-harness-for-llm-based-generation.pdf>) | PDF 02、PDF 07 | 新下载 |
| [2607.26661](https://arxiv.org/abs/2607.26661) | AgenticCANN: Automated Ascend C Operator Generation via Knowledge-Augmented Agentic Evolution | [PDF](<2607.26661_agenticcann-automated-ascend-c-operator-generation-via-knowledge-augment.pdf>) | NPU补充 | 新下载 |
| [2608.12629](https://arxiv.org/abs/2608.12629) | CAKE: Compiler-Agent Co-Design for Frontier Kernel Evolution | [PDF](<../可信harness/papers/2608.12629_cake-compiler-agent-codesign.pdf>) | PDF 05 | 新下载 |
| [2609.14857](https://arxiv.org/abs/2609.14857) | ModularRSI: Modular and Generalizable Recursive Harness Self-Improvement | [PDF](<../可信harness/papers/2609.14857_modularrsi.pdf>) | PDF 09 | 新下载 |
| [2609.20519](https://arxiv.org/abs/2609.20519) | SoL-Pi: Recursively Scaling Auto-Research Loops for Efficient Agent Harness | [PDF](<../可信harness/papers/2609.20519_sol-pi.pdf>) | PDF 11 | 新下载 |
| [2610.08900](https://arxiv.org/abs/2610.08900) | Humanize: Judgement Engineering for Agentic Coding | [PDF](<../可信harness/papers/2610.08900_humanize-judgement-engineering.pdf>) | PDF 11 | 新下载 |
| [2610.13632](https://arxiv.org/abs/2610.13632) | Humanize Olympiad Agents: A Multi-Session Workflow for Olympiad Problem Solving with Solve, Review, Wiki, Verify | [PDF](<2610.13632_humanize-olympiad-agents-a-multi-session-workflow-for-olympiad.pdf>) | PDF 11 | 新下载 |
| [2610.14224](https://arxiv.org/abs/2610.14224) | Harness^2: Recursive Agent Harnessing for an Open World | [PDF](<../可信harness/papers/2610.14224_harness-squared-recursive.pdf>) | PDF 01 | 复用已有 |
| [2610.31034](https://arxiv.org/abs/2610.31034) | CANNBot-CAKE: Collaborative Agentic Kernel Evolution for Ascend NPU | [PDF](<../可信harness/papers/2610.31034_cannbot-cake.pdf>) | NPU补充 | 新下载 |

## 相关对照论文（不计入上表 56 篇）

这些不是 11 份公众号 PDF 的条目，而是后续调研的直接对照公开材料。单列于此，避免把它们混入原先的 56 篇计数。

| arXiv | 论文 | 本地 PDF | 说明 |
| --- | --- | --- | --- |
| [2602.19128](https://arxiv.org/abs/2602.19128) | K-Search: LLM Kernel Generation via Co-Evolving Intrinsic World Model | [PDF](<2602.19128_k-search-llm-kernel-generation-via-co-evolving-intrinsic-world-model.pdf>) | ForgeKernel 文章的直接对照系统之一；有公开论文和代码，但不是 ForgeKernel 官方实现 |
| [2610.36848](https://arxiv.org/abs/2610.36848) | Evolving Agent Teams | [PDF](<2610.36848_evolving-agent-teams.pdf>) | 2026-10-30 新下载；EAT 论文与工程均已核对，见[调研](../可信harness/Evolving-Agent-Teams-调研.md) |

ForgeKernel 自己的论文已由用户手动放入[可信 harness 书目](../可信harness/papers/59558_ForgeKernel_Self_Evolvin.pdf)（18 页，ICLR 2027 双盲投稿，匿名作者）；OpenReview 网页 `EtV3f5BPD4` 仍被访问挑战拦截，但本地 PDF 可读。论文没有给出 ForgeKernel 自己的代码/artifact 链接，也没有找到官方实现；其可复现性声明明确说 Ascend 分数只能在 CANN-Bench 托管服务复现。详见[ForgeKernel 调研](../可信harness/ForgeKernel-调研.md)。

## 未唯一定位或未纳入本轮 arXiv 下载的条目

以下来源在公众号中只出现名称、作者姓氏或非 arXiv 出版信息；本轮不猜 arXiv 编号，也不把 DOI 后缀误当 arXiv：

- PDF 01：ReasoningBank、Self-Rewarding Language Models、STOP（AHE/Meta-Harness 已由其他 PDF 定位并下载）。
- PDF 02：KernelGPT；TritonForge 只有仓库，未声称有对应论文。
- PDF 03：FlashAttention/FlashAttention-2、DINOv3；PyTorch/vLLM/Triton/Transformers 是工程而非论文条目。
- PDF 04：Ascend HPCA 2021（DOI `10.1109/HPCA51647.2021.00071`，不是 arXiv `2021.00071`）；Kevin、Astra、KernelEvolve、QiMeng-Kernel 在该篇中仅列名，其中可唯一定位者已由其他 PDF 补齐。
- PDF 05：FlashAttention-4、DeepGEMM、Sparse VideoGen2 仅名称提及。
- PDF 06：STARK、ReGraphT、EvoEngineer、Kevin、CUDA-L1、ConCuR、PPO、GAE，以及只给姓氏的 Yu et al./Lange et al.。
- PDF 07/08：ComputeEval、CUDABench、TritonGym、BackendBench、FlashInfer-Bench、NPUEval 等仅名称或表格行提及。
- PDF 10：ExpeL、SAGE、BM25 只有 venue/年份；未补写未经核验的 arXiv 编号。
- PDF 11：Loom 博士论文只有 eScholarship 标识，不是 arXiv；已保留官方链接，未混入 arXiv 下载计数。

## 工程与数据边界

- 本地保留 25 个研究工程：kernel/DSL/汇编与 NPU 项目，以及 ModularRSI、AHE 两个可信 harness 参考工程；目录、用途与价值见[公众号解读汇总](../一个公众号的论文解读/论文解读汇总.md#保留的开源工程)，NPU 专题见[NPU/昇腾资料](NPU与昇腾资料.md)。
- 原 25 个公众号工程之外，新增两个对照工程：`K-Search`（公开论文 [2602.19128](https://arxiv.org/abs/2602.19128)，commit `53c8fab9a5e8fab2c86610d24fbec5067f90e115`）与 `EAT`（公开论文 [2610.36848](https://arxiv.org/abs/2610.36848)，commit `737e1665eeeffd3fce35d319174f88ea4613d7aa`，Apache-2.0）；均在 `/Users/kuafu/CLionProjects/dsl_for_llm/`。它们分别是 K-Search 和 Evolving Agent Teams，不是 ForgeKernel 的官方实现。
- `NVlabs/kda`、`humanfia/humanize` 及 Humanize 前身未重复下载；`MoonshotAI/FlashKDA` 按要求删除。
- HuggingFace 数据集、模型权重、播客与项目主页只保留来源链接，没有自动下载大文件。EAT 的 `eat-gym` 与 `eat-evolution-traces` 只核对 README/API，未下载大文件；`caoshiyi/eat-kernels` 当前 API 返回 Not Found，未下载。
