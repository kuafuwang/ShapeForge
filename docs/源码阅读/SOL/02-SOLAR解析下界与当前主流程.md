# SOLAR 解析下界与当前主流程

> 源码快照：`/Users/kuafu/CLionProjects/SOLAR`，`master`，提交 `1a1bbecac3683541e1ca5081a825ffed2191ced8`。
> 已先用 `git rev-parse HEAD` 核对该提交；阅读时 SOLAR 工作树无改动。
> 本文只读源码和随库文档，没有联网，没有运行翻译、模型、GPU 或付费流程，也没有得到新的数值结果。
> 除特别说明外，引用路径都相对该 SOLAR 根目录，行号只属于上述提交。

## 0. 先看清整体分工

SOLAR 做的是“参考程序语义 → 工作量与访存模型 → 静态 roofline 时间（按硬件算力上限和内存带宽上限算出的理想耗时下限）”。
它不在 Perf 阶段执行候选 kernel，也不从候选实测反推下界。
当前 agentic 主线上最容易混淆的事实有六条：

1. adapter 只把参考程序整理成可执行合同，**不是 DSL，也不是优化后的 kernel**。
2. 数值验证可以在 capped shape（缩小并截断维度的形状）上做；SOL 必须另行在 original shape 上 trace，两者回答不同问题。
3. `*_einsum_lib.yaml` 是 DSL trace 伴随元数据文件（einsum 即爱因斯坦求和表达），`*_einsum_graph.yaml` 才是后续 analyzer 的图输入。
4. `fused/unfused/fused_prefetched` 是访存情景，不是对某个候选实现是否融合、是否预取的检测。
5. 当前代码没有名为 `t_sol` 的统一评分字段；外部调用方必须声明采用哪个 `runtime_ms`、arch、precision 和 SOL mode。
6. 公开 master 有单条 DSL 的 verify/SOL 工具，没有候选时间 join、批量 collect、评分或 KDA 端到端自动优化循环。

## 1. 主流程图

```mermaid
flowchart TD
    D["definition.json<br/>可选 workload.jsonl"] --> GA["gen_solexecbench_adapter.py<br/>生成 capped PyTorch adapter"]
    GA --> REF["可执行 reference<br/>Model + get_inputs"]
    H["人工或 coding agent<br/>纯 skill 路径"] --> DSL["已保存 einsum_lib DSL<br/>run_model(inputs)"]
    API["可选 TranslationAgent<br/>显式 API 路径"] --> DSL
    REF --> V["verify_saved_ir.py<br/>或 translate verify"]
    DSL --> V
    V -->|"选定输入上的数值结论"| RC["可选 numerical receipt"]
    DSL --> T["trace_saved_ir.py<br/>original-shape, shape-only trace"]
    D --> T
    RC -. "仅 facade 的 sol --strict 在 trace 前验 receipt" .-> T
    T --> META["dsl_full/<br/>*_einsum_lib.py + *_einsum_lib.yaml"]
    META --> EC["cli_einsum.translate_with_einsum"]
    EC --> EG["einsum_full/<br/>*_einsum_graph.yaml"]
    EG --> AN["EinsumGraphAnalyzer.analyze_graph"]
    AN --> AY["analysis_full/analysis.yaml<br/>MAC/other_ops/elements/bytes"]
    AY --> PM["EinsumGraphPerfModel.predict"]
    HW["arch YAML + precision<br/>dtype/bytes 约定 + sol-mode"] --> PM
    PM --> PERF["perf_full/perf_ARCH.yaml<br/>runtime_ms + bottleneck"]
    PERF -. "当前 master 不实现此汇合" .-> JOIN["外部按 problem/workload 身份<br/>join t_k、t_b 或做其他比较"]
    M["机械路线：process_model → toeinsum_model"] -. "支持的 PyTorch 图" .-> EG
```

图中没有从 `PERF` 回到 translator 或 KDA 的自动边。
`solar-translate sol` 能把 `T → META → EG → AY → PERF` 串起来，但不会替用户写 DSL，也不会默认要求先做数值验证（`solar/translate/__init__.py:322-414`）。

## 2. adapter 生成：先分清两种合同

### 2.1 自动生成器实际做什么

`scripts/gen_solexecbench_adapter.py` 接收用户给出的 problem 目录，读取 `definition.json`，再按 `--workload-idx` 选择可选 `workload.jsonl` 的一行；它不随仓库提供 benchmark 数据或 runner（`scripts/gen_solexecbench_adapter.py:4-18`，`scripts/README.md:13-20`）。

`_resolve_axes()` 的规则直接决定验证规模（`scripts/gen_solexecbench_adapter.py:69-102`）：

| 轴类型 | 生成 adapter 时采用的值 |
| --- | --- |
| `const` | 原值；若给 `--const-override AXIS=VALUE`，则用缩小后的值 |
| `var` | 优先取 workload 值，但用 `min(value, 64)` 截断；没有 workload 值时查默认表，再缺省为 4 |
| `expr` | 在前两类轴解析后求表达式 |

因此，自动 adapter 默认就是**面向 capped verification 的产物**，不能拿它的 shape 直接当原 workload 的 SOL shape。
生成器把全 const 维度的 tensor 归为 weight，把带 var 维度的 tensor 归为 activation；weight 写入 `nn.Parameter`，bool weight 用 buffer，标量写成普通属性。
生成的 `Model.forward()` 最终调用 definition 中嵌入的 reference `run()`（`scripts/gen_solexecbench_adapter.py:255-348`）。

输出文件包含 `Model`、`get_model()` 和返回 activation 列表的 `get_inputs()`；写文件发生在 `generate_adapter()` 末尾（`scripts/gen_solexecbench_adapter.py:405-430`）。
它没有生成 `*_einsum_lib.py`，也没有调用数值验证器。

还有一个容易忽略的事实：只要存在 activation 且没有 custom entrypoint，生成器会尝试 `_llm_generate_get_inputs()`，其中构造 `TranslationAgent` 并调用 `_complete()`；失败后才回退到机械随机输入生成（`scripts/gen_solexecbench_adapter.py:115-207,350-414`）。
所以“运行 adapter 生成器”不天然等于“纯离线、无模型调用”。`HAS_CUSTOM_INPUTS` 也只是生成路径标记，不是数值通过证明（`scripts/gen_solexecbench_adapter.py:429-430,463-468`）。

### 2.2 自动 PyTorch adapter 不等于手工 CUDA-contract adapter

| 合同 | 必需形态 | 对应消费方 |
| --- | --- | --- |
| 自动生成的 PyTorch adapter | 生成文件写有 `Model` 和 `get_model()`；当前 PyTorch frontend 实际只要求 `Model` **或** `ReferenceModel` 类以及 `get_inputs()`，`get_init_inputs()` 可选；`get_model()` 并未被调用（`solar/einsum_lib/pipeline.py:564-581`） | PyTorch frontend 直接实例化 `Model`/`ReferenceModel` 并调用 `get_inputs()` |
| 手工 `cuda` adapter | `get_source()`、返回 dict 的 `get_inputs()`、`kernel_fn(inputs)` | `prepare_cuda()` 逐项检查并执行（`solar/einsum_lib/cuda_frontend.py:148-235`） |

因此，对自动生成的 adapter 做 DSL 验证时，应明确走 `--source-type pytorch`；不能因为 reference 来自某个 kernel benchmark，就套用 `--source-type cuda`。
`verify_saved_ir.py` 本身的 `--source-type` 缺省值甚至是 `jax`，`solar-translate verify` 则缺省为 `cuda`，所以命令中显式写类型最稳妥（`scripts/verify_saved_ir.py:79-85`，`solar/cli/translate.py:42-48`）。

`source-type cuda` 也不证明跑了 GPU：它选择的是 adapter 合同。随库 RMSNorm 例子的 `kernel_fn()` 就用 CPU PyTorch 执行 reference（`skills/verified-translation/example/adapter.py:24-42`）。
真正的证据类别取决于 `kernel_fn` 或 PyTorch reference 实际怎么执行，而不是参数名字。

### 2.3 original-shape fallback 还有一个类型不匹配问题

`trace_saved_ir.py --fallback-adapter` 会把 `get_inputs()` 的结果按 key 查询、按 key 索引；density 模式还直接调用 `.items()`（`scripts/trace_saved_ir.py:186-200,218-229`）。
这适合返回 `{name: array}` 的手工 adapter，不应默认把“返回 activation list 的自动生成 adapter”当成即插即用的 fallback。
若 DSL 需要 definition 之外的 full-shape 输入，更明确的接口是 `--custom-py`，由用户提供 `full_inputs(axes) -> dict`（`scripts/trace_saved_ir.py:14-23,171-184`）。

## 3. 数值验证到底验证什么

`verify_saved_ir.py` 只是已保存 DSL 的 CLI 包装；核心在 `solar.translate._runner.run_verification()`，脚本和 library facade 共用这条路径（`scripts/verify_saved_ir.py:20-23,144-161`，`solar/translate/_runner.py:547-575`）。

一次非 shape-only 验证的顺序是：

1. 按 `source_type` 选择 frontend，准备 reference 输入和 reference 输出；这里明确 `cap_input_size=False`，不会暗中发起 capping LLM 调用（`solar/translate/_runner.py:575-610`）。
2. 从实际执行的 source/DSL/reference 文本和验证 shape 建立 `ExecutionEvidence`（`solar/translate/_runner.py:586-670`）。
3. 用同批 `all_inputs` 执行保存的 DSL；可设置 timeout、RSS budget 和 Numba/解释器路径（`solar/translate/_runner.py:672-703`）。
4. 非 shape-only 时调用 `compare_outputs()` 比较 DSL 与 reference 输出（`solar/translate/_runner.py:705-735`）。

`compare_outputs()` 的通过条件不是一句模糊的“差不多”：输出 key 集必须相同，每个 shape 必须相同，两边转为 fp64 后逐元素过 `np.allclose`；实际 `rtol/atol` 还会与 frontend 给出的 `min_tol` 分别取最大值（`solar/einsum_lib/verify.py:946-1039`）。
默认 CLI 值为 `rtol=1e-4`、`atol=1e-5`；`--fp32` 改变的是验证时使用的数值精度类型，不是后续 SOL 的 precision（`scripts/verify_saved_ir.py:95-104,144-155`）。

边界必须单独记录：

- `--shape-only` 不做数值比较；legacy 模式仍可能退出 0，`--strict` 才把 shape-only 和空洞通过（vacuous pass，例如全零输出凑巧相等）变成退出 3（`solar/translate/_runner.py:476-525`）。
- reference 全零时，全零的错误 DSL 也可能通过；代码把它标为 vacuous（空洞通过），而不是强证明（`solar/einsum_lib/verify.py:1014-1033`）。
- 通过只覆盖本次准备的输入、shape、dtype、容差和 reference，不证明所有输入正确，也不证明 operation count 正确。
- 数值验证的目的不是性能测量；log 中 reference/IR seconds 是执行耗时信息，不应被当作 roofline 的 `t_sol` 或候选 benchmark latency。

可选 receipt 把数值 verdict 与 source、DSL、definition、reference、依赖、workload 和容差绑定；与此同时，receipt 中 `structural/accounting/hardware` 固定写成 `not_certified`（`solar/translate/receipts.py:315-408`）。
`sol --strict` 会在 trace 前复核当前文件 hash、选中的 workload/axes 和 dtype；默认非 strict 的 `sol` 不执行这层数值准入（`solar/translate/receipts.py:471-557`，`solar/translate/__init__.py:344-373`）。

## 4. original-shape trace：补规模证据，不补数值证明

### 4.1 轴和输入怎样恢复原规模

`resolve_axes()` 与 adapter 生成器故意不同：const 先取 definition 原值，var 取选中 workload 的**未截断值**；`--axis` 对 var 的覆盖会参与 expr 求值，随后 `axes.update(cli_axes)` 再统一应用全部覆盖，**不会重新计算 expr**。例如 const `A=2`、expr `B=A*2`，传 `--axis A=3` 会得到 `A=3,B=4`。缺失 var 仍有缺省值 4（`scripts/trace_saved_ir.py:57-73`）。
所以复核时必须打印并检查最终 axes，尤其不能把缺失轴的 4 当成 benchmark 真值。

普通 definition 输入由 `build_definition_inputs()` 构造；每个 tensor 是标量零的 `np.broadcast_to` 只读广播视图，从而保留完整 shape 而不分配完整存储（`scripts/trace_saved_ir.py:84-97`）。
脚本再从 DSL 源码中提取 `inputs["key"]`/`inputs.get("key")` 需求，缺 key 时才使用 custom 输入或 fallback adapter（`scripts/trace_saved_ir.py:100-104,164-205`）。

这里要按代码而不是头部注释理解 fallback 安全性：头部说 capped-axis 相关 fallback 会被拒绝，但当前 `186-200` 行实际只是打印带 `REVIEW` 的日志后复用数组，没有对应的自动拒绝判断（`scripts/trace_saved_ir.py:14-18,186-200`）。
因此，`cu_seqlens`、page table、mask 等值或 shape 会随 cap 改变的输入，应显式提供并人工复核，不能把该日志当证明。

### 4.2 trace 的实际执行与产物

主 trace 调用为 `execute_translated(..., trace=True, shape_only=True, fast=False)`（`scripts/trace_saved_ir.py:270-274`）。
`execute_translated()` 在这种模式下开启 `trace_only`：跳过 loop body 的真实数值执行，让 tensor constructor、kernel/builtin hook 和返回输出关系进入 tracer（`solar/einsum_lib/verify.py:766-810,898-920`）。
所以它不是 original-shape reference-vs-DSL 数值对比，也不会替 reference 生成全尺寸正确输出。

随后 `build_metadata(get_trace())` 形成 `tensors + graph`，可带 `model_outputs`；tensor 记录 dims/dtype/role/sparsity/origin，call 记录输入、输出和调用点（`solar/einsum_lib/metadata.py:101-170,227-240`）。
脚本把原 DSL `.py` 复制到输出目录，写入同名 `.yaml`，并附 `engine_source`（`scripts/trace_saved_ir.py:414-422`）。

默认路径不做真实值 density 测量。
一旦打开 `--measure-density`，代码会额外执行真实值 DSL，并按“解析密度/override、同 shape 测量、原 shape 重测、拒绝折扣”的阶梯处理；scale-coupled 且无法重测的样本保持 dense（`scripts/trace_saved_ir.py:218-273,298-412`）。
这里的 `sparsity` 实际存的是非零比例 density（`solar/einsum_lib/verify.py:682-695`）；折扣是模型假设，不证明硬件真的跳过零值。

最后，strict receipt 可以如实记录 `capped_validation: true`（`solar/translate/receipts.py:399-408`）。
这正说明“receipt 匹配的 original-shape SOL”仍可能只是 capped 数值验证加原规模结构分析，不能改写成“原 shape 数值已验证”。

## 5. DSL、einsum、analysis、perf 的实际输入输出

| 阶段 | 实际输入 | 核心动作 | 实际输出 |
| --- | --- | --- | --- |
| DSL 编写 | reference、adapter、shape/dtype 合同 | 人工/coding agent 或显式 API translator 写 `run_model` | `*_einsum_lib.py`；API pipeline 也可保存 trace YAML（`solar/einsum_lib/pipeline.py:1352-1366`） |
| 数值验证 | source/adapter + 已保存 DSL.py | 执行 reference 与 DSL，按 key/shape/allclose 比较 | verdict、日志、`VerifyResult`，可选 receipt；不产出 arch runtime |
| original trace | DSL.py + definition + 一条 workload | shape-only 执行 DSL，收集 tensor/call/output metadata | 同目录 DSL.py 与 `*_einsum_lib.yaml` |
| DSL → einsum | 恰好一个 `*_einsum_lib.yaml` + 同名 `.py` | YAML loader + Python AST parser + graph assembler + equation annotator | `<model>_einsum_graph.yaml`（`solar/einsum_dsl/cli_einsum.py:37-82`） |
| analysis | 一个 einsum graph YAML + byte/precision 约定 | 解析 layers/shapes/connections/loop evidence，累计 work 和 traffic | `analysis.yaml`（`solar/cli/analyze_model.py:32-90`） |
| perf prediction | `analysis.yaml` + arch name/path + precision/SOL mode | 选硬件速率，分别计算三种 memory scenario 的 roofline | 正常时输出 `perf_<arch>.yaml`；特定不可预测情形可产生结构化 `PerfProjectionUnavailable` 记录，但一般失败还会走退出码或 `ValueError`，不能把所有异常都当成统一 receipt（`solar/cli/predict_perf_model.py:89-112`） |

`cli_einsum` 要求目录中 YAML 恰好一个，并找到同 stem 的 Python 文件；它不仅搬 YAML，还调用 `extract_kernel_info()` 读取 DSL AST、`annotate_einsum_equations()` 填 equation，并写入 `dsl_module_source`（`solar/einsum_dsl/cli_einsum.py:52-80`）。
graph exporter 写出的 layer 包含 `tensor_names/tensor_types/tensor_shapes/tensor_dtypes/connections`，还可带 model output 与 tensor origin（`solar/einsum_dsl/exporter.py:47-174`）。

einsum equation 不是数值等价证书。对 DSL kernel，converter 还导出 `loop_iterations`、`loop_iterations_complete` 和 `equation_faithful` 等结构证据；fallback equation 可以存在但不 faithful（`solar/einsum_dsl/einsum_converter.py:2440-2524`）。
analysis 还会把无法确认的证据标成 `status: incomplete`，perf 会保留 qualification；看到这些标记时不能把较小总量当成“更紧且可信的下界”（`solar/perf/perf_model.py:1302-1318`）。

analysis 的所谓“hardware independent”是指这里没有 arch YAML，不是指它与 shape、dtype、precision 或建模约定无关。
`analyze_graph()` 仍接收 `precision`，并可用 definition 的 boundary storage dtype 约束外部 I/O 字节（`solar/analysis/graph_analyzer.py:1672-1735,1792-1800`）。

## 6. MAC、FLOP、other_ops 与 bytes 的真实含义

### 6.1 计算字段不是同一种计数

| 字段 | 当前代码含义 | 不应误读为 |
| --- | --- | --- |
| `layers.*.macs` / `total.macs` | analyzer 按 handler、einsum equation 或 DSL loop/statement 规则得到的 MAC 类计数总和 | 候选在 GPU 上实际执行的指令数 |
| `total.macs_typed` | 将 aggregate 分成 contraction、scalar statement multiplies、可选 non-contraction other，并记录 dtype bucket | 所有 MAC 都同质、都走 tensor core 的证明 |
| `layers.*.flops` / `total.flops` | 当前逐层直接写 `2 * macs` 后求和 | 包含全部 elementwise/reduction 工作的完整算法 FLOP 数 |
| `total.other_ops` | 另行累计的 scalar/elementwise/reduction 等工作 | 已包含在 `flops` 中，或必然进入 headline compute cycles |

通用 equation cost 是“所有唯一 rank 的 extent 乘积”，但 handler 可以拥有更具体的成本规则，DSL 也可按 loop/statement evidence 计费（`solar/einsum/ops/base.py:479-520`，`solar/einsum/analyzer.py:57-113`）。
analyzer 对每层明确写 `flops = int(2 * macs)`，随后分别累计 `macs/other_ops/flops`（`solar/analysis/graph_analyzer.py:2766-2800,3608-3638`）。
总量和 typed decomposition 的实际写出位于 `solar/analysis/graph_analyzer.py:4022-4059`。

当前 headline 使用 issue58-B 约定：contraction MAC 与记录到的 non-contraction other MAC 进入计算项；`scalar_statement_multiplies` 和 `other_ops` 被保留计数但不进入 headline compute cycles。
`other_ops / MAC_per_cycle_fp32_sm` 只形成诊断字段 `compute_sm_cycles`，不表示这些工作免费或已被隐藏（`solar/perf/perf_model.py:537-552,1014-1029,1319-1324`）。
`total.flops` 会复制到 perf 的 `workload.total_flops`，但 roofline 的计算项直接由 MAC 与 `MAC_per_cycle` 相除，不是再用 `total_flops / peak_TFLOPS`（`solar/perf/perf_model.py:1178-1192,1471-1485`）。

### 6.2 三种 memory scenario 由 bytes 区分

| 情景 | 当前流量口径 | 当前 roofline 粒度 |
| --- | --- | --- |
| `unfused` | 各 op 的输入和输出访问，包含中间 tensor；特殊 op 另有 access 规则 | 对全图总 compute 与总 unfused bytes 取一次 `max` |
| `fused` | 去重后的必要外部读取区域与必要输出写入；中间 tensor 不进 DRAM 流量 | 对全图总 compute 与总 fused bytes 取一次 `max` |
| `fused_prefetched` | 当前直接复用 fused 的 dedup 总量 | 与 fused 相同，当前二者 runtime 相同 |

per-layer `unfused_elements` 是读写之和并累加（`solar/analysis/graph_analyzer.py:3069-3072,3632-3638`）。
全图 fused 总量则由 canonical external read footprint 和 unique output 构造，并明确令 `total_fused_elems = total_fused_prefetched_elems`（`solar/analysis/graph_analyzer.py:3645-3720`）。
因此不能靠累加每层的 `model_io_elements` 重建 fused 总量，也不能把 prefetched 标签当成一次独立的预取调度模拟。

三个 `max(...)` 的真实计算位置是 `solar/perf/perf_model.py:1326-1335`；`--dtype-bytes` 分支重算 bytes 后在 `1352-1357` 再取一次。
这不是“每层分别 roofline 再求和”。fused 也是理想融合/复用假设，不是候选融合能力检测。

### 6.3 elements、bytes 和 diagnostic breakdown 不能混用

analyzer 同时保存 element 总量和按记录 dtype 宽度计算的 `unfused_bytes/fused_bytes/fused_prefetched_bytes`（`solar/analysis/graph_analyzer.py:4062-4080`）。
perf 默认却可用统一 `bytes_per_element(--precision)` 从 elements 重新计价；只有满足条件并打开 `--dtype-bytes`，才采用 analysis 的 per-tensor-dtype byte totals，此时 `--precision` 只选 MAC rate（`solar/perf/perf_model.py:1193-1229,1343-1357`）。

facade `sol` 还会把 definition 声明的输入/输出 storage dtype 传给 analyzer，形成 declared-boundary 计价；手工逐阶段 CLI 若没传这些 Python API 参数，就不能默认两种路径 byte 口径相同（`solar/translate/__init__.py:414-467`，`solar/perf/perf_model.py:1240-1300`）。

`memory_breakdown` 明确标为 `auxiliary_non_additive: true`：weight footprint、model I/O、intermediate accesses 使用不同诊断口径，不是 fused bytes 的互斥分解（`solar/perf/perf_model.py:1548-1577`）。
做 roofline 时应读各 scenario 的 `memory_bytes`，不要自行把 breakdown 三项相加。

## 7. arch、precision、bottleneck 与 `t_sol`

### 7.1 硬件来自静态配置，不来自本机探测

`_load_arch_config()` 接受显式 YAML 路径，或从打包资源的 `configs/arch/<name>.yaml` 读取（`solar/perf/perf_model.py:1750-1767`）。
例如 B200 配置写死 `freq_GHz: 1.5`、`DRAM_byte_per_cycle: 5333.3`，fp16 tensor-core dense/sparse 分别为 `750000/1500000 MAC/cycle`（`configs/arch/B200.yaml:34-53`）。
这些是由配置来源和名义时钟组成的模型输入，不是当前机器实测时钟、带宽或吞吐。

`--sol-mode` 只有 `sparse` 和 `dense`，缺省为 `sparse`；resolver 把选中的显式 rate 填到通用 key，并记录来源（`solar/perf/arch_rates.py:51-60,80-114`）。
每份成功生成的 perf 都同时写 `sol_sparse` 和 `sol_dense`，top-level `unfused/fused/fused_prefetched` 使用选中的 mode（`solar/perf/perf_model.py:1377-1403,1450-1456,1546-1547`）。
对普通 dense kernel 报告结果时，应明确是否需要 `--sol-mode dense`，不能只写“B200 SOL”。

standalone `predict_perf_model` 缺省 arch 是 `H100_PCIe`，而 `solar-translate sol` 缺省为 `B200`；二者 precision 都缺省 fp16（`solar/cli/predict_perf_model.py:47-55`，`solar/cli/translate.py:71-88`）。
复现实验时应显式写 arch、analysis precision、perf precision、bytes mode 和 SOL mode。

### 7.2 bottleneck 和解析时间的计算位置

把某一 scenario 记为 `s`，当前主公式可直接对应到源码：

```text
C = Σ_bucket priced_MACs_bucket / MAC_per_cycle_bucket
M_s = memory_bytes_s / DRAM_byte_per_cycle
total_cycles_s = max(C, M_s)
runtime_ms_s = total_cycles_s / (freq_GHz × 1e6)
bottleneck_s = "compute" if C >= M_s else "memory"
```

MAC 相除和分 dtype 累加在 `solar/perf/perf_model.py:1178-1190`，memory cycles 与三个 `max` 在 `1326-1335`，毫秒换算在 `1366-1370`。
三个 top-level scenario 的 `bottleneck` 写出在 `1506-1543`，平局归为 compute；`arithmetic_intensity` 则是 `total_macs / memory_bytes`，不是 FLOP/byte（`1337-1341`）。

代码里没有一个自动命名为 `t_sol` 的唯一答案。
若外部分数把 `perf["fused"]["runtime_ms"]` 当作 `t_sol`，那是外部合同选择了“fused + 当前 sol_mode + 当前 bytes 口径”；也可能有人选择 dense 块或 unfused 场景做别的分析。
`solar-translate sol` 打印的 `SOL fused=...` 来自 `SolResult.fused_ms`，其值就是所选 top-level mode 的 fused runtime（`solar/translate/__init__.py:498-508`，`solar/cli/translate.py:202-205`）。
报告时必须连同配置与验证状态保存，不能只保留一个毫秒数。

## 8. 公开 master 的 CLI 编排与明确缺口

console entry points 在 `pyproject.toml` 的 `[project.scripts]` 部分注册（含 `solar-translate`、`solar-process-model` 等 CLI 入口，见 `pyproject.toml` 末尾的 `[project.scripts]` 节）。
对 agentic 路径，`solar-translate` 有四个子命令（`solar/cli/translate.py:28-30,122-221`）：

| 子命令 | 实际职责 | 不做什么 |
| --- | --- | --- |
| `scaffold` | 创建 adapter stub、NOTES 和 checklist | 不启动 coding agent，不写完整 DSL |
| `verify` | 调用共享 verifier，可发 receipt | 不做 original-shape trace/perf |
| `sol` | 串起 original trace、einsum、analysis、perf | 不生成 DSL；默认不验证 receipt |
| `api` | 显式调用 API translation pipeline | 不是默认路径，也不是 KDA 优化循环 |

`translate.sol()` 的具体编排是：子进程调用 `trace_saved_ir.py`，随后直接调用 `translate_with_einsum()`、`EinsumGraphAnalyzer.analyze_graph()`、`EinsumGraphPerfModel.predict()`，最后写 `validation.json`（`solar/translate/__init__.py:375-497`）。
默认状态为 `unvalidated_legacy`；strict 只说明 receipt gate 通过，不改变 perf 数字本身（`solar/translate/__init__.py:344-351,481-509`）。

等价的逐阶段骨架如下；它只是按源码整理的命令模板，**本文没有执行**：

```bash
# 生成 capped PyTorch adapter；注意：activation 场景可能尝试调用 LLM。
python3 scripts/gen_solexecbench_adapter.py PROBLEM OUT/adapter.py --workload-idx 0
# solar_model_einsum_lib.py 需要人工/coding agent 或显式 API translator 另行提供。
python3 scripts/verify_saved_ir.py OUT/adapter.py OUT/solar_model_einsum_lib.py --source-type pytorch --strict
python3 scripts/trace_saved_ir.py OUT/solar_model_einsum_lib.py --definition PROBLEM \
  --workload-idx 0 --out-dir OUT/dsl_full
python3 -m solar.einsum_dsl.cli_einsum OUT/dsl_full --output-dir OUT/einsum_full
python3 -m solar.cli.analyze_model \
  --einsum-graph-path OUT/einsum_full/solar_model_einsum_graph.yaml \
  --output-dir OUT/analysis_full --precision fp16 --no-copy-graph
python3 -m solar.cli.predict_perf_model --analysis-path OUT/analysis_full/analysis.yaml \
  --output-dir OUT/perf_full --arch-config B200 --precision fp16 --sol-mode dense
```

若 DSL 需要额外输入，应给 trace 增加经过复核的 `--custom-py` 或兼容的 fallback adapter。
若使用 `solar-translate sol --strict`，还需先用 verify 发 receipt，并传 `--receipt` 与 `--source-path`；不要把普通 `trace_saved_ir.py` 描述成会读取 receipt，receipt gate 在 facade 层。

当前公开 `scripts/` 的 Python inventory 只有 `diff_ir_stages.py`、adapter generator、trace、verify 四项（`tests/test_scripts_import_repo_root.py:54-60`）。
`scripts/README.md:19-21` 明确说开发期 benchmark-campaign runners、result collectors 和 comparison helpers 不在公开 distribution；翻译参考也写明 collection/join tooling 不随库提供（`skills/verified-translation/reference.md:349-354`）。
这句文档是**发布范围说明**，不是一段可执行 join 程序。

因此，一次 original-shape trace/`sol` 调用只处理 `--workload-idx` 选中的一条 workload；公开 master 不会自动遍历全部 workload、收集 perf YAML、读取候选实测 `t_k`、寻找 scoring baseline `t_b`、计算 SOL Score 或把结果送回 KDA。
这些都需要外部驱动按 problem、workload UUID/行号、源码/DSL 身份、arch、precision、SOL mode 和 bytes/validation 约定自行实现。

另一个当前源码中的接口不一致值得在使用前处理：facade 暴露并转发 `--allow-unbound-constants`（`solar/cli/translate.py:104`，`solar/translate/__init__.py:406-407`），但 `trace_saved_ir.py` 的 argparse 声明清单没有该选项（`scripts/trace_saved_ir.py:106-146`）。
本文不把它列为可用能力，也没有运行验证；这正是命令示例要回当前源码逐项核对的原因。

## 9. agentic translator 与 KDA 优化器不是同一角色

`TranslationAgent.translate()` 的输入是 source code、input shapes/dtypes、可选 reference outputs 和实际输入；输出是 `TranslationResult`，其中包含 DSL code、verification status、metadata 和重试信息（`solar/einsum_lib/agent.py:956-1010`）。
它的循环是“LLM 生成 DSL → 执行 → 与 reference 比较 → 失败时带错误重试”，核心调用位于 `solar/einsum_lib/agent.py:1019-1128`。
没有 reference outputs 时，代码明确把执行结果标为 `executed_no_reference`，不会伪装成数值验证（`solar/einsum_lib/agent.py:1080-1086,1128-1138`）。

prompt 中的 “work-minimal translation” 是让 DSL 表达 source 语义所需的工作，避免多算无效 loop；同时仍写着不做 unrolling、constant folding 等性能 tricks（`solar/einsum_lib/agent.py:209-267`）。
这不是针对 GPU 候选做 tiling、fusion、schedule 搜索和实测晋级。

| 角色 | 目标 | 典型反馈 | 产物 |
| --- | --- | --- | --- |
| SOLAR agentic translator | 把 reference 转为可验证、可分析的 DSL | 数值 mismatch、执行错误、trace/结构错误 | DSL 与验证证据 |
| KDA 或其他 kernel 优化器 | 生成并改进真实候选 kernel | 正确性、实测 latency、profile、晋级规则 | 候选实现与测量证据 |
| SOLAR analysis/perf | 对选定程序语义建立解析 roofline | work/bytes 完整性与硬件配置 | analysis/perf YAML |

三者可以被人为组合，但角色和证据不能互换。
纯 skill 路径中，外部 coding agent 负责写 DSL，SOLAR 的 scaffold/verify/sol 只是工具；API 路径才由 `TranslationAgent` 调用推理端点（`solar/translate/__init__.py:512-556`）。
无论哪条路径，都没有“每次 KDA 优化后自动重跑 SOLAR 并回灌 reward”的公开 master 编排。

## 10. 函数/文件地图

| 文件与函数 | 阅读时关注什么 |
| --- | --- |
| `scripts/gen_solexecbench_adapter.py:_resolve_axes`，69-102 | capped 轴解析 |
| 同文件 `generate_adapter`，210-430 | PyTorch adapter 生成与写盘 |
| `solar/translate/__init__.py:scaffold`，226-258 | 只创建工作区，不启动 agent |
| 同文件 `verify/finalize_verify`，260-313 | facade 验证与 receipt 收尾 |
| 同文件 `sol`，322-509 | original trace 到 perf 的组合入口 |
| `solar/translate/_runner.py:run_verification`，547-735 | 共享 reference/DSL 执行与比较 |
| `solar/einsum_lib/verify.py:execute_translated`，766-944 | 真实执行与 trace_only 的分岔 |
| 同文件 `compare_outputs`，946-1051 | key、shape、allclose、vacuity |
| `solar/einsum_lib/pipeline.py:prepare_pytorch`，781-1001 | PyTorch reference 准备 |
| 同文件 `translate_file`，1075-1378 | 可选 API translation 的保存逻辑 |
| `solar/einsum_lib/agent.py:TranslationAgent.translate`，956-1196 | DSL 生成、验证和重试，不是 kernel 优化 |
| `scripts/trace_saved_ir.py:resolve_axes`，57-75 | 原规模轴恢复 |
| 同文件 `main`，106-423 | 原 shape 输入、density、sidecar 写盘 |
| `solar/einsum_lib/metadata.py:build_metadata`，170-244 | trace entries → tensors/graph |
| `solar/einsum_dsl/cli_einsum.py:translate_with_einsum`，37-82 | DSL.py/YAML → einsum graph |
| `solar/einsum_dsl/einsum_converter.py:annotate_einsum_equations`，2284-2534 | equation 与 loop evidence |
| `solar/analysis/graph_analyzer.py:analyze_graph`，1672-4114 | work、traffic、dtype、完整性 |
| `solar/perf/perf_model.py:EinsumGraphPerfModel.predict`，714-1599 | 选速率、roofline、perf YAML |
| `solar/perf/arch_rates.py:resolve_arch_rates`，80-114 | dense/sparse 速率选择 |
| `solar/cli/translate.py:main`，122-223 | scaffold/verify/sol/api CLI 分发 |

## 11. 复核清单

### A. 身份与 adapter

- [ ] HEAD 仍是 `1a1bbecac3683541e1ca5081a825ffed2191ced8`，引用行号没有跨版本套用。
- [ ] 保存 definition、选中 workload 行、adapter、DSL 和实际 reference 的身份。
- [ ] 自动 adapter 走 PyTorch 合同；手工 `get_source/get_inputs/kernel_fn` adapter 才走 `cuda` 合同。
- [ ] 若运行 adapter generator，已确认它可能为 `get_inputs()` 尝试 LLM，不把生成器误称为必然离线。
- [ ] 没有把 adapter 当成 DSL，也没有把 `HAS_CUSTOM_INPUTS` 当成验证通过。

### B. 数值与原 shape

- [ ] verify 的 source type、shape、dtype、rtol/atol/min_tol、fast/interpreter 和实际 reference 执行方式均有记录。
- [ ] 需要数值证明时使用 `--strict`，并排除 shape-only、vacuous all-zero pass。
- [ ] capped axes 与原 workload axes 分开记录；receipt 的 `capped_validation` 没有被忽略。
- [ ] original trace 的最终 axes 已核对，缺失 var 的缺省 4 没有冒充真实 workload。
- [ ] custom/fallback 输入的 shape 和值语义经过人工复核，尤其没有把 capped 序列表直接复用到原 shape。
- [ ] 明确写出：original trace 是结构证据，不是 original-shape 数值比较。

### C. 图、计数与字节

- [ ] `*_einsum_lib.yaml` 中是原 shape dims，且与同名 DSL.py 配套。
- [ ] 检查 `loop_iterations_complete`、`equation_faithful`、analysis/perf 的 `status/incomplete` 和拒绝原因。
- [ ] `total.macs` 结合 `macs_typed` 阅读；`flops=2*macs` 没有把 `other_ops` 包含进去。
- [ ] 知道 headline 排除了哪些 scalar/SM 工作，没有把解析值称为覆盖全部计算资源的严格可达下界。
- [ ] unfused/fused 的全图口径没有误写成逐层 roofline 求和；fused 与 fused_prefetched 当前相同。
- [ ] 使用 scenario 的 `memory_bytes`，没有把非加性的 `memory_breakdown` 三项自行求和。
- [ ] uniform width、`--dtype-bytes`、declared boundary storage 三种口径没有混比。

### D. 硬件、验证状态与外部汇合

- [ ] 显式记录 arch 文件、precision/perf-precision、`sol_mode`、freq/bandwidth/rate key。
- [ ] dense 工作没有把默认 sparse peak 当成无需说明的现实估计。
- [ ] 报告 `runtime_ms` 时同时写 scenario；若命名为 `t_sol`，外部选择规则已冻结。
- [ ] `validation.json` 的 `unvalidated_legacy` 没有被简写成“已验证”；strict receipt 也没有被扩张成结构/计数/硬件证明。
- [ ] 没有把 SOLAR translator 写成 KDA 优化器，没有把 work-minimal DSL 规则写成 GPU kernel tuning。
- [ ] 没有声称公开 master 自动 collect/join、计算评分或形成端到端自动优化循环；候选时间与 baseline 来自外部证据。
- [ ] 没有把所有 workload 汇总成单一数字而丢失每条 workload 的 shape、配置和验证状态。

一句话收尾：**当前 SOLAR 的可靠读法是“选定输入上的数值验证、原 shape 的结构/计数分析、指定硬件假设下的 roofline”三份证据并列，而不是一个自动产生且自动用于优化奖励的实测下界。**
