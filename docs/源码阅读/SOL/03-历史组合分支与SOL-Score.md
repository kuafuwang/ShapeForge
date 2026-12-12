# 历史组合分支与 SOL-Score：源码里的离线拼接

> 本文是只读源码学习笔记，不是性能实验或 ShapeForge 集成声明。
> 本次未运行 GPU、模型、付费流程或历史 benchmark；没有把论文数字当成本次实测。
> 历史引用中的省略号代表提交 `71750b07952baccea499efd4e08bbd90d025e03f`。不带提交号的当前 SOLAR 引用相对 `/Users/kuafu/CLionProjects/SOLAR`；单独写出的 `src/sol_execbench/...` 引用相对 `/Users/kuafu/CLionProjects/SOL-ExecBench`。

## 1. 快照、文件存在性与总判断

核对的源码身份如下：

| 仓库 | 提交 | 阅读对象 |
| --- | --- | --- |
| `/Users/kuafu/CLionProjects/SOLAR` | 当前 `master`：`1a1bbecac3683541e1ca5081a825ffed2191ced8` | 当前公开入口 |
| 同一 SOLAR 仓库 | `origin/execbench-solar-fixes`：`71750b07952baccea499efd4e08bbd90d025e03f` | 历史 runner、配置、摘要、exporter |
| `/Users/kuafu/CLionProjects/SOL-ExecBench` | `a9fa0804c793d438e70850c33fe34426e66d53dd` | `sol_score()` |

指定路径的 Git tree 事实：

| 路径 | 当前 `master` | 历史提交 |
| --- | --- | --- |
| `scripts/run_execbench_problem.py` | 不存在 | 存在，767 行 |
| `scripts/run_execbench_problem.sh` | 不存在 | 存在，转发到 Python runner |
| `scripts/export_execbench_csv.py` | 不存在 | 存在，166 行 |
| `configs/execbench/` | 不存在 | 存在 |
| `configs/execbench/leaderboard_b200.yaml` | 不存在 | 存在 |
| `scripts/gen_solexecbench_adapter.py` | 存在 | 不是历史 runner 的等价替代 |
| `configs/arch/` | 存在 | 存在 |

当前 `scripts/README.md:16-20` 明确说：适配器只服务缩小并截断维度的验证工作负载（CAPPED verification workload），不随附 benchmark runner、数据集或 benchmark config；开发期的 campaign runner、collector 和 comparison helper 有意不放进公开 distribution。当前 `scripts/gen_solexecbench_adapter.py:4-17` 也只承诺生成 standalone `.py`，写文件和 CLI 入口见 `scripts/gen_solexecbench_adapter.py:405-429`，没有历史摘要和评分调用。

所以本文结论是：

1. 历史分支确有“读题 → 包装 reference → SOLAR 四阶段 → 写摘要”的实现。
2. 它硬编码以 `sol_ms.fused` 为 `t_sol`，从命令行接收外部 `t_k/t_b` 后可复算分数。
3. exporter 只做离线表格 join；整条路径没有 KDA 候选生成、逐轮执行和反馈优化。
4. 历史命令不等于当前 `master` 可用命令；缺少历史脚本也不等于当前没有 SOLAR 核心分析与 perf 能力。

## 2. 历史 setup config 固定了什么

历史 `configs/execbench/leaderboard_b200.yaml@71750b07…:13-29` 的有效配置是：

```yaml
name: leaderboard_b200
arch_config: B200
fp32_as: fp16
bytes_accounting: per-tensor-dtype
problem_overrides: {}
```

含义是：目标为 B200；全 float32 输入的问题，MAC rate 默认按 fp16 tensor-core 政策计价；访存字节仍按各 tensor 自己的 dtype 宽度计算；没有逐题 precision override。该文件注释明确区分 MAC rate 政策与 fp32 存储字节，见 `configs/execbench/leaderboard_b200.yaml@71750b07…:16-24`。这不是在声称某个真实 kernel 使用了 fp16。

runner 读取 setup 时记录名称、绝对路径和前 16 位 SHA-256，见 `scripts/run_execbench_problem.py@71750b07…:256-272`。显式 CLI 优先于 setup；逐题 precision override 只在没有显式 `--precision` 时生效，见 `scripts/run_execbench_problem.py@71750b07…:654-671`。

## 3. runner 如何读取 problem/workload 并包装 reference

### 3.1 problem、workload 与 axes

历史 runner 读取：

```text
definition.json   # axes、inputs、outputs、reference、可选 custom input entrypoint
workload.jsonl    # 每行一个具体 workload，含 axes、inputs、uuid 等
```

未传 `problem_dir` 时，它在 `--bench-root/L1` 下选择排序后第一个含 `definition.json` 的目录，见 `scripts/run_execbench_problem.py@71750b07…:103-108`。默认 benchmark root 是相邻 checkout 的 `SOL-ExecBench/data/benchmark`，见 `scripts/run_execbench_problem.py@71750b07…:38-40`，因此历史脚本还依赖一种本地目录布局。

`load_workload()` 读完非空 JSONL 行后，优先按 `--workload-uuid` 精确查找，否则使用默认值为 0 的 `--workload-index`；找不到或越界即退出，见 `scripts/run_execbench_problem.py@71750b07…:111-122`。行号只是选择手段，后续 join 使用的是 workload 自带的 UUID。

`resolve_axes()` 的规则见 `scripts/run_execbench_problem.py@71750b07…:125-155`：

- 先保留 workload 中的所有整数轴绑定，包括 definition 未列出的额外轴；
- `const` 取 definition 的 `value`，`var` 必须由 workload 绑定；
- `expr` 在无 builtins 的环境中迭代求值，允许引用其他已解析表达式；
- 一轮没有进展就报错。shape 维度可以是轴名或整数字面量，见同文件 `scripts/run_execbench_problem.py@71750b07…:158-167`。

`shape: null` 表示 Python scalar；literal `scalar` 直接收集，`custom` scalar 留待题目生成器产生，见 `scripts/run_execbench_problem.py@71750b07…:170-189`。

### 3.2 reference_impl.py 与 model.py

`generate_model_file()` 生成 `<out_base>/reference_impl.py` 和 `<out_base>/model.py`，避免 reference helper 与 SOLAR 所需的 `Model/get_inputs` 重名，见 `scripts/run_execbench_problem.py@71750b07…:352-366`。

reference 文本前面会加兼容 shim：补 `StrEnum` 和旧 PyTorch 的 FP4 dtype 名称，并把没有 CPU/meta kernel 的 `torch._scaled_mm` 替换成用于 shape/dataflow trace 的 matmul，见 `scripts/run_execbench_problem.py@71750b07…:59-97`。因此这里不是“原封不动执行 reference 来测正确性”，而是让参考计算可追踪，以取得形状、dtype 和数据流。

普通 tensor 的构造规则见 `scripts/run_execbench_problem.py@71750b07…:385-404`：

- `custom` 调题目生成器；`safetensors` 加载指定路径和 tensor key；
- 普通浮点用 `torch.randn`，整数、bool、FP8 等用 `torch.zeros`；
- custom 生成器第一次优先尝试 meta device，失败或确需真实值时走 CPU，见 `scripts/run_execbench_problem.py@71750b07…:406-430`。

生成的 `Model.forward(*tensors)` 按 definition 原参数顺序插回 scalar，再调用 `_ref.run(...)`；`get_inputs()` 返回 tensor 列表，见 `scripts/run_execbench_problem.py@71750b07…:438-490`。

若所有输入都是 scalar，历史 runner 会生成合成模型：把 scalar 变成单元素向量，再 broadcast/cast 到声明输出，以表达“每个输出至少写一次”，见 `scripts/run_execbench_problem.py@71750b07…:305-349` 和 `scripts/run_execbench_problem.py@71750b07…:370-380`。它不是原 reference 的等价逐步追踪，所以摘要单独记录 `scalars_only_fallback`。

## 4. graph → einsum（爱因斯坦求和表达）→ analysis → perf

默认目录是 `SOLAR/out/execbench/<problem>/<workload_uuid>/`，其下建立 `graph/`、`einsum/`、`analysis/`、`perf/`，见 `scripts/run_execbench_problem.py@71750b07…:541-550` 和 `scripts/run_execbench_problem.py@71750b07…:673-675`。

| 阶段 | 历史默认调用 | 主要产物 |
| --- | --- | --- |
| 1. graph | `python -m solar.cli.process_model --model-file ... --output-dir ... --force-rerun` | `graph/pytorch_graph.yaml` |
| 2. einsum | `python -m solar.cli.toeinsum_model --graph-path ... --output-dir ... --no-copy-graph` | `einsum/einsum_graph_renamed.yaml` |
| 3. analysis | `python -m solar.cli.analyze_model --einsum-graph-path ... --precision ...` | `analysis/analysis.yaml` |
| 4. perf | `python -m solar.cli.predict_perf_model --analysis-path ... --arch-config ... --precision ... [--dtype-bytes]` | `perf/perf_*.yaml` |

阶段调用见 `scripts/run_execbench_problem.py@71750b07…:565-577` 和 `scripts/run_execbench_problem.py@71750b07…:586-600`。perf 文件名取 architecture YAML 内部的 `name`，runner 因而按修改时间找最新 `perf_*.yaml`，不能简单用 CLI 参数拼死文件名。

另有两条加速路径：

- `--in-process` 用 Python API 执行第 2–4 阶段，减少重复导入 PyTorch，见 `scripts/run_execbench_problem.py@71750b07…:512-538`；
- `--reuse-from` 默认复用旧 graph，配合 `--reuse-einsum` 连 einsum graph 一起复用，见 `scripts/run_execbench_problem.py@71750b07…:552-563` 和 `scripts/run_execbench_problem.py@71750b07…:696-708`。

复用不是重新执行 reference 或重新验证数值；`--reuse-einsum` 的 help 也要求 converter 未变化，见 `scripts/run_execbench_problem.py@71750b07…:631-639`。

## 5. `sol_summary.json` 字段与证据边界

摘要构造和写盘见 `scripts/run_execbench_problem.py@71750b07…:711-755`：

| 分组 | 字段 |
| --- | --- |
| 题目/workload | `problem`、`problem_dir`、`workload_uuid`、`workload_axes`、`resolved_axes` |
| 硬件/精度 | `arch`、`precision`、`inferred_precision`、`fp32_policy`、`perf_mac_key` |
| setup | `setup_config.{name,sha256,path,arch_config,fp32_as,bytes_accounting,precision_override}` |
| byte/dtype | `perf_bytes_per_element`、`bytes_accounting`、`quant_dtypes` |
| 特殊 trace | `scalars_only_fallback` |
| 工作量 | `total_macs`、`total_flops` |
| 三组模型 | `sol_ms.*`、`bottleneck.*`、`memory_bytes.*`，其中 `*` 为 `unfused/fused/fused_prefetched` |
| 来源/复用 | `perf_yaml`、`reused_einsum_from`、`reused_graph_from` |
| 可选派生分 | `sol_score` |

需要注意：`sol_score` 只在两个外部时间都提供时出现；摘要没有单独保存注入的原始 `t_k/t_b` 及其来源身份，它们只出现在控制台打印中，见 `scripts/run_execbench_problem.py@71750b07…:748-763`。`perf_yaml` 是路径而非内容 digest，setup 的短哈希也不等于题目、图、硬件与测量环境的完整校验依据。

## 6. 三种 SOL 与为什么选 fused

历史 guide 对三种模型的定义见 `docs/SOL_GUIDE.md@71750b07…:12-20`：

| mode | 中间 tensor 的 DRAM 成本 | 该历史实现的 roofline（硬件算力与带宽下限模型） | 角色 |
| --- | --- | --- | --- |
| `unfused` | 计入各 op 输入和输出 | whole-graph totals | 不融合对照 |
| `fused` | 排除，中间值假定留在片上 | whole-graph totals | 融合 bound |
| `fused_prefetched` | 排除 | whole-graph totals，理想重叠 | best-case 视角 |

三者分别计算 memory cycles，再各自与相同 compute cycles 取 `max`，见 `solar/perf/perf_model.py@71750b07…:231-260,286-323`（后一段包含 `runtime_ms` 换算）：

\[
t_{mode}=\frac{\max(C_{compute},B_{mode}/BW_{DRAM})}{f\times10^6}\quad(ms).
\]

类 docstring 仍保留 per-op 与 whole-graph 的设计意图，但实际代码和 guide 都承认此快照三者均为 whole-graph roofline，见 `docs/SOL_GUIDE.md@71750b07…:228-247`。不能只复制类注释而忽略实际计算。

选择 fused 不需要推测，runner 直接硬编码：

```python
t_sol = summary["sol_ms"]["fused"]
summary["sol_score"] = sol_score(args.t_k, args.t_b, t_sol)
```

见 `scripts/run_execbench_problem.py@71750b07…:748-753`。exporter 也把 fused 写为 `sol_latency_ms`，标记 `SOLAR fused (no launch floor)`，见 `scripts/export_execbench_csv.py@71750b07…:102-105` 和 `scripts/export_execbench_csv.py@71750b07…:135-137`。

历史报告将 reported SOL 定义为 fully fused bound：外部字节至多从 HBM 读一次，中间值留在片上，声明输出写一次；unfused 只保留作 CSV 对照，见 `scripts/execbench_report_html.py@71750b07…:157-158`。对允许融合的高性能 kernel，强制所有中间值写回 DRAM 的 unfused 因而不是这里采用的满分基准点。这是该历史组合的报告约定，不应扩张成所有版本、所有任务都必须选 fused。

另一个快照事实是：此时 `fused_prefetched` 与 `fused` 使用相同的去重外部 I/O 总量，runtime 相同，见 `docs/SOL_GUIDE.md@71750b07…:129-145` 和 `docs/SOL_GUIDE.md@71750b07…:249-254`。所以选 fused 并不是在两个不同数值中挑了更宽松的一项。

## 7. `--t-k/--t-b` 如何外部注入

参数定义见 `scripts/run_execbench_problem.py@71750b07…:640-645`：`--t-k` 是候选实测毫秒，`--t-b` 是优化 baseline 毫秒。只有二者都非 `None` 才评分；只传一个没有分数，也没有专门的缺参报错。

评分分支做且只做以下事情，见 `scripts/run_execbench_problem.py@71750b07…:748-753`：

1. 把相邻目录 `SOL-ExecBench/src` 插入 `sys.path`；
2. 导入 `sol_execbench.sol_score.sol_score`；
3. 取摘要的 fused runtime 为 `t_sol`；
4. 将两个命令行浮点数直接传入函数。

runner 不读取候选 `solution.json`，不调用 SOL-ExecBench 检查候选，不从 evaluation trace 提取 latency，不运行或选择 baseline，也不校验两个时间是否来自同一硬件、shape 和计时边界。shell wrapper 同样只是 source 可选 `env.sh` 后转发参数，见 `scripts/run_execbench_problem.sh@71750b07…:17-29`。

因此这两个数是**调用方负责供给和证明身份的外部测量值**，不是 SOLAR runner 自己测出的结果。

## 8. `sol_score()` 的公式、取值基准与退化分支

在指定 SOL-ExecBench checkout 中，完整函数见 `src/sol_execbench/sol_score.py:1-24`。正常分支 `t_b > t_sol` 时：

\[
S(t_k)=\frac{1}{1+\dfrac{t_k-t_{sol}}{t_b-t_{sol}}}.
\]

| 符号 | 含义 | 历史组合中的来源 |
| --- | --- | --- |
| `t_k` | 候选 kernel 实测时间 | 用户通过 `--t-k` 注入 |
| `t_b` | optimized scoring baseline 时间 | 用户通过 `--t-b` 注入 |
| `t_sol` | raw SOLAR Speed-of-Light 估计 | `sol_summary.sol_ms.fused` |

`src/sol_execbench/sol_score.py:11-16` 明确区分 optimized baseline 与 raw SOLAR estimate；功能 reference 的 latency 不能只因名字而自动代替 `t_b`。三者单位都应为 ms，并属于同一 workload、硬件和计时合同。

正常分支可直接验证：

- `t_k = t_b` 时分式为 1，故 `S = 0.5`；
- `t_k = t_sol` 时分式为 0，故 `S = 1`；
- 固定 `t_b > t_sol`，`t_k` 越大，分数越接近 0。

实际代码还有退化分母处理，见 `src/sol_execbench/sol_score.py:21-24`：

```python
denom_gap = t_b - t_sol
if denom_gap <= 0:
    return 1.0 if t_k <= t_sol else 0.0
return 1.0 / (1.0 + (t_k - t_sol) / denom_gap)
```

所以两个取值基准的说明以 `t_b > t_sol` 为前提；三者全相等时走退化分支并返回 1，而非 0.5。正常分支也没有截断（clamp，即把结果强行压回某个区间）：当 `2*t_sol-t_b < t_k < t_sol` 时，结果大于 1；若继续降低 `t_k`，总分母可能变为零或负数，结果也可能为负，并不是所有 `t_k<t_sol` 都大于 1。函数不会替调用方审计 bound、异常计时或单位错误，不能只凭 docstring 的 `[0,1]` 描述就假设任意输入都被截断。

## 9. exporter：按 problem + workload_uuid 离线 join

### 9.1 收集、连接和覆盖

历史 exporter 支持多个 `--results-root`，扫描 `<root>/*/*/sol_summary.json`，以 `(d["problem"], d["workload_uuid"])` 为 key 放入 `ours`，见 `scripts/export_execbench_csv.py@71750b07…:56-60`。多个 root 同 key 时，后面的覆盖前面的，模块说明见 `scripts/export_execbench_csv.py@71750b07…:4-11`。

join **不自动核对** subset、architecture、precision、setup digest、数据版本或 perf 身份；这些字段可能进入输出，但不是覆盖决策的一部分。

传入 `--ref` 时，用户 CSV 至少要有 `artifact_id, workload_uuid, subset, sol_latency_ms`，缺列或空文件即退出，见 `scripts/export_execbench_csv.py@71750b07…:63-69`。实际连接是：

```python
key = (r["artifact_id"], r["workload_uuid"])
d = ours.get(key)
```

见 `scripts/export_execbench_csv.py@71750b07…:90-93`。也就是把 ref 的 `artifact_id` 当作 summary 的 `problem`；`subset` 不参与 key，只保留并用于分组统计。未传 `--ref` 时则从 `ours` 构造行，并由 `problem_dir` 父目录名推定 subset，见 `scripts/export_execbench_csv.py@71750b07…:70-77`。

### 9.2 输出、缺失结果和 ratio

输出包括 `<out>_solar.csv`；只有传 `--ref` 才另写 `<out>_compare.csv`。有匹配时，compare 增加三种 SOL 时间、MACs、fused/unfused bytes、fused bottleneck、精度/setup 政策、scalar-only 标记、比值、status 和可选 confidence，字段表见 `scripts/export_execbench_csv.py@71750b07…:79-86`，赋值见 `scripts/export_execbench_csv.py@71750b07…:114-137`。

没有匹配时，compare 的 `status=no-solar-result`；`_solar.csv` 保留 comparison table 原值，并把 `sol_source` 标为 comparison table，避免伪装成新 SOLAR 结果，见 `scripts/export_execbench_csv.py@71750b07…:95-100`。

比较值是 `fused/ref_ms` 与 `(fused+floor)/ref_ms`；代码选择在对数距离下更接近 1 的一个，再按 `--tol` 判定 `match/solar-higher/solar-lower`，见 `scripts/export_execbench_csv.py@71750b07…:102-113`。这是两份 **SOL 表**的 ratio，不含候选 `t_k`，所以 `match` 不是正确性通过、候选晋级或 SOL-Score。

## 10. comparison CSV 缺什么，为什么不是完整评分依据

历史 docstring 明说 comparison table 由用户提供，仓库不随附，见 `scripts/export_execbench_csv.py@71750b07…:13-25`。exporter 不会自行补齐：

1. `t_k`：没有候选 latency 必填列，也不执行候选；
2. `t_b`：`optimized_baseline_latency_ms` 非必填，也不运行优化 baseline；
3. `sol_score`：输出没有该列，也不导入评分函数；
4. 原始注入时间及其来源：即使 summary 有派生分，exporter 也不导出它，更不能恢复未保存的 `t_k/t_b`；
5. 完整身份：join key 不含硬件、setup、benchmark release 或 perf digest。

它也不是完整 summary 转储：`total_flops`、axes、`perf_yaml`、reuse 来源、prefetched bytes 和非 fused bottleneck 等没有进入 compare 字段。

docstring 虽提到可选 `reference_latency_ms`、`optimized_baseline_latency_ms`，函数体却没有读取它们做 ratio、status 或 score；若输入已有这些列，只会作为 `ref_fields` 的原始列被 `dict(r)` 原样保留到输出。**有列名不等于建立评分计算。** comparison CSV 只是外部 SOL 表与 SOLAR SOL 表的比对产物，不是包含 `t_k/t_b/t_sol`、正确性、硬件和版本身份的完整评分包。

## 11. 不是 KDA 的在线自动循环，历史命令也不能冒充当前命令

真实数据流是：

```text
definition + workload → 历史 SOLAR runner → sol_summary.json
                                               │
外部候选 t_k ──────────────────────────────────┤
外部 baseline t_b ─────────────────────────────┤
                                               ▼
                              fused=t_sol，可选 sol_score()
多个 summary + 用户 comparison CSV → exporter → 离线 SOL 表 join
```

在线自动循环至少还需“生成/修改候选 → 正确性与反作弊 → fresh 计时 → 选择/晋级 → 反馈下一轮”，这些不在上述脚本里。reference 被追踪不等于候选被执行；调用评分函数不等于 `t_k/t_b` 已合法；exporter 的 `match` 也不等于 KDA 晋级。

历史接口示例仅用于读代码：

```bash
# 历史接口；不要在当前 master 原样执行。
python scripts/run_execbench_problem.py \
  ../SOL-ExecBench/data/benchmark/L1/<problem> \
  --workload-index 0 --arch-config B200 \
  --t-k <candidate-ms> --t-b <optimized-baseline-ms>
python scripts/export_execbench_csv.py \
  --results-root out/execbench_full --ref my_comparison.csv \
  -o out/execbench_full/sol_table
```

当前 `master` 没有这两个文件，两条命令都会因脚本不存在而失败。当前适配器不接收 `--t-k/--t-b`，不自动跑上述四阶段，也不写相同摘要。即使 `git show` 能读到历史源码，也不等于补齐当时的数据、依赖、相邻 checkout、硬件与 baseline；本文没有为此 checkout 或改环境。

## 12. 可重放的只读阅读命令

以下命令只读 Git 对象和当前文件，不 checkout、不运行 benchmark：

```bash
SOLAR=/Users/kuafu/CLionProjects/SOLAR
EXEC=/Users/kuafu/CLionProjects/SOL-ExecBench
H=71750b07952baccea499efd4e08bbd90d025e03f

git -C "$SOLAR" rev-parse master
git -C "$SOLAR" rev-parse origin/execbench-solar-fixes
git -C "$EXEC" rev-parse HEAD

git -C "$SOLAR" ls-tree -r --name-only master -- scripts configs
git -C "$SOLAR" ls-tree -r --name-only "$H" -- scripts configs

nl -ba "$SOLAR/scripts/README.md"
nl -ba "$SOLAR/scripts/gen_solexecbench_adapter.py"

git -C "$SOLAR" show "$H":scripts/run_execbench_problem.py | nl -ba
git -C "$SOLAR" show "$H":scripts/run_execbench_problem.sh | nl -ba
git -C "$SOLAR" show "$H":configs/execbench/leaderboard_b200.yaml | nl -ba
git -C "$SOLAR" show "$H":scripts/export_execbench_csv.py | nl -ba

git -C "$SOLAR" show "$H":solar/perf/perf_model.py | nl -ba
git -C "$SOLAR" show "$H":docs/SOL_GUIDE.md | nl -ba
git -C "$SOLAR" show "$H":scripts/execbench_report_html.py | nl -ba
nl -ba "$EXEC/src/sol_execbench/sol_score.py"
```

只定位关键行也可使用同一提交的 `git grep`，仍不切换工作区：

```bash
git -C "$SOLAR" grep -n -E 't_sol|sol_summary|--t-k|--t-b' \
  "$H" -- scripts/run_execbench_problem.py
git -C "$SOLAR" grep -n -E 'ours\[|key =|compare_fields|no-solar-result' \
  "$H" -- scripts/export_execbench_csv.py
```

## 13. 事实复核清单

- [ ] 三个提交号与第 1 节一致；当前没有历史 runner/exporter/config，历史 tree 中有。
- [ ] 当前适配器不是完整 runner；历史 workload 按 UUID/行号选择，axes 支持 const/var/expr。
- [ ] reference 前有兼容 shim，`_scaled_mm` 替代只服务 trace；scalars-only 是显式合成模型。
- [ ] 四阶段确为 graph/einsum/analysis/perf；in-process 和 reuse 是额外路径。
- [ ] 摘要含三种 runtime、bottleneck、memory bytes，以及工作量、精度和 setup。
- [ ] `t_sol` 硬编码为 fused；此历史快照 fused 与 fused_prefetched 实际相同。
- [ ] `t_k/t_b` 必须同时外部传入；runner 不测候选、不选 baseline、不检查正确性。
- [ ] 正常公式在 `t_k=t_b` 时为 0.5、在 `t_k=t_sol` 时为 1；退化分母另有 0/1 分支。
- [ ] 正常公式没有 clamp，`t_k<t_sol` 时可大于 1；本文没有本地性能实测数字。
- [ ] exporter key 只有 `(problem/artifact_id, workload_uuid)`，后面的 root 覆盖同 key 结果。
- [ ] comparison CSV 外部提供且至少有四个必填列；缺失匹配不会伪造成 SOLAR source。
- [ ] ratio/status 不是 SOL-Score；exporter 不自动补齐 `t_k/t_b` 和完整证据身份。
- [ ] 历史组合没有 KDA 在线反馈循环，历史命令不代表当前 `master` 可直接使用。
