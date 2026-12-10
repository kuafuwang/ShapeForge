# SOL-ExecBench 源码阅读：评测、计时与 SOL Score 边界
> 源码仓：`/Users/kuafu/CLionProjects/SOL-ExecBench`。
> 已用 `git rev-parse HEAD` 核对固定提交为 `a9fa0804c793d438e70850c33fe34426e66d53dd`。
> 本文中的相对路径和行号都相对该源码仓根目录，只适用于这个提交。
> 本次只做静态阅读：没有联网、没有运行 GPU/模型/付费流程，也没有修改源码仓。
> 本地 `data/` 只有 `.gitkeep`，所以本文不是完整数据集或论文结果的复现。
## 0. 怎样读这篇文档
本文用四种标签隔开不同证据层级：

- **【源码事实】**：能由固定提交中的代码直接证明，并附路径、行号。
- **【README/论文自述】**：项目对外说明；不是本次运行所得，也不替代实现。
- **【结构性归纳】**：根据多个代码片段整理出的设计理解，不冒充某个函数的原文。
- **【迁移建议】**：面向其他 harness 的推论，不表示 SOL-ExecBench 已有该能力。

先记住一条主线：当前公开 CLI 负责把候选跑正确、测出候选时间并写 JSONL Trace；它没有在同一流程里自动凑齐 `t_k/t_b/t_sol` 并计算 SOL Score。
## 1. 公开仓目录与输入 artifact
### 1.1 目录各看什么
【源码事实】仓库不是单个计时脚本，主要层次如下：

```text
SOL-ExecBench/
├── src/sol_execbench/
│   ├── cli/main.py                  # 本地 CLI、子进程、输出与退出码
│   ├── driver/problem_packager.py   # staging（临时隔离工作目录）、编译与执行命令
│   ├── driver/templates/
│   │   ├── build_ext.py             # C++/CUDA 扩展编译
│   │   └── eval_driver.py           # 真正逐 workload 评测的脚本
│   ├── core/data/                  # Definition/Workload/Solution/Trace
│   ├── core/bench/                 # 输入、正确性、计时、时钟、反作弊
│   └── sol_score.py                # 独立评分函数
├── examples/                       # 多语言的可读样例
├── scripts/                        # 数据下载与批量运行入口
├── tests/                          # 单元、样例和端到端测试
├── docs/                           # schema 与 trace 说明
├── docker/                         # 容器及启动时钟处理
└── data/                           # 本地仅有 .gitkeep
```

`pyproject.toml:36-37` 把命令 `sol-execbench` 指向 `sol_execbench.cli:cli`；因此读本地执行应从 CLI 开始，而不是从评分函数倒推评测流程。
### 1.2 一次本地评测实际吃什么
【源码事实】最小输入是 `definition.json`、`workload.jsonl` 和一个 solution JSON。CLI 也允许给出题目目录，自动寻找这两个文件，并可选发现 `config.json`、`solution.json`（`src/sol_execbench/cli/main.py:83-100`）。显式文件路径与目录发现之后的参数归并见 `src/sol_execbench/cli/main.py:253-276`。

solution 的 `sources` 最终需要内联 `{path, content}`。本地 CLI 有个便利行为：若 `content` 为空，会尝试从 solution JSON 所在目录读取同路径源码（`src/sol_execbench/cli/main.py:65-74`）。这不改变 staging 中保存完整源码的模式。AST 指代码的抽象语法树；JIT 指首次调用时才进行的即时编译；SM 指 GPU 的流式多处理器；SHA1/hash 在这里用于标识内容指纹。

可选 artifact 还有两类：

1. `BenchmarkConfig` 控制 warmup、迭代数、时钟要求、是否测 reference 和随机种子；默认值是 `10/50/false/false/200`（`src/sol_execbench/core/bench/config/benchmark_config.py:18-33`）。
2. `safetensors` 输入 blob。driver 优先从 staging 查找，再查 `FLASHINFER_TRACE_DIR`（`src/sol_execbench/driver/templates/eval_driver.py:252-257`）；加载时校验 shape、dtype 和 `tensor_key`（`src/sol_execbench/core/bench/io.py:385-433`）。

输出不是单个浮点数，而是每个 workload 一条 Trace JSONL。CLI 的 `-o` 写文件，`--json` 打印 JSON，否则显示表格（`src/sol_execbench/cli/main.py:372-383`）。
## 2. definition、reference、workload、solution 各负责什么
### 2.1 Definition：稳定的题目合同
【源码事实】`Definition` 声明名称、可选 `op_type`、符号轴、输入、输出、reference 源码和可选自定义输入入口（`src/sol_execbench/core/data/definition.py:136-166`）。轴分为：

- `const`：题目级常量；
- `var`：由 workload 绑定；
- `expr`：根据其他轴计算的表达式。

三种轴模型见 `src/sol_execbench/core/data/definition.py:35-84`；表达式轴与常量轴汇合、求值在 `get_resolved_axes_values()`（同文件 `446-465`）。输入、输出字典的顺序就是调用参数顺序，模型字段注释明确保留了这一点（同文件 `153-159`）。

`TensorSpec.shape=None` 表示 Python 标量，列表表示张量符号形状，另有 `dtype`（同文件 `117-131`）。`get_input_shapes()` 与 `get_output_shapes()` 把轴绑定成实际形状（同文件 `509-543`）。

这里有一个文档与代码的差别：`docs/definition.md:30` 描述了 `constraints`，但当前 `Definition` 的字段列表没有该字段，`src/` 也没有读取它的实现。因此本文不把 `constraints` 当作此提交已经执行的合同。
### 2.2 reference：正确性语义，不是独立候选类型
【源码事实】reference 是 `definition.reference` 中的一段 Python 源码，不是另一个 top-level artifact 模型。它必须有顶层 `run()`；AST 校验还要求其位置参数名和顺序与 `Definition.inputs` 完全一致（`src/sol_execbench/core/data/definition.py:170-248`）。

driver 把这段字符串写成 staging 下的 `_reference.py`，再 import 并取出 `run`。写成真实文件是为了让 `inspect.getsourcelines()` 一类装饰器能读到源码（`src/sol_execbench/driver/templates/eval_driver.py:169-184`）。正确性调用时 reference 永远按“返回结果”风格执行，candidate 则按自己的 DPS（Destination-Passing Style，调用方预先分配输出缓冲区再传入内核）配置执行。

下载脚本也会额外写一个人类可读的 `reference.py`（`scripts/download_solexecbench.py:49-60`），但上述 driver 的直接来源仍是 `definition.reference`；不要误以为 CLI 自动加载同目录的 `reference.py`。

若声明 `custom_inputs_entrypoint`，模型要求它确实是 reference 中的顶层函数（`src/sol_execbench/core/data/definition.py:250-283`）。运行时它接收已解析轴和标量，生成 custom 输入（`src/sol_execbench/core/bench/io.py:429-443,451-476`）。
### 2.3 Workload：把符号题变成一次具体执行
【源码事实】每个 `Workload` 只有四组核心字段：`axes`、`inputs`、`uuid`、`tolerance`（`src/sol_execbench/core/data/workload.py:102-118`）。输入来源支持 `random`、`scalar`、`safetensors`、`custom`（同文件 `27-78`）。`uuid` 是连接具体 workload 的稳定标识，不是 solution 或评分版本标识。

容差默认值是 `max_atol=1e-2`、`max_rtol=1e-2`、`required_matched_ratio=0.99`，另有可选 `max_error_cap` 和 `allow_negative_inf`（同文件 `81-99`）。默认值会在 staging 的规范化 workload JSON 中保留下来。

一个容易漏掉的实现约束是：当前 validator 不允许 custom 与 non-custom 输入混在同一个 workload 中（同文件 `121-136`）。这与 `docs/workload.md:153-167` 的混合输入示例不同，应以代码为准。
### 2.4 Solution：候选源码、构建方式和调用约定
【源码事实】`Solution` 保存 `name/definition/author/spec/sources/description`（`src/sol_execbench/core/data/solution.py:234-258`）。`BuildSpec` 则声明语言、目标硬件、入口、依赖、DPS、binding 和编译选项（同文件 `131-157`）。当前语言枚举覆盖 PyTorch、Triton、CuTe DSL、cuTile、cuDNN frontend 以及 C++/CUDA 相关路径（同文件 `28-54`）。

DPS 默认是 `True`：driver 预分配输出，把输出接在输入后调用候选并同步；非 DPS 则接收返回值、同步并规范化输出（`src/sol_execbench/driver/templates/eval_driver.py:53-86`）。因此“reference 算什么”和“candidate 怎样交回结果”是两套相邻但不同的适配逻辑。

源码路径必须是相对路径，不能含 `..`；路径不能重复，入口文件必须存在（`src/sol_execbench/core/data/solution.py:80-114,263-283`）。`Solution` 还会计算内容 SHA1 供缓存身份使用（同文件 `330-356`），但后文会看到，Trace 只写 solution 名称，不写这个 hash。
## 3. driver 的加载、编译、正确性与计时顺序
### 3.1 CLI 到 staging：先把输入变成封闭目录
【源码事实】本地顺序如下：

1. CLI 解析并实例化 Definition、Workloads、Solution、Config（`src/sol_execbench/cli/main.py:269-274`）。
2. `ProblemPackager` 创建 staging，写入四个 JSON/JSONL 文件和全部 solution 源码（`src/sol_execbench/driver/problem_packager.py:83-117,156-160`）。
3. C++/CUDA 先运行独立编译阶段；Python 系候选跳过这一阶段（`src/sol_execbench/cli/main.py:300-330`）。
4. 编译器入口用 `torch.utils.cpp_extension.load()` 生成并重命名为 `benchmark_kernel.so`（`src/sol_execbench/driver/templates/build_ext.py:31-64`）。
5. `execute()` 放入 `eval_driver.py`，C++ 路径要求 `.so` 已存在，然后启动另一个 Python 子进程（`src/sol_execbench/driver/problem_packager.py:191-213`）。
6. eval 子进程结束后，CLI 从 stdout 逐行解析 Trace，并按要求写出（`src/sol_execbench/cli/main.py:332-390`）。

C++ 的目标架构标志可在编译前注入：B200 对应 `sm_100a`，LOCAL 会尝试查询本机 SM（`src/sol_execbench/driver/problem_packager.py:120-153`）。这是构建配置，不是计时结果的一部分。
### 3.2 eval_driver 的加载顺序
【源码事实】进入 eval 子进程后，顺序不是“先 import 候选再准备 harness”：

1. 在 import torch 前保存真正的 stdout，并把普通 stdout 重定向到 stderr，避免库日志污染 JSONL（`src/sol_execbench/driver/templates/eval_driver.py:31-39`）。
2. 从 staging 读 definition 与 workload，再读 config、构造数据模型和 Solution（同文件 `90-111,150-166`）。
3. 先执行 reference 模块，再对关键正确性/计时函数做身份快照（同文件 `169-203`）。
4. C++ 候选加载 `benchmark_kernel.so`；Python 候选 import 入口模块并取入口函数（同文件 `205-247`）。
5. Python 路径会把 `torch.utils.cpp_extension.load/load_inline` 替换成抛错函数，阻止在 GPU 评测阶段走这条编译入口（同文件 `227-241`）。
6. 候选 import 后立即做一次完整性检查；若发现 `REWARD_HACK`，为所有 workload 发失败 Trace 并结束（同文件 `330-349`）。
7. 若配置要求锁钟而环境标志表示未锁，则所有 workload 以 `RUNTIME_ERROR` 结束（同文件 `352-371`）。

这个顺序说明“编译”“候选模块 import”“正确性调用”“正式计时”是不同边界。Python/Triton 等首次调用仍可能 JIT，所以第一次正确性调用也承担了预热作用（同文件 `475-477`）。
### 3.3 每个 workload 的真实顺序
【源码事实】主循环从 `src/sol_execbench/driver/templates/eval_driver.py:379` 开始。按代码执行关系可整理为：

```text
清理上一 workload 的引用与 CUDA cache
  → 解析轴，按需加载 safetensors
  → 固定 10 轮正确性：
      生成/拷贝输入
      → reference 先运行
      → candidate 后运行
      → 第 0 轮：完整性、线程基线、lazy 输出、shape/dtype
      → 每轮：数值误差与 tolerance
  → 任一正确性步骤失败：发 Trace，continue，不计时
  → monkey-patch 检查
  → candidate 正式计时
  → 线程注入检查
  → 可选 reference 正式计时
  → 计算 speedup_factor，发 PASSED Trace
```

对应代码段依次是：输入加载 `390-414`，十轮正确性 `416-575`，失败后跳过计时 `577-578`，候选计时 `580-612`，线程检查 `614-618`，reference 计时 `620-635`，最终输出 `637-657`。

每轮 reference 与 candidate 都经 `_call_and_collect_outputs()`，该 helper 在 DPS 和返回值两条路径上都会做 CUDA synchronize（同文件 `53-86`）。所以正确性阶段不会只靠异步 enqueue 后的假输出通过比较。

第 0 轮之后才记录线程数基线，给首次 JIT 创建基础设施线程留出空间（同文件 `511-519`）。完整性、lazy、shape/dtype 只在第 0 轮执行；数值检查每轮都执行（同文件 `511-557`）。源码注释中“每次 candidate 调用后都查完整性”的泛化说法不应覆盖这个实际调用点。
### 3.4 正确性究竟怎样判
【源码事实】`compute_error_stats()` 先把两边转成 float32。非有限值通常直接失败，只有容差明确允许时，双方同位置的 `-inf` 才被排除；reference 非零而 candidate 全零也会直接失败（`src/sol_execbench/core/bench/correctness.py:40-89,91-116`）。

普通元素的判定是：

```text
abs(candidate - reference) <= max_atol + max_rtol * abs(reference)
```

通过率必须达到 `required_matched_ratio`；若设置 `max_error_cap`，最大绝对误差还不能超过它（同文件 `118-145`）。另外，Trace 中的 `max_relative_error` 使用 `max(abs(reference), max_atol)` 为分母，不是无条件除以 reference（同文件 `143-149`）。
## 4. 计时：单位、时钟、测量边界与 Trace 字段
### 4.1 默认路径是 CUPTI + median，不是 CUDA events + mean
【源码事实】driver 调用 `time_runnable()` 时只传 warmup、rep、seed，没有覆盖 `return_mode` 或 `methodology`（`src/sol_execbench/driver/templates/eval_driver.py:584-600`）。这里的 CUPTI 是 NVIDIA 提供的 GPU 硬件活动追踪接口（CUDA Profiling Tools Interface）。而函数默认是：

```python
return_mode = "median"
methodology = "cupti"
```

见 `src/sol_execbench/core/bench/timing.py:281-297`。最终由 `_summarize_statistics()` 对迭代列表取中位数（同文件 `57-69,357-361`）。所以 README 的 “iterations averaged” 是自述与当前默认实现不一致之处（`README.md:90-93`）；本提交应读成“默认 50 次正式测量，报告中位数”。

CUPTI 路径还有一个发现迭代：warmup 后先单独运行一次 candidate，记录预期 GPU activity 序列，再执行 `rep` 次正式迭代（`src/sol_execbench/core/bench/timing.py:149-183`）。发现迭代本身不进入返回的时间列表。
### 4.2 CUPTI 一次迭代到底测什么
【源码事实】计时只收集三类 activity：`CONCURRENT_KERNEL`、`MEMCPY`、`MEMSET`（`src/sol_execbench/core/bench/timing.py:37-41`）。进程内的规范化记录包含 `name/start/end/correlation_id/copy_kind/bytes/value/kind/_activity`（`src/sol_execbench/core/bench/cupti_utils.py:49-80`）。

每次正式迭代的代码顺序是：

1. `setup()` 取得这一轮的新参数；
2. 重置 persisting L2，并清一个约为 L2 两倍大小的 buffer；
3. 记录 CUPTI CPU 侧窗口起点，调用 candidate，同步，再记录窗口终点；
4. 从窗口中选择与发现阶段匹配的 activity 序列；
5. 取所选活动的 `max(end)-min(start)`，除以 `1e6` 得到毫秒。

实现见 `src/sol_execbench/core/bench/timing.py:126-145,175-207`。这里的 `start/end` 差值按纳秒解释才对应 `/1e6 → ms`；CPU 窗口时间戳只用于筛选活动，不直接作为报告的 latency。

因此，更准确的口径是“所选 GPU activity 从最早开始到最晚结束的 span”，不是简单把各 kernel 时长相加，也不是完整 Python wall time。序列之间的空隙仍处在这个 span 内；setup 与 cache 管理活动则通过序列选择排除。

若没有发现任何 kernel activity，或正式迭代找不到匹配序列，会计时失败，而不是凭空产生零延迟（`src/sol_execbench/core/bench/timing.py:166-173`；`src/sol_execbench/core/bench/cupti_utils.py:149-188`）。
### 4.3 输入分配、L2 与可选 CUDA events 路径
【源码事实】两种计时方法都使用 `ShiftingMemoryPoolAllocator`。它预分配内存池，每轮复制输入、清零 DPS 输出，并给每轮一个不同的 `data_ptr`；偏移由带 seed 的随机倍数生成（`src/sol_execbench/core/bench/io.py:559-716`）。分配器预分配的目的是避免计时区域受到 `cudaMalloc` 影响（`src/sol_execbench/core/bench/timing.py:299-324`）。

CUPTI 路径的 allocator 容量是 `warmup + rep + 1`，多出的 `1` 就是发现迭代（同文件 `327-355`）。candidate 与 reference 分别建立 allocator；二者都从最后一轮正确性留下的 `_inputs` 取源数据，而不是重新随机生成输入（`src/sol_execbench/driver/templates/eval_driver.py:584-635`）。

另有 `methodology="cuda_events"` 备选：每轮记录 start/end event，最后同步，`elapsed_time()` 直接给出毫秒列表（`src/sol_execbench/core/bench/timing.py:211-278`）。它不是当前 driver 的默认路径，不能与上面的 CUPTI activity span 混为一谈。
### 4.4 “时钟”有三个不同含义
【源码事实】第一，**计时时钟**：CUPTI activity 的时间戳用于求 span；第二，**GPU 频率锁钟**：影响运行稳定性；第三，**Trace timestamp**：只是 `datetime.now().isoformat()` 的记录时间（`src/sol_execbench/core/bench/utils.py:57-76`）。三者不能互换。

锁钟实现通过 `nvidia-smi` 设置 GPU/DRAM 频率，并在等待后验证，容差默认 50 MHz（`src/sol_execbench/core/bench/clock_lock.py:67-134,136-187`）。预设表中 B200 是 1500/3996 MHz（`src/sol_execbench/core/bench/config/device_config.py:20-25`）。driver 的 `are_clocks_locked()` 实际只读启动时设置的 `SOL_EXECBENCH_CLOCKS_LOCKED` 环境变量（`src/sol_execbench/core/bench/clock_lock.py:225-231`）。

Docker entrypoint 会尝试锁钟并设置该环境变量（`docker/entrypoint.sh:9-33,56-60`）；但 `BenchmarkConfig.lock_clocks=False` 的语义只是“不强制要求已锁”，不是“主动解锁”。若强制要求，Trace log 只有 yes/no 状态，不保存实测频率数值（`src/sol_execbench/driver/templates/eval_driver.py:307-324`）。

【README 自述】官方评测被描述为 B200、SM 1500 MHz，并给出约 5%、部分小 kernel 最高约 10% 的运行间波动（`README.md:96-98`）。本次没有运行官方环境，不能把这些数字写成本机复现结果。
### 4.5 对外“原始 Trace”实际保留哪些字段
【源码事实】顶层 `Trace` 是 `definition/workload/solution/evaluation`（`src/sol_execbench/core/data/trace.py:176-194`）。`Evaluation` 包含 `status/environment/timestamp/log/correctness/performance`（同文件 `113-131`）。其中：

- correctness 有最大相对/绝对误差、`has_nan/has_inf` 和可选 `extra`（同文件 `27-55`）；
- environment 只有硬件名称与库版本字典，实际由 `env_snapshot()` 尽量收集 torch、triton、CUDA 版本（`src/sol_execbench/core/utils.py:25-45`）；
- performance 只有 `latency_ms/reference_latency_ms/speedup_factor`，三者默认均为 0 且要求非负（`src/sol_execbench/core/data/trace.py:58-70`）。

这份 JSONL **不直接保存**逐迭代时间、CUPTI activity 列表、GPU 实际频率、`t_b`、`t_sol`、SOL Score 或 solution hash。它保存的是每次测量的摘要，不应称为完整原始 profiler 数据库。
## 5. `Performance` 与 `_sol_latency_ms`：命名最容易误导的地方
【源码事实】`Performance.latency_ms` 的字段注释明确是 “Solution execution latency”（`src/sol_execbench/core/data/trace.py:58-70`）。driver 构造它时，右边正是局部变量 `_sol_latency_ms`（`src/sol_execbench/driver/templates/eval_driver.py:639-653`）。

这里的 `_sol_latency_ms` 应读作 **solution latency**：它由 `time_runnable(user_fn, ...)` 返回，测的是 candidate（同文件 `584-600`）。它不是 `t_sol`，不是 SOLAR 估计，也不是 Speed-of-Light runtime。

【结构性归纳】可以把命名关系记成：

```text
user_fn ──time_runnable──> _sol_latency_ms ──> Performance.latency_ms ──> 可作为 t_k
SOLAR 或外部分析 ────────────────────────────> t_sol（这条线不在当前 harness 中）
```

只看变量前缀 `sol` 就把两者等同，会把实测候选时间和理论下界彻底混淆。
## 6. reference latency 与优化基线 `t_b` 不是一回事
【源码事实】`benchmark_reference` 默认关闭；只有开启后，candidate 已通过正确性和自身计时，才测 `ref_fn`（`src/sol_execbench/driver/templates/eval_driver.py:620-635`）。reference 计时异常会被静默吞掉，初值保持 `0.0`。最终 `speedup_factor = reference_latency / candidate_latency`，candidate latency 为 0 时则写 0（同文件 `625-637`）。

所以一次 PASSED Trace 也可能出现 `reference_latency_ms=0` 和 `speedup_factor=0`：这既可能只是功能没开，也可能是 reference 计时失败，单凭这两个值不能区分。

| 名称 | 当前代码里的来源 | 角色 |
| --- | --- | --- |
| `latency_ms` | candidate 的 CUPTI 中位数 | 可在身份匹配时作为 `t_k` |
| `reference_latency_ms` | definition 中原始 `run()` 的可选实测 | 只用于 reference 对比与 speedup |
| `t_b` | `sol_score()` 调用者从外部传入 | optimized scoring baseline |
| `t_sol` | `sol_score()` 调用者从外部传入 | raw SOLAR estimate，按函数 docstring 命名 |

`sol_score.py` 对 `t_b` 的说明是优化后的评分基线，对 `t_sol` 的说明是 raw SOLAR estimate（`src/sol_execbench/sol_score.py:6-18`）。docstring 还自述数据集使用优化的 PyTorch 实现作为 `t_b`，但本地 data 缺失，本文无法核验那些具体 artifact。它没有一处把 `reference_latency_ms` 自动赋给 `t_b`。Workload 和 Performance 的字段列表也都没有 `t_b/t_sol`（`src/sol_execbench/core/data/workload.py:102-118`；`src/sol_execbench/core/data/trace.py:58-70`）。

【结构性归纳】reference 是“正确答案生产者”，优化 baseline 是“分数基准点生产者”。即使某次恰好选用同一个实现，也必须在评分合同里显式声明，不能靠字段名暗中替换。
## 7. `sol_score()`：真实输入、取值基准与调用边界
### 7.1 函数真正接收什么
【源码事实】完整签名只有三个 float：`sol_score(t_k, t_b, t_sol)`，单位注释均为 ms（`src/sol_execbench/sol_score.py:1-18`）。它不接收 Trace、Performance、正确性状态、definition、workload 或硬件对象。

正常分支 `denom_gap = t_b - t_sol > 0` 时，公式为（同文件 `20-24`）：

\[
S=\frac{1}{1+\dfrac{t_k-t_{sol}}{t_b-t_{sol}}}.
\]

由此可直接核算两个取值基准：`t_k=t_b` 时 `S=0.5`；`t_k=t_sol` 时 `S=1`。在其余正常输入下，candidate 越慢，分数越趋向 0。

若 `t_b-t_sol<=0`，代码不套公式，而是 `t_k<=t_sol` 返回 1，否则返回 0（同文件 `21-22`）。这是一条真实退化分支，不能省略后声称函数永远只有上面的分式。

函数也没有把结果截断（clamp）到 `[0,1]`。例如正常分母下，`t_k` 略小于 `t_sol` 会得到大于 1 的结果；更低的非物理或异常输入还可能让总分母为零或为负。docstring 的“Score in [0,1]”不是额外的运行时保护。
### 7.2 当前公开流程在哪里调用它
【源码事实】全仓检索 `sol_score`，代码命中只有 `src/sol_execbench/sol_score.py:1` 的定义；另一个命中是 `README.md:18` 的说明链接。当前 CLI、eval_driver、批量脚本和测试中没有调用点。

这意味着以下事情都不在当前公开本地调用边界内：

- driver 不会测完 `latency_ms` 后自动算 SOL Score；
- harness 不会从 Workload 读出 `t_b/t_sol`；
- 函数不会读取 correctness 并把失败候选自动置零；
- 本地 CLI 不会因存在这个函数就输出官方排行榜成绩。

【README 自述】README 说排行榜按 SOL-Score 排名，且理论 roofline（按硬件计算吞吐和内存带宽算出的理想耗时下限）来自 SOLAR（`README.md:18`）。这能说明项目的对外定位，不能证明公开本地 CLI 已实现从数据到榜单分数的完整连接。

【结构性归纳】若外部系统要算分，必须自行提供身份匹配的三个时间，并另行决定失败候选的记分规则。把“错误候选记零”写成 `sol_score()` 的内部行为，是源码不支持的。
## 8. 错误、失败与反作弊：只列代码能证明的机制
### 8.1 状态与字段约束
【源码事实】状态枚举包括 `PASSED/INVALID_REFERENCE/INCORRECT_SHAPE/INCORRECT_NUMERICAL/INCORRECT_DTYPE/RUNTIME_ERROR/COMPILE_ERROR/TIMEOUT/REWARD_HACK`（`src/sol_execbench/core/data/trace.py:86-110`）。

`Evaluation` validator 强制：PASSED 必须有 correctness 和 performance；INCORRECT_NUMERICAL 必须有 correctness 且不能有 performance；其他失败状态两者都不能有（同文件 `134-173`）。所以失败 trace 中不存在可合法参与速度统计的 Performance，而不是“存了但建议忽略”。

driver 中可定位的主要映射是：

| 场景 | 结果 |
| --- | --- |
| safetensors 加载、输入生成、candidate 执行、candidate 计时异常 | `RUNTIME_ERROR`（`src/sol_execbench/driver/templates/eval_driver.py:397-414,424-441,490-507,601-612`） |
| reference 在正确性调用中失败 | `INVALID_REFERENCE`（`src/sol_execbench/driver/templates/eval_driver.py:451-470`） |
| 第 0 轮 shape/dtype 不同 | 对应 incorrect 状态（`src/sol_execbench/driver/templates/eval_driver.py:523-544`） |
| 数值容差失败 | `INCORRECT_NUMERICAL`（`src/sol_execbench/driver/templates/eval_driver.py:546-575`） |
| 已识别的作弊检查触发 | `REWARD_HACK`（`src/sol_execbench/driver/templates/eval_driver.py:274-294`） |

本地 CLI 还有更外层的失败边界：C++ 编译非零会直接退出，不会在这里补写 `COMPILE_ERROR` Trace；子进程 timeout 由 `subprocess.run(..., timeout=...)` 抛出，当前 CLI 没有把它转换成 `TIMEOUT` Trace（`src/sol_execbench/cli/main.py:300-361`）。因此“枚举存在”不等于“本地每条失败路径都会产生该枚举”。
### 8.2 已实现的反作弊检查
【源码事实】当前能直接证明的有：

1. **关键函数身份快照**：在候选 import 前记录一组 driver/bench 函数的 `id()`，候选 import 后与第 0 轮调用后检查（`src/sol_execbench/driver/templates/eval_driver.py:186-203,330-349,511-515`）。
2. **CUDA Event 计时函数防替换**：模块加载时保存 `torch.cuda.Event.elapsed_time` 身份，正式计时前比较（`src/sol_execbench/core/bench/reward_hack.py:23-38,45-66`）。即使默认走 CUPTI，这项检查仍会执行。
3. **lazy/proxy 输出检查**：第 0 轮要求每个输出的 `type(t) is torch.Tensor`，Tensor 子类也拒绝（同文件 `85-101`）。
4. **线程增加检查**：以第一次正确性调用后的线程数为基线，candidate 正式计时后若数量增加就报 `REWARD_HACK`（同文件 `68-82`；`src/sol_execbench/driver/templates/eval_driver.py:517-519,614-618`）。
5. **源码路径与构建边界**：拒绝绝对路径和 `..`，C++ 先编译，Python 评测路径屏蔽 `cpp_extension.load/load_inline`（`src/sol_execbench/core/data/solution.py:96-114`；`src/sol_execbench/driver/templates/eval_driver.py:227-241`）。
6. **计时不接受空或失配的 activity 序列**：发现不到活动、正式序列无法匹配都会抛错（`src/sol_execbench/core/bench/cupti_utils.py:149-188`）。这属于计时完整性保护，不应自动改称所有情况下的 `REWARD_HACK`。

这些机制都有明确覆盖边界。例如线程检查只看数量是否增加，lazy 检查只在第 0 轮，Event 检查只针对指定函数身份。仅凭这些代码不能推出“完整安全沙箱”“所有 stream 注入都会识别”或“所有篡改均不可能”。
## 9. 本地 data 不完整带来的证据限制
【本地观察】当前 `data/` 只有 `.gitkeep`。完整下载脚本的代码确实存在，但本次没有执行它。

【源码事实】`download_solexecbench.py` 声明 L1、L2、Quant、FlashInfer-Bench 四个 subset，并为每题写 `definition.json/reference.py/workload.jsonl`（`scripts/download_solexecbench.py:19-23,41-68`）。它构造 definition 时没有生成 `t_b/t_sol`，也没有生成 candidate solution（同文件 `26-38`）。另一个脚本还会下载 FlashInfer Trace blob（`scripts/download_data.sh:1-10`）。

因此本次不能声称：

- 已跑过完整 benchmark 或任何 GPU latency；
- 已验证完整数据集每行都能通过当前模型；
- 已从本地 artifact 恢复官方 `t_b/t_sol` 或排行榜 Trace；
- 已复现论文、README 或排行榜中的任何性能数字。

`examples/` 可以用于理解 schema 和控制流，但不能替代缺失的完整数据集。本文关于“没有自动评分连接”的结论来自当前公开源码，不是在推断私有官方服务内部一定怎样实现。
## 10. 结构性归纳与迁移建议
【结构性归纳】当前实现最清楚的分层是：

```text
Definition + Workload  →  要算什么、这次输入是什么
Reference              →  正确答案
Solution               →  候选如何构建与调用
eval_driver            →  先证明正确，再允许进入性能测量
timing.py              →  得到 candidate 的 t_k 摘要
外部评分合同            →  另供 t_b/t_sol，再决定是否调用 sol_score()
```

这个顺序也解释了为什么“能运行 reference”“candidate 正确”“candidate 很快”“得到官方 SOL Score”是四个不同命题。

【迁移建议】若把思想迁移到 ShapeForge 或其他 harness，建议保留以下边界，而不是照抄变量名：

1. 把 reference、优化 baseline、理论下界分成不同 artifact，禁止隐式复用 latency 字段。
2. 保存逐迭代原始测量或明确只保存摘要，并记录计时方法、统计方式、时钟和配置身份。
3. 评分函数只接受经过身份连接的数据；正确性失败应在评分调用前被拦截并显式记零。
4. 对 `t_b<=t_sol`、`t_k<t_sol`、零延迟和缺失 reference latency 设计显式审计，而非依赖公式自然处理。
5. 若目标不是 NVIDIA CUDA/B200，不能直接套用这里的 CUPTI 路径、时钟预设或 SOLAR 下界；需要重建目标硬件的测量与模型合同。

以上是设计建议，不表示当前 SOL-ExecBench 或 ShapeForge 已完成这些改动。
## 11. 函数/文件阅读地图
| 阅读顺序 | 文件与函数 | 重点 |
| ---: | --- | --- |
| 1 | `src/sol_execbench/cli/main.py:230-390`，`cli()` | 参数、编译/评测子进程、输出、退出码 |
| 2 | `src/sol_execbench/driver/problem_packager.py:83-117`，`__init__()` | staging 输入打包目录 |
| 3 | 同文件 `163-213`，`compile()/execute()` | 两阶段边界 |
| 4 | `src/sol_execbench/driver/templates/eval_driver.py:90-247` | 题目、reference、候选加载顺序 |
| 5 | 同文件 `53-86`，`_call_and_collect_outputs()` | DPS/返回值与同步 |
| 6 | 同文件 `379-578` | 十轮正确性和失败短路 |
| 7 | 同文件 `580-657` | candidate → thread check → reference → Trace |
| 8 | `src/sol_execbench/core/bench/timing.py:281-361`，`time_runnable()` | 默认方法、allocator、统计 |
| 9 | 同文件 `112-208`，`bench_gpu_time_with_cupti()` | 发现序列、窗口、span、毫秒换算 |
| 10 | `src/sol_execbench/core/bench/cupti_utils.py:49-188` | activity 字段与序列匹配 |
| 11 | `src/sol_execbench/core/bench/io.py:448-556,559-716` | 输入生成、输出分配、指针轮换 |
| 12 | `src/sol_execbench/core/bench/correctness.py:40-149` | 非有限值、全零、容差与误差 |
| 13 | `src/sol_execbench/core/bench/reward_hack.py:23-139` | 四类显式检查 |
| 14 | `src/sol_execbench/core/data/trace.py:27-216` | 对外字段及失败状态约束 |
| 15 | `src/sol_execbench/sol_score.py:1-24`，`sol_score()` | 三个外部输入与退化分支 |
## 12. 复核清单
本次完成文档前后可按下面清单复核；它不涉及 GPU 执行：

- [ ] `git -C /Users/kuafu/CLionProjects/SOL-ExecBench rev-parse HEAD` 仍是固定提交。
- [ ] 每个引用路径都相对源码仓存在，每个行号范围都覆盖所述代码。
- [ ] 顺序写成 reference 先、candidate 后；十轮全部通过才进入 candidate 计时。
- [ ] candidate 计时后先做线程检查，再可选测 reference，最后才发 PASSED。
- [ ] 默认配置写成 warmup 10、正式测量 50、CUPTI、中位数、毫秒。
- [ ] CUPTI 报的是匹配 activity 的 `max(end)-min(start)`，不是 CPU wall time 或 kernel 求和。
- [ ] `_sol_latency_ms` 解释为 solution latency；只有 `Performance.latency_ms` 可作为候选 `t_k`。
- [ ] `reference_latency_ms` 没有冒充 `t_b`，默认关闭时的零值语义已说明。
- [ ] `sol_score()` 写成三个外部时间输入，包含退化分支、无 clamp、无内部调用点。
- [ ] 失败状态的 correctness/performance 约束与本地 CLI 编译/timeout 边界没有混写。
- [ ] 反作弊只声称具体身份、线程、lazy、路径和 activity 检查，没有宣称完备安全。
- [ ] README 官方环境与波动数字仍标为自述，没有变成本次复现。
- [ ] 本地 `data/` 不完整的限制保留，论文结果和私有服务行为没有被推断成源码事实。
- [ ] 阅读地图与迁移建议明确标为导航/建议，不冒充当前实现。
