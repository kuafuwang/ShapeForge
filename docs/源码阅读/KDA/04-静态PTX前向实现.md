# 静态 PTX 前向实现：从 Python 计划到 cubin launch

> 阅读对象：`kda-260927-kda`，提交 `f539baab8e46712eb03c88562fc9d9c4b0798aa3`。
> 引用方式：路径均相对于该源码仓库根目录，例如 `kda-cake-ptx/kda_ptx/api.py:27-58`。
> 工作边界：本次只读源码，没有安装依赖、运行 GPU、复现性能或正确性数字。四个 PTX 文件采用“入口符号 + 相关段落”的定位阅读，没有假装逐行读完数千至一万行汇编。

## 1. 先看全貌：这不是一个单独的 `.ptx` 文件在干活

这条路线可以分成四层：

1. **Python 公共接口**分配输出，准备可重复调用的 launch 对象；
2. **Python 调度器**把每条 `(sequence, head)` 递推链切成一个或多个工作片段，并安排到 CTA；
3. **C++ shim + TVM FFI**检查并绑定参数，准备 TMA 描述符，加载嵌入的 cubin 并发起 kernel；
4. **独立 Triton 回退**在没有 retained PTX 路由，或近似拆分的运行时检查失败时，逐 token 重算整条序列。

这里的“静态 PTX”是说仓库保留了已经生成的 PTX，再用 `ptxas` 汇编成 cubin；**不能仅凭这个名字推断其内部矩阵算法**。本文对 PTX 本身只讨论实际读到的入口、工作表读取、TMA fence、状态写出和 flag 同步等指令。

### 1.1 组件图

```mermaid
flowchart LR
    U[调用方] --> K[kernel.py 重导出 prepare 和 run]
    K --> A[api.py]
    A --> F[KDAForwardLaunch]
    F --> S[KDAPiecesLaunch<br/>准备调度与两套执行参数]
    S --> T[piece_table 和 cta_table<br/>设备 int32 工作表]
    S -->|存在 retained 模块| R[StaticPTXModule]
    S -->|无模块或动态检查失败| B[RecurrentLaunch<br/>逐 token Triton 回退]
    R --> P[PTX 9.2<br/>ptxas 汇编为 sm_103a cubin]
    P --> C[内容寻址的本地 cubin 缓存]
    C --> V[TVM FFI cpp.load_inline<br/>编译 C++ shim 并嵌入 cubin]
    V --> H[C++ Run<br/>检查参数 组 kargs 发起 launch]
    T --> H
    H --> D[B300 上的 retained PTX kernel]
```

根 README 说明，这一实现来自 `kda-for-kda` 的 `yahui-2.89x-ptx`，当前仓库相对来源的重要改动包括：预汇编并缓存 cubin、把 TMA 描述符表改为 prepared launch 持有、以及导出 `prepare`。这些属于 provenance/changes 对照，不是本次重新验证的结论（`README.md:119-153`）。

### 1.2 术语先用白话说清

| 术语 | 本文中的意思 |
| --- | --- |
| PTX | NVIDIA GPU 的中间汇编文本。这条路线保留生成的 `.ptx`，再用 `ptxas` 编成设备二进制；它不是 Python 调度代码。 |
| C++ shim / TVM FFI | shim 是夹在 Python 与设备内核之间的 C++ 适配层；TVM FFI 是这里使用的跨语言调用接口。二者负责参数检查、描述符准备和 launch，不负责推导调度计划。 |
| chain / 递推链 | 一个序列中的一个 head 从初态到末态的完整递推；它是调度的基本工作对象。 |
| piece / 工作片段 | chain 不拆时，一个 chain 就是一个 piece；拆分后，一个 chain 对应多个 piece。每片最终写成 `piece_table` 的 8 个 int32。 |
| work item | 本文与 piece 同义。Python 中没有名为 `WorkItem` 的类，实际就是表示一片工作的 list/tuple。 |
| CTA | 一个协作线程块。这里一个 CTA 可按 `cta_table` 连续执行多个 piece，不是“一片工作必须一次 launch”。 |
| LPT | 先把耗时模型中较长的工作放上去，再总是分给当前负载最轻的 CTA；全称 Longest Processing Time。 |
| TMA descriptor | 告诉硬件怎样从某个张量搬运数据的一块描述信息；C++ 类型为 `CUtensorMap`。 |
| cubin | 面向具体 GPU 架构的设备二进制。本实现由 PTX 经 `ptxas` 得到，不再让旧驱动直接 JIT 这份 PTX。 |
| handoff | 一个 piece 把 FP32 递推状态交给同链的后续 piece。单次 launch 内用 flag 等待；两次 launch 间靠 stream 顺序。 |
| fallback | 独立的逐 token Triton 递推，不是 retained PTX 内部的另一个分支。 |

## 2. 完整调用链：`run → prepare → KDAPiecesLaunch → PTX 或 fallback`

### 2.1 入口与对象关系

`kda-cake-ptx/kernel.py` 本身不实现计算，只从 `kda_ptx` 重导出 `prepare` 和 `run`；包的 `__init__.py` 还导出 `fwd`、`KDAForwardLaunch` 等接口（`kda-cake-ptx/kernel.py:17-24`，`kda-cake-ptx/kda_ptx/__init__.py:17-30`）。

主线如下：

1. **`run(*args)`**只是 `return prepare(*args)()`，所以每次直接调用 `run` 都会重新 prepare；想复用计划，应显式保存 `prepare` 返回的闭包（`kda-cake-ptx/kda_ptx/api.py:27-58`）。
2. **`api.prepare`**用 `torch.empty_like(q)` 分配输出，用 `torch.empty_like(initial_state)` 分配 FP32 final state，然后调用 `prepare_kda_forward`。它明确关闭近似拆分和 expected-norm 路径（`kda-cake-ptx/kda_ptx/api.py:27-47`）。
3. **`prepare_kda_forward`**在一维 `dt_bias` 时改成 `[H,128]`，必要时分配 `out`，再构造 `KDAForwardLaunch`（`kda-cake-ptx/kda_ptx/kda_fwd_fused.py:84-123`）。
4. **`KDAForwardLaunch.__init__`**调用 `prepare_fwd_pieces`，真正创建 `KDAPiecesLaunch`；它的 `launch()` 调用内部对象后返回 `(out, final_state)`（`kda-cake-ptx/kda_ptx/kda_fwd_fused.py:27-81`）。
5. **`KDAPiecesLaunch`**先构造一套独立的 fallback 参数，再做静态路由与调度。launch 时 `_module is None` 就走 fallback；有模块则发起静态 stream，近似窗口检查失败后再完整执行 fallback（`kda-cake-ptx/kda_ptx/scheduler.py:825-938`，`kda-cake-ptx/kda_ptx/scheduler.py:1380-1437`）。

`api.prepare` 返回的 `invoke(bound_g=None)` 会调用 `launch.launch(g=bound_g)`，因此闭包调用仍返回 `(out, final_state)`。这与内部 `KDAPiecesLaunch.launch()` 返回 `None` 是两层不同的约定（`kda-cake-ptx/kda_ptx/api.py:49-52`，`kda-cake-ptx/kda_ptx/kda_fwd_fused.py:79-81`）。

另有一个面向预分配缓冲区的 **`fwd`**：调用方传入 `out`、`lower_bound`，可选择 `initial_state/final_state` 和 `allow_approximate_split`，最后同样进入 `prepare_kda_forward`（`kda-cake-ptx/kda_ptx/api.py:61-96`）。因此，“可选 final state”的行为要看这个接口，不能直接套用总返回 final state 的 `run` 接口。

> 边界提醒：`api.prepare` 对 `initial_state` 直接做 `empty_like`，没有 `None` 分支；可选初态是 `fwd/prepare_kda_forward` 一侧的接口能力，不应据此推定最外层 `prepare/run` 也接受 `None`（`kda-cake-ptx/kda_ptx/api.py:27-32`）。

### 2.2 准备与执行时序

```mermaid
sequenceDiagram
    autonumber
    participant U as 调用方
    participant A as api.prepare/run
    participant F as KDAForwardLaunch
    participant S as KDAPiecesLaunch
    participant R as StaticPTXModule
    participant H as C++ shim
    participant D as PTX kernel
    participant B as Triton fallback

    U->>A: prepare(inputs) 或 run(inputs)
    A->>F: 分配输出并 prepare_kda_forward
    F->>S: prepare_fwd_pieces
    S->>S: 构造 fallback 参数 生成 piece/CTA 表 选择计划
    alt 存在静态模块
        S->>R: prepare 阶段 bind
        R->>H: tma_upload=1
        H->>H: 编码并异步上传描述符后 return 不启动 kernel
    end
    F-->>U: 保存 launch；run 则立即调用
    U->>F: launch() 或 invoke(bound_g)
    F->>S: launch(g)
    alt _module 为空
        S->>B: 完整逐 token 回退
    else 静态路径
        S->>R: launch(grid bindings)
        R->>H: tma_upload=0 按 arg_plan 传参
        H->>D: Launch 或 cluster LaunchEx
        alt 有近似 warmup 窗口且设备发布失败
            S->>S: event 同步并读 host-pinned verdict
            S->>B: 完整逐 token 回退覆盖输出
        end
    end
    F-->>U: (out final_state)
```

## 3. 调度器：先把工作表示清楚，再谈拆分与负载均衡

### 3.1 两张设备表装的是什么

调度器没有复杂的 WorkItem 类。`plan_pieces` 先构造 `(cost, row)`，按成本排序后只保留 `row`；实际写入设备的是形状为 `[piece 数, 8]` 的 int32 `piece_table`（`kda-cake-ptx/kda_ptx/scheduler.py:667-689`，`kda-cake-ptx/kda_ptx/scheduler.py:775-819`，`kda-cake-ptx/kda_ptx/scheduler.py:958-981`）。

为便于阅读，本文给 8 个位置起以下说明性名字；它们不是源码里的命名字段：

| 位置 | 说明性名字 | 由构造代码可见的含义 |
| ---: | --- | --- |
| 0 | `walk_start` | kernel 从哪个 token 开始走。未拆或首片等于序列起点；近似拆分的后续片会向前包含 warmup。 |
| 1 | `end` | 本片结束 token。 |
| 2 | `out_start` | 从哪个 token 开始属于本片正式输出；近似后续片中它晚于 `walk_start`。 |
| 3 | `seq_idx` | packed batch 中的序列编号。 |
| 4 | `use_init` | 初态来源标记。普通片为 0/1；单次 launch handoff 的 tail 被置为 2。 |
| 5 | `store_final` | 末态写出标记。普通片为 0/1；单次 launch handoff 的 head 被置为 2。 |
| 6 | `head` | head 编号。 |
| 7 | `flag_base` | handoff flag 区域的基址；普通未拆片为 0，拆分片按 `split_slot * 128` 分配。 |

普通未拆行直接是 `[bos, eos, bos, seq_idx, use_init, store_final, head, 0]`；近似后续行把 `walk_start` 向前移动，并且不重新读取 public initial state，只有最后一片写 public final state（`kda-cake-ptx/kda_ptx/scheduler.py:775-819`）。精确 inline handoff 则把 head/tail 的标记 2 和 `flag_base` 写入相应位置（`kda-cake-ptx/kda_ptx/scheduler.py:493-526`）。

第二张表是 **`cta_table`**，每 CTA 三个 int32：

```text
[row_start, row_count, total_chunks]
```

`pack_bins` 返回重排后的 piece 顺序和这张扁平表；grid 通常是 `len(cta_table)/3`。它的成本是 `ceil((end-walk_start)/32)`，另可给每片加 `job_overhead` 用于模型估计（`kda-cake-ptx/kda_ptx/scheduler.py:237-269`，`kda-cake-ptx/kda_ptx/scheduler.py:970-981`）。

PTX 相关段落也验证了这个外部 ABI，而不是只存在于 Python 注释中：kernel 用 `%ctaid.x * 3` 定位 CTA 三元组，读前两个值；随后按 `row_start + i`、每行 8 个 int32 读取 piece 行，包括偏移 `+24` 的 head 和 `+28` 的 flag 基址（`kda-cake-ptx/kda_ptx/shims/varlen_uniform_h64.ptx:1283-1290`，`kda-cake-ptx/kda_ptx/shims/varlen_uniform_h64.ptx:1378-1404`）。

### 3.2 不拆分是默认起点，拆分有三种不同含义

`K2_CHUNK=32`。调度先把每条链长度换算成 32-token chunk；这里的 chunk 是主机成本模型和切点单位，不应据此自行补写 PTX 内部算法（`kda-cake-ptx/kda_ptx/scheduler.py:43-52`，`kda-cake-ptx/kda_ptx/scheduler.py:689-701`）。

| 路线 | 何时出现 | chain 怎样拆开 | 状态怎样接续 | 精确性边界 |
| --- | --- | --- | --- | --- |
| 完整 stream | 默认计划的起点 | 不拆，一条 chain 一片 | 同一 CTA 内连续递推 | 不引入边界重建。 |
| 精确 inline handoff | `plan_exact_inline_split` 的模型认为值得 | 选若干最长 chain，在完整 chunk 切点分成 head+tail | head 写 FP32 状态并发布 flag；tail 等同代 flag 后读状态 | 源码注释要求与未拆 stream bitwise-identical；本文未运行验证。 |
| 精确两段 launch | `plan_exact_tail_split` 的模型认为值得 | 第一阶段包含未拆链和被拆链的 prefix，第二阶段只含被拆链的 tail | 第一阶段写 handoff buffer，第二阶段把它当初态；同 stream 顺序执行 | 原生 FP32 交接，无 inline spin flag。 |
| 近似动态拆分 | 仅 `allow_approximate_split=True` 且找到更优候选 | 2/3/4 均衡切分或不等长 sweep 切分 | 非首片从零态向前 warmup 一个 chunk，再进入正式输出 | 针对 benchmark `5e-2` 容差的专用近似，不是通用仿射递推证明；失败时完整 fallback。 |

精确 inline 的状态与 flag 协议见 `kda-cake-ptx/kda_ptx/scheduler.py:364-386`，两阶段 FP32 交接见 `kda-cake-ptx/kda_ptx/scheduler.py:535-568`。近似选项的限制由 `prepare_fwd_pieces` 的参数说明明确写出（`kda-cake-ptx/kda_ptx/scheduler.py:1493-1503`）。最外层 `run/prepare` 固定 `allow_approximate_split=False`，所以默认不会选择第四类（`kda-cake-ptx/kda_ptx/api.py:32-47`）。

### 3.3 长序列拆分和负载均衡怎样做

**近似候选搜索**只在 warm table 存在时展开。当前 `_one_chunk_warm_tables` 只给“至少两个完整 chunk”的序列建立切点表，所有可用切点的 warmup 都固定为一个 chunk（`kda-cake-ptx/kda_ptx/scheduler.py:159-166`）。候选包括：

- 从不拆分的空计划 `{}` 开始；
- 对选定数量的 chain 做 2、3、4 片的均衡切分，并尝试切点 jitter；
- 用 `_msweep_cuts` 在目标成本内做不等长切分；
- 以 `(LPT makespan, 总成本 area, piece 数)` 比较候选，拆分收益不足模型门槛就退回不拆分（`kda-cake-ptx/kda_ptx/scheduler.py:704-773`）。

这里的 makespan 是**以 32-token slot 表示的调度模型值**，不是本次测得的 kernel 时间。LPT 的实际装 bin 用最小堆：当前成本最大的 piece 先取出，放到当前总成本最低的 bin；bin 数最多为 SM 数，也不会超过 piece 数（`kda-cake-ptx/kda_ptx/scheduler.py:141-156`，`kda-cake-ptx/kda_ptx/scheduler.py:237-269`）。

**精确 inline**不是简单均分所有链。它按长度排序，只把前 `n_split` 条链拆成 head 和 tail，未选中的链保留 whole；成本模型还模拟“head 先、whole 其次、tail 最后”的 CTA 时间线以及 tail 等待。生成 CTA 顺序时也遵守这个次序，源码用它说明一波常驻 CTA 下 head 不等待、tail 最后执行的死锁避免理由（`kda-cake-ptx/kda_ptx/scheduler.py:272-315`，`kda-cake-ptx/kda_ptx/scheduler.py:440-533`）。

**精确 tail split**则枚举等长序列组中需要拆分的序列和 prefix chunk 数，分别计算两个阶段的 LPT span，并加入第二阶段的固定模型开销；收益不够就返回 `None`。对较短等长组还枚举前两条序列的不同切点，但 `seq_chunks<=64` 才做这项二次搜索，以限制主机准备成本（`kda-cake-ptx/kda_ptx/scheduler.py:571-664`）。

若 inline 和两阶段计划同时可行，调度器比较它们的模型 span，并为两阶段路线计入 phase tax，只保留一条（`kda-cake-ptx/kda_ptx/scheduler.py:997-1015`）。

### 3.4 手工计划与通用计划不是两套互斥实现

它们处于**同一个计划器**中：先识别非常具体的布局，命中时缩小搜索空间或替换装 bin 结果；不命中就走通用搜索。混合/均匀 varlen 的四个专用条件都要求 148 SM、所有行都读取初态并写出末态、head 集合和 token offsets 完全匹配（`kda-cake-ptx/kda_ptx/scheduler.py:393-438`）。

| 专用布局 | 固定的 `n_split` | 固定的 prefix chunk | 后续装 bin |
| --- | ---: | ---: | --- |
| mixed，H64，6 条指定长度序列 | 24 | 12 | 仍用通用 handoff 时间线模拟 |
| mixed，H96，同样的 6 条序列 | 64 | 4 | 额外改用 `_pack_mixed_h96_final_handoff` 的显式向量表 |
| uniform，H64，8×1024 | 72 | 16 | 仍用通用 handoff 时间线模拟 |
| uniform，H96，8×1024 | 56 | 11 | 仍用通用 handoff 时间线模拟 |

这些数字是**计划参数**，不是性能数据。通用分支则按 8 的步长搜索 `n_split`，并搜索合法 prefix；只有 mixed H96 进一步用硬编码装箱向量，并检查工作类型数量、bin 数和 173-slot 模型上界（`kda-cake-ptx/kda_ptx/scheduler.py:318-361`，`kda-cake-ptx/kda_ptx/scheduler.py:454-491`）。

两阶段计划器在 148 SM、需要 final state、H64/H96 且 offsets 是上述 mixed 或 uniform 布局时直接放弃，让这些专用 inline 计划优先；固定单序列不在这个排除条件里，仍由统一模型判断（`kda-cake-ptx/kda_ptx/scheduler.py:554-568`）。此外 mixed H96 在更严格条件全部满足时还会交换两段 CTA 行，属于专用物理顺序调整，不是通用调度规则（`kda-cake-ptx/kda_ptx/scheduler.py:1077-1102`）。

## 4. 四组 shim：工作负载、参数绑定与启动方式

### 4.1 先看运行时怎样选文件

`static_runtime.py` 是最终路由表。它不会因为文件存在就保证使用 PTX；若干 factory 会明确返回 `None`（`kda-cake-ptx/kda_ptx/static_runtime.py:199-230`）。

| shim 名 | 代码中的路由与 retained 样例 | block / 动态 shared memory | 启动方式 |
| --- | --- | --- | --- |
| `fixed_h64` | 固定 `[0,8192]`、H64、M64；JSON 样例为 64 片、138 CTA，含 final state。真正静态模块仅在 `split_major=True` 时返回。 | 1024 线程，221696 字节 | 普通 `kernel.Launch`。 |
| `fixed_h96` | 固定 `[0,8192]`、H96、含 final state 的专用 M128 final 路由；JSON 样例为 96 片、96 CTA。 | 1024 线程，232448 字节 | 普通 `kernel.Launch`。 |
| `varlen_uniform_h64` | `full_chunks=True` 且 `store_final_state=True` 的通用 M128 路由。JSON 保留的是 H64、8×1024、inline handoff 样例。 | 1024 线程，232448 字节 | 普通 `kernel.Launch`。 |
| `varlen_mixed_h64` | 两类来源：非 full chunk 且需存状态的通用 M128；或 mixed 专用 inline 的 cluster2 路由。JSON 保留的是 H64 mixed inline 样例。 | 1024 线程，232448 字节 | `LaunchEx`，cluster 为 `(2,1,1)`，调度策略为 SPREAD。 |

对应证据分别在 `kda-cake-ptx/kda_ptx/shims/fixed_h64.json:120-130`、`kda-cake-ptx/kda_ptx/shims/fixed_h96.json:124-134`、`kda-cake-ptx/kda_ptx/shims/varlen_uniform_h64.json:124-134`、`kda-cake-ptx/kda_ptx/shims/varlen_mixed_h64.json:124-134`，以及四个同名 `.cc` 的 launch 尾部：`kda-cake-ptx/kda_ptx/shims/fixed_h64.cc:450-456`、`kda-cake-ptx/kda_ptx/shims/fixed_h96.cc:454-460`、`kda-cake-ptx/kda_ptx/shims/varlen_uniform_h64.cc:454-460`、`kda-cake-ptx/kda_ptx/shims/varlen_mixed_h64.cc:457-503`。

**文件名中的 `h64` 不是运行时只接受 H64 的检查。**调度器静态候选统一允许 H64/H96，`compiled_stream_m128` 的选择条件只看 full chunk 和是否存状态，没有按 64/96 分文件（`kda-cake-ptx/kda_ptx/scheduler.py:913-922`，`kda-cake-ptx/kda_ptx/static_runtime.py:223-230`）。所以应把 JSON 中的 H64 理解为 retained 代表样例，而不是额外类型约束。

### 4.2 固定 H64 的专用条件比“形状相同”更窄

`use_fixed_h64_m64` 要求：没有 inline/tail 计划、未开近似拆分和 expected norm、存在 initial state、`lower_bound == -5.0`、H64、offsets 恰为 `[0,8192]` 且都是 full chunk。之后还需 public final state 存在、148 SM、初始 grid 为 `(64,1,1)`，才启用 `split_major`；`compiled_stream_m64_fixed_final` 也只有此时返回 `StaticPTXModule("fixed_h64")`（`kda-cake-ptx/kda_ptx/scheduler.py:1018-1028`，`kda-cake-ptx/kda_ptx/scheduler.py:1200-1209`，`kda-cake-ptx/kda_ptx/static_runtime.py:199-204`）。

split-major 重排按 value 维两半组织 64 个 CTA 行，在每半的 8 个实际行后插 5 个全零行，再复制成两半，最终 grid 为 138。全零三元组是空工作槽；这不是通用 LPT 产生的结果（`kda-cake-ptx/kda_ptx/scheduler.py:1200-1222`）。

固定 H96 有两个相邻条件：有 final state 时走 retained `fixed_h96`；无 final state 时虽然 scheduler 有 `use_fixed_h96_cluster8` 标记，但 `compiled_stream_m128_cluster8()` 当前恒为 `None`，因此没有 retained PTX 模块（`kda-cake-ptx/kda_ptx/scheduler.py:1029-1053`，`kda-cake-ptx/kda_ptx/scheduler.py:1223-1238`，`kda-cake-ptx/kda_ptx/static_runtime.py:207-212`）。

### 4.3 JSON 的 `arg_plan` 才是 Python 实际读取的参数顺序

`_load` 从 JSON 只取 `module_ident`、`arg_plan` 和 `entry` 来组织加载；`schedule/grid/bindings` 是 retained 样例记录，Python 并不拿它们覆盖本次 scheduler 的结果。C++ 中也另外硬编码了 kernel 名、block 和 shared memory（`kda-cake-ptx/kda_ptx/static_runtime.py:121-135`，`kda-cake-ptx/kda_ptx/shims/fixed_h64.cc:320-320`，`kda-cake-ptx/kda_ptx/shims/fixed_h64.cc:450-456`）。

四组参数布局的主体相同：

- q/k/v/g/beta/out 各有普通 pointer 参数和对应 TMA descriptor 参数；
- 另有 `A_log/dt_bias/piece_table/cta_table/initial_state/final_state`；
- 标量包括 `num_heads/scale/lower_bound/failure_addr/generation/detect_threshold_log2`；
- M128 shim 多一个 `handoff_flags_addr`；
- `tma_table/tma_upload/grid_*` 是 host shim 参数，不全部进入设备 kernel 的 `kargs`（`kda-cake-ptx/kda_ptx/shims/fixed_h64.json:1-123`，`kda-cake-ptx/kda_ptx/shims/fixed_h96.json:1-127`）。

C++ `Run` 用 `TensorView` 接收张量，检查 CUDA device、dtype、连续性和同卡约束，从 `TVMFFIEnvGetStream` 取当前 stream；普通张量通过 `data_ptr()` 变成 `void*`，标量转换成 kernel 所需宽度，最后按 ABI 顺序构造 `void* kargs[]`。`TVM_FFI_DLL_EXPORT_TYPED_FUNC(run, ...)` 把这个函数暴露给 Python 侧 TVM FFI（`kda-cake-ptx/kda_ptx/shims/fixed_h64.cc:320-405`，`kda-cake-ptx/kda_ptx/shims/fixed_h64.cc:450-461`）。

### 4.4 cluster2 的偶数 grid 修补

mixed shim 要求 `grid_x` 能被 2 整除。Python launch 前若发现奇数，就给 `cta_table` 追加 `[0,0,0]` 并把 gridX 加一；随后 C++ 用扩展 launch 设置 cluster dimension 和 spread policy（`kda-cake-ptx/kda_ptx/static_runtime.py:174-196`，`kda-cake-ptx/kda_ptx/shims/varlen_mixed_h64.cc:406-409`，`kda-cake-ptx/kda_ptx/shims/varlen_mixed_h64.cc:463-503`）。

## 5. `static_runtime`：版本检查、汇编缓存、模块加载与 launch

### 5.1 为什么先离线汇编成 cubin

四个 PTX 文件头部都实际写着 `.version 9.2` 和 `.target sm_103a`。例如 mixed PTX 的入口和 target 在 `kda-cake-ptx/kda_ptx/shims/varlen_mixed_h64.ptx:5-16`，其余三个也有相同头部（`kda-cake-ptx/kda_ptx/shims/fixed_h64.ptx:5-16`、`kda-cake-ptx/kda_ptx/shims/fixed_h96.ptx:5-16`、`kda-cake-ptx/kda_ptx/shims/varlen_uniform_h64.ptx:5-16`）。运行时常量相应固定为 `PTX_ARCH="sm_103a"`、`PTXAS_MIN_VERSION=(13,2)`（`kda-cake-ptx/kda_ptx/static_runtime.py:38-43`）。

`_ptxas()` 按以下顺序找可执行文件：

1. `KDA_PTXAS`；
2. `sys.path` 下的 `nvidia/cu13/bin/ptxas`，即 wheel 布局；
3. `CUDA_HOME` 或 `CUDA_PATH` 下的 `bin/ptxas`；
4. `PATH` 中的 `ptxas`，最后再看 `/usr/local/cuda/bin/ptxas`。

它执行 `ptxas --version`，用正则读取 `release X.Y`，只接受 `>=13.2`；候选不存在、不可执行或版本命令失败就继续找，全部失败则抛 `RuntimeError`（`kda-cake-ptx/kda_ptx/static_runtime.py:56-88`）。

### 5.2 缓存键与目录

`_cubin(name)` 先要求当前设备 capability 恰为 `(10,3)`，否则报“retained PTX targets sm_103a (B300)”错误。随后：

- 对 PTX 源文件全部字节做 SHA-256，取十六进制摘要前 16 位；
- 缓存目录取 `KDA_PTX_CACHE_DIR`，默认 `~/.cache/kda-ptx`；
- 文件名为：
  `name-digest-ptxas{major}.{minor}.sm_103a.cubin`；
- 缓存不存在时，以 `ptxas -arch=sm_103a -o <pid 临时文件> <PTX>` 汇编，再用 `Path.replace` 放到最终路径，最后读入 bytes（`kda-cake-ptx/kda_ptx/static_runtime.py:91-118`）。

因此缓存键包含 shim 名、PTX 内容摘要、ptxas 主次版本和架构；**不包含 ptxas patch 版本，也不包含 C++/JSON 内容**。代码使用按 PID 区分的临时文件，但没有额外实现跨进程锁，本文不进一步推断并发缓存一致性。

### 5.3 TVM FFI 与 driver module 的边界

`_load` 用 `functools.cache` 按 shim 名缓存加载结果。它读取 JSON 和 C++，调用：

```python
cpp.load_inline(
    f"best_ptx_{module_ident}",
    cpp_sources=source,
    embed_cubin={module_ident: _cubin(name)},
    extra_include_paths=[Triton 的 CUDA driver header 目录],
    extra_ldflags=["-lcuda"],
)
```

然后返回导出的 `run`、有序参数 key 和 TMA key（`kda-cake-ptx/kda_ptx/static_runtime.py:23-36`，`kda-cake-ptx/kda_ptx/static_runtime.py:46-53`，`kda-cake-ptx/kda_ptx/static_runtime.py:121-135`）。

C++ 顶部的 `TVM_FFI_EMBED_CUBIN(...)` 与这个 `module_ident` 对应。正常 launch 时，shim 通过 `EmbedCubinModule_...::Global()->mod.GetKernelWithMaxDynamicSharedMemory(...)` 取得 kernel，再调用 `kernel.Launch` 或 `LaunchEx`（`kda-cake-ptx/kda_ptx/shims/fixed_h64.cc:19-19`，`kda-cake-ptx/kda_ptx/shims/fixed_h64.cc:452-456`，`kda-cake-ptx/kda_ptx/shims/varlen_mixed_h64.cc:459-503`）。

换句话说，Python 没有直接调用 `cuModuleLoad`；**embedded cubin 的 driver module 获取和 kernel launch 由 TVM FFI 的 C++ launcher 封装**。TVM FFI 外部实现不在本次阅读范围内，本文不展开更细的 driver 初始化时机。

### 5.4 没有 retained 模块不等于环境错误被吞掉

fallback 是显式 `_module is None` 分支，不是 `try/except` 异常回退。B300 检查失败、找不到合格 ptxas、CUDA header 不可用、TVM/C++ 编译或 launch 检查失败都会按异常传播，并不会自动改走 Triton（`kda-cake-ptx/kda_ptx/static_runtime.py:46-118`，`kda-cake-ptx/kda_ptx/scheduler.py:1425-1437`）。

## 6. TMA descriptor table：谁拥有、何时上传、kernel 怎样看到

### 6.1 ownership 在 `StaticPTXModule` 实例

每个 `StaticPTXModule` 保存 `_tma_key` 和 `_tma_table`。一个 prepared `KDAPiecesLaunch` 可持有主模块和可选 tail 模块，所以可能各有一张表；`_load` 虽缓存进程级 FFI entry，但描述符表不是那张旧式进程全局表（`kda-cake-ptx/kda_ptx/static_runtime.py:121-150`，`kda-cake-ptx/kda_ptx/scheduler.py:1351-1358`）。

`bind` 按 JSON 中的 `tma_buffer` 顺序取六个张量，使用以下元组判断能否复用：

```text
(data_ptr, shape, stride, dtype)
```

只有 key 改变才新分配 `len(tma_keys)*128` 字节的 CUDA `uint8` 表，并以 `tma_upload=1` 调用 shim。prepare 的最后会对主模块和 tail 模块分别执行 `bind`，所以描述符编码/上传发生在计划阶段、CUDA Graph capture 之外（`kda-cake-ptx/kda_ptx/static_runtime.py:152-172`，`kda-cake-ptx/kda_ptx/scheduler.py:1351-1358`）。

### 6.2 upload call 不启动 kernel

C++ 为 q/k/v/g/beta/out 分别调用 `cuTensorMapEncodeTiled`，生成六个 `CUtensorMap`，再把表中相应 slot 的地址赋给 `p_*_tma`。当 `arg_tma_upload` 为真时，它调用 `UploadTmaTable` 后立即 `return`，不会走到 `kargs` 和 `kernel.Launch`（`kda-cake-ptx/kda_ptx/shims/fixed_h64.cc:107-141`，`kda-cake-ptx/kda_ptx/shims/fixed_h64.cc:414-447`）。

`UploadTmaTable` 做了两件关键事：

1. 用 `cuStreamIsCapturing` 检查当前 stream，捕获中直接报错；
2. 用 `cuMemcpyHtoDAsync` 把六个 host descriptor 复制到 prepared launch 持有的 device table（`kda-cake-ptx/kda_ptx/shims/fixed_h64.cc:76-109`）。

Python 在 upload 时统一传 `(2,1,1)` 作为占位 grid，只为通过包括 cluster2 偶数 grid 在内的 shim 检查；这条 upload call 本身不发起设备 kernel（`kda-cake-ptx/kda_ptx/static_runtime.py:164-172`）。

### 6.3 正常 launch 只传描述符指针，PTX 先 fence

正常 launch 设置 `tma_upload=0`，复用 `_tma_table`。C++ 不再编码/上传，而是把六个 slot 的地址放进 `kargs`；表本身仍由 Python 对象持有，避免 device buffer 提前释放（`kda-cake-ptx/kda_ptx/static_runtime.py:174-196`，`kda-cake-ptx/kda_ptx/shims/fixed_h64.cc:414-456`）。

四个 PTX 都在入口的 thread 0 分支对六个描述符执行真实 fence。例如 mixed PTX 从 param 1/3/5/7/9/16 取 q/k/v/g/beta/out 的 descriptor 指针，然后连续执行：

```ptx
fence.proxy.tensormap::generic.acquire.sys [%rd25], 128;
fence.proxy.tensormap::generic.acquire.sys [%rd26], 128;
// 其余四个描述符同样处理
```

见 `kda-cake-ptx/kda_ptx/shims/varlen_mixed_h64.ptx:61-90`。同样段落也实际存在于 `kda-cake-ptx/kda_ptx/shims/fixed_h64.ptx:64-90`、`kda-cake-ptx/kda_ptx/shims/fixed_h96.ptx:64-88`、`kda-cake-ptx/kda_ptx/shims/varlen_uniform_h64.ptx:64-87`。这与 README 所述“launch 只传表内指针，kernel 使用前 acquire descriptor”的改动相符（`README.md:141-150`）。

### 6.4 “launch 不做 H2D”有一个重要条件：TMA key 没变

`StaticPTXModule.launch` 每次仍先调用 `bind`；key 相同就立即返回，key 改变则会重新编码并异步上传。因此准确说法是：**绑定张量不变时，正常 launch 不做 descriptor H2D；换地址等 key 变化时会补上传，而且捕获中会被 C++ 拒绝**（`kda-cake-ptx/kda_ptx/static_runtime.py:152-196`）。这对下面的 `update_g` 尤其重要。

## 7. handoff、失败标记、CUDA Graph 与对象生命周期

### 7.1 单次 launch 的 FP32 handoff 与 release/acquire flag

inline 计划为每个被拆 chain 分配一个 slot，`flag_base=slot*128`，并创建 `n_split*128` 个 int32 flag。handoff state 绑定 `final_state.contiguous()` 的返回值；若调用方不要 public final state，则单独分配 `[N,H,128,128]` 的 FP32 buffer（`kda-cake-ptx/kda_ptx/scheduler.py:1055-1075`，`kda-cake-ptx/kda_ptx/scheduler.py:493-526`）。

在 PTX 中可以看到与 Python 注释一致的三个环节：

1. tail 对 `use_init==2` 的首个工作片，从 `handoff_flags_addr + flag_base` 读取标记，使用 `ld.acquire.gpu.global.b32`，不等当前 `generation` 就 `nanosleep` 后重试（`kda-cake-ptx/kda_ptx/shims/varlen_uniform_h64.ptx:1396-1420`）。
2. head 在末段把状态以 `st.global...v8.f32` 写出；这些实际指令说明交接缓冲是 FP32 数据，而非 BF16 staging（`kda-cake-ptx/kda_ptx/shims/varlen_uniform_h64.ptx:3120-3202`）。
3. 对 `store_final==2` 的片，kernel 用 `st.release.gpu.global.b32` 把当前 `generation` 发布到同一 flag 区域（`kda-cake-ptx/kda_ptx/shims/varlen_uniform_h64.ptx:3203-3210`）。

这里只确认同步协议和状态宽度；tensor-core 内部怎样算出状态，本文不展开。

### 7.2 近似拆分另有 host-pinned 失败标记

每次 `_stream_passes` 都递增 `_generation` 并把它传给主/尾 launch。近似检查失败时，PTX 对 `failure_addr` 执行 `st.volatile.global.b32`，写入当前 generation；实际指令可见 `kda-cake-ptx/kda_ptx/shims/varlen_mixed_h64.ptx:6216-6232` 和 `kda-cake-ptx/kda_ptx/shims/varlen_uniform_h64.ptx:5165-5180`。

host 侧 `failure_addr` 指向一个 pinned int32 标量。若本次计划有 warmup windows，launch 后记录并同步 CUDA event，再比较 host 标量是否等于本次 generation：不相等表示没有发布本次失败，相等则返回 `False`，由 `launch()` 调完整 fallback（`kda-cake-ptx/kda_ptx/scheduler.py:1337-1349`，`kda-cake-ptx/kda_ptx/scheduler.py:1392-1410`，`kda-cake-ptx/kda_ptx/scheduler.py:1425-1437`）。

**handoff flag 与 failure verdict 不是同一块内存，也不是同一个目的**：前者在同链 head/tail 间放行状态，后者向 host 报告近似 warmup 证明失败；二者都使用 generation 来区分调用轮次。

### 7.3 CUDA Graph：可准备的是稳定绑定，不是任意动态主机分支

- **TMA**：prepare 已上传描述符，capture 中禁止再次上传。因此固定地址的 prepared launch 可以把正常 launch 捕获；换成新 TMA 地址后需要重新 bind，不能把这步放到 capture 中（`kda-cake-ptx/kda_ptx/shims/fixed_h64.cc:87-109`，`kda-cake-ptx/kda_ptx/static_runtime.py:152-196`）。
- **handoff flag**：若当前 stream 正在 capture，`_stream_passes` 在 launch 前执行 `handoff_flags.zero_()`；这个设备清零操作可随捕获进入 graph，使重播使用捕获时的固定 generation 前先清 flag。普通非捕获调用不显式清零，而是靠每次 Python launch 递增 generation 区分新旧发布（`kda-cake-ptx/kda_ptx/scheduler.py:1392-1406`）。
- **近似窗口检查**：只要 `_windows` 非空，代码就包含 event synchronize、读取 host-pinned 值以及“是否 fallback”的 Python 分支。它不是纯 device-side 的固定 graph 节点序列；本文不声称这条路径可直接 capture/replay（`kda-cake-ptx/kda_ptx/scheduler.py:1407-1410`，`kda-cake-ptx/kda_ptx/scheduler.py:1425-1437`）。
- **直接 `run`**每次都会重新 prepare，不是可复用 graph 的正确替代；应区分 `run` 便捷调用与保存 prepared launch 的用法（`kda-cake-ptx/kda_ptx/api.py:55-58`）。

### 7.4 `update_g`、`revalidate`、`close`

`update_g(g)` 不重建 piece/CTA 计划，但要求新 g 的 shape/dtype 不变，并且是 contiguous CUDA tensor；随后同时更新 fallback、主阶段和可选尾阶段的 `g/g_tma` 绑定（`kda-cake-ptx/kda_ptx/scheduler.py:1360-1378`）。若新 g 地址改变，下一次静态 launch 会按 TMA key 重新上传 descriptor，所以“无需重建调度计划”不等于“任何情况下都没有 H2D，也不等于可在 capture 中换指针”。

`revalidate()` 在无静态模块时直接返回 `True`；有模块时重新执行一次完整 `_stream_passes`，会覆盖绑定的输出，并返回检查是否通过。它**不会自行调用 fallback**，fallback 是 `launch()` 在 `_stream_passes()` 为假时执行的（`kda-cake-ptx/kda_ptx/scheduler.py:1412-1437`）。

`close()` 是 no-op。注释明确说 FFI modules 进程常驻；它没有逐个释放 descriptor table 或卸载 driver module，资源生命周期主要由 Python 对象和进程级 FFI 缓存决定（`kda-cake-ptx/kda_ptx/scheduler.py:1439-1445`，`kda-cake-ptx/kda_ptx/static_runtime.py:121-135`）。

## 8. fallback：触发条件、逐 token 语义和 BF16 staging

### 8.1 触发条件要按准备、路由、运行时和错误分开看

| 类型 | 代码条件 | 行为 |
| --- | --- | --- |
| prepare 提前决定 | initial state 的最大绝对值非有限或 `>2^12`；注意等于 `2^12` 不触发此 guard | `_module=None`，schedule 标为 `state_guard_exact_recurrent_triton`。 |
| prepare 提前决定 | head 数不是 64 或 96 | `_module=None`，schedule 标为 `unsupported_heads_exact_recurrent_triton`。 |
| 路由没有 retained 模块 | 例如 `compiled_stream_m64_fixed()`、`compiled_stream_m128_cluster8()` 恒返回 `None`，或其他 factory 条件不满足 | launch 时走 fallback；并不是这些形状会抛“不支持”。 |
| 运行时动态失败 | 近似 warmup 窗口向 pinned `failure_addr` 写入当前 generation | 已完成一次 checked stream 后，再完整跑 unsplit fallback。 |
| 环境/校验错误 | 非 sm_103a、无合格 ptxas、FFI/CUDA 检查失败 | 抛异常，**不属于自动 fallback**。 |

前两类见 `kda-cake-ptx/kda_ptx/scheduler.py:899-922`，路由返回 `None` 见 `kda-cake-ptx/kda_ptx/static_runtime.py:199-230`，动态重算见 `kda-cake-ptx/kda_ptx/scheduler.py:1392-1437`。

除两种 prepare 提前 guard 外，读代码时还要保留“无 retained 模块”路径：尤其 `fwd` 允许 `final_state=None`，而通用 M128 factory 要求存状态才返回模块（`kda-cake-ptx/kda_ptx/api.py:61-96`，`kda-cake-ptx/kda_ptx/static_runtime.py:223-230`）。

### 8.2 回退 kernel 怎样划分工作

`RecurrentLaunch` 把 packed 输入展平成 `[tokens,H,128]`，没有 `cu_seqlens` 时构造 `[0,tokens]`；它准备的 args 同时包含普通名和 `*_tma` 名，便于调度器复用为静态参数模板（`kda-cake-ptx/kda_ptx/fallback.py:25-81`）。

Triton grid 大小为 `num_seqs * num_heads * 4`。每个 program 负责一条 `(sequence,head)` 链的 32 个 value 通道，四片合起来覆盖 128 个 value 通道；state 是 `[32,128]` 的 FP32 块，布局为 value 行、key 列（`kda-cake-ptx/kda_ptx/recurrent_kernel.py:25-26`，`kda-cake-ptx/kda_ptx/recurrent_kernel.py:49-68`，`kda-cake-ptx/kda_ptx/recurrent_kernel.py:113-153`）。

### 8.3 每个 token 的计算顺序

用 `S` 表示该 program 的 FP32 state，代码每个 token 的顺序是：

1. q、k 转为 FP32，分别做带 `1e-6` 的 L2 归一化；q 还乘 `scale`；
2. `gate = g + dt_bias`，`decay_scale = exp(A_log[head])`；
3. `log_decay = lower_bound * sigmoid(decay_scale * gate)`，先执行 `S *= exp(log_decay)`；
4. `residual = v - S·k`，再乘 `sigmoid(beta)`；
5. `S += residual ⊗ k`；
6. `out = S·q` 并写出；
7. q/k/v/g/beta/out 指针前进一个 token 的 packed stride，循环到序列末尾（`kda-cake-ptx/kda_ptx/recurrent_kernel.py:70-107`）。

最后若需要 final state，按相同的 `[value,key]` 偏移写回（`kda-cake-ptx/kda_ptx/recurrent_kernel.py:109-110`）。这里没有 chunk 间近似、warmup 或跨 CTA handoff：每条链由一个 program 按 token 顺序走完，所以“exact recurrent”指的是这套不拆链的递推语义。

### 8.4 BF16 staging 是数值边界，不应把“exact”理解成全程 FP32 等价

`KDAPiecesLaunch` 构造 fallback 时，把 public FP32 initial state 转成 BF16 `_staging_in`，并为 final state 分配 BF16 `_staging_out`。每次 `_launch_fallback` 都先把最新 initial state 复制到 staging，运行 Triton，再把 BF16 final staging 复制回 public FP32 final state（`kda-cake-ptx/kda_ptx/scheduler.py:875-897`，`kda-cake-ptx/kda_ptx/scheduler.py:1380-1390`）。

因此这条回退的准确描述是：

- 递推循环内部使用 FP32 state；
- 但进入循环前，初态已经过 FP32→BF16；
- final state 写出到 BF16 staging 后，再转回 FP32；
- 静态 stream 的 native FP32 initial/final state 不经过这组边界转换。

所以“逐 token 精确递推”**不表示与 native FP32 静态路线 bitwise 相同，也不表示初末态没有精度损失**。静态 stream 直接绑定 FP32 initial/final state 的方式与这组 BF16 边界转换不同（`kda-cake-ptx/kda_ptx/scheduler.py:29-33`，`kda-cake-ptx/kda_ptx/scheduler.py:1380-1390`）。

## 9. 建议的源码阅读顺序

下表路径均相对于 `kda-260927-kda` 根目录，与全文引用基准保持一致。

| 顺序 | 文件与重点段落 | 读完后应能回答 |
| ---: | --- | --- |
| 1 | `kda-cake-ptx/kernel.py:17-24`；`kda-cake-ptx/kda_ptx/api.py:27-96`；`kda-cake-ptx/kda_ptx/kda_fwd_fused.py:27-126` | `run`、可复用 `prepare`、预分配 `fwd` 怎样汇到同一个 launch 对象？ |
| 2 | `kda-cake-ptx/kda_ptx/fallback.py:25-136`；`kda-cake-ptx/kda_ptx/recurrent_kernel.py:25-157` | 最小、独立的逐 token 语义是什么？哪些参数会被静态调度器复用？ |
| 3 | `kda-cake-ptx/kda_ptx/scheduler.py:237-315`、`kda-cake-ptx/kda_ptx/scheduler.py:667-824` | piece、CTA 三元组、LPT 和近似候选分别怎样生成？ |
| 4 | `kda-cake-ptx/kda_ptx/scheduler.py:364-664` | 精确 inline、精确两阶段计划怎样切链、交接状态、比较模型成本？ |
| 5 | `kda-cake-ptx/kda_ptx/scheduler.py:825-1358` | guard、专用布局、固定 H64/H96、模块选择、handoff buffer 和 TMA bind 怎样串起来？ |
| 6 | `kda-cake-ptx/kda_ptx/static_runtime.py:38-230` | ptxas、cubin cache、FFI 加载、descriptor ownership 和 retained factory 怎样工作？ |
| 7 | `kda-cake-ptx/kda_ptx/shims/fixed_h64.json:1-123` 对照 `kda-cake-ptx/kda_ptx/shims/fixed_h64.cc:320-461`；mixed 另读 `kda-cake-ptx/kda_ptx/shims/varlen_mixed_h64.cc:463-503` | `arg_plan` 怎样映射到 C++ `Run`、`kargs` 和普通/扩展 launch？ |
| 8 | `kda-cake-ptx/kda_ptx/shims/fixed_h64.ptx:1-100` 等四个 PTX 入口；`kda-cake-ptx/kda_ptx/shims/varlen_uniform_h64.ptx:1283-1420`、`kda-cake-ptx/kda_ptx/shims/varlen_uniform_h64.ptx:3120-3210`；`kda-cake-ptx/kda_ptx/shims/varlen_mixed_h64.ptx:6216-6232` | 入口 ABI、TMA fence、工作表、acquire/release 和失败写入是否真在设备代码里？ |
| 9 | `kda-cake-ptx/kda_ptx/scheduler.py:1360-1445`；`README.md:119-153` | 生命周期以及 README 的 provenance/changes 怎样与代码互相核对？ |

四个 shim 的 TMA 编码段落高度同构。学习时先精读 `fixed_h64.cc`，再用 kernel 名、shared memory、handoff 参数和 cluster launch 对照另外三个即可，不必把重复的 dtype 检查当成四种不同机制。

## 10. 限制、未确认点与容易误读之处

1. **硬件与版本是硬前提，不是性能建议。**retained PTX 只接受 capability `(10,3)`，并要求 ptxas ≥13.2；其他设备或工具链版本不会由这段代码自动降级为 fallback（`kda-cake-ptx/kda_ptx/static_runtime.py:56-100`）。
2. **静态候选仅 H64/H96。**其他 head 数有明确 Triton 路径，但不是 retained PTX 路径；dtype、连续性和同卡约束还由 C++ shim 检查（`kda-cake-ptx/kda_ptx/scheduler.py:913-922`，`kda-cake-ptx/kda_ptx/shims/fixed_h64.cc:320-405`）。
3. **近似拆分不是默认语义，也不是一般性证明。**只有显式 opt-in 才生成一个 chunk warmup；运行时失败会完整重算，但这条路径含 host 同步，不能与稳定绑定下的 graph launch 混为一谈（`kda-cake-ptx/kda_ptx/scheduler.py:924-938`，`kda-cake-ptx/kda_ptx/scheduler.py:1493-1503`）。
4. **不要只凭 `schedule` 字符串或 JSON 样例判断实际走了 PTX。**最终 launch 看 `_module`；若 factory 返回 `None`，执行权会交给 fallback。JSON 的 retained `schedule/grid/bindings` 也不会覆盖本次生成的计划（`kda-cake-ptx/kda_ptx/static_runtime.py:121-135`，`kda-cake-ptx/kda_ptx/static_runtime.py:199-230`，`kda-cake-ptx/kda_ptx/scheduler.py:1425-1437`）。
5. **`update_g` 的 state-guard 提前返回分支有未确认边界。**initial-state guard 在 `self._num_heads` 赋值之前 `return`，而 `update_g` 无条件用 `self._num_heads` reshape。因此该 guard 后再调用 `launch(g=...)`/`update_g`，从静态控制流看存在属性缺失风险；本次未运行验证，普通 `launch()` 不经过这次 reshape（`kda-cake-ptx/kda_ptx/scheduler.py:899-915`，`kda-cake-ptx/kda_ptx/scheduler.py:1360-1371`，`kda-cake-ptx/kda_ptx/scheduler.py:1425-1437`）。
6. **两阶段计划与 `final_state=None` 的交集未确认。**第二阶段 factory 在 `store_final_state=False` 时返回 `None`，而 `_stream_passes` 对 `_tail_module is None` 是不发起第二阶段，并非在该处调用 fallback。哪些输入会实际形成这种 tail plan、是否触发此边界，需要另行测试；本文不把它宣称为已验证可用路径（`kda-cake-ptx/kda_ptx/scheduler.py:1280-1304`，`kda-cake-ptx/kda_ptx/static_runtime.py:223-230`，`kda-cake-ptx/kda_ptx/scheduler.py:1400-1406`）。
7. **PTX 内部算法本文不展开。**本次没有从数千行寄存器级汇编反推完整矩阵分块、流水线或逐指令数值证明；只把与主机调度、TMA、FP32 handoff 和失败回退直接相关的真实指令与 Python/C++ 对照。
8. **没有本次性能结论。**源码中的 slot、span、margin 是调度模型参数；任何上游基准数字都不是本次在 B300 上重新测得的结果。
