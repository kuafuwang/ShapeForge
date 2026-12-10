# CuTe 前向实现：从公开入口到持久内核

> 源码快照：`kda-260927-kda`，提交 `f539baab8e46712eb03c88562fc9d9c4b0798aa3`。
> 本文只做了静态源码阅读，没有安装依赖、编译或运行 GPU 内核，也没有复现性能与正确性数字。引用均相对于该源码仓库根目录。

## 1. 先建立一张正确的全局印象

这套 CuTe 实现不是一个“一次 launch 只算一个序列、一个 head”的小内核。**CuTe DSL** 是 NVIDIA 用来描述 CUDA 内核的 Python 领域语言；这里的“持久”指固定一批 CTA 循环处理多个工作片段，而不是每个片段都重新启动一次内核。

几个硬件词先按职责理解：**CTA** 是 GPU 协作线程块，**MMA** 是矩阵乘加；**TMA** 按描述符在全局内存与共享内存之间搬运数据，**SMEM** 是 CTA 内共享内存，**TMEM** 则存放本文的矩阵操作数和递推状态。后文只按源码中的这些角色展开。其结构是：

- 以 **32 个 token 为一个 chunk**，以 `(sequence, head)` 为一条递推链 `chain`；必要时再把一条链切成多个 `piece`。`kda-cake-cute/impl/pkdw.py:307` `kda-cake-cute/impl/pkdw.py:308` `kda-cake-cute/impl/pkdw.py:838`
- host 端把 piece 分给一组持久 CTA。每个 CTA 顺序处理自己的 piece 列表，但不同 CTA 可以通过中间状态缓冲区交接同一条链。`kda-cake-cute/impl/pkdw.py:439` `kda-cake-cute/impl/pkdw.py:441`
- 每个 CTA 有 1024 个线程，内部再分成准备数据、递推计算、输出、MMA 发射和加载等角色；chunk 的流水线跨 piece 连续运转。`kda-cake-cute/impl/pkdw.py:312` `kda-cake-cute/impl/pkdw.py:2031` `kda-cake-cute/impl/pkdw.py:2879`
- 标准的 `run` 和 prepared API 都关闭“暖启动重算”的近似拆分。这里的 **exact** 首先表示跨 piece 状态不被近似重建，并不表示所有运算都使用 FP32，更不表示与高精度参考逐位相同。`kda-cake-cute/impl/forward.py:1024` `kda-cake-cute/impl/api.py:80`

还需要把两个 planner 分开：

1. **当前公开入口实际使用的精确调度**主要在 `forward.py` 的 `_piece_schedule` 和 `_exact_inline_schedule`。
2. `planner.py` 的 `plan_pieces` 用于内部可选的 `allow_approximate_split=True` 路径；它用一小段暖启动重算代替真实的跨 CTA 状态交接。`kda-cake-cute/impl/forward.py:936` `kda-cake-cute/impl/forward.py:967`

这条区别是读懂全文件的关键。第一次读建议先看第 2 节公开入口，再看第 3 节精确调度和第 5、6 节设备数据流；第 4 节介绍公开入口默认关闭的近似 planner，可以后读，不必从文件顶部顺着所有优化分支线性读下去。

## 2. 公开 API 到 kernel launch 的完整调用链

### 2.1 一次性 `run`

任务入口只是两层转发：根 `kernel.py` 从 `impl.kernel` 导入 `run`，后者再导入 `forward.run`。`kda-cake-cute/kernel.py:18` `kda-cake-cute/impl/kernel.py:18`

真正的 `run` 做三件事：

1. 用 `empty_like(v)` 创建 BF16 输出；
2. 创建与 `initial_state` 形状相同、但 dtype 固定为 FP32 的 `final_state`；
3. 把 `dt_bias` 改成 `[H,128]` 视图，以 `lower_bound=-5.0` 调用 `fwd`，最后返回 `(out, final_state)`。`kda-cake-cute/impl/forward.py:1143` `kda-cake-cute/impl/forward.py:1145` `kda-cake-cute/impl/forward.py:1146` `kda-cake-cute/impl/forward.py:1156` `kda-cake-cute/impl/forward.py:1157`

此后的主链是：

```text
run
  -> fwd
     -> _plan                  构造或复用 piece 表、workspace、epoch
     -> _launch_forward
        -> _get_compiled       构造或复用 CuTe compiled callable
        -> compiled callable   在当前 CUDA stream 上调用
           -> pkdw._launch_pkd 构造 MMA/TMA 描述并 launch _pkd
```

对应定义分别位于 `kda-cake-cute/impl/forward.py:1010`、`kda-cake-cute/impl/forward.py:902`、`kda-cake-cute/impl/forward.py:339`、`kda-cake-cute/impl/forward.py:107`，以及 `kda-cake-cute/impl/pkdw.py:2602`、`kda-cake-cute/impl/pkdw.py:364`。最终 launch 明确使用 `grid=(G,1,1)`、`block=(1024,1,1)`、可编译选择的 cluster 和传入的 stream。`kda-cake-cute/impl/pkdw.py:2877` `kda-cake-cute/impl/pkdw.py:2878` `kda-cake-cute/impl/pkdw.py:2880` `kda-cake-cute/impl/pkdw.py:2881`

### 2.2 `prepare_kda_forward` 到底提前做了什么

`prepare_kda_forward` 的名字容易让人以为它会立即编译和规划。代码实际上只在 `out=None` 时分配输出，然后构造一个 `KDAForwardLaunch` 对象。`kda-cake-cute/impl/api.py:84` `kda-cake-cute/impl/api.py:101` `kda-cake-cute/impl/api.py:103`

这个对象保存输入、输出、状态和 `cu_seqlens` 的张量引用，并保存转换成 Python `float` 的 `scale/lower_bound` 标量值；`launch()` 才调用 `fwd`，并显式传入 `allow_approximate_split=False`。它还允许只为本次 launch 换一个 `g`；注释约定新 `g` 与原输入同形，但这里没有额外 shape 检查。`kda-cake-cute/impl/api.py:30` `kda-cake-cute/impl/api.py:64` `kda-cake-cute/impl/api.py:80`

`kda_forward(*args, **kwargs)` 只是 `prepare_kda_forward(...).launch()` 的简写。根任务入口 `kda-cake-cute/kernel.py` 本身只转发 `run`，并没有另外导出一个名为 `prepare` 的函数。`kda-cake-cute/impl/api.py:120` `kda-cake-cute/kernel.py:18`

因此，prepared 对象带来的是一个**可重复调用、已固定 buffer 绑定的句柄**，不是已经编译完毕的 launch。首次 `launch()` 仍可能承担建表、编译和同步成本。

### 2.3 缓存对象及生命周期

| 对象 | 内容与键 | 生命周期和注意事项 |
| --- | --- | --- |
| `KDAForwardLaunch` | 调用方持有的输入、输出、状态引用及标量 | 随 Python 对象存活；每次 `launch` 都重新进入 `fwd`，不是直接重放一个私有 CUDA graph。`kda-cake-cute/impl/api.py:41` `kda-cake-cute/impl/api.py:64` |
| `_PLAN_CACHE` | `cu32`、六张 int32 调度表、`midstate`、`mflags`、epoch 列表、`full_chunks` | 模块级字典，无显式淘汰接口。键包含 `cu_seqlens` 地址及版本/值、元素数、`H`、总 token 数、设备、近似开关和是否写 final state。`kda-cake-cute/impl/forward.py:81` `kda-cake-cute/impl/forward.py:911` `kda-cake-cute/impl/forward.py:990` |
| plan 中的 `ep` | `ep[0]` 是 launch 序号，`ep[1]` 保存源 `cu_seqlens` storage | 每次 `fwd` 增加序号；保存 storage 是为了让缓存键所依赖的源分配继续存活，避免地址复用造成陈旧命中。`kda-cake-cute/impl/forward.py:988` `kda-cake-cute/impl/forward.py:989` `kda-cake-cute/impl/forward.py:1049` |
| `_COMPILED` | CuTe compiled callable | 模块级缓存；键包含 `H`、state/handoff/export 是否存在、多个数值与调度编译开关、cluster 等，而不是每个具体序列长度都编译一份。`kda-cake-cute/impl/forward.py:73` `kda-cake-cute/impl/forward.py:132` |
| 每设备辅助对象 | SM 数、dummy workspace、pinned failure marker、CUDA event、可选计时 buffer | 由 `_SMS`、`_DUMMY_*`、`_FAILURE_HOST`、`_DONE_EVENT` 等模块字典持有。`kda-cake-cute/impl/forward.py:74` `kda-cake-cute/impl/forward.py:78` `kda-cake-cute/impl/forward.py:86` `kda-cake-cute/impl/forward.py:328` |
| `_STATE_SAFE` | 可选近似路径对 initial state 的范围检查结果 | 以 `(data_ptr, _version)` 为键，同时保存 storage；标准公开路径因近似开关为 false，不会触发这项检查。`kda-cake-cute/impl/forward.py:94` `kda-cake-cute/impl/forward.py:97` `kda-cake-cute/impl/forward.py:1032` |

编译缓存未命中时，代码构造一组 `T=256`、两条序列的 dummy tensor，调用 `cute.compile(_launch_pkd, ...)`；随后还真的用这些 dummy 参数调用一次 compiled callable，并执行 `torch.cuda.synchronize()`，成功后才把 callable 放进缓存。`kda-cake-cute/impl/forward.py:158` `kda-cake-cute/impl/forward.py:159` `kda-cake-cute/impl/forward.py:193` `kda-cake-cute/impl/forward.py:251` `kda-cake-cute/impl/forward.py:285`

正常精确 launch 把当前 `torch.cuda.current_stream()` 转成 `CUstream`，调用后返回 `(out, final_state)`，没有在 kernel 后为了读结果而做 host 同步。但首次编译、首次从 `cu_seqlens` 取长度等步骤仍可能同步。`kda-cake-cute/impl/forward.py:443` `kda-cake-cute/impl/forward.py:475` `kda-cake-cute/impl/forward.py:478` `kda-cake-cute/impl/forward.py:933`

## 3. 固定长度、混合变长、均匀变长怎样选路

### 3.1 先分清“调度选择”和“内核编译变体”

`fwd` 把 `nseq==1` 定义为 `fixed`，所以 `cu_seqlens=None` 和“只有一条序列的 `cu_seqlens`”都属于 fixed。`store_final_state` 则只看 `final_state is not None`。`kda-cake-cute/impl/forward.py:1027` `kda-cake-cute/impl/forward.py:1029` `kda-cake-cute/impl/forward.py:1031`

标准公开调用会进入 `_plan(..., approximate=False, ...)`，再进入 `_piece_schedule`。这里先建立一个通用基础方案：

1. `lens` 来自 `[T]` 或 `diff(cu_seqlens)`；
2. `nslots` 是当前 GPU 的 SM 数；
3. 共有 `nseq*H` 条链，初始 CTA 数 `G=min(chains,nslots)`；
4. 先按序列长度降序，再把每条 `(seq,head)` 整链放到当前累计 token 数最少的 slot。`kda-cake-cute/impl/forward.py:929` `kda-cake-cute/impl/forward.py:935` `kda-cake-cute/impl/forward.py:641` `kda-cake-cute/impl/forward.py:648`

在此之后才叠加特殊形状和通用拆分规则。

### 3.2 精确路径的实际分支

| 输入条件 | 代码选择的精确调度 | 必须注意的限制 |
| --- | --- | --- |
| fixed | 仍从上述整链 LPT 基础方案开始；`fixed` 本身直接改变的是 `GATE2_`、Q/K prep 模式和 cluster 等内核变体 | 在 README 所列 H64/H96、148 SM 的 fixed 工作负载上，`G=H<148`，每条链一个 CTA；不要把这句话外推为任意头数、任意设备都绝不拆分。`kda-cake-cute/impl/forward.py:643` `kda-cake-cute/impl/forward.py:1067` `kda-cake-cute/impl/forward.py:1087` |
| 精确匹配 mixed 长度列表，H64/H96，且写 final state | 先尝试 `_exact_inline_schedule`：把若干链切成头/尾两个 piece，用真实 midstate 交接 | 还要求 `nslots==148`；若触发搜索前或搜索后的拒绝条件，函数会返回 `None`，继续走后面的分支。`kda-cake-cute/impl/forward.py:488` `kda-cake-cute/impl/forward.py:490` `kda-cake-cute/impl/forward.py:514` |
| `8` 条序列且每条恰好 `1024`，H64，写 final state | 同样先尝试上述 exact-inline 头/尾交接 | 这不是“所有均匀变长”的规则，只是精确长度谓词 `_is_uniform_1024`。`kda-cake-cute/impl/forward.py:63` `kda-cake-cute/impl/forward.py:491` |
| 同一 uniform-1024 形状，H96，`G==148` | 不进入 exact-inline；在专用分支中把峰值 slot 的链拆成 `6+6+6+7+7` 个 chunk 的五段，并为每条被拆链分配四个中间状态 buffer | 切点是本形状专用的 `(0,6,12,18,25,32)`，不是通用等分算法。`kda-cake-cute/impl/forward.py:659` `kda-cake-cute/impl/forward.py:670` `kda-cake-cute/impl/forward.py:673` |
| 六条序列的 chunk 数排序后恰为 `[9,18,31,41,64,96]`，H96，`G==nslots==148` | 若 exact-inline 未接管，则执行专用整链重装箱；该分支不产生 midstate handoff | 这里的谓词看的是**排序后的 chunk 数**，与 `_is_mixed` 的精确有序 token 长度列表不是同一个条件。`kda-cake-cute/impl/forward.py:56` `kda-cake-cute/impl/forward.py:681` `kda-cake-cute/impl/forward.py:684` |
| 同样的 chunk 数模式，H64，`G==nslots==148` | 若 exact-inline 未接管，则使用专用装箱，并只把四条 31-chunk 链按 10/21 chunk 切开 | 这是为该形状写出的组合，不是普遍“最少切四条”的定理。`kda-cake-cute/impl/forward.py:777` `kda-cake-cute/impl/forward.py:780` `kda-cake-cute/impl/forward.py:812` `kda-cake-cute/impl/forward.py:815` |
| 其他精确输入 | 保留整链 LPT；仅当 `G==nslots` 且峰值负载比平均值高超过 4% 时，尝试把每个峰值 slot 中最长且至少 16 chunk 的链切成两半 | 先模拟，只有新最大负载至少改善 `max(32 tokens, 2%*ideal)` 才采纳；否则完全不切。`kda-cake-cute/impl/forward.py:824` `kda-cake-cute/impl/forward.py:827` `kda-cake-cute/impl/forward.py:851` |

对 `G==148` 的官方 mixed/uniform 形状，最后还可能旋转整张 slot 列表：H96/H64 mixed 分别为 18/134，H96/H64 uniform 分别为 106/53。这个操作只改变 slot 到 CTA 的排列，不改变 slot 内顺序和依赖，是又一层形状专用优化。`kda-cake-cute/impl/forward.py:877` `kda-cake-cute/impl/forward.py:880` `kda-cake-cute/impl/forward.py:887`

exact-inline 内部也有明确的模型：未拆链 job 成本是 `chunk_count+1`；被拆链的两个 job 分别是 `prefix+1` 和 `remaining+1`。它模拟生产者可完成时间，让消费者等待对应 ready 时间，再以 `(span + 0.04*n_split, n_split, prefix)` 选优。搜索的 `n_split` 从 8 起、步长 8，`prefix` 逐 chunk 枚举；H96 mixed 最后还有一个 `n_split=56,prefix=4` 的显式覆盖。`kda-cake-cute/impl/forward.py:519` `kda-cake-cute/impl/forward.py:526` `kda-cake-cute/impl/forward.py:542` `kda-cake-cute/impl/forward.py:560` `kda-cake-cute/impl/forward.py:566` `kda-cake-cute/impl/forward.py:572` `kda-cake-cute/impl/forward.py:578`

精确调度最终统一压成每张 CTA 的 piece 表：

- `soff`：每个 slot 在扁平 piece 表中的起止位置；
- `schain`：`seq*H+head`；
- `spt0`：相对序列起点的 token 偏移；
- `sptn`：本 piece 负责输出的 token 数；
- `ssrc` / `sdst`：要读取/写出的 midstate buffer 编号，`-1` 表示无此交接。`kda-cake-cute/impl/forward.py:889` `kda-cake-cute/impl/forward.py:899` `kda-cake-cute/impl/pkdw.py:838` `kda-cake-cute/impl/pkdw.py:843`

### 3.3 形状和数值还会影响哪些编译开关

不要把六个 benchmark 名称当作内核里唯一的分类器。实际还有这些独立条件：

- `full_chunks = all(length % 32 == 0)`；它决定尾块是否可从编译期控制流中剥离，并影响寄存器方案。`kda-cake-cute/impl/forward.py:1003` `kda-cake-cute/impl/forward.py:1084`
- `generic = (not fixed) and (not full_chunks)`。generic 路径把 Gram 发射交给 donor warp，并打开 rolling gate；H96 generic 还剥离 prep 尾部。`kda-cake-cute/impl/forward.py:1077` `kda-cake-cute/impl/forward.py:1078` `kda-cake-cute/impl/forward.py:1110` `kda-cake-cute/impl/forward.py:1115`
- fixed 使用 `GATE2_=1`、`QK_ROWPAIR_=4`，非 fixed 使用 0 和 8；二者 Q/K 的行映射相同，8 另外选择融合 gate 扫描和原始 V 布局。`kda-cake-cute/impl/forward.py:1067` `kda-cake-cute/impl/forward.py:1074` `kda-cake-cute/impl/pkdw.py:2280`
- cluster 在 fixed 时为 4；非 fixed 时只看 `nseq` 是否为 6 或 8 来选择 2，否则为 1。它并不检查 mixed/uniform 的具体长度。`kda-cake-cute/impl/forward.py:1087`
- 当 `(full_chunks or H==64)` 且 `lower_bound==-5.0` 时，把 lower bound 编译成常量；其他情形保留运行时标量。`kda-cake-cute/impl/forward.py:1108` `kda-cake-cute/impl/pkdw.py:825`

在**精确公开路径**中，`q/k/v/g/beta` 的数值不会改变 piece 调度。initial state 的最大绝对值检查和 gate 衰减检查只属于下一节的可选近似路径。`kda-cake-cute/impl/forward.py:1032` `kda-cake-cute/impl/pkdw.py:2259`

## 4. planner：job、piece、chunk、LPT、切分与暖表

### 4.1 三个词的精确定义

- **chunk**：32 个 token；`num_chunks=ceil(length/32)`，最后一个可以不足 32。切点按完整 chunk 对齐，`cut_max=min(floor(length/32),num_chunks-1)`，避免把输出尾块切空。`kda-cake-cute/impl/planner.py:45` `kda-cake-cute/impl/planner.py:236` `kda-cake-cute/impl/planner.py:238`
- **piece**：一条 `(seq,head)` 链上的一个工作片段。近似 planner 的 row 依次记录 `[walk_start,end,out_start,seq,use_init,store_final,head,flags]`；`walk_start` 可以早于 `out_start`，差值就是暖启动重算区。`kda-cake-cute/impl/planner.py:335` `kda-cake-cute/impl/planner.py:344` `kda-cake-cute/impl/planner.py:347`
- **job**：调度模型里的一个成本项。未拆链是 `num_chunks+piece_overhead`；拆链后每段还要加上自己的 warm 和 overhead。它不是一个额外的 CUDA 对象，而是用来估算 CTA 负载的数字。`kda-cake-cute/impl/planner.py:306` `kda-cake-cute/impl/planner.py:312`

`piece_overhead` 在链数很少或很多时取 1，中间区间取 3：条件是 `total_chains<=num_sms//2` 或 `>=5*num_sms` 时取 1，否则取 `PIECE_OVERHEAD_CHUNKS=3`。它是测得的调度模型参数，不是 device 端实际计时。`kda-cake-cute/impl/planner.py:47` `kda-cake-cute/impl/planner.py:241`

### 4.2 LPT 和装箱做了什么

LPT（最长处理时间优先）在这里就是：**把成本最大的未分配 job，放进当前累计成本最小的机器/slot**。`_lpt_makespan` 返回所有机器最大累计成本，也就是模型中的 makespan；它不证明得到全局最优排程。`kda-cake-cute/impl/planner.py:83` `kda-cake-cute/impl/planner.py:95` `kda-cake-cute/impl/planner.py:98`

若 job 数为 `J`、机器数为 `M`，这段实现先排序，再做 `J` 次堆操作，时间复杂度可写为 `O(J log J + J log M)`，堆和索引占 `O(J+M)` 空间。`pack_bins` 使用同样的贪心方式，把 piece row 分组到 `min(num_sms,len(rows))` 个 bin，再输出重排顺序和每组 `[row_start,row_count,total_chunks]`。`kda-cake-cute/impl/planner.py:179` `kda-cake-cute/impl/planner.py:196` `kda-cake-cute/impl/planner.py:200` `kda-cake-cute/impl/planner.py:207` `kda-cake-cute/impl/planner.py:209`

一个容易漏读的细节：`plan_pieces` 评分时的 job 成本包含 warm 和 `piece_overhead`；最终 `pack_bins` 却重新用 `ceil((end-walk_start)/32)` 计算成本，没有再另加 `piece_overhead`。所以“选切点时的模型”和“最终装箱时的成本”相近但不是同一公式。`kda-cake-cute/impl/planner.py:312` `kda-cake-cute/impl/planner.py:195`

### 4.3 候选切点怎样产生

`plan_pieces` 产生三类候选，再把它们一起评分：

1. **不切**：初始候选是空 plan。
2. **均衡切 2/3/4 段**：拆分链数量来自一组链数比例和“不完整 wave 的余量”；每个数量再尝试首切点 jitter `-2/0/+2` chunk。`_balanced_cuts` 先由 `(num_chunks-WARM_EST)/pieces` 估算尾段，再反推首切点，并拒绝越界或空尾段；调用处还要求暖表可用且 `num_chunks>=2*pieces`。`kda-cake-cute/impl/planner.py:247` `kda-cake-cute/impl/planner.py:252` `kda-cake-cute/impl/planner.py:257` `kda-cake-cute/impl/planner.py:125` `kda-cake-cute/impl/planner.py:269`
3. **按 target 贪心扫切点**：target 从总工作量的面积下界开始，最多扫到“下界再加约四分之一及 7”的范围。`_msweep_cuts` 每次尽量取一个不超过 target 的大段；只回溯检查 `MAX_WARM+4` 个候选切点，找不到有暖表的切点就放弃该候选。`kda-cake-cute/impl/planner.py:283` `kda-cake-cute/impl/planner.py:284` `kda-cake-cute/impl/planner.py:285` `kda-cake-cute/impl/planner.py:159` `kda-cake-cute/impl/planner.py:163`

每个候选都展开成 per-head job，依次比较 `(makespan, area, job_count)`。最佳切分若没有把 makespan 降到不切方案的 `0.96` 倍以下，也会被放弃；换言之，仅有微小模型收益不会启用拆分。`kda-cake-cute/impl/planner.py:300` `kda-cake-cute/impl/planner.py:321` `kda-cake-cute/impl/planner.py:325`

### 4.4 暖表不是已经完成的数值证明

当前 `_plan` 给近似 planner 的暖表由 `_one_chunk_warm_tables` 生成：若序列不足两个完整 chunk，该序列不可切；否则切点 0 不可用，其余到 `nfull` 的切点都写为 **1 个 warm chunk**。这只说明“候选切点形状上允许一chunk暖启动”，并没有读取 `g`。`kda-cake-cute/impl/planner.py:101` `kda-cake-cute/impl/planner.py:107` `kda-cake-cute/impl/forward.py:944`

非首 piece 会从零状态开始，先重算 warm 区，再处理自己负责的输出区；epilogue 用 `warm_chunks=max(-ssrc-1,0)` 抑制 warm 区的输出。只有最后一段写 final state，前面各段不写跨 CTA midstate。`kda-cake-cute/impl/pkdw.py:912` `kda-cake-cute/impl/pkdw.py:1273` `kda-cake-cute/impl/pkdw.py:1510` `kda-cake-cute/impl/forward.py:957` `kda-cake-cute/impl/forward.py:958`

真正的运行时门卫位于 prep：对非首 piece 的第一个 chunk，如果任一通道累计 log-decay `accg>=-50.0`，就向 host-pinned failure marker 写入本 launch 的 epoch。检测阈值 `-50` 等于 `DETECT_THRESHOLD_LOG2=PROOF_THRESHOLD_LOG2-2`；也就是比 `PROOF_THRESHOLD_LOG2=-48` 低两个 log2 单位，而不是与 `-48` 相等。`kda-cake-cute/impl/pkdw.py:2259` `kda-cake-cute/impl/pkdw.py:2266` `kda-cake-cute/impl/planner.py:53` `kda-cake-cute/impl/planner.py:56`

host 在这条可选路径上记录并等待 CUDA event；若 marker 等于本 launch epoch，就递归调用 `fwd(...,allow_approximate_split=False)`，用精确调度重算整个 batch。另有一个入口门卫：若提供 initial state，它必须有限且最大绝对值不超过 `2**12`，否则一开始就不允许近似拆分。`kda-cake-cute/impl/forward.py:100` `kda-cake-cute/impl/forward.py:101` `kda-cake-cute/impl/forward.py:1118` `kda-cake-cute/impl/forward.py:1122`

再次强调：标准 `run` 和 `KDAForwardLaunch.launch` 不会启用这套暖启动/失败重算机制。`kda-cake-cute/impl/api.py:80` `kda-cake-cute/impl/forward.py:1024`

## 5. CuTe 架构与一个 chunk 的数据流

```mermaid
flowchart LR
    subgraph HOST["Host：每次 fwd"]
        A["fwd"] --> B["_plan / plan cache<br/>piece 表与状态 workspace"]
        A --> C["_get_compiled<br/>编译变体缓存"]
        B --> D["_launch_forward"]
        C --> D
        D -->|"当前 CUDA stream"| L["_launch_pkd<br/>构造 TMA / MMA 并 launch"]
    end

    subgraph CTA["每个持久 CTA：1024 threads，5-stage ring"]
        P["PREP warps 12–31<br/>gate、Q/K、Gram、INV、restore"]
        V["LOAD warp 10<br/>V TMA"]
        R["COMPUTE warps 0–3<br/>state/INP、residual、VST"]
        M["MMA issuer warp 8 或 9<br/>MMA1 → MMA3 → MMA4a/4b"]
        E["EPILOGUE warps 4–7<br/>OUT 与另一半 state"]
        P -->|"QK：prep 操作数就绪"| R
        M -->|"RFREE/SFREE：stage 可回收"| P
        V -->|"VFULL"| R
        R <-->|"NamedBarrier + TMEM"| M
        M <-->|"OFIN/OEMPTY/FIN 等"| E
    end

    L --> CTA
    E -->|"BF16 output"| O["out"]
    R -->|"FP32 final_state 或 midstate"| S["state buffer"]
    E -->|"其余 state 窗口"| S
    R -->|"split producer release"| F["mflags：每个生产 piece 共 256 次"]
    E -->|"release"| F
    F -->|"acquire poll"| X["另一 CTA 上的后续 piece"]
    S -->|"midstate"| X
```

这张图是调用与数据所有权归纳，不表示所有步骤串行执行。实际代码用 mbarrier、NamedBarrier 和 phase parity 让五个 prep 实例与递推/输出重叠；每个 CTA 的全部 piece 结束时都有 `sync_threads()`，随后释放 TMEM。`kda-cake-cute/impl/pkdw.py:635` `kda-cake-cute/impl/pkdw.py:738` `kda-cake-cute/impl/pkdw.py:2597`

### 5.1 CTA 内的角色

| 角色 | 实际代码职责 |
| --- | --- |
| COMPUTE，warps 0–3 | 初始化 master 的前半窗口；每块把旧 state 写成 BF16 INP、把衰减后的 state 写回 FP32；形成 residual 和 BF16 VST；导出自己负责的 final/mid state。`kda-cake-cute/impl/pkdw.py:755` `kda-cake-cute/impl/pkdw.py:873` `kda-cake-cute/impl/pkdw.py:967` |
| EPILOGUE，warps 4–7 | 初始化/衰减 master 的后半窗口；读取 FP32 OUT，去锚定并转 BF16，写输出；导出另一半 state。`kda-cake-cute/impl/pkdw.py:1188` `kda-cake-cute/impl/pkdw.py:1291` `kda-cake-cute/impl/pkdw.py:1477` |
| WG2，warps 8–11 | warp 10 负责 V TMA；generic 时 warp 9 可代发 Gram，此时 recurrence MMA 改由 warp 8 发射，否则由 warp 9 发射。`kda-cake-cute/impl/pkdw.py:1666` `kda-cake-cute/impl/pkdw.py:1672` `kda-cake-cute/impl/pkdw.py:1712` `kda-cake-cute/impl/pkdw.py:1812` |
| PREP，warps 12–31 | 五个实例，每个实例四个 warp；实例与 SMEM stage 一一对应，按全局 chunk 相位轮流处理 `li0,li0+5,...`，相位跨 piece 延续。`kda-cake-cute/impl/pkdw.py:1924` `kda-cake-cute/impl/pkdw.py:1926` `kda-cake-cute/impl/pkdw.py:2027` `kda-cake-cute/impl/pkdw.py:2031` `kda-cake-cute/impl/pkdw.py:2032` |

文件头保留了多代优化说明，其中个别“谁发射 MMA”“MMA4 是否合并”的描述属于历史版本。以当前控制流为准：recurrence 有专门 issuer，MMA4 已拆成更新 state 的 4a 和补正 OUT 的 4b。`kda-cake-cute/impl/pkdw.py:1715` `kda-cake-cute/impl/pkdw.py:1766` `kda-cake-cute/impl/pkdw.py:1796`

### 5.2 Prep：gate、log-decay 与 beta

host 传入的是 `lb2=lower_bound*log2(e)`。prep 计算：

- `ea=fast_exp(A_log[h])`，`ea2c=0.5*ea`，`dtbc=ea2c*dt_bias[h,channel]`；
- 每个 token/channel 的**以 2 为底的对数衰减增量**为 `0.5*lb2*tanh(ea2c*g+dtbc)+0.5*lb2`；它等于自然对数衰减乘 `log2(e)`，所以后续使用 `exp2`；
- `accg` 以 FP32 按 token 顺序累加，写入 FP32 `gcs[32,128]` 表。`kda-cake-cute/impl/forward.py:475` `kda-cake-cute/impl/pkdw.py:2022` `kda-cake-cute/impl/pkdw.py:2223` `kda-cake-cute/impl/pkdw.py:2256`

fastmath 的 `exp/tanh/exp2` 是源码明确选择的 device 数学操作，不应在文档中改写成“严格 IEEE 求值”。`kda-cake-cute/impl/pkdw.py:349` `kda-cake-cute/impl/pkdw.py:353` `kda-cake-cute/impl/pkdw.py:2022`

beta 先在 FP32 中算 `0.5+0.5*tanh(0.5*beta_logit)`，写入 FP32 表 `v_bt`；公开 `fwd` 默认还写一份 BF16 镜像 `v_btb`。Gram 的 L 构造读取 FP32 表，而默认 residual 读取 BF16 镜像。`kda-cake-cute/impl/pkdw.py:2191` `kda-cake-cute/impl/pkdw.py:2193` `kda-cake-cute/impl/pkdw.py:2195` `kda-cake-cute/impl/pkdw.py:2389` `kda-cake-cute/impl/pkdw.py:981`

### 5.3 Q/K 归一化、锚定和舍入顺序

每行 Q/K 的 128 个通道由 16 个线程分担，每线程先处理 8 个 BF16 值。平方和逐元素转成 FP32 计算，再通过偏移 `1,2,4,8` 的 butterfly shuffle 归约。随后：

- Q：`rsqrt(sq+1e-6)*scale`；
- K：`rsqrt(sk+1e-6)`；
- 两者都使用 `fastmath=True`。`kda-cake-cute/impl/pkdw.py:2302` `kda-cake-cute/impl/pkdw.py:2309` `kda-cake-cute/impl/pkdw.py:2313`

令 `anch=16*lb2`，当前 token/channel 的累计表项为 `gcs`，则代码顺序是：

1. 原始 BF16 Q/K 转 FP32，乘 FP32 归一化系数；
2. `dec=exp2(gcs-anch)`，Q 的归一化结果已包含 `scale`；
3. `qd=BF16(q_normalized*dec)`，`kd=BF16(k_normalized*dec)`；
4. 另一份 `ki` 使用**尚未乘 dec 的** FP32 `k_normalized`，乘 `1/dec` 后再转 BF16。默认 `1/dec` 由 approximate reciprocal 生成，保留的替代编译路径才直接算 `exp2(anch-gcs)`。`kda-cake-cute/impl/pkdw.py:1978` `kda-cake-cute/impl/pkdw.py:2318` `kda-cake-cute/impl/pkdw.py:2319` `kda-cake-cute/impl/pkdw.py:2321` `kda-cake-cute/impl/pkdw.py:2330` `kda-cake-cute/impl/pkdw.py:2337`

所以“归一化和 decoration 在 FP32 中完成、最后落 BF16”符合当前代码；但不能误读成“先把归一化 Q/K 各自舍入 BF16，再乘 decay”。

每通道还从本 chunk 最后一行 `gcs[31]` 得到：

- `rf=exp2(gcs_last-anch)`；
- `gt=rf*exp2(anch)`；
- 两张表都以 FP32 保存。后续 restore 会把 `rf` 再转成 BF16，与 BF16 `ki` 做 packed BF16 乘法。`kda-cake-cute/impl/pkdw.py:2343` `kda-cake-cute/impl/pkdw.py:2345` `kda-cake-cute/impl/pkdw.py:2346` `kda-cake-cute/impl/pkdw.py:2561`

### 5.4 chunk 内交互：Gram、三角求逆与 restore

Gram 使用一条 `[64,128] @ [32,128]^T -> [64,32]` 的 tcgen05 MMA：前 32 行来自 Qd，后 32 行来自 Kd，另一操作数是 Ki；输入为 BF16，累加结果为 FP32。`kda-cake-cute/impl/pkdw.py:2715` `kda-cake-cute/impl/pkdw.py:2722` `kda-cake-cute/impl/pkdw.py:2362`

读出 FP32 结果后：

- 前半构造下三角 `G^T`：只保留 `col<=row`，并乘 `exp2(-anch)`；
- 后半构造严格下三角 `L`：只保留 `col<row`，并乘该行的 FP32 beta；
- 两部分一起转成 BF16，写入共享的 `[64,32]` SMEM 图像。`kda-cake-cute/impl/pkdw.py:2375` `kda-cake-cute/impl/pkdw.py:2382` `kda-cake-cute/impl/pkdw.py:2389` `kda-cake-cute/impl/pkdw.py:2391`

求逆不是一次大的通用矩阵求逆，而是分层计算 `(I+L)^-1`：

1. warp 0 用 shuffle elimination 求四个 8×8 单位下三角逆；这一步标量递推在 FP32 寄存器里做，结果转 BF16 写入 INV。
2. 再用 16×16 warp MMA 组合 8×8 块；MMA 输入 BF16、输出 FP32，但两级组合之间的 `Y` 会转回 BF16。
3. 最后用类似的两次 BF16 MMA 填 32×32 的非对角块，负结果写回 BF16 INV。`kda-cake-cute/impl/pkdw.py:2400` `kda-cake-cute/impl/pkdw.py:2404` `kda-cake-cute/impl/pkdw.py:2421` `kda-cake-cute/impl/pkdw.py:2462` `kda-cake-cute/impl/pkdw.py:2467` `kda-cake-cute/impl/pkdw.py:2511` `kda-cake-cute/impl/pkdw.py:2529`

其余 prep warp 同时做 restore：读取 BF16 Ki，乘 BF16 舍入后的 RF，再写回 BF16；warp 0 求逆结束后是否承担最后一段由 `RESTORE_TAIL_` 控制，公开 `fwd` 固定传 false。`kda-cake-cute/impl/pkdw.py:2549` `kda-cake-cute/impl/pkdw.py:2561` `kda-cake-cute/impl/pkdw.py:2570` `kda-cake-cute/impl/forward.py:1103`

### 5.5 状态更新、输出与 final_state

主 MMA 的 A 侧 BF16 操作数（INP、residual、VST）来自 TMEM，B 侧 Qd/Kd/INV/FT 来自 SMEM；Gram 的两侧 BF16 操作数都来自 SMEM。主 MMA 的累加器类型均为 FP32。`kda-cake-cute/impl/pkdw.py:526` `kda-cake-cute/impl/pkdw.py:537` `kda-cake-cute/impl/pkdw.py:538` `kda-cake-cute/impl/pkdw.py:2660` `kda-cake-cute/impl/pkdw.py:2661` `kda-cake-cute/impl/pkdw.py:2664` `kda-cake-cute/impl/pkdw.py:2718` `kda-cake-cute/impl/pkdw.py:2719` `kda-cake-cute/impl/pkdw.py:2722`

每个 chunk 的递推可按代码整理为：

1. **旧状态兵分两路。** FP32 master 被读进寄存器；一份直接 `to(BF16)` 写入 INP，供 MMA1 使用；另一份乘 FP32 `gt` 后写回 FP32 master。顺序上不是“先把 state 全部转 BF16，再更新 master”。`kda-cake-cute/impl/pkdw.py:938` `kda-cake-cute/impl/pkdw.py:967` `kda-cake-cute/impl/pkdw.py:968`
2. **MMA1 两个输出。** 先以 BF16 INP、Kd 计算 FP32 `U`；等待 OUT 可覆写后，再以 INP、Qd 计算 FP32 `OUT` 基础项。`kda-cake-cute/impl/pkdw.py:1726` `kda-cake-cute/impl/pkdw.py:1728` `kda-cake-cute/impl/pkdw.py:1738` `kda-cake-cute/impl/pkdw.py:1741`
3. **residual。** 公开 `fwd` 默认 `BF16_DV_=True` 且 `BETA_BF16_=True`：先算 FP32 `U*deanchor` 并转 BF16，再与 BF16 V 相减、乘 BF16 beta，结果继续以 BF16 供 MMA3 使用。保留的 FP32 control 路径才会把 V 和 beta 转回 FP32 计算。`kda-cake-cute/impl/forward.py:358` `kda-cake-cute/impl/forward.py:359` `kda-cake-cute/impl/pkdw.py:1023` `kda-cake-cute/impl/pkdw.py:1025` `kda-cake-cute/impl/pkdw.py:1026` `kda-cake-cute/impl/pkdw.py:1036`
4. **MMA3 与 VST。** BF16 residual 乘 BF16 INV，得到 FP32 VST；compute 再把 VST 转成 BF16 INP，供下一步使用。`kda-cake-cute/impl/pkdw.py:1753` `kda-cake-cute/impl/pkdw.py:1755` `kda-cake-cute/impl/pkdw.py:1103` `kda-cake-cute/impl/pkdw.py:1105`
5. **MMA4a/4b。** 4a 以 accumulate=true 更新 FP32 master state；4b 以同样方式给 FP32 OUT 加上修正项。二者分别提交 `MB_FIN` 和 `MB_OFIN/MB_SFREE`，让下一块状态处理与当前输出能够重叠。`kda-cake-cute/impl/pkdw.py:1766` `kda-cake-cute/impl/pkdw.py:1787` `kda-cake-cute/impl/pkdw.py:1795` `kda-cake-cute/impl/pkdw.py:1796` `kda-cake-cute/impl/pkdw.py:1806`
6. **输出舍入。** epilogue 读取 FP32 OUT，乘 FP32 `out_deanchor=exp2(16*lb2)`，最后才转 BF16。完整 chunk 经 SMEM 双缓冲和 TMA 写出；不足 32 行的尾块有受 `cc_t` 保护的直接存储路径，warm 区不写输出。`kda-cake-cute/impl/pkdw.py:1253` `kda-cake-cute/impl/pkdw.py:1256` `kda-cake-cute/impl/pkdw.py:1477` `kda-cake-cute/impl/pkdw.py:1524` `kda-cake-cute/impl/pkdw.py:1568` `kda-cake-cute/impl/pkdw.py:1592`

piece 末尾，compute 与 epilogue 分别读出自己拥有的 master 窗口。若它是精确拆分生产者，就写 midstate；若它是链条终点且 `FINAL_=1`，就以 FP32 写 `final_state`。FP32 state 的读写 helper 使用八个相邻 FP32 的向量操作，并带 `L1::no_allocate`。`kda-cake-cute/impl/pkdw.py:1125` `kda-cake-cute/impl/pkdw.py:1157` `kda-cake-cute/impl/pkdw.py:1601` `kda-cake-cute/impl/pkdw.py:1637` `kda-cake-cute/impl/pkdw.py:265` `kda-cake-cute/impl/pkdw.py:288`

## 6. 跨 piece/CTA 交接、flags 与 stream/graph 语义

### 6.1 精确 handoff 的协议

精确拆分采用真实的生产者—消费者协议，而不是暖启动：

1. 生产者的 `sdst>=0`，把 128×128 state 写入 `midstate[sdst]`；消费者用相同的 `ssrc` 编号读取。
2. state 由 compute 的 128 个线程和 epilogue 的 128 个线程分别写一半；两边完成后，每个线程对对应 `mflags` 做一次 `atomic_add(...,1,sem="release",scope="gpu")`，合计 256 次 release。`kda-cake-cute/impl/pkdw.py:1174` `kda-cake-cute/impl/pkdw.py:1654`
3. 消费者的这两组共 256 个线程都在读 state 前，以 `atomic_add(...,0,sem="acquire",scope="gpu")` 轮询，直到计数达到 `fepoch*256`。`kda-cake-cute/impl/pkdw.py:856` `kda-cake-cute/impl/pkdw.py:859` `kda-cake-cute/impl/pkdw.py:1277`
4. 读到足够计数后，两组线程才把 midstate 填入各自的 TMEM master 窗口。BF16 midstate 会先逐值转 FP32，FP32 midstate 则使用向量化 state load。`kda-cake-cute/impl/pkdw.py:875` `kda-cake-cute/impl/pkdw.py:887` `kda-cake-cute/impl/pkdw.py:1311` `kda-cake-cute/impl/pkdw.py:1313`

这里没有调用 CUDA grid-wide sync，也不能把 CTA 内 mbarrier 当作跨 CTA 同步。跨 CTA 的可见性协议就是代码中的 release/acquire 原子计数加 midstate；CTA 内的 QK、V、OUT 和 stage 回收则由另一组 mbarrier/NamedBarrier 管理。`kda-cake-cute/impl/pkdw.py:638` `kda-cake-cute/impl/pkdw.py:738` `kda-cake-cute/impl/pkdw.py:1725`

midstate 的 dtype 由 host 精确决定：只有 H64/H96 且精确匹配 mixed 或 uniform-1024 谓词的拆分使用原生 FP32；其余需要 handoff 的精确拆分使用 BF16 中转，消费者再恢复成 FP32 master。`kda-cake-cute/impl/forward.py:972` `kda-cake-cute/impl/forward.py:977`

### 6.2 每次 launch 前为什么清 flags

精确拆分每次 `fwd` 都执行 `mfl.zero_()`，并把 device 端目标 epoch 固定为 1。这个清理发生在 compiled kernel 调用之前，二者使用当前 launch stream，因此不需要为精确 handoff 额外等待一个 host event。`kda-cake-cute/impl/forward.py:1055` `kda-cake-cute/impl/forward.py:1056` `kda-cake-cute/impl/forward.py:1057`

这也是 CUDA graph 语义的关键：如果调用方把这段 launch 捕获进 graph，`zero_` 和 kernel 都作为 stream 上的操作被记录，重放时会重新清 flags，而不是沿用上一次重放的 256 计数。这里的文件没有自行创建或持有 CUDA graph；graph 捕获由外层调用者负责。源码注释和 README 都以“清理与 kernel 一起被记录”为依据支持 eager/capture/replay 混用。`kda-cake-cute/impl/forward.py:1050` `README.md:85`

可选暖启动路径不使用这套 midstate flags；它使用每 plan 递增的 epoch 标记失败，并在 kernel 后记录、等待 event，以便 host 决定是否精确重算。不要把这两种 epoch 用途混为一谈。`kda-cake-cute/impl/forward.py:1049` `kda-cake-cute/impl/forward.py:1118`

## 7. 主要 buffer、TMA、SMEM、TMEM 与寄存器

### 7.1 host/device workspace

| 缓冲区 | 作用 |
| --- | --- |
| `cu32` | int32 序列边界；无变长输入时为 `[0,T]`，否则从公开 `cu_seqlens` 转换。`kda-cake-cute/impl/forward.py:383` `kda-cake-cute/impl/forward.py:387` |
| `soff/schain/spt0/sptn/ssrc/sdst` | 全是 int32 调度表；前两者描述 CTA 的 piece 范围与链号，后四者描述 token 窗口和状态路由。`kda-cake-cute/impl/forward.py:990` |
| `midstate` | `[nbuf,128,128]`，精确跨 CTA 状态中转；按上述路由选择 FP32 或 BF16。`kda-cake-cute/impl/forward.py:973` |
| `mflags` | `[nbuf]` int32 原子计数；仅精确 handoff 使用。`kda-cake-cute/impl/forward.py:980` |
| `failure_marker` | 每设备一个 pinned-host int32，供可选暖启动 proof failure 写入；同设备还缓存一个 CUDA event。`kda-cake-cute/impl/forward.py:328` `kda-cake-cute/impl/forward.py:332` |
| `exp_ws/expt/tprobe` | 分别用于调试导出 prep stage/表项和 device 计时；普通路径使用 dummy buffer，`EXPORT_` 默认关闭，`_TPROBE=0`。`kda-cake-cute/impl/forward.py:72` `kda-cake-cute/impl/forward.py:411` `kda-cake-cute/impl/pkdw.py:1887` |

### 7.2 SMEM 与 TMEM

每个 CTA 的主 SMEM arena 是 `5*40960` 字节，即五个 40 KiB stage；Qd/Kd/Ki、GCS、Gram/INV、V 等通过不同 typed/layout view 复用这些区域。另有 `2*32*128` 个 BF16 输出元素作为双缓冲，以及独立的 FP32 GT/RF/beta 表和 BF16 beta 镜像。`kda-cake-cute/impl/pkdw.py:318` `kda-cake-cute/impl/pkdw.py:448` `kda-cake-cute/impl/pkdw.py:451` `kda-cake-cute/impl/pkdw.py:452` `kda-cake-cute/impl/pkdw.py:457` `kda-cake-cute/impl/pkdw.py:472`

TMEM 按 2 的幂申请 512 列。主要视图包括：

- 从列 0 开始的 BF16 INP；
- 列 32 起的 FP32 VST；
- 列 64 起的 FP32 master，覆盖 128 列；
- 列 192 起的 FP32 OUT；
- 列 224 起的 FP32 U，U 消费后其区域复用为 BF16 residual；
- 列 256 起为五个 prep 实例的 FP32 Gram 窗口。`kda-cake-cute/impl/pkdw.py:316` `kda-cake-cute/impl/pkdw.py:659` `kda-cake-cute/impl/pkdw.py:670` `kda-cake-cute/impl/pkdw.py:679` `kda-cake-cute/impl/pkdw.py:687` `kda-cake-cute/impl/pkdw.py:690` `kda-cake-cute/impl/pkdw.py:698` `kda-cake-cute/impl/pkdw.py:1947`

这些别名关系由 barrier 和阶段顺序保护，不能只按“不同名字就是不同内存”理解。

### 7.3 TMA 与寄存器预算

`_launch_pkd` 为 Q/K/G/beta/V 建立 G2S TMA，为 OUT 建立 S2G TMA，另有调试 stage 导出 TMA。fixed 的 V 使用转置后的 MN-major staging view，varlen 保留原始 `[token,feature]` 布局；Q/K/G 在完整 chunk 走 TMA，尾块可直接从 global 读取。`kda-cake-cute/impl/pkdw.py:2772` `kda-cake-cute/impl/pkdw.py:2782` `kda-cake-cute/impl/pkdw.py:2785` `kda-cake-cute/impl/pkdw.py:2794` `kda-cake-cute/impl/pkdw.py:2797` `kda-cake-cute/impl/pkdw.py:2285`

公开 `fwd` 的 `reg_mode` 只会落到 1 或 2：

- mode 1：compute 160、epilogue 88；
- mode 2：compute 152、epilogue 96；
- 两种公开模式的 WG2 都 deallocate 到 24，prep 为 48。

这些数字来自各 warpgroup 的显式 register allocation/deallocation，不是根据 kernel 名猜出的预算。`kda-cake-cute/impl/forward.py:1081` `kda-cake-cute/impl/forward.py:1084` `kda-cake-cute/impl/pkdw.py:755` `kda-cake-cute/impl/pkdw.py:1190` `kda-cake-cute/impl/pkdw.py:1667` `kda-cake-cute/impl/pkdw.py:1925`

## 8. 读源码时先追哪些函数

| 顺序 | 函数/代码段 | 阅读目标 |
| --- | --- | --- |
| 1 | `forward.run` / `api.KDAForwardLaunch.launch` | 先确认输出分配、公开 API 的 exact 开关，不钻进优化注释。`kda-cake-cute/impl/forward.py:1143` `kda-cake-cute/impl/api.py:64` |
| 2 | `forward.fwd` | 看 `fixed/full_chunks/generic` 怎样产生，精确 flags 何时清零，正常路径何时同步。`kda-cake-cute/impl/forward.py:1010` |
| 3 | `forward._plan` | 看缓存键、plan 中每个对象的生命周期，以及 approximate/exact 的分岔。`kda-cake-cute/impl/forward.py:902` |
| 4 | `forward._piece_schedule` → `_exact_inline_schedule` | 追当前公开路径的整链 LPT、专用形状、通用 halving 和六张调度表。`kda-cake-cute/impl/forward.py:602` `kda-cake-cute/impl/forward.py:486` |
| 5 | `planner.plan_pieces` → `pack_bins`（可选路径） | 只在研究暖启动拆分时阅读；区分评分成本与最终装箱成本。`kda-cake-cute/impl/planner.py:212` `kda-cake-cute/impl/planner.py:179` |
| 6 | `forward._launch_forward` / `_get_compiled` | 看 tensor view、dtype、动态维度、编译键、dummy 编译后 launch 和当前 stream。`kda-cake-cute/impl/forward.py:339` `kda-cake-cute/impl/forward.py:107` |
| 7 | `pkdw._launch_pkd` | 看 MMA 的输入/累加类型、OperandSource、TMA layout，以及真正 grid/block/cluster。`kda-cake-cute/impl/pkdw.py:2602` |
| 8 | `_pkd` 开头至 TMEM view | 看 CTA 如何读 piece 表、五阶段 SMEM arena、mbarrier 初始化和 TMEM 别名。`kda-cake-cute/impl/pkdw.py:439` `kda-cake-cute/impl/pkdw.py:448` `kda-cake-cute/impl/pkdw.py:635` |
| 9 | PREP 主循环 | 按 gate/beta → Q/K norm/decorate → Gram → inverse → restore 的实际顺序读，不按文件头的历史阶段号猜。`kda-cake-cute/impl/pkdw.py:1999` `kda-cake-cute/impl/pkdw.py:2180` `kda-cake-cute/impl/pkdw.py:2272` `kda-cake-cute/impl/pkdw.py:2354` `kda-cake-cute/impl/pkdw.py:2400` `kda-cake-cute/impl/pkdw.py:2494` |
| 10 | WG2 的 MMA issuer 与 loader | 把 MMA1、MMA3、MMA4a/4b 的数学操作和 commit barrier 一一对应起来。`kda-cake-cute/impl/pkdw.py:1715` `kda-cake-cute/impl/pkdw.py:1812` |
| 11 | COMPUTE 与 EPILOGUE | 最后核对旧 state/衰减 state、residual、OUT 的舍入顺序和 final/mid state 所有权。`kda-cake-cute/impl/pkdw.py:755` `kda-cake-cute/impl/pkdw.py:1188` |
| 12 | 两处 producer release 与两处 consumer acquire | 单独核清跨 CTA 协议，避免与 CTA 内部流水线 barrier 混淆。`kda-cake-cute/impl/pkdw.py:856` `kda-cake-cute/impl/pkdw.py:1174` `kda-cake-cute/impl/pkdw.py:1277` `kda-cake-cute/impl/pkdw.py:1654` |

## 9. 性能数字、README 历史说明与待复核边界

README 报告的是 NVIDIA B300 上的上游测量：judge 的 CuTe 六负载几何平均加速比为 **2.786×**，另一个 `bench.py` 协议报告 **2.799×**；两者有各自的测量上下文，不能当成本文复测结果。`README.md:27` `README.md:40` `README.md:217` `README.md:228`

README 的 CuTe changes 还提到：累计 log-decay 表始终 FP32、Q/K 归一化与 decoration 在 FP32 中完成后落 BF16、拆分 flags 在每次 launch 前清理。本文已分别在实际 `gcs`、Q/K decoration 和 `mfl.zero_()` 代码中核对这些主线；至于注释里大量版本号、百分比和“某路线更快”，都只是源码中的历史记录，不构成新的性能证据。`README.md:78` `README.md:80` `README.md:82` `README.md:85`

有两个边界值得后续交叉复核：

1. **多设备编译缓存。** `_PLAN_CACHE` 的键显式含 `dev.index`，但 `_COMPILED` 的键列表没有显式设备字段。CuTe compiled callable 是否可安全跨设备复用，需要查 CuTe 的运行时规则或做多设备验证；本文没有运行，因而不把它直接判为 bug。`kda-cake-cute/impl/forward.py:911` `kda-cake-cute/impl/forward.py:922` `kda-cake-cute/impl/forward.py:132`
2. **注释与当前实现的时代差。** `planner.py` 文件头仍描述 M64 fallback，`pkdw.py` 文件头也保留旧的 MMA 发射方式；当前 `fwd` 的精确回退仍回到 `_launch_pkd` 这条 M128 主链，实际 recurrence issuer/MMA4 拆分也以前文所列控制流为准。修改代码时应以当前调用图为准，而不是以历史注释恢复旧架构。`kda-cake-cute/impl/planner.py:37` `kda-cake-cute/impl/forward.py:1123` `kda-cake-cute/impl/forward.py:193` `kda-cake-cute/impl/pkdw.py:1715`

总的来说，这份实现的核心不是某一个孤立的矩阵公式，而是三件事的配合：**host 把递推链整理成可执行的 piece 流，device 用五阶段流水线持续喂入 chunk，跨 CTA 时再用明确的状态与内存序协议保持精确路径的递推语义。**
