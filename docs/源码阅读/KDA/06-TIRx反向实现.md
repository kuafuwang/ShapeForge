# TIRx 反向实现：从前向保存量到六个梯度

> 源码快照：`kda-260927-kda`，提交 `f539baab8e46712eb03c88562fc9d9c4b0798aa3`。
> 主要阅读对象是 `kda-tirx-bwd/README.md` 与 `kda-tirx-bwd/kda_backward_packed.py`；为核对前向状态布局和仓库级 benchmark，也读了少量前向包装、前向状态加载代码与根目录 `bench.py`。
>
> 本文先做白话解释，再展开实现。未特别标注时，陈述是可从代码直接核对的事实；图和阶段划分属于**结构性归纳**；README 的说明会明确写成“README 说明”。**本次没有运行 GPU、正确性测试或性能基准，因此不报告本次测试结果、耗时或加速比。**

## 0. 先建立整体认识

这份实现不是“给原始输入接上 PyTorch 自动求导”，也不是一个接收任意形状的通用反向算子。它更像一台已经拿到前向中间资料的专用机器：

1. 调用方把前向保存的 `Aqk/Akk/g`、已归一化的 `q/k`、已激活的 `beta`，以及上游梯度 `do/dht` 放进 `data`，同时提供六个输出缓冲区。
2. `setup(data, B, T, H)` 固定这些张量的地址和形状，编译 kernel，建立调度表、临时空间和 TensorMap，并先真正执行一次。
3. 返回的 `launch()` 不返回新张量，而是重复覆盖 `data` 中的 `dq/dk/dv/db/dg/dh0`。
4. 形状规则整齐时可以走 **fused path**；有分组 value head 或不完整尾 chunk 时走 **persistent megakernel path**。
5. 每条路径都分 native 与 extended 两层。每次 launch 先做数值范围检查，再由设备端标志决定 native 是否退出、extended 是否接完整任务。fused 的 extended 层只启动一个计算 kernel；mega 则按 `native_mega → retry_mega → mega` 启动三个计算 kernel，其中 retry_mega 只补算少数 work item（`kda-tirx-bwd/kda_backward_packed.py:12505-12506,12577-12582`）。

入口和输出约定见 `kda-tirx-bwd/kda_backward_packed.py:12361-12400`、`kda-tirx-bwd/kda_backward_packed.py:12602-12604`；README 对同一约定的概述见 `kda-tirx-bwd/README.md:9-35`。

第一次读建议按“第 1 节接口 → 第 2 节路由 → 第 3 节数据流 → 第 4 节数值保护”前进，最后再看第 5～7 节的资源、测试和源码地图。几个词先按职责理解：

- **FLA** 是这里用于准备前向保存量并提供正确性参考的外部库。
- **native** 是默认先执行的设备内核；**extended** 是带额外数值稳定处理的完整备选内核，不是 Python 包装器。
- **scratch** 是反向计算过程中使用的临时缓冲区。

---

## 1. `setup(data, B, T, H) -> launch` 到底接收什么

### 1.1 三个标量参数不是全部形状信息

- `B` 必须为 1。
- `T` 是所有 packed sequence 的 token 总数。
- `H` 被赋给 `HQ`，表示 query/key head 数，也就是文档常说的 `Hqk`。
- `HV` 不从参数传入，而是取 `v.shape[2]`。
- 序列数 `N` 取 `initial_state.shape[0]`；序列边界来自 `cu_seqlens`。

这些赋值和检查集中在 `kda-tirx-bwd/kda_backward_packed.py:12361-12390`。若 `cu_seqlens is None`，代码在本机设备上构造 `[0, T]`；否则把它转换为该设备上的连续 `int64` 张量。其余输入和输出必须本身连续，否则抛出 `ValueError`，见 `kda-tirx-bwd/kda_backward_packed.py:12376-12399`。

### 1.2 输入是“已经准备好的张量”，不是原始前向参数

下面的形状按 `prepare_data` 和 `token_map/state_map` 的实际用法整理。`B=1`，所以 token 张量都带一个大小为 1 的 batch 维。

| `data` 键 | 代码中的形状与类型 | 在反向里的作用 |
| --- | --- | --- |
| `q`, `k` | `[1,T,HQ,128]`，BF16 | 前向保存的 L2-normalized query/key；不是未归一化的原始输入 |
| `v` | `[1,T,HV,128]`，BF16 | value，同时决定 `HV` |
| `beta` | `[1,T,HV]`，BF16 | 已经过激活的 update gate，不是激活前 logits |
| `Aqk`, `Akk` | 按 `[1,T,HV,64]` 的 token/head 布局编码，BF16 | 前向保存的 chunk 内交互矩阵；本反向入口直接消费，不从原始 gate 重新生成 |
| `g` | `[1,T,HV,128]`，FP32 | 每个 chunk 内、每个 value head/channel 的 base-2 累计对数门控 |
| `initial_state` | `[N,HV,128,128]`，FP32 | 每条序列、每个 value head 的初始递推状态，采用 **K-first** 布局 |
| `do` | `[1,T,HV,128]`，BF16 | 输出 `o` 的上游梯度 |
| `dht` | `[N,HV,128,128]`，FP32 | 最终状态的上游梯度，用于启动反向状态递推 |
| `scale` | 转为 Python `float` | query 相关计算使用的缩放 |
| `chunk_size` | 转为 Python `int`，必须等于 64 | 固定的 chunk 大小约定 |
| `cu_seqlens` | 连续 `int64` 偏移，或 `None` | packed sequence 边界 |

依据：入口解包见 `kda-tirx-bwd/kda_backward_packed.py:12362-12375`，测试数据的真实分配见 `kda-tirx-bwd/kda_backward_packed.py:12894-12932`、`kda-tirx-bwd/kda_backward_packed.py:12966-13000`，TensorMap 的逻辑视图见 `kda-tirx-bwd/kda_backward_packed.py:260-277`、`kda-tirx-bwd/kda_backward_packed.py:12408-12419`。

`prepare_data` 也展示了这个“prepared”过程：它先归一化 `q/k`、对 `beta` 做 sigmoid，用 FLA 的 `chunk_local_cumsum` 生成 `g`，再调用 FLA 的 `chunk_kda_fwd_intra` 并取 `outputs[4]`、`outputs[5]` 作为 `Aqk/Akk`，见 `kda-tirx-bwd/kda_backward_packed.py:12876-12892`、`kda-tirx-bwd/kda_backward_packed.py:12909-12930`、`kda-tirx-bwd/kda_backward_packed.py:12961-12964`、`kda-tirx-bwd/kda_backward_packed.py:12987-12988`。这段是测试/基准的数据准备器，不是 `setup` 每次 launch 都会做的前处理。

### 1.3 K-first 与前向 V-first：相同状态的不同存储顺序

白话地说，状态矩阵有 K、V 两个轴；把哪一个轴放在前面，会改变线性内存中相邻元素的含义。反向实现直接把 `initial_state` 当成 `[k][v]` 使用：

- `state_map` 把 `[n,128,128]` 描述为内层 V、外层 K 的视图，注释明确给出坐标 `(v0, 0, idx)`，见 `kda-tirx-bwd/kda_backward_packed.py:274-277`。
- `h0` 的地址写成 `((sequence * HV + hv) * D + k_channel) * D + v_channel` 的形式；反向状态梯度也沿相同布局读写，见 `kda-tirx-bwd/kda_backward_packed.py:1116-1128`、`kda-tirx-bwd/kda_backward_packed.py:1358-1374`。
- `setup` 只是 `h0.view(-1)` 后传入 kernel，没有替调用方做转置，见 `kda-tirx-bwd/kda_backward_packed.py:12533-12542`。

相反，前向 gist 的状态加载函数明确把外部块写成 `[v][k]`，并用 `v_idx * D` 计算地址，见 `kda-tirx/kda_fwd_varlen.py:643-669`。前向公开包装还接收原始 `g/beta/A_log/dt_bias`，返回 `out/final_state`，其 `prepare/run` 与本反向 API 不是同一个接口，见 `kda-tirx/kernel.py:38-57`；README 也在 `kda-tirx-bwd/README.md:34-35` 特别指出前向是 V-first。

因此，**不能把前向包装返回的对象直接当成反向的完整 `data`**：既缺 `Aqk/Akk/do/dht` 等输入，也要遵守反向要求的 K-first 状态约定。这里的“要转置”是对两种布局关系的说明；本反向 `setup` 本身并不执行这次转换。

### 1.4 形状和 head 限制

`D=128`、`CHUNK=64` 是模块常量，见 `kda-tirx-bwd/kda_backward_packed.py:104-105`。入口明确拒绝以下情况：`B != 1`、`chunk_size != 64`、`q.shape[-1] != 128`、`v.shape[-1] != 128`、`HV % HQ != 0`，见 `kda-tirx-bwd/kda_backward_packed.py:12377-12380`。

所以公开接口约定是：

- `B=1`，`K=V=128`，chunk 固定为 64；
- 支持 grouped value heads，关系为 `G = HV / HQ` 且必须是整数；
- packed sequence 可以带不足 64 个 token 的尾 chunk；
- kernel 装饰器固定 `arch="sm_100a"`，测试/基准辅助也会按 `KERNEL_META` 只接受这一运行架构，见 `kda-tirx-bwd/kda_backward_packed.py:464-469`、`kda-tirx-bwd/kda_backward_packed.py:12616-12624`、`kda-tirx-bwd/kda_backward_packed.py:13018-13027`。

一个校验边界值得写清：上述条件直接检查了 `q` 和 `v` 的最后一维，没有在这里逐个验证所有张量的完整形状、dtype、有限性或 `k` 与 `q` 的一致性。`K=128` 仍是由 `D`、TensorMap 和 FLA prepared-tensor 约定共同要求的输入条件，不应把这处入口理解为完整的通用参数验证器。

---

## 2. 两条主路径，以及 native/extended 两层

### 2.1 路径选择的唯一运行时条件

`setup` 在 `HQ == HV`、`HV % 8 == 0` 且所有序列都恰好由完整 64-token chunk 组成时选择 fused path；其余情况进入 megakernel path。这个判断同时出现在 `mega_dispatch` 和分支条件中，见 `kda-tirx-bwd/kda_backward_packed.py:12422-12428`、`kda-tirx-bwd/kda_backward_packed.py:12446-12456`。

| 条件 | fused path | persistent megakernel path |
| --- | --- | --- |
| Q/K 与 V head 数 | 必须 `HQ == HV` | 允许 `HV = G * HQ` |
| head 数整除要求 | `HV % 8 == 0` | 不要求被 8 整除 |
| 尾 chunk | 每条序列都不能有 partial tail | 支持 partial tail，并在加载/写回处 mask |
| 工作单位 | 每条 `(sequence, head)` chain | 每条 `(sequence, value_head)` 有前向、反向两条 stream；另有 `(chunk, qk_head)` item |
| 中间状态梯度 | 在一条 chain 的 TMEM 中保持反向 `DH` | 额外写 `dhsnap`，供独立 chunk item 读取 |
| CTA 数 | `min(num_sms, N*HV)` | `min(num_sms, 2*N*HV + total_chunks*HQ)` |

CTA 计算见 `kda-tirx-bwd/kda_backward_packed.py:12447-12449`、`kda-tirx-bwd/kda_backward_packed.py:12513-12519`。README 对路径条件的简述见 `kda-tirx-bwd/README.md:44-46`，与代码一致。

### 2.2 “wrapper”不是 Python 包装调用，而是另一份完整设备 kernel

本文把 `make_mega_kernel` / `make_fused_kernel` 称为 extended 层，以避免产生误解。它们不是先在 host 上调用 native、再做一点修补的包装函数，而是各自生成一个完整 kernel：

- native mega/fused 发现全局范围标志含 mask `1` 时直接 `Return`；否则执行较轻量的主计算，见 `kda-tirx-bwd/kda_backward_packed.py:512-525`、`kda-tirx-bwd/kda_backward_packed.py:7234-7247`。
- extended mega/fused 在没有需要处理的 diagonal 标志时退出；否则执行带 stable 处理的完整版本，见 `kda-tirx-bwd/kda_backward_packed.py:3418-3453`、`kda-tirx-bwd/kda_backward_packed.py:9271-9300`。
- 两份 mega 的 warp 角色相同，但寄存器预算不同：native 的 8 个计算 warp 为 208 registers、辅助组为 88；extended 分别为 232 和 40，见 `kda-tirx-bwd/kda_backward_packed.py:538-545`、`kda-tirx-bwd/kda_backward_packed.py:3458-3465`。fused 对应数值为 208/88 与 240/24，见 `kda-tirx-bwd/kda_backward_packed.py:7269-7276`、`kda-tirx-bwd/kda_backward_packed.py:9308-9315`。这是代码中的资源配置，不是本文测得的性能结论。

下面的路由图是**结构性归纳**，但每个分支都对应 `setup` 的实际 launch 顺序：

```mermaid
flowchart TD
    A["data：prepared 输入 + 六个输出缓冲区"] --> S["setup：校验、分配 scratch、TensorMap、调度表、编译"]
    S --> D["先 run 一次并 synchronize，再返回 launch"]
    D --> L["launch：epoch 递增；图捕获时先清 ready flags"]
    L --> G["range guard：写 mask 1 / 2"]
    G --> R{"HQ==HV，HV%8==0，且全部 full chunks？"}

    R -->|"是：fused"| NF["native_fused：有 mask 1 则整体退出；否则 pass1 + pass2"]
    NF --> EF["fused extended：无 mask 1 则退出；否则重跑完整任务"]
    EF --> O["覆盖 dq/dk/dv/db/dg/dh0"]

    R -->|"否：mega"| NM["native_mega：有 mask 1 则整体退出；否则 streams + items"]
    NM --> Q["扫描 dAqk 对角；需要时写 mask 4 和 retry queue"]
    Q --> RM["retry_mega：仅处理 queue 中 item，覆盖 dq/dk/dg"]
    RM --> EM["mega extended：无 mask 1 则退出；否则重跑完整任务"]
    RM --> O
    EM --> O
```

实际调用顺序分别是 `native_fused -> fused` 和 `native_mega -> retry_mega -> mega`，见 `kda-tirx-bwd/kda_backward_packed.py:12497-12506`、`kda-tirx-bwd/kda_backward_packed.py:12569-12582`。

注意全局路由和局部数值处理是两个层次：任一 guard entry 的 mask `1` 经各 CTA 汇总后，都会让 native **整次 kernel** 退出，再由 extended 承担完整工作；进入 extended 后，才由逐 channel 的 `strong/state_strong` 决定哪些通道使用额外稳定路径。不能把它误读成“native 已算完其他序列，extended 只补一个 channel”。

### 2.3 152 CTA / 768 chain 特化与默认 SM 计划

fused 的 chain 数是 `N*HV`。默认 CTA 数跟随 `hardware_num_sms()`，再与 chain 数取最小值，不是固定写死 152。只有两个条件同时成立时才采用保留的调优类别：

```text
num_ctas == 152 且 num_chains == 768
```

对应代码为 `kda-tirx-bwd/kda_backward_packed.py:12213-12215`、`kda-tirx-bwd/kda_backward_packed.py:12447-12454`。`SCHEDULE_CLASSES = [(40,6,2), (80,5,5), (32,4,9)]` 是**调度参数数据**，每项表示 `(CTA 数量, 每 CTA 的 pass-2 chain 数, pass-1 chain 数)`；CTA 数合计 152，两种 chain 都合计 768，见 `kda-tirx-bwd/kda_backward_packed.py:12129-12139`。其他 CTA/chain 组合走 `"legacy"` 分配规则。

`build_schedule` 负责把 chain 实际分配给各 CTA，并断言两类 chain 的总数都恰好覆盖输入；`build_schedule_tensor` 再生成每行的：

```text
[n_p2, n_p1, p2_chain..., p1_chain...]
```

并返回扁平化、移动到设备的 `int32` 表以及 `maxp2/maxp1`，见 `kda-tirx-bwd/kda_backward_packed.py:12132-12211`。所以“152/768 表”不是 kernel 内一大段需要逐项抄读的指令；静态数据是上述三类参数，真正的分配逻辑在两个 builder 中，运行时表则是 builder 的输出。

`build_kernels_for_shape` 是 trace-only 的离线构建入口：默认同样按硬件 SM 数规划，始终构造 guard/native mega/extended mega，并在 head 条件满足时构造两份 fused kernel；它不分配运行 scratch，也不启动计算，见 `kda-tirx-bwd/kda_backward_packed.py:12330-12352`。它只接收 head/chain 信息，无法判断序列是否有尾 chunk，因此**离线是否生成 fused kernel 不等于运行时一定选择 fused path**。

---

## 3. 前向保存量怎样流过反向

这一节只解释代码中能看到的数据流，不试图从数十个共享内存/TMEM 别名还原整套 KDA 数学证明。

### 3.1 先重建每个 chunk 所需的状态资料

两条路径都需要 chunk 边界处的状态 `hsnap` 和 BF16 的 `2^g` 缓存 `egcache`。它们不是调用方输入，而是 `setup` 分配、每次反向 launch 内重新产生的中间量。

以 mega 的 `fwd_body/f_tiles` 为例，对 chunk 最后有效行的对数门控记作 `g_end`，对第 `i` 行记作 `g_i`，代码直接构造以下 tile：

- `kg = k * 2^(g_end - g_i)`；
- `kbg = k * beta * 2^g_i`；
- 初始 `vb = v * beta`；
- 同时把 BF16 舍入后的 `2^g_i` 写入 `egcache`；
- 尾 chunk 的无效行被置零或阻止写回。

这些操作见 `kda-tirx-bwd/kda_backward_packed.py:1022-1120`。随后 MMA warp 使用保存的 `Akk` 形成 `W/U`，结合 chunk 开始时的状态产生 `Vn`，再更新递推状态；chunk 开始状态被快照到 `hsnap`，见 `kda-tirx-bwd/kda_backward_packed.py:2340-2426`。状态存储和 forward-ready 标志的发布位于 `kda-tirx-bwd/kda_backward_packed.py:2737-2764`。

这里有两个容易读错的点：

1. `Akk` 确实参与状态重算；`Aqk` 主要在后续反向 chunk 计算中使用。
2. `F_VB` 等共享内存位置会被后续 `Vn` 覆盖复用，不能把变量名 `vb` 当成整个阶段始终不变的数学张量。本文因此只把上述式子当作局部 tile 的代码含义，不继续凭空补出完整前向公式。

fused pass 1 做同类工作，但按 host schedule 遍历分配给本 CTA 的 chain。它用 identity MMA 把原始 K 转成 channel-major TMEM，准备 gate 缩放 tile，写每个 chunk 的 `hsnap/egcache`，见 `kda-tirx-bwd/kda_backward_packed.py:7445-7687`、`kda-tirx-bwd/kda_backward_packed.py:7688-7808`。整条 chain 的快照都写完后，`p1_storer` 才以 release store 把该 chain 的 ready flag 置为当前 `epoch`，见 `kda-tirx-bwd/kda_backward_packed.py:7894-7924`。

### 3.2 `dht` 启动反方向的状态梯度递推

mega 把每条 `(sequence,hv)` 的 backward stream 单独列为工作。`bwd_body` 从最后一个 chunk 向第一个 chunk 走：

- 最后一个 chunk 从 `dht` 读初始 `DH`；之后的 chunk 读取上一站留下的 TMEM `TM_DH`；
- 每个 chunk 读取 `q/k/do/g/beta/Aqk/Akk`，准备反向 tile；
- 当前 chunk 的 `DH` 按 chunk-end decay 处理，同时形成供 work item 使用的 `dhsnap`；
- 处理到第一个 chunk 后，把最终的 `TM_DH` 写入调用方的 `dh0`。

对应主体见 `kda-tirx-bwd/kda_backward_packed.py:1249-1500`，其中 `dht` 的读取在 `kda-tirx-bwd/kda_backward_packed.py:1358-1374`，`dh0` 写出在 `kda-tirx-bwd/kda_backward_packed.py:1467-1476`。反向 MMA 中可以看到 `do` 与 masked `Aqk` 形成 `dv2` 的一部分、`dhb` 与另一 tile 累加，以及更新 `TM_DH`，见 `kda-tirx-bwd/kda_backward_packed.py:2438-2472`。

fused 不为每个 chunk 分配 `dhsnap`。其 pass 2 在一条 chain 内反序遍历 chunk，直接把 `DH` 保持在 `TM_DH`：最后一个 chunk 从 `dht` 读，之后持续更新，chain 结束写 `dh0`，见 `kda-tirx-bwd/kda_backward_packed.py:8150-8250`、`kda-tirx-bwd/kda_backward_packed.py:8725-8738`。这是 fused 与 mega 在中间状态生命周期上的实质差别。

### 3.3 chunk work item 怎样使用 `Aqk/Akk/g/do/dht`

mega 的 item 以 `(chunk,hq)` 为单位，并依次遍历它下面的 `G=HV/HQ` 个 value head。loader 为每个 `hv` 读取：

- `q/k` 使用 `hq`，`v/do/g/egcache` 使用 `hv`；
- 该 chunk 的 `Aqk/Akk`；
- 该 chunk 的 `hsnap` 与 `dhsnap`；
- `beta` 由标量 lane load 读入共享内存。

实际 TMA 读取见 `kda-tirx-bwd/kda_backward_packed.py:3143-3270`。item 开始前会等待该 value head 的 forward 与 backward stream 都发布到所需 chunk，见 `kda-tirx-bwd/kda_backward_packed.py:3102-3141`。

从计算主体可以可靠地整理出以下依赖关系：

| 输入或中间量 | 代码中的去向 |
| --- | --- |
| `g` | 在状态重算中生成 `egcache`；item 用缓存的 `2^g` 及其倒数构造 Q/K 相关 tile，stable 分支还会重新读取原始 FP32 `g` |
| `Aqk` | 与 `do` 的 MMA 形成 `dv2` 的一项；item 还生成并 mask `dAqk` 中间矩阵，供后续 Q/K 梯度链使用 |
| `Akk` | 参与状态重算的 `W/U/Vn`，也参与 item 中的 `Vn/X/Y` 和 K 梯度相关 MMA |
| `do` | 进入 `dv2`、`dAqk`、Q 的状态项以及 `DH` 更新，不只是 `dv` 的输入 |
| `dht` | 不直接出现在每个 item 的公式里，而是先经 backward recurrence 变成该 chunk 的 `DH/dhsnap`，再由 item 消费 |
| `hsnap` | 提供 chunk 开始状态，参与 `Z`、状态到 Q/K 的项以及 `dg` 的状态点积项 |

例如，模块注释把 folded intermediate 写为 `Z = vb - h^T kbg`，与 item 的 `h/T3` 累加到已有 `vb` 的 MMA 对应，见 `kda-tirx-bwd/kda_backward_packed.py:49-53`、`kda-tirx-bwd/kda_backward_packed.py:2968-2971`。`do + Aqk`、`dAqk`、`X/Y` 等实际 MMA 顺序见 `kda-tirx-bwd/kda_backward_packed.py:2973-3073`。

下面是**结构性数据流图**，不是额外声称的一套数学公式：

```mermaid
flowchart LR
    subgraph R1["每个 sequence/value-head 的状态资料重建"]
        KVB["k/v/beta/g"] --> TILES["kg/kbg/vb 与 BF16 2^g cache"]
        AKK1["saved Akk"] --> REC["forward recurrence：W/U/Vn/state update"]
        TILES --> REC
        H0["K-first initial_state"] --> REC
        REC --> HS["hsnap：chunk 开始状态"]
        TILES --> EG["egcache"]
    end

    subgraph R2["反方向状态梯度"]
        DHT["dht"] --> DH["从尾 chunk 到头 chunk 的 DH"]
        QKDO["q/k/do/g/beta"] --> DH
        A2["saved Aqk/Akk"] --> DH
        DH --> DHS["mega：dhsnap；fused：chain 内 TMEM DH"]
        DH --> DH0["dh0"]
    end

    HS --> ITEM["每个 chunk/qk-head item；mega 内遍历 grouped value heads"]
    EG --> ITEM
    DHS --> ITEM
    SAVED["q/k/v/beta/do/Aqk/Akk"] --> ITEM
    ITEM --> MID["Z/DV2/Vn/dAqk/dAkk/X/Y 等中间 MMA"]
    MID --> OUT["dq/dk/dv/db/dg"]
```

这里最重要的理解是：**反向并不是只用 `do` 乘几个保存矩阵就结束。它先恢复跨 chunk 的状态信息，再在 chunk 内联合使用状态、状态梯度和保存的交互矩阵。**

### 3.4 六个梯度分别怎样写出

输出在 `prepare_data` 中由调用侧预先分配：`dq/dk` 为 FP32，`dv` 为 BF16，`db/dg/dh0` 为 FP32，见 `kda-tirx-bwd/kda_backward_packed.py:12989-13000`。

| 输出 | 代码中的写回方式 |
| --- | --- |
| `dq` | item 的 Q 状态项与 chunk 内项组合后，乘 gate/scale 等因子写出。mega 在 `G>1` 时把各 value-head 的贡献暂存到 TMEM 并累加，只有最后一个 `gi` 写全局内存；见 `kda-tirx-bwd/kda_backward_packed.py:2031-2050`、`kda-tirx-bwd/kda_backward_packed.py:2088`。fused 没有 head-group 归约，直接写 FP32，见 `kda-tirx-bwd/kda_backward_packed.py:8562-8567`。 |
| `dk` | 组合状态项、倒数 gate 项、`beta` 与 chunk 内项后写出；mega 复用同一个 `emit_group_output` 做跨 value-head 累加，见 `kda-tirx-bwd/kda_backward_packed.py:2093-2157`。fused 直接写回见 `kda-tirx-bwd/kda_backward_packed.py:8642-8647`。 |
| `dv` | `pass_a` 从相应累加器乘 `beta` 并转 BF16，按 value head 写出；mega 对 partial tail 的每一行做 `rows` 判断，见 `kda-tirx-bwd/kda_backward_packed.py:1910-1955`。fused full-chunk 写出见 `kda-tirx-bwd/kda_backward_packed.py:8420-8463`。 |
| `db` | 先累积 V 相关项，再加入 K 相关项，经共享内存/warp shuffle 归约后按 token/value head 写 FP32，见 `kda-tirx-bwd/kda_backward_packed.py:1985-2018`、`kda-tirx-bwd/kda_backward_packed.py:2160-2195`。 |
| `dg` | 先把 Q/K 相关的逐位置贡献放进 `dgv`，再与状态点积 `dgk/dgk_k`、suffix 累积和另一半 warpgroup 的偏移组合，按 `[token,hv,channel]` 写出，见 `kda-tirx-bwd/kda_backward_packed.py:2197-2225`。这里不应把 `dg` 简化成某一个局部乘积。 |
| `dh0` | 反向状态递推走完一条 `(sequence,hv)` chain 后，从最终 `TM_DH` 写出，见 `kda-tirx-bwd/kda_backward_packed.py:1467-1476`、`kda-tirx-bwd/kda_backward_packed.py:8725-8738`。 |

mega 的 item-only retry 有特殊边界：`num_streams=0`，只读 compact queue 中的全局 item 编号；`dv/db` 的全局 store 被 `if not item_only` 排除，最终覆盖的是 `dq/dk/dg`。入口注释也明确说明复用 native 的 recurrence snapshots、保留 native 的 `dv/db`，见 `kda-tirx-bwd/kda_backward_packed.py:3448-3453`、`kda-tirx-bwd/kda_backward_packed.py:3743-3762`、`kda-tirx-bwd/kda_backward_packed.py:4965-4974`、`kda-tirx-bwd/kda_backward_packed.py:6031-6036`、`kda-tirx-bwd/kda_backward_packed.py:12578-12582`。

### 3.5 为什么没有 `dA/dbias` 返回值

`setup` 只解包六个输出，返回的 `launch` 也没有 Python 返回值；结果通过调用方缓冲区体现。FLA reference helper 接收 `chunk_kda_bwd` 的八元返回，但明确要求 prepared-gate 情况下 `dA is None` 且 `dbias is None`，随后只返回六个梯度，见 `kda-tirx-bwd/kda_backward_packed.py:13030-13051`。

所以这里要区分三件事：

- kernel 内部的 `dAqk/dAkk` 是计算中间量；
- 对外接口没有 `dA` 输出；
- 输入已经是激活后的 `beta` 和准备好的 `g`，本接口也不返回 `dbias`。

README 在 `kda-tirx-bwd/README.md:28-32` 对这一点有直接说明。

---

## 4. 数值保护：谁触发、谁退出、谁改走稳定计算

### 4.1 `make_range_guard` 不是泛化的 NaN 检查器

guard 的 grid 是 `N * HV * PARTS`，每个 CTA 有 4 个 warp；`PARTS=min(16,max(1,ceil(1024/num_chains)))`。它扫描每个 chain 的 chunk-end `g`，并把结果写到 `range_flags`，见 `kda-tirx-bwd/kda_backward_packed.py:335-374`、`kda-tirx-bwd/kda_backward_packed.py:12297-12299`。

| 写入 mask | 触发条件 | 目的 |
| --- | --- | --- |
| `1` | 任一被检查的 chunk-end gate `< -4.0` | 表示存在强衰减链；native kernel 整体退出，extended kernel 承担完整计算 |
| `2` | 在检测到强 gate 的 entry 中，发现 `abs(v)>4` 或 `abs(do)>4`（按 BF16 位模式严格比较），或 `abs(h0)>1` / `abs(dht)>1`（按 FP32 位模式严格比较） | 表示输入幅度超出有界 stable 优化假设，使 `range_safe=False` |
| `4` | 不是 guard 写的；native mega 在 item 的 BF16 `dAqk` 对角绝对值 `>=8` 时设置，并把 item 放进 retry queue | 让 item-only extended specialization 补算该 item 的 `dq/dk/dg` |

guard 的阈值和位运算见 `kda-tirx-bwd/kda_backward_packed.py:375-425`，retry 检测和入队见 `kda-tirx-bwd/kda_backward_packed.py:3033-3086`。

mask `2` 的幅度扫描只在相应 entry 已检测到强 gate 时执行，见 `kda-tirx-bwd/kda_backward_packed.py:385-421`。因此这套机制是针对特定稳定算法的守护，不是对全部输入做完整有限性、单调性或范围证明。模块注释所述“gate 有限、非正、chunk 内单调”等仍属于输入前提，见 `kda-tirx-bwd/kda_backward_packed.py:60-68`。

### 4.2 `range_allowed`、`range_safe` 与 `diagonal_needed` 是三件事

`setup` 仅根据最长序列是否不超过 4096 来设置 `range_allowed`：

```python
range_allowed = int(max_sequence_length <= 4096)
```

见 `kda-tirx-bwd/kda_backward_packed.py:12431-12432`。extended kernel 中：

- `range_safe = (没有任何 mask 2) and range_allowed`；
- 完整 mega/fused 的 `diagonal_needed` 来自 mask `1`；
- item-only retry 的 `diagonal_needed` 来自 mask `4`。

见 `kda-tirx-bwd/kda_backward_packed.py:3418-3447`、`kda-tirx-bwd/kda_backward_packed.py:9271-9299`。

因此，序列超过 4096 并不会被 `setup` 拒绝，而是使 extended 内部不能使用 `range_safe` 所代表的有界优化。也不要把 `range_safe=True` 理解为“没有强衰减”：强衰减由 mask `1` 路由，输入幅度和序列长度则决定安全范围。

### 4.3 `_needs_stable`：按 BF16 缓存后的值判断，而不是只比较原始 `g`

几个小函数共同定义 stable 判定：

- `_gate_offset(g_last, range_safe)`：仅在 `range_safe` 且 `-160 <= g_last < -80` 时给指数加 80，否则加 0；
- `_gate_floor(range_safe)`：安全范围使用约 `2^-80` 的 `8.271806125530277e-25`，否则使用 `1/16`；
- `_needs_stable`：先算 `2^(g_last+offset)`，**舍入成 BF16 再转回 FP32**，然后与 floor 做严格 `<` 比较；
- `_state_needs_stable`：不加 offset，按 BF16 舍入后的 `2^g_last < 1/16` 判定，专门让状态快照的生产者与消费者使用相同边界。

完整实现见 `kda-tirx-bwd/kda_backward_packed.py:302-333`。

白话解释：直接对非常小的 `2^g` 求倒数，或者把它继续塞进 BF16 MMA，容易丢失有效信息。代码不是简单地“遇到负数就稳定化”，而是在实际缓存精度和公共指数平移之后判断风险。安全范围内，某些 `-160` 附近的通道可先共同平移 80，再在混合累加器中补偿；超出假设时则退回更保守的表示。

### 4.4 状态递推与 chunk 内稳定路径分开处理

**状态快照层面。** extended backward recurrence 在 `_state_needs_stable(g_end)` 为真时保留未缩放的 DH 快照，同时递推状态仍使用缩放后的表示，见 `kda-tirx-bwd/kda_backward_packed.py:4213-4228`、`kda-tirx-bwd/kda_backward_packed.py:4317-4340`。item 消费端用缓存的 chunk-end decay `<1/16` 判定 `state_strong`，需要时从原始 `g` 计算有界的 `2^(g_end-g_i)`，而不是对极小的缓存值直接取倒数，见 `kda-tirx-bwd/kda_backward_packed.py:4580-4602`、`kda-tirx-bwd/kda_backward_packed.py:4628-4658`。

**chunk 内层面。** `_needs_stable` 产生逐 channel 的 `strong`。需要 stable 的通道会缓存相邻 token 的 FP32 gate 差及 Q/K 值，再用相邻衰减的乘积做双向扫描；代码还在衰减精确变为零时停止无贡献的扫描。对应的缓存、协同扫描与输出修正位于 `kda-tirx-bwd/kda_backward_packed.py:5029-5158`、`kda-tirx-bwd/kda_backward_packed.py:5337-5803`，最终与常规状态项合并见 `kda-tirx-bwd/kda_backward_packed.py:5846-6003`。

在非 `strong` 但 `range_safe & diagonal_needed` 的情况下，代码还会重建更精确的 gate tile、补偿公共指数平移，并恢复 BF16 乘法舍入残差，见 `kda-tirx-bwd/kda_backward_packed.py:5037-5158`。这说明 extended 并非一律走最保守慢路径，而是按通道和范围混合使用缓存、修正与直接衰减。

### 4.5 大对角的两种处理：mega 重试，fused native 内联扣除

- **native mega**：helper warp 检查 BF16 `dAqk` 对角，绝对值至少为 8 的 item 入队；随后 `make_retry_mega_kernel` 只是 `make_mega_kernel(..., item_only=True)`，见 `kda-tirx-bwd/kda_backward_packed.py:3033-3086`、`kda-tirx-bwd/kda_backward_packed.py:7162-7164`。
- **extended**：先把对角保存下来并将矩阵对角置零，再通过 `add_diagonal` 把 Q/K 对角贡献放回 `dq/dk`；模块注释说明这些 Q/K 对角贡献在 `dg` 中因解析抵消而省略，见 `kda-tirx-bwd/kda_backward_packed.py:4785-4814`、`kda-tirx-bwd/kda_backward_packed.py:5833-5844`、`kda-tirx-bwd/kda_backward_packed.py:78-83`。
- **native fused**：没有这套全局 retry queue。MMA helper 先把同样的 BF16 对角备份到片上 `s_beta1`，epilogue 在生成 `dg` 时扣除相应 Q/K 对角项，同时保留 `dq/dk` 的贡献，见 `kda-tirx-bwd/kda_backward_packed.py:8895-8904`、`kda-tirx-bwd/kda_backward_packed.py:8568-8600`、`kda-tirx-bwd/kda_backward_packed.py:8650-8683`。

这些分支的目的都是避免数值相消或缓存倒数破坏结果；本文只描述代码路径，不把源码注释中的“exact”扩大解释为本次已做数学等价证明。

---

## 5. 调度、scratch、TensorMap 与 launch 生命周期

### 5.1 megakernel 的 host 表和 GPU 动态领取

`build_mega_tables(lens,HQ,HV,num_ctas)` 生成三张 host 表，再搬到设备：

| 表 | 内容与顺序 |
| --- | --- |
| `stream_tab` | backward streams 在前、forward streams 在后；各自按序列长度降序、value head 升序。打包为 `(is_fwd<<30) | (seq<<15) | hv` |
| `item_tab` | 每个 `(seq,chunk)` 一项，按预测的两条 recurrence stream 就绪时间排序；设备 item 再以 `hq` 为最快变化维展开 |
| `seq_tab` | 每条序列 `[bos,len,nch,chunk_base]` 四个 `int32` |

它用 heap 模拟首批可用 CTA，估计 stream 开始时间；chunk 的就绪顺序取 forward 与 backward 发布时间的较大者。partial tail 还考虑共享同一个 64-token TMA tile 的后续序列，见 `kda-tirx-bwd/kda_backward_packed.py:12217-12282`。

设备端不是简单地把第 `i` 个 CTA 永久绑定到第 `i` 块全部工作。初始工作号为 `cta`，之后 loader 用 `stream_counter[0]` 的 GPU 范围原子加领取下一项，再通过 4 槽共享内存 ring 发布给本 CTA 的各个 warp role，见 `kda-tirx-bwd/kda_backward_packed.py:857-877`。12 个 warp 被分为 8 个计算 warp，以及 loader、MMA、w10、w11 四个辅助 warp；它们沿同一工作序列协同，见 `kda-tirx-bwd/kda_backward_packed.py:538-545`。

每个 forward/backward stream 在快照全局可见后，以 release store 发布带 epoch 的 64 位进度：

```text
(epoch << 32) + 已完成的 chunk 步数
```

item loader 等到 forward 进度至少 `n+1`、backward 进度至少 `nch-n` 后才读对应快照，见 `kda-tirx-bwd/kda_backward_packed.py:2755-2787`、`kda-tirx-bwd/kda_backward_packed.py:3102-3141`。最后一个完成 kernel 的 CTA 会重置工作计数器；item-only kernel 还重置 retry 计数，见 `kda-tirx-bwd/kda_backward_packed.py:7147-7156`。

### 5.2 fused 的 host schedule 与跨 CTA ready flag

fused 不使用 mega 的原子工作表，而是直接读取 `build_schedule_tensor` 生成的每-CTA chain 列表。每个 CTA 先执行自己的 pass-1 列表，再执行自己的 pass-2 列表；pass 1 的负责 CTA 不一定是 pass 2 的负责 CTA，因此 pass 2 会按 chain 等待 `flags[work] == epoch`，见 `kda-tirx-bwd/kda_backward_packed.py:7249-7267`、`kda-tirx-bwd/kda_backward_packed.py:7922-7924`、`kda-tirx-bwd/kda_backward_packed.py:8968-8976`。

pass 2 对每条 chain 从最后 chunk 向第一 chunk 处理，同时完成 chunk 内梯度与 `DH` 递推。所谓 persistent，是指 CTA 在一个 kernel 内连续处理调度给它的多条 chain，而不是每个 chunk 都另起一次 kernel。

### 5.3 `setup` 分配的 scratch 都是什么

| 对象 | 大小/类型 | 生命周期和用途 |
| --- | --- | --- |
| `hsnap` | `[ceil(T/64)+N,HV,128,128]`，BF16 | 两条路径共有；保存 chunk 开始状态，fused pass 2 / mega item 再读 |
| `egcache` | `[1,T,HV,128]`，BF16 | 两条路径共有；保存每次 launch 重建的 `2^g` 缓存 |
| `dhsnap` | 与 `hsnap` 同形，BF16 | 仅 mega；保存每个 chunk 的反向状态梯度快照 |
| `flags` | fused：`N*HV` 个 `int32`；mega：`2*N*HV` 个 `int64` | chain/chunk 就绪标志，带 epoch，避免普通 repeat launch 误读上一代结果 |
| `stream_counter` | 4 个 `int32`，初始为 0 | mega 动态工作领取和 CTA 完成计数 |
| `sched` | 扁平 `int32` | 仅 fused；每-CTA pass-1/pass-2 chain 表 |
| `stream_tab/item_tab/seq_tab` | 设备 `int32` | 仅 mega；stream、item 和序列元数据 |
| `range_flags` | guard entry 加可选 retry queue，`int32` | 每次 launch 写范围标志；mega 还保存 retry 数量和 item 编号 |

分配见 `kda-tirx-bwd/kda_backward_packed.py:12404-12430`、`kda-tirx-bwd/kda_backward_packed.py:12446-12455`、`kda-tirx-bwd/kda_backward_packed.py:12511-12530`。retry queue 的容量是 `total_chunks*HQ`，即每个原生 item 至多入队一次，见 `kda-tirx-bwd/kda_backward_packed.py:12422-12430`。

### 5.4 TensorMap 在 setup 时绑定地址

`AlignedTensorMap` 用 `ctypes` 分配 192 字节存储，并把描述符指针对齐到 64 字节；`encode_tensor_map` 通过 TVM runtime 的 `runtime.cuTensorMapEncodeTiled` 编码，见 `kda-tirx-bwd/kda_backward_packed.py:228-258`。

`token_map` 把 `[T,H,inner]` 看作 `(inner,T,H)`，kernel 坐标为 `(channel_or_inner, token, head)`；`state_map` 给状态快照建立 TMA 视图，见 `kda-tirx-bwd/kda_backward_packed.py:260-277`。fused 还单独建立 `beta_map`，把 8 个 head 作为一个 inner box，这与 fused 要求 `HV%8==0` 一致，见 `kda-tirx-bwd/kda_backward_packed.py:12457-12459`。

这些描述符持有 `setup` 当时的 `data_ptr`，参数元组也把输入、输出和调度缓冲区展平固定下来。`launch` 适合在同一批缓冲区上重复计算，不是每次接收新张量的函数。代码通过 `run._keep_alive` 保留参数、maps、scratch 和表，防止它们被提前释放，见 `kda-tirx-bwd/kda_backward_packed.py:12508-12509`、`kda-tirx-bwd/kda_backward_packed.py:12584-12598`。

### 5.5 编译缓存、首次 dry-run 与 repeat launch

`_KERNEL_CACHE` 是进程内字典，键为 `(kind,*key_args)`：guard 以 `(HV,PARTS)` 区分，mega 以 `(HQ,HV)` 区分，fused 还包含 `sched_maxp2/sched_maxp1`。未命中时调用对应 builder，再用 `tvm.compile(...,tir_pipeline="tirx")` 编译；mega/retry 的 `TVM_CUDA_PTXAS_REG_LEVEL` 暂设为 5，其余为 10，结束后恢复原环境变量，见 `kda-tirx-bwd/kda_backward_packed.py:12280-12327`。

`_target` 优先采用编译准备环境，其次采用已初始化的 CUDA 设备能力，否则回退到 `sm_100a`；这个 helper 本身尽量不在未初始化时唤醒 CUDA，见 `kda-tirx-bwd/kda_backward_packed.py:12284-12295`。

一次完整生命周期是：

1. `setup` 编译 guard 和本路径 kernel，分配 scratch、编码 maps、生成表；
2. 定义闭包 `run`，把 `args`、路径专用 scratch 和表绑定进去；
3. **立即调用一次 `run()`，再 `torch.cuda.synchronize(device)`**；
4. 返回这个闭包。以后每次 `launch()` 都递增 `epoch`，重新执行 guard 和本路径 kernel，覆盖六个输出。

依据为 `kda-tirx-bwd/kda_backward_packed.py:12497-12508`、`kda-tirx-bwd/kda_backward_packed.py:12569-12604`。所以 setup 不是无副作用的纯编译步骤，第一次输出在 setup 返回前就已经被写入。

普通重复 launch 依靠 epoch 区分 ready flags。CUDA Graph replay 不会重新执行 Python 的 `epoch += 1`，因此代码在图捕获时把 `flags.zero_()` 捕获为首个节点，防止 replay 等待到上一代快照；注释和实现见 `kda-tirx-bwd/kda_backward_packed.py:12497-12506`、`kda-tirx-bwd/kda_backward_packed.py:12569-12582`。

---

## 6. 配置、FLA 正确性检查与 benchmark helper

### 6.1 配置表怎样组织

`_OFFICIAL_WORKLOADS` 列出 17 个正式工作负载；最初的 `CONFIGS` 由它们生成，随后 `BENCH_CONFIGS = list(CONFIGS)` 固定这份性能组合。之后追加到 `CONFIGS` 的 strong/mixed/reset/extreme、GVA tail 和 4096/4097 边界等配置，不会因为列表已复制而自动进入 `BENCH_CONFIGS`，见 `kda-tirx-bwd/kda_backward_packed.py:12636-12658`、`kda-tirx-bwd/kda_backward_packed.py:12712-12785`。

`KDABackwardConfig.validate` 检查 gate profile、`HV%HQ`、非空且正长度的序列，并要求 helper 中的 `scale` 为 `1/sqrt(128)`；`uses_fused_path` 用纯 Python 复刻运行时路径条件，见 `kda-tirx-bwd/kda_backward_packed.py:12661-12710`。注意这个更严格的 scale 校验属于配置 helper，不是 `setup` 自身的完整校验逻辑。

### 6.2 `prepare_data` 怎样调用 FLA

数据准备会在临时环境上下文中设置 `FLA_FLASH_KDA=0`、`FLA_TILELANG=0`，退出后恢复原值，见 `kda-tirx-bwd/kda_backward_packed.py:12861-12874`。FLA 被用于两处：

1. `chunk_local_cumsum` 从 gate increments 生成 chunk-local `g`；
2. `chunk_kda_fwd_intra` 生成与 FLA varlen intra 路径一致的 `Aqk/Akk`。

不同 `gate_profile` 只是构造不同数值输入，例如 strong、mixed、reset、extreme 或合成初始化分布；这些是测试输入设计，不代表本文执行后得到的覆盖结论，见 `kda-tirx-bwd/kda_backward_packed.py:12933-12964`。

### 6.3 `run_test/check_correctness` 实际检查什么

`run_test` 的顺序非常具体：

1. 检查运行架构并调用 `prepare_data`；
2. `_launcher(case)` 进入 `setup`，所以先发生一次 setup dry-run；
3. 把六个输出全部填成 NaN，调用 `launch()`，同步并克隆为 `first`；
4. 再把六个输出全部填成 42，调用同一个 `launch()`，同步并克隆为 `actual`；
5. 调 FLA `chunk_kda_bwd` 得 `reference`，最后检查。

见 `kda-tirx-bwd/kda_backward_packed.py:13090-13104`。填 NaN/42 能检查输出是否确实被重新写，而两次 poison 后的逐位一致则检查 repeatability。

`check_correctness` 对六个输出依次做：

- `actual` 全部元素必须 finite；
- `first` 与 `actual` 必须 `torch.equal`，即逐位完全可重复；
- `actual` 与 FLA reference 先过 `torch.testing.assert_close(atol=1e-1,rtol=1e-1)`；
- 再用 FP64 计算 normalized RMS error ratio，并要求严格小于阈值。

阈值按 `(dq,dk,dv,db,dg,dh0)` 顺序为 `(8e-3,8e-3,8e-3,2e-2,2e-2,8e-3)`，见 `kda-tirx-bwd/kda_backward_packed.py:13013-13015`、`kda-tirx-bwd/kda_backward_packed.py:13054-13078`。

FLA reference 接收与本 kernel 相同的 prepared 输入，包括 `Aqk/Akk/g/initial_state/do/dht`，不是重新从原始参数跑一套不同的前向，见 `kda-tirx-bwd/kda_backward_packed.py:13030-13051`。

README 给出的两个例子分别覆盖 fused `(HQ=HV=8, full chunks)` 与 mega `(HQ=2,HV=4, partial tails)` 的调用方式，见 `kda-tirx-bwd/README.md:69-78`。这里只说明 helper 的设计覆盖入口，**不表示本次已经运行这两个例子**。

### 6.4 `run_bench` 与根目录 `bench.py` 不是一回事

`run_bench` 先调用 `prepare_bench`，再调用 prepared runner 的 `run_gpu`。`run_gpu` 内会重新准备数据和 launch、同步，然后把：

```python
bench(
    {"tirx": launch},
    references={"fla_chunk_kda_bwd": _fla_builder},
    warmup=..., repeat=..., timer=...,
    rounds=5, cooldown_s=1.0,
)
```

交给 `tirx_kernels.runner.bench`；其中 `_fla_builder` 返回的 callable 会调用本文件的 `_run_fla_reference(case)`，见 `kda-tirx-bwd/kda_backward_packed.py:13112-13165`。因此本模块确实有“TIRx 反向对 FLA `chunk_kda_bwd`”的 benchmark 入口，具体计时细节则由 runner 实现决定，本文没有从这段代码外推计时结果。

根目录 `bench.py` 则是另一套前向工具：模块说明、workload 和 `KERNELS` 都围绕 forward；其 FLA baseline 调的是 `chunk_kda(..., output_final_state=True)`，并设置 `state_v_first=True`，见 `bench.py:18-35`、`bench.py:59-65`、`bench.py:106-130`。它不导入也不调用 `kda_backward_packed.run_bench`。README 的结论“root `bench.py` 只测 forward”与代码一致，见 `kda-tirx-bwd/README.md:94`。

---

## 7. 源码阅读地图：函数、行范围与职责

这张表用于回到代码，不表示本文逐条验证了 trace-time 展开后的每一条 PTX/TMA 指令。四个大 kernel 中大量重复片段是硬件指令生成逻辑；`SCHEDULE_CLASSES` 是参数数据，`build_schedule/build_mega_tables` 是 host 调度逻辑，运行时表则是这些逻辑产生的数据，三者不应混为一谈。

| 函数/区域 | 行范围 | 建议带着什么问题读 |
| --- | --- | --- |
| 模块说明与常量 | `kda-tirx-bwd/kda_backward_packed.py:20-128` | 公开输入输出约定、两种设计、数值假设和 SM100a 指令常量 |
| `idesc`、`Op`、`mma_chain[_ta]` | `kda-tirx-bwd/kda_backward_packed.py:144-225` | BF16×BF16→FP32 的 tcgen05 描述符怎样编码，K 维循环怎样发 MMA |
| TensorMap helpers | `kda-tirx-bwd/kda_backward_packed.py:228-277` | host 地址怎样变成 TMA 描述符，token/head/state 坐标怎样排列 |
| `_load_*`、gate/stable helpers | `kda-tirx-bwd/kda_backward_packed.py:285-333` | BF16 位模式、公共指数平移、缓存舍入后的判定边界 |
| `make_range_guard` | `kda-tirx-bwd/kda_backward_packed.py:335-427` | mask 1/2 的触发条件、扫描粒度和全局路由输入 |
| `make_native_mega_kernel` 入口与资源 | `kda-tirx-bwd/kda_backward_packed.py:430-713` | native 退出条件、12-warp role、pipeline、SMEM/TMEM |
| mega 坐标和动态工作领取 | `kda-tirx-bwd/kda_backward_packed.py:748-878` | stream/item 编号怎样解码，CTA 怎样领取并广播工作 |
| native mega `fwd_body` | `kda-tirx-bwd/kda_backward_packed.py:997-1247` | `g/Akk/k/v/beta/h0` 怎样变成状态快照与 gate cache |
| native mega `bwd_body` | `kda-tirx-bwd/kda_backward_packed.py:1249-1500` | `dht` 怎样反向传播为 chunk `DH` 和最终 `dh0` |
| native mega item 计算与输出 | `kda-tirx-bwd/kda_backward_packed.py:1512-2226` | grouped heads、chunk 内 MMA、`dv/db/dq/dk/dg` 写回 |
| native mega stream MMA/loader/storer | `kda-tirx-bwd/kda_backward_packed.py:2279-2870` | tensor core、TMA 和 ready flag 怎样构成软件流水 |
| native mega item MMA、retry、loader | `kda-tirx-bwd/kda_backward_packed.py:2872-3330` | `Z/Vn/dA/X/Y` 的顺序，大对角怎样入队，item 怎样等待快照 |
| `make_mega_kernel` extended 主体 | `kda-tirx-bwd/kda_backward_packed.py:3335-7160` | `range_safe`、item-only、稳定状态/ chunk 内路径及 extended 调度 |
| `make_retry_mega_kernel` | `kda-tirx-bwd/kda_backward_packed.py:7162-7164` | retry 并非独立算法，而是 `item_only=True` 的 extended mega |
| `make_native_fused_kernel` | `kda-tirx-bwd/kda_backward_packed.py:7169-9202` | host chain 表、pass 1 状态重建、pass 2 反向与内联对角修正 |
| `make_fused_kernel` | `kda-tirx-bwd/kda_backward_packed.py:9205-12126` | fused extended 的 gate、stable 修正和完整 six-output 路径 |
| `build_schedule[_tensor]` | `kda-tirx-bwd/kda_backward_packed.py:12129-12211` | 152/768 参数数据、legacy 默认规则、设备表格式 |
| `build_mega_tables` | `kda-tirx-bwd/kda_backward_packed.py:12217-12282` | stream/item/seq 三表和预测就绪顺序 |
| `_target`、`_compile` | `kda-tirx-bwd/kda_backward_packed.py:12284-12327` | 编译目标、缓存键、寄存器编译环境恢复 |
| `build_kernels_for_shape` | `kda-tirx-bwd/kda_backward_packed.py:12330-12352` | trace-only 离线构建与运行时 dispatch 的差别 |
| `setup` / `debug_state` | `kda-tirx-bwd/kda_backward_packed.py:12355-12613` | 输入校验、scratch/maps/table、两条 launch 序列和首次 dry-run |
| metadata 与配置 | `kda-tirx-bwd/kda_backward_packed.py:12616-12841` | 官方 workload、correctness-only 配置、路径条件和预热键 |
| 数据准备 | `kda-tirx-bwd/kda_backward_packed.py:12843-13008` | 归一化/激活/cumsum、FLA saved matrices、六个输出分配 |
| correctness helpers | `kda-tirx-bwd/kda_backward_packed.py:13013-13109` | FLA 返回值、finite、逐位重复、assert_close 与 RMS gate |
| benchmark helpers | `kda-tirx-bwd/kda_backward_packed.py:13112-13178` | 编译预热、TIRx/FLA callable 和 runner 参数 |

若只想沿一条最短路径理解 mega，推荐顺序是：`setup` → `build_mega_tables` → `make_range_guard` → native `fwd_body/bwd_body` → native item epilogue → retry 入队 → extended stable 段。若关心 fused，则把 mega 三表换成 `build_schedule_tensor`，重点读 pass-1 storer 的 chain flag 与 pass-2 的 chain 内 `TM_DH`。

---

## 8. 疑点、边界与最终小结

### 8.1 静态代码疑点：预热键没有列出 `retry_mega`

`prepare_bench` 的注释说，预先填充同一个 `_KERNEL_CACHE` 可以让 `run_gpu` 不再执行 `tvm.compile`，并遍历 `_launch_cache_keys`，见 `kda-tirx-bwd/kda_backward_packed.py:13112-13123`。但 `_launch_cache_keys` 对 mega 只返回：

```text
guard、native_mega、mega
```

见 `kda-tirx-bwd/kda_backward_packed.py:12798-12823`。另一方面，mega 的 `setup` 明确还会 `_compile("retry_mega",HQ,HV)`，见 `kda-tirx-bwd/kda_backward_packed.py:12523-12525`。`get_kernel` 的“返回 guarded launch sequence 中每个 PrimFunc”列表也同样没有 retry builder，见 `kda-tirx-bwd/kda_backward_packed.py:12826-12835`。

因此，**仅从本文件静态阅读，`prepare_bench` 自身并未覆盖 mega 的 `retry_mega` 编译键**；是否由别的外部流程提前填过缓存，这个函数没有保证。这是本次阅读发现的待核对点，不是已通过运行确认的 bug 或性能回归。

### 8.2 不应从这份源码过度推出的结论

- 不能把模块注释中的数值覆盖说明、README 示例或优化历史当成本次测试结果；本次没有执行它们。
- 不能把 `range_guard` 当成完整输入合法性证明；它服务于特定的数值路由与幅度假设。
- 不能只凭 `T1/T2/T3/S1...` 的名字就写出完整反向公式。代码大量复用 SMEM/TMEM，转置和累加方向还编码在 descriptor 中；本文只保留已能直接对应的局部 tile 和依赖关系。
- 不能把 152 CTA 当成所有 B200 的固定配置。代码默认按实际 SM 数规划，只有 `152 CTA + 768 chains` 同时成立才选那组特化参数。
- 不能把 root `bench.py` 的前向数字当成这份反向实现的成绩；反向应看本模块自己的 `run_test/run_bench` 调用链。

### 8.3 一句话收束

这份 TIRx 反向实现的核心不是“一个超大的反向公式”，而是三层协同：**用前向保存的 `Aqk/Akk/g` 与 K-first 状态恢复 chunk 边界资料，用 fused chain 或 mega stream/item 调度完成状态与 chunk 内梯度，再用 range guard、stable gate 和对角修正处理强衰减与极端范围。** `setup` 固定并预热这整套资源，之后的 `launch` 在同一批缓冲区上重复完成六个梯度的计算。
