# 05 TIRx 前向实现：从 `prepare` 到两条设备路径

> 阅读对象：`/Users/kuafu/CLionProjects/kda-260927-kda`，提交 `f539baab8e46712eb03c88562fc9d9c4b0798aa3`。
>
> 本文只读 `kda-tirx/kernel.py` 与 `kda-tirx/kda_fwd_varlen.py`。行号都按这个提交；split-concurrent 代码内嵌在后者的大字符串中，所以本文给的也是它在外层文件里的真实行号。
>
> **验证边界：这次没有运行 GPU、没有重新编译 kernel、没有安装依赖，也没有联网。本文是静态源码阅读，不是新的正确性或性能报告，也不引用新的性能数字。**

## 1. 先建立整体图景

这份实现不是一个函数从头算到尾，而是三层：

1. `kernel.py` 是很薄的适配层：读入另一份 Python 源码，替换架构字符串，执行它，再把裁判需要的 `prepare/run` 接口接上去（`kda-tirx/kernel.py:32-57`）。
2. `kda_fwd_varlen.py` 最后的 `setup` 选择路线：满足条件的单序列走 **split-concurrent**，其余走 **packed persistent**（`kda-tirx/kda_fwd_varlen.py:3555-3559`）。
3. 两条路线都在 `setup` 阶段编译或复用缓存，完成临时空间分配、地址描述和一次预热，然后返回一个可以重复调用的启动闭包。重复启动不再做 host 切分，也不重新编码输入地址（`kda-tirx/kda_fwd_varlen.py:1936-1990`、`3443-3548`）。

两条路线的差别可以先用一句话记住：

- **packed persistent**：把多条打包序列切成 64-token 工作项，host 给每个 CTA 一张工作表；一个融合 kernel 完成前端计算和状态递推。若一条序列被切到相邻 CTA 上，就通过全局内存中的状态和 flag 交接。
- **split-concurrent**：只处理 `cu_seqlens is None` 的定长单序列，以 32 token 为一块；`kda_front` 先算不依赖历史状态的数据，`kda_chain` 再做逐块状态递推。两个 kernel 可以并发，靠每个工作项的 flag 衔接。

第一次读可先读第 1～4 节的公共入口，再按需要选读第 5～6 节的 packed 路线或第 7 节的 split 路线，最后看第 8 节的三类描述符；不必先逐行读完两个大型设备函数。

### 本文用到的白话词

| 词 | 本文所指 |
| --- | --- |
| TIRx | 这份实现使用的 TVM Python DSL/编译路径：设备逻辑由 `txl.kernel` 描述，再交给 `tvm.compile` |
| head / `H` | 注意力头；很多工作项都带一个 head 编号 |
| chunk | 一小段 token。packed 路线是 64，split 路线是 32，二者不要混用 |
| CTA | 一个协作线程块。这里的 CTA 通常不只算一个 chunk，而是循环处理分给自己的许多工作项 |
| persistent | “固定一批 CTA，各自循环领活”，而不是每个 chunk 新启动一个 CTA |
| item | host 工作表里的一条工作项。packed 中一个 item 对应一个 `(序列, head, 64-token chunk)` |
| piece | 同一条 `(序列, head)` 递推链上、分给某一个 CTA 的连续一段。range cut 会把一条链切成多个 piece |
| chain | 有两个语境：数学上是逐 chunk 更新状态的递推链；split 路线中的 `kda_chain` 则是专门做这件事的第二个 kernel |
| SMEM | CTA 内共享内存；packed 的短工作表和两条路线的暂存 tile 都放在这里 |
| TensorMap / TMA | TensorMap 描述张量形状、步长和搬运块；TMA 按它在全局内存与 SMEM 之间搬运数据 |
| global memory | 设备全局内存，CTA 之间可以通过它交换工作表、scratch、状态和 flag |
| TMEM | 代码通过 `tcgen05` 分配的矩阵/状态存储。本文只按代码中的读写角色描述，不展开外部硬件模型 |
| flag | 全局内存里的 `int32` 标志。packed 用它连接相邻 CTA；split 用它表示某个 front item 的结果已经可消费 |

## 2. wrapper：执行源码、准备输出、返回闭包

### 2.1 导入时就完成了源码替换和 `exec`

`kernel.py` 并没有 `import kda_fwd_varlen`，而是：

```python
_SRC = Path(__file__).with_name("kda_fwd_varlen.py").read_text()
_major, _minor = torch.cuda.get_device_capability()
_module = types.ModuleType("kda_fwd_varlen_gist")
exec(compile(
    _SRC.replace("sm_100a", f"sm_{_major}{_minor}a"),
    "kda_fwd_varlen_gist",
    "exec",
), _module.__dict__)
```

对应 `kda-tirx/kernel.py:32-35`。要点有四个：

- 读取的是与 wrapper 同目录的 `kda_fwd_varlen.py`。
- `torch.cuda.get_device_capability()` 没有传 device 参数，所以取的是调用时的当前 CUDA 设备。
- 替换是整份文本的 `str.replace`：主 packed kernel 的 `arch="sm_100a"`、编译 target，以及内嵌 split 源码里的同类字符串都会被替换。
- `exec` 把执行结果放进新建的 `kda_fwd_varlen_gist` 模块字典；之后 wrapper 只通过 `_module.setup(...)` 使用它。

被读入的源码又执行了一次 `exec`：它把 `_CANON_SRC` 中的 split-concurrent 实现放进名为 `kda_split_concurrent_embedded` 的 `_canon` 模块（`kda-tirx/kda_fwd_varlen.py:1993`、`3551-3552`）。所以最终路由里的 `_canon.setup` 不是另一个磁盘文件，而是这份内嵌源码。

### 2.2 `prepare` 做了什么

`prepare` 的顺序是（`kda-tirx/kernel.py:38-53`）：

1. `out = torch.empty_like(v)`。
2. `final_state = torch.empty_like(initial_state)`。
3. 把输入、输出、`float(scale)` 和 `cu_seqlens` 装入 `data` 字典。
4. 固定 `B=1`，从 `q.shape[1]` 取 `T`，从 `q.shape[2]` 取 `H`，调用 `_module.setup(data, 1, T, H)`。
5. 把 `setup` 返回的 `gist_run` 包进 `launch`；每次 `launch()` 先调用 `gist_run()`，再返回同一对 `out, final_state`。

因此，**`prepare` 不是纯粹创建一个函数对象**：`setup` 内会编译、分配、编码并预热。预热路径会发起读取输入、写 `out/final_state` 的 kernel，并在之后调用设备同步；预热能否正常完成仍取决于实际路径，文末列出了一个待实机核对的 flag 组合。另一方面，返回的 `launch` 内没有 `torch.cuda.synchronize`；调用它只是发起该路线固定好的工作，不能把 Python 函数返回本身理解为本文已经验证过的完成同步点。

`run(...)` 只是 `prepare(... )()` 的简写（`kda-tirx/kernel.py:56-57`）。也就是说，这个一次性 `run` 包含全部准备和预热；若只想测准备后的重复启动，应区分它与 `prepare` 返回的闭包。

## 3. 最终路由：什么时候走哪条路

最终判断非常短（`kda-tirx/kda_fwd_varlen.py:3555-3559`）：

```python
if (cu is None and T % 32 == 0 and H % 2 == 0
        and os.environ.get("KDA_NO_SPLIT") is None):
    return _canon.setup(data, B, T, H)
return fused_setup(data, B, T, H)
```

这里有几个容易读错的细节：

- 必须真的是 `cu_seqlens is None`。即使传入的 `cu_seqlens` 只表示一条完整序列，也不会因此进入 split。
- `KDA_NO_SPLIT` 用的是“环境变量是否存在”判断；即使值是字符串 `"0"`，只要不是未设置，也会禁用 split。
- split 的 `setup` 再次断言 `B == 1`、无 `cu_seqlens`、`T % 32 == 0`、`H % 2 == 0`（`kda-tirx/kda_fwd_varlen.py:3443-3446`）。
- packed 入口要求 `B == 1`、`T > 0`、`H % 8 == 0`，并检查 `q` 为 `(1, T, H, 128)` 的 bf16 连续 CUDA tensor；状态和输出也有形状、dtype 检查（`kda-tirx/kda_fwd_varlen.py:1936-1954`）。

### 路由图

```mermaid
flowchart TD
    A["kernel.py 导入<br/>读取全文并替换 sm_100a"] --> B["exec kda_fwd_varlen_gist"]
    B --> C["内嵌 _CANON_SRC 也 exec 为 _canon"]
    D["prepare(q, k, v, ...)<br/>分配 out 与 final_state"] --> E["setup(data, B=1, T, H)"]
    C --> E
    E --> F{"cu_seqlens 为 None<br/>T % 32 == 0，H % 2 == 0<br/>且未设置 KDA_NO_SPLIT？"}
    F -->|"是"| G["_canon.setup<br/>split-concurrent"]
    F -->|"否"| H["fused_setup<br/>packed persistent"]
    G --> G1["_compile(H, hpc)<br/>编译或复用 front / chain"]
    G1 --> G2["分配 scratch 和 flags<br/>编码 TensorMap，预热<br/>并发时可选 CUDA graph"]
    H --> H1["按 cu_seqlens 构造 item table<br/>选择 range cut 或 LPT"]
    H1 --> H2["_get_kernel(...)<br/>编译或复用融合 kernel"]
    H2 --> H3["分配 handoff 和 flags<br/>编码 TensorMap，预热"]
    G2 --> R["返回固定参数的 run 闭包"]
    H3 --> R
    R --> L["wrapper.launch()<br/>调用闭包并返回同一对输出"]
```

### 常量与限制必须分清路线

| 项目 | packed persistent | split-concurrent |
| --- | --- | --- |
| chunk 大小 | `BT = 64` | `C = 32` |
| 通道数 `D` | 固定 `128` | 固定 `128` |
| 序列 | 一条或多条打包序列；`1 <= nseq < 65536` | 只接受 `cu_seqlens is None` 的单序列 |
| `T` | `T > 0`；并满足下述 21-bit 与 int32 限制 | 必须被 32 整除 |
| `H` | 入口断言 `H % 8 == 0` | 路由及入口断言 `H % 2 == 0`；chain 另要求 `H % hpc == 0` |
| CTA 数 | `max(1, min(SM 数, H * nseq))` | front 的 CTA 数由总 item、SM 和并发预留计算；chain 为 `H / hpc` 个 CTA |
| 尾块 | item 中有 `nvalid`，支持不足 64 的尾块 | 不走这条入口的 `T % 32 != 0` 情况；由外层路由转交 packed |

依据：packed 常量与 head 断言见 `kda-tirx/kda_fwd_varlen.py:57-61`、`119-134`，packed 完整输入检查见 `1936-1957`；split 常量见 `2033-2043`，chain 的 `hpc` 检查见 `2959-2964`，split 输入和 CTA 计算见 `3443-3478`。

代码对 `H == 64`、`H == 96` 有专门选项，但不能据此写成“只支持 64/96 个头”：

- `H == 96 and nseq == 6` 强制使用 whole-item LPT。
- `H == 64 and nseq in (6, 8)` 使用 bf16 的跨 CTA handoff，其余 packed 情况使用 fp32 handoff。
- packed 的 `intra_unroll` 只在 `H == 64 and nseq == 1` 时开启。

这些选择都在 `kda-tirx/kda_fwd_varlen.py:1959-1977`。LPT 还要求 `num_ctas >= H`（`1803-1805`）；结合 `num_ctas = min(SM 数, H*nseq)`，这实际上意味着该分支要求可用 SM 数至少能覆盖 `H`。

## 4. 生成、编译缓存、预热和 CUDA graph

### 4.1 这里不是一份手写 CUDA `.cu` 文件

两个设备实现都由 Python 中的 TIRx DSL 描述：

- packed 的 `build_kernel` 定义 `kda_fwd`，补上参数类型标注，最后用 `txl.kernel(...)(kda_fwd)` 返回 kernel 对象（`kda-tirx/kda_fwd_varlen.py:119-136`、`1678-1697`）。
- `_get_kernel` 对这个对象的 `.mod` 调用 `tvm.compile(..., tir_pipeline="tirx")`，得到可执行对象（`1926-1934`）。
- split 的 `make_front`、`make_chain` 用 `@txl.kernel(...)` 定义两个 kernel；`_compile` 分别取 `.mod` 并用同样的 `tirx` pipeline 编译（`2192-2228`、`2959-2989`、`3426-3438`）。

所以准确说法是：**Python DSL 代码描述设备程序，TVM/TIRx 编译入口把它生成并编译成可执行 kernel。** 本文件没有一段手写 CUDA C++ 被直接交给编译器。至于 TVM/TIRx 内部怎样 lowering、生成哪一种源文本，不属于这两份源码已经展示的内容，本文不替它们补实现。

### 4.2 两套编译缓存

| 路线 | 缓存 | key | 编译对象 |
| --- | --- | --- | --- |
| packed | 模块级 `_KERNELS = {}` | `(H, intra_unroll, bf16_handoff, force_lpt, max_items)` | 一个融合 `kda_fwd` |
| split | 内嵌模块级 `_COMPILED = {}` | `(H, hpc)` | `kda_front` 与 `kda_chain` 一对可执行对象 |

见 `kda-tirx/kda_fwd_varlen.py:1739`、`1926-1934`、`3423-3438`。

packed 的 key 中确实包含 `force_lpt`，但 `build_kernel` 并不接收这个参数；实际 host 调度仍由 `_host_item_table(..., force_lpt)` 决定。`max_items` 则会影响设备代码：它决定 shared/global item 读取路径，因此进入编译 key 是有直接代码对应的（`133-134`、`245-258`）。

**缓存只省编译。** 每次 `setup` 仍会重新做本次输入的 item table 或 scratch 分配、TensorMap 编码、启动参数构造和预热；CUDA graph 也是每次 split `setup` 视条件新建，不是一个跨 `prepare` 的图缓存。

### 4.3 预热与重复启动

| 事项 | packed | split |
| --- | --- | --- |
| 预热 | 返回前直接 `run()` 一次，再 `torch.cuda.synchronize()` | 返回前直接 `exe1(*a1)`、`exe2(*a2)`，再同步 |
| 普通重复启动 | 再次执行同一个融合 kernel | 非并发时顺序执行 front、chain；并发时启动两个流上的 pair，或重放 graph |
| graph | `fused_setup` 没有 CUDA graph 代码 | 只有 `concurrent` 且 `KDA_GRAPH == "1"`（默认值）时创建并重放 |
| 预热副作用 | 已读输入并写输出、最终状态和临时空间 | 同样会读输入并写输出、最终状态和 scratch |

对应代码为 `kda-tirx/kda_fwd_varlen.py:1984-1990`、`3493-3548`。

split 的并发还受两个层次控制：

- 模块执行时读取 `KDA_CONCURRENT`，默认 `"1"`；只有等于 `"1"` 才允许并发（`3440`）。
- `setup` 再要求 `SM 数 > n_pairs + 8`，其中 `n_pairs = H / hpc`（`3472-3475`）。
- `hpc` 是每个 chain CTA 交错处理的 head 数，只能为 1 或 2。默认在 `H <= SM数//2` 时偏向 1，否则为 2；`KDA_HPC=1/2` 可覆盖选择（`2959-2964`、`3452-3454`）。

并发启动时，代码用 `s_lo`、`s_hi` 两条流和四个 event。当前流先通过 event 接到 `s_lo`，pair 完成后再接回当前流。`H == 64` 时先把 chain 发到 `s_hi`、再把 front 发到 `s_lo`；其他 head 数顺序相反。无论哪种顺序，最后都由 event 汇合，而不是简单把两次 kernel 时间相加（`kda-tirx/kda_fwd_varlen.py:3488-3534`）。

若 `concurrent=False`，普通 `run` 在当前流上依次执行 front 和 chain，并给 chain 传 `flag_from=NI`，使其普通数据加载不等待 front flag；这与并发使用的 `a2` 参数不同（`3297-3330`、`3495-3497`、`3519-3524`）。

### 4.4 指针与内容的生命周期

这是理解 `prepare -> launch` 调用约定的关键：

1. **地址在 setup 固定。** 两条路线都调用 `tensor.data_ptr()` 编码 TensorMap，并把指针对象放入启动参数；`run` 不重新取地址（`kda-tirx/kda_fwd_varlen.py:1719-1737`、`1980-1987`、`3396-3420`、`3479-3500`）。换 tensor、替换底层 storage 或改变形状，都需要重新 `prepare`。
2. **host 切分也在 setup 固定。** packed 的 `cu.tolist()`、长度计算和 item table 只执行一次；之后修改 `cu_seqlens` 的内容不会重建工作表（`1963-1975`）。
3. **没有输入数值快照。** 后续启动仍通过这些固定地址读取内存。代码没有为 `q/k/v/g/beta` 复制一份 prepare 时的内容；CUDA graph 记录的也是已经固定的启动路径和参数。调用者必须保证这些地址在闭包使用期间仍有效，并自行处理并发改写等风险。
4. **闭包和 `_keep` 共同保留准备期对象。** packed 的闭包直接引用 maps、扁平化视图和辅助 tensor，另把 `(maps, cu, hand, flags, items_g, item_counts)` 放到 `run._keep`（`1977-1987`）。split 的 `_keep` 保存 maps、转换后的 `a_log/dt_bias/init_c`、scratch 和 flags；`run/launch_pair` 闭包还持有 `a1/a2/a2_seq`、流、event 和 graph 状态（`3481-3500`、`3501-3548`）。
5. **TensorMap 包装对象本身不等于 Torch tensor 引用。** `_TensorMap`/`_AlignedTensorMap` 的字段只有字节存储和指针对象（`1700-1706`、`3389-3394`）。不能把“map 还活着”误读成“它一定替调用者保留每一个原始输入 tensor”。
6. **输出也被复用。** wrapper 每次 `launch` 返回同一对 `out/final_state`；后一次启动会写同一片结果空间。若还需要前一次结果，调用者要自行保存。split 的 scratch 和 flags 也在同一闭包的多次调用间复用。

## 5. packed：host 工作表和负载平衡

### 5.1 一个 item 怎样装进两个 32-bit 字

host 的 `_host_item_table` 返回 `items[cta]`，每个元素是 `(word0, word1)`。编码见 `kda-tirx/kda_fwd_varlen.py:1742-1754`、`1796-1801`、`1815-1823`，设备解码见 `245-286`。

| 字段 | 位 | 含义 |
| --- | --- | --- |
| `word0[15:0]` | 0–15 | `tok0` 的低 16 位 |
| `word0[22:16]` | 16–22 | `nvalid`，本 item 有多少有效 token；最大 64 |
| `word0[27:23]` | 23–27 | `tok0` 的第 16–20 位，共 5 位 |
| `word0[28]` | 28 | `dst_hand`：piece 末尾要把状态交给下一个 CTA |
| `word0[29]` | 29 | `src_hand`：piece 开头要从前一个 CTA 接收状态 |
| `word0[30]` | 30 | `first`：这是当前 piece 的第一个 chunk |
| `word0[31]` | 31 | `last`：这是当前 piece 的最后一个 chunk |
| `word1[15:0]` | 0–15 | 序列编号 `seq` |
| `word1[31:16]` | 16–31 | head 编号 |

`_tok_bits(tok0)` 把 `tok0` 的低 16 位原样放下，再把高位左移到 bit 23；设备端用 `0xFFFF` 和 `0x1F` 两部分还原。因此这里确实是 **21-bit token offset**，不是笼统的“offset 存在一个字里”。`fused_setup` 对应断言为：

```python
assert T < (1 << 21) and T * H * D < (1 << 31)
```

见 `kda-tirx/kda_fwd_varlen.py:1953-1955`。前者约束 token offset；后者与代码注释所说的元素 offset int32 边界对应。`nseq < 65536` 则与 `word1` 的 16-bit 序列号相符（`1948-1955`）。

`first/last` 要小心解释：range cut 中它们以 **piece** 为边界，所以一个中间 piece 可以同时带 `src_hand` 和 `dst_hand`；whole-item LPT 中整条 `(seq, head)` 链不分叉，首 chunk 只带 `first`，末 chunk 只带 `last`，不设置 handoff 位（`1788-1801`、`1815-1823`）。

### 5.2 160-entry shared-memory 表与 global-memory 路径

默认 `MAX_ITEMS = 160`。设备侧为每个 CTA 分配 `2 * min(max_items, 160)` 个 `uint32` 的 `item_tbl`，也就是默认最多 160 个 item、320 个字（`kda-tirx/kda_fwd_varlen.py:57-61`、`133-145`）。

host 在拿到所有 CTA 的列表后计算：

```python
max_items = max(160, ceil(最长列表 / 32) * 32)
```

实际源码用整数运算写这个向上取整，见 `kda-tirx/kda_fwd_varlen.py:1963-1966`。随后建立 `(num_ctas, max_items, 2)` 表，保留 word 的 32 个位，转成连续 `uint32` GPU buffer，并另建每 CTA 的 `item_counts`（`1967-1975`）。

设备有两条编译期路径：

- **`max_items <= 160`**：kernel 开头的 warp 0 从全局 `items` 读取本 CTA 的列表并复制到 SMEM；之后 `item_word/item_word1` 从 `item_tbl` 读。默认不足 160 时 `max_items` 仍恰好是 160。
- **`max_items > 160`**：`global_items=True`，不做整张表的 SMEM 拷贝；每次取 item 的两个字都直接读全局 `items`。因为 `max_items` 取所有 CTA 列表的最大值，只要最长列表超过 160，这个编译变体的所有 CTA 都走全局读取路径。

无论哪条路径，`item_counts[cta]` 都先从全局内存读入，数量再放进 SMEM 的 `item_meta`。初始复制后有 CTA 同步，其他角色才使用该表（`kda-tirx/kda_fwd_varlen.py:214-258`）。

### 5.3 range cut 与 LPT 的选择条件

host 先按序列长度降序排名，同长度按原序列编号排序；再算每条序列的 64-token chunk 数、前缀 offset 和最长序列 chunk 数 `maxnch`（`kda-tirx/kda_fwd_varlen.py:1758-1771`）。

平均负载使用：

- 每 chunk 成本 1；
- 每序列额外 `BETA = 1`；
- `ch_cost = 总 chunk 数 + BETA * nseq`；
- `c_tot = ch_cost * H`；
- `l_min = c_tot // num_ctas`。

只有满足下式且未强制 LPT 时才走 range cut：

```text
maxnch <= l_min - (2 * SNAP + BETA)
```

其中 `SNAP = 1`。见 `kda-tirx/kda_fwd_varlen.py:65-70`、`1766-1777`。否则走 whole-item LPT；`H == 96 and nseq == 6` 则无条件走后者的判断分支（`1959`）。

#### range cut 实际做什么

它把 `(head, 长度排名后的 sequence, chunk)` 拉成一条线性 `walk`，再切成 `num_ctas` 段（`kda-tirx/kda_fwd_varlen.py:1776-1801`、`1826-1885`）：

1. `_optimal_cuts` 对一个最大段成本上界做 50 次二分。
2. 每个候选上界由 `greedy` 检查；每 chunk 加 1，段起点和段内的新序列起点加 `START_COST = 0.9`，段尾若不是完整序列末尾则加 `HANDOFF_COST = 0.4`。
3. 主切点由 `greedy` 在成本上界内选择：一旦当前段碰到过一个链末尾，之后每个可接受位置都能更新候选，包括后续链的中间，因此这里可以产生需要 handoff 的切点。若段数不足 CTA 数，补切才明确只从当前最贵段中挑靠近中点的完整单元末尾；没有可切点时才以空段补齐。
4. 回到 `_host_item_table` 后，每个 CTA 只展开 `[lo, hi)` 覆盖到的 chunk。若一段从序列中间开始，首 item 标 `src_hand`；若一段在序列中间结束，末 item 标 `dst_hand`。

就执行代码而言，`BETA` 用于前面的平均负载估计，`SNAP` 用于是否选 range 的阈值；`_optimal_cuts` 内部的实际成本参数是 `START_COST` 和 `HANDOFF_COST`。不要只根据函数注释，把 `SNAP` 说成切点函数里另做了一次距离搜索。

另外，每个 CTA 的列表按 `kind = 2, 0, 1` 三遍展开：先放 continuation piece，再放会产生 handoff 的 head piece，最后放其余 piece（`1783-1801`）。这是实际列表顺序，不只是负载估计。

#### LPT 实际做什么

LPT 在这里可以直白理解为“**长链优先，放到当前最轻的 CTA**”（`kda-tirx/kda_fwd_varlen.py:1803-1824`）：

- 一个完整 `(sequence, head)` 链是不可再分的 unit，成本为 `chunk数 + START_COST`。
- 所有 unit 按成本降序排列，堆中每次取当前累计负载最小的 CTA。
- `_balance_units` 再做最多 400 轮局部调整：只从最重 CTA 移走一个 unit，或把它与另一 CTA 的较小 unit 交换；参与调整的 CTA 新负载必须低于本次旧上界 `wl`，所以调整不会升高这个上界。但若另有并列最重 CTA，全局最大负载可以保持不变，不能说每一轮都严格下降（`1887-1924`）。
- 因为 unit 不在 CTA 间拆开，LPT 生成的 item 不需要跨 CTA handoff。

所以 range cut 和 LPT 的角色不同：前者允许切链，用状态交接换更细的负载切分；后者保住整条链的局部性，用 unit 放置和局部交换降低最重 CTA 的模型负载。这里的成本都是 host 调度模型，不是本文测得的时间。

## 6. packed：融合 kernel 在设备端怎样执行

### 6.1 固定 CTA 池和 20 个 warp 的分工

`kda_fwd` 的 grid 是 `num_ctas`，每个 CTA 有 20 个 warp（`kda-tirx/kda_fwd_varlen.py:110-114`、`1697`）。每个 CTA 反复遍历自己的 item 列表，而不是每处理一个 item 就退出。

| warp | 角色 | 主要职责 |
| --- | --- | --- |
| 0–3 | `state` | 加载/保存状态，G 与 `v_new` 的类型转换，状态衰减，输出 epilogue |
| 4 | `load` | 用 TensorMap/TMA 装载 q/k/g/beta，并在合适时加载 v |
| 5 | `norm` | 复用 MMA-I warp 计算 q/k 归一化因子和 sigmoid(beta) |
| 6 | `mmc` | 发出与状态递推直接相关的矩阵运算 |
| 7 | `rounds` | 发出 chunk 内 `Akk/Aqk` 相关的矩阵运算 |
| 8–11 | `intra` | 构造严格下三角项、求逆和 `T'` 等 chunk 内结果 |
| 12–19 | `prep` | gate、前缀和、归一化及缩放后的操作数准备 |

角色绑定见 `kda-tirx/kda_fwd_varlen.py:426-435`、`1657-1671`；具体函数分别是 `load_body`（438-504）、`rounds_body`（506-539）、`mmc_body`（541-629）、`state_body`（631-955）、`intra_body`（957-1286）、`norm_body`（1288-1319）和 `prep_body`（1321-1656）。

这些角色是并行工作的软件流水线，不是整个 CTA 把下面每一步完全串行执行。双缓冲/多缓冲和 mbarrier 让相邻 item 的部分工作可以重叠。

### 6.2 一个 item 的数据依赖阶段

按数据依赖而不是按 wall-clock 性能，可以读成下面几段：

1. **装载和预处理。** `load_body` 把 q/k/g/beta 装进 ring buffer，再装 v（`kda-tirx/kda_fwd_varlen.py:438-504`）。`prep_body` 计算 gate 的累计量、缩放指数和 q2/k2/kA 等 bf16 操作数；`norm_body` 生成 q/k 的归一化因子和 beta 的 sigmoid（`1288-1656`）。无效尾行的 gate、归一化因子或 beta 会被置零。
2. **chunk 内矩阵与变换。** `rounds_body` 生成 `Akk/Aqk` 所在累加区；`intra_body` 读取这些结果，构造下三角项，完成分块求逆，写出 `T'` 的主/残差 bf16 tile，并准备 `Aqk` staging（`506-539`、`957-1286`）。
3. **状态相关矩阵运算。** `mmc_body` 的实际调用顺序包括：由状态和 k2 得 G、由状态和 q2 得输出第一部分、算 `u`、算 `v_new = u - G*T'`、把 `v_new*kA` 累加进状态，再把 `v_new*Aqk` 累加进输出（`541-629`）。注释中的转置布局不应省读成另一套张量形状；这里只列它表达的数据依赖。
4. **状态收尾。** `state_body` 把 fp32 的 G 和 `v_new` 读出并打包为 bf16 供后续 MMA 使用；等待状态更新后，用每通道 `dvec` 对 fp32 `S_ACC` 做衰减，同时更新 bf16 的 `S_BF` 快照（`849-940`）。
5. **piece 边界和输出。** 若当前 item 是 piece 末尾，就写 `final_state` 或 handoff；需要时提前加载下一 piece 的状态。输出先从 TMEM 读出、转成 bf16 并经 SMEM 暂存：完整 64-token chunk 走 TMA store，尾块走带 predicate 的 `st.global.v4.b32`（每次 16 字节），避免写出有效行之外的数据（`kda-tirx/kda_fwd_varlen.py:767-847`、`942-953`）。

### 6.3 状态怎样在 item、piece 和 CTA 之间交接

piece 的第一个 item 取状态有两个来源（`kda-tirx/kda_fwd_varlen.py:643-711`、`863-873`）：

- 没有 `src_hand`：从 `initial_state[seq, head]` 读 fp32，写入 fp32 `S_ACC`，同时生成 bf16 `S_BF`。
- 有 `src_hand`：先等待 `flags[cta]`，再从 `hand` 中本 CTA 的槽位读状态。

跨 CTA 交接的完整顺序是：

1. 生产 CTA 在带 `dst_hand` 的 piece 末尾，把状态写到 `hand[cta + 1]` 对应的槽。
2. 各 state 线程做 GPU 范围 fence，128 个 state 线程汇合，随后线程 0 用 `st.release.gpu` 把 `flags[cta + 1]` 置 1（`739-765`）。
3. 消费 CTA 的 warp 0 用 `ld.acquire.gpu` 轮询 `flags[cta]`，读到后清 0；state 组内同步后再读 handoff。源码明确说明清零是为了下一次 launch 能从 0 开始（`671-711`）。

handoff 的 dtype 是编译参数：`H == 64 and nseq in (6, 8)` 时 `hand` 为 bf16，消费方展开成 fp32 累加状态并保留 bf16 快照；其他 packed 情况直接使用 fp32 handoff。无论哪一种，真正写到 `final_state` 的权威结果仍为 fp32（`1959-1962`、`671-765`）。

### 6.4 数值类型与同步不是一回事

数值上，可以从代码直接确认：

- TensorMap 把 q/k/v/g/beta 和输出按 bf16 编码；packed 的 `out` 标为 bf16 指针，`A_log/dt_bias/h0/final_state` 标为 fp32 指针（`1678-1695`、`1719-1737`）。
- MMA instruction descriptor 的调用给出 fp32 累加、bf16 输入；`S_ACC` 是 fp32，`S_BF` 是 bf16（`99-108`、`643-663`）。
- G、`v_new` 等中间矩阵先在 fp32 累加区形成，再打包成 bf16 供后续运算；`T'` 另有 hi/lo 两份 bf16 tile，两处都参与 `v_new` 计算（`552-585`、`849-902`、`1050-1061`）。
- 输出是 bf16，`final_state` 是 fp32；handoff 可能是 bf16 或 fp32，不能笼统说所有中间状态都是同一种精度。
- 预处理中还显式使用 `ex2.approx.ftz.f32`、`tanh.approx.f32`、`rsqrt.approx.ftz.f32` 等指令；数值审查时应按这些实际指令看，而不是把 fp32 寄存器等同于无限精确（例如 `1458-1488`、`1298-1314`）。

同步上，代码至少使用了四层机制：

| 同步对象 | 代码中的作用 |
| --- | --- |
| CTA / 角色内 `bar.sync` | 初始化后统一进入，或让 state/intra/prep 一组线程共同完成一个阶段 |
| mbarrier + stage/parity | 管理 ring buffer、操作数 ready/free、MMA 完成等跨角色依赖；`fwait` 按槽位和奇偶相位等待 |
| `tcgen05.commit/wait` 与前后 fence | 发布或观察矩阵运算、TMEM 读写结果 |
| `fence.proxy.async` | 衔接普通 shared-memory 访问与 TMA 等异步代理访问 |

mbarrier 初始化与 CTA 同步见 `kda-tirx/kda_fwd_varlen.py:154-179`、`214-236`，等待函数见 `321-329`；各角色中的 `FENCE_AFTER/FENCE_BEFORE` 和 proxy fence 可在 `767-940`、`1070-1277` 对照阅读。跨 CTA 则另用前面所述的 acquire/release flag，二者不要混为一谈。

## 7. split-concurrent：`make_front` 与 `make_chain`

### 7.1 为什么拆成两个 kernel

split 路线把 32-token chunk 的计算分成两类（`kda-tirx/kda_fwd_varlen.py:1993-2028`）：

- **front**：不依赖此前状态的工作，可以对许多 `(chunk, head)` 并行做。
- **chain**：依赖同一 head 前一个 chunk 的状态，必须沿 chunk 顺序递推。

front 的工作项编号为 `it = c * H + h`。每个 front CTA 按 `cta + li * num_ctas` 的步长处理 item，所以它也是固定 CTA 池循环处理工作，而不是一个 item 一个 CTA（`2192-2205`、`2300-2303`）。

chain 的 grid 为 `H/hpc`：`hpc=1` 时每 CTA 一条 head 链，`hpc=2` 时每 CTA 交错两条 head 链（`2959-2964`）。这与 packed 的 host item table 是另一套调度；split 没有 `_host_item_table`。

### 7.2 front 的 20-warp 流水线

`make_front` 中各角色为（`kda-tirx/kda_fwd_varlen.py:2230-2285`）：

| warp | 职责 |
| --- | --- |
| 0–7 `prep` | gate 和块内乘积，构造 X/QX/Kt 等输入 tile，写 Qt/Kbar |
| 8–11 `rdo` | 读取 A-chain 与 W1 的 TMEM 结果，产生归一化、L/Aqk 和 W1 输出 |
| 12–15 `solve` | 对 32×32 下三角块做分层求逆，形成 T1/T2 等结果 |
| 16 `mma2` | 发出 A-chain 矩阵运算 |
| 17 `mma3` | 发出 W1 矩阵运算 |
| 18 `tma` | 用 q/k/g TensorMap 填充原料 ring buffer |
| 19 `aux` | 读取 beta 和每 head 常数，并发布 item 完成 flag |

主要数据阶段是：

1. `tma` 装载 q/k/g，`aux` 准备 sigmoid(beta) 和 gate 常数（`2858-2943`）。
2. `prep` 计算 gate 的前缀/后缀因子，准备 A/B 操作数，并把部分结果写到全局 scratch（`2310-2522`）。
3. `mma2` 计算 A-chain，`rdo.apass` 读取结果并提取 k/q norm、构造 L 与 Aqk（`2556-2627`、`2826-2840`）。
4. `solve` 做 8→16→32 的分层求逆和缩放，写 T1，准备 T2（`2666-2824`）。
5. `mma3` 计算 W1，`rdo.w1_readout` 读出并写全局 scratch（`2629-2656`、`2842-2856`）。

front 写到全局内存的主要 scratch 在 setup 中分配（`kda-tirx/kda_fwd_varlen.py:3455-3468`）：

| scratch | 每个 item 的逻辑形状 | dtype |
| --- | --- | --- |
| `kbar_buf` | `32 × 128` | bf16 |
| `qt_buf` | `32 × 128` | bf16 |
| `w1_buf` | `128 × 32` | bf16 |
| `t1_buf` | `32 × 32` | bf16 |
| `aqk_buf` | `32 × 32` | bf16 |
| `vec_buf` | 160 个 fp32；chain 分别取前 128 个 decay 值和后 32 个 q norm | fp32 |
| `flags` | 每个 item 一个标志 | int32 |

front 用普通全局 store 写这些结果；chain 再通过 TensorMap/TMA 或 bulk copy 读回（`2490-2513`、`2578-2619`、`2798-2823`、`3338-3357`）。

### 7.3 front 怎样通知 chain

这里的 flag 不是“四个生产者各把全局 flag 加一”。实际过程是：

1. CTA 内的 `m_pdone` 以 `NPROD = 4` 初始化；prep、A readout、W1 readout、solve 各自到达，表示一个 item 的四类工作完成（`kda-tirx/kda_fwd_varlen.py:2052`、`2263-2268`、`2517-2521`、`2621-2626`、`2648-2654`、`2817-2823`）。
2. `aux` 等待这些内部完成信号，再做 GPU 范围 fence，并把相应全局 `flags[item]` 原子加 1（`2924-2938`）。
3. 发布会按批进行：`H == 64` 时 `signal_batch=8`，其他 H 为 4；最后不足一批也会处理（`2201-2204`、`2924-2942`）。
4. chain 的 TMA warp 在 `it >= flag_from` 时用 `ld.acquire.gpu` 检查 flag；一个 warp 可检查后续一组 item，并取连续就绪前缀。随后做全局 async-proxy fence，把已消费 flag 清 0，再装载 scratch（`3303-3335`）。

因此，front/chain 的并发不是“启动两个 kernel 就天然安全”，而是由每个 item 的全局 flag、front 的四生产者完成屏障和 chain 的 acquire/清零共同构成。

### 7.4 chain 的状态递推和输出

`make_chain` 有 24 个 warp：0–15 管状态，16–19 管输出，20–21 管 MMA，22 管 TMA，23 在数据已读入后做 L2 discard（`kda-tirx/kda_fwd_varlen.py:2990-3034`）。

每个 chunk 的主要依赖如下：

1. **装载。** TMA warp 等 front flag 和 ring 空位，再把 v、Kbar、Qt、T1、Aqk、W1、decay/qn 装入五级 ring（`STAGES2=5`）（`2947-2956`、`3297-3358`）。
2. **取初态。** state 组在循环前把 `state_in` 的 fp32 数据写入 TMEM 中每 head 的 `ST`（`3083-3115`）。
3. **快照和 decay。** `snapshot_quarter` 先读出 fp32 `ST`，保存 bf16 快照，再把 fp32 `ST` 乘以当前 chunk 的 decay；代码用 `m_snap/m_decay` 分别发布“快照可用”和“decay 完成”（`3049-3081`、`3122-3143`）。
4. **U 和输出第一部分。** MMA 先算 `V*T1`，等 bf16 状态快照后累减 `STb*W1`，并算 `STb*Qt`（`3241-3268`）。state 组再把 fp32 U 转为 bf16，发布 `m_ub`（`3144-3159`）。
5. **状态和输出第二部分。** 等 U 的 bf16 版本及 decay 都完成后，MMA 把 `U_bf16 × Kbar` 累加进 fp32 状态、把 `U_bf16 × Aqk` 累加进输出，并释放 ring stage（`kda-tirx/kda_fwd_varlen.py:3269-3295`）。
6. **输出 epilogue。** 输出组等待 `m_o`，读取 fp32 输出累加值，乘 q norm 和 `scale`，转 bf16、经 SMEM 暂存后用 TMA 写出（`3179-3239`）。
7. **最终状态。** 全部 chunk 后，state 组等最后一次状态更新，把 TMEM 中的 fp32 状态写到 `state_out`（`3161-3177`）。

split 路线同样是“fp32 状态/累加 + bf16 矩阵输入和快照”：scratch 的矩阵 tile 是 bf16，`vec_buf` 是 fp32，`state_in/state_out` 是 fp32，输出按 bf16 TensorMap 编码。`A_log/dt_bias/initial_state` 在 setup 中还显式 `.contiguous().float()`（`kda-tirx/kda_fwd_varlen.py:3455-3468`）。

TMEM 访问前后的 `TC_FENCE_AFTER/TC_FENCE_BEFORE`、MMA 完成 barrier、ring 的 full/empty、warpgroup 的命名 `bar.sync` 和 front/chain 之间的 acquire/release flag 各自处理不同依赖；具体调用集中在 `3049-3081`、`3122-3177`、`3195-3239`、`3241-3295`。

## 8. TensorMap 和另外两类 descriptor

这份文件里至少有三种容易混叫“描述符”的东西，应分开读。

### 8.1 TensorMap：给 TMA 的全局张量视图

两条路线都用 `ctypes.create_string_buffer(128 + 64)` 分配存储，再把内部指针对齐到 64 字节；随后调用 `tvm.get_global_func("runtime.cuTensorMapEncodeTiled")` 得到的外部函数填写描述符（`kda-tirx/kda_fwd_varlen.py:1700-1737`、`3389-3408`）。

packed 的 `_encode_map` 把 `[T,H,128]` bf16 tensor 以 `(64,T,2H)` 视图编码，传入维度、stride、box 和 swizzle（共享内存 bank 冲突交错排布模式）等参数；q/k 使用 `rows=32, slabs=1`，v/g 用默认 64/2，输出 map 用 `rows=32`。beta 另有 `(H,T)` 的二维 map，box 是 8 个 head ×64 token（`1719-1737`、`1978-1980`）。

split 的 `_encode_thd` 使用 `(128,T,H)` 视图和 `(64,C,1)` box；`_encode_tile` 为 front 的全局 scratch 建每 item 一 tile 的视图（`3396-3420`）。

设备代码把这些 map 的地址交给 `cp.async.bulk.tensor...`：global→shared 用于装载，shared→global 用于输出。可见例如 packed 的装载/输出（`441-504`、`803-823`）和 split chain 的装载/输出（`3219-3236`、`3338-3357`）。**但 packed 尾块仍使用普通 `out` 指针的 predicated store**，说明 TensorMap 不是所有内存访问的唯一入口。

本文不能从调用点进一步断言 `runtime.cuTensorMapEncodeTiled` 内部每个位的布局；该编码器是导入的 TVM 函数，不在这两份源码中。

### 8.2 MMA instruction descriptor

packed 顶部的 `_idesc(...)` 生成 `ID_AQK64/ID_U/...`，设备辅助函数把对应整数值作为 `idesc` 传给 `tcgen05.mma`（`kda-tirx/kda_fwd_varlen.py:99-108`、`331-354`）。split 也有类似 `IDESC_*`（`2063-2070`）。这些描述符服务于矩阵指令，不是 TMA 的 TensorMap。

### 8.3 shared-memory tile descriptor

packed 的 `make_templates/tile_desc` 使用 `txl.SmemDescriptor`、tile offset、K step 和 stage offset，为 MMA 指向具体 SMEM tile（`kda-tirx/kda_fwd_varlen.py:362-385`）。它又是第三类对象：描述共享内存操作数位置，不负责全局张量的 TMA 编码。

## 9. 两条路线的数据流图

```mermaid
flowchart LR
    subgraph P["packed persistent：一个融合 kernel"]
        PCU["cu_seqlens"] --> PH["_host_item_table<br/>range cut 或 LPT"]
        PH --> PI["items_g + item_counts"]
        PIN["q / k / v / g / beta<br/>A_log / dt_bias / initial_state"] --> PM["固定指针与 TensorMap"]
        PI --> PK["kda_fwd<br/>固定 CTA 池循环处理 items"]
        PM --> PK
        PK --> PS["CTA 内流水线<br/>prep → chunk 内变换<br/>→ 状态 MMA → decay / output"]
        PS --> PHAND["hand + 每 CTA flag<br/>仅 range cut 的 piece 边界需要"]
        PHAND --> PS
        PS --> POUT["output bf16<br/>final_state fp32"]
    end

    subgraph S["split-concurrent：两个 kernel"]
        SIN["q / k / g / beta"] --> SF["kda_front<br/>item = chunk × H + head"]
        SF --> SSC["全局 scratch<br/>Kbar / Qt / T1 / Aqk / W1 / vec"]
        SF --> SFL["每 item flag<br/>内部四类工作完成后发布"]
        SV["v / initial_state"] --> SC["kda_chain<br/>每 CTA 一或两条 head 链"]
        SSC --> SC
        SFL -->|"acquire，消费后清 0"| SC
        SC --> SOUT["output bf16<br/>final_state fp32"]
    end
```

这张图只表示数据依赖。packed 各角色之间会流水重叠；split 的 front/chain 在 `concurrent=True` 时也会重叠，不能把图中阅读顺序当成实测时间线。

## 10. 阅读地图：函数 → 行范围 → 职责

| 函数或区域 | 位置 | 建议带着什么问题读 |
| --- | --- | --- |
| 源码读取、架构替换、第一次 `exec` | `kda-tirx/kernel.py:32-35` | 设备架构在哪里进入源码？split 内嵌文本是否也被替换？ |
| `prepare` / `launch` | `kda-tirx/kernel.py:38-53` | 输出在哪分配？重复调用返回的是不是新输出？ |
| 一次性 `run` | `kda-tirx/kernel.py:56-57` | 它是否包含 setup 和预热？ |
| packed 常量、角色编号 | `kda-tirx/kda_fwd_varlen.py:57-114` | BT/D、160、调度成本和 20-warp 分工是什么？ |
| `build_kernel` / `kda_fwd` | `kda-tirx/kda_fwd_varlen.py:119-1697` | DSL 如何组成融合 kernel，参数类型和 grid 在哪里声明？ |
| item 表初始化与解码 | `kda-tirx/kda_fwd_varlen.py:136-286` | 160 项 SMEM 路径和全局路径怎样分？21-bit offset 怎样还原？ |
| mbarrier、SMEM descriptor、MMA helper | `kda-tirx/kda_fwd_varlen.py:318-425` | stage/parity、tile offset、instruction descriptor 各管什么？ |
| `load_body` | `kda-tirx/kda_fwd_varlen.py:438-504` | q/k/g/beta/v 怎样进入 ring？ |
| `rounds_body` | `kda-tirx/kda_fwd_varlen.py:506-539` | chunk 内 A-chain 的矩阵输入来自哪里？ |
| `mmc_body` | `kda-tirx/kda_fwd_varlen.py:541-629` | G、U、`v_new`、状态和输出的依赖顺序是什么？ |
| `state_body` | `kda-tirx/kda_fwd_varlen.py:631-955` | 初态、handoff、decay、末态和尾块输出怎样衔接？ |
| `intra_body` | `kda-tirx/kda_fwd_varlen.py:957-1286` | 下三角项、分块求逆、T' hi/lo 和 Aqk 怎样生成？ |
| `norm_body` / `prep_body` | `kda-tirx/kda_fwd_varlen.py:1288-1656` | 归一化、beta、gate 前缀和、缩放操作数怎样产生？ |
| packed TensorMap 编码 | `kda-tirx/kda_fwd_varlen.py:1700-1737` | 对齐存储、外部编码函数、2H slab 视图分别在哪里？ |
| `_host_item_table` | `kda-tirx/kda_fwd_varlen.py:1746-1824` | range/LPT 条件、item 位和 piece 顺序是什么？ |
| `_optimal_cuts` | `kda-tirx/kda_fwd_varlen.py:1826-1885` | 二分上界、START/HANDOFF 成本和补切怎样工作？ |
| `_balance_units` | `kda-tirx/kda_fwd_varlen.py:1887-1924` | LPT 之后什么 move/swap 才会被接受？ |
| `_get_kernel` | `kda-tirx/kda_fwd_varlen.py:1926-1934` | packed 编译 key 和 TVM 编译入口是什么？ |
| `fused_setup` | `kda-tirx/kda_fwd_varlen.py:1936-1990` | 输入限制、CTA 数、host 表、handoff、map、闭包和预热怎样组合？ |
| `_CANON_SRC` 起点 | `kda-tirx/kda_fwd_varlen.py:1993-2104` | split 的 C=32、scratch 布局和指令常量有哪些？ |
| split 同步 helper | `kda-tirx/kda_fwd_varlen.py:2106-2190` | warpgroup arrive、慢等待、item signal 和 TMEM preamble 是什么？ |
| `make_front` | `kda-tirx/kda_fwd_varlen.py:2192-2944` | front 七类角色、scratch 写出和四生产者发布怎样衔接？ |
| `make_chain` | `kda-tirx/kda_fwd_varlen.py:2959-3386` | 五级 ring、flag 等待、状态快照/decay、U/S/O 和最终状态怎样衔接？ |
| split TensorMap 编码 | `kda-tirx/kda_fwd_varlen.py:3389-3420` | 原输入的 THD map 与 scratch tile map 有何不同？ |
| `_compile` | `kda-tirx/kda_fwd_varlen.py:3426-3438` | front/chain 如何按 `(H,hpc)` 缓存？ |
| 内嵌 `_canon.setup` | `kda-tirx/kda_fwd_varlen.py:3443-3548` | hpc、并发 CTA、参数、双流、预热和 graph 怎样组成？ |
| `_canon` 的第二次 `exec` | `kda-tirx/kda_fwd_varlen.py:3551-3552` | split 函数实际属于哪个模块？ |
| 最终 `setup` 路由 | `kda-tirx/kda_fwd_varlen.py:3555-3559` | 哪些输入进 split，哪些回退 packed？ |

## 11. 本次阅读留下的复核点

1. **没有做运行验证。** 本文没有重新跑 GPU，因此没有对数值结果、跨 CTA 前向进度、graph 捕获或性能作新的背书；文中也不把任何速度数字当作本次结果。
2. **非并发预热组合值得实机复核。** 普通非并发 `run` 使用 `a2_seq(flag_from=NI)`，但 setup 的预热固定使用 `a2(flag_from=0)`（`kda-tirx/kda_fwd_varlen.py:3495-3497`、`3538-3540`）。与此同时，front 的 `do_signal` 在 `concurrent=False` 且未设置 `KDA_SIGNAL_ALWAYS=1` 时为 0（`3482-3483`）。静态控制流上，这使“非并发预热是否仍等待 front flag”成为必须核对的问题；chain 的等待条件见 `3303-3330`。本次未运行，不把它写成已经复现的故障。
3. **环境变量会改变实际路线。** 除 `KDA_NO_SPLIT` 外，还有 `KDA_CONCURRENT`、`KDA_HPC`、`KDA_GRAPH`、`KDA_SIGNAL_ALWAYS`；复盘一次运行时应记录它们的值，不能只看 H/T（`3440`、`3452-3454`、`3482-3497`、`3555-3559`）。
4. **固定闭包不等于任意新输入。** 换 storage、改形状或修改 `cu_seqlens` 后应重新 prepare；输出复用和预热副作用也应由调用方纳入使用约定。这里能确认的是代码中的固定参数和保留对象，不能替外部调用者补一份未写出的所有权保证。
5. **外部内部机制不在本文范围内。** TVM/TIRx 怎样把 `.mod` 变成最终机器码、`runtime.cuTensorMapEncodeTiled` 怎样排布每一位、底层硬件如何调度并发 CTA，都不是这两份源码展示的实现。本文只确认调用边界和本文件显式写出的同步操作。
