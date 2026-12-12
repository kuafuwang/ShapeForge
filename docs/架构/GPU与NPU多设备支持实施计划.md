# GPU 与 NPU 多设备支持实施计划

> **本次审查结论：有必要保留一份计划，但它只能是“差异计划”。** 现有文档已经规定 NPU 通信、工件、设备生命周期和证据语义；本计划只补它们尚未串起来的三段工作：**TAIC 主链路的后端解耦、真实 NPU 的逐级接入、独立物理设备的并行验收。** 如果这些内容以后并入其它 living plan，本文件应退役，而不是形成第二份状态权威。

## 1. 当前事实与计划边界

| 项目 | 编写计划时核对到的事实 |
| --- | --- |
| 生产后端与 active target | 只有 `metal` 与 `apple-m4-max` |
| NPU | 离线协议和模拟已存在；真机正确性、计时与性能发布未完成，NPU-P0 仍 blocked |
| TAIC 主链路 | v2 搜索仍要求本地 `V2LocalEvaluator`，多个入口直接调用 Metal 实现 |
| 远程运行时 | 已有六 RPC、job/attempt、lease fence、outbox、验签与设备生命周期抽象；这些能力不等于 NPU 真机已接入 |
| 编写时源码快照 | HEAD 为 `908e83229475a0f7ae40a4fb0636a3b3aa86f19e`，工作区另有未提交 harness 修改；它们不是该 HEAD 已包含的实现 |
| 本计划授权 | 仅制定和修订文档。真实设备与付费模型调用均需在相应阶段另行获得明确授权 |

上面的提交只描述本次审查时点，不是永久基线。每个阶段开工时重新记录完整 HEAD、工作区 diff、任务包闭包和相关锚点；不得拿这里的旧提交冒充届时基线。

### 1.1 已有文档继续负责什么

- [Shape Portfolio 实施与验收计划](shape-portfolio实施计划.md)：portfolio、未见分片、fallback、性能与激活的总体状态。
- [多厂商 NPU 评测通信抽象计划](多厂商NPU评测通信抽象-plan.md)：六 RPC、VendorDriver、DeviceController、ArtifactBundle、BlobChannel、厂商部署和故障语义。
- [执行运行时与设备扩展](执行运行时与设备扩展.md)：local/remote、执行身份、outbox、续跑及当前未实现能力。
- [构建与评测身份](构建与评测身份.md)、[评测](评测.md)、[搜索](搜索.md)：身份、正确性、计时、确认和发布的权威规则。
- [后端与目标接入专业指南](../教程/后端与目标接入专业指南.md)：backend、target、Track、site 四层职责。

本文不复制这些合同。阶段号使用 **D0–D6**，避免与已有 P0–P4、MT、NPU-P0 混淆。与 NPU 计划自身阶段的对应关系：D3 对应其 P2（清微单节点通信试点）；D4 的 NPU 计时以其 P3 的 device event/profiler 逐项设门为准，不含多 die/card；D6 是独立设备各自服务独立运行，不是其 P4 的第二家厂商或多机 rank 扩展。

## 2. 目标按能力分级，不一次承诺“完整支持”

| 等级 | 能证明什么 | 对应阶段 |
| --- | --- | --- |
| L0：离线协议 | 模拟设备上的请求、状态机与故障逻辑自洽 | 已有基础，只作回归；D1/D2 的 CPU 替身证据也只到这一级 |
| L1：真机生命周期 | 真实 NPU 能加载 known-good 工件、执行、回读，并能取消、清理和恢复 | D3 |
| L2：固定算子闭环 | 同一语义算子在 GPU 与 NPU 上分别完成真实构建、正确性、合法计时和 fresh confirmation | D4 |
| L3：统一生成与恢复 | 同一 TAIC 入口可按 target/Track 选择两端，完成脚本化搜索、自测、确认、激活及原设备续跑 | D5 |
| L4：独立设备并行 | 至少两个真实物理设备能同时服务独立运行，且同资源互斥、故障不互相扩散 | D6 |

**近期首个真机里程碑是 L2，不是直接承诺 L4 或全部 ShapeForge 功能对齐。** L3 先用脚本化会话证明控制面；真实付费搜索是另行授权的可选实验，不是证明后端接入的必要条件。

### 2.1 不在首轮范围内

- 全局调度器、跨服务 HA、自动 failover，或把一个已有 run 静默迁到另一物理设备。
- 不同硬件之间直接比较 speedup；每个目标先和自己的合法 baseline 比较。
- 为 NPU 强套 Metal ABI、把 CPU reference 当性能 baseline，或用隐藏 CPU/GPU fallback 补足候选执行。
- 为接入设备重写六 RPC、field number、HMAC、BlobChannel 或已有 canonical 合同。
- 首轮即支持 graph/model、多卡协同或所有已有 Track。它们需要单独的能力与任务合同评审。
- 为通过验收缩小已声明的 OpSpec 域。若 NPU 不能覆盖某 dtype、case 或 size，必须保持 blocked，或明确登记一个更小范围的新任务；后者不再声称完成“同一个 OpSpec”的里程碑。

候选继续拥有算法、融合、Tiling、Host Tiling、ShapePlanner 和 ExecutionGeometry。harness 继续拥有任务合同、ABI、安全、测量边界和证据。不得借设备接入或后端适配引入 PatternResolver、LoweringRuleRegistry、StagePartitioner、TileConnector、逐任务算法/tiling registry，或其它中央 planner。

## 3. 为什么现有实现还不能直接达到目标

| 代码位置 | 已核对的限制 | 必须补的能力 |
| --- | --- | --- |
| `taic/orchestrator.py` | v2 要求 `V2LocalEvaluator`，预检、比较、确认等路径直接导入 Metal | 由选中的后端提供这些操作，主循环只消费统一结果 |
| `taic/v2_evaluation.py` | screen、候选评测和确认直接走 Metal | 保留其为 Metal 实现，增加受信的后端装配与执行路径 |
| `tcenv/v2_worker.py` | Track factory 和编译失败处理绑定 Metal | 按冻结的 backend/Track 选择 worker 组件 |
| `tcenv/track/registry.py` | 默认 registry 是 Metal，DSL 可选择性依赖 `metal_dispatch` | registry 按 backend 归属；新后端使用自己的版本化能力与证据，不改旧 Metal 条目的含义 |
| `tcenv/lowering.py`、`tcenv/contract.py` | 存在 MSL 类型、buffer 槽和 grid/threads 假设 | 公共语义与硬件 ABI 投影分开，不把 NPU 改名成 MSL |
| `taic/cli.py` | `prepare_resume` 先按默认参数 `bind_task`，随后才读原 target | 在装任务之前校验记录 target，并把完整选择传入快照恢复 |
| `taic/v2_evaluation.py` | 本地 provenance 的 `device_id` 当前取 `request.target_id` | 区分设备型号档案与物理实例，同时处理旧 epoch 兼容 |
| `tcenv/backends/metal/runtime.py`、`tcenv/gpulock.py` | Metal 使用系统默认设备，GPU 锁默认同一份 | 按实际资源创建上下文和互斥域，不能靠枚举序号冒充稳定身份 |
| `tcenv/evaluate.py` | baseline 环境登记当前只认识 MLX/Torch | 新厂商 runtime/baseline 的实现与环境版本要有登记入口 |
| `tcenv/remote/grpc_service.py` | 生产组合根明确拒绝 NPU contract | 真机 adapter 具备证据后，由受信部署组合根显式启用 |
| `tcenv/remote/job_store.py` | 一个 state store 同时只运行一个 job | 初版每设备组一个服务/state store，通过独立服务并行，而不是先改写调度器 |

显式 NPU 执行绑定的 device group 五字段已经进入 evaluator epoch（`tcenv.remote-device-group-epoch.1`，`tcenv/remote/identity.py` 的 `external_epoch`）。不传 `npu_execution` 的 legacy 路径仍是原来的 epoch。**字段出现在 capability、receipt 或 provenance 中，本身不代替那一次 epoch 计算。** D2 必须对实际 identity 函数做扰动测试。

## 4. 目标装配与两个必须先决定的问题

```mermaid
flowchart LR
  request["OpSpec 实例 + target + Track"] --> binding["一次运行绑定<br/>backend、目标、Track、执行位置"]
  binding --> taic["TAIC 搜索 / 自测 / 确认 / 恢复"]
  binding --> backend["后端操作<br/>预检、builder、ABI、安全、baseline"]
  taic --> executor["EvaluationExecutor"]
  backend --> executor
  executor --> local["本地执行器<br/>固定一个实际设备"]
  executor --> remote["远程执行器<br/>outbox、验签、固定 endpoint/epoch"]
  remote --> site["单设备组服务<br/>job/attempt/lease/state store"]
  site --> worker["worker + VendorDriver"]
  site --> controller["worker 外 DeviceController"]
  worker --> device["GPU 或 NPU"]
  controller --> device
```

具体新接口名称在 D1 的实现评审中确定；这里要求的是职责和身份流，不要求机械新增某个类。

### 决策 A：旧 `device_id` 与 epoch 如何兼容

**2026-12-10 离线实施选择**：保留现有本地 Metal 单实例的 `legacy-target-alias`，不把旧 `device_id` 静默换成序列号；只有显式物理实例绑定才进入新 `physical-instance-v1` epoch。NPU 的显式执行绑定进入 `tcenv.remote-device-group-epoch.1`，五个 group 字段都实际参与摘要。旧 queued/running 记录在新 epoch 下拒绝执行，terminal 记录只按原身份回放。详见 [D0 基线与能力矩阵](GPU与NPU多设备基线.md)。

- `target_id` 是配置档案名；物理实例/设备组是实际运行事实，两者不能长期共用一个值而不说明。
- 当前本地 Metal 把 `device_id` 写成 `target_id`。直接改成序列号会改变 evaluator epoch，使旧结果与新结果不可直接比较。
- D2 开工时必须选择并记录：保留单实例旧路径，或为可区分实例的本地运行建立新 identity/epoch。**不能静默换值后继续沿用旧确认证据。**
- 远程已有字段的语义和 field number 不变。若缺少物理绑定进入测量身份的能力，使用经过评审的新合同版本，不暗改旧字段。

### 决策 B：多设备是否需要中央调度器

首版不需要。先让两个独立 TAIC 进程、两个 run 目录和两个受信执行服务分别运行。只有静态路由无法满足需求时，才另评自动路由；自动路由也不能改变已接受请求的 attempt 设备绑定。

## 5. 分阶段实施与退出门

| 阶段 | 主要交付 | 设备/费用前提 | 能否并行准备 |
| --- | --- | --- | --- |
| D0 | 基线与能力差距矩阵 | 无 | 可与设备资料核验并行 |
| D1 | TAIC 后端/Track/target 解耦及恢复 | 无真实设备；CPU fake | 与 D2 离线部分并行 |
| D2 | 物理设备身份、互斥和受信服务装配 | 真实 Metal 回归需授权 | 厂商离线 adapter 可并行 |
| D3 | NPU known-good 真机生命周期 | 真实 NPU 与具名执行授权 | 算子 ABI/reference 可准备 |
| D4 | 固定人工候选的双后端 L2 闭环 | 两端真实设备授权 | 多设备 CPU 测试可准备 |
| D5 | TAIC L3 搜索、确认、激活与恢复 | 真机集成需授权；付费搜索另批 | 部署与恢复测试可准备 |
| D6 | 两真实设备的 L4 并行与故障隔离 | 至少两个物理资源及授权 | 无 |

### D0　固定基线，先证明能力差距

**工作**

- 保存完整 HEAD、未提交 diff、任务包闭包、prompt 现值及安全 CPU 回归结果；已有失败只分类记录，不靠更新锚点消红。
- 以 `tasks/relu/opspec.json` 为候选切片，列出其 fp16/bf16、NaN 传播、容差、尺寸和用例，而不是只写“逐元素即可”。
- 对真实 NPU 逐项登记：稳定设备身份、编译器、module 格式、ABI、launch/sync、计时来源、取消/清理、reset 范围、可用 baseline。
- 在 `tests/support/` 准备一个 ABI/资源约束明显不同的第二后端替身，只通过测试组合根注入。优先扩充现有 `tests/support/npu_sim/` 的 CPU 替身，不另起一套；其报告恒标 simulated。

**退出**

- 每项未知能力都有 owner 和阻塞原因。
- 现有失败分为旧基线、环境和本阶段新增回归；没有隐藏的必要真机节点。
- 能用一个简单测试证明第二 target 的约束确实到达所选后端。

### D1　解开 TAIC 主链路的 Metal 直连

**工作**

1. 新运行先解析 target/backend，再解析该 backend 的默认或显式 Track；resume 先读记录 target，再装任务和快照。
2. 将预检、正式评测、自测、配对比较、确认和激活所需的 Metal 操作逐项迁入后端适配，保留公共判决、预算和证据逻辑；唯一发布谓词仍只有公共的一份，后端适配不自带发布判定。
3. executor 由受信 backend/Track/执行位置装配；不能只删除“只允许 local”的断言来制造伪远程支持。
4. Track registry 按 backend 归属。新后端能力走自己的版本化登记，不改变现有 Metal 条目和已冻结证据。
5. worker 从冻结选择构造 builder、evaluator 和 geometry adapter；父进程不初始化设备。
6. 公共正确性、容差和报告语义不变；厂商诊断与 baseline 环境事实由对应后端提供。

**固定测试/退出**

- 第二后端替身经过预检、formal、自测和确认入口，import guard 证明公共路径没有 Metal 依赖。
- 替身报告恒标 simulated；即使走到确认入口，模拟耗时也只作诊断，不产生真实设备计时、speedup 或发布结论。
- 两个不同 target 的 run/resume/dry-run 都恢复原 target、Track、prompt 和 evaluator。
- backend/target/Track 不匹配、未知版本及能力缺失在模型请求和设备执行前拒绝。
- 现有 Metal 固定候选、bundle、TileLang `/3` 与发布判定回归通过。

### D2　固定物理实例身份与执行资源

**工作**

- 明确 target 档案与实际 site/device/group 的映射，落实上节 epoch 兼容决策。
- local executor 按稳定身份选择设备；枚举顺序变化、同型号多实例和资源代际变化进入固定测试。
- 核对 device group/profile/topology/resource generation 是否实际进入测量身份，而不只出现在旁路描述中。
- 锁、lease、state store 和健康探针按物理互斥域归属；逻辑组有重叠物理资源时，部署拒绝或使用同一站点 lease。
- 受信生产组合根按 adapter/contract 能力启用服务，不从测试目录加载厂商替身。
- outbox、receipt、provenance、恢复与 A/B 各 cell 均核对同一实际执行身份。

**固定测试/退出**

- 串设备、串组、旧代际、epoch/task-pack 漂移均在接受结果前拒绝。
- 断线、迟到结果和服务重启按原 job/attempt/fence 对账，不自动重跑。
- 现有 Metal quick/formal/replay 通过；远程 versioned confirmation/activation 必须分别完成真实实现及正负例后才登记可用，quick/formal/replay 证据不得替代这两项能力。

### D3　真实 NPU 先走 known-good 生命周期

本阶段对应[既有 NPU 计划](多厂商NPU评测通信抽象-plan.md)的 P2 真实通信试点，只证明 L1，不证明生成算子的正确性或性能。验收项以该计划的 P2 与跨厂商验收矩阵为准；下面只是索引和与 D4 的衔接点，两处不一致时以该计划为准。

**现场输入**

- 设备型号与稳定身份、runtime/driver/SDK/firmware、资源划分。
- 厂商 known-good module、输入输出和成功判据。
- worker 外取消、资源枚举、健康检查与 reset 的真实能力。

**工作与退出**

- 用登记的 builder、工件交接、VendorDriver 和 DeviceController 跑通真实 load/launch/sync/readback。
- 覆盖 GetCapabilities、Submit、Watch/GetJob、Cancel、Retry、超时、worker 消失和服务重启。
- 清理由 worker 外控制器证明；证据不足即 quarantine，不把删除容器当设备清理。
- 其它客户和设备组的资源不被误清，agent 无厂商 shell、任意路径或裸设备地址入口。
- 保存真机身份、工具链、协议与故障证据。若正式编译器/ABI 尚未可用，D4 保持 blocked，不以 known-good module 冒充它。

### D4　用固定人工候选完成 L2

**工作**

1. 明确 NPU 对所选 OpSpec 的完整支持域；不支持项按 §2.1 处理，不静默 skip。
2. 登记 NPU kernel ABI、Track、资源限制、构建与 launch/sync，让固定候选走完整 ArtifactBuilder → 工件交接 → VendorDriver 路径。
3. 使用独立 CPU reference 与既有 `tolerances + scaled_error` 验收，覆盖未写输出、非法访问、尾部、最终 `read_write` 状态和声明的 workspace 规则。
4. 登记真实 NPU baseline 及其实现/环境身份。没有合法 baseline 时只记录正确性和绝对时间，不产生 speedup。
5. 按目标声明计时边界。CPU reference、host wall、设备 event 和 profiler 各自保持原语义；候选负责的 prepare/restore/workspace 工作进入其规定边界。
6. 独立重建 expected，对同一候选做 fresh confirmation；search best 或单次最快观察不作发布结论，发布只经[搜索](搜索.md)的唯一发布谓词。

**退出**

- 同一声明语义的固定候选在 Metal 和真实 NPU 上分别通过构建与数值验收。
- 两个目标各自有可重建的环境、设备、工件和测量身份；登记了合法 baseline 的目标另有 baseline 实现/环境身份，没有的目标按工作项 4 明确记为无 speedup。
- 故意算错、ABI 不符、越界、未写满、超资源和基础设施故障得到正确分类。
- 两端各自完成合法计时和对同一候选的 fresh confirmation。计时来源、同步或完整性不足时保留正确性证据，但不产生计时或性能结论，L2 也不算完成。

### D5　再接入 TAIC 搜索、激活和恢复

**工作**

- 用脚本化模型会话分别驱动两个 target，验证 diagnose/plan/branch/evaluate 的控制流，不先花模型费用。
- formal、自测、配对比较和 fresh confirmation 使用同一运行绑定；身份变化有 typed refusal。
- 中断恢复核对原 target、物理资源、endpoint、epoch、Track、任务包和预算，dry-run 不改写运行。
- 若要登记完整 ShapeForge 生产支持，再单独验收 stable variant、exact one-of-N、独立 fallback、未见分片、两本账和逐 shard 1.10 门。最小 NPU 切片未覆盖这些能力时，不得声称完整功能对齐。
- 真实有界 LLM 搜索另行获得具名授权，记录预算、设备和结果；它不是 D0–D6 任一阶段的前置条件或退出门。

**退出**

- 同一用户入口可分别选择两个目标，走完 L3 声明范围内的生成、确认、激活与恢复。
- 不支持的 Track/功能保持明确不可用，而不是静默退回 Metal、CPU 或默认 Track。
- 搜索最佳与 fresh 确认分账，确认失败、证据缺失或 noisy timing 不产生发布加速比。

### D6　两个真实设备并行，不先造全局调度器

**部署与验收**

- 每个逻辑设备组有独立 frontend、state store、lease owner、worker 和外部 controller。
- 用两个独立 TAIC 进程/run 目录发起运行；显式选择 target/site，已接受 attempt 不换设备。
- 同资源的计时串行，不同物理资源允许并行；重叠物理组必须被识别。

| 场景 | 通过条件 |
| --- | --- |
| GPU A 与 NPU B 同时执行独立任务 | 两端均有真实执行证据，结果身份、工件和账目各自独立 |
| 同一设备组收到两个计时任务 | lease/锁证明计时窗口互斥 |
| 同型号实例枚举顺序变化 | 稳定设备身份和运行归属不变 |
| A 超时或 worker 崩溃，B 正常执行 | A 被清理或隔离，B 的结果和资源不受影响 |
| A 服务重启、客户端断线 | 按原 job/attempt 回放，旧 fence 与 receipt 校验通过 |
| A 拓扑/资源代际变化 | 旧 capability/attempt 被拒绝，重新建立身份 |
| 尝试把原 run 恢复到另一设备 | 明确拒绝；需要新运行，而非沿用旧确认证据 |

跨主机的“并行”由控制端共同开始信号、两端持久 running 状态和设备 lease/事件共同证明；没有共同时钟时不伪造精确时间重叠。共享 CPU、内存带宽、互连或供电造成的干扰单独记录。候选的 fresh 性能确认仍在各自安静窗口执行，不能把并发实验中的测量直接当发布证据。

## 6. 工作拆分与顺序

| 工作线 | 文件所有权示例 | 顺序约束 |
| --- | --- | --- |
| TAIC 主循环与恢复 | `taic/orchestrator.py`、`taic/cli.py`、对应 shared 测试 | 先冻结运行绑定语义，再改主循环 |
| Backend/Track/worker | `taic/v2_evaluation.py`、`tcenv/backends/`、`tcenv/track/`、`tcenv/v2_worker.py` | 与 D1 同步评审，不改候选自由边界 |
| 远程身份与服务装配 | `taic/remote_runtime.py`、`taic/evaluation_outbox.py`、`tcenv/remote/` | 冻结合同后再改 wire/identity |
| 厂商真机适配 | `tcenv/remote/drivers/<vendor>/`、目标档案与部署文件 | 可离线并行；真机集成等 D2 |
| 测试与证据 | `tests/shared/`、`tests/backends/<id>/`、`tests/support/` | 不写共享文件的并发改动；硬件负例不得删除或 xfail 消红 |

合同、身份和主编排器的改动顺序合并评审；独立后端、故障替身和文档可以并行。每个批次都要有固定正例、负例和独立复核。

## 7. 验收与证据交付

### 7.1 最小测试矩阵

- 两 target 装配、不同 ABI/资源约束传播，以及 resume 的目标/Track/prompt/evaluator 恢复。
- 未知 backend、不可用 Track、设备错配、旧 epoch、旧资源代际和缺少能力的拒绝。
- source/build/geometry/artifact/evaluation 身份扰动，以及 device group 对测量 epoch 的实际影响。
- formal、自测、fresh 确认使用同一绑定；dry-run 不修改运行目录。
- 数值错误、NaN/边界 case、非法访问、未写输出、read_write 恢复和 workspace 清理。
- timeout、Cancel、迟到结果、旧 fence、断线、outbox replay、服务重启和资源清理失败。
- 无合法 baseline、缺设备计时、同步不完整、未知 clock domain 时不产生 speedup。
- 两设备并行、同设备互斥、故障隔离及同型号实例的稳定归属。
- 若声明完整 portfolio 支持，再覆盖零命中、单命中、多命中、独立 fallback、未见分片和逐 shard 门。

测试放置遵循 [测试约定](../../tests/README.md)：公共策略放 `tests/shared/`，设备专属行为放 `tests/backends/<backend_id>/`，替身和 fixture 放 `tests/support/`。

### 7.2 每阶段必须留下

本轮 D0 的开工基线、`tasks/relu` 切片、失败分类和真实能力差距登记在 [GPU 与 NPU 多设备基线](GPU与NPU多设备基线.md)；该记录不把模拟证据提升为设备证据。

- 起止完整提交、diff、范围、身份与已知失败分类。
- 固定正负例 node id、命令、实际结果和单进程复现方式。
- 真实设备运行时的工件/构建摘要、工具链、设备、拓扑、资源代际与环境身份。
- 计时样本、同步与完整性、测量边界、噪声处理和 fresh 确认；不把自报 JSON 当独立硬件证明。
- 新纪元的 manifest、可重跑 verifier 和独立 reviewer 结论；不改写已关闭验收包。
- GPU/NPU 或付费实验后更新 [实验索引](../可信harness/实验索引.md)。

安全 CPU 回归为：

```bash
uv run pytest -q -m 'not gpu and not llm and not slow'
```

真实设备节点需要对应授权并实际执行。必要节点被 skip 或环境缺失时，该阶段保持 blocked，不计为通过。

## 8. 最近可开工的五个小批次

1. **已交付（上一轮）**：为 `prepare_resume` 增加两个不同 target 的回归测试，将记录 target 的解析提前到 `bind_task` 之前。
2. **已交付（上一轮）**：让 backend 负责 registry/default Track 解析，验证同名 Track 在不同 backend 下仍有明确归属，且旧 Metal 身份不变。
3. **离线代码与 CPU 对照已交付（本轮）**：预检、formal/selfcheck、guidance、paired compare、确认和激活由冻结的 `v2_submission` 后端操作装配；Metal 继续调用原权威实现。没有开放 v2 远程搜索。
4. **离线代码与 CPU 测试已交付（本轮）**：test-only 第二后端贯穿新运行、自测、确认和 dry-run 恢复，并加入 Metal import guard；`sim-single/1` 保持 interface_only，模拟报告不产生计时、speedup 或发布。
5. **仅离线部分交付（本轮）**：物理实例/epoch 兼容决策、五字段扰动、跨 frontend lease，以及两个事件控制负例已落地：`test_abort_timeout_keeps_attempt_and_physical_lease_until_reconcile_returns` 证明 worker abort 的 reconcile RPC 超时并 quarantine 后，真实 reconcile 返回前仍保持 attempt/跨 frontend lease 且禁止竞争 probe；`test_recovery_and_operator_release_fail_closed_while_another_frontend_holds_lease` 证明启动恢复与 operator `release_quarantine` 遇另一 frontend 持锁时均 typed fail-closed、controller 零调用，放锁后按原 attempt 对账。

   生命周期补修进一步固定：legacy 无 physical resource 时，卡住的 owner reconcile 不再阻塞 constructor、scheduler finally 或 close；物理路径把超时调用的 lease park 在 engine 上，只有最后一个真实 owner 返回才清除 active 并释放 FD。constructor、`release_quarantine` 和 `close(wait)` 始终按 RPC bound 返回；迟到的 reconcile 只解除 parked 互斥，不 retroactively 解除 job quarantine，后续状态迁移需要新的 operator release。`close(wait)` 因 cleanup hazard 返回 `False` 时，仍应分别核对 scheduler 已退出、store 已关闭和 `_close_error` 保留。四个 Event 控制回归覆盖 legacy 启动恢复、physical 启动恢复、物理 operator release 和 parked attempt 的 stop/close，并显式 join 测试线程。D2 仍仅离线部分、未关闭；真实 NPU 的 SDK、known-good module、稳定身份和外部清理仍按能力矩阵 blocked，设备条件满足后才进入 D3。

## 9. 完成定义与状态

- **L2 完成**：一个真实 GPU 目标和一个真实 NPU 目标，对同一声明语义的固定候选分别完成真实构建、正确性、合法计时和 fresh confirmation。
- **L3 完成**：统一 TAIC 入口在声明范围内完成两端的脚本化生成、确认、激活和原设备恢复；所有未实现能力均显式不可用。
- **L4 完成**：D6 的两设备并行、互斥、身份与故障矩阵全部通过。
- **完整 ShapeForge 支持**：还需实际覆盖所声明的 portfolio/fallback/性能范围；L2/L3 不自动暗示它已完成。
- **NPU-P0**：本计划不自动关闭它。只有某阶段的已审查证据明确覆盖其冻结范围，才可另行更新状态；模拟结果永远不能解除真机阻断。

| 阶段 | 状态 | 证据位置 |
| --- | --- | --- |
| D0　基线与能力矩阵 | **离线记录已交付，阶段未关闭**：真实 NPU 资料仍缺；prompt 与 pack 漂移已分别登记到新纪元，真机资料门仍开放 | [D0 基线与能力矩阵](GPU与NPU多设备基线.md) |
| D1　TAIC 主链路解耦 | **离线门槛已交付，完整阶段未关闭**：真实 Metal GPU 回归未授权；80 文件 pack identity 已登记，尚待真实后端验收 | `taic/backend_operations.py`、`tests/shared/test_v2_backend_operations.py` |
| D2　设备身份与服务装配 | **仅离线部分交付，阶段未关闭**：真实设备选择、生产站点与远程 versioned confirmation/activation 仍 blocked | `tcenv/device_identity.py`、`tcenv/remote/physical_resources.py`、`tests/shared/test_remote_physical_resources.py` |
| D3　真实 NPU 生命周期 | **blocked**：需要真实 NPU 与具名执行授权；设备到位前的资料、工件和现场核验项见准备清单 | [真实 NPU 接入准备清单](真实NPU接入准备清单.md) |
| D4　固定算子双后端闭环 | **blocked**：需要两端真实设备、合法计时与 fresh confirmation | 无真机证据 |
| D5　生成、确认、激活与恢复 | **blocked**：离线模拟不解除真机 L3、激活和生产恢复验收 | 无真机证据 |
| D6　真实多设备并行 | **blocked**：需要至少两个真实物理资源及授权 | 无真机证据 |
