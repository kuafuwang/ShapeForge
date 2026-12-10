# 真实 NPU 接入准备清单（设备到位前）

> 本文是 [GPU 与 NPU 多设备支持实施计划](GPU与NPU多设备支持实施计划.md) 的现场准备清单，不证明任何真实设备已存在或可用。当前 NPU-P0 仍 blocked；离线测试和模拟记录不得用于勾掉真机项。

## 1. 先拿到一份最小接入包

设备方需要提供以下资料。没有这些信息时，可以继续做 CPU 合同和模拟故障测试，但不能进入 D3。

| 项目 | 需要交付的事实 | 当前状态 |
| --- | --- | --- |
| 设备与站点 | NPU 型号、可访问站点、设备数量、每组的卡/die/rank 拓扑 | 未提供 |
| 稳定身份 | 设备序列号/UUID，或重启和枚举重排后仍可复核的物理组映射 | 未提供 |
| 软件栈 | runtime、driver、SDK、固件、编译器、profiler 的版本和安装方式 | 未提供 |
| known-good 工件 | 厂商已验证的 executable module、输入输出、运行命令与预期结果 | 未提供 |
| 编译与 ABI | 从任务合同到 module 的正式编译路径、参数、launch geometry 和资源约束 | 未提供 |
| 执行与同步 | load、launch、stream/event 同步、回读和超时的真实语义 | 未提供 |
| 计时 | device event 或其它设备侧时间来源、时钟域、同步与完整性要求 | 未提供 |
| 外部控制 | worker 外的取消、资源枚举、健康检查和故障对账接口 | 未提供 |
| 安全与隔离 | 设备映射、最小权限、客户间资源边界、日志与凭据保留规则 | 未提供 |
| reset 与恢复 | reset 的真实作用域、占用时行为、是否影响同站其它 attempt | 未提供 |

如果厂商暂时只能提供 known-good module，应先做 D3 的通信和生命周期试点；不能把它当成“任务源码到 NPU kernel”的编译器已接通。

## 2. 设备到位前可以继续核验的事项

这些工作只需要正式文档、样例工件和 CPU/模拟组合根，不要求设备在线。

- [ ] 对照 OpSpec 列出目标支持的 dtype、尺寸、layout、访问权限、NaN/Inf 和容差；标出不能覆盖的项。
- [ ] 固定真实 NPU 的 baseline 候选及其实现身份，不能用 CPU reference 代替性能 baseline。
- [ ] 定义 source → ArtifactBuilder → ArtifactBundle → VendorDriver 的工件格式、摘要和版本登记。
- [ ] 给真实 VendorDriver/DeviceController 写接口适配和 typed error 映射，不把厂商 shell 暴露给 agent。
- [ ] 用故障替身覆盖异步完成、缺失 event、迟到结果、worker 消失、controller 不可用和资源清理失败。
- [ ] 验证 device group/profile/topology/resource generation 的每项变化都会影响测量 epoch。
- [ ] 验证超时后控制面按 RPC bound 返回，但物理 lease 直到真实 owner 调用返回才释放。
- [ ] 验证独立 state store 的同物理组共享互斥域，重叠设备组不能静默并行计时。
- [ ] 将模拟结果明确标为 `simulated=true`、`publication_allowed=false`，不进入真实计时、speedup、fresh 或发布。

## 3. 真机到场后的最小验收顺序

### D3：先证明 known-good 生命周期

- [ ] 记录现场设备、拓扑、runtime/driver/SDK/firmware 和工具链版本。
- [ ] 让厂商 known-good module 完成真实 load/launch/sync/readback。
- [ ] 在 host 与实际 worker 入口确认它们操作的是同一物理设备组。
- [ ] 跑通 GetCapabilities → Submit → Watch/GetJob → Cancel/Retry。
- [ ] 覆盖超时、显式取消、worker 被杀、旧 fence 和 frontend 重启。
- [ ] 由 worker 外控制器证明 module/stream/IPC/profiler 等资源已释放；不能证明时隔离并保留诊断。
- [ ] 确认一个客户的清理不会误删另一个客户的资源。

这一步只证明 L1 生命周期，不证明生成的 kernel 正确或有性能。

### D4：再证明固定算子

- [ ] 用固定人工候选走完整构建和真实执行，不先调用模型搜索。
- [ ] 对声明的完整 OpSpec 域逐项验收，不能用隐藏 fallback 或静默 skip 缩小范围。
- [ ] 使用独立 CPU reference 和既有 `tolerances + scaled_error` 判决，覆盖输出未写满、非法访问、尾部、read_write 与 workspace 状态。
- [ ] 建立真实 NPU baseline、实现/环境身份和可比较计时边界。
- [ ] 记录设备侧计时样本、同步/flush、clock domain 和完整性；host wall 只作相应诊断。
- [ ] 独立重建 expected 并对同一候选做 fresh confirmation。

没有合法 baseline 或设备计时的目标只能保留正确性与绝对时间证据，不产生 speedup。

### D5/D6：最后接搜索与多设备

- [ ] 用脚本化会话驱动两端，验证同一 TAIC 选择、确认、激活和原设备恢复。
- [ ] 真实有界模型搜索另行授权，登记预算、模型、设备和结果。
- [ ] 至少两个真实物理资源同时执行独立任务；同资源计时互斥，故障不跨设备扩散。
- [ ] 无共同时钟时不伪造精确重叠；性能 fresh confirmation 仍在各自安静窗口执行。

## 4. 设备未到位时不得提前关闭的门

- [ ] 不把模拟时间或 fake event 写成真实设备时间。
- [ ] 不把已知正确 module 的执行写成 OpSpec 编译链已适配。
- [ ] 不把测试替身的 backend/target/Track 写成生产可用。
- [ ] 不把同一 run 静默迁到另一物理设备后继续沿用旧确认证据。
- [ ] 不把“六 RPC 已通”写成 NPU-P0 已完成。
- [ ] 不把 L2/L3 的局部切片写成完整 ShapeForge portfolio、fallback 或性能支持。

## 5. 设备接入时的证据归档

每个真实设备阶段都应记录：

- 起止提交、工作区差异、任务包与 prompt/测量身份；
- 设备/拓扑/资源代际、runtime/driver/SDK/firmware 与工具链；
- 工件、构建日志摘要、request/attempt/lease/receipt 关联；
- 数值用例、参考与误差、同步/计时边界和原始样本；
- timeout/cancel/清理/恢复的现场结果和必要的人工恢复；
- 新纪元 manifest、可重跑 verifier 与独立 reviewer 结论；
- GPU/NPU 或付费实验后的 [实验索引](../可信harness/实验索引.md) 更新。
