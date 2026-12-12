# GPU 与 NPU 多设备基线（D0）

> 本文是 [GPU 与 NPU 多设备支持实施计划](GPU与NPU多设备支持实施计划.md) 的差异证据记录，不是第二份阶段状态权威。这里只记录实际读到的工作区、CPU 测试和能力差距；没有真实设备证据的项目不写“可用”。模拟结果恒为 `simulated=true`、`publication_allowed=false`，不解除 NPU-P0。

## 1. 开工基线与未提交工作边界

- 核对时间：2026-12-10（UTC）。
- 完整 HEAD：`908e83229475a0f7ae40a4fb0636a3b3aa86f19e`。
- 开工时工作区已脏，包含上一轮 prepare_resume/backend-owned Track 增量，以及其它未提交 harness 修改。它们**不是 HEAD 已包含的实现**，本轮没有 reset、checkout、stash、commit 或 push。
- 开工时 tracked diff（不含 untracked 文件）SHA-256：`3fae3d1b2953bacb37029c1929854ffc2ab5f1e513c4615760950a8b4d122ae8`。
- 开工时 untracked 包括 `audit_harness.py`、`taic/backend_tracks.py`、`taic/execution_manifest.py`、计划文档和上一轮测试。`audit_harness.py` 与本任务无关，本轮未读取或修改。
- 上一轮定向结果：`17 passed`，覆盖 backend-owned Track、recorded target resume 和 Metal parent-import guard。

### 修改前安全回归

命令（默认并行，排除 GPU/LLM/slow）：

```bash
uv run pytest -q -m 'not gpu and not llm and not slow'
```

结果：**5359 passed / 44 failed / 10 skipped / 1 warning，831.84s**。没有运行真实 `taic run`、`taic resume`、模型搜索或 GPU/LLM 节点。44 个失败全部先于本轮代码修改，分类如下；不是本轮放行的新回归。

| 分类 | 数量 | 具体证据与处理 |
| --- | ---: | --- |
| 既有 prompt/live-anchor 漂移（处理前） | 13 | 旧锚点 `25d2e428b91c105179599871da05fd811647a9d2764fa944381504f859859364`，现值 `05317db066e64e4225b34b673f7cdad21b83989fd1ee81c848c7831aa505ba6f`。已在独立 Git 快照定位到 `39413f0` 的 6 份 skill 文档变更，并由新纪元 `20261210-prompt-skill-guidance` 登记；旧 prompt grant 不自动续期。 |
| Unix socket 路径环境失败 | 20 | `tests/shared/test_selfcheck_bridge.py` 的 20 个节点在 `sock.bind()` 失败：`OSError: AF_UNIX path too long`；当前 harness 临时根目录过长。 |
| 进程/gRPC 运行环境失败 | 6 | `test_children.py` 2 个、`test_run_detached.py` 2 个；另两个 NPU gRPC 节点在 worker start 失败：`[Errno 9] Bad file descriptor`。它们是并行运行环境失败，不是真实 NPU 证据。 |
| 既有 selfcheck host-authority 失败 | 5 | `tests/shared/test_selfcheck.py` 4 个 host 记录断言，以及 `test_kernel_agent.py::test_self_check_summary_uses_host_rows_after_mirror_tampering`；修改前已返回空/零记录。与本轮后端装配分开，未借本轮改名掩盖。 |

13 个 prompt/live-anchor 节点为：

- `tests/backends/metal/test_candidate_scratch_cpu.py::test_prompt_epoch_and_old_launch_digest_stay_put`
- `tests/shared/test_acceptance_governance.py::test_live_anchors_are_current_and_closed_verifiers_never_read_them`
- `tests/shared/test_bitdelta_unpack_decision.py::test_prompt_pack_and_trust_boundaries_are_unchanged`
- `tests/shared/test_experience_compact_overlay.py::test_default_search_and_prompt_stay_unchanged@real_runs_corpus`
- `tests/shared/test_feedback_evolution.py::test_prompt_fingerprint_and_pack_closure_stay_on_the_anchor`
- `tests/shared/test_gemm_silu_scratch_decision.py::test_prompt_pack_and_trust_boundaries_are_unchanged`
- `tests/shared/test_experience_overlay_injection.py::test_default_session_and_prompt_stay_byte_identical@real_runs_corpus`
- `tests/shared/test_overlay_route_m.py::test_route_m_does_not_move_the_prompt_fingerprint`
- `tests/shared/test_experience_search_prep.py::test_prompt_fingerprint_stays_on_p2m_and_the_overlay_is_only_a_counterfactual@real_runs_corpus`
- `tests/shared/test_scratch_spec.py::test_prompt_surface_matches_the_p2m_epoch`
- `tests/shared/test_scratch_prompt.py::test_prompt_epoch_is_explicit_and_not_aliased`
- `tests/shared/test_seq_handoff_decision.py::test_no_mechanism_was_added_for_this_phase`
- `tests/shared/test_track_mt1a.py::test_prompt_source_fingerprint_moves_to_a_new_epoch_without_rewriting_the_old_baseline`

修改前 `test_no_mechanism_was_added_for_this_phase` 已先通过 78 文件列表与 closure 摘要断言，随后在 prompt 断言失败。因此开工时 pack closure 与锚点的 **78 文件 / `357a6361fd58f6b06006b20cf12002f0c40519419b135d4b8667dcd68c5c2744`** 一致，漂移仅是 prompt。本轮 D1/D2 修改了 closure 内模块并引入 `tcenv/device_identity.py`、`tcenv/remote/physical_resources.py`。该轮登记的 pack identity 为 **80 文件 / `619b66513e252d399cd946e6d1c70740c94efb742aa76c5df27f2c6e5d0e663c`**，纪元 `20261210-multi-device-runtime-identity`。此后闭包成员的字节又在 `20261212-audit2-harness-fixes` 里变过，现行摘要只以 `tests/support/live_anchors.json` 为准。相对锚点新增 `tcenv/device_identity.py` 与 `tcenv/remote/physical_resources.py`，另含 `tcenv/evaluation.py`、`tcenv/remote/identity.py`、`tcenv/remote/job_engine.py` 三个已在闭包内文件的字节变化。先前文档中的 `8c95a15e…` 是最后一轮 lease 修复前的中间摘要，不适用于当前实现。新身份只登记当前代码与 CPU/模拟证据，不把旧运行的确认结果冒充为新实现的结果，也不解除真机或发布阻塞。

## 2. `tasks/relu` 候选切片

数据来自现行 `tasks/relu/opspec.json`、`reference.py` 和 `baselines.json`，不是“逐元素很简单”的推断。

| 项目 | 真实现状 |
| --- | --- |
| 语义 | `y[i] = max(x[i], 0)`；`x <= 0` 写 `+0`，NaN 必须传播。`x` 只读、`y` 只写，均为一维 contiguous。 |
| dtype / 累加与舍入 | `fp16`、`bf16`；OpSpec `acc_dtype=fp32`、`single_round_at_output`、`exact=false`。独立 reference 转 fp64 做 ReLU，输出按实例 dtype 一次舍入。 |
| 容差 | fp16：`rtol=0.002`、`atol_rel=0.001`；bf16：`rtol=0.016`、`atol_rel=0.008`。现行 v2 仍以 `tolerances + scaled_error`、`allow=1.0` 判决。 |
| 形状 | `N >= 1`；`small N=65536`，`paper N=16777216`，两者均登记 `golden` 与 `benchmark`。不支持域不得静默缩小。 |
| 用例 | `normal`、`wide_range`、`large`、`tiny`、`outlier`、`ieee`。`ieee` 注入 NaN、±Inf、-0.0；fp16 tiny 包含 subnormal，bf16 tiny 停在最小正规数以上。`normal` 对 fp16 登记 `_domain_case`，但 v2 搜索不把历史 domain sweep 当成完成。 |
| 记账 | `flops=N`；`min_bytes` 为 `x` 与 `y` 两项之和。 |
| 当前 baseline | 仅 Metal 目标的 `mlx`（`mx.maximum`）与 `torch_mps`（`torch.relu`）。没有真实 NPU baseline 实现或环境身份，不能产生 NPU speedup。 |
| CPU 替身约束 | test-only `npu-kernel` / `npu-launch queue=N` ABI 和独立 `queue_depth` 限制；registry 为 `sim-single/1`、`interface_only`。它只验证约束到达后端，不是另一套 planner 或生产 Track。 |

## 3. 能力矩阵：已实现、离线替身与真实差距

| 能力 | 当前可验证事实 | owner / 阻塞原因 |
| --- | --- | --- |
| target 与物理实例身份 | `LocalDeviceIdentity` 区分 target 档案和实例；Metal 旧路径显式保留 `legacy-target-alias`。显式物理绑定使用新 `physical-instance-v1` epoch。 | D2 离线部分已实施；真实 Metal 序列号/稳定选择未探测，真机回归需授权。 |
| device group 测量 epoch | NPU 显式执行绑定进入 `tcenv.remote-device-group-epoch.1`；group id、vendor、profile、topology、resource generation 均有独立扰动测试。 | D2 离线部分已实施；旧 queued/running epoch 拒绝执行，terminal 只按原身份回放。真实拓扑由厂商/部署提供，当前未知。 |
| 互斥与服务恢复 | 受信 JobEngine 可在显式装配时持有跨 frontend 文件 lease；独立 state store 的同物理组必须共享 lease。attempt 全段持有，probe 等最后一个真实调用返回才释放；重启按原 attempt 回放。 | 仅 vendor-sim CPU 证据。真实锁路径、site 部署和故障矩阵未验收；生产 NPU composition root 仍拒绝。 |
| 编译器 / module | 现有 source/blob/bundle/kernel-module 合同与 fake builder 可离线回放；fake build 恒为 simulator。 | 真实 vendor SDK、编译器版本、known-good module 与摘要未提供；D3/D4 blocked。 |
| kernel ABI / geometry | CPU 替身使用不同 `npu-kernel` ABI 与资源规则；公共 TensorMemoryContract 仍由 harness 派生。 | 真实 NPU 参数、资源、launch 几何和 OpSpec 全支持域未核验；D4 blocked。 |
| launch / sync / readback | 离线 VendorDriver/DeviceController 状态机有正反例。 | 真实 load/launch/sync/readback 未运行；D3 blocked。 |
| 计时来源 | CPU 替身没有设备计时，报告 `speedup=null`、`candidate_us=null`，`measurement_kind=simulated`。 | 真实 DEVICE_EVENT/profiler、clock domain、同步和完整性未验证；D4 blocked。无合法 baseline 时也不得发布 speedup。 |
| Cancel / cleanup / reset | 离线 cancel、lease fence、quarantine、resource generation 与恢复负例存在。 | worker 外真实取消、清理、reset 范围和其它客户资源隔离未验证；D3 blocked。 |
| TAIC v2 主链路 | target/backend/Track 冻结后解析 `v2_submission`；Metal 继续调用原权威实现。公共预算、候选选择、fresh confirmation 和唯一发布谓词未复制。 | D1 离线门槛已实施；v2 搜索仍只接受 local `V2LocalEvaluator`，未宣称远程 v2 搜索可用。真实 Metal 固定候选/GPU 回归需另行授权。 |
| 第二后端替身 | test-only 组合根贯穿新运行装配、preflight、formal/selfcheck、确认入口和两个 target 的 dry-run resume；Metal import guard 生效。 | `sim-single/1` 保持 interface_only，只有显式 test-only simulated 装配可进入；没有真实设备、speedup、发布或 NPU-P0 证据。 |
| fresh confirmation / activation | Metal 仍走原 `confirm_candidate` / `activation_expectation`。模拟确认只写 `unavailable/simulated_result` 诊断，激活 typed refusal。 | 真实 NPU fresh 双构建、独立 expected 和激活未实现；D4/D5 blocked。 |
| 多设备并行 | 离线布局拒绝同物理组使用不同 lease 文件，并拒绝共享一个 JobStore state dir。 | 两个真实物理资源、故障隔离和共同开始信号均未提供；D6 blocked。 |

## 4. 离线验证索引与仍未关闭的门

本轮固定 CPU 测试位于：

- `tests/shared/test_v2_backend_operations.py`：第二后端新运行、preflight、formal/selfcheck、模拟确认、生产 available 拒绝、物理 epoch 和 dry-run resume。
- `tests/shared/test_remote_job_engine.py::test_every_device_group_field_changes_the_actual_npu_measurement_epoch`：五个 group 字段逐一扰动。
- `tests/shared/test_remote_physical_resources.py`：布局、互斥、probe、attempt 和重启回放。
- 既有 Metal paired/manifest/publish、TAIC orchestrator/resume 和远程 NPU 合同回归作为对照。

D3–D6 仍需要真实设备与具名授权。本文不登记真机 correctness、绝对计时、speedup、fresh confirmation、发布或完整 ShapeForge portfolio 支持，也不把离线服务装配描述成生产远程 v2 搜索已经开放。
