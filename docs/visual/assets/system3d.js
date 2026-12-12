/* Offline pseudo-3D system scenes. No WebGL, library, network, or build step. */
(() => {
  'use strict';

  const doc = (path) => `reader.html?doc=${encodeURIComponent(path)}`;
  const node = (id, label, sub, pos, color, href, extra = {}) => ({
    id, label, sub, pos, color, href: href ? doc(href) : '', size: [1.35, 0.72, 1.05], ...extra,
  });
  const link = (from, to, color = '#4dd8ff', extra = {}) => ({ from, to, color, ...extra });
  const stage = (at, text, active, short) => ({ at, text, active, short });

  const SCENES = {
    pipeline: {
      title: '从 OpSpec 到可发布证据',
      doc: 'docs/架构/评测.md',
      docLabel: '阅读：评测与确认协议',
      duration: 14000,
      camera: { yaw: -0.58, pitch: 0.52, distance: 14, zoom: 1 },
      nodes: [
        node('opspec', 'OpSpec v2', '任务 · oracle · baseline', [-4.2, 0.35, 0], '#4dd8ff', 'docs/架构/v2协议参考.md'),
        node('candidate', '候选与 Track', 'Agent · MSL / bundle / TileLang', [-2.45, 1.15, -0.35], '#b79cff', 'docs/架构/多DSL-Track实施计划.md'),
        node('harness', 'Harness', '编译 → ABI → 正确性 → 计时', [-0.55, 0, 0], '#56d98a', 'docs/架构/评测.md'),
        node('evidence', '原始证据', '身份 · 报告 · 环境', [1.35, 1.05, 0.2], '#4dd8ff', 'docs/架构/构建与评测身份.md'),
        node('fresh', 'Fresh 确认', '搜索种子复核 + fresh 复测', [3.2, 0.15, 0], '#f4c95d', 'docs/架构/搜索.md'),
        node('publish', '发布？', '唯一发布谓词', [4.55, -1.15, -0.2], '#ff9f68', 'docs/架构/搜索.md'),
      ],
      links: [
        link('opspec', 'candidate'),
        link('opspec', 'harness', '#7890b2', { phase: 0.35 }),
        link('candidate', 'harness', '#b79cff', { phase: 0.15 }),
        link('harness', 'evidence', '#56d98a', { phase: 0.4 }),
        link('evidence', 'fresh', '#4dd8ff', { phase: 0.6 }),
        link('fresh', 'publish', '#f4c95d', { phase: 0.8 }),
      ],
      stages: [
        stage(0, '任务合同先固定输入、输出、容差和基线；候选不能改变判卷规则。', 'opspec', '1. 固定任务合同'),
        stage(0.17, '候选拥有自己的算法、tiling 与交付 Track；它只是一份待复核输入。', 'candidate', '2. 生成候选'),
        stage(0.35, 'Harness 重新编译并检查 ABI、安全、正确性和计时；模型自报数字不直接晋级。', 'harness', '3. 独立评测'),
        stage(0.53, '构建产物与评测证据分开保存，candidate、环境和 baseline 身份都要闭合。', 'evidence', '4. 固化证据'),
        stage(0.7, '搜索 best 不是发布：先用搜索种子复核，再用 fresh 种子重新测量。', 'fresh', '5. Fresh 确认'),
        stage(0.87, '只有绑定同一候选、安静计时且满足唯一发布谓词的结果才可对外引用。', 'publish', '6. 决定是否发布'),
      ],
    },
    trust: {
      title: '远程评测的信任边界',
      doc: 'docs/架构/执行运行时与设备扩展.md',
      docLabel: '阅读：执行运行时与 outbox',
      duration: 15000,
      camera: { yaw: -0.68, pitch: 0.58, distance: 14.5, zoom: 1 },
      floors: [
        { rect: [-5.1, -1.5, -2.4, 2.1], y: -0.85, color: '#b79cff', label: '不可信写核区' },
        { rect: [-1.7, -1.5, 1.1, 2.1], y: -0.85, color: '#4dd8ff', label: '控制机 / 持久 outbox' },
        { rect: [1.7, -1.5, 5.0, 2.1], y: -0.85, color: '#56d98a', label: '受信执行域' },
      ],
      nodes: [
        node('agent', '写核 Agent', '只写自己的 agent_work', [-4.0, 0.15, 0.7], '#b79cff', 'docs/security.md'),
        node('outbox', 'Evaluation outbox', 'pending → completed / unavailable', [-1.8, -0.35, 0.2], '#4dd8ff', 'docs/架构/执行运行时与设备扩展.md'),
        node('grpc', 'gRPC + TLS', '结构化请求 · grant', [0.25, 0.45, -0.35], '#4dd8ff', 'docs/架构/执行运行时与设备扩展.md'),
        node('worker', '一次性 Worker', '独立任务合同 · 有界执行', [2.35, 0.55, -0.35], '#56d98a', 'docs/架构/执行运行时与设备扩展.md'),
        node('signed', '签名结果', 'report + evidence + receipt', [4.05, -0.15, 0.55], '#f4c95d', 'docs/架构/执行运行时与设备扩展.md'),
        node('replay', '重放复核', '重新验签 · 检查身份', [-0.25, -1.35, 1.65], '#ff9f68', 'docs/架构/执行运行时与设备扩展.md'),
      ],
      links: [
        link('agent', 'outbox', '#b79cff'),
        link('outbox', 'grpc', '#4dd8ff', { phase: 0.15 }),
        link('grpc', 'worker', '#4dd8ff', { phase: 0.3 }),
        link('worker', 'signed', '#56d98a', { phase: 0.5 }),
        link('signed', 'outbox', '#f4c95d', { phase: 0.65 }),
        link('outbox', 'replay', '#ff9f68', { phase: 0.8 }),
      ],
      stages: [
        stage(0, 'Agent 只提交候选文本，不能改 harness、control、预算或判卷证据。', 'agent', '1. 不可信候选'),
        stage(0.17, '请求先持久化到 outbox；断线后对账，不靠内存重复发送。', 'outbox', '2. 请求先落盘'),
        stage(0.34, '远程只接受结构化 RPC；grant 与 TLS 保护传输，不替代内容认证。', 'grpc', '3. 结构化传输'),
        stage(0.5, 'Worker 重新加载并核对实际 TaskContract，再在一次性有界环境中执行。', 'worker', '4. 受信执行'),
        stage(0.67, '设备侧结果绑定 report、evidence、provenance 和 receipt，并由外部 keyring 验签。', 'signed', '5. 签名证据'),
        stage(0.84, '本机重放仍重新认证完整签名文档；key ID 白名单本身不是完整性证明。', 'replay', '6. 重放也重新认证'),
      ],
    },
    portfolio: {
      title: 'Shape Portfolio：精确分派与独立 fallback',
      doc: 'docs/架构/shape-portfolio实施计划.md',
      docLabel: '阅读：Shape Portfolio 实施计划',
      duration: 15000,
      camera: { yaw: -0.55, pitch: 0.62, distance: 14.5, zoom: 1.02 },
      nodes: [
        node('planner', 'ShapePlanner', '候选自己的覆盖计划', [0, 1.8, -1.35], '#4dd8ff', 'docs/架构/shape-portfolio实施计划.md'),
        node('variantA', 'Variant A', '小 shape 特化', [-3.0, 0.25, 0], '#4dd8ff', 'docs/架构/shape-portfolio实施计划.md'),
        node('variantB', 'Variant B', '中 shape 特化', [0, 0.25, 0], '#b79cff', 'docs/架构/shape-portfolio实施计划.md'),
        node('variantC', 'Variant C', '大 shape 特化', [3.0, 0.25, 0], '#56d98a', 'docs/架构/shape-portfolio实施计划.md'),
        node('dispatch', 'Exact dispatch', '每个实例只选一个 variant', [0, -1.15, 1.3], '#f4c95d', 'docs/架构/shape-portfolio实施计划.md'),
        node('fallback', 'General fallback', '未覆盖实例 · 独立正确性', [3.35, -1.45, 1.7], '#ff9f68', 'docs/架构/shape-portfolio实施计划.md'),
        node('metrics', '两类加速比', '特化命中 / 端到端', [0, -2.25, 2.15], '#4dd8ff', 'docs/架构/shape-portfolio实施计划.md'),
      ],
      links: [
        link('planner', 'variantA', '#4dd8ff'),
        link('planner', 'variantB', '#b79cff', { phase: 0.15 }),
        link('planner', 'variantC', '#56d98a', { phase: 0.3 }),
        link('variantA', 'dispatch', '#4dd8ff', { phase: 0.35 }),
        link('variantB', 'dispatch', '#b79cff', { phase: 0.5 }),
        link('variantC', 'dispatch', '#56d98a', { phase: 0.65 }),
        link('fallback', 'dispatch', '#ff9f68', { dashed: true, phase: 0.7 }),
        link('dispatch', 'metrics', '#f4c95d', { phase: 0.85 }),
      ],
      stages: [
        stage(0, '候选提交 ShapePlanner 和覆盖计划；harness 校验计划，不替候选发明计划。', 'planner', '1. 覆盖计划'),
        stage(0.18, '不同 variant 服务不同 shape；每个变体都有稳定身份和独立构建证据。', 'variantB', '2. 特化变体'),
        stage(0.4, '每个运行时实例执行 exact one-of-N 分派，不能同时命中两个 variant。', 'dispatch', '3. 精确分派'),
        stage(0.6, '未覆盖实例仍由独立 fallback 正确执行，但 fallback 成绩不能记到 variant 名下。', 'fallback', '4. 独立 fallback'),
        stage(0.8, 'specialized_hit 只覆盖特化命中；effective_end_to_end 包含真实 fallback 工作，且每个 shard 独立过门。', 'metrics', '5. 分别核算'),
      ],
    },
    evaluation: {
      title: '一次候选如何通过五道关',
      doc: 'docs/架构/评测.md',
      docLabel: '阅读：五关、容差与计时语义',
      duration: 15000,
      camera: { yaw: -0.58, pitch: 0.54, distance: 14.5, zoom: 1 },
      nodes: [
        node('source', '候选源码', '不可信输入', [-4.25, 0.2, 0], '#b79cff', 'docs/架构/评测.md'),
        node('compile', '1 · 编译', '真实构建', [-2.55, 1.1, -0.2], '#4dd8ff', 'docs/架构/评测.md'),
        node('abi', '2 · ABI / Launch', '资源 · 几何 · 参数', [-0.9, -0.15, 0], '#4dd8ff', 'docs/架构/评测.md'),
        node('guard', '3 · 安全', 'guard band · workspace 清理', [0.85, 0.85, 0], '#56d98a', 'docs/架构/评测.md'),
        node('numeric', '4 · 数值', 'scaled_error · read_write 终值', [2.45, -0.15, 0], '#56d98a', 'docs/架构/评测.md'),
        node('timing', '5 · 计时', '交错测量 · CV 噪声门', [4.0, -0.75, 0.2], '#f4c95d', 'docs/架构/评测.md'),
        node('report', 'EvalReport', '本次判决 ≠ 发布许可', [2.35, -1.85, 1.1], '#ff9f68', 'docs/架构/评测.md'),
      ],
      links: [
        link('source', 'compile', '#b79cff'), link('compile', 'abi'), link('abi', 'guard', '#56d98a', { phase: 0.15 }),
        link('guard', 'numeric', '#56d98a', { phase: 0.3 }), link('numeric', 'timing', '#f4c95d', { phase: 0.5 }),
        link('timing', 'report', '#ff9f68', { phase: 0.7 }),
      ],
      stages: [
        stage(0, '候选只是一份输入。harness 先固定任务合同、资源声明和测量边界。', 'source', '1. 接收候选'),
        stage(0.16, '编译失败会留下构建证据，但构建成功本身不证明结果正确或更快。', 'compile', '2. 真实编译'),
        stage(0.32, 'ABI 与 launch 检查参数、执行几何和资源声明，避免以错误接口运行正确数学。', 'abi', '3. 接口检查'),
        stage(0.47, '保护带检查越界写、漏写与输入不变性；只有声明需要清零的 workspace 才能在计时前清理。', 'guard', '4. 安全与清理'),
        stage(0.62, '正确性只看 tolerances + scaled_error，并包含 read_write 最终状态，不能只比较首个输出。', 'numeric', '5. 数值判决'),
        stage(0.78, '候选与登记 baseline 交错计时，CV 或重复次数不合格时只能标记为不确定。', 'timing', '6. 交错计时'),
        stage(0.91, 'EvalReport 是本次测量判决；要对外发布还必须经过 fresh confirmation 和唯一发布谓词。', 'report', '7. 形成报告'),
      ],
    },
    varlen: {
      title: 'Varlen：从 cu_seqlens 到容量执行',
      doc: 'docs/架构/varlen支持计划.md',
      docLabel: '阅读：变长序列与 L2 capacity',
      duration: 15500,
      camera: { yaw: -0.62, pitch: 0.56, distance: 14.5, zoom: 1 },
      nodes: [
        node('packed', 'Packed sequences', '多条序列连续打包', [-4.15, 0.15, 0], '#b79cff', 'docs/架构/varlen支持计划.md'),
        node('boundaries', 'cu_seqlens', '每条序列的边界', [-2.45, 1.1, -0.2], '#4dd8ff', 'docs/架构/varlen支持计划.md'),
        node('resolved', 'Resolved shape', '本批次真实形状', [-0.8, 0.05, 0], '#4dd8ff', 'docs/架构/varlen支持计划.md'),
        node('host', 'Host Program', '生成 tiling / spans', [0.85, 1.05, 0], '#56d98a', 'docs/架构/native-host-program-ABI.md'),
        node('capacity', 'L2 Capacity', '容量缓冲 · poison padding', [2.35, 0.05, 0], '#f4c95d', 'docs/架构/varlen支持计划.md'),
        node('kernel', 'Metal kernel', '候选自己的循环与状态机', [3.85, 1.0, 0.2], '#b79cff', 'docs/架构/varlen支持计划.md'),
        node('output', '有效输出', '只接受声明范围内的结果', [2.3, -1.45, 1.15], '#56d98a', 'docs/架构/varlen支持计划.md'),
      ],
      links: [
        link('packed', 'boundaries', '#b79cff'), link('boundaries', 'resolved'), link('resolved', 'host', '#56d98a', { phase: 0.15 }),
        link('host', 'capacity', '#f4c95d', { phase: 0.3 }), link('resolved', 'capacity', '#7890b2', { phase: 0.4 }),
        link('capacity', 'kernel', '#b79cff', { phase: 0.55 }), link('kernel', 'output', '#56d98a', { phase: 0.75 }),
      ],
      stages: [
        stage(0, '变长输入不是固定矩形：多条序列打包在同一缓冲区里。', 'packed', '1. 打包序列'),
        stage(0.16, 'cu_seqlens 必须从 0 开始、非递减，并以 total_tokens 结束；非法边界在执行前拒绝。', 'boundaries', '2. 校验边界'),
        stage(0.33, 'resolved shape 描述本批次的真实形状和输入摘要，Host Program 不能拿到空元数据。', 'resolved', '3. 解析本批形状'),
        stage(0.48, 'Host Program 在受控 native64 环境中生成 tiling 和 spans，候选拥有自己的调度算法。', 'host', '4. 主机侧 tiling'),
        stage(0.63, 'L2 capacity 允许容量大于本批有效长度，但 padding 必须按合同毒化或清理，不能偷算进结果。', 'capacity', '5. 容量与 padding'),
        stage(0.78, 'Metal kernel 按实际 dispatch 与 ExecutionGeometry 执行，可以循环，但仍受外部 watchdog 限制。', 'kernel', '6. 设备执行'),
        stage(0.91, '最后只比较声明范围内的输出与 read_write 终值，容量尾部不能成为“正确”的借口。', 'output', '7. 核对有效结果'),
      ],
    },
    identity: {
      title: '证据身份：每种摘要证明什么',
      doc: 'docs/架构/构建与评测身份.md',
      docLabel: '阅读：构建与评测身份',
      duration: 15500,
      camera: { yaw: -0.58, pitch: 0.55, distance: 14.5, zoom: 1 },
      nodes: [
        node('candidate', 'Candidate bytes', 'candidate_sha256', [-4.15, 0.15, 0], '#b79cff', 'docs/架构/构建与评测身份.md'),
        node('bundle', 'Canonical bundle', '路径 · 角色 · 字节', [-2.45, 1.1, -0.2], '#4dd8ff', 'docs/架构/构建与评测身份.md'),
        node('geometry', 'Frozen geometry', 'ExecutionGeometry 先冻结', [-0.8, 0.05, 0], '#4dd8ff', 'docs/架构/构建与评测身份.md'),
        node('artifacts', 'Artifact set', '再计算 artifact_set_digest', [0.85, 1.05, 0], '#56d98a', 'docs/架构/构建与评测身份.md'),
        node('environment', 'Evaluation identity', 'oracle · baseline · 环境', [2.35, 0.05, 0], '#f4c95d', 'docs/架构/构建与评测身份.md'),
        node('confirmation', 'Fresh result', '同一候选的 fresh 复测', [3.85, 1.0, 0.2], '#f4c95d', 'docs/架构/搜索.md'),
        node('publication', 'Publication', '身份闭合后才可引用', [2.3, -1.45, 1.15], '#ff9f68', 'docs/架构/搜索.md'),
      ],
      links: [
        link('candidate', 'bundle', '#b79cff'), link('bundle', 'geometry'), link('geometry', 'artifacts', '#56d98a', { phase: 0.15 }),
        link('artifacts', 'environment', '#f4c95d', { phase: 0.3 }), link('environment', 'confirmation', '#f4c95d', { phase: 0.5 }),
        link('confirmation', 'publication', '#ff9f68', { phase: 0.7 }),
      ],
      stages: [
        stage(0, 'candidate_sha256 必须等于 provenance.source_sha256；Transport 文本哈希不能冒充候选身份。', 'candidate', '1. 候选字节'),
        stage(0.16, 'Canonical bundle 固定 entry 路径、角色、媒体类型与字节，避免同内容换一种布局就换身份。', 'bundle', '2. 规范化交付'),
        stage(0.33, '执行几何先冻结；它决定实际 dispatch，不应在事后按结果重新选择。', 'geometry', '3. 冻结执行几何'),
        stage(0.48, '冻结几何进入 artifact 集后再计算 artifact_set_digest；原生描述符只做交叉审计。', 'artifacts', '4. 工件集摘要'),
        stage(0.63, '评测身份还包括 reference/oracle、baseline 与环境；构建证据和评测证据不能互相替代。', 'environment', '5. 评测环境身份'),
        stage(0.78, '搜索 best 只是搜索观察；只有同一候选的 fresh confirmation 才可能成为发布依据。', 'confirmation', '6. Fresh 复测绑定'),
        stage(0.91, '发布谓词重新核对候选、确认、计时与发布许可，任何身份缺口都只能得到不可发布。', 'publication', '7. 唯一发布口径'),
      ],
    },
    search: {
      title: '搜索、预算与可恢复接力',
      doc: 'docs/架构/搜索.md',
      docLabel: '阅读：委员会、checkpoint 与 resume',
      duration: 16000,
      camera: { yaw: -0.62, pitch: 0.58, distance: 14.5, zoom: 1 },
      nodes: [
        node('first', 'First 委员会', '每轮一个成员', [-4.1, 1.15, -0.2], '#4dd8ff', 'docs/架构/搜索.md'),
        node('second', 'Second 委员会', '交替写核', [-4.1, -1.05, 0.8], '#b79cff', 'docs/架构/搜索.md'),
        node('session', '新 hmz 会话', '读取 TASK · 交回候选', [-2.35, 0.2, 0], '#4dd8ff', 'docs/架构/搜索.md'),
        node('ledger', 'Checkpoint / ledger', '费用 · 轮次 · 候选历史', [-0.65, 1.0, 0], '#56d98a', 'docs/架构/数据层.md'),
        node('control', 'Budget / control', '预算门 · 暂停与续跑', [-0.65, -1.25, 1.0], '#ff9f68', 'docs/架构/搜索.md'),
        node('best', 'Search best', '当前最优观察', [1.15, 0.35, 0], '#f4c95d', 'docs/架构/搜索.md'),
        node('confirm', 'Fresh 确认', '停止搜索后复测', [2.85, 1.0, 0], '#f4c95d', 'docs/架构/搜索.md'),
        node('publish', '发布？', '确认绑定才可发布', [4.05, -0.65, 0.4], '#ff9f68', 'docs/架构/搜索.md'),
      ],
      links: [
        link('first', 'session'), link('second', 'session', '#b79cff', { phase: 0.2 }),
        link('session', 'ledger', '#56d98a', { phase: 0.3 }), link('ledger', 'session', '#7890b2', { dashed: true, phase: 0.45 }),
        link('control', 'ledger', '#ff9f68', { phase: 0.4 }), link('session', 'best', '#f4c95d', { phase: 0.5 }),
        link('best', 'confirm', '#f4c95d', { phase: 0.7 }), link('confirm', 'publish', '#ff9f68', { phase: 0.85 }),
      ],
      stages: [
        stage(0, 'first 与 second 各一名成员，按轮次交替写核；不是并行投票决定正确性。', 'first', '1. 两个委员会'),
        stage(0.15, '通常每轮开启新的 hmz 会话；上一场的 NOTES 和失败反馈进入下一场任务书。', 'second', '2. 接力写核'),
        stage(0.31, '候选、转录、费用与轮次写入 checkpoint，恢复不是凭记忆继续。', 'session', '3. 形成检查点'),
        stage(0.46, 'ledger 让 resume 接回同一搜索；预算门和 control 在发起下一次付费工作前生效。', 'control', '4. 预算与恢复'),
        stage(0.61, '多轮测量留下 search best，但它带有选择偏差，仍然只是搜索中的最优观察。', 'best', '5. 搜索最优观察'),
        stage(0.77, '停止搜索后，当前优胜候选进入搜索种子复核与 fresh 种子复测。', 'confirm', '6. 停止后确认'),
        stage(0.91, '只有确认绑定当前候选且 quiet timing 与发布许可都成立，才得到发布数字。', 'publish', '7. 确认后才发布'),
      ],
    },
    prompt: {
      title: 'Prompt 装配：一场 TASK.md 如何生成',
      doc: 'docs/写核代理读什么.md',
      docLabel: '阅读：写核代理读什么',
      duration: 16000,
      camera: { yaw: -0.62, pitch: 0.58, distance: 15, zoom: 1 },
      nodes: [
        node('opspec', 'OpSpec + ABI', '合同 · oracle · 容差', [-4.35, 1.15, -0.35], '#4dd8ff', 'docs/架构/v2协议参考.md'),
        node('guidance', '冻结读物', 'device · experience · skills', [-4.35, -1.1, 0.65], '#b79cff', 'docs/写核代理读什么.md'),
        node('history', '历史反馈', 'seed · 成绩单 · NOTES', [-2.65, -1.45, 1.0], '#56d98a', 'docs/架构/搜索.md'),
        node('overlay', 'Overlay / tips', '经路由与证据门的建议', [-2.65, 1.55, -0.55], '#f4c95d', 'docs/代理反馈.md'),
        node('brief', 'SessionBrief', '编排器组装本场输入', [-0.65, 0.2, 0], '#4dd8ff', 'docs/架构/搜索.md'),
        node('task', 'TASK.md', 'render_contract · 12KB 预算', [1.25, 0.55, 0], '#f4c95d', 'docs/架构/数据层.md'),
        node('agent', 'hmz Agent', '读任务书并写候选', [3.1, 0.85, 0], '#b79cff', 'docs/写核代理读什么.md'),
        node('evaluation', '外层评测', '独立编译 · 判卷 · 计时', [4.35, -0.35, 0.2], '#56d98a', 'docs/架构/评测.md'),
        node('next', '下一场 TASK', '新种子 · 新反馈 · 新接力', [1.45, -1.75, 1.15], '#4dd8ff', 'docs/架构/搜索.md'),
      ],
      links: [
        link('opspec', 'brief'), link('guidance', 'brief', '#b79cff', { phase: 0.1 }),
        link('history', 'brief', '#56d98a', { phase: 0.2 }), link('overlay', 'brief', '#f4c95d', { phase: 0.3 }),
        link('brief', 'task', '#f4c95d', { phase: 0.4 }), link('task', 'agent', '#b79cff', { phase: 0.55 }),
        link('agent', 'evaluation', '#56d98a', { phase: 0.65 }), link('evaluation', 'next', '#4dd8ff', { phase: 0.8 }),
        link('next', 'history', '#7890b2', { dashed: true, phase: 0.9 }),
      ],
      stages: [
        stage(0, 'OpSpec、只读 reference、派生 ABI 和容差先固定任务合同；模型不能通过提示词改变判卷规则。', 'opspec', '1. 静态任务合同'),
        stage(0.14, 'device、experience 与后端 skills 在 run 开始时冻进 agent_guidance，仓库后续编辑不会静默改变本 run。', 'guidance', '2. 冻结指导材料'),
        stage(0.29, '历史种子、成绩单、失败反馈、NOTES 和经过路由/证据门的 overlay 形成动态输入。', 'overlay', '3. 动态反馈与建议'),
        stage(0.43, 'Orchestrator 把这些字段填进 SessionBrief；此时还没有交给模型，仍可独立校验身份与预算。', 'brief', '4. 组装 SessionBrief'),
        stage(0.58, 'render_contract 先保留必需合同，再加入统一态势块：默认 TASK 12KB，动态层共享 5400 字节。', 'task', '5. 渲染 TASK.md'),
        stage(0.72, 'hmz 只把 TASK.md 和冻结材料交给写核 Agent；Agent 写候选，不能改 harness 或判卷证据。', 'agent', '6. Agent 读取任务书'),
        stage(0.85, '候选回到外层独立编译和评测。模型自报加速比不是验收结论，feedback 来自真实测量。', 'evaluation', '7. 外层独立评测'),
        stage(0.94, '提示面与 guidance 身份留在 run_config；下一场携带新种子和反馈继续，旧授权不会静默沿用。', 'next', '8. 反馈进入下一场'),
      ],
    },
    npu: {
      title: '清微 NPU：离线模拟的明确边界',
      doc: 'docs/架构/清微NPU数据模拟-v2/README.md',
      docLabel: '阅读：清微离线数据模拟',
      duration: 14500,
      camera: { yaw: -0.58, pitch: 0.55, distance: 14.5, zoom: 1 },
      floors: [
        { rect: [-5.0, -1.4, 5.0, 1.8], y: -0.85, color: '#f4c95d', label: 'OFFLINE · simulated=true' },
      ],
      nodes: [
        node('opspec', 'OpSpec / task pack', '任务合同与输入分布', [-4.15, 0.15, 0], '#4dd8ff', 'docs/架构/v2协议参考.md'),
        node('tensors', 'Offline tensors', 'reference / candidate 精确字节', [-2.45, 1.1, -0.2], '#b79cff', 'docs/架构/清微NPU数据模拟-v2/README.md'),
        node('protocol', 'Protocol fixture', 'fake service · 无真实驱动', [-0.8, 0.05, 0], '#4dd8ff', 'docs/架构/清微NPU数据模拟-v2/README.md'),
        node('bundle', 'ArtifactBundle', '字节回放 · 篡改拒绝', [0.85, 1.05, 0], '#56d98a', 'docs/架构/清微NPU数据模拟-v2/README.md'),
        node('simulated', '模拟报告', 'simulated=true', [2.35, 0.05, 0], '#f4c95d', 'docs/架构/清微NPU数据模拟-v2/README.md'),
        node('blocked', 'NPU-P0 blocked', '没有真机正确性或性能证明', [3.85, -0.85, 0.4], '#ff9f68', 'docs/架构/清微NPU数据模拟-v2/README.md'),
      ],
      links: [
        link('opspec', 'tensors', '#b79cff'), link('tensors', 'protocol'), link('protocol', 'bundle', '#56d98a', { phase: 0.2 }),
        link('bundle', 'simulated', '#f4c95d', { phase: 0.45 }), link('simulated', 'blocked', '#ff9f68', { phase: 0.7 }),
      ],
      stages: [
        stage(0, '任务包和 OpSpec 仍然使用 v2 合同，但这只是离线模拟的输入，不证明真实 NPU 支持。', 'opspec', '1. 离线任务包'),
        stage(0.18, '张量窗口、reference 与模拟 candidate 都按精确字节记录，可检查摘要和回放。', 'tensors', '2. 精确张量字节'),
        stage(0.36, '协议 fixture 验证消息、身份和错误路径；fake service 不是设备驱动。', 'protocol', '3. 协议模拟'),
        stage(0.53, 'ArtifactBundle 验证打包、物化和一字节篡改拒绝，证明的是协议与字节完整性。', 'bundle', '4. 字节完整性'),
        stage(0.7, '所有报告都带 simulated=true、publication_allowed=false，不能产生速度比或发布结论。', 'simulated', '5. 明确模拟身份'),
        stage(0.87, 'NPU-P0 仍然 blocked：没有真实设备、真实工具链、真机正确性或性能证据。', 'blocked', '6. 真机证据仍缺失'),
      ],
    },
  };

  // Plain-language narration and visual metaphors. These explain the existing
  // protocol; they are not a second specification or a source of measurements.
  const visual = (kind, label, extra = {}) => ({ kind, label, ...extra });
  const STORYBOOK = {
    pipeline: {
      analogies: [
        '就像考试开始前封存试卷和评分规则，之后谁都不能临时改题。',
        '候选像一份待验货的设计图：可以很有创意，但还不能直接当成合格产品。',
        '像机场安检：东西必须重新过机器，旅客自己说“没问题”不算数。',
        '像给证物封箱：里面装了什么、谁送来的、在什么环境下检查，都要写清楚。',
        '模拟考第一不等于正式录取；同一名选手还要换一批新题重新测。',
        '发布像盖章放行：候选、复测和计时记录必须对得上，缺一项都不能放行。',
      ],
      visuals: [
        visual('lock', '合同冻结'), visual('assemble', '候选只是输入'), visual('scan', '独立复核'),
        visual('seal', '证据封箱'), visual('split', '搜索 ≠ 确认', { labels: ['SEARCH BEST', 'FRESH'] }),
        visual('sign', '唯一发布门'),
      ],
    },
    trust: {
      analogies: [
        '像隔着玻璃窗递图纸：对方可以设计，但不能伸手改实验室的仪器。',
        '像先投进持久信箱，再等待领取；网络断一下，也不会把同一封信重复投递。',
        'grant 像一次性通行证，TLS 像保密运输车；它们保护通行，不替包裹内容背书。',
        'Worker 像独立实验室：先核对收到的确实是这道任务，再开始实验。',
        '签名像火漆印：报告、证据和回执封在一起，拆换任何一部分都会露馅。',
        '重放像拿着原件再验一次，而不是因为“上次看过”就直接相信复印件。',
      ],
      visuals: [
        visual('boundary', '不可信输入'), visual('lock', '先落盘'), visual('boundary', '结构化通行证'),
        visual('scan', '受信执行'), visual('sign', '签名证据'), visual('replay', '重新验签'),
      ],
    },
    portfolio: {
      analogies: [
        '像先画配送地图：候选自己说明负责哪些地址，系统只检查地图是否合法。',
        '像为不同鞋码准备不同的鞋：每双都有固定型号，不能混成一个标签。',
        '像车站闸机只开一条通道：一个运行时实例只能命中一个特化变体。',
        '像主路没覆盖时走独立辅路：仍能到达，但辅路时间不能记到主路成绩里。',
        '像分别统计直达乘客和包含换乘的全程乘客，两个数字回答不同问题。',
      ],
      visuals: [
        visual('assemble', '覆盖计划'), visual('route', '按 shape 特化'), visual('route', 'EXACTLY ONE'),
        visual('split', '成绩不能混算', { labels: ['VARIANT', 'FALLBACK'] }),
        visual('split', '两种问题，两把尺', { labels: ['HIT SPEEDUP', 'END TO END'] }),
      ],
    },
    evaluation: {
      analogies: [
        '考生只能交答卷，不能顺手改答题卡、监考规则或计时器。',
        '像把图纸真的造出来：造不出来有记录，但造出来还不代表能用。',
        '像检查插头的形状和电压：数学再对，接错接口也不能正确运行。',
        '像给机器加防护栏：越界、乱写或偷偷改输入，都要被拦下。',
        '像对完整答案，而不是只看第一题；输出和允许修改的状态都要核对。',
        '像两名选手交替跑步，减少先后顺序和赛场噪声造成的偏差。',
        '成绩单只证明这一次考试；要对外宣传，还要经过 fresh 确认。',
      ],
      visuals: [
        visual('lock', '只接收候选'), visual('assemble', '真实构建'), visual('scan', 'ABI / LAUNCH'),
        visual('boundary', '越界即拒绝'), visual('compare', 'scaled_error'), visual('measure', '交错计时'),
        visual('seal', '本次判决 ≠ 发布'),
      ],
    },
    varlen: {
      analogies: [
        '像把长短不一的绳子放进同一只箱子，而不是给每条绳子单独准备盒子。',
        '像给每段绳子贴刻度：从 0 开始，最后必须正好到总 token 数。',
        '像按装箱单核对本批货物：这批到底有多少、每条多长，都要先弄清。',
        '像调度员先画搬运路线；路线由候选设计，但必须在受控环境里生成。',
        '箱子可以比货物大，但空位必须贴警示，不能把填充物当货物验收。',
        '机器只按路线处理有效格子；可以循环工作，但不能无限运行。',
        '验收只看清单内的货物和允许修改的位置，箱子尾部不能充当答案。',
      ],
      visuals: [
        visual('pack', '变长序列装箱'), visual('timeline', '0 → total_tokens'), visual('compare', '本批真实 shape'),
        visual('assemble', 'HOST TILING'), visual('pack', '有效区 / poison'), visual('scan', '按几何执行'),
        visual('compare', '只验收有效输出'),
      ],
    },
    identity: {
      analogies: [
        '像给原稿按指纹：运输包装的名字不能冒充原稿本身的身份。',
        '像把多页材料按规定顺序装订，避免换种摆法就被误认为另一份材料。',
        '像浇筑前冻结模具：实际怎样执行，不能看到结果后再回头选择。',
        '把冻结模具也放进证物袋再封口，保证它确实参与了这次执行。',
        '像记录裁判、赛道和天气：同一候选换个判卷环境，也不是同一次评测。',
        '像同一名选手换一天重新检录和比赛，而不是引用训练时的最好成绩。',
        '所有印章都要互相对得上；任何一处身份缺口，都不能发布。',
      ],
      visuals: [
        visual('seal', 'CANDIDATE SHA'), visual('assemble', 'CANONICAL'), visual('lock', 'GEOMETRY FROZEN'),
        visual('seal', 'ARTIFACT SET'), visual('compare', 'ORACLE / BASELINE / ENV'),
        visual('split', '同一候选，重新测', { labels: ['SEARCH', 'FRESH'] }), visual('sign', '身份闭合'),
      ],
    },
    search: {
      analogies: [
        '像两位司机轮流开车，不是很多人同时投票决定哪个答案正确。',
        '像接力赛交棒：新会话拿到上场笔记，但不会假装记得上一场。',
        '像每跑一段就写下里程和花费，恢复时按日志继续，而不是凭印象。',
        '像旅行预算和停靠点：下一次付费出发前，先检查还能不能走、该不该走。',
        '像多次试跑后的当前最好成绩，挑出来的第一名天然带有选择偏差。',
        '像决赛前重新检录：先复核旧题，再用新题测同一个优胜候选。',
        '确认书上的编号必须和候选编号一致，安静计时和发布许可也都要成立。',
      ],
      visuals: [
        visual('timeline', 'FIRST → SECOND'), visual('replay', '新会话接力'), visual('seal', 'CHECKPOINT'),
        visual('budget', '先过预算门', { label: 'BUDGET' }), visual('measure', 'SEARCH BEST'),
        visual('split', '复核 + fresh', { labels: ['REPLAY', 'FRESH'] }), visual('sign', '绑定后才发布'),
      ],
    },
    prompt: {
      analogies: [
        '像先锁死比赛规则：提示词可以解释规则，却不能趁写提示时改规则。',
        '像出发时复印并封存地图，仓库里的地图以后改版，也不会偷换本次行程的地图。',
        '像把上次经验和审核过的建议放进行囊，而不是把所有聊天记录都倒进去。',
        '像把合同、地图和行囊放上装配台，先核对清楚，再交给执行者。',
        '像固定容量背包：必需合同先装，动态经验共享剩余空间，不能无限塞。',
        '像把同一本任务书交给新司机；司机负责开车，不负责改交通法规。',
        '像作品送回独立质检，作者自己报的分数不会直接写进验收单。',
        '像把本场经验交给下一班车：新种子、新反馈，重新形成下一份任务书。',
      ],
      visuals: [
        visual('lock', '静态任务合同'), visual('seal', 'FROZEN GUIDANCE'), visual('assemble', 'HISTORY + OVERLAY'),
        visual('assemble', 'SESSION BRIEF'), visual('budget', '12 KB / 5400 B'), visual('route', 'TASK → AGENT'),
        visual('scan', '外层独立评测'), visual('replay', '反馈接力'),
      ],
    },
    npu: {
      analogies: [
        '模拟器也使用同一张考卷，但答完模拟卷不代表真实设备已经支持。',
        '像保存每粒积木的精确位置，之后可以逐字节核对和回放。',
        '像用木偶排练设备操作：能练消息流程，但木偶不是硬件驱动。',
        '封条能证明包裹没被动过，却不能证明包裹里的机器真的跑过。',
        '像飞行模拟器：可以验证流程和仪表，但报告必须明确写着“模拟”。',
        '模拟飞行时长不能当成真机驾照；没有真机证据，NPU-P0 就仍然 blocked。',
      ],
      visuals: [
        visual('lock', '同一任务合同'), visual('seal', '精确字节'), visual('boundary', 'FAKE SERVICE'),
        visual('sign', '完整性 ≠ 真机'), visual('simulate', 'SIMULATED = TRUE'), visual('blocked', 'NPU-P0 BLOCKED'),
      ],
    },
  };
  const SUPPORTED_EFFECTS = new Set([
    'lock', 'assemble', 'scan', 'seal', 'split', 'sign', 'boundary', 'replay',
    'route', 'compare', 'measure', 'pack', 'timeline', 'budget', 'simulate', 'blocked',
  ]);
  for (const [sceneId, story] of Object.entries(STORYBOOK)) SCENES[sceneId].story = story;

  function validateScenes() {
    for (const [sceneId, scene] of Object.entries(SCENES)) {
      const ids = new Set(scene.nodes.map((item) => item.id));
      if (ids.size !== scene.nodes.length) throw new Error(`${sceneId}: duplicate node id`);
      for (const item of scene.links) {
        if (!ids.has(item.from) || !ids.has(item.to)) throw new Error(`${sceneId}: broken link ${item.from} → ${item.to}`);
      }
      for (const item of scene.stages) {
        if (!ids.has(item.active)) throw new Error(`${sceneId}: unknown stage node ${item.active}`);
      }
      if (!scene.story || scene.story.analogies.length !== scene.stages.length || scene.story.visuals.length !== scene.stages.length) {
        throw new Error(`${sceneId}: narration and visual metadata must cover every stage`);
      }
      for (const effect of scene.story.visuals) {
        if (!SUPPORTED_EFFECTS.has(effect.kind)) throw new Error(`${sceneId}: unsupported effect ${effect.kind}`);
      }
    }
  }
  validateScenes();

  const clamp = (value, low, high) => Math.max(low, Math.min(high, value));
  const lerp = (a, b, t) => a.map((value, index) => value + (b[index] - value) * t);
  const rgb = (hex) => {
    const value = Number.parseInt(hex.slice(1), 16);
    return [(value >> 16) & 255, (value >> 8) & 255, value & 255];
  };
  const shade = (hex, factor, alpha = 1) => {
    const [r, g, b] = rgb(hex);
    return `rgba(${Math.round(r * factor)},${Math.round(g * factor)},${Math.round(b * factor)},${alpha})`;
  };

  function transform(point, camera) {
    const [x, y, z] = point;
    const cy = Math.cos(camera.yaw), sy = Math.sin(camera.yaw);
    const cp = Math.cos(camera.pitch), sp = Math.sin(camera.pitch);
    const rx = cy * x + sy * z;
    const rz = -sy * x + cy * z;
    return [rx, cp * y - sp * rz, sp * y + cp * rz];
  }

  function project(point, camera, viewport) {
    const [x, y, z] = transform(point, camera);
    const depth = Math.max(1, camera.distance + z);
    const scale = viewport.unit * camera.zoom / depth;
    return {
      x: viewport.width / 2 + x * scale,
      y: viewport.height * 0.52 - y * scale,
      depth,
      scale,
    };
  }

  function init() {
    const canvas = document.querySelector('#system-3d-canvas');
    if (!canvas || !canvas.getContext) return;
    const context = canvas.getContext('2d');
    if (!context) return;
    const title = document.querySelector('#scene-title');
    const caption = document.querySelector('#scene-caption');
    const steps = document.querySelector('#scene-steps');
    const docLink = document.querySelector('#scene-doc');
    const progress = document.querySelector('#scene-progress');
    const play = document.querySelector('#scene-play');
    const reset = document.querySelector('#scene-reset');
    const previousStage = document.querySelector('#scene-prev');
    const nextStage = document.querySelector('#scene-next');
    const cameraMode = document.querySelector('#scene-camera');
    const chapterCount = document.querySelector('#scene-chapter-count');
    const chapterTitle = document.querySelector('#scene-chapter-title');
    const analogy = document.querySelector('#scene-analogy');
    cameraMode.hidden = true;
    const tabs = [...document.querySelectorAll('[data-scene]')];
    const reducedMotion = window.matchMedia && window.matchMedia('(prefers-reduced-motion: reduce)').matches;
    const state = {
      sceneId: 'pipeline', elapsed: 0, playing: !reducedMotion, stageIndex: -1,
      camera: { ...SCENES.pipeline.camera }, dragging: null, width: 1, height: 1, unit: 1,
    };
    let hitRegions = [];

    function viewport() {
      return { width: state.width, height: state.height, unit: state.unit };
    }

    function resize() {
      const rect = canvas.getBoundingClientRect();
      const ratio = Math.min(2, window.devicePixelRatio || 1);
      state.width = Math.max(1, rect.width);
      state.height = Math.max(1, rect.height);
      state.unit = Math.min(state.width * 1.25, state.height * 2.0);
      canvas.width = Math.round(state.width * ratio);
      canvas.height = Math.round(state.height * ratio);
      context.setTransform(ratio, 0, 0, ratio, 0, 0);
      draw();
    }

    function drawFloor(floor, camera) {
      const [x1, z1, x2, z2] = floor.rect;
      const points = [[x1, floor.y, z1], [x2, floor.y, z1], [x2, floor.y, z2], [x1, floor.y, z2]]
        .map((point) => project(point, camera, viewport()));
      context.beginPath();
      points.forEach((point, index) => index ? context.lineTo(point.x, point.y) : context.moveTo(point.x, point.y));
      context.closePath();
      context.fillStyle = shade(floor.color, 0.45, 0.15);
      context.fill();
      context.strokeStyle = shade(floor.color, 0.9, 0.32);
      context.lineWidth = 1;
      context.stroke();
      const center = project([(x1 + x2) / 2, floor.y, (z1 + z2) / 2], camera, viewport());
      context.fillStyle = shade(floor.color, 1, 0.65);
      context.font = '11px -apple-system, BlinkMacSystemFont, "Segoe UI", sans-serif';
      context.textAlign = 'center';
      context.fillText(floor.label, center.x, center.y + 4);
    }

    function drawLink(item, byId, camera) {
      const start = project(byId[item.from].pos, camera, viewport());
      const end = project(byId[item.to].pos, camera, viewport());
      context.beginPath();
      context.moveTo(start.x, start.y);
      context.lineTo(end.x, end.y);
      context.strokeStyle = shade(item.color, 0.9, item.dashed ? 0.48 : 0.55);
      context.lineWidth = item.dashed ? 1.4 : 1.8;
      context.setLineDash(item.dashed ? [6, 5] : []);
      context.stroke();
      context.setLineDash([]);
    }

    const FACES = [
      [[0, 1, 2, 3], 0.68], [[4, 7, 6, 5], 0.82], [[0, 4, 5, 1], 0.76],
      [[1, 5, 6, 2], 0.94], [[2, 6, 7, 3], 1.08], [[3, 7, 4, 0], 0.62],
    ];

    function drawNode(item, camera, active) {
      const [sx, sy, sz] = item.size.map((value) => value / 2);
      const corners = [
        [-sx, -sy, -sz], [sx, -sy, -sz], [sx, sy, -sz], [-sx, sy, -sz],
        [-sx, -sy, sz], [sx, -sy, sz], [sx, sy, sz], [-sx, sy, sz],
      ].map(([x, y, z]) => [item.pos[0] + x, item.pos[1] + y, item.pos[2] + z]);
      const projected = corners.map((point) => project(point, camera, viewport()));
      const faces = FACES.map(([indices, factor]) => ({
        factor,
        points: indices.map((index) => projected[index]),
        depth: indices.reduce((sum, index) => sum + projected[index].depth, 0) / indices.length,
      })).sort((a, b) => b.depth - a.depth);
      for (const face of faces) {
        context.beginPath();
        face.points.forEach((point, index) => index ? context.lineTo(point.x, point.y) : context.moveTo(point.x, point.y));
        context.closePath();
        context.fillStyle = shade(item.color, face.factor, 0.9);
        context.fill();
        context.strokeStyle = shade(item.color, 1.15, 0.72);
        context.lineWidth = 1;
        context.stroke();
      }
      const center = project(item.pos, camera, viewport());
      if (active) {
        context.beginPath();
        context.arc(center.x, center.y, 31 + Math.sin(state.elapsed / 240) * 3, 0, Math.PI * 2);
        context.strokeStyle = shade(item.color, 1.2, 0.7);
        context.lineWidth = 2;
        context.stroke();
      }
      context.textAlign = 'center';
      context.shadowColor = 'rgba(0,0,0,.85)';
      context.shadowBlur = 5;
      context.fillStyle = '#eef6ff';
      context.font = '600 12px -apple-system, BlinkMacSystemFont, "Segoe UI", "PingFang SC", sans-serif';
      context.fillText(item.label, center.x, center.y - 43);
      context.fillStyle = '#b4c5dc';
      context.font = '10px -apple-system, BlinkMacSystemFont, "Segoe UI", "PingFang SC", sans-serif';
      context.fillText(item.sub, center.x, center.y + 48);
      context.shadowBlur = 0;
      hitRegions.push({ x: center.x, y: center.y, radius: 52, href: item.href, label: item.label });
    }

    function drawParticle(item, byId, camera) {
      const activeId = state.stageIndex >= 0 ? SCENES[state.sceneId].stages[state.stageIndex].active : '';
      if (item.from !== activeId && item.to !== activeId) return;
      const phase = ((state.elapsed / 2400) + (item.phase || 0)) % 1;
      const point = lerp(byId[item.from].pos, byId[item.to].pos, phase);
      const projected = project(point, camera, viewport());
      context.beginPath();
      context.arc(projected.x, projected.y, Math.max(2.6, projected.scale * 0.055), 0, Math.PI * 2);
      context.fillStyle = item.color;
      context.shadowColor = item.color;
      context.shadowBlur = 13;
      context.fill();
      context.shadowBlur = 0;
    }

    function draw() {
      const scene = SCENES[state.sceneId];
      const byId = Object.fromEntries(scene.nodes.map((item) => [item.id, item]));
      context.clearRect(0, 0, state.width, state.height);
      const background = context.createRadialGradient(
        state.width * 0.48, state.height * 0.38, 10,
        state.width * 0.5, state.height * 0.55, Math.max(state.width, state.height) * 0.75,
      );
      background.addColorStop(0, '#142a45');
      background.addColorStop(1, '#07101d');
      context.fillStyle = background;
      context.fillRect(0, 0, state.width, state.height);
      for (const floor of scene.floors || []) drawFloor(floor, state.camera);
      for (const item of scene.links) drawLink(item, byId, state.camera);
      hitRegions = [];
      const activeId = state.stageIndex >= 0 ? scene.stages[state.stageIndex].active : '';
      const ordered = [...scene.nodes].sort((a, b) =>
        project(b.pos, state.camera, viewport()).depth - project(a.pos, state.camera, viewport()).depth);
      for (const item of ordered) drawNode(item, state.camera, item.id === activeId);
      for (const item of scene.links) drawParticle(item, byId, state.camera);
    }

    function updateStage() {
      const scene = SCENES[state.sceneId];
      const ratio = state.elapsed / scene.duration;
      let index = 0;
      for (let i = 0; i < scene.stages.length; i += 1) {
        if (ratio >= scene.stages[i].at) index = i;
      }
      if (index === state.stageIndex) return;
      state.stageIndex = index;
      caption.textContent = scene.stages[index].text;
      chapterCount.textContent = `${String(index + 1).padStart(2, '0')} / ${String(scene.stages.length).padStart(2, '0')}`;
      chapterTitle.textContent = scene.stages[index].short.replace(/^\d+\.\s*/, '');
      analogy.textContent = scene.story.analogies[index];
      [...steps.children].forEach((item, i) => item.classList.toggle('active', i === index));
      progress.setAttribute('aria-valuetext', scene.stages[index].short);
      draw();
    }

    function seekStage(index) {
      const scene = SCENES[state.sceneId];
      const wrapped = (index + scene.stages.length) % scene.stages.length;
      state.elapsed = Math.min(0.999, scene.stages[wrapped].at + 0.002) * scene.duration;
      progress.value = String(Math.round(state.elapsed / scene.duration * 1000));
      updateStage();
      draw();
    }

    function setScene(sceneId) {
      state.sceneId = sceneId;
      state.elapsed = 0;
      state.stageIndex = -1;
      state.camera = { ...SCENES[sceneId].camera };
      const scene = SCENES[sceneId];
      title.textContent = scene.title;
      docLink.href = scene.doc;
      docLink.textContent = scene.docLabel;
      steps.replaceChildren(...scene.stages.map((item, index) => {
        const li = document.createElement('li');
        const button = document.createElement('button');
        button.type = 'button';
        button.textContent = item.short;
        button.setAttribute('aria-label', `跳到第 ${index + 1} 幕：${item.short}`);
        button.addEventListener('click', () => seekStage(index));
        li.append(button);
        return li;
      }));
      for (const tab of tabs) {
        const selected = tab.dataset.scene === sceneId;
        tab.classList.toggle('active', selected);
        tab.setAttribute('aria-pressed', String(selected));
      }
      canvas.setAttribute('aria-label', `${scene.title}。拖动旋转，滚轮缩放，点击节点阅读对应文档。`);
      try { window.history.replaceState(null, '', `#${sceneId}`); } catch (_error) { /* file:// may restrict history writes */ }
      updateStage();
      draw();
    }

    function updatePlayButton() {
      play.textContent = state.playing ? '暂停动画' : '播放动画';
      play.setAttribute('aria-pressed', String(state.playing));
    }

    previousStage.addEventListener('click', () => seekStage(state.stageIndex - 1));
    nextStage.addEventListener('click', () => seekStage(state.stageIndex + 1));
    play.addEventListener('click', () => {
      state.playing = !state.playing;
      updatePlayButton();
    });
    reset.addEventListener('click', () => {
      state.camera = { ...SCENES[state.sceneId].camera };
      state.elapsed = 0;
      updateStage();
      draw();
    });
    progress.addEventListener('input', () => {
      state.elapsed = Number(progress.value) / 1000 * SCENES[state.sceneId].duration;
      updateStage();
      draw();
    });
    for (const tab of tabs) tab.addEventListener('click', () => setScene(tab.dataset.scene));

    canvas.addEventListener('pointerdown', (event) => {
      canvas.focus();
      canvas.setPointerCapture(event.pointerId);
      state.dragging = { x: event.clientX, y: event.clientY, yaw: state.camera.yaw, pitch: state.camera.pitch, moved: 0 };
      canvas.style.cursor = 'grabbing';
    });
    canvas.addEventListener('pointermove', (event) => {
      if (!state.dragging) return;
      const drag = state.dragging;
      const dx = event.clientX - drag.x, dy = event.clientY - drag.y;
      drag.moved = Math.max(drag.moved, Math.hypot(dx, dy));
      state.camera.yaw = drag.yaw + dx * 0.008;
      state.camera.pitch = clamp(drag.pitch + dy * 0.006, -0.15, 1.25);
      draw();
    });
    canvas.addEventListener('pointerup', (event) => {
      const drag = state.dragging;
      state.dragging = null;
      canvas.style.cursor = 'grab';
      if (drag && drag.moved < 5) {
        const rect = canvas.getBoundingClientRect();
        const x = event.clientX - rect.left, y = event.clientY - rect.top;
        const hit = hitRegions.find((region) => region.href && Math.hypot(x - region.x, y - region.y) <= region.radius);
        if (hit) window.location.href = hit.href;
      }
    });
    canvas.addEventListener('pointercancel', () => { state.dragging = null; canvas.style.cursor = 'grab'; });
    canvas.addEventListener('wheel', (event) => {
      event.preventDefault();
      state.camera.zoom = clamp(state.camera.zoom * (event.deltaY > 0 ? 0.93 : 1.07), 0.6, 1.65);
      draw();
    }, { passive: false });
    canvas.addEventListener('keydown', (event) => {
      if (event.key === ' ') {
        event.preventDefault();
        state.playing = !state.playing;
        updatePlayButton();
      } else if (event.key === 'ArrowLeft' || event.key === 'ArrowRight') {
        event.preventDefault();
        state.camera.yaw += event.key === 'ArrowLeft' ? -0.1 : 0.1;
      } else if (event.key === 'ArrowUp' || event.key === 'ArrowDown') {
        event.preventDefault();
        state.camera.pitch = clamp(state.camera.pitch + (event.key === 'ArrowUp' ? -0.08 : 0.08), -0.15, 1.25);
      } else if (event.key === '+' || event.key === '=' || event.key === '-') {
        event.preventDefault();
        state.camera.zoom = clamp(state.camera.zoom * (event.key === '-' ? 0.93 : 1.07), 0.6, 1.65);
      } else if (event.key === 'Home') {
        event.preventDefault();
        state.camera = { ...SCENES[state.sceneId].camera };
      } else {
        return;
      }
      draw();
    });

    if (window.ResizeObserver) new ResizeObserver(resize).observe(canvas);
    else window.addEventListener('resize', resize);
    const initialScene = SCENES[window.location.hash.slice(1)] ? window.location.hash.slice(1) : 'pipeline';
    setScene(initialScene);
    updatePlayButton();
    resize();

    let previous = 0;
    function frame(now) {
      const delta = previous ? Math.min(50, now - previous) : 16;
      previous = now;
      if (state.playing && !document.hidden) {
        const scene = SCENES[state.sceneId];
        state.elapsed = (state.elapsed + delta) % scene.duration;
        if (!state.dragging) state.camera.yaw += delta * 0.000025;
        progress.value = String(Math.round(state.elapsed / scene.duration * 1000));
        updateStage();
        draw();
      }
      window.requestAnimationFrame(frame);
    }
    window.requestAnimationFrame(frame);
  }

  window.SFSystem3D = { SCENES, STORYBOOK, project, transform, init, validateScenes };
  // The vendored Three.js renderer takes precedence. This Canvas renderer is
  // kept as an offline/no-WebGL fallback and is invoked by system3d-webgl.js.
  if (typeof document !== 'undefined' && !window.THREE) init();
})();
