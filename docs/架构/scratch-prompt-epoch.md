[English](scratch-prompt-epoch.en.md) | [简体中文](scratch-prompt-epoch.md)

# ScratchSpec 提示面 epoch（P2-M）

> **快照说明**：这是 P2-M 阶段的历史记录（2026-11-26 归档核对），文中的文件数、摘要和测试计数只对应那个 epoch。当前状态见 [AGENTS.md](../../AGENTS.md)，现场值见 `tests/support/live_anchors.json`。

## 先读：这里改的是“模型看到的说明”

| 术语 | 大白话解释 | 本文中的作用 |
| --- | --- | --- |
| prompt surface | 写核代理实际看到的系统提示、任务书、技能和经验文本 | 把已实现的 ScratchSpec 规则准确教给代理 |
| epoch | 一次有明确前后指纹的提示面版本边界 | 旧证据不被静默当成新提示下的证据 |
| prompt digest | 提示面内容的摘要指纹 | 提示改变后，旧授权和 overlay grant 会变 stale |
| stale | 记录仍然保留，但已不适用于当前提示或协议 | 不是删除历史，也不是自动重签 |
| same-protocol A/B | 两侧只改一个因素，其余测量与任务协议相同 | 性能示例只用于消融，不产生发布结论 |

```mermaid
flowchart LR
  impl["P2-I：ScratchSpec 合同已实现"] --> old["旧提示仍有过时描述"]
  old --> edit["P2-M：更新 prompts、MSL reference 与写核技能"]
  edit --> digest["登记 previous/new prompt 摘要<br/>形成 prompt-epoch.json"]
  digest --> agent["后续写核会话看到完整 scratch 生命周期"]
  digest --> stale["后续提示再变化时<br/>旧 grant 标 stale，不自动继承"]
  edit --> evidence["旧候选、证据与 manifest 原字节保留"]
```

P2-M 把已在 P2-I 实现的 ScratchSpec 合同送进写核代理实际可见的提示面。此前 `system_prompt_v2` 仍把 bundle geometry 写成“只有三个 key”，`msl_reference` 还说 contract 没有 scratch，这两个描述都已过时。

## 修改面

- `taic/prompts.py`：msl-single 的 launch scratch 语法、msl-bundle 的可选顶层 `scratch` 与 stage uses、三种 init policy、每轮重算、barrier、fallback 和同协议 A/B。
- `backends/metal/skills/msl_reference.md`：完整生命周期、反射 write、受限 fp32 texture、guard/probe、禁止输出借用/prepare 缓存/跨 TG 自旋/无序浮点 atomics。
- `taic/flows/kernel_once/skills/taic-tools/SKILL.md`：写核会话中的测量与正确性检查方法。
- `docs/agent-skills.md` 与 `docs/写核代理读什么.md`：把“提示面尚未引用”改为真实落点。

提示特别强调：**correctness out1/out3 即使对 `device_zero` scratch 也填 poison，out2 才填零**。声明 `zero` 只决定计时窗内的 fill，不允许全局 flag 依赖初值为零。每个计时迭代都重新生成中间结果，prepare 缓存不属于合法优化。

## 摘要与历史边界

- previous prompt SHA-256：`27e2bd2c2dfe3c009b065e1e83c9e2051bed9381fce79aa36b92618c2ac0fe3c`
- P2-M 新 prompt SHA-256：`e9d28ff61819a041610d763f5c1464ea860265be2d414f78c15a1f8aea1fdbcf`
- parent HEAD：`2383bae8a3f56c5dec317e819b46c38b755aa737`
- P2-M 当时 pack closure 仍为 79 文件，digest `5512395852ea…`

`prompt-epoch.json` 是新旧摘要的权威登记。旧测试继续钉住各自的历史值。P2-M 把当时的 live 锚点前进到上述新值，没有 old→new hash 别名，也没有把 `current_prompt_sha1()` 改成动态自证。后来的提示面又移动过；上面两个摘要仍是这份 epoch 的前后值。提示变化会使旧 overlay grant 变成 stale，本阶段不重签、不修改 `trust.toml`，也不扩大权限。

P2-I/J/K/L 的候选、证据和 manifest 保持原字节。没有改 `experience.md`、六 RPC、字段号、HMAC 或 BlobChannel，没有启动模型搜索。性能示例只说明如何做同协议消融，不发布新的 speedup；GEMM Split-K 的负结果与 small 两阶段负结果同样进入指导。

`tests/support/golden/metal/hw_off.json` 是允许随提示更新重新生成的 live off baseline，本阶段通过 `tests.support.hw_golden --record` 重录，旧文件保存在 P2-M `hw_off-previous.json`。此前 5 个 TileLang staged-install identity 失败来自恢复安装损坏；现有完整本地 clean 安装已切到 `-recovered` 路径，未下载、未修改 pinned frontend，5 个节点已纳入本阶段验收。最终完整快速套件为 **5203 passed、13 skipped、0 failed**，恢复记录见 P2-M `frontend-recovery-note.json`。
