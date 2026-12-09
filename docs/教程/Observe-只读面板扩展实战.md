[English](Observe-只读面板扩展实战.en.md) | [简体中文](Observe-只读面板扩展实战.md)

# 扩展实战：给 Observe 增加一个只读执行位置面板

这篇带你完成一次小而完整的系统扩展：把已有 `execution.json` 接入看板的 raw 调试面板，显示一次 run 实际采用本地还是远程评测。它覆盖查询函数、缓存戳、HTTP、页面链接、缺失输入和测试。

这是学习项目边界的好练习，因为它**不需要新增索引表、模型调用、GPU 或发布语义**。全程只做只读改动；`evaluation=local` 也不等于 `publication_allowed=true`。

先读 [可观测](../架构/可观测.md) 和 [数据层](../架构/数据层.md) 中“原始事实与派生索引”。想先准备一份临时 run，可按 [离线系统演练](离线系统演练.md) 生成，或使用自己的已有运行目录。

## 1. 先定义这次扩展，不扩大任务

现有 `observe/query.py::RAW_KEYS` 允许三种原始文件：

```python
RAW_KEYS = {"state": "state.json", "result": "result.json", "confirm": "confirm_report.json"}
```

`raw_panel()` 已经按 allowlist 选择文件、计算面板戳并调用 `detail._load()`；`observe/app.py::api_v2_run_raw` 已经提供：

```text
GET /api/v2/runs/{run_id}/raw?key=state|result|confirm
```

本次目标是：

```text
GET /api/v2/runs/{run_id}/raw?key=execution
→ 返回 execution.json 的内容、路径和 stamp
→ 同一 stamp 可短路
→ 非法 key 或不存在 run 返回 404
→ 旧 run 缺文件时不猜执行位置
```

明确不做：

- 不增加 `/api/v2/runs/{id}/execute` 之类第二套接口；
- 不把 `execution.json` 的字段复制进 SQLite 或 summary；
- 不把远程配置写成当前观测值，也不从缺文件猜 local；
- 不增加停止、续跑、改预算或模型调用按钮；
- 不把 raw JSON 展示当成发布审核。

## 2. 先找到数据的真实来源

`taic/orchestrator.py` 在启动与恢复边界写 `execution.json`。本地形式包含：

```json
{
  "schema_version": 1,
  "evaluation": "local",
  "transport": "",
  "publishable_site_ids": ["local"],
  "publishable_epochs": null,
  "observed": {}
}
```

具体字段随运行方式而变，远程还会有实际观测到的 evaluator 身份与 workspace 信息。本地 `transport` 可以是空串；`publishable_site_ids` 只是允许发布的集合，不是本次实际执行位置的别名。首次结果后的 `observed` 还会记录实际 evaluator 身份。以当前代码和具体 run 为准，不要凭这份简化例子构造“任意 run 都长这样”的 schema。

它的职责见 [执行运行时与设备扩展](../架构/执行运行时与设备扩展.md)：

- 记录实际执行位置与传输；
- 固定允许发布的 site/epoch；
- 保存第一次观测到的 evaluator 身份，供后续对账；
- 它不是用户配置文件的替代品，也不是发布许可；即使 `observed.publication_allowed=true`，那也只是 evaluator 声明的能力，不是这个 run 已通过发布谓词。

离线演练生成的 `$LAB_DIR/run/execution.json` 就是很好的正例。不要拿别人的真实凭据、地址或 transcript 做截图教材。

## 3. 第一步：只扩大 raw 文件允许列表

在 `observe/query.py` 做一行变化：

```diff
-RAW_KEYS = {"state": "state.json", "result": "result.json", "confirm": "confirm_report.json"}
+RAW_KEYS = {
+    "state": "state.json",
+    "result": "result.json",
+    "confirm": "confirm_report.json",
+    "execution": "execution.json",
+}
```

同步更新 `raw_panel()` 与 `api_v2_run_raw()` 的 docstring，把 key 列表写为 `state|result|confirm|execution`。

**为什么这不需要 bump `INDEX_SCHEMA_VERSION`？** 没有新增 SQLite 列、表或摄取结构。只是用同一个 reader 读一个原本就存在的 run 文件。索引仍可删除重建，原始事实未被复制成第二份。

## 4. 第二步：理解缓存戳为什么不用另写

`raw_panel()` 已按 key 计算：

```python
current = _panel_stamp(f"raw:{key}", [_file_stamp(path)])
```

加入 `execution` 后，kind 自动成为 `raw:execution`。它只依赖 `execution.json` 的 `(mtime_ns,size)`，不会错误地与 `state` 共用缓存。

```text
第一次读取         → same=False，返回 doc 与新 stamp
带同一个 stamp    → same=True，不重复返回原文
文件被替换/增长   → stamp 改变，重新读取
```

这里不需要扫描全部 run，也不需要“每秒刷新”的定时器。`_file_stamp()` 只做 stat；`detail._load()` 才在确实要返回内容时读取文件。

**缺文件与不可读文件不是另一种身份。** `_file_stamp()` 对缺失或符号链接返回 `0:0`；`detail._load()` 对缺失、拒绝、坏 JSON 或非对象返回 `None`。所以老 run 没有 `execution.json` 时，响应可以是 `doc=None`，不能自行补成 `evaluation=local`。

非法 key 或找不到 run 则由 `raw_panel()` 返回 `None`，HTTP 层转成 404。这个 raw 路由没有整数 `limit` 参数，不要照搬其它面板的“非法 limit 返回 400”测试。

## 5. 第三步：先写行为测试，再接 UI

在 `tests/shared/test_observe_read_paths.py` 新增聚焦用例。可以复用该文件的 `_use_temp_runs()` 与 `_rich_run()` 辅助器；`execution.json` 由测试自己写入临时目录。

```python
def test_execution_raw_is_scoped_stamped_and_never_invented(tmp_path, monkeypatch):
    runs = _use_temp_runs(tmp_path, monkeypatch)
    directory = _rich_run(runs)
    path = directory / "execution.json"
    path.write_text(json.dumps({
        "schema_version": 1, "evaluation": "local", "transport": "",
        "publishable_site_ids": ["local"], "publishable_epochs": None, "observed": {},
    }), encoding="utf-8")

    first = query.raw_panel("sem_attention_odd_scale/rich", "execution")
    assert first is not None and first["same"] is False
    assert first["doc"]["evaluation"] == "local"
    assert first["path"].endswith("execution.json")

    same = query.raw_panel("sem_attention_odd_scale/rich", "execution", stamp=first["stamp"])
    assert same["same"] is True and "doc" not in same

    # 只改临时 fixture，证明源变化会失效；不要改真实 run 来制造测试。
    document = json.loads(path.read_text())
    document["observed"] = {"epoch": "test-only"}
    path.write_text(json.dumps(document), encoding="utf-8")
    moved = query.raw_panel("sem_attention_odd_scale/rich", "execution", stamp=first["stamp"])
    assert moved["same"] is False and moved["doc"]["observed"]["epoch"] == "test-only"

    assert query.raw_panel("sem_attention_odd_scale/rich", "not-a-key") is None
```

另加老 run 缺文件的负例，明确 `doc is None`，而不是默认 local：

```python
    path.unlink()
    missing = query.raw_panel("sem_attention_odd_scale/rich", "execution")
    assert missing is not None and missing["doc"] is None
```

HTTP 层在现有 `TestClient(app)` 测试中加入：

```python
raw = client.get("/api/v2/runs/sem_attention_odd_scale/rich/raw?key=execution")
assert raw.status_code == 200
assert raw.json()["doc"]["evaluation"] == "local"
assert client.get("/api/v2/runs/sem_attention_odd_scale/rich/raw?key=nope").status_code == 404
```

若要测 `same=true` 的 HTTP 短路，再带第一次响应的 `stamp` 发第二个请求。测试重点是行为，不是把当前时间、临时路径或数据库 hash 写死。

## 6. 第四步：给页面一个明确的只读入口

现有 `observe/static/index.html::detailSections()` 按稳定 key 组装详情块。可以在委员会交接后增加一个调试块，复用 `panelUrl()` 对 run id 的编码：

```javascript
const executionUrl = panelUrl(doc.id, "raw?key=execution");
sections.push({
  key: "execution",
  html: `<details class="fold" data-key="execution" data-fold="execution">` +
    `<summary><span class="fold-title">执行位置（只读）</span></summary>` +
    `<div class="panel-body"><p>本项显示 execution.json 原文，不重新判定发布。</p>` +
    `<p><a href="${esc(executionUrl)}" target="_blank" rel="noopener">打开 execution.json</a></p></div></details>`,
});
```

放在 `handoff` 块之后即可。`data-key` 与对象 `key` 都是 `execution`，这样局部 patch 和展开状态不会被当成另一块内容。链接只读原文，页面无需复制一份 `evaluation` 字段，也无需在摘要加载时额外请求它。

如果你更喜欢放在 Harness 弹窗，也可以增加独立链接；不要把执行位置误塞进“结构化提案”的语义里。

## 7. 安全与边界检查

| 检查 | 这次怎么做 | 不能省成什么 |
| --- | --- | --- |
| 文件选择 | 只给 `RAW_KEYS` 增加一个固定文件名 | 接受 query 里的任意路径或 `../` |
| 读取 | 继续走 `detail._load()` / `safe_read` | 用 `Path.read_text()` 绕过链接与边界检查 |
| 缺失与损坏 | `doc=None`，不猜、不补默认值 | 缺 `execution.json` 就显示 local |
| 缓存 | 复用 `raw:execution` 与源文件 stamp | 用 state/result 的 stamp 共享旧内容 |
| 原始内容 | 只用于本地调试，不复制 token 或密钥 | 把任意凭据/内部地址作为教程或公开报告 |
| 展示 | 标为 raw、只读、非发布判定 | 把 evaluation 字段显示成发布许可 |
| 副作用 | 没有模型、GPU、写入、续跑或删除 | 为让面板“更有用”顺便加执行按钮 |

`execution.json` 按合同不应包含原始 token。若未来要暴露其它文件，必须重新检查字段是否可能包含凭据、内部地址或用户自由文本，不能把这行 allowlist 当成普遍安全证明。

## 8. 运行验收

```bash
# 新加的行为测试与原有读取/端点测试
uv run pytest -q -n 0 tests/shared/test_observe_read_paths.py

# 静态页面语法（仓库有 Node 时）与 observe 控制面
uv run pytest -q -n 0 tests/shared/test_observe_control.py

# 本次没有改协议、索引或证据身份；再跑完整安全套件确认没有旁路回归
uv run pytest -q -m 'not gpu and not llm and not slow'
```

手动验收可以在本地启动看板，打开已有 run 的“执行位置（只读）”链接：

```text
/api/v2/runs/<url-encoded-run-id>/raw?key=execution
```

使用临时 lab 时，不必启动看板进程也能用 `query.raw_panel()` 和 `TestClient` 验证全部行为。

## 9. 什么时候需要换一套做法

| 下一个需求 | 应该怎样扩展 | 这次例子够不够 |
| --- | --- | --- |
| 再展示 `eval_progress.json` 原文 | 同样加固定 raw key、测试与链接 | 基本够，但要重新检查其时间语义 |
| 列表页显示几百个 run 的执行位置 | 评估在摄取阶段投影明确字段，做窄列与分页 | 不够；不要每个卡片都读一份 raw JSON |
| 给面板增加筛选、统计或比例 | 写专门 query，明确分母和 unknown，而非从 raw 文案猜 | 不够；需要新面板合同和固定测试 |
| 新增 SQLite 列/表 | bump `INDEX_SCHEMA_VERSION`，重建并检查旧库 | 不够；这次刻意没有数据库变更 |
| 停止或恢复一次 run | 走已有控制/动作接口与授权，不属于 raw 面板 | 不属于只读扩展，不能顺势加入 |
| 改 evaluator、身份或发布语义 | 回到生产合同、身份、证据与新纪元 | 不属于这次 UI 工作，不能用 UI 变化代替 |

## 10. 完成标准与继续阅读

```text
[ ] RAW_KEYS 只增加固定 execution.json，docstring 与页面说明同步
[ ] raw:execution 的 stamp 随文件变化，same=true 可短路
[ ] 非法 key/run 为 404，缺失或坏文件不编造 local
[ ] 查询、HTTP 与静态入口各有固定测试，没有读真实证据做修改
[ ] 没有数据库迁移、模型/GPU 调用或发布语义扩张
[ ] 安全套件通过，diff 只包含本次只读扩展
```

如果你已经能独立完成这次修改，下一步可以读 [源码修改的身份影响](源码修改的身份影响.md)，判断一个更大的改动何时会触及任务、prompt、Track 或证据边界。生产对象的全链导航见 [源码导读：追踪一个候选](源码导读：追踪一个候选.md)。
