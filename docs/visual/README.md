[English](README.en.md) | [简体中文](README.md)

# ShapeForge 文档可视化

这是一个离线文档阅读器，参考 `tx82_planner/docs/doc_visual` 的分类首页、阅读页和 Mermaid 展示，但数据由本仓库当前 Markdown 生成。

直接用浏览器打开 `index.html` 即可。也可以用系统静态服务器：

```bash
uv run python -m http.server --directory docs/visual 8000
```

然后打开 `http://127.0.0.1:8000/`。不需要安装 npm 依赖，不请求 CDN，不调用模型或 GPU。

## 页面

- `index.html`：分类、全文搜索、按角色的阅读路径，以及独立 3D 页面的入口；
- `system.html`：独立的 3D 系统运行图，包含九条系统学习路径、59 幕白话导览和 16 种机制动画；
- `reader.html?doc=<仓库相对路径>`：目录、正文、文档内查找、源文件链接、Mermaid；正文不设最大宽度，随视口伸缩，字号可在 12–24px 间调整；左右侧栏可以独立隐藏/展开，选择会保存在本机；
- `assets/`：本项目的页面样式和交互；
- `data/`：由构建器生成的文档数据与指纹；
- `vendor/`：本地前端库，不联网加载。

## 连续阅读路径

首页入口会进入一条阅读路径，阅读器也可以切换当前文档所属的路径，而不是只打开一篇孤立文档。阅读器侧栏显示路径中的全部步骤和当前位置，底部提供上一篇/下一篇；可以选择自由阅读，不被路径限制。当前按顺序提供八条路径：Agent 新手（`agent`，5 篇）、Kernel 生成（`kernel`，5 篇）、任务作者（`author`，4 篇）、独立复核者（`reviewer`，4 篇）、Prompt/LLM 工作流（`prompt`，5 篇）、故障定位（`debug`，4 篇）、离线学习与扩展（`extend`，4 篇）、backend/target/Track 接入（`integrate`，4 篇）。它们与 [agent-skills 的目标目录](../agent-skills.md) 一一对应；根 README 的六个工作目标分别进入 `author`、`kernel`、`reviewer`、`integrate`、`extend` 和 `debug`。

正文目录会随滚动高亮当前章节，顶部进度条显示页面阅读进度，滚动较远后可用“返回顶部”。路径只由 `assets/common.js` 中的 `readingFlows` 驱动，新增路径时其每个文档 ID 都必须存在于生成的索引中。

## 修改文档后重建

```bash
uv run python scripts/build_doc_visual.py
uv run python scripts/build_doc_visual.py --check
```

构建器扫描：项目入口 Markdown、`docs/**/*.md`（排除本目录）、backend wiki、以及测试/后端/目标的说明文档；随后递归补齐这些文档实际链接到的仓库内 Markdown（相对路径、URL 编码、HTML `href` 和 Mermaid `click`）。只有被显式链接时，本维护页才会进入索引。仓库外路径、外部 URL 和非 Markdown 资源不会加入。

`data/docs.js` 和 `data/manifest.json` 都是生成物，不要手改。`--check` 只比较内容是否一致，不写文件；`tests/shared/test_doc_visual.py` 用它防止漏重建。

## 3D 系统运行图

独立的 `system.html` 页面用本地 Three.js/WebGL 展示立体节点、曲线和流动数据包，首页只保留入口，不加载 Three.js。首页与 3D 页面都采用流式宽度，只保留响应式边距，没有 1440px 上限。节点不是同构立方体：OpSpec/报告是带字段的纸张，候选是芯片，Harness 是扫描门，Varlen 是彩色序列块与 poison padding，证据是摘要封印，计时是时钟，委员会是角色与账本，NPU 是标有 SIM 的离线沙箱：

- **生产主链**：OpSpec → 候选 → Harness 评测 → 证据 → fresh 确认 → 发布谓词；
- **五关评测**：编译、ABI、安全、数值、交错计时与 EvalReport；
- **Varlen 动态形状**：cu_seqlens、resolved shape、Host Program、L2 capacity 与有效输出；
- **证据身份**：candidate、canonical bundle、ExecutionGeometry、artifact set、评测环境与发布身份；
- **搜索与恢复**：两个委员会、hmz 接力、ledger、预算、search best 与 fresh 确认；
- **Prompt 装配**：OpSpec/ABI、冻结读物、历史反馈与 overlay 汇成 SessionBrief，渲染 TASK.md，再由 Agent 和外层评测形成下一场输入；
- **远程信任边界**：不可信写核区、控制机 outbox、受信 worker、签名结果与重放复核；
- **Shape 分派**：ShapePlanner、多个 variant、exact one-of-N dispatch、独立 fallback 与两类加速比；
- **NPU 模拟边界**：离线张量、协议 fixture、ArtifactBundle、模拟报告与 NPU-P0 blocked。

`assets/system3d.js` 中的 `STORYBOOK` 为每一步提供生活化比喻和机制类型；`assets/system3d-webgl.js` 据此生成封存、扫描、装订、分派、装箱、计时、签名、重放等当前幕动画。它们只解释既有协议，不是第二份系统规范。新增或删减步骤时，必须同步补足对应叙述与机制元数据，场景校验会拒绝缺项。

默认导览镜头平滑跟随当前幕，上一幕/下一幕、步骤卡片和进度条都可直接定位；拖动画面或按方向键会切换到自由视角，点击“导览镜头”恢复跟拍。滚轮或 `+`/`-` 缩放，空格暂停/继续，点击节点进入对应权威文档。每一步都有同步技术说明和白话比喻，不依赖动画才能理解。`prefers-reduced-motion` 默认关闭自动播放，WebGL 不可用时回退到本地 Canvas 投影，文字步骤始终存在。

## 离线和链接

- 阅读器用 `marked` 渲染 Markdown，用 `DOMPurify` 清理 HTML，用 `Mermaid` 渲染图；
- 文档正文内嵌在 `data/docs.js`，不使用 `fetch()`，因此支持 `file://`；
- 指向其它 Markdown 的链接会重写为 `reader.html?doc=...`；
- 指向 PDF、图片、JSON、源码的链接按源文档所在目录解析；
- 外部 HTTP 链接仍指向原地址，点击时需要网络，但页面本身不依赖它们。

## 第三方库

- `vendor/marked.umd.js`：marked，MIT；
- `vendor/purify.min.js`：DOMPurify，Apache-2.0 / MPL-2.0；
- `vendor/mermaid.min.js`：Mermaid，MIT；
- `vendor/three.min.js`：Three.js r160，MIT；3D 场景不需要 WebGL 之外的额外模块。

对应许可证在 `vendor/LICENSE-*.txt`。升级时替换同名库文件和许可证，再运行页面测试。仓库没有 npm build step。
