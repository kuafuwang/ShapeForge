"""The offline documentation reader stays current and self-contained. No browser or network required."""

from __future__ import annotations

import ast
import json
import re
import shutil
import subprocess
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[2]
VISUAL = ROOT / "docs" / "visual"


def payload() -> dict:
    raw = (VISUAL / "data" / "docs.js").read_text(encoding="utf-8")
    assert raw.startswith("window.SF_DOC_VISUAL = ") and raw.endswith(";\n")
    return json.loads(raw[len("window.SF_DOC_VISUAL = ") : -2])


def test_generated_index_is_current():
    """文档变化后必须重建 data/，否则首页会展示旧内容。"""
    result = subprocess.run(
        [sys.executable, "scripts/build_doc_visual.py", "--check"],
        cwd=ROOT,
        check=False,
        capture_output=True,
        text=True,
    )
    assert result.returncode == 0, result.stdout + result.stderr


def test_manifest_covers_the_tutorials_and_mermaid():
    data = payload()
    manifest = data["manifest"]
    paths = {doc["path"] for doc in data["docs"]}
    assert manifest["schema"] == "shapeforge.doc-visual.1"
    assert manifest["document_count"] == len(data["docs"])
    assert len(manifest["source_digest"]) == 64
    assert manifest["mermaid_count"] >= 140
    for relative in (
        "docs/教程/Agent-新手第一课.md",
        "docs/教程/Kernel-生成新手第一课.md",
        "docs/教程/OpSpec-任务作者专业指南.md",
        "docs/教程/离线系统演练.md",
        "docs/教程/源码导读：追踪一个候选.md",
        "docs/教程/源码修改的身份影响.md",
        "docs/教程/Observe-只读面板扩展实战.md",
        "docs/架构/搜索.md",
        "docs/架构/评测.md",
        "README.zh-CN.md",
    ):
        assert relative in paths
    tutorial = next(doc for doc in data["docs"] if doc["path"] == "docs/教程/Agent-新手第一课.md")
    assert tutorial["mermaid"] == 1
    assert any(heading["title"] == "最小改动怎么落地" for heading in tutorial["headings"])


def test_learning_guides_are_linked_and_lab_nodes_exist():
    guide_names = (
        "离线系统演练",
        "源码导读：追踪一个候选",
        "源码修改的身份影响",
        "Observe-只读面板扩展实战",
    )
    for language in ("md", "en.md"):
        navigation = (ROOT / "docs" / f"agent-skills.{language}").read_text(encoding="utf-8")
        for name in guide_names:
            assert f"教程/{name}.{language}" in navigation
    lab = (ROOT / "docs" / "教程" / "离线系统演练.md").read_text(encoding="utf-8")
    module = ast.parse((ROOT / "tests" / "shared" / "test_orchestrator.py").read_text(encoding="utf-8"))
    test_functions = {
        node.name for node in ast.walk(module)
        if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef))
    }
    referenced = set(re.findall(r"tests/shared/test_orchestrator.py::([A-Za-z_][A-Za-z0-9_]*)", lab))
    assert len(referenced) >= 6
    assert referenced <= test_functions, f"stale offline-lab test nodes: {sorted(referenced - test_functions)}"
    assert 'Path(os.environ["LAB_DIR"]) / "budget"' in lab
    observe = (ROOT / "docs" / "教程" / "Observe-只读面板扩展实战.md").read_text(encoding="utf-8")
    assert "raw?key=execution" in observe
    assert "INDEX_SCHEMA_VERSION" in observe


def test_kda_source_reading_is_a_dedicated_topic():
    """KDA 源码阅读只进入独立专题，不与 ShapeForge 项目入口混排。"""
    data = payload()
    topic = [doc for doc in data["docs"] if doc["category"] == "kda"]
    assert len(topic) == 8
    assert all(doc["path"].startswith("docs/源码阅读/KDA/") for doc in topic)
    assert "docs/源码阅读/KDA/README.md" in {doc["path"] for doc in topic}
    assert data["manifest"]["categories"]["kda"] == 8
    assert "['kda', 'KDA 专题']" in (VISUAL / "assets" / "common.js").read_text(encoding="utf-8")


def test_harness_paper_readings_are_a_dedicated_topic():
    """67 篇论文及导读进入 Harness 专题，不与工程计划混排。"""
    data = payload()
    topic = [doc for doc in data["docs"] if doc["category"] == "harness-papers"]
    assert len(topic) == 68
    assert all(doc["path"].startswith("docs/源码阅读/Harness/") for doc in topic)
    assert sum(doc["path"] == "docs/源码阅读/Harness/README.md" for doc in topic) == 1
    assert data["manifest"]["categories"]["harness-papers"] == 68
    assert "['harness-papers', 'Harness 专题']" in (VISUAL / "assets" / "common.js").read_text(encoding="utf-8")


def test_builder_closes_over_linked_markdown(tmp_path):
    from scripts.build_doc_visual import iter_markdown

    root = tmp_path
    (root / "README.md").write_text("[guide](docs/guide.md)", encoding="utf-8")
    (root / "docs").mkdir()
    (root / "docs" / "guide.md").write_text(
        "[skill](../skills/demo.md)\n[encoded](..%2F%E6%9E%B6%E6%9E%84%2F%E8%AF%84%E6%B5%8B.md)\n"
        "[outside](../../outside.md)\n[web](https://example.com/readme.md)",
        encoding="utf-8",
    )
    (root / "docs" / "架构").mkdir()
    (root / "docs" / "架构" / "评测.md").write_text("# Evaluation", encoding="utf-8")
    (root / "skills").mkdir()
    (root / "skills" / "demo.md").write_text(
        '<a href="../docs/visual/README.md">visual</a>\n'
        '```mermaid\nflowchart LR\nA[Go]\nclick A "../docs/架构/评测.md"\n```',
        encoding="utf-8",
    )
    (root / "docs" / "visual").mkdir()
    (root / "docs" / "visual" / "README.md").write_text("# Visual maintenance", encoding="utf-8")
    (tmp_path.parent / "outside.md").write_text("must not be indexed", encoding="utf-8")
    paths = {path.relative_to(root).as_posix() for path in iter_markdown(root)}
    assert {
        "README.md", "docs/guide.md", "docs/架构/评测.md", "skills/demo.md", "docs/visual/README.md",
    } <= paths
    assert "outside.md" not in paths


def test_cake2_source_reading_is_a_dedicated_topic():
    """昇腾 CAKE2 源码导读进入独立专题，不与其它文档混排。"""
    data = payload()
    topic = [doc for doc in data["docs"] if doc["category"] == "cake2"]
    assert {doc["path"] for doc in topic} == {
        "docs/源码阅读/CAKE2/README.md",
        "docs/源码阅读/CAKE2/01-总体架构与安装分发.md",
        "docs/源码阅读/CAKE2/02-算子生成主流程.md",
        "docs/源码阅读/CAKE2/03-评测验证与证据.md",
        "docs/源码阅读/CAKE2/04-Evo演化与Advisor.md",
        "docs/源码阅读/CAKE2/05-技能知识与调试体系.md",
        "docs/源码阅读/CAKE2/06-实例追踪与工程边界.md",
    }
    assert all(doc["path"].startswith("docs/源码阅读/CAKE2/") for doc in topic)
    assert sum(doc["path"] == "docs/源码阅读/CAKE2/README.md" for doc in topic) == 1
    assert data["manifest"]["categories"]["cake2"] == 7
    assert "['cake2', '昇腾 CAKE2 专题']" in (VISUAL / "assets" / "common.js").read_text(encoding="utf-8")


def test_sol_source_reading_is_a_dedicated_topic():
    """SOLAR、SOL-ExecBench 与 KDA 的源码阅读进入独立专题。"""
    data = payload()
    topic = [doc for doc in data["docs"] if doc["category"] == "sol"]
    assert {doc["path"] for doc in topic} == {
        "docs/源码阅读/SOL/README.md",
        "docs/源码阅读/SOL/SOL-ExecBench-KDA-SOLAR组合机制.md",
        "docs/源码阅读/SOL/01-SOL-ExecBench评测与计时.md",
        "docs/源码阅读/SOL/02-SOLAR解析下界与当前主流程.md",
        "docs/源码阅读/SOL/03-历史组合分支与SOL-Score.md",
        "docs/源码阅读/SOL/04-KDA优化合同与证据接口.md",
    }
    assert data["manifest"]["categories"]["sol"] == 6
    assert "['sol', 'SOL 源码专题']" in (VISUAL / "assets" / "common.js").read_text(encoding="utf-8")


def test_offline_assets_and_licenses_exist():
    for relative in (
        "index.html",
        "reader.html",
        "system.html",
        "assets/app.css",
        "assets/common.js",
        "assets/index.js",
        "assets/reader.js",
        "assets/system3d.js",
        "assets/system3d-webgl.js",
        "vendor/three.min.js",
        "vendor/LICENSE-three.txt",
        "vendor/marked.umd.js",
        "vendor/purify.min.js",
        "vendor/mermaid.min.js",
        "vendor/LICENSE-marked.txt",
        "vendor/LICENSE-dompurify.txt",
        "vendor/LICENSE-mermaid.txt",
        "README.md",
    ):
        path = VISUAL / relative
        assert path.is_file() and path.stat().st_size > 0, relative
    for html in (VISUAL / "index.html", VISUAL / "reader.html", VISUAL / "system.html"):
        text = html.read_text(encoding="utf-8")
        assert 'src="http' not in text
        assert 'href="http' not in text


def test_the_reader_does_not_fetch_document_content():
    for name in ("common.js", "index.js", "reader.js", "system3d.js", "system3d-webgl.js"):
        text = (VISUAL / "assets" / name).read_text(encoding="utf-8")
        assert "fetch(" not in text
        assert "XMLHttpRequest" not in text
    assert "window.SF_DOC_VISUAL" in (VISUAL / "data" / "docs.js").read_text(encoding="utf-8")[:40]


@pytest.mark.skipif(shutil.which("node") is None, reason="node is not installed")
def test_markdown_link_resolution_supports_encoded_paths_and_reader_navigation():
    script = r"""
const fs = require('fs');
const vm = require('vm');
const context = { window: { SF_DOC_VISUAL: { docs: [{ id: 'docs/架构/评测.md' }] } } };
vm.createContext(context);
vm.runInContext(fs.readFileSync('docs/visual/assets/common.js', 'utf8'), context);
const api = context.window.SFVisual;
const resolved = api.resolveDocPath('docs/paper/example.md', '../%E6%9E%B6%E6%9E%84%2F%E8%AF%84%E6%B5%8B.md');
if (resolved !== 'docs/架构/评测.md') throw new Error(`bad encoded resolution: ${resolved}`);
const href = api.docHref(resolved, 'timing');
if (href !== 'reader.html?doc=docs%2F%E6%9E%B6%E6%9E%84%2F%E8%AF%84%E6%B5%8B.md#timing') throw new Error(`bad reader href: ${href}`);
console.log(href);
"""
    result = subprocess.run(["node", "-e", script], cwd=ROOT, check=False, capture_output=True, text=True)
    assert result.returncode == 0, result.stdout + result.stderr
    reader = (VISUAL / "assets" / "reader.js").read_text(encoding="utf-8")
    assert "docs.some((item) => item.id === resolved) ? docHref" in reader
    assert "content.addEventListener('click'" in reader
    assert "resolveLinks();\n    }\n    if (location.hash)" in reader


def test_system_3d_is_accessible_offline_and_has_nine_scenes():
    html = (VISUAL / "system.html").read_text(encoding="utf-8")
    css = (VISUAL / "assets" / "app.css").read_text(encoding="utf-8")
    assert 'src="vendor/three.min.js"' in html
    assert 'src="assets/system3d.js"' in html and 'src="assets/system3d-webgl.js"' in html
    assert 'id="system-3d-canvas"' in html and 'tabindex="0"' in html
    assert 'id="scene-progress"' in html and 'id="scene-steps"' in html
    for scene in ("pipeline", "evaluation", "varlen", "identity", "search", "prompt", "trust", "portfolio", "npu"):
        assert f'data-scene="{scene}"' in html
    assert "prefers-reduced-motion" in css
    assert "3D 系统运行图" in html
    for name in ("system3d.js", "system3d-webgl.js"):
        assert "window.location.hash.slice(1)" in (VISUAL / "assets" / name).read_text(encoding="utf-8")


def test_system_3d_uses_domain_objects_instead_of_generic_cubes():
    script = (VISUAL / "assets" / "system3d-webgl.js").read_text(encoding="utf-8")
    assert "function semanticKind" in script and "function semanticModel" in script
    for factory in (
        "documentModel", "chipModel", "gateModel", "sealModel", "clockModel",
        "shieldModel", "tensorModel", "timelineModel", "personModel", "bookModel",
        "routerModel", "fallbackModel", "offlineModel", "blockedModel",
    ):
        assert f"function {factory}" in script
    assert "built = semanticModel(item)" in script
    assert "new THREE.Mesh(roundedGeometry(...item.size)" not in script


def test_visual_navigation_opens_markdown_in_the_reader():
    maintenance = 'href="reader.html?doc=docs%2Fvisual%2FREADME.md"'
    project = 'href="reader.html?doc=README.zh-CN.md"'
    for page in ("index.html", "system.html"):
        html = (VISUAL / page).read_text(encoding="utf-8")
        assert maintenance in html
        assert project in html
    reader = (VISUAL / "reader.html").read_text(encoding="utf-8")
    assert project in reader
    assert 'href="reader.html?doc=docs%2Fagent-skills.md"' in reader
    for page in ("index.html", "system.html", "reader.html"):
        html = (VISUAL / page).read_text(encoding="utf-8")
        for href in re.findall(r'href="([^"]+)"', html):
            source_path = href.split("?", 1)[0].split("#", 1)[0]
            assert not source_path.endswith(".md"), f"{page} bypasses the reader: {href}"


@pytest.mark.skipif(shutil.which("node") is None, reason="node is not installed")
def test_system_3d_storybook_drives_plain_language_mechanisms():
    script = r"""
const fs = require('fs');
const vm = require('vm');
const context = { window: {} };
vm.createContext(context);
vm.runInContext(fs.readFileSync('docs/visual/assets/system3d.js', 'utf8'), context);
const api = context.window.SFSystem3D;
api.validateScenes();
let stageTotal = 0;
const effects = new Set();
for (const [sceneId, scene] of Object.entries(api.SCENES)) {
  if (!api.STORYBOOK[sceneId]) throw new Error(`missing story ${sceneId}`);
  stageTotal += scene.stages.length;
  scene.stages.forEach((stage, index) => {
    const analogy = scene.story.analogies[index];
    const effect = scene.story.visuals[index];
    if (!analogy || analogy.length < 18 || !/[。！？]$/.test(analogy)) throw new Error(`weak analogy ${sceneId}/${index}`);
    if (!effect || !effect.kind || !effect.label) throw new Error(`missing visual ${sceneId}/${index}`);
    effects.add(effect.kind);
  });
}
if (stageTotal !== 59) throw new Error(`unexpected stage count ${stageTotal}`);
if (effects.size !== 16) throw new Error(`expected 16 mechanism kinds, got ${effects.size}`);
console.log(`scenes=${Object.keys(api.SCENES).length},stages=${stageTotal},effects=${effects.size}`);
"""
    result = subprocess.run(["node", "-e", script], cwd=ROOT, check=False, capture_output=True, text=True)
    assert result.returncode == 0, result.stdout + result.stderr
    assert "scenes=9,stages=59,effects=16" in result.stdout
    html = (VISUAL / "system.html").read_text(encoding="utf-8")
    for element in ("scene-prev", "scene-next", "scene-camera", "scene-chapter-title", "scene-analogy"):
        assert f'id="{element}"' in html
    renderer = (VISUAL / "assets" / "system3d-webgl.js").read_text(encoding="utf-8")
    assert "function buildStageEffect()" in renderer
    for kind in (
        "lock", "assemble", "scan", "seal", "split", "sign", "boundary", "replay",
        "route", "compare", "measure", "pack", "timeline", "budget", "simulate", "blocked",
    ):
        assert f"meta.kind === '{kind}'" in renderer
    assert "stageEffect.update(" in renderer
    assert "function seekStage(index)" in renderer
    assert "state.target.lerp(state.targetGoal" in renderer
    assert "spinner: built.spinner" in renderer
    assert "node.minute.rotation.z" in renderer
    fallback = (VISUAL / "assets" / "system3d.js").read_text(encoding="utf-8")
    assert "cameraMode.hidden = true" in fallback


def test_home_links_to_the_dedicated_3d_page_without_loading_webgl():
    html = (VISUAL / "index.html").read_text(encoding="utf-8")
    assert 'href="system.html"' in html
    assert 'id="system-3d-canvas"' not in html
    assert 'src="vendor/three.min.js"' not in html
    assert 'src="assets/system3d.js"' not in html
    assert 'src="assets/system3d-webgl.js"' not in html


@pytest.mark.skipif(shutil.which("node") is None, reason="node is not installed")
def test_system_3d_scene_graph_and_projection():
    script = r"""
const fs = require('fs');
const vm = require('vm');
const context = { window: {} };
vm.createContext(context);
vm.runInContext(fs.readFileSync('docs/visual/assets/system3d.js', 'utf8'), context);
const api = context.window.SFSystem3D;
api.validateScenes();
const expected = ['pipeline', 'evaluation', 'varlen', 'identity', 'search', 'prompt', 'trust', 'portfolio', 'npu'];
for (const id of expected) {
  const scene = api.SCENES[id];
  if (!scene || scene.nodes.length < 5 || scene.stages.length < 5) throw new Error(`incomplete ${id}`);
  const seen = new Set([scene.nodes[0].id]);
  for (const link of scene.links) { seen.add(link.from); seen.add(link.to); }
  if (seen.size !== scene.nodes.length) throw new Error(`disconnected ${id}`);
  for (const node of scene.nodes) {
    const point = api.project(node.pos, scene.camera, { width: 1000, height: 460, unit: 800 });
    if (![point.x, point.y, point.depth, point.scale].every(Number.isFinite)) throw new Error(`bad projection ${id}/${node.id}`);
  }
}
console.log(expected.map((id) => `${id}:${api.SCENES[id].nodes.length}`).join(','));
"""
    result = subprocess.run(["node", "-e", script], cwd=ROOT, check=False, capture_output=True, text=True)
    assert result.returncode == 0, result.stdout + result.stderr
    assert "pipeline:6,evaluation:7,varlen:7,identity:7,search:8,prompt:9,trust:6,portfolio:7,npu:6" in result.stdout


def test_pages_use_fluid_width_with_responsive_gutters():
    css = (VISUAL / "assets" / "app.css").read_text(encoding="utf-8")
    assert ".page { width: calc(100% - 40px);" in css
    assert ".footer { width: calc(100% - 40px);" in css
    assert "min(1440px" not in css
    assert "width: 100%; height: 460px" in css
    assert "@media (max-width: 780px)" in css


def test_reader_has_guided_flow_and_reading_progress():
    html = (VISUAL / "reader.html").read_text(encoding="utf-8")
    css = (VISUAL / "assets" / "app.css").read_text(encoding="utf-8")
    assert 'id="flow-panel"' in html and 'id="reading-flow"' in html
    assert 'id="flow-steps"' in html and 'id="flow-nav"' in html
    assert 'id="flow-prev"' in html and 'id="flow-next"' in html
    assert 'id="read-progress"' in html and 'id="to-top"' in html
    assert ".flow-steps li.current" in css and "#toc a.current" in css
    assert "role=\"progressbar\"" in html
    index = (VISUAL / "index.html").read_text(encoding="utf-8")
    assert "Prompt 与 LLM 工作流" in index


@pytest.mark.skipif(shutil.which("node") is None, reason="node is not installed")
def test_reading_flows_are_indexed_and_continuous():
    script = r"""
const fs = require('fs');
const vm = require('vm');
const context = { window: {} };
vm.createContext(context);
vm.runInContext(fs.readFileSync('docs/visual/data/docs.js', 'utf8'), context);
vm.runInContext(fs.readFileSync('docs/visual/assets/common.js', 'utf8'), context);
const api = context.window.SFVisual;
const ids = new Set(api.docs.map((doc) => doc.id));
for (const flow of api.readingFlows) {
  if (flow.steps.length < 4 || flow.steps.length > 5) throw new Error(`${flow.id}: expected 4-5 steps`);
  if (new Set(flow.steps).size !== flow.steps.length) throw new Error(`${flow.id}: duplicate step`);
  for (const step of flow.steps) {
    if (!ids.has(step)) throw new Error(`${flow.id}: missing ${step}`);
  }
}
if (api.flowFor('docs/架构/数据层.md', 'prompt').id !== 'prompt') throw new Error('prompt flow lookup failed');
console.log(api.readingFlows.map((flow) => `${flow.id}:${flow.steps.length}`).join(','));
"""
    result = subprocess.run(["node", "-e", script], cwd=ROOT, check=False, capture_output=True, text=True)
    assert result.returncode == 0, result.stdout + result.stderr
    assert result.stdout.strip() == "agent:5,kernel:5,author:4,reviewer:4,prompt:5,debug:4,extend:4,integrate:4"


def test_reader_sidebars_have_independent_accessible_toggles():
    html = (VISUAL / "reader.html").read_text(encoding="utf-8")
    css = (VISUAL / "assets" / "app.css").read_text(encoding="utf-8")
    js = (VISUAL / "assets" / "reader.js").read_text(encoding="utf-8")
    assert 'id="toggle-left"' in html and 'aria-controls="toc-panel"' in html
    assert 'id="toggle-right"' in html and 'aria-controls="side-panel"' in html
    assert ".reader-layout.hide-left" in css
    assert ".reader-layout.hide-right" in css
    assert ".markdown-body { grid-column: 2; }" in css
    assert ".reader-page { width: auto;" in css
    assert "min(1600px" not in css
    assert "sf-doc-reader-sidebars" in js
    assert "sidebarState[side] = !sidebarState[side]" in js
    assert "sf-doc-reader-font-size" in js
    assert "Math.max(12" in js and "Math.min(24" in js
    assert 'id="decrease-font"' in html and 'id="increase-font"' in html
    assert 'id="reset-font"' in html
    assert "--reader-font-size" in css


@pytest.mark.skipif(shutil.which("node") is None, reason="node is not installed")
def test_javascript_parses():
    for name in ("common.js", "index.js", "reader.js", "system3d.js", "system3d-webgl.js"):
        subprocess.run(["node", "--check", str(VISUAL / "assets" / name)], check=True)
