/* Shared data and path helpers. No HTTP requests: file:// must work offline. */
(() => {
  'use strict';
  const payload = window.SF_DOC_VISUAL || { manifest: {}, docs: [] };
  const categories = [
    ['overview', '项目入口'],
    ['kda', 'KDA 专题'],
    ['harness-papers', 'Harness 专题'],
    ['cake2', '昇腾 CAKE2 专题'],
    ['sol', 'SOL 源码专题'],
    ['tutorials', '新手与专业教程'],
    ['architecture', '架构与协议'],
    ['harness', '可信 harness'],
    ['research', '论文与研究'],
    ['operations', '运维与安全'],
    ['archive', '归档计划'],
  ];
  const labels = Object.fromEntries(categories);
  const readingFlows = [
    {
      id: 'agent', title: 'Agent 新手：从任务书到搜索与证据',
      steps: ['docs/教程/Agent-新手第一课.md', 'docs/写核代理读什么.md', 'docs/架构/搜索.md', 'docs/架构/评测.md', 'docs/架构/数据层.md'],
    },
    {
      id: 'kernel', title: 'Kernel 生成：从第一颗内核到交付 Track',
      steps: ['docs/教程/Kernel-生成新手第一课.md', 'docs/教程/Kernel-测量与证据入门.md', 'docs/架构/v2协议参考.md', 'docs/架构/多DSL-Track实施计划.md', 'docs/架构/评测.md'],
    },
    {
      id: 'author', title: '任务作者：OpSpec、任务合同与评测',
      steps: ['docs/教程/OpSpec-任务作者专业指南.md', 'docs/架构/v2协议参考.md', 'docs/架构/题目.md', 'docs/架构/评测.md'],
    },
    {
      id: 'reviewer', title: '独立复核：身份、搜索、执行与发布',
      steps: ['docs/教程/内核证据复核专业指南.md', 'docs/架构/构建与评测身份.md', 'docs/架构/搜索.md', 'docs/架构/执行运行时与设备扩展.md'],
    },
    {
      id: 'prompt', title: 'Prompt 装配：从任务书到反馈接力',
      steps: ['docs/写核代理读什么.md', 'docs/架构/搜索.md', 'docs/架构/数据层.md', 'docs/代理反馈.md', 'docs/架构/scratch-prompt-epoch.md'],
    },
    {
      id: 'debug', title: '故障定位：从错误码到源码与身份影响',
      steps: ['docs/失败码.md', 'tests/README.md', 'docs/教程/源码导读：追踪一个候选.md', 'docs/教程/源码修改的身份影响.md'],
    },
    {
      id: 'extend', title: '离线学习与扩展：从脚本运行到只读面板',
      steps: ['docs/教程/离线系统演练.md', 'docs/教程/源码导读：追踪一个候选.md', 'docs/教程/源码修改的身份影响.md', 'docs/教程/Observe-只读面板扩展实战.md'],
    },
    {
      id: 'integrate', title: '接入扩展：backend、target、Track 与身份',
      steps: ['docs/教程/后端与目标接入专业指南.md', 'docs/架构/执行运行时与设备扩展.md', 'docs/架构/多DSL-Track实施计划.md', 'docs/架构/构建与评测身份.md'],
    },
  ];

  function flowFor(docId, flowId = '') {
    if (flowId) return readingFlows.find((flow) => flow.id === flowId) || null;
    return readingFlows.find((flow) => flow.steps.includes(docId)) || null;
  }

  function normalize(path) {
    const parts = [];
    for (const part of String(path).split('/')) {
      if (!part || part === '.') continue;
      if (part === '..') parts.pop();
      else parts.push(part);
    }
    return parts.join('/');
  }

  function dirname(path) {
    const at = path.lastIndexOf('/');
    return at < 0 ? '' : path.slice(0, at);
  }

  function resolveDocPath(docPath, target) {
    let clean = target.replace(/^<|>$/g, '').split('?')[0];
    try { clean = decodeURIComponent(clean); } catch (_error) { /* keep the literal percent spelling */ }
    if (clean.startsWith('/')) return normalize(clean.slice(1));
    return normalize(`${dirname(docPath)}/${clean}`);
  }

  function relativePath(fromDir, toPath) {
    const from = fromDir ? fromDir.split('/') : [];
    const to = toPath.split('/');
    let common = 0;
    while (common < from.length && common < to.length && from[common] === to[common]) common += 1;
    return [...from.slice(common).map(() => '..'), ...to.slice(common)].join('/') || '.';
  }

  function sourceHref(docPath, target) {
    const resolved = resolveDocPath(docPath, target);
    return relativePath('docs/visual', resolved);
  }

  function docHref(docPath, anchor = '') {
    return `reader.html?doc=${encodeURIComponent(docPath)}${anchor ? `#${anchor}` : ''}`;
  }

  function escapeHTML(value) {
    return String(value).replace(/[&<>"']/g, (ch) => ({ '&': '&amp;', '<': '&lt;', '>': '&gt;', '"': '&quot;', "'": '&#39;' }[ch]));
  }

  function formatBytes(bytes) {
    if (bytes < 1024) return `${bytes} B`;
    if (bytes < 1024 * 1024) return `${(bytes / 1024).toFixed(1)} KiB`;
    return `${(bytes / 1024 / 1024).toFixed(2)} MiB`;
  }

  window.SFVisual = { payload, docs: payload.docs, manifest: payload.manifest, categories, labels, readingFlows, flowFor, normalize, dirname, resolveDocPath, relativePath, sourceHref, docHref, escapeHTML, formatBytes };
})();
