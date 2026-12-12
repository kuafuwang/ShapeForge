(() => {
  'use strict';
  const { docs, labels, readingFlows, flowFor, docHref, sourceHref, resolveDocPath, relativePath, formatBytes } = window.SFVisual;
  const content = document.querySelector('#content');
  const errorBox = document.querySelector('#render-error');
  const docId = new URLSearchParams(location.search).get('doc');
  const doc = docs.find((item) => item.id === docId);

  function fail(message) {
    errorBox.hidden = false;
    errorBox.textContent = message;
  }

  if (!doc) {
    document.querySelector('#doc-title').textContent = '找不到这篇文档';
    content.textContent = `未知文档：${docId || '(没有给 doc 参数)'}。请回文档库重新选择。`;
    return;
  }

  document.title = `${doc.title} · ShapeForge`;
  document.querySelector('#doc-category').textContent = labels[doc.category] || doc.category;
  document.querySelector('#doc-title').textContent = doc.title;
  const path = document.querySelector('#doc-path');
  path.textContent = doc.path;
  path.title = doc.path;
  const meta = document.querySelector('#doc-meta');
  for (const text of [`${doc.lines} 行`, formatBytes(doc.bytes), `${doc.headings.length} 个标题`, doc.mermaid ? `${doc.mermaid} 张 Mermaid 图` : '无 Mermaid 图']) {
    const span = document.createElement('span');
    span.textContent = text;
    meta.append(span);
  }
  document.querySelector('#source-link').href = relativePath('docs/visual', doc.path);

  function extractMermaid(text) {
    const blocks = [];
    const output = [];
    let current = null;
    for (const line of text.split('\n')) {
      if (current === null && line.trim().startsWith('```mermaid')) {
        current = [];
        output.push(`SF-MERMAID-${blocks.length}-TOKEN`);
      } else if (current !== null && line.trim().startsWith('```')) {
        blocks.push(current.join('\n'));
        current = null;
      } else if (current !== null) {
        current.push(line);
      } else {
        output.push(line);
      }
    }
    if (current !== null) {
      output.push(...current);
    }
    return { text: output.join('\n'), blocks };
  }

  function withoutFrontmatter(text) {
    if (!text.startsWith('---\n')) return text;
    const end = text.indexOf('\n---\n', 4);
    return end < 0 ? text : text.slice(end + 5);
  }

  function renderToc() {
    const toc = document.querySelector('#toc');
    const entries = doc.headings.filter((heading) => heading.depth > 1);
    if (!entries.length) {
      toc.textContent = '本文只有一个标题。';
      return;
    }
    for (const heading of entries) {
      const link = document.createElement('a');
      link.href = `#${heading.anchor}`;
      link.className = `d${heading.depth}`;
      link.textContent = heading.title;
      toc.append(link);
    }
  }

  const flowPanel = document.querySelector('#flow-panel');
  const flowSteps = document.querySelector('#flow-steps');
  const flowNav = document.querySelector('#flow-nav');
  const flowSelect = document.querySelector('#reading-flow');
  let activeFlow = flowFor(doc.id);
  flowSelect.append(new Option('自由阅读', ''));
  for (const flow of readingFlows) {
    const option = new Option(flow.title, flow.id);
    option.disabled = !flow.steps.includes(doc.id);
    flowSelect.append(option);
  }
  flowSelect.value = activeFlow ? activeFlow.id : '';

  function setFlowLink(anchor, target, text) {
    anchor.textContent = text;
    anchor.classList.toggle('disabled', !target);
    anchor.setAttribute('aria-disabled', String(!target));
    if (target) anchor.href = docHref(target);
    else anchor.removeAttribute('href');
  }

  function renderReadingFlow() {
    const index = activeFlow ? activeFlow.steps.indexOf(doc.id) : -1;
    flowPanel.hidden = index < 0;
    flowNav.hidden = index < 0;
    if (index < 0) return;
    flowSteps.replaceChildren(...activeFlow.steps.map((step, stepIndex) => {
      const item = document.createElement('li');
      const link = document.createElement('a');
      const targetDoc = docs.find((item) => item.id === step);
      link.href = docHref(step);
      link.textContent = `${stepIndex + 1}. ${targetDoc ? targetDoc.title : step}`;
      item.classList.toggle('current', stepIndex === index);
      if (stepIndex === index) item.setAttribute('aria-current', 'page');
      item.append(link);
      return item;
    }));
    document.querySelector('#flow-position').textContent = `${index + 1} / ${activeFlow.steps.length} · ${activeFlow.title}`;
    setFlowLink(document.querySelector('#flow-prev'), activeFlow.steps[index - 1], '← 上一篇');
    setFlowLink(document.querySelector('#flow-next'), activeFlow.steps[index + 1], '下一篇 →');
  }

  flowSelect.addEventListener('change', () => {
    activeFlow = flowFor(doc.id, flowSelect.value);
    renderReadingFlow();
  });
  renderReadingFlow();

  function rewriteAnchor(anchor) {
    const raw = anchor.getAttribute('href');
    if (/^(https?:|mailto:|\/\/)/i.test(raw)) {
      anchor.target = '_blank';
      anchor.rel = 'noopener noreferrer';
      return;
    }
    if (raw.startsWith('#') || raw === '' || /^reader\.html\?doc=/i.test(raw)) return;
    const [target, anchorPart] = raw.split('#');
    if (!target) return;
    if (/\.md(?:$|\?)/i.test(target)) {
      const resolved = resolveDocPath(doc.path, target);
      // Every indexed Markdown stays inside the reader, including percent-encoded
      // paths and links emitted after Mermaid has rendered an SVG.
      anchor.href = docs.some((item) => item.id === resolved) ? docHref(resolved, anchorPart || '') : sourceHref(doc.path, target);
    } else if (!/^[a-z][a-z0-9+.-]*:/i.test(raw)) {
      anchor.href = sourceHref(doc.path, raw);
    }
  }

  function resolveLinks() {
    for (const anchor of content.querySelectorAll('a[href]')) rewriteAnchor(anchor);
    for (const image of content.querySelectorAll('img[src]')) {
      const raw = image.getAttribute('src');
      if (!/^(https?:|data:|\/\/)/i.test(raw)) image.src = sourceHref(doc.path, raw);
    }
  }

  // Mermaid creates anchors after the initial HTML pass. Delegation keeps those
  // links and any later dynamic content inside the same reader navigation model.
  content.addEventListener('click', (event) => {
    const anchor = event.target.closest?.('a[href]');
    if (anchor) rewriteAnchor(anchor);
  });

  function renderMermaidSources(blocks) {
    for (const [index, source] of blocks.entries()) {
      const token = `SF-MERMAID-${index}-TOKEN`;
      const paragraph = [...content.querySelectorAll('p')].find((node) => node.textContent.trim() === token);
      if (!paragraph) continue;
      const holder = document.createElement('div');
      holder.className = 'mermaid';
      holder.textContent = source;
      paragraph.replaceWith(holder);
    }
  }

  const progressBar = document.querySelector('#read-progress');
  const topButton = document.querySelector('#to-top');
  let scrollTicking = false;

  function updateScrollState() {
    const available = Math.max(1, document.documentElement.scrollHeight - window.innerHeight);
    const ratio = Math.min(1, Math.max(0, window.scrollY / available));
    const percent = Math.round(ratio * 100);
    progressBar.querySelector('span').style.width = `${percent}%`;
    progressBar.setAttribute('aria-valuenow', String(percent));
    topButton.hidden = window.scrollY < 500;
    const headings = [...content.querySelectorAll('h1, h2, h3, h4, h5, h6')];
    let current = headings[0];
    for (const heading of headings) {
      if (heading.getBoundingClientRect().top <= 110) current = heading;
      else break;
    }
    if (current) {
      for (const link of document.querySelectorAll('#toc a')) {
        link.classList.toggle('current', link.hash === `#${current.id}`);
      }
    }
  }

  window.addEventListener('scroll', () => {
    if (scrollTicking) return;
    scrollTicking = true;
    requestAnimationFrame(() => {
      updateScrollState();
      scrollTicking = false;
    });
  }, { passive: true });
  topButton.addEventListener('click', () => {
    const reduced = window.matchMedia && window.matchMedia('(prefers-reduced-motion: reduce)').matches;
    window.scrollTo({ top: 0, behavior: reduced ? 'auto' : 'smooth' });
  });

  async function render() {
    const extracted = extractMermaid(withoutFrontmatter(doc.content));
    const html = window.marked.parse(extracted.text, { gfm: true, breaks: false });
    content.innerHTML = window.DOMPurify.sanitize(html, { USE_PROFILES: { html: true } });
    const headings = content.querySelectorAll('h1, h2, h3, h4, h5, h6');
    headings.forEach((node, index) => {
      if (doc.headings[index]) node.id = doc.headings[index].anchor;
    });
    renderToc();
    resolveLinks();
    renderMermaidSources(extracted.blocks);

    if (extracted.blocks.length) {
      window.mermaid.initialize({ startOnLoad: false, securityLevel: 'strict', theme: 'dark', fontFamily: '-apple-system, BlinkMacSystemFont, Segoe UI, PingFang SC, sans-serif', themeVariables: { background: '#0b1728', primaryColor: '#16243a', primaryTextColor: '#e7eef9', primaryBorderColor: '#4dd8ff', lineColor: '#a4b4ce', secondaryColor: '#16243a', tertiaryColor: '#16243a' } });
      try {
        await window.mermaid.run({ nodes: content.querySelectorAll('.mermaid') });
      } catch (error) {
        fail(`Mermaid 渲染失败：${error.message || error}`);
      }
      // SVG links exist only after mermaid.run(); apply the same reader rewrite.
      resolveLinks();
    }
    if (location.hash) {
      requestAnimationFrame(() => document.getElementById(location.hash.slice(1))?.scrollIntoView());
    }
    updateScrollState();
  }

  function clearHighlights() {
    for (const mark of content.querySelectorAll('mark[data-search]')) {
      mark.replaceWith(document.createTextNode(mark.textContent));
    }
    content.normalize();
  }

  function highlight(query) {
    clearHighlights();
    const result = document.querySelector('#within-result');
    if (!query) {
      result.textContent = '';
      return;
    }
    const needle = query.toLocaleLowerCase();
    const walker = document.createTreeWalker(content, NodeFilter.SHOW_TEXT, {
      acceptNode(node) {
        if (!node.data.toLocaleLowerCase().includes(needle)) return NodeFilter.FILTER_REJECT;
        if (node.parentElement.closest('script, style, .mermaid, mark')) return NodeFilter.FILTER_REJECT;
        return NodeFilter.FILTER_ACCEPT;
      },
    });
    const nodes = [];
    while (walker.nextNode()) nodes.push(walker.currentNode);
    let count = 0;
    let first = null;
    for (const node of nodes) {
      const text = node.data;
      const lower = text.toLocaleLowerCase();
      const fragment = document.createDocumentFragment();
      let start = 0;
      let at = lower.indexOf(needle);
      while (at >= 0 && count < 200) {
        fragment.append(document.createTextNode(text.slice(start, at)));
        const mark = document.createElement('mark');
        mark.dataset.search = '1';
        mark.textContent = text.slice(at, at + needle.length);
        fragment.append(mark);
        first ||= mark;
        count += 1;
        start = at + needle.length;
        at = lower.indexOf(needle, start);
      }
      fragment.append(document.createTextNode(text.slice(start)));
      node.replaceWith(fragment);
      if (count >= 200) break;
    }
    result.textContent = `${count}${count >= 200 ? '+' : ''} 处匹配`;
    first?.scrollIntoView({ block: 'center' });
  }

  const layout = document.querySelector('.reader-layout');
  const sidebarButtons = {
    left: document.querySelector('#toggle-left'),
    right: document.querySelector('#toggle-right'),
  };
  const sidebarState = { left: true, right: true };
  try {
    const saved = JSON.parse(localStorage.getItem('sf-doc-reader-sidebars') || '{}');
    if (typeof saved.left === 'boolean') sidebarState.left = saved.left;
    if (typeof saved.right === 'boolean') sidebarState.right = saved.right;
  } catch (_error) {
    // file:// or privacy mode may disable storage; toggles still work for this page.
  }

  function applySidebarState() {
    for (const side of ['left', 'right']) {
      const expanded = sidebarState[side];
      layout.classList.toggle(`hide-${side}`, !expanded);
      const button = sidebarButtons[side];
      button.textContent = expanded ? `隐藏${side === 'left' ? '左' : '右'}栏` : `展开${side === 'left' ? '左' : '右'}栏`;
      button.setAttribute('aria-expanded', String(expanded));
      button.title = expanded ? `收起${side === 'left' ? '目录' : '信息'}栏` : `展开${side === 'left' ? '目录' : '信息'}栏`;
    }
    try {
      localStorage.setItem('sf-doc-reader-sidebars', JSON.stringify(sidebarState));
    } catch (_error) {
      // Storage is optional.
    }
  }

  for (const side of ['left', 'right']) {
    sidebarButtons[side].addEventListener('click', () => {
      sidebarState[side] = !sidebarState[side];
      applySidebarState();
    });
  }
  applySidebarState();

  const fontSizeOutput = document.querySelector('#font-size-value');
  let readerFontSize = 15;
  try {
    const saved = Number(localStorage.getItem('sf-doc-reader-font-size'));
    if (Number.isFinite(saved) && saved >= 12 && saved <= 24) readerFontSize = saved;
  } catch (_error) {
    // Storage is optional.
  }

  function applyFontSize() {
    document.documentElement.style.setProperty('--reader-font-size', `${readerFontSize}px`);
    fontSizeOutput.value = `${readerFontSize}px`;
    document.querySelector('#decrease-font').disabled = readerFontSize <= 12;
    document.querySelector('#increase-font').disabled = readerFontSize >= 24;
    try {
      localStorage.setItem('sf-doc-reader-font-size', String(readerFontSize));
    } catch (_error) {
      // Storage is optional.
    }
  }

  document.querySelector('#decrease-font').addEventListener('click', () => {
    readerFontSize = Math.max(12, readerFontSize - 1);
    applyFontSize();
  });
  document.querySelector('#increase-font').addEventListener('click', () => {
    readerFontSize = Math.min(24, readerFontSize + 1);
    applyFontSize();
  });
  document.querySelector('#reset-font').addEventListener('click', () => {
    readerFontSize = 15;
    applyFontSize();
  });
  applyFontSize();

  let searchTimer = null;
  document.querySelector('#within-doc').addEventListener('input', (event) => {
    clearTimeout(searchTimer);
    searchTimer = setTimeout(() => highlight(event.target.value.trim()), 180);
  });
  document.querySelector('#toggle-wide').addEventListener('click', () => {
    document.body.classList.toggle('wide');
  });
  document.querySelector('#print-doc').addEventListener('click', () => window.print());

  render().catch((error) => {
    fail(`文档渲染失败：${error.message || error}`);
    content.textContent = doc.content;
  });
})();
