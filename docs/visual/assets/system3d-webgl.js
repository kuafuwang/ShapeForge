/* WebGL presentation of SFSystem3D scenes, using the vendored Three.js r160. */
(() => {
  'use strict';

  function init() {
    const canvas = document.querySelector('#system-3d-canvas');
    if (!canvas || !window.THREE || !window.SFSystem3D) return;
    const THREE = window.THREE;
    const SCENES = window.SFSystem3D.SCENES;
    const title = document.querySelector('#scene-title');
    const caption = document.querySelector('#scene-caption');
    const steps = document.querySelector('#scene-steps');
    const docLink = document.querySelector('#scene-doc');
    const progress = document.querySelector('#scene-progress');
    const play = document.querySelector('#scene-play');
    const reset = document.querySelector('#scene-reset');
    const tabs = [...document.querySelectorAll('[data-scene]')];
    const reducedMotion = window.matchMedia && window.matchMedia('(prefers-reduced-motion: reduce)').matches;
    let renderer;
    try {
      renderer = new THREE.WebGLRenderer({ canvas, antialias: true, alpha: false, powerPreference: 'high-performance' });
    } catch (_error) {
      window.SFSystem3D.init();
      return;
    }
    renderer.setPixelRatio(Math.min(2, window.devicePixelRatio || 1));
    renderer.outputColorSpace = THREE.SRGBColorSpace;
    renderer.toneMapping = THREE.ACESFilmicToneMapping;
    renderer.toneMappingExposure = 1.12;

    const scene = new THREE.Scene();
    scene.background = new THREE.Color('#07101d');
    scene.fog = new THREE.FogExp2('#07101d', 0.032);
    const camera = new THREE.PerspectiveCamera(42, 1, 0.1, 100);
    const hemisphere = new THREE.HemisphereLight('#bfe9ff', '#172238', 1.35);
    scene.add(hemisphere);
    const keyLight = new THREE.DirectionalLight('#d9f4ff', 2.5);
    keyLight.position.set(-4, 9, 6);
    scene.add(keyLight);
    const rimLight = new THREE.DirectionalLight('#b79cff', 1.8);
    rimLight.position.set(7, 4, -5);
    scene.add(rimLight);
    const fillLight = new THREE.PointLight('#4dd8ff', 24, 22, 2);
    fillLight.position.set(0, 4, 4);
    scene.add(fillLight);

    const ground = new THREE.Mesh(
      new THREE.PlaneGeometry(80, 80),
      new THREE.MeshStandardMaterial({ color: '#091827', metalness: 0.1, roughness: 0.85 }),
    );
    ground.rotation.x = -Math.PI / 2;
    ground.position.y = -1.55;
    scene.add(ground);
    const grid = new THREE.GridHelper(40, 40, '#284a68', '#172d45');
    grid.position.y = -1.52;
    grid.material.transparent = true;
    grid.material.opacity = 0.34;
    scene.add(grid);

    // A deterministic, subtle star field gives the camera real depth without
    // fetching textures or introducing a particle dependency.
    let seed = 41;
    const random = () => {
      seed = (seed * 1664525 + 1013904223) >>> 0;
      return seed / 4294967296;
    };
    const starPositions = [];
    for (let i = 0; i < 180; i += 1) {
      starPositions.push((random() - 0.5) * 32, random() * 10 - 1, (random() - 0.5) * 28);
    }
    const starGeometry = new THREE.BufferGeometry();
    starGeometry.setAttribute('position', new THREE.Float32BufferAttribute(starPositions, 3));
    const stars = new THREE.Points(
      starGeometry,
      new THREE.PointsMaterial({ color: '#75b9e8', size: 0.035, transparent: true, opacity: 0.55, depthWrite: false }),
    );
    scene.add(stars);

    const state = {
      sceneId: 'pipeline', elapsed: 0, playing: !reducedMotion, stageIndex: -1,
      yaw: SCENES.pipeline.camera.yaw,
      pitch: SCENES.pipeline.camera.pitch,
      radius: SCENES.pipeline.camera.distance,
      zoom: SCENES.pipeline.camera.zoom,
      target: new THREE.Vector3(0, 0.1, 0.25),
      dragging: null, dirty: true, transitionStarted: 0,
    };
    let domain = null;
    let pickables = [];
    let animatedLinks = [];
    let animatedNodes = [];
    const raycaster = new THREE.Raycaster();
    const pointer = new THREE.Vector2();

    function roundedGeometry(width, height, depth, radius = 0.12) {
      const x = -width / 2, y = -height / 2;
      const shape = new THREE.Shape();
      shape.moveTo(x + radius, y);
      shape.lineTo(x + width - radius, y);
      shape.quadraticCurveTo(x + width, y, x + width, y + radius);
      shape.lineTo(x + width, y + height - radius);
      shape.quadraticCurveTo(x + width, y + height, x + width - radius, y + height);
      shape.lineTo(x + radius, y + height);
      shape.quadraticCurveTo(x, y + height, x, y + height - radius);
      shape.lineTo(x, y + radius);
      shape.quadraticCurveTo(x, y, x + radius, y);
      const geometry = new THREE.ExtrudeGeometry(shape, {
        depth, bevelEnabled: true, bevelSize: 0.045, bevelThickness: 0.045,
        bevelSegments: 3, curveSegments: 8, steps: 1,
      });
      geometry.center();
      return geometry;
    }

    function textTexture(titleText, subtitle, color, compact = false) {
      const label = document.createElement('canvas');
      label.width = 768;
      label.height = compact ? 128 : 224;
      const ctx = label.getContext('2d');
      ctx.fillStyle = 'rgba(6,15,28,.88)';
      ctx.strokeStyle = color;
      ctx.lineWidth = 3;
      ctx.beginPath();
      ctx.roundRect(5, 5, label.width - 10, label.height - 10, 30);
      ctx.fill();
      ctx.globalAlpha = 0.55;
      ctx.stroke();
      ctx.globalAlpha = 1;
      ctx.textAlign = 'center';
      ctx.textBaseline = 'middle';
      ctx.fillStyle = '#f2f7ff';
      ctx.font = `600 ${compact ? 38 : 45}px -apple-system, BlinkMacSystemFont, "Segoe UI", "PingFang SC", sans-serif`;
      ctx.fillText(titleText, label.width / 2, compact ? 64 : 76, 700);
      if (!compact) {
        ctx.fillStyle = '#b5c8df';
        ctx.font = '29px -apple-system, BlinkMacSystemFont, "Segoe UI", "PingFang SC", sans-serif';
        ctx.fillText(subtitle, label.width / 2, 153, 700);
      }
      const texture = new THREE.CanvasTexture(label);
      texture.colorSpace = THREE.SRGBColorSpace;
      texture.anisotropy = Math.min(8, renderer.capabilities.getMaxAnisotropy());
      return texture;
    }

    function labelSprite(titleText, subtitle, color, compact = false) {
      const material = new THREE.SpriteMaterial({
        map: textTexture(titleText, subtitle, color, compact),
        transparent: true, depthWrite: false, depthTest: false,
      });
      const sprite = new THREE.Sprite(material);
      const ratio = compact ? 1.7 : 2.65;
      sprite.scale.set(ratio, ratio * (compact ? 128 / 768 : 224 / 768), 1);
      sprite.renderOrder = 20;
      return sprite;
    }

    function addFloor(floor) {
      const [x1, z1, x2, z2] = floor.rect;
      const width = x2 - x1, depth = z2 - z1;
      const mesh = new THREE.Mesh(
        new THREE.PlaneGeometry(width, depth),
        new THREE.MeshBasicMaterial({ color: floor.color, transparent: true, opacity: 0.075, side: THREE.DoubleSide, depthWrite: false }),
      );
      mesh.rotation.x = -Math.PI / 2;
      mesh.position.set((x1 + x2) / 2, floor.y - 0.55, (z1 + z2) / 2);
      domain.add(mesh);
      const points = [
        new THREE.Vector3(x1, floor.y - 0.53, z1), new THREE.Vector3(x2, floor.y - 0.53, z1),
        new THREE.Vector3(x2, floor.y - 0.53, z2), new THREE.Vector3(x1, floor.y - 0.53, z2),
      ];
      const border = new THREE.LineLoop(
        new THREE.BufferGeometry().setFromPoints(points),
        new THREE.LineBasicMaterial({ color: floor.color, transparent: true, opacity: 0.38 }),
      );
      domain.add(border);
      const label = labelSprite(floor.label, '', floor.color, true);
      label.position.set((x1 + x2) / 2, floor.y - 0.48, (z1 + z2) / 2);
      domain.add(label);
    }

    const DETAILS = {
      opspec: ['dtype: fp16', 'N: 65536', 'rtol + atol'],
      report: ['status: ok', 'seed: fresh', 'cv: 0.01'],
      task: ['12 000 bytes', 'dynamic: 5400 B', 'required first'],
      next: ['fresh feedback', 'seed + history'],
      evidence: ['#22c588…', 'build ≠ eval'],
      bundle: ['SOURCE', 'AUXILIARY'],
      artifacts: ['#a91f0c…', 'geometry frozen'],
      environment: ['oracle + baseline', 'sdk + target'],
      ledger: ['round: 03', '$0.25', 'checkpoint'],
    };

    function semanticKind(item) {
      const byScene = {
        pipeline: { opspec: 'document', candidate: 'chip', harness: 'gate', evidence: 'seal', fresh: 'clock', publish: 'badge' },
        evaluation: { source: 'chip', compile: 'gear', abi: 'plug', guard: 'shield', numeric: 'tensor', timing: 'clock', report: 'document' },
        varlen: { packed: 'tensor', boundaries: 'timeline', resolved: 'tensor', host: 'chip', capacity: 'padding', kernel: 'chip', output: 'tensor' },
        identity: { candidate: 'document', bundle: 'document', geometry: 'gate', artifacts: 'seal', environment: 'chart', confirmation: 'clock', publication: 'badge' },
        search: { first: 'person', second: 'person', session: 'chip', ledger: 'book', control: 'coin', best: 'chart', confirm: 'clock', publish: 'badge' },
        trust: { agent: 'person', outbox: 'book', grpc: 'plug', worker: 'gate', signed: 'seal', replay: 'shield' },
        portfolio: { planner: 'chart', variantA: 'tensorSmall', variantB: 'tensor', variantC: 'tensorLarge', dispatch: 'router', fallback: 'fallback', metrics: 'chart' },
        prompt: { opspec: 'document', guidance: 'book', history: 'book', overlay: 'seal', brief: 'router', task: 'document', agent: 'person', evaluation: 'gate', next: 'document' },
        npu: { opspec: 'document', tensors: 'tensor', protocol: 'plug', bundle: 'seal', simulated: 'offline', blocked: 'blocked' },
      };
      return (byScene[state.sceneId] || {})[item.id] || 'chip';
    }

    function material(color, emissive = 0.1) {
      return new THREE.MeshStandardMaterial({
        color, metalness: 0.28, roughness: 0.32,
        emissive: color, emissiveIntensity: emissive,
      });
    }

    function part(group, geometry, color, position = [0, 0, 0], emissive = 0.1) {
      const mesh = new THREE.Mesh(geometry, material(color, emissive));
      mesh.position.fromArray(position);
      group.add(mesh);
      return mesh;
    }

    function symbol(group, text, color, position = [0, 0.35, 0.45], scale = 1) {
      const sprite = labelSprite(text, '', color, true);
      sprite.scale.multiplyScalar(scale);
      sprite.position.fromArray(position);
      group.add(sprite);
      return sprite;
    }

    function documentModel(item) {
      const group = new THREE.Group();
      const main = part(group, roundedGeometry(1.3, 1.55, 0.12, 0.08), '#d7e6f2', [0, 0, 0], 0.03);
      const paper = document.createElement('canvas');
      paper.width = 512; paper.height = 640;
      const ctx = paper.getContext('2d');
      ctx.fillStyle = '#e8f1f8'; ctx.fillRect(0, 0, 512, 640);
      ctx.fillStyle = '#142a42'; ctx.font = 'bold 50px sans-serif'; ctx.textAlign = 'left';
      ctx.fillText(item.label, 40, 82, 430);
      ctx.fillStyle = item.color; ctx.fillRect(40, 112, 185, 8);
      const lines = DETAILS[item.id] || [item.sub, 'signed contract'];
      ctx.font = '31px ui-monospace, monospace'; ctx.fillStyle = '#38516b';
      lines.slice(0, 4).forEach((line, index) => ctx.fillText(line, 40, 180 + index * 72, 430));
      for (let i = 0; i < 4; i += 1) {
        ctx.fillStyle = i % 2 ? '#c1d2df' : '#d0dce6';
        ctx.fillRect(40, 470 + i * 28, 390 - i * 45, 9);
      }
      const texture = new THREE.CanvasTexture(paper);
      texture.colorSpace = THREE.SRGBColorSpace;
      const face = new THREE.Mesh(new THREE.PlaneGeometry(1.18, 1.43), new THREE.MeshBasicMaterial({ map: texture }));
      face.position.z = 0.066;
      group.add(face);
      return { group, main };
    }

    function chipModel(item) {
      const group = new THREE.Group();
      const main = part(group, roundedGeometry(1.35, 0.26, 1.05, 0.09), '#173b4a', [0, 0, 0], 0.12);
      for (const side of [-1, 1]) {
        for (let i = -2; i <= 2; i += 1) {
          part(group, new THREE.BoxGeometry(0.12, 0.09, 0.13), '#d7b66a', [side * 0.73, -0.03, i * 0.19], 0.02);
          part(group, new THREE.BoxGeometry(0.13, 0.09, 0.12), '#d7b66a', [i * 0.22, -0.03, side * 0.58], 0.02);
        }
      }
      symbol(group, item.id === 'host' ? 'HOST' : item.id === 'abi' ? 'ABI' : '</>', '#8be6ff', [0, 0.23, 0], 0.85);
      return { group, main };
    }

    function gateModel(item) {
      const group = new THREE.Group();
      part(group, new THREE.BoxGeometry(0.22, 1.45, 0.34), item.color, [-0.62, -0.05, 0]);
      part(group, new THREE.BoxGeometry(0.22, 1.45, 0.34), item.color, [0.62, -0.05, 0]);
      const main = part(group, new THREE.BoxGeometry(1.5, 0.22, 0.36), item.color, [0, 0.76, 0], 0.2);
      const scan = new THREE.Mesh(
        new THREE.PlaneGeometry(1.02, 1.1),
        new THREE.MeshBasicMaterial({ color: item.color, transparent: true, opacity: 0.12, side: THREE.DoubleSide, depthWrite: false }),
      );
      scan.position.z = 0.03;
      group.add(scan);
      symbol(group, 'SCAN', '#e8f6ff', [0, 0.77, 0.24], 0.62);
      return { group, main };
    }

    function sealModel(item) {
      const group = new THREE.Group();
      const main = part(group, roundedGeometry(1.25, 0.95, 0.14, 0.08), '#203b52', [0, 0, 0], 0.08);
      part(group, new THREE.TorusGeometry(0.31, 0.075, 12, 36), '#f4c95d', [0.28, -0.12, 0.14], 0.22);
      symbol(group, DETAILS[item.id]?.[0] || '#digest', '#f4c95d', [-0.12, 0.12, 0.18], 0.68);
      symbol(group, 'SEALED', '#b5c8df', [0, -0.3, 0.18], 0.45);
      return { group, main };
    }

    function clockModel(item) {
      const group = new THREE.Group();
      const main = part(group, new THREE.CylinderGeometry(0.56, 0.56, 0.16, 40), '#dbe9f4', [0, 0, 0], 0.04);
      main.rotation.x = Math.PI / 2;
      const rim = part(group, new THREE.TorusGeometry(0.56, 0.065, 12, 40), item.color, [0, 0, 0.09], 0.18);
      rim.rotation.x = 0;
      const minute = part(group, new THREE.BoxGeometry(0.055, 0.4, 0.045), '#29435c', [0, 0.16, 0.13], 0.02);
      minute.rotation.z = -0.35;
      const hour = part(group, new THREE.BoxGeometry(0.3, 0.055, 0.045), '#29435c', [0.13, 0, 0.13], 0.02);
      hour.rotation.z = 0.35;
      symbol(group, item.id === 'fresh' || item.id === 'confirm' ? 'FRESH' : 'CV', '#4dd8ff', [0, -0.25, 0.17], 0.5);
      return { group, main };
    }

    function shieldModel(item) {
      const group = new THREE.Group();
      const shape = new THREE.Shape();
      shape.moveTo(0, 0.8); shape.lineTo(0.62, 0.52); shape.lineTo(0.48, -0.32);
      shape.lineTo(0, -0.82); shape.lineTo(-0.48, -0.32); shape.lineTo(-0.62, 0.52); shape.closePath();
      const geometry = new THREE.ExtrudeGeometry(shape, { depth: 0.18, bevelEnabled: true, bevelSize: 0.035, bevelThickness: 0.035, bevelSegments: 2 });
      geometry.center();
      const main = part(group, geometry, item.color, [0, 0, 0], 0.16);
      symbol(group, 'LOCK', '#e8f6ff', [0, 0.05, 0.17], 0.65);
      return { group, main };
    }

    function tensorModel(item, columns = 4, rows = 3, padding = false) {
      const group = new THREE.Group();
      let main;
      const palette = ['#4dd8ff', '#6de4c1', '#b79cff', '#56d98a'];
      for (let row = 0; row < rows; row += 1) {
        for (let column = 0; column < columns; column += 1) {
          const isPadding = padding && column >= columns - 2;
          const color = isPadding ? '#ff9f68' : palette[(row + column) % palette.length];
          const cell = part(
            group,
            new THREE.BoxGeometry(0.24, 0.16 + ((row + column) % 3) * 0.05, 0.28),
            color,
            [(column - (columns - 1) / 2) * 0.31, 0, (row - (rows - 1) / 2) * 0.35],
            isPadding ? 0.18 : 0.08,
          );
          if (!main) main = cell;
          if (isPadding) symbol(group, '×', '#3b1a12', [cell.position.x, 0.15, cell.position.z], 0.35);
        }
      }
      symbol(group, padding ? 'L2 · poison' : item.id === 'numeric' ? 'Σ error' : 'fp16', '#e8f6ff', [0, 0.4, 0], 0.7);
      return { group, main };
    }

    function timelineModel(item) {
      const group = new THREE.Group();
      let main;
      const values = [0, 2, 5, 9];
      values.forEach((value, index) => {
        const sphere = part(group, new THREE.SphereGeometry(0.15, 18, 14), item.color, [(index - 1.5) * 0.4, 0, 0], 0.12);
        if (!main) main = sphere;
        symbol(group, String(value), '#e8f6ff', [(index - 1.5) * 0.4, 0.32, 0], 0.38);
        if (index < values.length - 1) part(group, new THREE.BoxGeometry(0.4, 0.055, 0.055), '#7890b2', [(index - 1) * 0.4 - 0.2, 0, 0], 0.04);
      });
      symbol(group, 'cu_seqlens', '#4dd8ff', [0, -0.35, 0], 0.58);
      return { group, main };
    }

    function personModel(item) {
      const group = new THREE.Group();
      const main = part(group, new THREE.CylinderGeometry(0.34, 0.46, 0.72, 24), item.color, [0, -0.2, 0], 0.1);
      part(group, new THREE.SphereGeometry(0.31, 24, 18), '#d7e6f2', [0, 0.48, 0], 0.04);
      part(group, new THREE.BoxGeometry(0.38, 0.12, 0.08), '#152b43', [0, 0.5, 0.27], 0.02);
      symbol(group, item.id === 'first' ? '1st' : item.id === 'second' ? '2nd' : 'AI', '#e8f6ff', [0, -0.18, 0.42], 0.6);
      return { group, main };
    }

    function bookModel(item) {
      const group = new THREE.Group();
      part(group, new THREE.BoxGeometry(1.15, 0.18, 0.9), '#d7e6f2', [0, 0, 0], 0.02);
      const main = part(group, new THREE.BoxGeometry(1.24, 0.1, 0.98), item.color, [0, 0.14, 0], 0.12);
      symbol(group, item.id === 'ledger' ? 'LEDGER' : 'OUTBOX', '#e8f6ff', [0, 0.25, 0], 0.6);
      return { group, main };
    }

    function coinModel(item) {
      const group = new THREE.Group();
      const main = part(group, new THREE.CylinderGeometry(0.5, 0.5, 0.16, 40), '#f4c95d', [0, 0, 0], 0.16);
      main.rotation.x = Math.PI / 2;
      symbol(group, '$', '#5b4210', [0, 0, 0.12], 0.9);
      return { group, main };
    }

    function chartModel(item) {
      const group = new THREE.Group();
      let main;
      [0.28, 0.5, 0.78, 1.08].forEach((height, index) => {
        const bar = part(group, new THREE.BoxGeometry(0.2, height, 0.24), item.color, [(index - 1.5) * 0.3, (height - 1) / 2, 0], 0.1);
        if (!main) main = bar;
      });
      symbol(group, item.id === 'metrics' ? '2 metrics' : item.id === 'best' ? 'BEST' : 'PLAN', '#e8f6ff', [0, 0.85, 0], 0.55);
      return { group, main };
    }

    function routerModel(item) {
      const group = new THREE.Group();
      const main = part(group, new THREE.OctahedronGeometry(0.72, 0), item.color, [0, 0, 0], 0.2);
      symbol(group, '1 / N', '#e8f6ff', [0, 0, 0.55], 0.75);
      return { group, main };
    }

    function fallbackModel(item) {
      const group = new THREE.Group();
      const main = part(group, new THREE.TorusGeometry(0.53, 0.17, 18, 40), '#ff9f68', [0, 0, 0], 0.16);
      symbol(group, 'SAFE', '#3b1a12', [0, 0, 0.2], 0.6);
      return { group, main };
    }

    function offlineModel(item) {
      const group = new THREE.Group();
      const main = part(group, roundedGeometry(1.35, 0.95, 0.16, 0.08), '#18354b', [0, 0.15, 0], 0.08);
      symbol(group, 'SIM', '#f4c95d', [0, 0.18, 0.13], 1.0);
      part(group, new THREE.CylinderGeometry(0.09, 0.09, 0.4, 14), '#52677c', [0, -0.55, 0], 0.03);
      part(group, new THREE.BoxGeometry(0.75, 0.08, 0.45), '#52677c', [0, -0.77, 0], 0.03);
      symbol(group, 'OFFLINE ONLY', '#ff9f68', [0, -0.34, 0.14], 0.48);
      return { group, main };
    }

    function blockedModel(item) {
      const group = new THREE.Group();
      const main = part(group, new THREE.TorusGeometry(0.58, 0.09, 14, 40), '#ff6b6b', [0, 0, 0], 0.2);
      const slash = part(group, new THREE.BoxGeometry(0.12, 1.25, 0.1), '#ff6b6b', [0, 0, 0.05], 0.2);
      slash.rotation.z = -0.7;
      symbol(group, 'P0', '#ffd6d6', [0, 0, 0.18], 0.65);
      return { group, main };
    }

    function gearModel(item) {
      const group = new THREE.Group();
      const main = part(group, new THREE.TorusGeometry(0.45, 0.16, 14, 32), item.color, [0, 0, 0], 0.14);
      for (let i = 0; i < 8; i += 1) {
        const angle = i / 8 * Math.PI * 2;
        const tooth = part(group, new THREE.BoxGeometry(0.18, 0.18, 0.22), item.color, [Math.cos(angle) * 0.61, Math.sin(angle) * 0.61, 0], 0.1);
        tooth.rotation.z = angle;
      }
      symbol(group, '{ }', '#e8f6ff', [0, 0, 0.22], 0.7);
      return { group, main };
    }

    function plugModel(item) {
      const group = new THREE.Group();
      const main = part(group, roundedGeometry(0.85, 0.65, 0.4, 0.1), item.color, [0, 0, 0], 0.12);
      part(group, new THREE.BoxGeometry(0.13, 0.45, 0.16), '#d7b66a', [-0.22, 0.48, 0], 0.03);
      part(group, new THREE.BoxGeometry(0.13, 0.45, 0.16), '#d7b66a', [0.22, 0.48, 0], 0.03);
      symbol(group, 'ABI', '#e8f6ff', [0, -0.05, 0.25], 0.62);
      return { group, main };
    }

    function semanticModel(item) {
      const kind = semanticKind(item);
      if (kind === 'document') return documentModel(item);
      if (kind === 'gate') return gateModel(item);
      if (kind === 'seal') return sealModel(item);
      if (kind === 'clock') return clockModel(item);
      if (kind === 'shield') return shieldModel(item);
      if (kind === 'tensor') return tensorModel(item);
      if (kind === 'tensorSmall') return tensorModel(item, 2, 2);
      if (kind === 'tensorLarge') return tensorModel(item, 6, 3);
      if (kind === 'padding') return tensorModel(item, 5, 3, true);
      if (kind === 'timeline') return timelineModel(item);
      if (kind === 'person') return personModel(item);
      if (kind === 'book') return bookModel(item);
      if (kind === 'coin') return coinModel(item);
      if (kind === 'chart') return chartModel(item);
      if (kind === 'router') return routerModel(item);
      if (kind === 'fallback') return fallbackModel(item);
      if (kind === 'offline') return offlineModel(item);
      if (kind === 'blocked') return blockedModel(item);
      if (kind === 'gear') return gearModel(item);
      if (kind === 'plug') return plugModel(item);
      return chipModel(item);
    }

    function addNode(item) {
      const built = semanticModel(item);
      const primary = built.main;
      primary.userData = { nodeId: item.id, href: item.href, label: item.label };
      pickables.push(primary);
      const ring = new THREE.Mesh(
        new THREE.RingGeometry(0.86, 0.93, 64),
        new THREE.MeshBasicMaterial({ color: item.color, transparent: true, opacity: 0.7, side: THREE.DoubleSide, depthWrite: false }),
      );
      ring.rotation.x = -Math.PI / 2;
      ring.position.y = -0.72;
      ring.visible = false;
      built.group.add(ring);
      const label = labelSprite(item.label, item.sub, item.color);
      label.position.y = 1.25;
      built.group.add(label);
      built.group.position.fromArray(item.pos);
      domain.add(built.group);
      animatedNodes.push({ item, group: built.group, mesh: primary, ring, baseY: item.pos[1] });
    }

    function addLink(item, byId) {
      const start = new THREE.Vector3().fromArray(byId[item.from].pos);
      const end = new THREE.Vector3().fromArray(byId[item.to].pos);
      const middle = start.clone().lerp(end, 0.5);
      middle.y += 0.25 + start.distanceTo(end) * 0.075;
      const curve = new THREE.QuadraticBezierCurve3(start, middle, end);
      const tube = new THREE.Mesh(
        new THREE.TubeGeometry(curve, 40, item.dashed ? 0.018 : 0.026, 7, false),
        new THREE.MeshBasicMaterial({ color: item.color, transparent: true, opacity: item.dashed ? 0.34 : 0.48 }),
      );
      domain.add(tube);
      const tangent = curve.getTangent(0.96).normalize();
      const arrow = new THREE.Mesh(
        new THREE.ConeGeometry(0.085, 0.26, 12),
        new THREE.MeshBasicMaterial({ color: item.color, transparent: true, opacity: 0.82 }),
      );
      arrow.position.copy(curve.getPoint(0.96));
      arrow.quaternion.setFromUnitVectors(new THREE.Vector3(0, 1, 0), tangent);
      domain.add(arrow);
      const particles = [];
      for (let i = 0; i < 2; i += 1) {
        const particle = new THREE.Mesh(
          new THREE.SphereGeometry(0.075, 14, 14),
          new THREE.MeshBasicMaterial({ color: item.color }),
        );
        const halo = new THREE.Mesh(
          new THREE.SphereGeometry(0.135, 14, 14),
          new THREE.MeshBasicMaterial({ color: item.color, transparent: true, opacity: 0.15, depthWrite: false }),
        );
        particle.add(halo);
        domain.add(particle);
        particles.push({ mesh: particle, offset: i * 0.48 });
      }
      animatedLinks.push({ item, curve, particles });
    }

    function disposeDomain() {
      if (!domain) return;
      scene.remove(domain);
      domain.traverse((object) => {
        if (object.geometry) object.geometry.dispose();
        if (object.material) {
          const materials = Array.isArray(object.material) ? object.material : [object.material];
          for (const material of materials) {
            if (material.map) material.map.dispose();
            material.dispose();
          }
        }
      });
      domain = null;
    }

    function buildScene() {
      disposeDomain();
      pickables = [];
      animatedLinks = [];
      animatedNodes = [];
      domain = new THREE.Group();
      scene.add(domain);
      const data = SCENES[state.sceneId];
      for (const floor of data.floors || []) addFloor(floor);
      const byId = Object.fromEntries(data.nodes.map((item) => [item.id, item]));
      for (const item of data.links) addLink(item, byId);
      for (const item of data.nodes) addNode(item);
      domain.scale.setScalar(reducedMotion ? 1 : 0.88);
      state.transitionStarted = performance.now();
      state.dirty = true;
    }

    function updateCamera() {
      const radius = state.radius / state.zoom;
      const horizontal = radius * Math.cos(state.pitch);
      camera.position.set(
        state.target.x + horizontal * Math.sin(state.yaw),
        state.target.y + radius * Math.sin(state.pitch),
        state.target.z + horizontal * Math.cos(state.yaw),
      );
      camera.lookAt(state.target);
      state.dirty = true;
    }

    function updateStage() {
      const data = SCENES[state.sceneId];
      const ratio = state.elapsed / data.duration;
      let index = 0;
      for (let i = 0; i < data.stages.length; i += 1) {
        if (ratio >= data.stages[i].at) index = i;
      }
      if (index === state.stageIndex) return;
      state.stageIndex = index;
      caption.textContent = data.stages[index].text;
      [...steps.children].forEach((item, i) => item.classList.toggle('active', i === index));
      progress.setAttribute('aria-valuetext', data.stages[index].short);
      const activeId = data.stages[index].active;
      for (const node of animatedNodes) node.ring.visible = node.item.id === activeId;
      state.dirty = true;
    }

    function setScene(sceneId) {
      state.sceneId = sceneId;
      state.elapsed = 0;
      state.stageIndex = -1;
      const data = SCENES[sceneId];
      state.yaw = data.camera.yaw;
      state.pitch = data.camera.pitch;
      state.radius = data.camera.distance;
      state.zoom = data.camera.zoom;
      title.textContent = data.title;
      docLink.href = data.doc;
      docLink.textContent = data.docLabel;
      steps.replaceChildren(...data.stages.map((item) => {
        const li = document.createElement('li');
        li.textContent = item.short;
        return li;
      }));
      for (const tab of tabs) {
        const selected = tab.dataset.scene === sceneId;
        tab.classList.toggle('active', selected);
        tab.setAttribute('aria-pressed', String(selected));
      }
      canvas.setAttribute('aria-label', `${data.title}。拖动旋转，滚轮缩放，点击节点阅读对应文档。`);
      try { window.history.replaceState(null, '', `#${sceneId}`); } catch (_error) { /* file:// may restrict history writes */ }
      updateCamera();
      buildScene();
      updateStage();
    }

    function updatePlayButton() {
      play.textContent = state.playing ? '暂停动画' : '播放动画';
      play.setAttribute('aria-pressed', String(state.playing));
    }

    play.addEventListener('click', () => {
      state.playing = !state.playing;
      updatePlayButton();
      state.dirty = true;
    });
    reset.addEventListener('click', () => {
      const data = SCENES[state.sceneId];
      state.yaw = data.camera.yaw;
      state.pitch = data.camera.pitch;
      state.radius = data.camera.distance;
      state.zoom = data.camera.zoom;
      state.elapsed = 0;
      updateCamera();
      updateStage();
      state.dirty = true;
    });
    progress.addEventListener('input', () => {
      state.elapsed = Number(progress.value) / 1000 * SCENES[state.sceneId].duration;
      updateStage();
      state.dirty = true;
    });
    for (const tab of tabs) tab.addEventListener('click', () => setScene(tab.dataset.scene));

    function castAt(event) {
      const rect = canvas.getBoundingClientRect();
      pointer.set(
        ((event.clientX - rect.left) / rect.width) * 2 - 1,
        -((event.clientY - rect.top) / rect.height) * 2 + 1,
      );
      raycaster.setFromCamera(pointer, camera);
      return raycaster.intersectObjects(pickables, false)[0] || null;
    }

    canvas.addEventListener('pointerdown', (event) => {
      canvas.focus();
      canvas.setPointerCapture(event.pointerId);
      state.dragging = { x: event.clientX, y: event.clientY, yaw: state.yaw, pitch: state.pitch, moved: 0 };
      canvas.style.cursor = 'grabbing';
    });
    canvas.addEventListener('pointermove', (event) => {
      if (!state.dragging) {
        canvas.style.cursor = castAt(event) ? 'pointer' : 'grab';
        return;
      }
      const drag = state.dragging;
      const dx = event.clientX - drag.x, dy = event.clientY - drag.y;
      drag.moved = Math.max(drag.moved, Math.hypot(dx, dy));
      state.yaw = drag.yaw + dx * 0.008;
      state.pitch = Math.max(0.08, Math.min(1.35, drag.pitch + dy * 0.006));
      updateCamera();
    });
    canvas.addEventListener('pointerup', (event) => {
      const drag = state.dragging;
      state.dragging = null;
      canvas.style.cursor = 'grab';
      if (drag && drag.moved < 5) {
        const hit = castAt(event);
        if (hit && hit.object.userData.href) window.location.href = hit.object.userData.href;
      }
    });
    canvas.addEventListener('pointercancel', () => { state.dragging = null; canvas.style.cursor = 'grab'; });
    canvas.addEventListener('wheel', (event) => {
      event.preventDefault();
      state.zoom = Math.max(0.55, Math.min(1.8, state.zoom * (event.deltaY > 0 ? 0.92 : 1.09)));
      updateCamera();
    }, { passive: false });
    canvas.addEventListener('keydown', (event) => {
      if (event.key === ' ') {
        event.preventDefault();
        state.playing = !state.playing;
        updatePlayButton();
      } else if (event.key === 'ArrowLeft' || event.key === 'ArrowRight') {
        event.preventDefault();
        state.yaw += event.key === 'ArrowLeft' ? -0.1 : 0.1;
      } else if (event.key === 'ArrowUp' || event.key === 'ArrowDown') {
        event.preventDefault();
        state.pitch = Math.max(0.08, Math.min(1.35, state.pitch + (event.key === 'ArrowUp' ? -0.08 : 0.08)));
      } else if (event.key === '+' || event.key === '=' || event.key === '-') {
        event.preventDefault();
        state.zoom = Math.max(0.55, Math.min(1.8, state.zoom * (event.key === '-' ? 0.92 : 1.09)));
      } else if (event.key === 'Home') {
        event.preventDefault();
        const data = SCENES[state.sceneId];
        state.yaw = data.camera.yaw;
        state.pitch = data.camera.pitch;
        state.radius = data.camera.distance;
        state.zoom = data.camera.zoom;
      } else {
        return;
      }
      updateCamera();
    });

    function resize() {
      const rect = canvas.getBoundingClientRect();
      renderer.setSize(Math.max(1, rect.width), Math.max(1, rect.height), false);
      camera.aspect = rect.width / Math.max(1, rect.height);
      camera.updateProjectionMatrix();
      state.dirty = true;
    }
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
      const data = SCENES[state.sceneId];
      if (state.playing && !document.hidden) {
        state.elapsed = (state.elapsed + delta) % data.duration;
        if (!state.dragging) state.yaw += delta * 0.00002;
        progress.value = String(Math.round(state.elapsed / data.duration * 1000));
        updateCamera();
        updateStage();
        state.dirty = true;
      }
      const transition = reducedMotion ? 1 : Math.min(1, (now - state.transitionStarted) / 550);
      if (domain && transition < 1) {
        domain.scale.setScalar(0.88 + transition * 0.12);
        state.dirty = true;
      } else if (domain) {
        domain.scale.setScalar(1);
      }
      if (state.playing && !reducedMotion) {
        for (const node of animatedNodes) {
          node.group.position.y = node.baseY + Math.sin(now / 900 + node.item.pos[0]) * 0.035;
          if (node.ring.visible) {
            const pulse = 1 + Math.sin(now / 230) * 0.07;
            node.ring.scale.setScalar(pulse);
            node.mesh.material.emissiveIntensity = 0.24 + Math.sin(now / 260) * 0.07;
          } else {
            node.mesh.material.emissiveIntensity = 0.13;
          }
        }
        stars.rotation.y += delta * 0.000004;
      }
      for (const link of animatedLinks) {
        for (const particle of link.particles) {
          const t = ((state.elapsed / 2600) + (link.item.phase || 0) + particle.offset) % 1;
          particle.mesh.position.copy(link.curve.getPoint(t));
          const pulse = 0.85 + Math.sin(now / 180 + t * 8) * 0.18;
          particle.mesh.scale.setScalar(pulse);
        }
      }
      if (state.dirty) {
        renderer.render(scene, camera);
        state.dirty = false;
      }
      window.requestAnimationFrame(frame);
    }
    window.requestAnimationFrame(frame);
  }

  if (typeof document !== 'undefined') init();
})();
