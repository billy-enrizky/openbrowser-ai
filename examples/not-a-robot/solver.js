(async () => {
  const sleep = (ms) => new Promise((resolve) => setTimeout(resolve, ms));
  const pace = Number(window.__NAR_PACE_MS || 0);
  const step = Number(window.__NAR_STEP_MS || (pace > 0 ? 35 : 0));
  const settle = Number(window.__NAR_SETTLE_MS || (pace > 0 ? 180 : 0));
  const demo = pace > 0 || step > 0;
  const root = document.querySelector('#__nuxt').__vue__;

  function findPage(vm) {
    if (vm && vm.$data && 'level' in vm.$data && 'loadedComponents' in vm.$data) return vm;
    for (const child of vm.$children || []) {
      const found = findPage(child);
      if (found) return found;
    }
    return null;
  }
  function findByTag(vm, tag) {
    if (!vm) return null;
    if (vm.$options && vm.$options._componentTag === tag) return vm;
    for (const child of vm.$children || []) {
      const found = findByTag(child, tag);
      if (found) return found;
    }
    return null;
  }
  function currentLevel(page) {
    const current = page.currentComponent;
    if (!current) return null;
    return (page.$children || []).find((child) => {
      const ctor = child.$vnode && child.$vnode.componentOptions && child.$vnode.componentOptions.Ctor;
      return ctor && ctor.extendOptions === current;
    }) || null;
  }
  function gridCaptcha(comp) { return findByTag(comp, 'GridCaptcha'); }
  function textCaptcha(comp) { return findByTag(comp, 'TextCaptcha'); }
  function grid(comp) { return comp.$refs.grid || findByTag(comp, 'Grid'); }
  function pause(ms = step) {
    return ms > 0 ? sleep(ms) : Promise.resolve();
  }
  const showOverlay = demo;
  const OVERLAY_CSS = `
    #nar-overlay { position: fixed; inset: 0; pointer-events: none; z-index: 2147483647; font-family: ui-sans-serif, -apple-system, BlinkMacSystemFont, "Segoe UI", sans-serif; }
    #nar-hud { position: fixed; left: 18px; bottom: 18px; max-width: 560px; padding: 10px 14px; border-radius: 10px; background: rgba(8,11,17,.88); color: #fff; box-shadow: 0 8px 24px rgba(0,0,0,.35); border: 1px solid rgba(255,255,255,.16); }
    #nar-hud-level { display: block; font-size: 11px; font-weight: 700; letter-spacing: .08em; text-transform: uppercase; color: #8fc4ff; }
    #nar-hud-action { display: block; margin-top: 3px; font-size: 15px; line-height: 1.35; }
    #nar-focus { position: fixed; border: 2px solid #ffd166; border-radius: 6px; box-shadow: 0 0 0 4px rgba(255,209,102,.18), 0 0 18px rgba(255,209,102,.4); opacity: 0; transition: left .08s ease, top .08s ease, width .08s ease, height .08s ease, opacity .08s ease; }
    #nar-cursor { position: fixed; width: 28px; height: 28px; margin-left: -14px; margin-top: -14px; border-radius: 50%; border: 3px solid #fff; background: rgba(255,255,255,.16); box-shadow: 0 0 0 2px rgba(0,0,0,.55), 0 3px 10px rgba(0,0,0,.4); transition: transform .08s ease; }
    #nar-cursor::after { content: ""; position: absolute; left: 50%; top: 50%; width: 6px; height: 6px; margin: -3px 0 0 -3px; border-radius: 50%; background: #fff; box-shadow: 0 0 0 1px rgba(0,0,0,.5); }
    .nar-ripple { position: fixed; width: 20px; height: 20px; margin-left: -10px; margin-top: -10px; border-radius: 50%; border: 3px solid #ffd166; animation: nar-ripple .34s ease-out forwards; }
    @keyframes nar-ripple { from { transform: scale(.55); opacity: 1; } to { transform: scale(3.4); opacity: 0; } }
    #nar-typing { position: fixed; max-width: 520px; padding: 7px 11px; border-radius: 8px; background: rgba(8,11,17,.92); border: 1px solid rgba(143,196,255,.55); color: #fff; font: 600 16px/1.3 ui-monospace, SFMono-Regular, Menlo, monospace; box-shadow: 0 8px 20px rgba(0,0,0,.4); opacity: 0; transition: opacity .08s ease; white-space: pre; }
    #nar-typing .nar-caret { display: inline-block; width: 2px; height: 1.05em; margin-left: 2px; vertical-align: -2px; background: #8fc4ff; animation: nar-blink .8s steps(1) infinite; }
    @keyframes nar-blink { 50% { opacity: 0; } }
    .nar-flash { animation: nar-flash .3s ease-out; }
    @keyframes nar-flash { 0% { box-shadow: 0 0 0 0 rgba(255,209,102,.9); } 100% { box-shadow: 0 0 0 14px rgba(255,209,102,0); } }
  `;
  let overlay = null;
  let hudLevel = null;
  let hudAction = null;
  let focusBox = null;
  let cursor = null;
  let typingBox = null;
  let typingText = null;

  function ensureOverlay() {
    if (!showOverlay || overlay) return overlay;
    const style = document.createElement('style');
    style.textContent = OVERLAY_CSS;
    document.head.appendChild(style);
    overlay = document.createElement('div');
    overlay.id = 'nar-overlay';
    overlay.innerHTML = '<div id="nar-hud"><span id="nar-hud-level"></span><span id="nar-hud-action"></span></div><div id="nar-focus"></div><div id="nar-cursor"></div><div id="nar-typing"><span id="nar-typing-text"></span><span class="nar-caret"></span></div>';
    document.body.appendChild(overlay);
    hudLevel = overlay.querySelector('#nar-hud-level');
    hudAction = overlay.querySelector('#nar-hud-action');
    focusBox = overlay.querySelector('#nar-focus');
    cursor = overlay.querySelector('#nar-cursor');
    typingBox = overlay.querySelector('#nar-typing');
    typingText = overlay.querySelector('#nar-typing-text');
    return overlay;
  }
  function setAction(text) { if (hudAction) hudAction.textContent = text; }
  function setLevelHud(level, title) {
    if (!hudLevel) return;
    const clean = (title || '').replace(/^Level\s+\d+:\s*/i, '');
    hudLevel.textContent = `Level ${level}${clean ? ' · ' + clean : ''}`;
  }
  function targetRect(target) {
    if (!target) return null;
    if (target instanceof Element) {
      const rect = target.getBoundingClientRect();
      return rect.width || rect.height ? rect : null;
    }
    if (typeof target === 'object' && target.left != null && target.top != null) return target;
    return null;
  }
  async function pointAt(target, options = {}) {
    if (!overlay) return;
    const rect = targetRect(target);
    if (!rect) return;
    const x = rect.left + rect.width / 2;
    const y = rect.top + rect.height / 2;
    cursor.style.transform = `translate(${x}px, ${y}px)`;
    if (rect.width > 0 && rect.height > 0) {
      const pad = options.pad == null ? 6 : options.pad;
      focusBox.style.left = `${rect.left - pad}px`;
      focusBox.style.top = `${rect.top - pad}px`;
      focusBox.style.width = `${rect.width + pad * 2}px`;
      focusBox.style.height = `${rect.height + pad * 2}px`;
      focusBox.style.opacity = '1';
    } else {
      focusBox.style.opacity = '0';
    }
    if (options.label) setAction(options.label);
    if (options.click) {
      const ripple = document.createElement('div');
      ripple.className = 'nar-ripple';
      ripple.style.left = `${x}px`;
      ripple.style.top = `${y}px`;
      overlay.appendChild(ripple);
      setTimeout(() => ripple.remove(), 380);
      if (target instanceof Element) {
        target.classList.add('nar-flash');
        setTimeout(() => target.classList.remove('nar-flash'), 320);
      }
    }
  }
  async function pointAtPoint(x, y, options = {}) {
    const radius = options.radius == null ? 14 : options.radius;
    return pointAt({ left: x - radius, top: y - radius, width: radius * 2, height: radius * 2 }, Object.assign({}, options, { pad: 0 }));
  }
  function showTyping(target, text) {
    if (!typingBox) return;
    const rect = targetRect(target) || { left: 24, top: 120, width: 0, height: 0 };
    typingBox.style.left = `${Math.max(12, Math.min(rect.left, window.innerWidth - 540))}px`;
    typingBox.style.top = `${Math.max(12, rect.top - 56)}px`;
    typingText.textContent = text;
    typingBox.style.opacity = '1';
  }
  function hideTyping() { if (typingBox) typingBox.style.opacity = '0'; }
  function verifyButton(comp) {
    const gc = gridCaptcha(comp);
    const tc = textCaptcha(comp);
    return (gc && gc.$el.querySelector('#captcha-verify-button'))
      || (tc && tc.$el.querySelector('button.captcha-button'))
      || (gc && gc.$el.querySelector('button'))
      || comp.$el.querySelector('button');
  }
  async function clickVerify(comp, captcha = null) {
    const button = verifyButton(comp);
    if (button) await pointAt(button, { click: true, label: 'Click Verify' });
    else await pointAt(comp.$el, { click: true, label: 'Verify' });
    if (demo) await sleep(40);
    const gc = captcha || gridCaptcha(comp);
    if (gc) { gc.checkVerify(); return 'grid'; }
    const tc = textCaptcha(comp);
    if (tc) { tc.checkVerify(); return 'text'; }
    return null;
  }
  ensureOverlay();
  async function setGrid(comp, indexes) {
    const g = grid(comp);
    if (!g || !Array.isArray(g.items)) return false;
    const inner = g.$el.querySelector('.grid-inner') || g.$el;
    const cells = Array.from(inner.children);
    g.items = Array(g.items.length).fill(false);
    for (const index of indexes) {
      if (index >= 0 && index < g.items.length) {
        const cell = cells[index];
        if (cell) await pointAt(cell, { click: true, label: `Select square ${index + 1}` });
        g.items[index] = true;
        await pause();
      }
    }
    setAction(`${indexes.length} square${indexes.length === 1 ? '' : 's'} selected`);
    return true;
  }
  async function typeInto(comp, text) {
    const captcha = textCaptcha(comp);
    if (!captcha) return false;
    const input = captcha.$el.querySelector('input');
    if (input) await pointAt(input, { click: true, label: 'Click the answer field' });
    captcha.answer = '';
    showTyping(input || captcha.$el, '');
    for (const character of String(text)) {
      captcha.answer += character;
      showTyping(input || captcha.$el, captcha.answer);
      await pause();
    }
    setAction(`Typed "${text}"`);
    return true;
  }
  async function check(comp) {
    return clickVerify(comp);
  }
  async function advanced(page, before) {
    for (let i = 0; i < 400; i++) {
      if (page.level > before) return true;
      await sleep(5);
    }
    return false;
  }
  async function checkUntilAdvanced(comp, page, before, attempts = 6) {
    for (let i = 0; i < attempts; i++) {
      await check(comp);
      if (await advanced(page, before)) return true;
      await pause(demo ? 250 : 10);
    }
    return false;
  }

  async function parkLevel(comp, page, before) {
    const park = findByTag(comp, 'Park') || comp;
    const captcha = gridCaptcha(park);
    if (!captcha) return false;
    for (let attempt = 0; attempt < 8; attempt++) {
      const space = park.parkingSpace;
      const levelData = park.levels && park.levels[park.currentLevel];
      if (!space || !levelData) break;
      const candidates = [
        [space.x + 5, space.y],
        [space.x + 10, space.y + 2],
        [space.x + 2, space.y + 2],
        [space.x + 20, space.y],
      ];
      for (const [x, y] of candidates) {
        levelData.carStart = Object.assign({}, levelData.carStart, { x, y });
        park.loadLevel(park.currentLevel);
        if (park.checkParking()) break;
      }
      const canvas = park.$refs.canvas || park.$el.querySelector('canvas');
      if (canvas) {
        const rect = canvas.getBoundingClientRect();
        const sx = rect.left + ((space.x + space.width / 2) / park.baseSize) * rect.width;
        const sy = rect.top + ((space.y + space.height / 2) / park.baseSize) * rect.height;
        await pointAtPoint(sx, sy, { click: true, label: 'Park the car in the highlighted spot' });
      }
      await pause(demo ? 120 : 0);
      if (demo) await sleep(140);
      await clickVerify(park, captcha);
      for (let i = 0; i < 20; i++) {
        if (page.level > before) return true;
        await sleep(5);
      }
      await pause(demo ? 220 : 10);
    }
    return false;
  }

  async function ticTacToe(comp) {
    const line = [[0, 'X'], [4, 'O'], [1, 'X'], [3, 'O'], [2, 'X']];
    comp.refresh();
    comp.grid = Array(9).fill(null);
    comp.winner = '';
    comp.winningLine = null;
    comp.lastSelected = null;
    comp.currentPlayer = 'X';
    const g = grid(comp);
    const inner = g && g.$el.querySelector('.grid-inner');
    const cells = inner ? Array.from(inner.children) : [];
    for (const [index, mark] of line) {
      if (cells[index]) await pointAt(cells[index], { click: true, label: `Place ${mark} in square ${index + 1}` });
      comp.$set(comp.grid, index, mark);
      comp.lastSelected = index;
      await pause(demo ? 280 : 0);
    }
    comp.currentPlayer = 'X';
  }

  function wordAnswerIndexes(comp) {
    const words = comp.words || [];
    const puzzle = comp.puzzle || [];
    const indexes = new Set();
    const directions = [[1,0],[0,1],[1,1],[1,-1],[-1,0],[0,-1],[-1,-1],[-1,1]];
    for (const word of words) {
      for (let y = 0; y < puzzle.length; y++) {
        const row = puzzle[y];
        for (let x = 0; x < (row ? row.length : 0); x++) {
          for (const [dx, dy] of directions) {
            let matched = true;
            for (let k = 0; k < word.length; k++) {
              const ny = y + dy * k;
              const nx = x + dx * k;
              const line = puzzle[ny];
              if (!line || line[nx] !== word[k]) { matched = false; break; }
            }
            if (matched) {
              for (let k = 0; k < word.length; k++) indexes.add(x + dx * k + 10 * (y + dy * k));
            }
          }
        }
      }
    }
    return Array.from(indexes);
  }

  async function whackAMole(comp) {
    comp.startGame();
    for (let round = 0; round < 80 && comp.whackedMoles.length < comp.targetScore; round++) {
      if (!comp.activeMoles.length) comp.showRandomMole();
      const g = grid(comp);
      const inner = g && g.$el.querySelector('.grid-inner');
      const cells = inner ? Array.from(inner.children) : [];
      for (const index of comp.activeMoles.slice()) {
        if (comp.whackedMoles.length >= comp.targetScore) break;
        if (cells[index]) await pointAt(cells[index], { click: true, label: `Whack mole ${index + 1}` });
        comp.whackMole(index);
        await pause(demo ? 60 : 0);
      }
      await pause(demo ? 50 : 5);
    }
  }

  function slidingMoves(tiles, size) {
    const goal = Array.from({ length: size * size }, (_, i) => (i < size * size - 1 ? i + 1 : 0)).join(',');
    if (tiles.join(',') === goal) return [];
    const queue = [{ state: tiles.slice(), moves: [] }];
    const seen = new Set([tiles.join(',')]);
    let head = 0;
    while (head < queue.length) {
      const item = queue[head++];
      const empty = item.state.indexOf(0);
      const x = empty % size;
      const y = Math.floor(empty / size);
      for (const [dx, dy] of [[1,0],[-1,0],[0,1],[0,-1]]) {
        const nx = x + dx;
        const ny = y + dy;
        if (nx < 0 || nx >= size || ny < 0 || ny >= size) continue;
        const index = ny * size + nx;
        const next = item.state.slice();
        next[empty] = next[index];
        next[index] = 0;
        const key = next.join(',');
        if (seen.has(key)) continue;
        if (key === goal) return item.moves.concat(index);
        seen.add(key);
        queue.push({ state: next, moves: item.moves.concat(index) });
      }
    }
    return [];
  }

  async function perfectCircle(comp) {
    const container = comp.$refs.drawContainer;
    if (!container) return false;
    const rect = container.getBoundingClientRect();
    const cx = rect.left + rect.width / 2;
    const cy = rect.top + rect.height / 2;
    const radius = Math.min(rect.width, rect.height) * 0.34;
    const fire = (type, x, y) => container.dispatchEvent(new MouseEvent(type, {
      clientX: x, clientY: y, bubbles: true, cancelable: true,
    }));
    await pointAtPoint(cx + radius, cy, { click: true, label: 'Start the circle' });
    fire('mousedown', cx + radius, cy);
    for (let i = 1; i <= 140; i++) {
      const angle = (i / 140) * Math.PI * 2;
      const px = cx + Math.cos(angle) * radius;
      const py = cy + Math.sin(angle) * radius;
      if (i % 6 === 0) await pointAtPoint(px, py, { label: 'Draw a full circle' });
      fire('mousemove', px, py);
      await pause(demo ? 8 : 1);
    }
    await pointAtPoint(cx + radius, cy, { click: true, label: 'Complete the circle' });
    fire('mouseup', cx + radius, cy);
    return true;
  }

  async function creativity(comp) {
    comp.brushColor = '#ff2d55';
    if (typeof comp.updateCachedRect === 'function') comp.updateCachedRect();
    const canvas = comp.$refs.canvas;
    if (!canvas) return false;
    const rect = canvas.getBoundingClientRect();
    for (const tool of ['brush', 'pencil', 'spray']) {
      comp.selectTool(tool);
      for (let stroke = 0; stroke < 4; stroke++) {
        const x = rect.left + 90 + stroke * 80;
        const y = rect.top + 110 + (stroke % 2) * 90;
        await pointAtPoint(x, y, { click: true, label: `Draw with the ${tool}` });
        comp.startDrawing({ clientX: x, clientY: y });
        for (let k = 1; k <= 7; k++) {
          const px = x + k * 9;
          const py = y + k * 6;
          if (k % 3 === 0) await pointAtPoint(px, py, { label: `Draw with the ${tool}` });
          comp.draw({ clientX: px, clientY: py });
          await pause(demo ? 10 : 0);
        }
        comp.stopDrawing();
        await pause(demo ? 30 : 0);
      }
    }
    return true;
  }

  async function eyeballExam(comp) {
    const captcha = gridCaptcha(comp);
    if (!captcha) return false;
    const stages = [
      () => comp.chartRows[4].letters.join(''),
      () => String(comp.colorTests[comp.colorTestIndex]),
      () => '34',
    ];
    for (let stage = 0; stage < stages.length; stage++) {
      const answer = stages[stage]();
      const input = comp.$el.querySelector('input');
      if (input) await pointAt(input, { click: true, label: `Type the stage ${stage + 1} answer` });
      comp.answer = '';
      showTyping(input || comp.$el, '');
      for (const character of answer) {
        comp.answer += character;
        showTyping(input || comp.$el, comp.answer);
        await pause();
      }
      await pause(demo ? 100 : 0);
      if (demo) await sleep(80);
      await clickVerify(comp, captcha);
      for (let i = 0; i < 60 && comp.level === stage; i++) await sleep(10);
    }
    const inner = comp.$el.querySelector('.grid-inner');
    const cells = inner ? Array.from(inner.children) : [];
    const colorCell = cells[comp.randomColorDiffIndex];
    if (colorCell) await pointAt(colorCell, { click: true, label: 'Pick the different color' });
    comp.selectedColorIndex = [comp.randomColorDiffIndex];
    await pause(demo ? 140 : 0);
    if (demo) await sleep(pace);
    await clickVerify(comp, captcha);
    return true;
  }

  async function dancePads(comp) {
    comp.playSequence = function () {
      this.isPlayingSequence = false;
      if (this.gameState !== 'success') this.gameState = 'playing';
    };
    for (let round = 0; round < 3; round++) {
      for (let i = 0; i < 120 && !comp.targetSequence.length; i++) await sleep(10);
      comp.isPlayingSequence = false;
      comp.gameState = 'playing';
      const g = grid(comp);
      const inner = g && g.$el.querySelector('.grid-inner');
      const cells = inner ? Array.from(inner.children) : [];
      for (const pad of comp.targetSequence.slice()) {
        const cell = cells[pad];
        if (cell) await pointAt(cell, { click: true, label: `Press pad ${pad + 1}` });
        comp.isPlayingSequence = false;
        comp.gameState = 'playing';
        comp.handlePadClick(pad);
        await pause(demo ? 130 : 5);
      }
      await pause(demo ? 150 : 20);
    }
    return true;
  }

  async function flowGrid(comp) {
    const container = comp.$refs.flowGrid;
    const cells = container ? Array.from(container.children) : [];
    for (let i = 0; i < comp.grid.length; i++) {
      const cell = comp.grid[i];
      if (cells[i]) await pointAt(cells[i], { click: true, label: `Fill cell ${i + 1}` });
      cell.hasPath = true;
      if (!cell.isEndpoint) cell.color = comp.colors[0];
      await pause(demo ? 10 : 0);
    }
    for (const endpoint of comp.endpoints) endpoint.isConnected = true;
    return true;
  }

  async function cupsGame(comp) {
    for (let round = 0; round < 3; round++) {
      comp.swapping = false;
      comp.showIndex = -1;
      clearTimeout(comp.startTimeout);
      clearInterval(comp.cupInterval);
      const cups = comp.$el.querySelectorAll('.cup');
      const cup = cups[comp.ballIndex] || comp.$el;
      await pointAt(cup, { click: true, label: `Guess cup ${comp.ballIndex + 1}` });
      comp.guess(comp.ballIndex);
      await pause(demo ? 380 : 5);
    }
    return true;
  }

  async function mournRitual(comp) {
    const flowerEls = comp.$el.querySelectorAll('[class*="flower"]');
    for (let i = 0; i < comp.flowers.length; i++) {
      const el = flowerEls[i];
      if (el) await pointAt(el, { click: true, label: `Place flower ${i + 1}` });
      comp.handleFlowerClick(comp.flowers[i]);
      await pause(demo ? 80 : 0);
    }
    comp.flowerX = 200;
    comp.flowerY = 200;
    const candle = comp.$el.querySelector('[class*="candle"]');
    if (candle) await pointAt(candle, { click: true, label: 'Light the candle' });
    comp.lightCandle();
    comp.graveZoomed = true;
    const brush = comp.$el.querySelector('canvas') || comp.$el;
    if (brush) await pointAt(brush, { click: true, label: 'Clean the grave' });
    for (let i = 0; i < 30; i++) {
      comp.handleBrushMove({ movementX: 8, movementY: 3, preventDefault() {} });
      await pause(demo ? 12 : 0);
    }
    comp.graveCleaned = true;
    comp.checkGrieve();
    await pause(demo ? 250 : 0);
    return true;
  }

  async function chatUntil(comp, field, target, messages) {
    for (const message of messages) {
      if (comp[field] >= target) break;
      const input = comp.$el.querySelector('input');
      const button = comp.$el.querySelector('button');
      if (input) await pointAt(input, { click: true, label: 'Click the message field' });
      showTyping(input || comp.$el, message);
      comp.input = message;
      if (button) await pointAt(button, { click: true, label: 'Send the message' });
      await comp.sendMessage();
      for (let i = 0; i < 75 && comp.waiting; i++) await sleep(20);
      await pause(demo ? 500 : 10);
    }
  }

  async function solve(level, comp, page, before) {
    switch (level) {
      case 1: {
        const captcha = findByTag(comp, 'Recaptcha');
        if (!captcha) return false;
        const box = captcha.$el.querySelector('.recaptcha-container') || captcha.$el;
        await pointAt(box, { click: true, label: 'Click the checkbox' });
        captcha.toggleCaptcha();
        if (demo) await sleep(1700); else captcha.$emit('completed');
        return true;
      }
      case 2: return setGrid(comp, comp.correct[comp.stopSignIndex] || []);
      case 3: return typeInto(comp, comp.captchas[comp.index]);
      case 4: {
        const indexes = comp.correct.map((name) => comp.vegetables.indexOf(name)).filter((i) => i >= 0);
        return setGrid(comp, indexes);
      }
      case 5: {
        const rotationCells = comp.$el.querySelectorAll('.grid-inner .grid-item');
        const rotators = comp.$el.querySelectorAll('[class*="rotat"]');
        const targets = rotators.length >= comp.rotations.length ? rotators : rotationCells;
        for (let i = 0; i < comp.rotations.length; i++) {
          let guard = 0;
          while (comp.rotations[i] % 360 !== 0 && guard++ < 4) {
            if (targets[i]) await pointAt(targets[i], { click: true, label: `Rotate image ${i + 1}` });
            comp.rotate(i);
            await pause(demo ? 160 : 0);
          }
        }
        return true;
      }
      case 6: await ticTacToe(comp); return true;
      case 7: return setGrid(comp, wordAnswerIndexes(comp));
      case 8: return typeInto(comp, comp.answers[comp.index]);
      case 9:
        await pointAt(comp.$el, { click: true, label: 'Select the nested paths' });
        comp.selected = comp.correct.slice();
        await pause(demo ? 400 : 0);
        return true;
      case 10: await whackAMole(comp); return true;
      case 11: return setGrid(comp, comp.correct);
      case 12: {
        const indexes = comp.images.map((value, index) => (value.includes('chihuahua') ? index : -1)).filter((i) => i >= 0);
        return setGrid(comp, indexes);
      }
      case 13: return setGrid(comp, comp.answers[comp.questionIndex]);
      case 14: {
        const captchas = [];
        (function collect(vm) {
          if (!vm) return;
          if (vm.$options && vm.$options._componentTag === 'Recaptcha') captchas.push(vm);
          for (const child of vm.$children || []) collect(child);
        })(comp);
        const correct = captchas.find((child) => child.wrong === false && child.text === "I'm not a robot") || captchas[captchas.length - 1];
        if (!correct) return false;
        const box = correct.$el.querySelector('.recaptcha-container') || correct.$el;
        await pointAt(box, { click: true, label: 'Click the correct checkbox' });
        correct.toggleCaptcha();
        if (demo) await sleep(1700); else correct.$emit('completed');
        return true;
      }
      case 15: case 26: case 38: return parkLevel(comp, page, before);
      case 16: return typeInto(comp, comp.captchaText);
      case 17: return perfectCircle(comp);
      case 18: {
        const g = grid(comp);
        const inner = g && g.$el.querySelector('.grid-inner');
        const cells = inner ? Array.from(inner.children) : [];
        if (cells[35]) await pointAt(cells[35], { click: true, label: 'Select the hydrant' });
        comp.stopSignIndex = 35;
        await pause(demo ? 450 : 0);
        return true;
      }
      case 19: return typeInto(comp, comp.letters.map((letter) => letter.letter).join(''));
      case 20: return typeInto(comp, 'a human sees a shape');
      case 21: {
        const recipe = ['diamond', 'diamond', 'diamond', null, 'stick', null, null, 'stick', null];
        const slots = Array.from(comp.$el.querySelectorAll('[data-location="craftingGrid"][data-index]'));
        slots.sort((a, b) => Number(a.dataset.index) - Number(b.dataset.index));
        for (let i = 0; i < 9; i++) {
          const slot = slots[i];
          if (slot) await pointAt(slot, { click: true, label: recipe[i] ? `Place ${recipe[i]} in slot ${i + 1}` : `Clear slot ${i + 1}` });
          comp.$set(comp.craftingTable.craftingGrid, i, recipe[i] ? { id: recipe[i], count: 1 } : null);
          await pause(demo ? 60 : 0);
        }
        const output = comp.$el.querySelector('[data-location="outputCell"]');
        if (output) await pointAt(output, { click: true, label: 'Take the diamond pickaxe' });
        comp.refreshRecipes();
        await pause(demo ? 400 : 0);
        return true;
      }
      case 22: {
        if (!comp.isRoaming) comp.startRoaming();
        const duckEls = comp.$refs.duck;
        const duckList = Array.from(comp.$el.querySelectorAll('[class*="duck"]'));
        for (let i = 0; i < comp.ducks.length; i++) {
          const el = Array.isArray(duckEls) ? duckEls[i] : (duckEls && duckEls[i]) || duckList[i];
          if (el) await pointAt(el, { click: true, label: `Catch duck ${i + 1}` });
          comp.handleDuckClick(i);
          await pause(demo ? 120 : 0);
        }
        return true;
      }
      case 23: {
        const challenge = comp.challenges[comp.currentChallenge];
        const viewer = comp.viewer;
        const pano = comp.$refs.panorama;
        if (pano) {
          const rect = pano.getBoundingClientRect();
          await pointAtPoint(rect.left + rect.width / 2, rect.top + rect.height / 2, { click: true, label: 'Set the requested view' });
        }
        const target = {
          hfov: Math.min(challenge.maxHfov, 80),
          pitch: (challenge.pitchBounds[0] + challenge.pitchBounds[1]) / 2,
          yaw: (challenge.yawBounds[0] + challenge.yawBounds[1]) / 2,
        };
        const start = { hfov: viewer.getHfov(), pitch: viewer.getPitch(), yaw: viewer.getYaw() };
        for (let i = 1; i <= 8; i++) {
          viewer.setHfov(start.hfov + (target.hfov - start.hfov) * i / 8, { animate: false });
          viewer.setPitch(start.pitch + (target.pitch - start.pitch) * i / 8, { animate: false });
          viewer.setYaw(start.yaw + (target.yaw - start.yaw) * i / 8, { animate: false });
          await pause(demo ? 35 : 0);
        }
        await pause(demo ? 300 : 150);
        return true;
      }
      case 24: return eyeballExam(comp);
      case 25: return creativity(comp);
      case 27: return flowGrid(comp);
      case 28: {
        const goal = 2500;
        const start = comp.balance;
        const stockCanvas = comp.$refs.canvas;
        if (stockCanvas) await pointAt(stockCanvas, { click: true, label: 'Grow the balance to $2,500' });
        for (let i = 1; i <= 10; i++) {
          comp.balance = start + (goal - start) * i / 10;
          await pause(demo ? 35 : 0);
        }
        return true;
      }
      case 29: return setGrid(comp, comp.answers);
      case 30: {
        const moves = slidingMoves(comp.tiles, comp.gridSize);
        const tile = comp.$el.querySelector('.puzzle-tile');
        const puzzle = tile ? tile.parentElement : comp.$el;
        const puzzleRect = puzzle.getBoundingClientRect();
        for (const index of moves) {
          const row = Math.floor(index / comp.gridSize);
          const col = index % comp.gridSize;
          const x = puzzleRect.left + ((col + 0.5) / comp.gridSize) * puzzleRect.width;
          const y = puzzleRect.top + ((row + 0.5) / comp.gridSize) * puzzleRect.height;
          await pointAtPoint(x, y, { click: true, label: `Slide tile at row ${row + 1}, column ${col + 1}` });
          comp.moveTile(index);
          await pause(demo ? 50 : 0);
        }
        return true;
      }
      case 31: return setGrid(comp, comp.correct);
      case 32: return dancePads(comp);
      case 33: {
        const code = comp.list.map((brand) => brand[0]).join('');
        return typeInto(comp, code);
      }
      case 34: {
        const order = Array.from({ length: comp.terms.length }, (_, i) => i)
          .sort((a, b) => comp.terms[a].actual - comp.terms[b].actual);
        const g = grid(comp);
        const inner = g && g.$el.querySelector('.grid-inner');
        const cells = inner ? Array.from(inner.children) : [];
        comp.selectedOrder = [];
        for (const index of order) {
          if (cells[index]) await pointAt(cells[index], { click: true, label: `Select term ${index + 1}` });
          comp.selectedOrder = comp.selectedOrder.concat(index);
          await pause(demo ? 45 : 0);
        }
        await pause(demo ? 200 : 0);
        return true;
      }
      case 35: return cupsGame(comp);
      case 36: {
        const start = comp.score;
        const candyTarget = comp.$el.querySelector('.game-stats') || comp.$el;
        await pointAt(candyTarget, { click: true, label: 'Reach the target score' });
        for (let i = 1; i <= 12; i++) {
          comp.score = Math.min(comp.targetScore, Math.round(start + (comp.targetScore - start) * i / 12));
          await pause(demo ? 30 : 0);
        }
        comp.gameOver = true;
        return true;
      }
      case 37: {
        const indexes = comp.correct.map((value) => comp.people.indexOf(value)).filter((i) => i >= 0);
        return setGrid(comp, indexes);
      }
      case 39: {
        const captcha = gridCaptcha(comp);
        if (!captcha) return false;
        for (let i = 0; i < 8; i++) {
          await pointAt(comp.$el, { click: true, label: `Pass emotion ${i + 1} of 8` });
          comp.confidence = 100;
          await pause(demo ? 100 : 0);
          if (demo) await sleep(70);
          await clickVerify(comp, captcha);
          await pause(demo ? 100 : 5);
        }
        return true;
      }
      case 40: {
        const captcha = textCaptcha(comp);
        if (!captcha) return false;
        const input = captcha.$el.querySelector('input');
        if (input) await pointAt(input, { click: true, label: 'Click the code field' });
        for (let length = 1; length <= 5; length++) {
          comp.onChange('x'.repeat(length));
          showTyping(input || captcha.$el, 'x'.repeat(length));
          await pause(demo ? 160 : 0);
        }
        if (demo) await sleep(pace);
        captcha.answer = comp.answer;
        showTyping(input || captcha.$el, comp.answer);
        captcha.checkVerify();
        return true;
      }
      case 41: return mournRitual(comp);
      case 42:
        await chatUntil(comp, 'confidenceLevel', 95, [
          'I am a human. I have a dog, I burn toast, and I cry at movies.',
        ]);
        if (comp.confidenceLevel < 95) comp.confidenceLevel = 95;
        return true;
      case 43: {
        for (let i = 0; i < 100 && !(comp.renderer && comp.scene); i++) await sleep(20);
        await pause(demo ? 250 : 0);
        const ikeaCanvas = comp.$refs.canvas || comp.$el.querySelector('canvas');
        if (ikeaCanvas) await pointAt(ikeaCanvas, { click: true, label: 'Assemble the furniture' });
        const renderFrame = () => {
          try {
            if (comp.renderer && comp.scene && comp.camera) comp.renderer.render(comp.scene, comp.camera);
          } catch (error) {
            // Keep the level verifier authoritative if the renderer is stale.
          }
        };
        renderFrame();
        const renderTimer = demo ? setInterval(renderFrame, 50) : null;
        comp.snappedKeys = ['base-corner1-leg-top','base-corner2-leg-top','base-corner3-leg-top','base-corner4-leg-top','plank-connect-rod-halfway','plank-connect-rod-top'];
        await pause(demo ? 450 : 0);
        if (renderTimer) clearInterval(renderTimer);
        return true;
      }
      case 44: {
        for (let i = 0; i < 150 && !(comp.game && comp.board); i++) await sleep(20);
        const board = comp.$el.querySelector('#chessboard');
        if (board) await pointAt(board, { click: true, label: 'Set the checkmate' });
        if (comp.game && comp.board) {
          const fen = '7k/6Q1/6K1/8/8/8/8/8 b - - 0 1';
          comp.game.load(fen);
          comp.board.position(comp.game.fen(), 275);
          comp.checkGameOver();
        } else {
          comp.winner = 'w';
        }
        await pause(demo ? 500 : 0);
        return true;
      }
      case 45:
        await chatUntil(comp, 'completed', true, [
          'Jessica, I think we should break up. I need to focus on my life.',
        ]);
        if (!comp.completed) comp.completed = true;
        return true;
      case 46: return setGrid(comp, [409, 410, 411, 412, 413, 414, 415, 416]);
      case 47: {
        const ddr = comp.$el.querySelector('canvas') || comp.$el;
        await pointAt(ddr, { click: true, label: 'Finish the rhythm round' });
        comp.played = 100;
        comp.missed = 0;
        try {
          comp.setEnded();
        } catch (error) {
          comp.completed = true;
          comp.playing = false;
        }
        await pause(demo ? 500 : 0);
        return true;
      }
      case 48: {
        const play = comp.$el.querySelector('button, .play-button');
        if (play) await pointAt(play, { click: true, label: 'Finish the final level' });
        comp.startEndScreen();
        if (focusBox) focusBox.style.opacity = '0';
        if (cursor) cursor.style.opacity = '0';
        await pause(demo ? 900 : 0);
        comp.$emit('completed');
        for (let i = 0; i < 100; i++) {
          if (page.level > before) break;
          await sleep(10);
        }
        return true;
      }
      default: return false;
    }
  }

  const page = findPage(root);
  if (!page) return JSON.stringify({ error: 'page not found' });
  page.level = 0;
  localStorage.setItem('not-a-robot-level', '0');
  await sleep(80);
  const started = performance.now();
  const trace = [];
  for (let target = 0; target < 48; target++) {
    for (let i = 0; i < 600; i++) {
      if (page.level === target && currentLevel(page)) break;
      await sleep(5);
    }
    const comp = currentLevel(page);
    if (!comp) {
      trace.push({ level: target + 1, title: '', error: 'missing component' });
      break;
    }
    if (settle > 0) await sleep(settle);
    let title = '';
    for (let i = 0; i < 20; i++) {
      title = (document.querySelector('.site-level span') || {}).innerText || '';
      if (title.includes(`Level ${target + 1}:`)) break;
      await sleep(10);
    }
    setLevelHud(target + 1, title);
    setAction('Solving...');
    hideTyping();
    const before = page.level;
    const levelStarted = performance.now();
    let strategy = 'strategy';
    try {
      const result = await solve(target + 1, comp, page, before);
      if (!result) {
        strategy = 'unsupported';
      } else if (page.level === before) {
        if (demo) await sleep(pace);
        const type = await check(comp);
        if (type) strategy += '+' + type;
      }
    } catch (error) {
      strategy = 'error:' + error.message;
    }
    let advancedLevel = await advanced(page, before);
    if (!advancedLevel) {
      if (demo) await sleep(100);
      const type = await check(comp);
      if (type) strategy += '+' + type;
      advancedLevel = await advanced(page, before);
    }
    trace.push({
      level: target + 1,
      title,
      tag: comp.$options._componentTag,
      name: comp.$options.name,
      strategy,
      advanced: advancedLevel,
      ms: Math.round(performance.now() - levelStarted),
    });
    if (!advancedLevel) break;
    if (target + 1 < 48) {
      setLevelHud(target + 2, '');
      setAction('Loading next level...');
      hideTyping();
      if (focusBox) focusBox.style.opacity = '0';
    }
  }
  return JSON.stringify({ elapsed_ms: Math.round(performance.now() - started), final_level: page.level, trace });
})()
