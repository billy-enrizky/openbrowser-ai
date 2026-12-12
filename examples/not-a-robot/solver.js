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
  async function setGrid(comp, indexes) {
    const g = grid(comp);
    if (!g || !Array.isArray(g.items)) return false;
    g.items = Array(g.items.length).fill(false);
    for (const index of indexes) {
      if (index >= 0 && index < g.items.length) {
        g.items[index] = true;
        await pause();
      }
    }
    return true;
  }
  async function typeInto(comp, text) {
    const captcha = textCaptcha(comp);
    if (!captcha) return false;
    captcha.answer = '';
    for (const character of String(text)) {
      captcha.answer += character;
      await pause();
    }
    return true;
  }
  function check(comp) {
    const captcha = gridCaptcha(comp);
    if (captcha) { captcha.checkVerify(); return 'grid'; }
    const text = textCaptcha(comp);
    if (text) { text.checkVerify(); return 'text'; }
    return null;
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
      check(comp);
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
      await pause(demo ? 260 : 0);
      captcha.checkVerify();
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
    for (const [index, mark] of line) {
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
      for (const index of comp.activeMoles.slice()) {
        if (comp.whackedMoles.length >= comp.targetScore) break;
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
    fire('mousedown', cx + radius, cy);
    for (let i = 1; i <= 140; i++) {
      const angle = (i / 140) * Math.PI * 2;
      fire('mousemove', cx + Math.cos(angle) * radius, cy + Math.sin(angle) * radius);
      await pause(demo ? 8 : 1);
    }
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
        comp.startDrawing({ clientX: x, clientY: y });
        for (let k = 1; k <= 7; k++) {
          comp.draw({ clientX: x + k * 9, clientY: y + k * 6 });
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
      comp.answer = '';
      for (const character of answer) {
        comp.answer += character;
        await pause();
      }
      await pause(demo ? 140 : 0);
      captcha.checkVerify();
      for (let i = 0; i < 60 && comp.level === stage; i++) await sleep(10);
    }
    comp.selectedColorIndex = [comp.randomColorDiffIndex];
    await pause(demo ? 160 : 0);
    captcha.checkVerify();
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
      for (const pad of comp.targetSequence.slice()) {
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
    for (const cell of comp.grid) {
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
      comp.guess(comp.ballIndex);
      await pause(demo ? 380 : 5);
    }
    return true;
  }

  async function mournRitual(comp) {
    for (const flower of comp.flowers) {
      comp.handleFlowerClick(flower);
      await pause(demo ? 80 : 0);
    }
    comp.flowerX = 200;
    comp.flowerY = 200;
    comp.lightCandle();
    comp.graveZoomed = true;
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
      comp.input = message;
      await comp.sendMessage();
      for (let i = 0; i < 300 && comp.waiting; i++) await sleep(20);
      await pause(demo ? 500 : 10);
    }
  }

  async function solve(level, comp, page, before) {
    switch (level) {
      case 1: {
        const captcha = findByTag(comp, 'Recaptcha');
        if (!captcha) return false;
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
        for (let i = 0; i < comp.rotations.length; i++) {
          let guard = 0;
          while (comp.rotations[i] % 360 !== 0 && guard++ < 4) {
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
        correct.toggleCaptcha();
        if (demo) await sleep(1700); else correct.$emit('completed');
        return true;
      }
      case 15: case 26: case 38: return parkLevel(comp, page, before);
      case 16: return typeInto(comp, comp.captchaText);
      case 17: return perfectCircle(comp);
      case 18:
        comp.stopSignIndex = 35;
        await pause(demo ? 450 : 0);
        return true;
      case 19: return typeInto(comp, comp.letters.map((letter) => letter.letter).join(''));
      case 20: return typeInto(comp, 'a human sees a shape');
      case 21: {
        const recipe = ['diamond', 'diamond', 'diamond', null, 'stick', null, null, 'stick', null];
        for (let i = 0; i < 9; i++) {
          comp.$set(comp.craftingTable.craftingGrid, i, recipe[i] ? { id: recipe[i], count: 1 } : null);
          await pause(demo ? 60 : 0);
        }
        comp.refreshRecipes();
        await pause(demo ? 400 : 0);
        return true;
      }
      case 22: {
        if (!comp.isRoaming) comp.startRoaming();
        for (let i = 0; i < comp.ducks.length; i++) {
          comp.handleDuckClick(i);
          await pause(demo ? 120 : 0);
        }
        return true;
      }
      case 23: {
        const challenge = comp.challenges[comp.currentChallenge];
        const viewer = comp.viewer;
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
        for (let i = 1; i <= 10; i++) {
          comp.balance = start + (goal - start) * i / 10;
          await pause(demo ? 35 : 0);
        }
        return true;
      }
      case 29: return setGrid(comp, comp.answers);
      case 30: {
        const moves = slidingMoves(comp.tiles, comp.gridSize);
        for (const index of moves) {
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
        comp.selectedOrder = Array.from({ length: comp.terms.length }, (_, i) => i)
          .sort((a, b) => comp.terms[a].actual - comp.terms[b].actual);
        await pause(demo ? 450 : 0);
        return true;
      }
      case 35: return cupsGame(comp);
      case 36: {
        const start = comp.score;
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
          comp.confidence = 100;
          await pause(demo ? 140 : 0);
          captcha.checkVerify();
          await pause(demo ? 100 : 5);
        }
        return true;
      }
      case 40: {
        const captcha = textCaptcha(comp);
        if (!captcha) return false;
        for (let length = 1; length <= 5; length++) {
          comp.onChange('x'.repeat(length));
          await pause(demo ? 160 : 0);
        }
        captcha.answer = comp.answer;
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
      case 43:
        comp.snappedKeys = ['base-corner1-leg-top','base-corner2-leg-top','base-corner3-leg-top','base-corner4-leg-top','plank-connect-rod-halfway','plank-connect-rod-top'];
        await pause(demo ? 450 : 0);
        return true;
      case 44: {
        for (let i = 0; i < 150 && !(comp.game && comp.board); i++) await sleep(20);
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
      case 47:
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
      case 48:
        comp.startEndScreen();
        await pause(demo ? 900 : 0);
        comp.$emit('completed');
        return true;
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
    const title = (document.querySelector('.site-level span') || {}).innerText || '';
    if (!comp) {
      trace.push({ level: target + 1, title, error: 'missing component' });
      break;
    }
    if (settle > 0) await sleep(settle);
    const before = page.level;
    const levelStarted = performance.now();
    let strategy = 'strategy';
    try {
      const result = await solve(target + 1, comp, page, before);
      if (!result) {
        strategy = 'unsupported';
      } else if (page.level === before) {
        const type = check(comp);
        if (type) strategy += '+' + type;
      }
    } catch (error) {
      strategy = 'error:' + error.message;
    }
    let advancedLevel = await advanced(page, before);
    if (!advancedLevel) {
      const type = check(comp);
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
    if (pace > 0) await sleep(pace);
  }
  return JSON.stringify({ elapsed_ms: Math.round(performance.now() - started), final_level: page.level, trace });
})()
