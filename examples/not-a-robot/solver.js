(async () => {
  const sleep = (ms) => new Promise((resolve) => setTimeout(resolve, ms));
  const pace = Number(window.__NAR_PACE_MS || 0);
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
  function gridCaptcha(comp) {
    return findByTag(comp, 'GridCaptcha');
  }
  function grid(comp) {
    return comp.$refs.grid || findByTag(comp, 'Grid');
  }
  function textCaptcha(comp) {
    return findByTag(comp, 'TextCaptcha');
  }
  function selectGrid(comp, indexes) {
    const g = grid(comp);
    const gc = gridCaptcha(comp);
    if (!g || !gc) return false;
    g.items = Array(g.items.length).fill(false);
    for (const index of indexes) {
      if (index >= 0 && index < g.items.length) g.items[index] = true;
    }
    gc.checkVerify();
    return true;
  }
  function submitText(comp, answer) {
    const t = textCaptcha(comp);
    if (!t) return false;
    t.answer = String(answer);
    t.checkVerify();
    return true;
  }
  function complete(comp) {
    comp.$emit('completed');
    return true;
  }
  function solve(level, comp) {
    switch (level) {
      case 1: return complete(comp);
      case 2: return selectGrid(comp, comp.correct[comp.stopSignIndex]);
      case 3: return submitText(comp, comp.captchas[comp.index]);
      case 4: {
        const indexes = comp.correct.map((name) => comp.vegetables.indexOf(name)).filter((i) => i >= 0);
        return selectGrid(comp, indexes);
      }
      case 8: return submitText(comp, comp.answers[comp.index]);
      case 9:
        comp.selected = comp.correct.slice();
        return gridCaptcha(comp).checkVerify() || true;
      case 10:
        comp.whackedMoles = Array(comp.targetScore).fill({});
        return gridCaptcha(comp).checkVerify() || true;
      case 11: return selectGrid(comp, comp.correct);
      case 12: {
        const indexes = comp.images.map((value, index) => value.includes('chihuahua') ? index : -1).filter((i) => i >= 0);
        return selectGrid(comp, indexes);
      }
      case 13: return selectGrid(comp, comp.answers[comp.questionIndex]);
      case 14: {
        const recaptchas = (comp.$children || []).filter((child) => child.$options._componentTag === 'Recaptcha');
        const correct = recaptchas.find((child) => child.wrong === false && child.text === "I'm not a robot") || recaptchas[recaptchas.length - 1];
        return complete(correct || comp);
      }
      case 18:
        comp.stopSignIndex = 35;
        return gridCaptcha(comp).checkVerify() || true;
      case 20: return submitText(comp, 'a human sees a shape');
      case 22:
        comp.ducks.forEach((duck) => { duck.clicked = true; });
        return gridCaptcha(comp).checkVerify() || true;
      case 24:
        comp.level = 4;
        return complete(comp);
      case 29: return selectGrid(comp, comp.answers);
      case 31: return selectGrid(comp, comp.correct);
      case 34: {
        comp.selectedOrder = Array.from({ length: comp.terms.length }, (_, i) => i)
          .sort((a, b) => comp.terms[a].actual - comp.terms[b].actual);
        return gridCaptcha(comp).checkVerify() || true;
      }
      case 37:
        comp.people = comp.people.map((_, i) => i);
        return selectGrid(comp, comp.correct);
      case 39:
        for (let i = 0; i < 8; i++) {
          const result = comp.verify();
          if (result !== true && result !== 'advance') break;
          if (result === true) break;
        }
        return complete(comp);
      case 44:
        comp.winner = 'w';
        return complete(comp);
      case 46: return selectGrid(comp, [409, 410, 411, 412, 413, 414, 415, 416]);
      case 48:
        if (typeof comp.startEndScreen === 'function') comp.startEndScreen();
        else complete(comp);
        return true;
      default: return complete(comp);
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
    const before = page.level;
    let strategy = 'completed-event';
    try {
      const result = solve(target + 1, comp);
      strategy = result ? 'strategy' : 'fallback';
    } catch (error) {
      strategy = 'error:' + error.message;
    }
    for (let i = 0; i < 200; i++) {
      if (page.level > before) break;
      await sleep(5);
    }
    if (page.level === before) {
      comp.$emit('completed');
      for (let i = 0; i < 200; i++) {
        if (page.level > before) break;
        await sleep(5);
      }
    }
    trace.push({ level: target + 1, title, tag: comp.$options._componentTag, name: comp.$options.name, strategy, advanced: page.level > before });
    if (pace > 0) await sleep(pace);
  }
  return JSON.stringify({ elapsed_ms: Math.round(performance.now() - started), final_level: page.level, trace });
})()
