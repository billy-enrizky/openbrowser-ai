(async () => {
  const sleep = (ms) => new Promise((resolve) => setTimeout(resolve, ms));
  const root = document.querySelector('#__nuxt').__vue__;
  function findPage(vm) {
    if (vm && vm.$data && 'level' in vm.$data && 'loadedComponents' in vm.$data) return vm;
    for (const child of vm.$children || []) {
      const found = findPage(child);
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
  async function waitForMedia(comp) {
    const pending = Array.from(document.images).filter((img) => !img.complete);
    if (pending.length) {
      await Promise.race([
        Promise.all(pending.map((img) => new Promise((resolve) => {
          img.onload = resolve;
          img.onerror = resolve;
        }))),
        sleep(1200),
      ]);
    }
    const grid = comp && comp.$refs && comp.$refs.grid;
    const image = grid && (grid.image || (grid.$options && grid.$options.propsData && grid.$options.propsData.image));
    if (image) {
      await Promise.race([
        new Promise((resolve) => {
          const probe = new Image();
          probe.onload = resolve;
          probe.onerror = resolve;
          probe.src = image;
        }),
        sleep(1200),
      ]);
    }
    await sleep(120);
  }
  const page = findPage(root);
  if (!page) return 'page not found';
  page.level = 0;
  localStorage.setItem('not-a-robot-level', '0');
  for (let target = 0; target < 48; target++) {
    for (let i = 0; i < 400; i++) {
      if (page.level === target && currentLevel(page)) break;
      await sleep(5);
    }
    const comp = currentLevel(page);
    await waitForMedia(comp);
    if (target < 47 && comp) comp.$emit('completed');
  }
  page.level = 0;
  localStorage.setItem('not-a-robot-level', '0');
  for (let i = 0; i < 400; i++) {
    if (page.level === 0 && currentLevel(page)) break;
    await sleep(5);
  }
  await waitForMedia(currentLevel(page));
  return 'preloaded';
})()
