(() => {
  'use strict';

  const $ = (id) => document.getElementById(id);

  const MODEL_META = {
    moss: {
      name: 'MOSS SFT',
      tag: '中英通用',
      hint: '支持中文与英文描述',
      defaultSize: [768, 896],
      tiers: [
        { id: 'fast4', label: '极速 4步', steps: 4, cfg: 1, lora: true, spectrum: true, spectrum_mode: null, requiresLora: true, note: '4步 LoRA + Spectrum' },
        { id: 'speed28', label: '快绘 28S', steps: 28, cfg: 3, lora: false, spectrum: true, spectrum_mode: 'speed', enc2bOnly: true, note: '2B · Euler · 预测 13 步' },
        { id: 'safe28', label: '精绘 28S', steps: 28, cfg: 3, lora: false, spectrum: true, spectrum_mode: 'safe', enc2bOnly: true, note: '2B · Euler · 预测 7 步' },
        { id: 'bal16', label: '均衡 16步', steps: 16, cfg: 3, lora: false, spectrum: false, spectrum_mode: null, note: '原生 16 步' },
        { id: 'nat28', label: '原生 28步', steps: 28, cfg: 3, lora: false, spectrum: false, spectrum_mode: null, note: '原生全量 28 步' },
      ],
    },
    anima: {
      name: 'Anima',
      tag: '插画质感',
      hint: '建议英文标签或自然语言',
      defaultSize: [832, 1216],
      tiers: [
        { id: 'speed28', label: '快绘 28S', steps: 28, cfg: 4, spectrum: true, spectrum_mode: 'speed', note: 'Euler / simple · 预测 13 步' },
        { id: 'safe28', label: '精绘 28S', steps: 28, cfg: 4, spectrum: true, spectrum_mode: 'safe', note: 'Euler / simple · 预测 9 步' },
        { id: 'nat28', label: '原生 28步', steps: 28, cfg: 4, spectrum: false, spectrum_mode: null, note: 'Euler / simple · CFG 可调' },
        { id: 'nat20', label: '轻快 20步', steps: 20, cfg: 4, spectrum: false, spectrum_mode: null, note: 'Euler / simple · 20 步' },
        { id: 'nat16', label: '草图 16步', steps: 16, cfg: 4, spectrum: false, spectrum_mode: null, note: 'Euler / simple · 16 步' },
      ],
    },
  };

  const SIZE_PRESETS = [
    [768, 896],
    [832, 1216],
    [1024, 1024],
    [1216, 832],
    [704, 960],
    [512, 512],
  ];

  const STAGE_LABELS = {
    loading: '加载模型权重…',
    encoding: '编码提示词…',
    sampling: '采样生成中…',
    vae: 'VAE 解码中…',
    png: '封装 PNG…',
  };

  const state = {
    health: null,
    models: [],
    encoders: [],
    mossLora: false,
    selectedModel: localStorage.getItem('ld_model') || '',
    selectedEncoder: localStorage.getItem('ld_encoder') || '',
    selectedTier: localStorage.getItem('ld_tier') || '',
    generating: false,
    apiKey: localStorage.getItem('ld_api_key') || '',
    history: [],
    activeId: null,
    pollTimer: null,
  };

  const DB_NAME = 'localdraw-orin-v1';
  const STORE_NAME = 'images';
  const MAX_HISTORY = 40;

  function openDb() {
    return new Promise((resolve) => {
      if (!window.indexedDB) return resolve(null);
      const req = indexedDB.open(DB_NAME, 1);
      req.onupgradeneeded = () => {
        const db = req.result;
        if (!db.objectStoreNames.contains(STORE_NAME)) {
          db.createObjectStore(STORE_NAME, { keyPath: 'id' });
        }
      };
      req.onsuccess = () => resolve(req.result);
      req.onerror = () => resolve(null);
    });
  }

  async function loadHistory() {
    const db = await openDb();
    if (!db) return;
    const rows = await new Promise((resolve) => {
      const tx = db.transaction(STORE_NAME, 'readonly');
      const req = tx.objectStore(STORE_NAME).getAll();
      req.onsuccess = () => resolve(req.result || []);
      req.onerror = () => resolve([]);
    });
    rows.sort((a, b) => b.createdAt - a.createdAt);
    state.history = rows.map((row) => ({
      ...row,
      url: URL.createObjectURL(row.blob),
    }));
    renderHistory();
    if (state.history.length > 0) {
      selectImage(state.history[0].id);
    }
  }

  async function saveHistoryItem(item) {
    state.history.unshift(item);
    while (state.history.length > MAX_HISTORY) {
      const removed = state.history.pop();
      if (removed?.url) URL.revokeObjectURL(removed.url);
      await deleteDbItem(removed.id);
    }
    const db = await openDb();
    if (db) {
      const tx = db.transaction(STORE_NAME, 'readwrite');
      tx.objectStore(STORE_NAME).put({
        id: item.id,
        createdAt: item.createdAt,
        blob: item.blob,
        params: item.params,
        timing: item.timing,
        seed: item.seed,
      });
    }
    renderHistory();
    selectImage(item.id);
  }

  async function deleteDbItem(id) {
    const db = await openDb();
    if (!db) return;
    const tx = db.transaction(STORE_NAME, 'readwrite');
    tx.objectStore(STORE_NAME).delete(id);
  }

  async function clearAllHistory() {
    for (const item of state.history) {
      if (item.url) URL.revokeObjectURL(item.url);
    }
    state.history = [];
    state.activeId = null;
    const db = await openDb();
    if (db) {
      const tx = db.transaction(STORE_NAME, 'readwrite');
      tx.objectStore(STORE_NAME).clear();
    }
    renderHistory();
    renderStage(null);
  }

  function authHeaders(extra = {}) {
    const h = { ...extra };
    if (state.apiKey) h['X-LocalDraw-Key'] = state.apiKey;
    return h;
  }

  async function apiJson(path, body = null) {
    const opts = {
      method: body === null ? 'GET' : 'POST',
      headers: authHeaders(body === null ? {} : { 'Content-Type': 'application/json' }),
    };
    if (body !== null) opts.body = JSON.stringify(body);
    const res = await fetch(path, opts);
    const data = await res.json().catch(() => ({}));
    if (res.status === 401 && data.auth_required) {
      $('btnKey').hidden = false;
      openKeyModal();
      throw Object.assign(new Error(data.error || '需要访问密钥'), { status: 401 });
    }
    if (!res.ok) {
      throw Object.assign(new Error(data.error || `HTTP ${res.status}`), { status: res.status });
    }
    return data;
  }

  function initTheme() {
    const saved = localStorage.getItem('ld_theme');
    if (saved === 'dark') $('app').classList.add('dark');
    $('btnTheme').onclick = () => {
      const dark = $('app').classList.toggle('dark');
      localStorage.setItem('ld_theme', dark ? 'dark' : 'light');
    };
  }

  function openKeyModal() {
    $('keyInput').value = state.apiKey;
    $('keyModal').hidden = false;
    $('keyInput').focus();
  }

  function closeKeyModal() {
    $('keyModal').hidden = true;
  }

  function setStatus(text, isError = false) {
    const el = $('statusMsg');
    el.textContent = text;
    el.classList.toggle('error', isError);
  }

  function availableTiersFor(modelId) {
    const meta = MODEL_META[modelId];
    if (!meta) return [];
    return meta.tiers.filter((t) => {
      if (t.enc2bOnly && state.selectedEncoder !== '2b') return false;
      if (t.requiresLora && !state.mossLora) return false;
      return true;
    });
  }

  function currentTierObj() {
    const tiers = availableTiersFor(state.selectedModel);
    return tiers.find((t) => t.id === state.selectedTier) || tiers[0] || null;
  }

  function renderModels() {
    const container = $('modelChips');
    container.innerHTML = '';
    const list = Object.keys(MODEL_META);
    if (!state.selectedModel || !list.includes(state.selectedModel) || (state.models.length && !state.models.includes(state.selectedModel))) {
      state.selectedModel = state.models[0] || list[0];
    }

    for (const id of list) {
      const meta = MODEL_META[id];
      const installed = state.models.includes(id);
      const btn = document.createElement('button');
      btn.type = 'button';
      btn.className = 'chip' + (id === state.selectedModel ? ' active' : '');
      btn.disabled = !installed || state.generating;
      btn.innerHTML = `<span>${meta.name}</span><small>${installed ? meta.tag : '未安装'}</small>`;
      btn.onclick = () => {
        state.selectedModel = id;
        localStorage.setItem('ld_model', id);
        if (meta.defaultSize) {
          $('widthInput').value = meta.defaultSize[0];
          $('heightInput').value = meta.defaultSize[1];
          updatePixelMeta();
        }
        renderModels();
        renderEncoders();
        renderTiers();
      };
      container.appendChild(btn);
    }

    const activeMeta = MODEL_META[state.selectedModel];
    $('modelHint').textContent = activeMeta ? activeMeta.hint : '';
  }

  function renderEncoders() {
    const isMoss = state.selectedModel === 'moss';
    $('encoderRow').hidden = !isMoss;
    if (!isMoss) return;

    const container = $('encoderChips');
    container.innerHTML = '';
    const choices = ['0.8b', '2b', '9b'];
    if (!state.encoders.includes(state.selectedEncoder)) {
      state.selectedEncoder = state.encoders.includes('2b') ? '2b' : (state.encoders[0] || '0.8b');
    }

    for (const enc of choices) {
      const ok = state.encoders.includes(enc);
      const btn = document.createElement('button');
      btn.type = 'button';
      btn.className = 'chip' + (enc === state.selectedEncoder ? ' active' : '');
      btn.disabled = !ok || state.generating;
      btn.textContent = enc.toUpperCase() + (ok ? '' : ' (缺)');
      btn.onclick = () => {
        state.selectedEncoder = enc;
        localStorage.setItem('ld_encoder', enc);
        renderEncoders();
        renderTiers();
      };
      container.appendChild(btn);
    }
  }

  function renderTiers() {
    const validTiers = availableTiersFor(state.selectedModel);
    const container = $('tierChips');
    container.innerHTML = '';
    if (!validTiers.length) return;

    if (!validTiers.some((t) => t.id === state.selectedTier)) {
      state.selectedTier = validTiers[0].id;
    }

    for (const tier of validTiers) {
      const btn = document.createElement('button');
      btn.type = 'button';
      btn.className = 'chip' + (tier.id === state.selectedTier ? ' active' : '');
      btn.disabled = state.generating;
      btn.textContent = tier.label;
      btn.onclick = () => {
        state.selectedTier = tier.id;
        localStorage.setItem('ld_tier', tier.id);
        applyTierDefaults(tier);
        renderTiers();
      };
      container.appendChild(btn);
    }

    const activeTier = validTiers.find((t) => t.id === state.selectedTier) || validTiers[0];
    applyTierDefaults(activeTier);
  }

  function applyTierDefaults(tier) {
    if (!tier) return;
    $('tierHint').textContent = tier.note || '';

    let defaultCfg = tier.cfg ?? 1;
    if (state.selectedModel === 'moss' && tier.steps > 4 && state.selectedEncoder !== '2b') {
      defaultCfg = 2.5;
    }
    const cfgFixed = state.selectedModel === 'moss';
    $('cfgInput').value = defaultCfg;
    $('cfgInput').disabled = cfgFixed;

    const usesNeg = defaultCfg !== 1;
    $('negHint').textContent = usesNeg ? '' : '（当前 CFG=1，不参与引导）';
  }

  function renderSizePresets() {
    const wrap = $('sizePresets');
    wrap.innerHTML = '';
    const curW = Number($('widthInput').value);
    const curH = Number($('heightInput').value);
    for (const [w, h] of SIZE_PRESETS) {
      const btn = document.createElement('button');
      btn.type = 'button';
      btn.className = 'chip' + (w === curW && h === curH ? ' active' : '');
      btn.textContent = `${w}×${h}`;
      btn.onclick = () => {
        $('widthInput').value = w;
        $('heightInput').value = h;
        updatePixelMeta();
      };
      wrap.appendChild(btn);
    }
  }

  function updatePixelMeta() {
    const w = Number($('widthInput').value) || 0;
    const h = Number($('heightInput').value) || 0;
    const mp = ((w * h) / 1000000).toFixed(2);
    const over = w * h > 1048576;
    $('pixelMeta').textContent = `${w} × ${h} · ${mp} MP${over ? '（超上限）' : ''}`;
    $('pixelMeta').style.color = over ? 'var(--danger)' : '';
    renderSizePresets();
  }

  function updateProgressView(prog) {
    if (!state.generating && !prog) {
      $('progressWrap').hidden = true;
      return;
    }
    $('progressWrap').hidden = false;
    const fill = $('progressFill');
    if (prog && prog.total > 0 && prog.step > 0) {
      fill.classList.remove('indeterminate');
      const pct = Math.min(100, Math.round((prog.step / prog.total) * 100));
      fill.style.width = pct + '%';
      $('progressStage').textContent = STAGE_LABELS[prog.stage] || '采样中…';
      $('progressCount').textContent = `${prog.step} / ${prog.total}${prog.elapsed ? ` · ${prog.elapsed}s` : ''}`;
    } else {
      fill.classList.add('indeterminate');
      fill.style.width = '';
      $('progressStage').textContent = (prog && STAGE_LABELS[prog.stage]) || '正在调度推理进程…';
      $('progressCount').textContent = prog && prog.elapsed ? `${prog.elapsed}s` : '';
    }
  }

  function renderHealth(h) {
    state.health = h;
    const pill = $('connPill');
    pill.className = 'pill';
    if (h.busy) {
      pill.classList.add('busy');
      $('connLabel').textContent = '生成中';
    } else if (h.ready) {
      pill.classList.add('ok');
      $('connLabel').textContent = h.unified_memory ? '板端就绪' : '服务就绪';
    } else {
      pill.classList.add('warn');
      $('connLabel').textContent = '缺少模型';
    }

    if (h.auth_required) $('btnKey').hidden = false;

    const memParts = [];
    if (h.unified_memory) {
      memParts.push(`统一内存 ${h.free_ram_gib} / ${h.total_ram_gib} GiB`);
    } else {
      if (h.free_vram_mib != null) {
        memParts.push(`显存 ${(h.free_vram_mib / 1024).toFixed(1)} GiB`);
      }
      memParts.push(`内存 ${h.free_ram_gib} GiB`);
    }
    $('resMem').textContent = memParts.join(' · ');

    if (h.loaded && h.active_model) {
      const mName = MODEL_META[h.active_model]?.name || h.active_model;
      const encSuffix = h.active_model === 'moss' && h.encoder ? ` (${h.encoder})` : '';
      $('resLoaded').textContent = `常驻: ${mName}${encSuffix}`;
    } else {
      $('resLoaded').textContent = '未加载模型';
    }

    $('btnFree').disabled = !h.loaded || h.busy || state.generating;

    const notice = $('noticeBar');
    if (!h.ready && h.reason) {
      notice.hidden = false;
      const dirHint = h.paths ? `（模型目录: ${h.paths.models_dir}）` : '';
      notice.textContent = `${h.reason} ${dirHint}`;
    } else {
      notice.hidden = true;
    }

    const loraFlag = Boolean(h.moss_lora);
    const changed =
      JSON.stringify(h.models || []) !== JSON.stringify(state.models) ||
      JSON.stringify(h.encoders || []) !== JSON.stringify(state.encoders) ||
      loraFlag !== state.mossLora;
    state.models = h.models || [];
    state.encoders = h.encoders || [];
    state.mossLora = loraFlag;
    if (changed) {
      renderModels();
      renderEncoders();
      renderTiers();
    }

    if (h.busy || state.generating) {
      updateProgressView(h.progress);
    } else {
      updateProgressView(null);
    }

    $('btnGenerate').disabled = state.generating || h.busy || !h.ready;
    $('btnInterrupt').hidden = !(state.generating || h.busy);
  }

  async function pollHealth() {
    try {
      const h = await apiJson('/health');
      renderHealth(h);
    } catch (err) {
      if (err.status === 401) return;
      const pill = $('connPill');
      pill.className = 'pill err';
      $('connLabel').textContent = '服务离线';
      $('btnGenerate').disabled = true;
    }
  }

  function schedulePoll(fast = false) {
    if (state.pollTimer) clearInterval(state.pollTimer);
    state.pollTimer = setInterval(pollHealth, fast ? 600 : 3500);
  }

  function renderStage(item) {
    if (!item) {
      $('emptyState').hidden = false;
      $('stageImage').hidden = true;
      $('canvasOverlay').hidden = true;
      return;
    }
    $('emptyState').hidden = true;
    $('stageImage').hidden = false;
    $('stageImage').src = item.url;
    $('canvasOverlay').hidden = false;
    $('btnDownload').href = item.url;
    $('btnDownload').download = `localdraw_${item.params.model}_${item.seed}.png`;

    const mName = MODEL_META[item.params.model]?.name || item.params.model;
    const total = item.timing?.total != null ? `${Number(item.timing.total).toFixed(1)}s` : '';
    const vae = item.timing?.vae != null ? `VAE ${Number(item.timing.vae).toFixed(1)}s` : '';
    const parts = [
      mName,
      `${item.params.width}×${item.params.height}`,
      `${item.params.steps} 步`,
      total,
      vae,
      `Seed ${item.seed}`,
    ].filter(Boolean);
    $('imageMeta').textContent = parts.join(' · ');
  }

  function selectImage(id) {
    state.activeId = id;
    const item = state.history.find((x) => x.id === id) || null;
    renderStage(item);
    for (const el of $('historyStrip').querySelectorAll('.thumb')) {
      el.classList.toggle('active', el.dataset.id === id);
    }
  }

  function renderHistory() {
    const strip = $('historyStrip');
    $('historyCount').textContent = `(${state.history.length})`;
    $('btnClearHistory').hidden = state.history.length === 0;
    strip.innerHTML = '';
    if (state.history.length === 0) {
      strip.innerHTML = '<div class="history-empty">暂无生成记录（仅保存在当前浏览器）</div>';
      return;
    }
    for (const item of state.history) {
      const btn = document.createElement('button');
      btn.type = 'button';
      btn.className = 'thumb' + (item.id === state.activeId ? ' active' : '');
      btn.dataset.id = item.id;
      btn.title = `${item.params.model} · Seed ${item.seed}`;
      btn.innerHTML = `<img src="${item.url}" alt="历史缩略图"><span class="thumb-del" title="删除">×</span>`;
      btn.onclick = (e) => {
        if (e.target.classList.contains('thumb-del')) {
          e.stopPropagation();
          removeHistoryItem(item.id);
          return;
        }
        selectImage(item.id);
      };
      strip.appendChild(btn);
    }
  }

  async function removeHistoryItem(id) {
    const idx = state.history.findIndex((x) => x.id === id);
    if (idx === -1) return;
    const [removed] = state.history.splice(idx, 1);
    if (removed.url) URL.revokeObjectURL(removed.url);
    await deleteDbItem(id);
    if (state.activeId === id) {
      selectImage(state.history[0]?.id || null);
    }
    renderHistory();
  }

  function buildPayload() {
    const model = state.selectedModel;
    const tier = currentTierObj();
    if (!model || !tier) throw new Error('请先选择可用模型');
    const prompt = $('promptInput').value.trim();
    if (!prompt) throw new Error('请输入画面描述');

    const width = Number($('widthInput').value);
    const height = Number($('heightInput').value);
    const vae_mode = $('vaeSelect').value;

    let seed = -1;
    if ($('seedLock').checked && $('seedInput').value.trim() !== '') {
      seed = Number($('seedInput').value);
    }

    const payload = { model, prompt, width, height, seed, steps: tier.steps, vae_mode };

    if (model === 'moss') {
      payload.encoder = state.selectedEncoder || '0.8b';
      payload.lora = Boolean(tier.lora);
      payload.spectrum = Boolean(tier.spectrum);
      if (tier.spectrum_mode) payload.spectrum_mode = tier.spectrum_mode;
      if (tier.steps > 4) {
        const is2b = payload.encoder === '2b';
        payload.cfg = is2b ? 3 : 2.5;
        payload.sampler = is2b ? 'euler' : 'er_sde';
        payload.negative_prompt = $('negativeInput').value;
      } else {
        payload.cfg = 1;
      }
      return payload;
    }

    // Anima
    payload.spectrum = Boolean(tier.spectrum);
    if (tier.spectrum_mode) payload.spectrum_mode = tier.spectrum_mode;
    payload.cfg = Number($('cfgInput').value);
    payload.sampler = 'euler';
    payload.scheduler = 'simple';
    payload.negative_prompt = $('negativeInput').value;
    return payload;
  }

  async function onSubmit(e) {
    e.preventDefault();
    if (state.generating) return;

    let payload;
    try {
      payload = buildPayload();
    } catch (err) {
      setStatus(err.message, true);
      return;
    }

    state.generating = true;
    setStatus('');
    $('btnGenerate').disabled = true;
    $('btnInterrupt').hidden = false;
    updateProgressView({ stage: 'loading', step: 0, total: payload.steps });
    renderModels();
    renderEncoders();
    renderTiers();
    schedulePoll(true);

    const t0 = performance.now();
    try {
      const res = await fetch('/generate', {
        method: 'POST',
        headers: authHeaders({ 'Content-Type': 'application/json' }),
        body: JSON.stringify(payload),
      });
      if (!res.ok) {
        const errObj = await res.json().catch(() => ({}));
        if (res.status === 401 && errObj.auth_required) {
          openKeyModal();
        }
        throw new Error(errObj.error || `请求失败 (HTTP ${res.status})`);
      }
      const blob = await res.blob();
      const seed = Number(res.headers.get('X-Seed')) || payload.seed;
      let timing = {};
      try {
        timing = JSON.parse(res.headers.get('X-Timing') || '{}');
      } catch {}
      if (!$('seedLock').checked) {
        $('seedInput').value = seed;
      }
      const elapsed = ((performance.now() - t0) / 1000).toFixed(1);
      const item = {
        id: crypto.randomUUID ? crypto.randomUUID() : String(Date.now()),
        createdAt: Date.now(),
        blob,
        url: URL.createObjectURL(blob),
        params: { ...payload, seed },
        timing,
        seed,
      };
      await saveHistoryItem(item);
      setStatus(`完成 · ${elapsed}s（种子 ${seed}）`);
    } catch (err) {
      setStatus(err.message || '生成失败', true);
    } finally {
      state.generating = false;
      updateProgressView(null);
      schedulePoll(false);
      await pollHealth();
      renderModels();
      renderEncoders();
      renderTiers();
    }
  }

  function reuseActiveParams() {
    const item = state.history.find((x) => x.id === state.activeId);
    if (!item) return;
    const p = item.params;
    if (state.models.includes(p.model)) {
      state.selectedModel = p.model;
      localStorage.setItem('ld_model', p.model);
    }
    if (p.encoder && state.encoders.includes(p.encoder)) {
      state.selectedEncoder = p.encoder;
    }
    $('promptInput').value = p.prompt || '';
    $('negativeInput').value = p.negative_prompt || '';
    $('widthInput').value = p.width || 768;
    $('heightInput').value = p.height || 896;
    $('seedInput').value = item.seed;
    $('seedLock').checked = true;
    if (p.vae_mode) $('vaeSelect').value = p.vae_mode;
    renderModels();
    renderEncoders();
    renderTiers();
    updatePixelMeta();
    setStatus('已回填选中作品的参数并锁定种子');
  }

  function init() {
    initTheme();
    renderSizePresets();
    updatePixelMeta();

    $('drawForm').onsubmit = onSubmit;
    $('promptInput').addEventListener('keydown', (e) => {
      if ((e.ctrlKey || e.metaKey) && e.key === 'Enter') {
        e.preventDefault();
        $('drawForm').requestSubmit();
      }
    });

    $('widthInput').oninput = updatePixelMeta;
    $('heightInput').oninput = updatePixelMeta;
    $('btnSwapDim').onclick = () => {
      const w = $('widthInput').value;
      $('widthInput').value = $('heightInput').value;
      $('heightInput').value = w;
      updatePixelMeta();
    };

    $('seedInput').onchange = () => {
      if ($('seedInput').value.trim() !== '') $('seedLock').checked = true;
    };
    $('btnRandSeed').onclick = () => {
      const arr = new Uint32Array(1);
      crypto.getRandomValues(arr);
      $('seedInput').value = arr[0];
    };

    $('btnFree').onclick = async () => {
      try {
        await apiJson('/free', {});
        setStatus('已释放常驻模型');
        await pollHealth();
      } catch (err) {
        setStatus(err.message, true);
      }
    };

    $('btnInterrupt').onclick = async () => {
      try {
        await apiJson('/interrupt', {});
        setStatus('已发送中止指令');
      } catch (err) {
        setStatus(err.message, true);
      }
    };

    $('btnReuse').onclick = reuseActiveParams;
    $('btnClearHistory').onclick = () => {
      if (confirm('确定清空当前浏览器中的会话作品记录？')) clearAllHistory();
    };

    $('stageImage').onclick = () => {
      if (!$('stageImage').src) return;
      $('lightboxImg').src = $('stageImage').src;
      $('lightbox').hidden = false;
    };
    $('btnCloseLightbox').onclick = () => { $('lightbox').hidden = true; };
    $('lightbox').onclick = (e) => {
      if (e.target === $('lightbox')) $('lightbox').hidden = true;
    };

    $('btnKey').onclick = openKeyModal;
    $('btnKeyCancel').onclick = closeKeyModal;
    $('btnKeySave').onclick = () => {
      state.apiKey = $('keyInput').value.trim();
      localStorage.setItem('ld_api_key', state.apiKey);
      closeKeyModal();
      pollHealth();
    };

    document.addEventListener('keydown', (e) => {
      if (e.key === 'Escape') {
        $('lightbox').hidden = true;
        closeKeyModal();
      }
    });

    loadHistory();
    pollHealth();
    schedulePoll(false);
  }

  init();
})();
