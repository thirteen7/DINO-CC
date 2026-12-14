const $ = (id) => document.getElementById(id);
const icon = (name) =>
  `<svg class="icon" aria-hidden="true"><use href="assets/icons.svg#${name}"></use></svg>`;
const fmt = (n) => Number(n).toFixed(2);
const esc = (s) =>
  String(s).replace(
    /[&<>"']/g,
    (c) => ({ '&': '&amp;', '<': '&lt;', '>': '&gt;', '"': '&quot;', "'": '&#39;' })[c]
  );
const saved = (key) => {
  try {
    return localStorage.getItem(key);
  } catch {
    return null;
  }
};
const save = (key, value) => {
  try {
    localStorage.setItem(key, value);
  } catch {}
};
let zh = saved('dino-language') === 'zh';
const t = (en, cn) => (zh ? cn : en);
const names = ['LEVIR-CC', 'WHU-CDC', 'Dubai-CC'];
const keys = ['levir', 'whu', 'dubai'];
const state = { full: false, gap: 0, diag: 0, bench: 0, sub: 0, case: 0, compare: 0, mode: 0 };
let cases, research;
const staticText = [...document.querySelectorAll('[data-zh]')].map((el) => [el, el.textContent]);
const tabGroups = {
  'gap-controls': ['gap', 'Generation–selection gap', '生成与选择的差距'],
  'compare-controls': ['comparison', 'Caption source', '描述来源'],
  'diag-controls': ['diagnostic', 'Reliability audits', '可靠性诊断'],
  'bench-controls': ['bench-view', 'Benchmark tables', '量化结果表'],
  subbench: ['bench-dataset', 'Dataset', '数据集'],
};
function controls(id, labels, selected, change, cls = '') {
  const parent = $(id),
    group = tabGroups[id];
  if (group) {
    const content = $(group[0]);
    labels.forEach((_, i) => {
      const panelId = `${id}-panel-${i}`;
      let panel = $(panelId);
      if (!panel) {
        panel = document.createElement('div');
        panel.id = panelId;
        const anchor = content.closest(`[data-tab-owner="${id}"]`) || content;
        anchor.before(panel);
        panel.dataset.tabOwner = id;
      }
      panel.setAttribute('role', 'tabpanel');
      panel.setAttribute('aria-labelledby', `${id}-tab-${i}`);
      panel.hidden = i !== selected;
      panel.tabIndex = i === selected ? 0 : -1;
      if (i === selected && content.parentElement !== panel) panel.append(content);
    });
    DinoUI.tabs(parent, labels, selected, t(group[1], group[2]), change);
    return;
  }
  parent.replaceChildren();
  labels.forEach((label, i) => {
    const button = document.createElement('button');
    button.type = 'button';
    button.className = cls;
    button.textContent = label;
    button.setAttribute('aria-pressed', i === selected);
    button.onclick = () => {
      change(i);
      parent.children[i].focus({ preventScroll: true });
    };
    parent.append(button);
  });
}
function theme(dark) {
  document.querySelector('meta[name=theme-color]').content = dark ? '#0b0b0d' : '#ffffff';
  document.documentElement.classList.toggle('dark', dark);
  $('theme').innerHTML = icon(dark ? 'sun' : 'moon');
  $('theme').setAttribute('aria-pressed', dark);
  $('theme').setAttribute('aria-label', t('Dark mode', '深色模式'));
}
function renderModes() {
  const images = $('study-images'),
    host = $('hero-compare');
  const split = state.mode === 0,
    side = state.mode === 1;
  controls(
    'modes',
    [t('Slide', '卷帘'), t('Side by side', '并排'), t('Δ Gate', 'Δ 门控')],
    state.mode,
    (i) => {
      state.mode = i;
      renderModes();
    },
    'mode'
  );
  $('modes').setAttribute('aria-label', t('Image comparison', '影像对比方式'));
  $('study-before').hidden = !side;
  images.classList.toggle('side', side);
  images.classList.toggle('full', !!state.full);
  $('view-full').disabled = side;
  $('view-full').setAttribute('aria-pressed', !!state.full || side);
  $('view-full').textContent = side
    ? t('Full images', '完整影像')
    : state.full
      ? t('Focus on change', '聚焦变化')
      : t('View full images', '查看全图');
  $('image-note').textContent =
    state.mode === 2
      ? t(
          'Gold shows where the verifier responds most strongly to changes.',
          '金色标出验证器对变化响应最强的区域。'
        )
      : t('A new road and rows of houses replace woodland.', '原先的林地上出现了道路和成排的住宅。');
  $('scene').dataset.mode = ['split', 'side', 'gate'][state.mode];
  host.hidden = !split;
  if (split)
    DinoUI.compare(
      host,
      ['assets/scene-A.webp', 'assets/scene-B.webp'],
      t('Drag to compare the woodland before and after construction', '拖动对比建设前后的林地'),
      'LEVIR-CC 000449–000460'
    );
  else DinoUI.unmount(host);
  const heat = $('scene').querySelector('.heat');
  if (state.mode === 2 && !heat.hasAttribute('src')) heat.src = heat.dataset.src;
}
$('view-full').onclick = () => {
  state.full = !state.full;
  renderModes();
};

function metrics() {
  const rows = [
    ['LEVIR-CC', '148.29', 'CIDEr-D', '83.80 Sₘ*', t('+9.34 vs CE', '较 CE +9.34')],
    ['WHU-CDC', '163.29', 'CIDEr-D', '93.67 Sₘ*', t('+2.87 vs CE', '较 CE +2.87')],
    ['Dubai-CC', '124.69', 'CIDEr-D', '67.41 Sₘ*', t('+22.04 vs CE', '较 CE +22.04')],
    [
      t('Verifier head', '验证器头'),
      '2.98M',
      t('trainable', '可训练参数'),
      '0.65 ms/pair',
      t('2,823 verified', '2,823 对已校验'),
    ],
  ];
  const host = $('metrics');
  rows.forEach(([name, value, unit, sm, badge], i) => {
    let card = host.children[i];
    if (!card) {
      card = document.createElement('article');
      card.className = 'metric';
      card.innerHTML = `<div class="metrichead"><span></span></div><div class="metricvalue"><strong>${value}</strong><small></small></div><div class="metricfoot"><span class="stat-detail"></span><span class="badge"></span></div>`;
      host.append(card);
      if (!matchMedia('(prefers-reduced-motion: reduce)').matches) {
        const number = card.querySelector('strong');
        number.setAttribute('aria-label', value);
        DinoUI.ticker(number, parseFloat(value), value.endsWith('M') ? 'M' : '');
      }
    }
    card.querySelector('.metrichead span').textContent = name;
    card.querySelector('small').textContent = unit;
    card.querySelector('.badge').textContent = badge;
    card.querySelector('.stat-detail').textContent = sm;
  });
}
function bar(label, value, max, color = '', show = fmt(value)) {
  return `<div class="barrow"><span>${label}</span><div class="track"><i class="${color}" style="width:${(Math.abs(value) / max) * 100}%"></i></div><strong>${show}</strong></div>`;
}
function gap() {
  controls('gap-controls', names, state.gap, (i) => {
    state.gap = i;
    gap();
  });
  const values = [
    [145.96, 146.24, 148.29, 173.43],
    [162.13, 162.4, 163.29, 179.9],
    [117.38, 117.6, 124.69, 188.1],
  ][state.gap];
  $('gap').innerHTML =
    [t('Greedy', '贪心解码'), 'Beam-15 Top-1', 'DINO-CC', 'Beam-15 Oracle']
      .map((label, i) => bar(label, values[i], 200, ['slate', 'slate', '', 'gold'][i]))
      .join('') +
    `<span class="micro">CIDEr-D · β = 0.15 · ${t('Oracle uses test references', 'Oracle 使用测试集参考描述')}</span>`;
}
function miniTable(headers, rows, label) {
  return `<div class="tablewrap" role="region" tabindex="0" aria-label="${label}"><table><thead><tr>${headers.map((h) => `<th scope="col">${h}</th>`).join('')}</tr></thead><tbody>${rows
    .map(
      (row) =>
        `<tr><th scope="row">${row[0]}</th>${row
          .slice(1)
          .map((c) => `<td class="num">${c}</td>`)
          .join('')}</tr>`
    )
    .join('')}</tbody></table></div>`;
}
function verifierStage() {
  const imagePair = ['A', 'B']
    .map(
      (epoch, index) => `
   <div class="vf-tile">
     <img data-src="assets/levirtest_001258-${epoch}.webp" alt="${index ? t('Two houses have appeared beside the road', '路边出现了两栋住宅') : t('Undeveloped lots beside the road', '路边的空地')}">
     <span>${index ? 'T₂' : 'T₁'}</span>
   </div>`
    )
    .join('');
  return `<h3>${t('Train the bi-temporal verifier', '训练双时相验证器')}</h3>
   <figure class="vf-diagram" aria-labelledby="vf-caption">
     <figcaption id="vf-caption">${t('How the verifier scores a caption', '验证器如何为候选句打分')}</figcaption>
     <div class="vf-branches">
       <div class="vf-branch">
         <h4>${icon('image')}${t('Image pair', '双时相影像')}</h4>
         <div class="vf-input vf-pair">${imagePair}</div>
         <span class="vf-down" aria-hidden="true">↓</span>
         <div class="vf-encoder"><strong>DINOv3-SAT</strong><span>${t('16 × 16 patches per image', '每期影像 16 × 16 个图块')}</span></div>
         <div class="vf-gate"><strong>${t('Difference gate', '差异门控')}</strong><span>${t('Weights each patch by change evidence.', '根据变化证据为每个图块加权。')}</span></div>
       </div>
       <div class="vf-branch">
         <h4>${icon('file-text')}${t('Candidate caption', '候选描述')}</h4>
         <blockquote class="vf-input" lang="en">“two houses are built in the residential area”</blockquote>
         <span class="vf-down" aria-hidden="true">↓</span>
         <div class="vf-encoder"><strong>CLIP ViT-B/32</strong><span>${t('One feature vector per token', '每个词元对应一个特征向量')}</span></div>
       </div>
     </div>
     <div class="vf-join" aria-hidden="true"></div>
     <div class="vf-fusion"><strong>${t('Cross-attention', '交叉注意力')}</strong><span>${t('Caption tokens attend to spatial features from the image pair.', '候选句的词元从双时相空间特征中提取相关证据。')}</span></div>
     <span class="vf-down" aria-hidden="true">↓</span>
     <div class="vf-score"><b>s<sub>φ</sub></b><div><strong>${t('Image–caption score', '图文匹配分数')}</strong><span>${t('An MLP combines text and pooled visual evidence.', 'MLP 融合文本特征与汇聚后的视觉证据。')}</span></div></div>
   </figure>`;
}
function checks() {
  const probes = [
    [t('Repetition resistance', '抗重复率'), '≥ 90%'],
    [t('Changed pairs', '变化对抗重复率'), '≥ 85%'],
    [t('Prefix truncation resistance', '抗前缀截断率'), '≥ 90%'],
    [t('Change-state AUROC', '变化状态 AUROC'), '≥ 0.90'],
  ];
  $('checks').innerHTML =
    `<h4>${t('Five-term objective', '五项联合目标')}</h4><div class="formula">ℒ<sub>state</sub> + 0.5ℒ<sub>dir</sub> + 0.5ℒ<sub>cross</sub> + ℒ<sub>list</sub> + 0.4ℒ<sub>degen</sub></div><h4>${t('Pre-RL checks', '强化学习前验证')}</h4><dl>${probes.map(([label, value]) => `<div><dt>${label}</dt><dd>${value}</dd></div>`).join('')}</dl>`;
}
function stage() {
  const host = $('method-flow');
  const oldBeams = host.querySelector('.flow-beams');
  if (oldBeams) DinoUI.unmount(oldBeams);
  const openDetails = [...host.querySelectorAll('details')].map((d) => d.open);
  const steps = [
    {
      title: t('Learn what changed', '学习识别变化'),
      phase: t('Verify', '验证'),
      symbol: 'sφ',
      text: t(
        'The verifier compares each caption with the changes it detects between the two images.',
        '验证器比较前后两张影像，判断候选描述与实际变化是否一致。'
      ),
      output: t('Shared verifier · 2.98M parameters', '共享验证器 · 2.98M 参数'),
    },
    {
      title: t('Reward accurate captions', '奖励准确的描述'),
      phase: t('Reward', '奖励'),
      symbol: 'β = 0.15',
      text: t(
        'The generator learns from visual scores alongside CIDEr-D and BLEU-4, so it can propose better captions.',
        '生成器结合视觉分数、CIDEr-D 和 BLEU-4 学习，提出更符合影像的候选句。'
      ),
      output: t('Updated generator → Beam-15 candidate pool', '更新后的生成器 → Beam-15 候选池'),
    },
    {
      title: t('Check the improvement', '验证适配效果'),
      phase: t('Adapt', '适配'),
      symbol: 'e ∈ {0…5}',
      text: t(
        'Tune the verifier on the new candidate pool. Keep the update only if it improves selection on the validation set.',
        '用新的候选池微调验证器。只有在验证集上选句效果变好时，才采用新权重。'
      ),
      output: 'LEVIR e=1 · WHU e=0 · Dubai e=3',
    },
  ];
  const body = [
    verifierStage(),
    `<h3>${t('Give the generator a bounded visual reward', '给生成器有界视觉奖励')}</h3><div class="formula">r<sub>safe</sub> = tanh((s<sub>φ</sub> − μ<sub>train</sub>) / σ<sub>train</sub>)</div><p>${t('At β = 0.15, the Beam-15 oracle gains CIDEr-D over text-only SCST on all three datasets.', '统一使用 β = 0.15，相较纯文本 SCST，三个数据集的 Beam-15 Oracle CIDEr-D 均有提升。')}</p>${names.map((n, i) => bar(n, [1.34, 3.22, 2.69][i], 4, 'gold', '+' + fmt([1.34, 3.22, 2.69][i]))).join('')}`,
    `<h3>${t('Let validation select the epoch', '用验证集选择适配轮次')}</h3><div class="formula">e ∈ {0, …, 5} · J = CIDEr-D + 2 BLEU-4</div>${miniTable(
      [t('Dataset', '数据集'), t('Train pairs', '训练对数'), 'ΔJᵥₐₗ', 'e'],
      names.map((n, i) => [n, ['6,815', '5,947', '300'][i], ['+1.13', '−0.06', '+11.47'][i], [1, 0, 3][i]]),
      'Validation gate'
    )}<p>${t('WHU retains the original verifier. Dubai recovers +7.50 CIDEr-D after three epochs.', 'WHU 保留原验证器。Dubai 经过三轮适配后提升 7.50 CIDEr-D。')}</p>`,
  ];
  host.innerHTML = `<figure class="pipeline" aria-labelledby="pipeline-title">
  <figcaption class="sr" id="pipeline-title">${t('From paired images to a change caption', '从双时相影像到变化描述')}</figcaption>
  <div class="flow-label">${t('Training', '训练')}</div>
  <ol class="flow-training">${steps
    .map(
      (
        step,
        i
      ) => `<li class="flow-node">${i ? '<i class="flow-in" aria-hidden="true"></i>' : ''}${i < 2 ? '<i class="flow-out" aria-hidden="true"></i>' : ''}
   <div class="flow-phase"><span>${icon(['scan-eye', 'binary', 'layers'][i])} ${step.phase}</span><b>${step.symbol}</b></div><h4>${step.title}</h4><p>${step.text}</p><div class="flow-output">${step.output}</div></li>`
    )
    .join('')}</ol>
  <div class="flow-beams" aria-hidden="true"></div>
  <div class="flow-label">${t('Inference · validation-locked weights', '推理 · 使用验证集锁定的权重')}</div>
  <div class="flow-inference"><div class="flow-example"><div class="flow-images">${['A', 'B'].map((epoch, i) => `<div><img loading="lazy" src="assets/levirtest_001258-${epoch}.webp" alt="LEVIR-CC 001258 ${i ? 'T₂' : 'T₁'}"><span>${i ? 'T₂' : 'T₁'}</span></div>`).join('')}</div><small>LEVIR-CC · 001258</small></div>
   <span class="flow-arrow" aria-hidden="true">→</span><div><strong>${t('15 candidates', '15 条候选描述')}</strong><p>${t('Greedy decoding', '贪心解码') + ' · “the scene is the same as before”'}</p></div>
   <span class="flow-arrow" aria-hidden="true">→</span><div><strong>${t('Check against images', '结合影像重排')}</strong><p class="flow-math">log p + αs<sub>φ′</sub> − γ|c|</p></div>
   <span class="flow-arrow" aria-hidden="true">→</span><div class="flow-result"><strong>${t('DINO-CC · Candidate 4 selected', 'DINO-CC · 选中候选句 4')}</strong><blockquote lang="en">“two houses are built in the residential area”</blockquote></div></div>
 </figure><div class="flow-details">${body.map((detail, i) => `<details><summary>${steps[i].phase} · ${[t('Inside the verifier', '验证器结构'), t('Reward calculation', '奖励计算'), t('Epoch selection', '轮次选择')][i]}</summary>${detail}</details>`).join('')}</div>`;
  const verifierDrawer = host.querySelector('.flow-details details');
  verifierDrawer.addEventListener('toggle', () => {
    if (!verifierDrawer.open) return;
    verifierDrawer.querySelectorAll('img[data-src]:not([src])').forEach((img) => {
      img.src = img.dataset.src;
    });
  });
  host.querySelectorAll('details').forEach((d, i) => (d.open = !!openDetails[i]));
  if (!matchMedia('(prefers-reduced-motion: reduce)').matches)
    DinoUI.flowBeams(host.querySelector('.flow-beams'), host.querySelector('.pipeline'));
}
const caseTitles = [
  ['Two new houses', '两栋新增住宅'],
  ['Construction site', '施工现场'],
  ['A roof at the edge', '边缘新增屋顶'],
  ['Unchanged corridor', '道路未变'],
  ['Missed small building', '漏检小建筑'],
  ['Corner building', '角落新增建筑'],
  ['Desert road', '沙漠公路'],
];
// Phrases describe the annotated scenes. Color only the phrases supported or contradicted by the image pair.
const evidence = [
  ['two houses are built', 'houses are built', 'the same as before'],
  ['some buildings are built', 'trees are removed', 'mansions are constructed'],
  ['a house appears', 'villa appears', 'the same as before'],
  ['remains the same', 'road has been edified', 'road was built'],
  ['house has been built', 'the same as before'],
  ['building appears', 'house appears', 'the same as before'],
  ['vertical road', 'road was built'],
];
function highlight(text) {
  let html = esc(text);
  for (const phrase of evidence[state.case]) {
    if (!html.includes(phrase)) continue;
    const conflict = phrase === 'the same as before' || (state.case === 3 && phrase.includes('road'));
    html = html.replace(phrase, `<span class="${conflict ? 'conflict' : 'supported'}">${phrase}</span>`);
    break;
  }
  return html;
}
function comparison() {
  controls(
    'compare-controls',
    [t('Ground truth', '参考描述'), 'RSCaMa (CE)', 'SCST (β=0)', 'DINO-CC'],
    state.compare,
    (i) => {
      state.compare = i;
      comparison();
    }
  );
  const c = cases[state.case];
  const refs = c.refs.map((x) => `<li>${highlight(x)}</li>`).join('');
  $('comparison').innerHTML =
    state.compare === 0
      ? `${highlight(c.refs[0])}<details><summary>${t('All references', '所有参考描述')} (${c.refs.length})</summary><ul>${refs}</ul></details>`
      : highlight([null, c.ce, c.scst, c.pool[c.locked][0]][state.compare]);
}
function ranking(animate = false) {
  const c = cases[state.case],
    a = Number($('alpha').value),
    g = Number($('gamma').value);
  $('av').textContent = a.toFixed(2);
  $('gv').textContent = g.toFixed(3).replace(/0$/, '');
  const ordered = c.pool
    .map(([text, logp, v], i) => ({ i, text, score: logp + a * v - g * text.trim().split(/\s+/).length }))
    .sort((x, y) => y.score - x.score || x.i - y.i);
  const winner = ordered[0];
  $('selected').innerHTML = highlight(winner.text);
  $('lock-label').textContent =
    `${t('Candidate', '候选句')} #${winner.i + 1} · ${winner.i === c.locked ? t('matches the paper', '与论文结果一致') : t('differs from the paper', '与论文结果不同')}`;
  const off = a === 0 && g === 0,
    locked = a === c.alpha && g === c.gamma;
  $('generator').setAttribute('aria-pressed', off);
  $('reset').setAttribute('aria-pressed', locked);
  $('reason').textContent =
    state.case === 4
      ? t(
          'The references describe a new building. DINO-CC misses it in this example.',
          '人工参考指出出现了一栋新建筑。DINO-CC 漏掉了它。'
        )
      : off
        ? t(
            'Only the generator’s score counts. Turn on image verification to compare.',
            '当前只按生成概率排序。打开影像验证，比较两次选句。'
          )
        : winner.text === c.pool[0][0]
          ? t('The generator’s first choice stays on top.', '生成器首选的描述仍排在第一。')
          : t('The generator’s first choice was “', '生成器原先的首选是“') + c.pool[0][0] + '”';
  const list = $('ranking');
  const positions =
    animate && !matchMedia('(prefers-reduced-motion: reduce)').matches
      ? new Map([...list.children].map((el) => [el, el.offsetTop]))
      : null;
  ordered.forEach(({ i, score }) => {
    const row = $('slot-' + i);
    row.querySelector('.score').textContent = score.toFixed(3);
    if (list.moveBefore) list.moveBefore(row, null);
    else list.append(row);
  });
  if (positions)
    for (const [el, old] of positions) {
      const dy = old - el.offsetTop;
      if (dy) el.animate([{ transform: `translateY(${dy}px)` }, { transform: 'none' }], { duration: 135 });
    }
}
let pairWipe = false;
function renderPair() {
  const c = cases[state.case],
    pair = $('pair');
  $('pair-mode').textContent = pairWipe
    ? t('Side by side', '并排查看')
    : t('Compare with slider', '拖动对比');
  $('pair-mode').setAttribute('aria-pressed', pairWipe);
  pair.className = pairWipe ? 'scene' : 'pair';
  if (!pairWipe) {
    DinoUI.unmount(pair);
    $('pair').innerHTML = c.imgs
      .map(
        (src, i) =>
          `<figure><img loading="lazy" src="${src}" alt="${c.id} ${i ? 'T₂' : 'T₁'}"><figcaption>${i ? 'T₂' : 'T₁'}</figcaption></figure>`
      )
      .join('');
    return;
  }
  pair.dataset.mode = 'split';
  DinoUI.compare(pair, c.imgs, t('Compare the two observations', '对比两期影像'), c.id);
}
function renderCase(reset = true) {
  const c = cases[state.case];
  $('case').innerHTML = cases
    .map(
      (item, i) =>
        `<option value="${i}">${names[keys.indexOf(item.dataset)]} · ${t(...caseTitles[i])}</option>`
    )
    .join('');
  $('case').value = state.case;
  $('resolution').textContent = `${c.id} / ${[0.5, 0.075, 30][keys.indexOf(c.dataset)]} m`;
  if (reset) {
    $('alpha').value = c.alpha;
    $('gamma').value = c.gamma;
  }
  renderPair();
  comparison();
  $('ranking').innerHTML = c.pool
    .map(
      ([text], i) =>
        `<li id="slot-${i}"><span class="rank">#${String(i + 1).padStart(2, '0')}</span><span>${esc(text)}</span><span class="score"></span></li>`
    )
    .join('');
  ranking();
}
function diagnostics() {
  $('finding').textContent = [
    t(
      'On LEVIR‑CC, mismatched images lower CIDEr-D by 20.58. On Dubai‑CC, removing visual features lowers it by 7.34.',
      '在 LEVIR-CC 上换成错配影像，CIDEr-D 下降 20.58。在 Dubai-CC 上移除影像特征，分数下降 7.34。'
    ),
    t(
      'Without the degradation loss, resistance to repeated words falls from 97.62% to 73.67% on LEVIR-CC.',
      '去掉退化损失后，LEVIR-CC 上的抗重复率从 97.62% 降到 73.67%。'
    ),
    t(
      'With the same training budget, adapting to the new caption pool adds 3.65 CIDEr-D on Dubai-CC.',
      '训练预算相同时，改用强化学习后的候选池做适配，Dubai-CC 得分提高 3.65 CIDEr-D。'
    ),
  ][state.diag];
  controls(
    'diag-controls',
    [
      t('Visual perturbation', '视觉扰动'),
      t('Loss ablation & probes', '损失消融与探针'),
      t('Equal-budget adaptation', '等预算适配'),
    ],
    state.diag,
    (i) => {
      state.diag = i;
      diagnostics();
    }
  );
  const labels = [
    t('Real image', '原始影像'),
    'Beam-15 Top-1',
    t('Temporal swap', '交换时相'),
    t('Zero features', '特征置零'),
    t('Mean features', '平均特征'),
    t('Shuffled · 3 seeds', '随机打乱 · 3 种子'),
  ];
  if (state.diag === 0) {
    $('diagnostic').innerHTML =
      `<p>${t('Change in CIDEr-D relative to ordered, real images. Candidates and fusion weights stay fixed.', '固定候选池和融合权重，比较各扰动相对真实有序影像的 CIDEr-D 变化。')}</p><p><small>${t('Table VIIa reports this audit for LEVIR-CC and Dubai-CC only. WHU-CDC perturbation scores are unreported.', '论文表 VIIa 仅报告 LEVIR-CC 和 Dubai-CC 的视觉扰动结果，未报告 WHU-CDC 的这项指标。')}</small></p><div class="diagcols">${[
        [0, -2.05, -5.34, -4.82, -5.08, -20.58],
        [0, -7.09, -6.1, -7.34, -2.81, -0.95],
      ]
        .map(
          (r, d) =>
            `<div><h3>${d ? 'Dubai-CC' : 'LEVIR-CC'}</h3>${r.map((v, i) => bar(labels[i], v, 22, 'red', (v > 0 ? '+' : '') + fmt(v))).join('')}<small>${t('Shuffled SD', '打乱标准差')} ± ${d ? '1.98' : '1.20'}</small></div>`
        )
        .join('')}</div>`;
    return;
  }
  if (state.diag === 1) {
    $('diagnostic').innerHTML =
      `<div class="diagcols"><div><h3>${t('Repetition resistance', '抗重复率')} · LEVIR-CC</h3>${miniTable(
        [t('Objective', '训练目标'), t('Overall', '总体'), t('Changed', '变化对')],
        [
          [t('All five terms', '五项联合目标'), '97.62%', '95.40%'],
          ['− ℒdegen', '73.67%', '50.47%'],
        ],
        'Table VIII'
      )}<p>${t('Dubai passes 2 of 4 probes in the main setting. Prefix truncation reaches 40.00% and state AUROC reaches 0.8433.', '主实验中 Dubai 通过四项探针中的两项，抗截断率为 40.00%，变化状态 AUROC 为 0.8433。')}</p></div><div><h3>Dubai-CC · ${t('low-resource diagnostics', '低资源诊断')}</h3>${miniTable(
        [t('Training variant', '训练配置'), t('Probes', '通过探针'), 'CIDEr-D'],
        [
          [t('Default', '默认'), '2/4', '124.69'],
          [t('Probe-complete', '探针达标'), '4/4', '120.80'],
          [t('Short-sample clipping', '短样本裁剪'), '2/4', '121.93'],
          [t('Both interventions', '两者结合'), '4/4', '126.94'],
        ],
        'Dubai diagnostics'
      )}</div></div>`;
    return;
  }
  $('diagnostic').innerHTML =
    `<h3>${t('Adaptation on the RL candidate pool', '基于 RL 候选池的适配')}</h3><p>${t('Matched fusion weights and epoch budgets. Differences are computed before rounding.', '两组使用相同融合权重和训练轮数，差值按舍入前结果计算。')} · ${t('Table VIIb', '表 VIIb')}</p>${miniTable(
      [t('Dataset', '数据集'), 'e', 'α / γ', 'CE-pool', 'RL-pool', 'Δ CIDEr-D'],
      [
        ['LEVIR-CC', '1', '5 / 0.10', '148.21', '148.29', '+0.08'],
        ['Dubai-CC', '3', '3 / 0.00', '121.05', '124.69', '+3.65'],
      ],
      'Equal-budget adaptation'
    )}`;
}
const groups = {
  'Token-level': ['Token-level supervision', '词级监督'],
  MLLM: ['Multimodal LLM', '多模态大模型'],
  'Pixel-mask': ['Pixel-mask supervision', '像素掩膜监督'],
  'Predicted masks': ['Predicted mask input', '预测掩膜输入'],
  'Text-only RL': ['Text-only RL', '纯文本强化学习'],
  Ours: ['DINO-CC', '本文方法'],
};
const ablationNames = [
  ['CE · greedy', 'CE · 贪心'],
  ['CE · beam Top-1', 'CE · 波束 Top-1'],
  ['CE + verifier', 'CE + 验证器'],
  ['Text-only SCST · greedy', '纯文本 SCST · 贪心'],
  ['Online reward · greedy', '在线奖励 · 贪心'],
  ['Unadapted reranking', '未适配重排'],
  ['Val-gated reranking', '验证集门控重排'],
];
function sortTable(button) {
  const th = button.closest('th'),
    table = th.closest('table'),
    idx = th.cellIndex,
    asc = th.getAttribute('aria-sort') !== 'ascending';
  for (const cell of table.tHead.rows[0].cells) cell.removeAttribute('aria-sort');
  th.setAttribute('aria-sort', asc ? 'ascending' : 'descending');
  for (const body of table.tBodies) {
    const rows = [...body.querySelectorAll('tr:not(.group)')];
    rows.sort((a, b) => {
      const left = a.cells[idx].dataset.value,
        right = b.cells[idx].dataset.value;
      if (left === '') return right === '' ? 0 : 1;
      if (right === '') return -1;
      return (Number(left) - Number(right)) * (asc ? 1 : -1);
    });
    for (const row of rows) {
      if (body.moveBefore) body.moveBefore(row, null);
      else body.append(row);
    }
  }
  $('status').textContent = `${button.textContent} ${asc ? t('ascending', '升序') : t('descending', '降序')}`;
}
function benchmarkSummary(rows, base, dataset) {
  const ours = rows.find((row) => row.name === 'DINO-CC').numbers[0];
  const comparisons = rows
    .filter((row) => /^(RSCaMa \(CE\)|D3SN|MTH-Net|DS-BiCA-Net)/.test(row.name))
    .sort((a, b) => b.numbers[0] - a.numbers[0]);
  DinoUI.performanceCard(
    $('bench-summary'),
    dataset,
    ours,
    base,
    comparisons.map((row) => ({ name: row.name, value: row.numbers[0] })),
    t('vs CE', '较 CE')
  );
}
function benchmarks() {
  const advanced = state.bench > 2,
    ds = advanced ? state.sub : state.bench;
  controls(
    'bench-controls',
    [...names, t('Progressive ablation', '渐进消融'), t('β sensitivity', 'β 敏感性')],
    state.bench,
    (i) => {
      state.bench = i;
      benchmarks();
    }
  );
  if (advanced)
    controls('subbench', names, state.sub, (i) => {
      state.sub = i;
      benchmarks();
    });
  else {
    DinoUI.unmount($('subbench'));
    $('subbench').replaceChildren();
    $('subbench').removeAttribute('role');
    const content = $('bench-dataset');
    $('subbench').after(content);
    document.querySelectorAll('[data-tab-owner="subbench"]').forEach((panel) => panel.remove());
  }
  const key = keys[ds],
    data = research.tables,
    base = data[key].find((row) => row[0] === 'RSCaMa (CE)')[8];
  let rows,
    headers,
    groupsOn = !advanced;
  if (!advanced) {
    headers = [
      t('Method', '方法'),
      'CIDEr-D',
      'BLEU-4',
      'Sₘ*',
      'BLEU-1',
      'BLEU-2',
      'BLEU-3',
      'METEOR',
      'ROUGE-L',
      'Δ CE',
    ];
    rows = data[key].map(([name, group, b1, b2, b3, b4, m, r, c, s]) => ({
      name,
      group,
      numbers: [c, b4, s, b1, b2, b3, m, r, c - base],
    }));
  } else if (state.bench === 3) {
    headers = [t('Configuration', '配置'), 'CIDEr-D', 'BLEU-4', 'Sₘ*', 'Δ CE'];
    rows = data.ablation.map((r, i) => ({
      name: t(...ablationNames[i]),
      group: '',
      numbers: [...r[ds], r[ds][0] - base],
    }));
  } else {
    headers = ['β', 'CIDEr-D', 'BLEU-4', 'Sₘ*', 'METEOR', 'ROUGE-L', 'Δ CE'];
    rows = data.beta
      .slice(ds * 3, ds * 3 + 3)
      .map(([b, b4, m, r, c, s]) => ({ name: fmt(b), group: '', numbers: [c, b4, s, m, r, c - base] }));
  }
  if (advanced && $('full-table').dataset.advanced !== 'true') $('full-table').open = true;
  else if ($('full-table').dataset.advanced === 'true') $('full-table').open = false;
  $('full-table').dataset.advanced = String(advanced);
  $('table-toggle').textContent =
    t('Full results', '完整数据') +
    ' · ' +
    t('Table', '表') +
    ' ' +
    ['I', 'II', 'III', 'IV', 'V'][state.bench] +
    ' · ' +
    names[ds];
  if (advanced) DinoUI.unmount($('bench-summary'));
  else benchmarkSummary(rows, base, names[ds]);
  const maxima = headers.slice(1).map((_, i) => Math.max(...rows.map((r) => r.numbers[i] ?? -Infinity)));
  const caption = `${t('Table', '表')} ${['I', 'II', 'III', 'IV', 'V'][state.bench]} · ${names[ds]} · ${t('test split', '测试集')}`;
  function rowHTML({ name, numbers }) {
    const own =
      name === 'DINO-CC' ||
      (state.bench === 3 && name === t(...ablationNames[6])) ||
      (state.bench === 4 && name === '0.15');
    return `<tr class="${own ? 'ours' : ''}"><th scope="row">${esc(name)}</th>${numbers.map((v, i) => `<td class="num ${v === maxima[i] ? 'best' : ''}" data-value="${v ?? ''}">${v === null ? '—' : (i === numbers.length - 1 && v > 0 ? '+' : '') + fmt(v)}</td>`).join('')}</tr>`;
  }
  const bodies = groupsOn
    ? Object.entries(groups)
        .filter(([key]) => rows.some((r) => r.group === key))
        .map(
          ([key, labs]) =>
            `<tbody><tr class="group"><th colspan="${headers.length}" scope="rowgroup">${t(...labs)}</th></tr>${rows
              .filter((r) => r.group === key)
              .map(rowHTML)
              .join('')}</tbody>`
        )
        .join('')
    : `<tbody>${rows.map(rowHTML).join('')}</tbody>`;
  $('results').innerHTML =
    `<table id="bench-table"><caption id="bench-caption">${caption} · Δ CE = Δ CIDEr-D</caption><thead><tr>${headers.map((h, i) => (i ? `<th scope="col"><button type="button" commandfor="bench-table" command="--sort" aria-description="${t('Sort within supervision group', '在监督范式内排序')}">${h} <span aria-hidden="true">↕</span></button></th>` : `<th scope="col">${h}</th>`)).join('')}</tr></thead>${bodies}</table>`;
  if ('commandForElement' in HTMLButtonElement.prototype)
    $('bench-table').addEventListener('command', (e) => {
      if (e.command === '--sort') sortTable(e.source);
    });
  else
    $('bench-table')
      .querySelectorAll('button')
      .forEach((b) => (b.onclick = () => sortTable(b)));
}
function artifacts() {
  const shares = [42.4, 43.1, 13.6, 0.9],
    cols = ['#4267bf', '#7f9bcc', '#aebed1', 'var(--gold)'];
  $('latency').innerHTML =
    `<div class="stack">${shares.map((v, i) => `<div style="width:${v}%;background:${cols[i]}"></div>`).join('')}</div>` +
    ['DINOv3-SAT', 'RSCaMa', 'CLIP Text', t('Verifier head', '验证器头')]
      .map(
        (n, i) =>
          `<div class="legend"><span><b style="background:${cols[i]}"></b>${n}</span><strong>${shares[i]}%</strong></div>`
      )
      .join('');
  const fields = [t('Dataset', '数据集'), t('Checkpoint', '权重文件'), 'MiB', t('Epoch', '轮次'), 'SHA-256'];
  $('weight-table').innerHTML =
    `<table><thead><tr>${fields.map((f) => `<th scope="col">${f}</th>`).join('')}</tr></thead><tbody>${research.weights.map((w) => `<tr><th scope="row">${names[keys.indexOf(w.dataset)]}</th><td><a href="https://huggingface.co/logonod/DINO-CC/blob/main/${w.file}">${w.file.split('/').pop()} ↗</a></td><td class="num">${fmt(w.bytes / 1048576)}</td><td class="num">${w.epoch}${w.epoch === 0 ? t(' · val-gated', ' · 验证门控') : ''}</td><td><span class="checksum" title="${w.sha256}">✓ ${w.sha256.slice(0, 12)}…</span></td></tr>`).join('')}</tbody></table>`;
}
function translate() {
  document.documentElement.lang = zh ? 'zh-CN' : 'en';
  for (const [el, en] of staticText) el.textContent = zh ? el.dataset.zh : en;
  $('language').setAttribute('aria-label', zh ? 'Switch to English' : '切换到中文');
  $('menu').setAttribute('aria-label', t('Navigation menu', '导航菜单'));
  $('case').setAttribute('aria-label', t('Test scene', '测试样例'));
  $('ranking').setAttribute('aria-label', t('Ranked candidates', '候选句排名'));
  $('weight-table').setAttribute('aria-label', t('Model checkpoints', '模型权重'));
  theme(document.documentElement.classList.contains('dark'));
  metrics();
  renderModes();
  gap();
  stage();
  checks();
  diagnostics();
  if (cases && research) {
    renderCase(false);
    benchmarks();
    artifacts();
  }
}
async function copy(id, b) {
  const text = $(id).textContent;
  try {
    if (!navigator.clipboard) throw Error();
    await navigator.clipboard.writeText(text);
  } catch {
    const box = document.createElement('textarea');
    box.value = text;
    document.body.append(box);
    box.select();
    const copied = document.execCommand('copy');
    box.remove();
    b.focus();
    if (!copied) {
      const range = document.createRange();
      range.selectNodeContents($(id));
      getSelection().removeAllRanges();
      getSelection().addRange(range);
      $('status').textContent = t('Text selected. Use the copy shortcut.', '文本已选中，请使用复制快捷键。');
      return;
    }
  }
  b.querySelector('span').textContent = t('Copied', '已复制');
  $('status').textContent = t('Copied to clipboard', '已复制到剪贴板');
  setTimeout(() => {
    const span = b.querySelector('span');
    span.textContent = zh ? span.dataset.zh : staticText.find(([el]) => el === span)[1];
  }, 1500);
}
async function start() {
  if (matchMedia('(hover:hover) and (prefers-reduced-motion:no-preference)').matches)
    DinoUI.glow($('method-glow'));
  document.querySelectorAll('[data-icon]').forEach((el) => (el.outerHTML = icon(el.dataset.icon)));
  theme(saved('dino-theme') === 'dark');
  translate();
  $('theme').onclick = () => {
    const dark = !document.documentElement.classList.contains('dark');
    theme(dark);
    save('dino-theme', dark ? 'dark' : 'light');
  };
  $('language').onclick = () => {
    zh = !zh;
    save('dino-language', zh ? 'zh' : 'en');
    translate();
  };
  $('menu').onclick = () => {
    $('menu').setAttribute('aria-expanded', $('nav').classList.toggle('open'));
  };
  $('nav').onclick = () => {
    $('nav').classList.remove('open');
    $('menu').setAttribute('aria-expanded', 'false');
  };
  document.querySelectorAll('[data-copy]').forEach((b) => (b.onclick = () => copy(b.dataset.copy, b)));
  document.addEventListener('keydown', (e) => {
    if (e.key === 'Escape' && $('nav').classList.contains('open')) {
      $('menu').click();
      $('menu').focus();
    }
  });
  document.addEventListener('click', (e) => {
    if (!e.target.closest('header') && $('nav').classList.contains('open')) $('menu').click();
  });
  document.querySelector('.resources a[href="#weights"]').addEventListener('click', () => {
    $('weights').open = true;
  });
  const nav = [...$('nav').querySelectorAll('a')];
  let lastSection;
  function mark() {
    let current = nav[0];
    for (const a of nav) {
      if (document.querySelector(a.hash).getBoundingClientRect().top <= window.innerHeight * 0.4) current = a;
    }
    if (lastSection === current) return;
    lastSection = current;
    for (const a of nav) {
      a.classList.toggle('active', a === current);
      if (a === current) a.setAttribute('aria-current', 'location');
      else a.removeAttribute('aria-current');
    }
  }
  addEventListener('scroll', mark, { passive: true });
  mark();
  try {
    [cases, research] = await Promise.all(
      ['cases.json', 'research.json'].map(async (url) => {
        const res = await fetch(url);
        if (!res.ok) throw Error(url);
        return res.json();
      })
    );
    renderCase();
    benchmarks();
    artifacts();
    metrics();
    $('pair-mode').onclick = () => {
      pairWipe = !pairWipe;
      renderPair();
    };
    $('case').onchange = (e) => {
      state.case = Number(e.target.value);
      renderCase();
    };
    for (const id of ['alpha', 'gamma']) {
      $(id).oninput = () => ranking(true);
      $(id).onchange = () => ($('status').textContent = $('lock-label').textContent);
    }
    $('reset').onclick = () => {
      $('alpha').value = cases[state.case].alpha;
      $('gamma').value = cases[state.case].gamma;
      ranking(true);
    };
    $('generator').onclick = () => {
      $('alpha').value = 0;
      $('gamma').value = 0;
      ranking(true);
    };
    if (location.hash === '#weights') $('weights').open = true;
    if (location.hash) {
      document.getElementById(location.hash.slice(1))?.scrollIntoView({ behavior: 'instant' });
    }
  } catch (err) {
    $('explorer').querySelector('.panel').textContent = t(
      'The archive could not load. Open this page over HTTP and refresh.',
      '无法加载归档数据，请通过 HTTP 打开并刷新页面。'
    );
    console.error(err);
  }
}
start();
