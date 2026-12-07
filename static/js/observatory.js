import { PaperManifold3D } from '/static/js/manifold3d.js';

const els = {
  corpusPill: document.getElementById('corpusPill'),
  kpiPapers: document.getElementById('kpiPapers'),
  kpiDedup: document.getElementById('kpiDedup'),
  kpiVocab: document.getElementById('kpiVocab'),
  kpiSvd: document.getElementById('kpiSvd'),
  kpiVar: document.getElementById('kpiVar'),
  kpiWords: document.getElementById('kpiWords'),
  ragForm: document.getElementById('ragForm'),
  queryInput: document.getElementById('queryInput'),
  termSelect: document.getElementById('termSelect'),
  alphaSelect: document.getElementById('alphaSelect'),
  synthesisBox: document.getElementById('synthesisBox'),
  evidenceList: document.getElementById('evidenceList'),
  topScoreBadge: document.getElementById('topScoreBadge'),
  manifoldHover: document.getElementById('manifoldHover'),
  themeBtn: document.getElementById('themeBtn'),
};

let manifold3d = null;
let termChart = null;
let scoreChart = null;

function esc(s) {
  return String(s ?? '').replaceAll('&', '&amp;').replaceAll('<', '&lt;').replaceAll('>', '&gt;');
}

async function init() {
  manifold3d = new PaperManifold3D(
    document.getElementById('manifoldStage'),
    (paperId) => focusPaperCard(paperId),
    (msg) => { els.manifoldHover.textContent = msg; }
  );

  const [metrics, sample] = await Promise.all([
    fetch('/api/metrics').then((r) => r.json()),
    fetch('/api/manifold').then((r) => r.json()),
  ]);

  renderMetrics(metrics);
  manifold3d.setBackgroundPoints(sample);
  bindEvents();
  await runQuery();
}

function renderMetrics(m) {
  els.corpusPill.textContent = `${m.unique_papers.toLocaleString()} real arXiv papers`;
  els.kpiPapers.textContent = m.unique_papers.toLocaleString();
  els.kpiDedup.textContent = `${m.raw_rows.toLocaleString()} raw · ${m.duplicates_removed.toLocaleString()} deduped`;
  els.kpiVocab.textContent = m.vocab_size.toLocaleString();
  els.kpiSvd.textContent = `${m.svd_dims}D`;
  els.kpiVar.textContent = `${(m.explained_variance_ratio_sum * 100).toFixed(1)}% variance captured`;
  els.kpiWords.textContent = `${m.median_abstract_words}`;

  (m.top_primary_terms || []).forEach((item) => {
    const opt = document.createElement('option');
    opt.value = item.term;
    opt.textContent = `${item.term} (${item.count.toLocaleString()})`;
    els.termSelect.appendChild(opt);
  });

  if (termChart) termChart.destroy();
  termChart = new Chart(document.getElementById('termChart'), {
    type: 'bar',
    data: {
      labels: (m.top_primary_terms || []).map((t) => t.term),
      datasets: [{
        label: 'Papers',
        data: (m.top_primary_terms || []).map((t) => t.count),
        backgroundColor: '#8b5cf6',
        borderRadius: 6,
      }],
    },
    options: {
      responsive: true,
      maintainAspectRatio: false,
      plugins: { legend: { display: false } },
      scales: {
        y: { beginAtZero: true, ticks: { color: '#94a3b8' }, grid: { color: 'rgba(148,163,184,0.1)' } },
        x: { ticks: { color: '#94a3b8' }, grid: { display: false } },
      },
    },
  });
}

async function runQuery() {
  const query = els.queryInput.value.trim();
  if (!query) return;
  els.synthesisBox.textContent = 'Retrieving grounded citations…';

  const res = await fetch('/api/query', {
    method: 'POST',
    headers: { 'Content-Type': 'application/json' },
    body: JSON.stringify({
      query,
      top_k: 6,
      alpha: Number(els.alphaSelect.value),
      term_filter: els.termSelect.value,
    }),
  }).then((r) => r.json());

  renderQueryResult(res);
}

function renderQueryResult(res) {
  const cits = res.citations || [];
  els.topScoreBadge.textContent = cits.length ? `Top match ${cits[0].hybrid_score.toFixed(3)}` : '0 matches';

  const formatted = esc(res.synthesis)
    .replace(/\[(\d+)\]/g, '<span class="citation-tag">[$1]</span>')
    .replace(/\n/g, '<br>');
  els.synthesisBox.innerHTML = formatted;

  els.evidenceList.innerHTML = cits.map((c) => `
    <article class="paper-card" data-paper-id="${c.id}">
      <div class="paper-meta">
        <span><span class="citation-tag">[${c.rank}]</span> ${esc(c.primary_term)}</span>
        <span>hybrid ${c.hybrid_score.toFixed(3)} · lex ${c.lexical_score.toFixed(2)} · sem ${c.semantic_score.toFixed(2)}</span>
      </div>
      <div class="paper-title">${esc(c.title)}</div>
      <div class="paper-abstract">${esc(c.summary)}</div>
    </article>
  `).join('');

  els.evidenceList.querySelectorAll('.paper-card').forEach((card) => {
    card.addEventListener('click', () => card.classList.toggle('expanded'));
  });

  manifold3d.highlightQuery(res.query_xyz, cits);
  renderScoreChart(cits);
}

function renderScoreChart(cits) {
  if (scoreChart) scoreChart.destroy();
  scoreChart = new Chart(document.getElementById('scoreChart'), {
    type: 'bar',
    data: {
      labels: cits.map((c) => `[${c.rank}] ${c.primary_term}`),
      datasets: [
        { label: 'Lexical (TF-IDF)', data: cits.map((c) => c.lexical_score), backgroundColor: '#22d3ee', borderRadius: 4 },
        { label: 'Semantic (SVD)', data: cits.map((c) => c.semantic_score), backgroundColor: '#8b5cf6', borderRadius: 4 },
      ],
    },
    options: {
      responsive: true,
      maintainAspectRatio: false,
      scales: {
        y: { beginAtZero: true, max: 1, ticks: { color: '#94a3b8' }, grid: { color: 'rgba(148,163,184,0.1)' } },
        x: { ticks: { color: '#94a3b8' }, grid: { display: false } },
      },
    },
  });
}

function focusPaperCard(paperId) {
  const card = els.evidenceList.querySelector(`[data-paper-id="${paperId}"]`);
  if (card) {
    card.classList.add('expanded', 'active');
    card.scrollIntoView({ behavior: 'smooth', block: 'nearest' });
  }
}

function bindEvents() {
  els.ragForm.addEventListener('submit', (e) => {
    e.preventDefault();
    runQuery();
  });
  els.termSelect.addEventListener('change', runQuery);
  els.alphaSelect.addEventListener('change', runQuery);

  document.querySelectorAll('.chip').forEach((chip) => {
    chip.addEventListener('click', () => {
      els.queryInput.value = chip.dataset.q;
      runQuery();
    });
  });

  els.themeBtn.addEventListener('click', () => {
    const cur = document.documentElement.getAttribute('data-theme');
    document.documentElement.setAttribute('data-theme', cur === 'dark' ? 'light' : 'dark');
  });
}

init();
