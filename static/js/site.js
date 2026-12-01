/* LADS project page: reading route, videos, and the interactive figures.
   Data: window.LADS_DATA (static/data/lads-data.js), exported from the paper's own figure data. */
(() => {
  'use strict';
  const D = window.LADS_DATA;
  const NS = 'http://www.w3.org/2000/svg';
  const css = name => getComputedStyle(document.documentElement).getPropertyValue(name).trim();
  const C = { full: css('--c-full'), part: css('--c-part'), cve: css('--c-cve'), up: css('--c-up'), dn: css('--c-dn'),
              s1: css('--c-s1'), s2: css('--c-s2'), s3: css('--c-s3'), ink: '#111', muted: '#55595c', faint: '#868b8e' };
  const reduceMotion = matchMedia('(prefers-reduced-motion: reduce)').matches;

  // ------------------------------------------------------------------ helpers
  function el(tag, attrs, parent, text) {
    const node = document.createElementNS(NS, tag);
    for (const k in attrs) if (attrs[k] != null) node.setAttribute(k, attrs[k]);
    if (text != null) node.textContent = text;
    if (parent) parent.appendChild(node);
    return node;
  }
  function html(tag, cls, parent, text) {
    const node = document.createElement(tag);
    if (cls) node.className = cls;
    if (text != null) node.textContent = text;
    if (parent) parent.appendChild(node);
    return node;
  }
  /* Calls draw(width) now and whenever the figure's width changes. */
  function responsive(viz, draw) {
    let w = 0;
    const run = () => { const nw = Math.round(viz.clientWidth); if (nw && nw !== w) { w = nw; draw(w); } };
    new ResizeObserver(run).observe(viz);
    run();
    return () => { if (w) draw(w); };
  }
  function tooltip(viz) {
    const tip = html('div', 'tip', viz);
    tip.setAttribute('role', 'status');
    return {
      show(content, x, y) {
        tip.innerHTML = content;
        tip.classList.add('is-on');
        const w = tip.offsetWidth, h = tip.offsetHeight, W = viz.clientWidth;
        let left = x + 12;
        if (left + w > W) left = x - w - 12;
        left = Math.max(0, Math.min(W - w, left));
        let top = y - h - 10;
        if (top < -h * 0.4) top = y + 14;
        tip.style.left = left + 'px';
        tip.style.top = top + 'px';
      },
      hide() { tip.classList.remove('is-on'); },
    };
  }
  const row = (k, v) => `<div class="row"><span>${k}</span><span>${v}</span></div>`;
  const fmt = (v, d = 0) => v.toLocaleString('en-US', { minimumFractionDigits: d, maximumFractionDigits: d });
  const signed = (v, d = 2) => (v > 0 ? '+' : v < 0 ? '−' : '') + Math.abs(v).toFixed(d);
  const clock = s => `${Math.floor(s / 60)}:${String(Math.floor(s % 60)).padStart(2, '0')}`;
  const MONTHS = ['Jan', 'Feb', 'Mar', 'Apr', 'May', 'Jun', 'Jul', 'Aug', 'Sep', 'Oct', 'Nov', 'Dec'];
  function niceDate(iso) { const [, m, d] = iso.split('-').map(Number); return `${MONTHS[m - 1]} ${d}`; }
  function lerpColor(stops, t) {                       // stops: [[r,g,b], ...], t in [0,1]
    t = Math.max(0, Math.min(1, t)) * (stops.length - 1);
    const i = Math.min(stops.length - 2, Math.floor(t)), f = t - i;
    const c = stops[i].map((v, k) => Math.round(v + (stops[i + 1][k] - v) * f));
    return `rgb(${c[0]},${c[1]},${c[2]})`;
  }
  const hex = h => [1, 3, 5].map(i => parseInt(h.slice(i, i + 2), 16));
  const BLUES = ['#dbe9fb', '#b7d3f6', '#86b6ef', '#5598e7', '#2a78d6', '#1c5cab', '#104281', '#0b2d5a'].map(hex);
  const REDS = ['#fbe3e2', '#f6bcbb', '#ef8e8d', '#e34948', '#b92f30', '#84191c'].map(hex);
  function segmented(fig, onChange) {
    const group = fig.querySelector('[data-role="mode"]');
    group.addEventListener('click', ev => {
      const b = ev.target.closest('button[data-mode]');
      if (!b) return;
      group.querySelectorAll('button').forEach(x => { x.classList.toggle('is-active', x === b); x.setAttribute('aria-pressed', x === b); });
      onChange(b.dataset.mode);
    });
    group.querySelectorAll('button').forEach(x => x.setAttribute('aria-pressed', x.classList.contains('is-active')));
  }
  function onceVisible(node, fn) {
    const io = new IntersectionObserver(es => { if (es.some(e => e.isIntersecting)) { io.disconnect(); fn(); } }, { threshold: 0.35 });
    io.observe(node);
  }
  function animate(ms, step, done) {
    if (reduceMotion) { step(1); if (done) done(); return () => {}; }
    let raf, t0 = null, stopped = false;
    const tick = t => {
      if (stopped) return;
      if (t0 == null) t0 = t;
      const p = Math.min(1, (t - t0) / ms);
      step(1 - Math.pow(1 - p, 3));
      if (p < 1) raf = requestAnimationFrame(tick); else if (done) done();
    };
    raf = requestAnimationFrame(tick);
    return () => { stopped = true; cancelAnimationFrame(raf); };
  }

  // ------------------------------------------------------------------ reading route
  (function route() {
    const nav = document.querySelector('.route');
    if (!nav) return;
    const track = document.getElementById('route-track'), progress = document.getElementById('route-progress');
    const marker = document.getElementById('route-marker'), label = document.getElementById('route-label');
    const stops = [...nav.querySelectorAll('.route-stop')];
    const sections = stops.map(s => document.querySelector(s.getAttribute('href')));
    const n = stops.length, X0 = 16, X1 = 684;
    const ys = [19, 10, 20, 9, 22, 13, 20, 10, 18, 11];
    const pts = stops.map((_, i) => [X0 + (X1 - X0) * i / (n - 1), ys[i % ys.length]]);
    let d = `M ${pts[0][0]} ${pts[0][1]}`;
    for (let i = 1; i < n; i++) {
      const [x0, y0] = pts[i - 1], [x1, y1] = pts[i], h = (x1 - x0) * 0.45;
      d += ` C ${x0 + h} ${y0} ${x1 - h} ${y1} ${x1} ${y1}`;
    }
    track.setAttribute('d', d); progress.setAttribute('d', d);
    stops.forEach((s, i) => { s.style.left = pts[i][0] / 700 * 100 + '%'; s.style.top = 29 + pts[i][1] * 24 / 32 + 'px'; });
    nav.querySelectorAll('.route-parts span').forEach(sp => {
      const a = pts[+sp.dataset.from][0], b = pts[+sp.dataset.to][0];
      sp.style.left = (a + b) / 2 / 700 * 100 + '%';
    });
    const total = progress.getTotalLength();
    function lengthAtX(x) {
      let lo = 0, hi = total;
      for (let k = 0; k < 22; k++) { const mid = (lo + hi) / 2; if (progress.getPointAtLength(mid).x < x) lo = mid; else hi = mid; }
      return (lo + hi) / 2;
    }
    const stopLen = pts.map(p => lengthAtX(p[0]));
    let active = -2, queued = false;
    function update() {
      queued = false;
      const pos = scrollY + innerHeight * 0.3;
      const tops = sections.map(s => s.getBoundingClientRect().top + scrollY);
      let cur = -1;
      for (let i = 0; i < n; i++) if (pos >= tops[i]) cur = i;
      let dist = 0;
      if (cur >= 0) {
        const end = cur + 1 < n ? tops[cur + 1] : document.documentElement.scrollHeight;
        const f = Math.max(0, Math.min(1, (pos - tops[cur]) / Math.max(1, end - tops[cur])));
        dist = stopLen[cur] + f * ((cur + 1 < n ? stopLen[cur + 1] : total) - stopLen[cur]);
      }
      progress.style.strokeDasharray = `${dist} ${total + 10}`;
      const p = progress.getPointAtLength(dist);
      marker.style.left = p.x / 700 * 100 + '%';
      marker.style.top = 29 + p.y * 24 / 32 + 'px';
      marker.style.opacity = cur < 0 ? '0' : '1';
      stops.forEach((s, i) => {
        s.classList.toggle('is-passed', i <= cur);
        if (i === cur) s.setAttribute('aria-current', 'location'); else s.removeAttribute('aria-current');
      });
      if (cur !== active) {
        active = cur;
        label.hidden = cur < 0;
        label.textContent = cur < 0 ? '' : stops[cur].dataset.title;
      }
      if (cur >= 0) {
        const half = label.offsetWidth / 2, center = p.x / 700 * nav.clientWidth;
        label.style.left = Math.max(half + 2, Math.min(nav.clientWidth - half - 2, center)) + 'px';
      }
    }
    const queue = () => { if (!queued) { queued = true; requestAnimationFrame(update); } };
    addEventListener('scroll', queue, { passive: true });
    addEventListener('resize', queue);
    addEventListener('load', queue);
    update();
  })();

  // ------------------------------------------------------------------ teaser videos
  (function teaser() {
    const vids = [...document.querySelectorAll('video[data-autoplay]')];
    if (reduceMotion) { vids.forEach(v => { v.controls = true; }); return; }
    const io = new IntersectionObserver(entries => {
      entries.forEach(e => { if (e.isIntersecting) e.target.play().catch(() => { e.target.controls = true; }); else e.target.pause(); });
    }, { threshold: 0.2 });
    vids.forEach(v => io.observe(v));
  })();

  // ------------------------------------------------------------------ figure: the season
  (function season() {
    const fig = document.getElementById('fig-season');
    if (!fig || !D) return;
    const S = D.season, viz = fig.querySelector('[data-role="viz"]'), legend = fig.querySelector('[data-role="legend"]');
    const sub = fig.querySelector('[data-role="sub"]');
    const codes = ['LN', 'LO', 'CH', 'RN', 'RO'], nd = S.days.length;
    const tip = tooltip(viz);
    let mode = 'rate', cam = 'LN', redraw = () => {};
    const FR = (window.LADS_MEDIA || {}).frames || [], film = fig.querySelector('[data-role="film"]');
    function setFilm() {
      if (!film) return;
      film.innerHTML = '';
      FR.filter(f => f.code === cam).forEach(f => {
        const cell = html('figure', 'film', film), img = html('img', 'film-img', cell);
        img.src = 'static/media/' + f.file; img.loading = 'lazy'; img.width = f.w; img.height = f.h;
        img.alt = `${S.cams[cam].name} sonar frame, ${niceDate(f.date)}`;
        html('span', '', cell, niceDate(f.date));
      });
    }
    const SPLIT = { train: [C.s1, 'train'], val: [C.s3, 'validation'], test: [C.s2, 'test'], cal: ['#9aa0a4', 'calibration'] };
    const SUBS = {
      rate: 'Fish per minute of reviewed video, for each sonar and day, colored by how most of the day’s clips were annotated.',
      split: 'Which split each day belongs to. No day is shared between splits.',
    };
    function cellColor(code, i) {
      const c = S.cams[code];
      if (!c.n[i]) return null;
      if (mode === 'rate') {
        const rate = c.fish[i] / Math.max(1, c.mins[i]);
        if (rate <= 0) return '#eef1f3';
        const partial = c.cap[i] / c.n[i] > 0.5;                                          // most clips of the day hit the F-cap
        return lerpColor(partial ? REDS : BLUES, (Math.log10(Math.max(rate, 0.01)) + 2) / 3.7);   // 0.01 to 50 fish per minute
      }
      return S.bucket[i] ? SPLIT[S.bucket[i]][0] : '#eef1f3';
    }
    function setLegend() {
      sub.textContent = SUBS[mode];
      if (mode === 'split') {
        legend.innerHTML = Object.values(SPLIT).map(([k, name]) => `<span><i class="sq" style="--k:${k}"></i>${name}</span>`).join('');
        return;
      }
      const grad = ramp => ramp.map((c, i) => `rgb(${c}) ${Math.round(i / (ramp.length - 1) * 100)}%`).join(',');
      const bar = (ramp, name) => `<span>${name}<i class="sq" style="width:70px;height:9px;background:linear-gradient(90deg,${grad(ramp)})"></i></span>`;
      legend.innerHTML = bar(BLUES, 'fully annotated') + bar(REDS, 'partially annotated') + '<span>0.01 to 50 fish per minute</span>' +
        `<span><i class="sq" style="--k:#eef1f3;border:1px solid #dfe4e6"></i>no fish</span>` +
        `<span><i class="line" style="--k:${C.muted}"></i>fish marked</span><span><i class="line" style="--k:${C.part}"></i>with inverse-sampled counts</span>`;
    }
    function draw(W) {
      viz.querySelectorAll('svg').forEach(s => s.remove());
      const narrow = W < 520, ML = narrow ? 26 : 70, MR = 4, rowH = narrow ? 15 : 18, gridH = rowH * 5;
      const axisH = 22, chartH = narrow ? 130 : 160, gap = 24, H = gridH + axisH + gap + chartH + 6;
      const cw = (W - ML - MR) / nd, x = i => ML + i * cw;
      const svg = el('svg', { viewBox: `0 0 ${W} ${H}`, role: 'img', 'aria-label': 'Heat map of fish per minute for five sonars over the 97 days of the 2021 season, above a line chart of the daily fish total.' }, viz);
      viz.insertBefore(svg, viz.firstChild);
      codes.forEach((code, r) => {
        el('text', { x: ML - 6, y: r * rowH + rowH / 2 + 4, 'text-anchor': 'end', class: code === cam ? 'v-label-strong' : 'v-label' }, svg, narrow ? code : S.cams[code].name);
        for (let i = 0; i < nd; i++) {
          const fill = cellColor(code, i);
          if (fill) el('rect', { x: x(i) + 0.4, y: r * rowH + 0.75, width: Math.max(1, cw - 0.8), height: rowH - 1.5, fill, rx: 1 }, svg);
        }
      });
      FR.filter(f => f.code === cam).forEach(f => {
        const i = S.days.indexOf(f.date), r = codes.indexOf(cam);
        if (i >= 0) el('rect', { x: x(i) - 0.6, y: r * rowH - 0.25, width: cw + 1.2, height: rowH + 0.5, fill: 'none', stroke: C.ink, 'stroke-width': 1.5, rx: 1.5 }, svg);
      });
      // month ticks
      S.days.forEach((d, i) => {
        const day = +d.slice(8), m = +d.slice(5, 7);
        if (day === 1 || day === 15) {
          el('line', { x1: x(i) + cw / 2, x2: x(i) + cw / 2, y1: gridH + 2, y2: gridH + 6, class: 'v-axis' }, svg);
          if (!narrow || day === 1) el('text', { x: x(i) + cw / 2, y: gridH + 17, 'text-anchor': 'middle', class: 'v-tick' }, svg, `${MONTHS[m - 1]} ${day}`);
        }
      });
      // daily totals
      const top = gridH + axisH + gap, bot = top + chartH - 4;
      const ymax = 28000, y = v => bot - (v / ymax) * (bot - top);
      [0, 10000, 20000].forEach(v => {
        el('line', { x1: ML, x2: W - MR, y1: y(v), y2: y(v), class: 'v-grid' }, svg);
        el('text', { x: ML - 6, y: y(v) + 3.5, 'text-anchor': 'end', class: 'v-tick' }, svg, v ? v / 1000 + 'k' : '0');
      });
      el('text', { x: ML, y: top - 5, class: 'v-axis-title' }, svg, 'fish per day, all sonars');
      const T = S.total, xc = i => x(i) + cw / 2;
      const seg = (arr, f) => { let p = '', pen = false; arr.forEach((v, i) => { if (v == null) { pen = false; return; } p += `${pen ? 'L' : 'M'}${xc(i).toFixed(1)} ${f(v).toFixed(1)} `; pen = true; }); return p; };
      let band = '', run = [];
      const flush = () => { if (run.length) { band += 'M' + run.map(i => `${xc(i).toFixed(1)} ${y(Math.min(T.hi[i], ymax)).toFixed(1)}`).join(' L') + ' L' + run.slice().reverse().map(i => `${xc(i).toFixed(1)} ${y(T.lo[i]).toFixed(1)}`).join(' L') + ' Z '; run = []; } };
      T.fish.forEach((v, i) => { if (v == null) flush(); else run.push(i); }); flush();
      el('path', { d: band, fill: C.part, opacity: 0.16 }, svg);
      const lineT = el('path', { d: seg(T.fish, v => y(Math.min(v, ymax))), fill: 'none', stroke: C.part, 'stroke-width': 2, 'stroke-linejoin': 'round', 'stroke-linecap': 'round' }, svg);
      el('path', { d: seg(T.raw, y), fill: 'none', stroke: C.muted, 'stroke-width': 1.6, 'stroke-linejoin': 'round' }, svg);
      const iPeak = T.fish.reduce((b, v, i) => (v != null && v > T.fish[b] ? i : b), 0);
      el('text', { x: xc(iPeak) - 8, y: y(T.fish[iPeak]) + 4, 'text-anchor': 'end', class: 'v-label-strong' }, svg, narrow ? 'inverse-sampled' : 'with inverse-sampled counts');
      el('text', { x: xc(20), y: y(0) - 9, 'text-anchor': 'start', class: 'v-label' }, svg, 'as marked');
      if (!draw.done) { draw.done = true; const len = lineT.getTotalLength(); lineT.style.strokeDasharray = len; lineT.style.strokeDashoffset = len;
        onceVisible(fig, () => animate(1400, p => { lineT.style.strokeDashoffset = len * (1 - p); }, () => { lineT.style.strokeDasharray = 'none'; })); }
      // hover layer
      const cursor = el('rect', { y: 0, width: Math.max(cw, 1.5), height: bot, fill: 'none', stroke: C.ink, 'stroke-width': 1, opacity: 0, 'pointer-events': 'none' }, svg);
      const hit = el('rect', { x: ML, y: 0, width: W - ML - MR, height: bot, fill: 'transparent' }, svg);
      function move(ev) {
        const box = svg.getBoundingClientRect(), px = (ev.clientX - box.left) * (W / box.width), py = (ev.clientY - box.top) * (W / box.width);
        const i = Math.max(0, Math.min(nd - 1, Math.floor((px - ML) / cw)));
        const r = py < gridH ? Math.max(0, Math.min(4, Math.floor(py / rowH))) : -1;
        cursor.setAttribute('x', x(i)); cursor.setAttribute('opacity', 0.55);
        let out = `<b>${niceDate(S.days[i])}, 2021</b>`;
        if (r >= 0) {
          const c = S.cams[codes[r]];
          out += c.n[i]
            ? row(c.name, `${c.n[i]} clips`) + row('fish, inverse-sampled', fmt(c.fish[i])) + row('fish per minute', (c.fish[i] / c.mins[i]).toFixed(2)) + row('partially annotated', `${c.cap[i]} clips`)
            : row(c.name, 'no reviewed video');
        } else if (T.fish[i] != null) {
          out += row('fish, inverse-sampled', fmt(T.fish[i])) + row('95% band', `${fmt(T.lo[i])} to ${fmt(T.hi[i])}`) + row('fish as marked', fmt(T.raw[i]));
        } else out += row('all sonars', 'no reviewed video');
        if (S.bucket[i]) out += row('split', SPLIT[S.bucket[i]][1]);
        tip.show(out, (px / W) * box.width, (py / W) * box.width);
      }
      hit.addEventListener('pointermove', move);
      hit.addEventListener('pointerdown', move);
      hit.addEventListener('pointerleave', () => { tip.hide(); cursor.setAttribute('opacity', 0); });
    }
    setLegend();
    redraw = responsive(viz, draw);
    segmented(fig, m => { mode = m; setLegend(); redraw(); });
    setFilm();
    const camGroup = fig.querySelector('[data-role="cam"]');
    if (camGroup) camGroup.addEventListener('click', ev => {
      const b = ev.target.closest('button[data-cam]');
      if (!b) return;
      cam = b.dataset.cam;
      camGroup.querySelectorAll('button').forEach(x => { x.classList.toggle('is-active', x === b); x.setAttribute('aria-pressed', x === b); });
      setFilm(); redraw();
    });
  })();

  // ------------------------------------------------------------------ figure: five sonars, one day
  (function cameras() {
    const fig = document.getElementById('fig-cameras'), M = window.LADS_MEDIA;
    if (!fig || !M || !M.cameras) return;
    const rowEl = fig.querySelector('[data-role="row"]');
    const NAMES = { LN: 'LeftNear', LO: 'LeftFar', CH: 'Channel', RN: 'RightNear', RO: 'RightFar' };
    const io = reduceMotion ? null : new IntersectionObserver(es => es.forEach(e => { if (e.isIntersecting) e.target.play().catch(() => { e.target.controls = true; }); else e.target.pause(); }), { threshold: 0.2 });
    M.cameras.forEach(c => {
      const cell = html('div', 'camcell', rowEl), v = html('video', '', cell);
      v.muted = true; v.loop = true; v.playsInline = true; v.preload = 'metadata';
      v.setAttribute('muted', ''); v.setAttribute('playsinline', '');
      v.poster = 'static/media/' + c.poster; v.src = 'static/media/' + c.file;
      v.setAttribute('aria-label', `${NAMES[c.code]} sonar clip`);
      const n = c.adfg_up + c.adfg_dn, tag = html('div', 'teaser-tag', cell);
      tag.innerHTML = `<b>${NAMES[c.code]}, ${c.start.slice(11)}</b><span>ADFG ${n}${c.fcap ? ' (stopped)' : ''} · CVe ${c.cve}</span>`;
      if (io) io.observe(v); else v.controls = true;
    });
  })();

  // ------------------------------------------------------------------ figure: two annotators
  (function agreement() {
    const fig = document.getElementById('fig-agreement');
    if (!fig || !D) return;
    const A = D.agreement, viz = fig.querySelector('[data-role="viz"]'), status = fig.querySelector('[data-role="status"]');
    const tip = tooltip(viz), t = v => Math.log10(1 + v);
    let mode = 'raw', mix = 0, stop = () => {}, apply = () => {};
    const TEXT = {
      raw: '<b>As marked.</b> Fully annotated clips follow the diagonal. Partially annotated clips stay near five fish, even when the CVe annotator counted hundreds.',
      corr: '<b>Inverse-sampled.</b> Each partially annotated clip gets a count for the full clip, estimated from how quickly the annotator reached five fish. The clips move to the diagonal, and their bands cover the CVe annotator’s count on 91% of clips.',
    };
    function draw(W) {
      viz.querySelectorAll('svg').forEach(s => s.remove());
      const ML = 44, MR = 10, MT = 8, MB = 38, H = Math.round(Math.min(W * 0.78, 430)), XM = 3.05, YM = 3.5;
      const x = v => ML + t(v) / XM * (W - ML - MR), y = v => H - MB - t(v) / YM * (H - MB - MT);
      const svg = el('svg', { viewBox: `0 0 ${W} ${H}`, role: 'img', 'aria-label': 'Scatter plot of the agency count against the CVe annotator’s count for each clip.' }, viz);
      viz.insertBefore(svg, viz.firstChild);
      [0, 1, 10, 100, 1000].forEach(v => {
        el('line', { x1: x(v), x2: x(v), y1: MT, y2: H - MB, class: 'v-grid' }, svg);
        el('line', { x1: ML, x2: W - MR, y1: y(v), y2: y(v), class: 'v-grid' }, svg);
        el('text', { x: x(v), y: H - MB + 15, 'text-anchor': 'middle', class: 'v-tick' }, svg, fmt(v));
        el('text', { x: ML - 7, y: y(v) + 3.5, 'text-anchor': 'end', class: 'v-tick' }, svg, fmt(v));
      });
      el('line', { x1: x(0), y1: y(0), x2: x(1100), y2: y(1100), stroke: '#aab3b8', 'stroke-dasharray': '4 4' }, svg);
      el('text', { x: (ML + W - MR) / 2, y: H - 5, 'text-anchor': 'middle', class: 'v-axis-title' }, svg, 'fish counted by the CVe annotator');
      el('text', { x: 12, y: (MT + H - MB) / 2, 'text-anchor': 'middle', class: 'v-axis-title', transform: `rotate(-90 12 ${(MT + H - MB) / 2})` }, svg, 'fish counted by the ADFG annotator');
      const gBars = el('g', { stroke: C.part, 'stroke-width': 1, opacity: 0 }, svg);
      A.noncap.forEach(([cv, raw, n]) => el('circle', { cx: x(cv), cy: y(raw), r: Math.min(11, 2.2 + Math.sqrt(n) * 0.55), fill: C.full, 'fill-opacity': 0.55, stroke: '#fff', 'stroke-width': 1 }, svg));
      const bars = A.cap.map(([cv, , , lo, hi]) => el('line', { x1: x(cv), x2: x(cv), y1: y(lo), y2: y(hi) }, gBars));
      const marks = A.cap.map(([cv]) => el('rect', { x: x(cv) - 3.2, width: 6.4, height: 6.4, fill: C.part, 'fill-opacity': 0.8, stroke: '#fff', 'stroke-width': 0.8 }, svg));
      const capLabel = el('text', { x: x(250), 'text-anchor': 'middle', class: 'v-label-strong' }, svg, 'capped near 5');
      apply = () => {
        A.cap.forEach(([cv, raw, corr], i) => {
          const yy = y(raw) + (y(corr) - y(raw)) * mix;
          marks[i].setAttribute('y', yy - 3.2);
          marks[i].setAttribute('transform', `rotate(45 ${x(cv)} ${yy})`);
        });
        gBars.setAttribute('opacity', 0.28 * mix);
        capLabel.setAttribute('y', y(5) + 22); capLabel.setAttribute('opacity', 1 - mix);
      };
      apply();
      const hit = el('rect', { x: ML, y: MT, width: W - ML - MR, height: H - MB - MT, fill: 'transparent' }, svg);
      function move(ev) {
        const box = svg.getBoundingClientRect(), k = W / box.width, px = (ev.clientX - box.left) * k, py = (ev.clientY - box.top) * k;
        let best = null, bd = 18 * 18;
        A.noncap.forEach(p => { const d = (x(p[0]) - px) ** 2 + (y(p[1]) - py) ** 2; if (d < bd) { bd = d; best = { p, cap: false }; } });
        A.cap.forEach(p => { const yy = y(p[1]) + (y(p[2]) - y(p[1])) * mix, d = (x(p[0]) - px) ** 2 + (yy - py) ** 2; if (d < bd) { bd = d; best = { p, cap: true }; } });
        if (!best) { tip.hide(); return; }
        const p = best.p;
        const out = best.cap
          ? `<b><span class="key" style="--k:${C.part}"></span>Partially annotated clip</b>` + row('CVe annotator', fmt(p[0])) + row('ADFG, as marked', fmt(p[1])) + row('inverse-sampled', fmt(p[2])) + row('95% band', `${fmt(p[3])} to ${fmt(p[4])}`)
          : `<b><span class="key" style="--k:${C.full}"></span>Fully annotated</b>` + row('clips', fmt(p[2])) + row('CVe annotator', fmt(p[0])) + row('ADFG', fmt(p[1]));
        tip.show(out, px / k, py / k);
      }
      hit.addEventListener('pointermove', move); hit.addEventListener('pointerdown', move);
      hit.addEventListener('pointerleave', () => tip.hide());
    }
    responsive(viz, draw);
    status.innerHTML = TEXT.raw;
    segmented(fig, m => {
      mode = m; status.innerHTML = TEXT[m]; stop();
      const from = mix, to = m === 'corr' ? 1 : 0;
      stop = animate(900, p => { mix = from + (to - from) * p; apply(); });
    });
  })();

  // ------------------------------------------------------------------ figure: TailFill
  (function tailfill() {
    const fig = document.getElementById('fig-tailfill');
    if (!fig || !D) return;
    const viz = fig.querySelector('[data-role="viz"]'), bar = fig.querySelector('[data-role="bar"]');
    const range = fig.querySelector('#tf-range'), q = r => fig.querySelector(`[data-role="${r}"]`);
    const TMIN = 9.85;                                   // nominal clip length in minutes (clips run 9:40 to 9:51)
    const clips = D.tailfill.clips.map(([left, mean, lo, hi, cve]) => ({ tf: TMIN - left, mean, lo, hi, cve })).filter(c => c.tf >= 0);
    // typical estimate for a stopping time: running median over the real clips that stopped within 12 s of it
    // (a few clips sit far above it, because their marks include large fish that are counted separately)
    const med = (cs, f) => { const v = cs.map(c => c[f]).sort((p, q) => p - q); return v[Math.floor(v.length / 2)]; };
    const tfs = clips.map(c => c.tf), tfLo = Math.min(...tfs), tfHi = Math.max(...tfs), curve = [];
    for (let g = Math.ceil(tfLo * 10) / 10; g <= tfHi + 1e-9; g += 0.1) {
      let w = 0.2, cs = [];
      while ((cs = clips.filter(c => Math.abs(c.tf - g) <= w)).length < 5 && w < 1) w += 0.1;
      if (cs.length) curve.push({ tf: Math.round(g * 10) / 10, mean: med(cs, 'mean'), lo: med(cs, 'lo'), hi: med(cs, 'hi') });
    }
    function at(tf) {
      if (tf <= curve[0].tf) return curve[0];
      for (let i = 1; i < curve.length; i++) if (tf <= curve[i].tf) {
        const a = curve[i - 1], b = curve[i], f = (tf - a.tf) / (b.tf - a.tf || 1);
        return { mean: a.mean + (b.mean - a.mean) * f, lo: a.lo + (b.lo - a.lo) * f, hi: a.hi + (b.hi - a.hi) * f };
      }
      return curve[curve.length - 1];
    }
    range.min = Math.max(0.1, Math.ceil(curve[0].tf * 10) / 10); range.max = Math.floor(curve[curve.length - 1].tf * 10) / 10;
    function rng(seed) { return () => { seed |= 0; seed = seed + 0x6D2B79F5 | 0; let z = Math.imul(seed ^ seed >>> 15, 1 | seed); z = z + Math.imul(z ^ z >>> 7, 61 | z) ^ z; return ((z ^ z >>> 14) >>> 0) / 4294967296; }; }
    let cursor = null, xOf = () => 0;
    function update() {
      const tf = +range.value, e = at(tf), T = TMIN * 60, tail = T - tf * 60;
      q('tf').textContent = clock(tf * 60);
      q('est').textContent = fmt(e.mean);
      q('band').textContent = `${fmt(e.lo)} to ${fmt(e.hi)}`;
      const near = clips.filter(c => Math.abs(c.tf - tf) <= 0.25).map(c => c.cve).sort((a, b) => a - b);
      q('cve').textContent = near.length ? fmt(near[Math.floor(near.length / 2)]) : '–';
      q('cve-label').textContent = near.length ? `CVe annotator, median of ${near.length} nearby clip${near.length > 1 ? 's' : ''}` : 'no real clip stopped near here';
      // schematic clip bar: five marks, then one draw of the group model for the tail
      bar.innerHTML = '';
      const pct = s => (s / T * 100).toFixed(2) + '%';
      const tailEl = html('div', 'tf-tail', bar); tailEl.style.left = pct(tf * 60);
      [0.12, 0.38, 0.55, 0.81, 1].forEach(f => { html('div', 'tf-mark', bar).style.left = pct(tf * 60 * f); });
      const rand = rng(7), gauss = () => Math.sqrt(-2 * Math.log(1 - rand())) * Math.cos(2 * Math.PI * rand());
      const lambda = Math.max(0, e.mean - 5) / tail, qq = 0.51, kappa = lambda * (1 - qq);
      let tt = 0, drawn = 0;
      while (drawn < 700) {
        tt += -Math.log(1 - rand()) / Math.max(kappa, 1e-9);
        if (tt > tail) break;
        let k = 1; while (rand() < qq) k++;
        for (let j = 0; j < k; j++) { const s = tf * 60 + tt + gauss() * 3.25; if (s > tf * 60 && s < T) { html('div', 'tf-sim', bar).style.left = pct(s); drawn++; } }
      }
      if (cursor) { cursor.setAttribute('x1', xOf(tf)); cursor.setAttribute('x2', xOf(tf)); }
    }
    function draw(W) {
      viz.querySelectorAll('svg').forEach(s => s.remove());
      const ML = 44, MR = 10, MT = 10, MB = 36, H = W < 520 ? 230 : 270, LO = Math.log10(4), HI = Math.log10(4000);
      const x = v => ML + v / TMIN * (W - ML - MR), y = v => H - MB - (Math.log10(Math.max(v, 4)) - LO) / (HI - LO) * (H - MB - MT);
      xOf = x;
      const svg = el('svg', { viewBox: `0 0 ${W} ${H}`, role: 'img', 'aria-label': 'TailFill count and 95% band against the time of the fifth mark, with the CVe annotator’s counts of real clips.' }, viz);
      [5, 10, 100, 1000].forEach(v => {
        el('line', { x1: ML, x2: W - MR, y1: y(v), y2: y(v), class: 'v-grid' }, svg);
        el('text', { x: ML - 7, y: y(v) + 3.5, 'text-anchor': 'end', class: 'v-tick' }, svg, fmt(v));
      });
      for (let m = 0; m <= 9; m += (W < 520 ? 3 : 1)) el('text', { x: x(m), y: H - MB + 15, 'text-anchor': 'middle', class: 'v-tick' }, svg, `${m}:00`);
      el('text', { x: (ML + W - MR) / 2, y: H - 4, 'text-anchor': 'middle', class: 'v-axis-title' }, svg, 'clip time at which the fifth fish was marked');
      el('text', { x: 12, y: (MT + H - MB) / 2, 'text-anchor': 'middle', class: 'v-axis-title', transform: `rotate(-90 12 ${(MT + H - MB) / 2})` }, svg, 'fish in the clip');
      const pt = (c, f) => `${x(c.tf).toFixed(1)} ${y(c[f]).toFixed(1)}`;
      el('path', { d: 'M' + curve.map(c => pt(c, 'hi')).join(' L') + ' L' + curve.slice().reverse().map(c => pt(c, 'lo')).join(' L') + ' Z', fill: C.part, opacity: 0.16 }, svg);
      clips.forEach(c => el('circle', { cx: x(c.tf), cy: y(c.cve), r: 2.6, fill: C.cve, 'fill-opacity': 0.55 }, svg));
      el('path', { d: 'M' + curve.map(c => pt(c, 'mean')).join(' L'), fill: 'none', stroke: C.part, 'stroke-width': 2, 'stroke-linejoin': 'round' }, svg);
      cursor = el('line', { y1: MT, y2: H - MB, stroke: C.ink, 'stroke-width': 1.2 }, svg);
      const hit = el('rect', { x: ML, y: MT, width: W - ML - MR, height: H - MB - MT, fill: 'transparent', style: 'cursor: ew-resize' }, svg);
      const drag = ev => {
        if (ev.type === 'pointermove' && !(ev.buttons & 1) && ev.pointerType === 'mouse') return;
        const box = svg.getBoundingClientRect(), px = (ev.clientX - box.left) * (W / box.width);
        range.value = Math.max(+range.min, Math.min(+range.max, (px - ML) / (W - ML - MR) * TMIN)); update();
      };
      hit.addEventListener('pointerdown', drag); hit.addEventListener('pointermove', drag);
      update();
    }
    range.addEventListener('input', update);
    responsive(viz, draw);
  })();

  // ------------------------------------------------------------------ figure: a clip as the model sees it
  (function clip() {
    const fig = document.getElementById('fig-clip');
    if (!fig || !D) return;
    const K = D.clip, q = r => fig.querySelector(`[data-role="${r}"]`);
    const video = q('video'), strips = q('strips'), head = q('playhead'), viz = q('viz'), play = q('play'), scrub = q('scrub');
    const n = K.up.length, DUR = n / K.model_fps;                       // clip seconds
    const cumU = new Float32Array(n + 1), cumD = new Float32Array(n + 1);
    for (let i = 0; i < n; i++) { cumU[i + 1] = cumU[i] + K.up[i]; cumD[i + 1] = cumD[i] + K.dn[i]; }
    q('up-gt').textContent = `CVe annotator counted ${K.cve_up}`;
    q('dn-gt').textContent = `CVe annotator counted ${K.cve_dn}`;
    let frac = 0;
    function show() {
      head.style.left = (frac * 100).toFixed(3) + '%';
      const i = Math.min(n, Math.round(frac * n));
      q('up').textContent = cumU[i].toFixed(1); q('dn').textContent = cumD[i].toFixed(1);
      q('clock').textContent = `${clock(frac * DUR)} / ${clock(DUR)}`;
      strips.setAttribute('aria-valuenow', Math.round(frac * DUR));
      strips.setAttribute('aria-valuetext', clock(frac * DUR));
      if (scrub) { scrub.value = Math.round(frac * 1000); scrub.setAttribute('aria-valuetext', clock(frac * DUR)); }
    }
    function draw(W) {
      viz.querySelectorAll('svg').forEach(s => s.remove());
      const H = 104, MB = 18, MT = 14, peak = Math.max(...K.up, ...K.dn);
      const svg = el('svg', { viewBox: `0 0 ${W} ${H}`, role: 'img', 'aria-label': 'Predicted upstream and downstream crossing density over the clip.' }, viz);
      const x = s => s / DUR * W, y = v => H - MB - v / peak * (H - MB - MT);
      el('line', { x1: 0, x2: W, y1: H - MB, y2: H - MB, class: 'v-axis' }, svg);
      for (let m = 0; m <= 9; m += 3) el('text', { x: Math.max(1, x(m * 60)), y: H - 4, 'text-anchor': m ? 'middle' : 'start', class: 'v-tick' }, svg, `${m}:00`);
      const path = arr => { let d = `M0 ${y(0)}`; for (let i = 0; i < n; i++) d += ` L${(x((i + 0.5) / K.model_fps)).toFixed(1)} ${y(arr[i]).toFixed(1)}`; return d + ` L${W} ${y(0)}`; };
      [['dn', C.dn], ['up', C.up]].forEach(([k, c]) => {
        el('path', { d: path(K[k]) + ' Z', fill: c, opacity: 0.18 }, svg);
        el('path', { d: path(K[k]), fill: 'none', stroke: c, 'stroke-width': 1.6, 'stroke-linejoin': 'round' }, svg);
      });
      K.clicks.forEach(c => { const cx = x(c.t); el('path', { d: `M${cx} ${MT - 2} l4.2 -7.6 l-8.4 0 Z`, fill: c.up ? C.up : C.dn, stroke: '#fff', 'stroke-width': 0.8 }, svg); });
    }
    responsive(viz, draw);
    let raf = 0;
    const loop = () => { if (video.duration && !scrubbing && !dragging) { frac = video.currentTime / video.duration; show(); } if (!video.paused) raf = requestAnimationFrame(loop); };
    video.addEventListener('play', () => { play.textContent = 'Pause'; cancelAnimationFrame(raf); loop(); });
    video.addEventListener('pause', () => { play.textContent = 'Play'; });
    video.addEventListener('ended', () => { play.textContent = 'Replay'; });
    video.addEventListener('seeked', () => { if (video.paused && video.duration && !scrubbing && !dragging) { frac = video.currentTime / video.duration; show(); } });
    // Play starts inside the tap itself. Phone browsers refuse a play() that waits on a download first.
    const start = () => { if (video.ended) video.currentTime = 0; const p = video.play(); if (p && p.catch) p.catch(() => {}); };
    play.addEventListener('click', () => { if (video.paused) start(); else video.pause(); });
    video.addEventListener('click', () => play.click());
    // A seek made before the browser has read the clip's header is kept and applied once it has.
    let pending = null, asked = false;
    const apply = () => { if (pending !== null && video.duration) { video.currentTime = pending * video.duration; pending = null; } };
    video.addEventListener('loadedmetadata', apply);
    function seek(f) {
      frac = Math.max(0, Math.min(1, f)); show();
      pending = frac;
      if (video.readyState >= 1) apply();
      else if (!asked) { asked = true; video.preload = 'auto'; video.load(); }      // phones load nothing until asked
    }
    // The clip streams from the host when the host serves byte ranges. Some hosts do not, and then the browser cannot
    // seek a streamed video at all, so there the clip is fetched once into memory and played from that copy.
    const SRC = video.currentSrc || video.querySelector('source').src;
    let probed = false;
    function probe() {
      if (probed) return; probed = true;
      fetch(SRC, { headers: { Range: 'bytes=0-0' }, cache: 'no-store' })      // no-store: a cached copy would fake a 206
        .then(r => r.status === 206 ? null : (r.ok ? r.blob() : Promise.reject(new Error('clip not loaded'))))
        .then(b => { if (b) swap(b); })
        .catch(() => {});
    }
    function swap(b) {
      const playing = !video.paused, at = video.duration ? video.currentTime / video.duration : frac;
      if (pending === null) pending = at;
      video.src = URL.createObjectURL(b); video.load();
      if (playing) video.addEventListener('loadedmetadata', start, { once: true });
    }
    if ('IntersectionObserver' in window) {
      const io = new IntersectionObserver(es => { if (es.some(e => e.isIntersecting)) { probe(); io.disconnect(); } }, { rootMargin: '800px' });
      io.observe(fig);
    } else probe();
    let scrubbing = false;
    if (scrub) {
      scrub.addEventListener('pointerdown', () => { scrubbing = true; });
      ['pointerup', 'pointercancel', 'change'].forEach(t => scrub.addEventListener(t, () => { scrubbing = false; }));
    }
    if (scrub) scrub.addEventListener('input', () => seek(scrub.value / 1000));
    let dragging = false;
    const fromEvent = ev => { const b = strips.getBoundingClientRect(); seek((ev.clientX - b.left) / b.width); };
    strips.addEventListener('pointerdown', ev => { dragging = true; strips.setPointerCapture(ev.pointerId); fromEvent(ev); });
    strips.addEventListener('pointermove', ev => { if (dragging) fromEvent(ev); });
    ['pointerup', 'pointercancel'].forEach(t => strips.addEventListener(t, () => { dragging = false; }));
    strips.addEventListener('keydown', ev => {
      if (ev.key === 'ArrowRight' || ev.key === 'ArrowLeft') { ev.preventDefault(); seek(frac + (ev.key === 'ArrowRight' ? 1 : -1) * 5 / DUR); }
    });
    show();
  })();

  // ------------------------------------------------------------------ figure: existing counters
  (function benchmark() {
    const fig = document.getElementById('fig-benchmark');
    if (!fig || !D) return;
    const B = D.baselines, viz = fig.querySelector('[data-role="viz"]'), tip = tooltip(viz);
    const FAM = { det: [C.s1, 'Detect, track, count'], txt: [C.s2, 'Text-prompted'], st: [C.s3, 'Space-time images'] };
    const SETS = { cve574: 'LADS, CVe-574', adfg574: 'LADS, ADFG-574', adfg11k: 'LADS, ADFG-11k' };
    const HUMAN = { nmne: -0.05, nmae: 0.14 };
    const shown = { det: true, txt: true, st: true };
    const trainText = b => b.train === 'cfc' ? '2018 boxes (CFC26)' : SETS[b.train] || (b.kind === 'ex' ? 'none, exemplar prompt' : b.kind === 'text' ? 'none, text prompt' : 'none');
    // the four zero-shot counters near (-1, 1) coincide: nudge them apart on screen only
    const NUDGE = { 'det|CountGD + ByteTrack': [5, -5], 'det|CountVid': [-5, 5], 'txt|CountGD + ByteTrack': [5, 5], 'st|CountGD': [-5, -5] };
    let redraw = () => {};
    function draw(W) {
      viz.querySelectorAll('svg').forEach(s => s.remove());
      const narrow = W < 520, ML = 44, MR = 12, MT = 12, MB = 38, H = narrow ? 380 : 440;
      const X0 = -1.3, X1 = 0.8, L0 = Math.log10(0.1), LB = Math.log10(0.5), L1 = Math.log10(32), FB = 0.5;
      // log axis in two pieces: 0.1 to 0.5 takes the lower half of the plot, so the trained counters separate
      const yf = v => { const l = Math.log10(v); return l <= LB ? (l - L0) / (LB - L0) * FB : FB + (l - LB) / (L1 - LB) * (1 - FB); };
      const x = v => ML + (v - X0) / (X1 - X0) * (W - ML - MR), y = v => H - MB - yf(v) * (H - MB - MT);
      const svg = el('svg', { viewBox: `0 0 ${W} ${H}`, role: 'img', 'aria-label': 'Scatter plot of nMAE against nMNE for each counter on the LADS test set. The table below the figure lists the same numbers.' }, viz);
      viz.insertBefore(svg, viz.firstChild);
      [0.1, 0.2, 0.3, 0.5, 1, 2, 5, 10, 20].forEach(v => {
        el('line', { x1: ML, x2: W - MR, y1: y(v), y2: y(v), class: 'v-grid' }, svg);
        el('text', { x: ML - 7, y: y(v) + 3.5, 'text-anchor': 'end', class: 'v-tick' }, svg, String(v));
      });
      [-1, -0.5, 0, 0.5].forEach(v => {
        el('line', { x1: x(v), x2: x(v), y1: MT, y2: H - MB, class: v === 0 ? 'v-axis' : 'v-grid', 'stroke-dasharray': v === 0 ? '4 4' : null }, svg);
        el('text', { x: x(v), y: H - MB + 15, 'text-anchor': 'middle', class: 'v-tick' }, svg, v === 0 ? '0' : signed(v, 1));
      });
      el('text', { x: (ML + W - MR) / 2, y: H - 5, 'text-anchor': 'middle', class: 'v-axis-title' }, svg, narrow ? 'nMNE (net error, negative = undercount)' : 'nMNE, error in net upstream passage (negative = undercount)');
      el('text', { x: 12, y: (MT + H - MB) / 2, 'text-anchor': 'middle', class: 'v-axis-title', transform: `rotate(-90 12 ${(MT + H - MB) / 2})` }, svg, 'nMAE, total error (log scale, stretched below 0.5)');
      el('text', { x: x(0) + 6, y: MT + 10, class: 'v-label' }, svg, 'no net error');
      // human agreement reference
      el('circle', { cx: x(HUMAN.nmne), cy: y(HUMAN.nmae), r: 6.5, fill: 'none', stroke: C.ink, 'stroke-width': 1.6 }, svg);
      el('text', { x: x(HUMAN.nmne) - 11, y: y(HUMAN.nmae) + 4, 'text-anchor': 'end', class: 'v-label-strong' }, svg, narrow ? 'annotator disagreement' : 'annotator-to-annotator disagreement');
      // ideal counter: no net error and no total error. nMAE 0 is off the log axis, so the star sits on its floor
      { const sx = x(0), sy = H - MB - 3; let d = '';
        for (let i = 0; i < 10; i++) { const a = -Math.PI / 2 + i * Math.PI / 5, q = i % 2 ? 3.4 : 8; d += (i ? 'L' : 'M') + (sx + q * Math.cos(a)).toFixed(1) + ' ' + (sy + q * Math.sin(a)).toFixed(1); }
        el('path', { d: d + 'Z', fill: '#ffd728', stroke: C.ink, 'stroke-width': 1, 'stroke-linejoin': 'round' }, svg);
        el('text', { x: sx + 13, y: sy + 2, class: 'v-label-strong' }, svg, 'ideal (0, 0)'); }
      const pts = [];
      B.forEach(b => {
        if (!shown[b.fam]) return;
        const col = FAM[b.fam][0], nud = NUDGE[`${b.fam}|${b.name}`] || [0, 0];
        const cx = x(b.nmne) + nud[0], cy = y(b.nmae) + nud[1], g = el('g', {}, svg);
        if (b.seeds > 1) {
          el('line', { x1: x(b.nmne - b.nmne_sd), x2: x(b.nmne + b.nmne_sd), y1: cy, y2: cy, stroke: col, 'stroke-width': 1.4, opacity: 0.45 }, g);
          el('line', { x1: cx, x2: cx, y1: y(Math.max(0.1, b.nmae - b.nmae_sd)), y2: y(b.nmae + b.nmae_sd), stroke: col, 'stroke-width': 1.4, opacity: 0.45 }, g);
        }
        const st = { fill: col, stroke: b.ours ? C.ink : '#fff', 'stroke-width': b.ours ? 1.6 : 1.2 }, r = b.ours ? 6 : 5;
        if (b.train === 'none') el('rect', Object.assign({ x: cx - r * 0.85, y: cy - r * 0.85, width: r * 1.7, height: r * 1.7, transform: `rotate(45 ${cx} ${cy})` }, st), g);
        else if (b.train === 'cfc') el('rect', Object.assign({ x: cx - r * 0.9, y: cy - r * 0.9, width: r * 1.8, height: r * 1.8 }, st), g);
        else el('circle', Object.assign({ cx, cy, r }, st), g);
        pts.push({ b, cx, cy });
      });
      // selective direct labels
      const lab = (name, fam, dx, dy, anchor, text) => { const p = pts.find(p => p.b.name === name && p.b.fam === fam); if (p) el('text', { x: p.cx + dx, y: p.cy + dy, 'text-anchor': anchor, class: 'v-label' }, svg, text || name); };
      lab('SAM 3 + ByteTrack', 'txt', 10, 4, 'start'); lab('Qwen3-VL-8B', 'txt', 10, 4, 'start'); lab('YOLOv5 + ByteTrack', 'det', 0, -12, 'middle');
      lab('CountVid', 'det', 22, -14, 'start', narrow ? 'CountGD, CountVid' : 'CountGD and CountVid, four variants');
      const ours = pts.filter(p => p.b.ours);
      if (ours.length) {
        const bx = Math.max(...ours.map(p => p.cx)) + 12, by = ours.reduce((s, p) => s + p.cy, 0) / ours.length + 4;
        el('text', { x: bx, y: by, class: 'v-label-strong' }, svg, narrow ? 'CrossCount' : 'CrossCount (ours)');
      }
      const hit = el('rect', { x: 0, y: 0, width: W, height: H - MB, fill: 'transparent' }, svg);
      function move(ev) {
        const box = svg.getBoundingClientRect(), k = W / box.width, px = (ev.clientX - box.left) * k, py = (ev.clientY - box.top) * k;
        let best = null, bd = 20 * 20;
        pts.forEach(p => { const d = (p.cx - px) ** 2 + (p.cy - py) ** 2; if (d < bd) { bd = d; best = p; } });
        if ((x(HUMAN.nmne) - px) ** 2 + (y(HUMAN.nmae) - py) ** 2 < bd) {
          tip.show('<b>Annotator-to-annotator disagreement</b>' + row('nMNE', signed(HUMAN.nmne)) + row('nMAE', HUMAN.nmae.toFixed(2)) + '<div>ADFG against CVe on clips both counted in full</div>', px / k, py / k); return;
        }
        if (!best) { tip.hide(); return; }
        const b = best.b, pm = (v, sd, s) => (s ? signed(v) : v.toFixed(2)) + (b.seeds > 1 ? ` ± ${sd.toFixed(2)}` : '');
        tip.show(`<b><span class="key" style="--k:${FAM[b.fam][0]}"></span>${b.name}</b>` + row('family', FAM[b.fam][1].toLowerCase()) + row('trained on', trainText(b)) +
          (b.ours ? row('labels', b.sup) : '') + row('nMNE', pm(b.nmne, b.nmne_sd, true)) + row('nMAE', pm(b.nmae, b.nmae_sd, false)), px / k, py / k);
      }
      hit.addEventListener('pointermove', move); hit.addEventListener('pointerdown', move);
      hit.addEventListener('pointerleave', () => tip.hide());
    }
    redraw = responsive(viz, draw);
    fig.querySelectorAll('button[data-fam]').forEach(btn => {
      btn.setAttribute('aria-pressed', 'true');
      btn.addEventListener('click', () => { const f = btn.dataset.fam; shown[f] = !shown[f]; btn.classList.toggle('is-active', shown[f]); btn.setAttribute('aria-pressed', shown[f]); redraw(); });
    });
    // table view
    const pm = (v, sd, n, s) => (s ? signed(v) : v.toFixed(2)) + (n > 1 ? ` ± ${sd.toFixed(2)}` : '');
    fig.querySelector('[data-role="table"]').innerHTML = '<table class="data"><thead><tr><th>Counter</th><th>Trained on</th><th>nMNE</th><th>nMAE</th></tr></thead><tbody>' +
      B.map(b => `<tr><td>${b.name}${b.ours && b.sup !== 'count' ? ', ' + b.sup : ''} <span class="dim">(${FAM[b.fam][1].toLowerCase()})</span></td><td>${trainText(b)}</td><td>${pm(b.nmne, b.nmne_sd, b.seeds, true)}</td><td>${pm(b.nmae, b.nmae_sd, b.seeds, false)}</td></tr>`).join('') +
      `<tr><td>Annotator-to-annotator disagreement</td><td>–</td><td>${signed(HUMAN.nmne)}</td><td>${HUMAN.nmae.toFixed(2)}</td></tr></tbody></table>`;
  })();

  // ------------------------------------------------------------------ figure: supervision
  (function supervision() {
    const fig = document.getElementById('fig-supervision');
    if (!fig || !D) return;
    const R = D.arms.rows, viz = fig.querySelector('[data-role="viz"]'), sub = fig.querySelector('[data-role="sub"]'), tip = tooltip(viz);
    const BLOCKS = [['interval', 'count + interval'], ['count', 'count'], ['time', 'count + time'], ['xyt', 'count + xyt']];
    const SETS = [['cve574', C.s1, 'CVe-574'], ['adfg574', C.s3, 'ADFG-574'], ['adfg11k', C.s2, 'ADFG-11k']];
    const SUBS = { nmae: 'Total error on the LADS test set. Lower is better. The line marks the disagreement between two annotators.',
                   nmne: 'Error in net upstream passage on the LADS test set. Zero is best, and a negative value is an undercount.' };
    let mode = 'nmae', grow = 0, apply = () => {}, stop = () => {}, redraw = () => {};
    function draw(W) {
      viz.querySelectorAll('svg').forEach(s => s.remove());
      const narrow = W < 520, ML = 40, MR = 6, MT = 14, MB = 52, H = narrow ? 292 : 322;
      const [Y0, Y1] = mode === 'nmae' ? [0, 0.65] : [-0.5, 0.25];
      const y = v => H - MB - (v - Y0) / (Y1 - Y0) * (H - MB - MT);
      const svg = el('svg', { viewBox: `0 0 ${W} ${H}`, role: 'img', 'aria-label': 'Bar chart of CrossCount error by label type and training set.' }, viz);
      viz.insertBefore(svg, viz.firstChild);
      (mode === 'nmae' ? [0, 0.2, 0.4, 0.6] : [-0.4, -0.2, 0, 0.2]).forEach(v => {
        el('line', { x1: ML, x2: W - MR, y1: y(v), y2: y(v), class: v === 0 ? 'v-axis' : 'v-grid' }, svg);
        el('text', { x: ML - 7, y: y(v) + 3.5, 'text-anchor': 'end', class: 'v-tick' }, svg, mode === 'nmae' ? v.toFixed(1) : (v === 0 ? '0' : signed(v, 1)));
      });
      if (mode === 'nmae') {
        el('line', { x1: ML, x2: W - MR, y1: y(0.14), y2: y(0.14), stroke: C.ink, 'stroke-width': 1, 'stroke-dasharray': '4 3' }, svg);
        el('text', { x: ML - 7, y: y(0.14) + 3.5, 'text-anchor': 'end', class: 'v-tick', style: 'fill:#111' }, svg, '0.14');
      }
      const bw = (W - ML - MR) / BLOCKS.length, barW = Math.min(30, (bw - 22) / 3), items = [];
      BLOCKS.forEach(([key, name], bi) => {
        const cx = ML + bw * (bi + 0.5);
        el('text', { x: cx, y: H - MB + 16, 'text-anchor': 'middle', class: 'v-label' }, svg, narrow ? name.replace('count + ', '+ ') : name);
        const rows = SETS.map(s => [s, R.find(r => r.block === key && r.set === s[0])]).filter(p => p[1]);
        rows.forEach(([s, r], k) => {
          const bx = cx + (k - (rows.length - 1) / 2) * (barW + 2) - barW / 2, v = r[mode], sd = r[mode + '_sd'];
          const rect = el('path', { fill: s[1] }, svg);
          const extra = el('g', { opacity: 0 }, svg);
          if (r.n > 1) el('line', { x1: bx + barW / 2, x2: bx + barW / 2, y1: y(v - sd), y2: y(v + sd), stroke: C.ink, 'stroke-width': 1.2 }, extra);
          r.seeds.forEach((sv, j) => el('circle', { cx: bx + barW / 2 + (j - (r.seeds.length - 1) / 2) * Math.min(6, barW / 4), cy: y(sv[mode === 'nmae' ? 1 : 0]), r: 2.1, fill: '#fff', stroke: C.ink, 'stroke-width': 1 }, extra));
          const vals = r.seeds.map(sv => sv[mode === 'nmae' ? 1 : 0]).concat([v + sd, v - sd]);
          if (!narrow) el('text', { x: bx + barW / 2, y: (v >= 0 ? y(Math.max(...vals)) - 7 : y(Math.min(...vals)) + 16), 'text-anchor': 'middle', class: 'v-tick', style: 'fill:#111' }, extra, mode === 'nmae' ? v.toFixed(2) : signed(v));
          items.push({ rect, extra, bx, v, r, s });
        });
      });
      const ay = H - 11, ax0 = ML + bw * 0.5, ax1 = ML + bw * (BLOCKS.length - 0.5), amid = (ax0 + ax1) / 2, half = narrow ? 68 : 74;
      el('line', { x1: ax0, x2: amid - half, y1: ay, y2: ay, class: 'v-axis' }, svg);
      el('line', { x1: amid + half, x2: ax1 - 6, y1: ay, y2: ay, class: 'v-axis' }, svg);
      el('path', { d: `M${ax1} ${ay} l-8 -4 v8 Z`, fill: C.muted }, svg);
      el('text', { x: amid, y: ay + 4, 'text-anchor': 'middle', class: 'v-axis-title' }, svg, 'increasing supervision');
      apply = () => items.forEach(it => {
        const y0 = y(0), y1 = y(it.v * grow), top = Math.min(y0, y1), h = Math.max(0.5, Math.abs(y1 - y0)), rr = Math.min(4, h, barW / 2), up = it.v >= 0;
        it.rect.setAttribute('d', up
          ? `M${it.bx} ${top + h} V${top + rr} Q${it.bx} ${top} ${it.bx + rr} ${top} H${it.bx + barW - rr} Q${it.bx + barW} ${top} ${it.bx + barW} ${top + rr} V${top + h} Z`
          : `M${it.bx} ${top} V${top + h - rr} Q${it.bx} ${top + h} ${it.bx + rr} ${top + h} H${it.bx + barW - rr} Q${it.bx + barW} ${top + h} ${it.bx + barW} ${top + h - rr} V${top} Z`);
        it.extra.setAttribute('opacity', Math.max(0, (grow - 0.8) * 5));
      });
      apply();
      const hit = el('rect', { x: ML, y: 0, width: W - ML - MR, height: H - MB, fill: 'transparent' }, svg);
      function move(ev) {
        const box = svg.getBoundingClientRect(), k = W / box.width, px = (ev.clientX - box.left) * k;
        let best = null, bd = 1e9;
        items.forEach(it => { const d = Math.abs(it.bx + barW / 2 - px); if (d < bd) { bd = d; best = it; } });
        if (!best || bd > barW) { tip.hide(); return; }
        const r = best.r, name = BLOCKS.find(b => b[0] === r.block)[1], pm = (v, sd, s) => (s ? signed(v) : v.toFixed(2)) + (r.n > 1 ? ` ± ${sd.toFixed(2)}` : '');
        tip.show(`<b><span class="key" style="--k:${best.s[1]}"></span>${best.s[2]}, ${name}</b>` + row('nMAE', pm(r.nmae, r.nmae_sd, false)) + row('nMNE', pm(r.nmne, r.nmne_sd, true)) + row('seeds', r.n), px / k, (ev.clientY - box.top));
      }
      hit.addEventListener('pointermove', move); hit.addEventListener('pointerdown', move);
      hit.addEventListener('pointerleave', () => tip.hide());
    }
    const run = () => { stop(); grow = 0; apply(); stop = animate(900, p => { grow = p; apply(); }); };
    sub.textContent = SUBS[mode];
    redraw = responsive(viz, draw);
    onceVisible(fig, run);
    segmented(fig, m => { mode = m; sub.textContent = SUBS[m]; redraw(); run(); });
    fig.querySelector('[data-role="replay"]').addEventListener('click', run);
  })();

  // ------------------------------------------------------------------ figure: across years
  (function cross() {
    const fig = document.getElementById('fig-cross');
    if (!fig || !D) return;
    const m = fig.querySelector('[data-role="matrix"]'), years = [2018, 2021];
    html('div', 'mh', m, '');
    years.forEach(yv => html('div', 'mh', m, `tested on ${yv}`));
    years.forEach(tr => {
      html('div', 'mh', m, `trained on ${tr}`);
      years.forEach(te => {
        const c = D.cross.find(r => r.train === tr && r.test === te);
        const t = (Math.log10(c.nmae) - Math.log10(0.25)) / (Math.log10(2.2) - Math.log10(0.25));
        const cell = html('div', 'mcell' + (t > 0.55 ? ' dark' : ''), m);
        cell.style.setProperty('--k', lerpColor(BLUES, t * 0.92));
        cell.innerHTML = `<b>${c.nmae.toFixed(2)}</b><span>nMAE ± ${c.nmae_sd.toFixed(2)}</span><span>nMNE ${signed(c.nmne)} ± ${c.nmne_sd.toFixed(2)}</span>`;
      });
    });
  })();

  // ------------------------------------------------------------------ citation
  (function cite() {
    const btn = document.getElementById('copy-bib'), pre = document.getElementById('bibtex');
    if (!btn || !pre) return;
    let timer = 0;
    const done = ok => {
      btn.textContent = ok ? 'Copied' : 'Select & copy'; btn.classList.toggle('is-copied', ok);
      clearTimeout(timer); timer = setTimeout(() => { btn.textContent = 'Copy'; btn.classList.remove('is-copied'); }, 1800);
    };
    btn.addEventListener('click', async () => {
      try { await navigator.clipboard.writeText(pre.textContent); done(true); }
      catch (e) { const r = document.createRange(); r.selectNodeContents(pre); const s = getSelection(); s.removeAllRanges(); s.addRange(r); done(false); }
    });
  })();
})();
