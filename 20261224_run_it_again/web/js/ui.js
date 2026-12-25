// Shared parts for every experiment. An experiment gets one `ui` object, see DevLog-001.
export const el = (tag, props = {}, ...kids) => {
  const e = Object.assign(document.createElement(tag), props);
  for (const k of kids.flat()) e.append(k);
  return e;
};
export const COLORS = ['#338ced', '#e76624', '#00a888', '#d28e05'];

// one popover for the whole page
const tip = el('div', { id: 'tip', hidden: true, role: 'tooltip' });
document.body.append(tip);
let owner = null;
const hideTip = () => { tip.hidden = true; owner?.setAttribute('aria-expanded', 'false'); owner = null; };
function showTip(b, text) {
  owner?.setAttribute('aria-expanded', 'false');
  tip.textContent = text; tip.hidden = false; owner = b; b.setAttribute('aria-expanded', 'true');
  const r = b.getBoundingClientRect(), w = tip.offsetWidth, h = tip.offsetHeight;
  tip.style.left = Math.max(10, Math.min(innerWidth - w - 10, r.left - 12)) + 'px';
  tip.style.top = (r.bottom + h + 10 > innerHeight && r.top > h + 10 ? r.top - h - 8 : r.bottom + 8) + 'px';
}
addEventListener('keydown', (e) => { if (e.key === 'Escape') hideTip(); });
addEventListener('scroll', hideTip, true);
document.addEventListener('pointerdown', (e) => { if (owner && e.target !== owner) hideTip(); });
export function info(text, about) {
  const b = el('button', { className: 'i', type: 'button', textContent: 'i' });
  b.setAttribute('aria-label', about ? `About ${about}` : 'More'); b.setAttribute('aria-describedby', 'tip'); b.setAttribute('aria-expanded', 'false');
  b.onclick = () => (owner === b ? hideTip() : showTip(b, text));
  b.onpointerenter = (e) => { if (e.pointerType === 'mouse') showTip(b, text); };
  b.onpointerleave = (e) => { if (e.pointerType === 'mouse') hideTip(); };
  return b;
}

// a power of ten with raised digits
const ten = (e) => '10' + String(+e).replace(/[-\d]/g, (c) => (c === '-' ? '\u207b' : '\u2070\u00b9\u00b2\u00b3\u2074\u2075\u2076\u2077\u2078\u2079'[c]));
// a rounded number with thin spaces between thousands
export function num(v, digits = 3) {
  if (!Number.isFinite(v)) return 'N/A';
  const a = Math.abs(v);
  if (a && (a >= 1e7 || a < 1e-4)) { const [m, e] = v.toExponential(digits - 1).split('e'); return `${m} x ${ten(e)}`; }
  const d = a >= 1 ? Math.max(0, digits - 1 - Math.floor(Math.log10(a))) : Math.min(8, digits - 1 - Math.floor(Math.log10(a || 1)));
  const [i, f] = (+v.toPrecision(Math.max(digits, 1))).toFixed(d).split('.');
  return i.replace(/\B(?=(\d{3})+(?!\d))/g, '\u2009') + (f ? '.' + f : '');
}

export function makeUI({ stage, panel, slug, onAnswer }) {
  const loops = new Set(), redraws = new Set();
  let raf = 0, last = 0, alive = true;
  const tick = (t) => {
    if (!alive) return;
    const dt = Math.max(0, Math.min(0.05, (t - last) / 1000 || 0)); last = t;
    if (!document.hidden) for (const f of loops) f(dt, t / 1000);
    raf = requestAnimationFrame(tick);
  };
  const put = (where, node) => { (where === 'stage' ? stage : panel).append(node); return node; };

  const ui = {
    el, num, info, COLORS,

    /** Section heading in the panel. */
    heading: (text, tipText) => put('panel', el('h2', {}, text, ...(tipText ? [info(tipText, text)] : []))),
    text: (text, where = 'panel') => put(where, el('p', { textContent: text })),

    /** Drawing area. draw(ctx, w, h) works in CSS pixels. drag({x, y, w, h, type}) with type down, move, up.
     *  On a touch screen vertical swipes scroll the page, except where the optional grab(p) returns true. */
    canvas({ ratio = 2, minHeight = 0, label, draw, drag, grab, caption, where = 'stage' }) {
      const c = el('canvas'), fig = el('figure', {}, c);
      if (caption) fig.append(el('figcaption', { textContent: caption }));
      c.setAttribute('role', 'img'); c.setAttribute('aria-label', label ?? '');
      let w = 0, h = 0;
      const redraw = () => {
        if (!w) return;
        const g = c.getContext('2d'), s = c.width / w;
        g.setTransform(s, 0, 0, s, 0, 0); g.clearRect(0, 0, w, h); g.font = '13px system-ui, sans-serif';
        draw(g, w, h);
      };
      const fit = () => {
        w = c.clientWidth || fig.clientWidth; if (!w) return;
        h = Math.max(minHeight, Math.round(w / ratio)); const s = Math.min(2, devicePixelRatio || 1);
        c.style.height = h + 'px'; c.width = Math.round(w * s); c.height = Math.round(h * s); redraw();
      };
      new ResizeObserver(() => { if (c.clientWidth !== w) fit(); }).observe(fig);
      if (drag) {
        c.style.touchAction = 'pan-y'; c.style.cursor = 'grab';
        const spot = (e, type) => { const r = c.getBoundingClientRect(); return { x: e.clientX - r.left, y: e.clientY - r.top, w, h, type, event: e }; };
        // A finger may only want to scroll the page: its press counts once it moves sideways, keeps moving after the browser could have started to scroll, or lifts (a tap).
        let id = null, wait = null, moves = 0, last = null;
        const start = () => { const p = wait; wait = null; if (p) drag(p); };
        c.onpointerdown = (e) => {
          if (id !== null || e.button) return;
          id = e.pointerId; c.setPointerCapture(id); last = wait = spot(e, 'down'); moves = 0;
          if (e.pointerType !== 'touch' || c.style.touchAction === 'none' || grab?.(last)) start();
        };
        c.onpointermove = (e) => {
          if (e.pointerId !== id) return;
          const p = spot(e, 'move');
          if (wait) { if (++moves < 3 && Math.abs(p.x - wait.x) <= Math.abs(p.y - wait.y)) return; start(); }
          drag(last = p);
        };
        c.onpointerup = (e) => { if (e.pointerId !== id) return; id = null; start(); drag(spot(e, 'up')); };
        // taken over by scrolling: nothing happened unless the drag had begun
        c.onpointercancel = (e) => { if (e.pointerId !== id) return; id = null; if (wait) wait = null; else drag({ ...last, type: 'up', event: e }); };
        // where grab(p) is true a finger drags in every direction instead of scrolling
        if (grab) c.addEventListener('touchstart', (e) => { if (e.touches.length === 1 && grab(spot(e.touches[0], 'down'))) e.preventDefault(); }, { passive: false });
      }
      put(where, fig); redraws.add(redraw); requestAnimationFrame(fit);
      return { canvas: c, figure: fig, redraw, get w() { return w; }, get h() { return h; } };
    },

    /** Slider with label and value. Arrow keys work. `log: true` for a logarithmic scale. Returns {value, set}. */
    slider({ label, min, max, step, value, unit = '', digits = 3, format, tip: tipText, log = false, onInput }) {
      const f = format ?? ((v) => num(v, digits) + (unit ? ' ' + unit : ''));
      const to = (v) => (log ? Math.log10(v) : v), from = (v) => (log ? 10 ** v : v);
      const input = el('input', { type: 'range', min: to(min), max: to(max), step: log ? (Math.log10(max) - Math.log10(min)) / 500 : (step ?? (max - min) / 500) });
      const out = el('output'), lab = el('label', { textContent: label });
      input.id = `c${Math.random().toString(36).slice(2, 9)}`; lab.htmlFor = input.id; input.value = to(value);
      const show = () => { const v = from(+input.value); out.textContent = f(v); input.setAttribute('aria-valuetext', out.textContent); return v; };
      const s = { get value() { return from(+input.value); }, set(v, quiet = false) { input.value = to(v); show(); if (!quiet) onInput?.(s.value); }, input, enable(on) { input.disabled = !on; } };
      // a finger that starts on a slider and scrolls the page leaves the value alone
      let held = null;
      const go = () => { show(); onInput?.(s.value); }, free = () => { const q = held; held = null; if (q?.changed) go(); };
      input.oninput = () => { if (held) held.changed = true; else go(); };
      input.onpointerdown = (e) => { if (e.pointerType === 'touch') held = { x: e.clientX, y: e.clientY, from: input.value, changed: false }; };
      input.onpointermove = (e) => { if (held && Math.abs(e.clientX - held.x) > Math.abs(e.clientY - held.y)) free(); };
      input.onpointerup = free;
      input.onpointercancel = () => { if (held) { input.value = held.from; held = null; } };
      input.setAttribute('aria-label', label);
      if (tipText) lab.append(info(tipText, label));
      show(); put('panel', el('div', { className: 'ctl' }, lab, input, out));
      return s;
    },

    /** Row of buttons: ui.buttons({Label: fn, ...}, {main: 'Label'}) returns the elements by label. */
    buttons(map, { main } = {}) {
      const r = {}, row = el('div', { className: 'row' });
      for (const [k, fn] of Object.entries(map)) { r[k] = el('button', { type: 'button', textContent: k, onclick: fn, className: k === main ? 'main' : '' }); row.append(r[k]); }
      put('panel', row); return r;
    },

    /** One of several. options: {key: label}, or [[key, label], ...] to fix the order when keys are numbers. Returns {value, set}. */
    choice({ options, value, onChange }) {
      const box = el('div', { className: 'seg', role: 'group' }), bs = {}; let v = value;
      const paint = () => { for (const k in bs) bs[k].setAttribute('aria-pressed', String(k === String(v))); };
      const set = (k, quiet) => { v = k; paint(); if (!quiet) onChange?.(k); };
      for (const [k, t] of Array.isArray(options) ? options : Object.entries(options)) box.append(bs[k] = el('button', { type: 'button', textContent: t, onclick: () => set(k) }));
      paint(); put('panel', box); return { get value() { return v; }, set };
    },

    toggle({ label, value = false, tip: tipText, onChange }) {
      const c = el('input', { type: 'checkbox', checked: value, onchange: () => onChange?.(c.checked) });
      put('panel', el('div', { className: 'row' }, el('label', {}, c, label), ...(tipText ? [info(tipText, label)] : [])));
      return { get value() { return c.checked; }, set(v) { c.checked = v; onChange?.(v); } };
    },

    /** Named reading. Returns a function that sets the text. */
    readout(label, tipText) {
      const b = el('b', { textContent: '-' });
      put('panel', el('div', { className: 'read' }, el('span', {}, label, ...(tipText ? [info(tipText, label)] : [])), b));
      return (t) => { if (b.textContent !== t) b.textContent = t; };
    },

    /** Notebook of measurements. add([cells]) appends a row. */
    table(cols, { empty = 'No readings yet' } = {}) {
      const body = el('tbody'), rows = [], none = el('p', { className: 'by', textContent: empty });
      const wrap = el('div', { className: 'scroll', hidden: true }, el('table', {}, el('thead', {}, el('tr', {}, cols.map((c) => el('th', { textContent: c })))), body));
      put('panel', none); put('panel', wrap);
      const paint = () => { none.hidden = rows.length > 0; wrap.hidden = !rows.length; };
      return { rows, add(r) { rows.push(r); body.append(el('tr', {}, r.map((c) => el('td', { textContent: c })))); paint(); wrap.scrollTop = 1e6; }, clear() { rows.length = 0; body.replaceChildren(); paint(); } };
    },

    /** Plot. series() returns [{points: [[x, y, err?]], line, dots, color, name, dash}]. xlim, ylim: [a, b] or function; ylog, xlog. */
    plot({ x, y, xlim, ylim, xlog, ylog, series, ratio = 2.2, minHeight = 200, label, where = 'stage', click }) {
      const g2 = ui.canvas({ ratio, minHeight, label: label ?? `${y} against ${x}`, where, draw(g, w, h) {
        const S = series().filter((s) => s.points.length), L = 62, R = 14, B = 42, keys = []; let kx = L, ky = 17;
        S.forEach((s, i) => { if (!s.name) return; const wd = 34 + g.measureText(s.name).width; if (kx > L && kx + wd - 16 > w) { kx = L; ky += 17; } keys.push([kx, ky, s.name, s.color ?? COLORS[i % 4]]); kx += wd; });
        const T = keys.length ? ky + 11 : 12;
        const all = S.flatMap((s) => s.points), ext = (k, lg) => { const v = all.map((p) => p[k]).filter((q) => Number.isFinite(q) && (!lg || q > 0)); let a = Math.min(...v), b = Math.max(...v); if (!v.length) [a, b] = lg ? [1, 10] : [0, 1]; if (a === b) { a -= Math.abs(a) * 0.1 || 1; b += Math.abs(b) * 0.1 || 1; } return lg ? [a / 1.3, b * 1.3] : [a - (b - a) * 0.06, b + (b - a) * 0.06]; };
        const get = (q, k, lg) => (typeof q === 'function' ? q() : q) ?? ext(k, lg), X = get(xlim, 0, xlog), Y = get(ylim, 1, ylog);
        const lg = (v, on) => (on ? Math.log10(v) : v), sx = (v) => L + (lg(v, xlog) - lg(X[0], xlog)) / (lg(X[1], xlog) - lg(X[0], xlog)) * (w - L - R), sy = (v) => h - B - (lg(v, ylog) - lg(Y[0], ylog)) / (lg(Y[1], ylog) - lg(Y[0], ylog)) * (h - T - B);
        g2.toX = (px) => { const f = (px - L) / (w - L - R), v = lg(X[0], xlog) + f * (lg(X[1], xlog) - lg(X[0], xlog)); return xlog ? 10 ** v : v; };
        g2.sx = sx; g2.sy = sy;
        g.strokeStyle = '#2e2e2e'; g.fillStyle = '#a3a3a3'; g.lineWidth = 1;
        g.textAlign = 'center'; for (const v of ticks(X, xlog, Math.max(3, (w - L) / 90))) { g.beginPath(); g.moveTo(sx(v), T); g.lineTo(sx(v), h - B); g.stroke(); const t = label1(v), m = g.measureText(t).width / 2 + 3; g.fillText(t, Math.max(m, Math.min(w - m, sx(v))), h - B + 17); }
        g.textAlign = 'right'; for (const v of ticks(Y, ylog, Math.max(3, (h - T - B) / 42))) { g.beginPath(); g.moveTo(L, sy(v)); g.lineTo(w - R, sy(v)); g.stroke(); g.fillText(label1(v), L - 7, sy(v) + 4); }
        g.textAlign = 'center'; g.fillText(x, (L + w - R) / 2, h - 7); g.save(); g.translate(13, (T + h - B) / 2); g.rotate(-Math.PI / 2); g.fillText(y, 0, 0); g.restore();
        g.save(); g.beginPath(); g.rect(L, T - 4, w - L - R + 1, h - T - B + 8); g.clip();
        S.forEach((s, i) => {
          const c = s.color ?? COLORS[i % 4]; g.strokeStyle = g.fillStyle = c; g.lineWidth = 2;
          if (s.line ?? !s.dots) { g.setLineDash(s.dash ? [5, 4] : []); g.beginPath(); let up = true; for (const [a, b] of s.points) { if (!Number.isFinite(b)) { up = true; continue; } up ? g.moveTo(sx(a), sy(b)) : g.lineTo(sx(a), sy(b)); up = false; } g.stroke(); g.setLineDash([]); }
          if (s.dots) for (const [a, b, e] of s.points) { g.fillRect(sx(a) - 3.5, sy(b) - 3.5, 7, 7); if (e) { g.lineWidth = 1.5; g.beginPath(); g.moveTo(sx(a), sy(b - e)); g.lineTo(sx(a), sy(b + e)); g.stroke(); } }
        });
        g.restore();
        g.textAlign = 'left'; for (const [a, b, t, c] of keys) { g.fillStyle = c; g.fillRect(a, b - 6, 12, 4); g.fillStyle = '#cfcfcf'; g.fillText(t, a + 17, b); }
      }, drag: click ? (p) => { if (p.type !== 'up') click(g2.toX(p.x), p); } : undefined });
      return g2;
    },

    /** f(dt, t) each frame while the page is visible. Returns a stop function. */
    loop(f) { loops.add(f); if (!raf) { last = performance.now(); raf = requestAnimationFrame(tick); } return () => loops.delete(f); },
    calm: matchMedia('(prefers-reduced-motion: reduce)').matches,

    /** The visitor's result, in the unit given in the json. Call it when the data suffice; again to update. */
    answer: (value, err) => onAnswer(value, err),
    /** Repeatable noise: const r = ui.random(1); r() uniform, r.normal(), r.poisson(mean). */
    random,
    redrawAll: () => redraws.forEach((f) => f()),
    destroy() { alive = false; cancelAnimationFrame(raf); },
  };
  return ui;
}

const label1 = (v) => { const a = Math.abs(v); if (a && (a >= 1e5 || a < 1e-3)) { const [m, e] = v.toExponential().split('e'); return (+(+m).toFixed(2) === 1 ? '' : +(+m).toFixed(2) + 'x') + ten(e); } return String(+v.toPrecision(6)); };
export function ticks([a, b], log, n) {
  if (a > b) [a, b] = [b, a];
  const r = [];
  if (log) { const wide = Math.log10(b / a) > 2; for (let e = Math.floor(Math.log10(a)); e <= Math.log10(b); e++) for (const m of wide ? [1] : [1, 2, 5]) { const v = m * 10 ** e; if (v >= a && v <= b) r.push(+v.toPrecision(3)); } return r; }
  const raw = (b - a) / n, p = 10 ** Math.floor(Math.log10(raw)), s = [1, 2, 5, 10].find((m) => m * p >= raw) * p;
  for (let k = Math.ceil(a / s - 1e-9); k * s <= b + 1e-9 * s; k++) r.push(+(k * s).toPrecision(12));
  return r;
}

export function random(seed = 1) {
  let a = seed >>> 0 || 1;
  const r = () => { a = (a + 0x6d2b79f5) | 0; let t = Math.imul(a ^ (a >>> 15), 1 | a); t = (t + Math.imul(t ^ (t >>> 7), 61 | t)) ^ t; return ((t ^ (t >>> 14)) >>> 0) / 4294967296; };
  r.normal = () => Math.sqrt(-2 * Math.log(1 - r())) * Math.cos(2 * Math.PI * r());
  r.poisson = (m) => { if (m > 50) return Math.max(0, Math.round(m + Math.sqrt(m) * r.normal())); const L = Math.exp(-m); let k = 0, p = r(); while (p > L) { k++; p *= r(); } return k; };
  return r;
}

/** Colour of a wavelength in nm as [r, g, b] 0..255; for display only (approximation, black outside 380 to 750). */
export function wavelengthRGB(nm, k = 1) {
  let r = 0, g = 0, b = 0;
  if (nm >= 380 && nm < 440) { r = (440 - nm) / 60; b = 1; } else if (nm < 490 && nm >= 440) { g = (nm - 440) / 50; b = 1; } else if (nm < 510 && nm >= 490) { g = 1; b = (510 - nm) / 20; } else if (nm < 580 && nm >= 510) { r = (nm - 510) / 70; g = 1; } else if (nm < 645 && nm >= 580) { r = 1; g = (645 - nm) / 65; } else if (nm >= 645 && nm <= 750) r = 1;
  const f = nm < 420 ? 0.3 + 0.7 * (nm - 380) / 40 : nm > 700 ? 0.3 + 0.7 * (750 - nm) / 50 : 1;
  return [r, g, b].map((v) => Math.round(255 * Math.max(0, Math.min(1, v * f * k)) ** 0.8));
}
