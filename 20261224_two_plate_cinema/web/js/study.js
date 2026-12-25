const $ = (s) => document.querySelector(s);
const d = await fetch('data/study.json').then((r) => { if (!r.ok) throw r; return r.json(); }).catch(() => null);
if (!d) { // text stays readable without data
  $('#reels').textContent = 'The study data could not be loaded.';
  throw new Error('study.json missing');
}
const C = ['#338ced', '#e76624', '#00a888', '#d28e05'];
const NAME = {clock: 'Clock', horse: 'Horse', earth: 'Earth', snow: 'Snow crystal'};
const REELS = Object.keys(d.reels);
const pct = (v, n = 1) => (v * 100).toFixed(n) + ' %';
const table = (head, rows) => `<table><thead><tr>${head.map((h) => `<th>${h}</th>`).join('')}</tr></thead><tbody>${
  rows.map((r) => `<tr>${r.map((c) => `<td>${c ?? 'N/A'}</td>`).join('')}</tr>`).join('')}</tbody></table>`;

const tip = $('#tip');
function hover(el) {
  const at = (e) => {
    const t = e.target.closest('[data-tip]');
    if (!t) { tip.hidden = true; return; }
    tip.textContent = t.dataset.tip;
    tip.hidden = false;
    const w = tip.offsetWidth, h = tip.offsetHeight;
    tip.style.left = Math.min(e.clientX + 14, innerWidth - w - 6) + 'px';
    tip.style.top = Math.max(6, e.clientY - h - 12) + 'px';
  };
  el.addEventListener('pointermove', at);
  el.addEventListener('pointerdown', at);
  el.addEventListener('pointerleave', (e) => { if (e.pointerType === 'mouse') tip.hidden = true; });
}
document.addEventListener('pointerdown', (e) => { if (!e.target.closest('[data-tip]')) tip.hidden = true; });
const mark = (shape, x, y, c, r = 4.5) => shape === 0 ? `<circle cx="${x}" cy="${y}" r="${r}" fill="${c}"/>`
  : shape === 1 ? `<rect x="${x - r}" y="${y - r}" width="${2 * r}" height="${2 * r}" fill="${c}"/>`
    : `<path d="M${x} ${y - r * 1.25}L${x + r * 1.2} ${y + r}L${x - r * 1.2} ${y + r}Z" fill="${c}"/>`;

// capacity
const sizes = [...new Set(d.capacity.map((q) => q.pixels))].sort((a, b) => a - b);
const groups = {};
for (const q of d.capacity.filter((p) => p.frames > 1)) ((groups[`${q.plates}|${q.pixels}`] ??= {})[q.frames] ??= []).push(q);
const mean = (a) => a.reduce((s, v) => s + v, 0) / a.length;
function capacity(key) {
  const narrow = innerWidth < 620;
  const W = narrow ? 420 : 900, H = narrow ? 330 : 400, L = 52, R = 16, T = 12, B = 44;
  const xs = d.capacity.filter((q) => q.frames > 1).map((q) => q[key]);
  const lo = Math.log10(Math.min(...xs) * 0.8), hi = Math.log10(Math.max(...xs) * 1.25);
  const X = (v) => L + (Math.log10(v) - lo) / (hi - lo) * (W - L - R), y0 = 0, Y = (v) => T + (1 - v) / (1 - y0) * (H - T - B);
  let s = '';
  for (let v = y0; v <= 1.001; v += 0.2) s += `<line x1="${L}" x2="${W - R}" y1="${Y(v)}" y2="${Y(v)}" stroke="#2e2e2e"/><text x="${L - 8}" y="${Y(v) + 4}" text-anchor="end">${v.toFixed(1)}</text>`;
  for (let e = Math.floor(lo); e <= hi; e++) for (const m of [1, 2, 5]) {
    const v = m * 10 ** e, q = Math.log10(v);
    if (q >= lo && q <= hi) s += `<text x="${X(v)}" y="${H - B + 18}" text-anchor="middle">${+v.toPrecision(1)}</text><line x1="${X(v)}" x2="${X(v)}" y1="${T}" y2="${H - B}" stroke="#2e2e2e"/>`;
  }
  s += `<text x="${(L + W - R) / 2}" y="${H - 8}" text-anchor="middle">${key === 'frames' ? 'Pictures stored' : 'Picture samples per plate pixel'}</text>`;
  s += `<text transform="translate(14 ${(T + H - B) / 2}) rotate(-90)" text-anchor="middle">Correlation, specific part</text>`;
  let dots = '';
  for (const [g, byK] of Object.entries(groups)) {
    const [pl, px] = g.split('|').map(Number), c = C[pl - 2], sh = sizes.indexOf(px);
    const pts = Object.values(byK).map((a) => ({x: a[0][key], y: mean(a.map((q) => q.corr_specific)), a})).sort((p, q) => p.x - q.x);
    s += `<polyline fill="none" stroke="${c}" stroke-width="2" points="${pts.map((p) => `${X(p.x)},${Y(p.y)}`).join(' ')}"/>`;
    for (const p of pts) {
      const q = p.a[0];
      const txt = `${pl} plates, ${px} x ${px} pixels\n${q.frames} pictures\n${q.load.toPrecision(3)} samples per plate pixel\ncorrelation of what is specific to each picture ${p.y.toFixed(3)}${p.a.length > 1 ? ` (${p.a.length} runs)` : ''}\nplain correlation ${mean(p.a.map((v) => v.corr)).toFixed(3)}, average picture alone ${mean(p.a.map((v) => v.corr_floor)).toFixed(3)}\npeak signal to noise ${mean(p.a.map((v) => v.psnr_db)).toFixed(1)} dB`;
      dots += `<g data-tip="${txt}">${mark(sh, X(p.x), Y(p.y), c)}<circle cx="${X(p.x)}" cy="${Y(p.y)}" r="12" fill="transparent"/></g>`;
    }
  }
  const line = (c) => `<svg viewBox="0 0 26 10"><line x1="0" x2="26" y1="5" y2="5" stroke="${c}" stroke-width="2"/></svg>`;
  const key1 = [2, 3].map((p) => `<span>${line(C[p - 2])}${p} plates</span>`).join('');
  const key2 = sizes.map((p, i) => `<span><svg viewBox="0 0 26 10">${mark(i, 13, 5, '#9c9c9c', 4)}</svg>${p} x ${p} pixels</span>`).join('');
  $('#cap').innerHTML = `<div class="key">${key1}${key2}</div><svg viewBox="0 0 ${W} ${H}" role="img" aria-label="Correlation against ${key}">${s}${dots}</svg>`;
}
let capKey = 'frames';
capacity(capKey);
hover($('#cap'));
document.querySelectorAll('[data-x]').forEach((b) => b.addEventListener('click', () => {
  document.querySelectorAll('[data-x]').forEach((q) => q.classList.toggle('on', q === b));
  capacity(capKey = b.dataset.x);
}));
addEventListener('resize', () => capacity(capKey));
$('#captable').innerHTML = table(['Plates', 'Pixels', 'Pictures', 'Samples per plate pixel', 'Runs', 'Specific correlation', 'Plain correlation', 'Average picture alone', 'Light in picture'],
  Object.values(groups).flatMap((g) => Object.values(g)).map((a) => [a[0].plates, a[0].pixels, a[0].frames, a[0].load.toPrecision(3), a.length,
    mean(a.map((q) => q.corr_specific)).toFixed(3), mean(a.map((q) => q.corr)).toFixed(3), mean(a.map((q) => q.corr_floor)).toFixed(3), pct(mean(a.map((q) => q.efficiency)))]));

// tolerance
const TOL = {shift_um: ['Sideways shift', 'µm'], rotation_mrad: ['Rotation error', 'mrad'], extra_gap_um: ['Gap error', 'µm'],
  etch_depth_percent: ['Etch depth error', '%'], wavelength_nm: ['Wavelength error', 'nm']};
const tolReels = REELS.filter((r) => d.tolerance[r]);
$('#tol').innerHTML = Object.entries(TOL).map(([k, [name, unit]]) => {
  const W = 320, H = 210, L = 40, R = 12, T = 28, B = 34;
  const all = tolReels.flatMap((r) => (d.tolerance[r][k] ?? []).map((p) => p[0]));
  const a = Math.min(...all), b = Math.max(...all);
  const X = (v) => L + (v - a) / (b - a) * (W - L - R), Y = (v) => T + (1 - v) * (H - T - B);
  let s = `<text class="lab" x="${L}" y="17">${name}</text>`;
  for (const v of [0, 0.5, 1]) s += `<line x1="${L}" x2="${W - R}" y1="${Y(v)}" y2="${Y(v)}" stroke="#2e2e2e"/><text x="${L - 6}" y="${Y(v) + 4}" text-anchor="end">${v}</text>`;
  for (const v of a < 0 ? [a, 0, b] : [0, b / 2, b]) s += `<text x="${X(v)}" y="${H - B + 16}" text-anchor="${v === b ? 'end' : 'middle'}">${v} ${unit}</text>`;
  for (const r of tolReels) {
    const c = C[Object.keys(NAME).indexOf(r)], pts = d.tolerance[r][k];
    if (!pts) continue;
    s += `<polyline fill="none" stroke="${c}" stroke-width="2" points="${pts.map((p) => `${X(p[0])},${Y(p[1])}`).join(' ')}"/>`;
  }
  const vals = [...new Set(all)].sort((p, q) => p - q);
  vals.forEach((v, i) => {
    const l = i ? (X(vals[i - 1]) + X(v)) / 2 : L, h = i < vals.length - 1 ? (X(v) + X(vals[i + 1])) / 2 : W - R;
    const txt = `${name} ${v} ${unit}\n` + tolReels.filter((r) => d.tolerance[r][k]).map((r) => `${NAME[r]}  ${d.tolerance[r][k].find((p) => p[0] === v)?.[1].toFixed(3) ?? 'N/A'}`).join('\n');
    s += `<rect data-tip="${txt}" x="${l}" y="${T}" width="${h - l}" height="${H - T - B}" fill="transparent"/>`;
  });
  return `<div class="cell"><svg viewBox="0 0 ${W} ${H}" role="img" aria-label="Correlation against ${name}">${s}</svg></div>`;
}).join('') + `<div class="cell"><div class="key" style="flex-direction:column">${tolReels.map((r) => `<span><svg viewBox="0 0 26 10"><line x1="0" x2="26" y1="5" y2="5" stroke="${C[Object.keys(NAME).indexOf(r)]}" stroke-width="2"/></svg>${NAME[r]}</span>`).join('')}<span>Vertical axis: correlation with target</span></div></div>`;
hover($('#tol'));
$('#toltable').innerHTML = Object.entries(TOL).map(([k, [n, u]]) => {
  const src = tolReels.find((r) => d.tolerance[r][k]);
  return src ? table([`${n} (${u})`, ...tolReels.map((r) => NAME[r])], d.tolerance[src][k].map((p, i) => [p[0], ...tolReels.map((r) => d.tolerance[r][k]?.[i][1].toFixed(3))])) : '';
}).join('<br>');

$('#reels').innerHTML = table(['Film', 'Plates', 'Pictures', 'Lasers', 'Correlation', 'Worst picture scored', 'Pictures scored', 'Light in picture'],
  REELS.map((r) => { const q = d.reels[r]; return [NAME[r], q.plates, q.frames, q.lasers, q.metrics.corr.toFixed(3), q.metrics.corr_min.toFixed(3), q.metrics.frames_scored, pct(q.metrics.efficiency)]; }));
if (d.drive.every(Boolean)) $('#drive').innerHTML = table(['Hour plate', 'Correlation, minutes across the dial', 'Correlation, minutes at the hour change', 'Worst minute'],
  d.drive.map((q) => [q.drive === 'jump' ? 'Jumps on the hour' : 'Turns steadily', q.spread.corr.toFixed(3), q.hour_change.corr.toFixed(3), Math.min(q.spread.corr_min, q.hour_change.corr_min).toFixed(3)]));

const seen = REELS.filter((r) => d.verify[r]);
$('#ver').innerHTML = table(['Film', 'Pictures checked', 'Correlation', 'Worst picture', 'Light in picture', 'Recognised', 'Best match, plate missing'],
  seen.map((r) => {
    const v = d.verify[r], s = v.summary, id = v.identification;
    const alone = Math.max(...v.missing_plates.map((q) => Math.max(Math.abs(q.corr_own_frame.min), Math.abs(q.corr_own_frame.max))));
    return [NAME[r], v.frames_checked, s.corr.mean.toFixed(3), s.corr.min.toFixed(3), pct(s.light_in_window.mean),
      id ? `${id.correct} of ${id.tested}` : null, alone.toFixed(3)];
  }));

export {d, table, NAME, REELS, pct};
