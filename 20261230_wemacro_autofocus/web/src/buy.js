// Last steps: what to buy, and what still needs a decision or a measurement. Plain tables over the darkened scene.
import M from 'model-data';
import { VER } from './roles.js';
const D = M.purchase, usd = (x) => `$${x.toFixed(2)}`, esc = (s) => String(s).replace(/&/g, '&amp;').replace(/</g, '&lt;').replace(/"/g, '&quot;');
const need = (r, v) => (v === 'manual' ? r.manual : v === 'one' ? r.one ?? r.motor : r.motor), packs = (r, n) => Math.ceil(n / (r.pack ?? 1));
/** rows of a version with what has to be ordered; cost null = no price known */
export function order(v) {
  return D.rows.filter((r) => need(r, v) > 0).map((r) => { const n = need(r, v), k = packs(r, n); return { ...r, n, k, cost: r.price == null ? null : r.price * k }; });
}
// optional = he has it at home: listed, but in no total and in no pie
const must = (v) => order(v).filter((r) => !r.optional), spare = (v) => order(v).filter((r) => r.optional);
const sum = (l) => l.reduce((a, r) => a + (r.cost ?? 0), 0);
export const totals = (v) => { const L = must(v); return { usd: sum(L), open: L.filter((r) => r.cost == null), other: L.filter((r) => r.cost == null && r.other).map((r) => r.other) }; };
function buyTable(v) {
  const L = must(v), S = spare(v), groups = [...new Set(D.rows.map((r) => r.shop))].map((s) => [s, L.filter((r) => r.shop === s)]).filter(([, l]) => l.length).sort((a, b) => sum(b[1]) - sum(a[1])), T = totals(v);
  const row = (r) => { const extra = r.n - r.manual; return `<tr><td>${r.url ? `<a href="${esc(r.url)}" target="_blank" rel="noopener noreferrer">${esc(r.name)}</a>` : esc(r.name)}${r.part_no ? ` <small>${esc(r.part_no)}</small>` : ''}${r.optional ? ' <span class="tag opt">Optional</span>' : ''}${r.note ? ` <i class="n" tabindex="0" data-n="${esc(r.note)}">i</i>` : ''}</td><td class="r">${r.n}${extra > 0 && r.manual > 0 ? ` <small>${r.manual} + ${extra}</small>` : ''}</td><td class="r">${(r.pack ?? 1) > 1 ? `${r.k} x ${r.pack}` : r.k}</td><td class="r">${r.price == null ? esc(r.other ?? 'N/A') : usd(r.price)}</td><td class="r">${r.cost == null ? '' : usd(r.cost)}</td><td>${r.stock === 'in stock' ? 'In stock' : r.stock === 'out of stock' ? '<span class="tag out">Out of stock</span>' : 'Not seen'}</td><td>${r.seen === 'page' ? 'Shop page' : r.seen ? '<span class="tag">Search result</span>' : 'N/A'}</td></tr>`; };
  return `<table><thead><tr><th>Part</th><th class="r">Need</th><th class="r">Order</th><th class="r">Price</th><th class="r">Sum</th><th>Stock</th><th>Price seen on</th></tr></thead>${groups.map(([s, l]) => `<tbody><tr class="g"><th colspan="4">${esc(s)}</th><th class="r">${sum(l) ? usd(sum(l)) : ''}</th><th colspan="2"></th></tr>${l.map(row).join('')}</tbody>`).join('')}${S.length ? `<tbody class="opt"><tr class="g"><th colspan="4">Optional, you have these; not in the total</th><th class="r">${usd(sum(S))}</th><th colspan="2"></th></tr>${S.map(row).join('')}</tbody>` : ''}<tfoot><tr><th colspan="4">Total before shipping and tax${T.open.length ? `, without ${T.open.length} ${T.open.length === 1 ? 'line' : 'lines'} that ${T.open.length === 1 ? 'has' : 'have'} no dollar price` : ''}</th><th class="r">${usd(T.usd)}</th><th colspan="2"></th></tr></tfoot></table>`;
}
const openTable = (v) => { const L = D.open.filter((r) => !r.ver || r.ver === v || (r.ver === 'motor' && v === 'one')); return [...new Set(L.map((r) => r.when))].map((w) => `<table class="open"><thead><tr><th>${esc(w)}</th><th>Why</th><th>My suggestion</th></tr></thead><tbody>${L.filter((r) => r.when === w).map((r) => `<tr><td>${r.url ? `<a href="${esc(r.url)}" target="_blank" rel="noopener noreferrer">${esc(r.what)}</a>` : esc(r.what)}</td><td>${esc(r.why)}</td><td>${esc(r.do)}${r.show ? `<div class="msb">${r.show.map(([k, n]) => `<button class="b" data-m="${k}">${esc(n)}</button>`).join('')}</div>` : ''}</td></tr>`).join('')}</tbody></table>`).join(''); };
export function buySteps(v, cam) {
  const T = totals(v), far = [[1, cam]];
  return [{ rail: 'Purchase list', name: 'Purchase list', line: `${usd(T.usd)} before shipping and tax. Nothing has been ordered.`, span: 0.9, plate: 'all', sheet: 'buy', cam: far, info: [`Prices seen on ${D.date}. Prices from a search result were not confirmed on the shop page.`, 'Need is the count for the version shown; the small figures are the stage and manual stand count plus what the motors add. Order is the number of packs.', 'Things you own already (camera, lenses, rail, stand) are not listed. Lines marked Optional are listed but not counted in the total or the pies.'] },
    { rail: 'Open points', name: 'Before you order and print', line: 'What still needs your decision or a measurement.', span: 1, plate: 'all', sheet: 'open', cam: far, info: ['All of the hardware is still untested. The checks so far are on the drawings and on simulated devices.'] }];
}
export function sheet(el, kind) { const key = `${kind}/${VER.key}`; if (sheet.key === key) return; sheet.key = key; document.body.classList.toggle('sheet', !!kind); el.innerHTML = kind === 'buy' ? pies(VER.key) + buyTable(VER.key) : kind === 'open' ? openTable(VER.key) : ''; el.scrollTop = 0; }
/** side panel of these two steps: what each version costs, and what waiting with the Raspberry Pi leaves out */
export function costPanel() {
  const line = (t, x) => `<div class="part" style="grid-template-columns:1fr auto"><span>${t}</span><b>${usd(x)}</b></div>`, pi = sum(must(VER.key).filter((r) => /^Raspberry Pi/.test(r.name))), t = totals(VER.key).usd;
  return `<h2>Before shipping and tax</h2>${line('Manual', totals('manual').usd)}${M.one ? line('Motorized, four Pololu boards', totals('motor').usd) + line('Motorized, one board', totals('one').usd) : line('Motorized', totals('motor').usd)}<h2>This version</h2>${line('Raspberry Pi', pi)}${line('Without it', t - pi)}${line('Optional, not counted', sum(spare(VER.key)))}`;
}

// price composition. Which slices get a color of their own, and their order, is fixed over the manual and the four-board version, so a color means the same thing in both
const COLORS = ['#338ced', '#e76624', '#00a888', '#d28e05', '#e24d8b', '#0aac23', '#9887ef'], REST = '#737d88';
const parts = (v, by) => { const m = new Map(); for (const r of must(v)) if (r.cost) m.set(r[by], (m.get(r[by]) ?? 0) + r.cost); return m; };
const ranked = (vs, by) => { const m = new Map(); for (const v of vs) for (const [k, x] of parts(v, by)) m.set(k, (m.get(k) ?? 0) + x); return [...m].sort((x, y) => y[1] - x[1]).map(([k]) => k); };
/** the one-board version gives the colors of what it does not need to its own biggest lines */
const lead = (by, v) => { const L = ranked(['manual', 'motor'], by).slice(0, COLORS.length); if (v !== 'one') return L; const own = parts(v, by), more = ranked([v], by).filter((k) => !L.includes(k)); return L.map((k) => (own.has(k) ? k : more.shift() ?? k)); };
export function slices(v, by) { const m = parts(v, by), L = lead(by, v), rest = [...m].filter(([k]) => !L.includes(k)); return [...L.map((k, i) => ({ name: k, usd: m.get(k) ?? 0, color: COLORS[i] })), { name: `Other, ${rest.length} ${by === 'shop' ? 'shops' : 'parts'}`, usd: rest.reduce((a, [, x]) => a + x, 0), color: REST }].filter((x) => x.usd > 0); }
function pie(v, by, title) {
  const S = slices(v, by), T = S.reduce((a, x) => a + x.usd, 0), P = (f, r = 90) => `${(r * Math.sin(2 * Math.PI * f)).toFixed(3)} ${(-r * Math.cos(2 * Math.PI * f)).toFixed(3)}`; let at = 0;
  const pct = (x) => `${((100 * x.usd) / T).toFixed(1)} %`, arcs = S.map((x, i) => { const a = at / T, b = (at += x.usd) / T; return `<path data-s="${i}" data-n="${esc(`${x.name}: ${usd(x.usd)}, ${pct(x)}`)}" fill="${x.color}" d="M0 0L${P(a)}A90 90 0 ${b - a > 0.5 ? 1 : 0} 1 ${P(b)}Z"/>`; }).join('');
  return `<figure><figcaption>${title}</figcaption><svg viewBox="-92 -92 184 184" role="img" aria-label="${title}">${arcs}</svg><ul>${S.map((x, i) => `<li data-s="${i}"><i style="background:${x.color}"></i><span title="${esc(x.name)}">${esc(x.name)}</span><b>${usd(x.usd)}</b><b>${pct(x)}</b></li>`).join('')}</ul></figure>`;
}
const pies = (v) => `<div class="pies">${pie(v, 'name', 'By part')}${pie(v, 'shop', 'By shop')}</div>`;
