import { el, num, info } from './ui.js';
const all = await fetch('x/index.json').then((r) => r.json()), RANGE = 40; // percent either way
const mine = (s) => { try { return JSON.parse(localStorage.getItem('ria.' + s)); } catch { return null; } };
const off = (m, v) => 100 * (v - m.modern.value) / ((m.base ?? 0) + m.modern.value);
const at = (p) => `${50 + 50 * Math.max(-1, Math.min(1, p / RANGE))}%`;
const say = (p) => { const a = Math.abs(p); return `${p < 0 ? '\u2212' : '+'}${a >= 10 ? a.toFixed(0) : a >= 0.1 ? a.toFixed(1) : a < 1e-4 ? '0' : a.toPrecision(1)}%`; };
let open = false;

function dot(m, r, kind) {
  const p = off(m, r.value), e = r.err ? Math.abs(100 * r.err / ((m.base ?? 0) + m.modern.value)) : 0, k = [];
  if (e) k.push(el('i', { className: kind + ' e', style: `left:${at(p - e)};right:calc(100% - ${at(p + e)})` }));
  k.push(el('b', { className: kind + (Math.abs(p) > RANGE ? ' out' : ''), style: `left:${at(p)}`, title: `${kind === 'you' ? 'You' : m.who}: ${say(p)}` }));
  return k;
}
function draw() {
  const rows = all.map((m) => {
    const you = mine(m.slug), see = open || you, d = m.digits ?? 4, u = m.unit ? ` ${m.unit}` : '', plot = Number.isFinite(m.modern?.value) && m.modern.value !== 0, v = (r, n) => (!r ? '' : r.text ?? `${num(r.value, r.digits ?? n)}${r.err ? ` \u00b1 ${num(r.err, 2)}` : ''}${u}`);
    return el('tr', {}, el('td', { textContent: m.yearText ?? m.year }), el('td', {}, el('a', { href: `experiment.html?x=${m.slug}`, textContent: m.title }), el('small', { textContent: m.quantity })),
      el('td', { textContent: you ? v(you, d) : '-' }), el('td', { textContent: see ? v(m.published, d) : 'after your own' , className: see ? '' : 'dim' }), el('td', { textContent: see ? (m.modern ? v(m.modern, d) : '-') : '' }),
      el('td', {}, el('div', { className: 'dots' }, ...(plot && see && Number.isFinite(m.published.value) ? dot(m, m.published, 'pub') : []), ...(plot && you ? dot(m, you, 'you') : []))));
  });
  const axis = el('div', { className: 'dots axis' }, [-40, -20, 0, 20, 40].map((p) => el('span', { style: `left:${at(p)}`, textContent: `${p > 0 ? '+' : p < 0 ? '\u2212' : ''}${Math.abs(p)}%` })));
  document.querySelector('#results').replaceChildren(el('table', {}, el('thead', {}, el('tr', {}, ['Year', 'Experiment', 'You', 'Published', 'Accepted now'].map((t) => el('th', { textContent: t })), el('th', {}, axis))), el('tbody', {}, rows)));
}
const b = el('button', { textContent: 'Show all published values', onclick: () => { open = !open; b.textContent = open ? 'Hide those I have not measured' : 'Show all published values'; draw(); } });
document.querySelector('#bar').append(b, el('span', { className: 'key' }, el('b', { className: 'pub' }), 'Published'), el('span', { className: 'key' }, el('b', { className: 'you' }), 'You'), info('Bars show the stated error, where there is one. Experiments without a number, or without an accepted value, have no mark. A mark at the edge lies further out.'));
draw();
