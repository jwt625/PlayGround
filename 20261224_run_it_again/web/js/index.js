import { el, num } from './ui.js';
const all = await fetch('x/index.json').then((r) => r.json());
const mine = (s) => { try { return JSON.parse(localStorage.getItem('ria.' + s)); } catch { return null; } };
const eras = [[0, 1700, 'Before 1700'], [1700, 1800, '1700 to 1799'], [1800, 1850, '1800 to 1849'], [1850, 1900, '1850 to 1899'], [1900, 1930, '1900 to 1929'], [1930, 1970, '1930 to 1969'], [1970, 2100, 'From 1970']];
for (const [a, b, name] of eras) {
  const q = all.filter((m) => m.year >= a && m.year < b);
  if (!q.length) continue;
  document.querySelector('#list').append(el('h2', { className: 'era', textContent: name }), el('div', { className: 'cards' }, q.map((m) => {
    const r = mine(m.slug);
    return el('a', { className: 'card', href: `experiment.html?x=${m.slug}` },
      el('img', { src: `x/${m.slug}.png`, alt: '', loading: 'lazy' }),
      el('div', {}, el('b', { textContent: m.title }), el('span', { textContent: `${m.who}, ${m.yearText ?? m.year}` }), ...(r ? [el('em', { textContent: `You: ${num(r.value, m.digits ?? 4)} ${m.unit}` })] : [])));
  })));
}
const done = all.filter((m) => mine(m.slug)).length;
document.querySelector('#count').textContent = `${all.length} experiments${done ? `, ${done} done` : ''}`;
