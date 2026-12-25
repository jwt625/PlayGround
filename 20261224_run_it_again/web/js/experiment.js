import { makeUI, el, num, info } from './ui.js';

const $ = (s) => document.querySelector(s);
const slug = (new URLSearchParams(location.search).get('x') || '').replace(/[^a-z0-9-]/g, '');
const store = { get(k) { try { return JSON.parse(localStorage.getItem(k)); } catch { return null; } }, set(k, v) { try { localStorage.setItem(k, JSON.stringify(v)); } catch { /* private mode */ } } };

// panel width and visibility
const W = store.get('ria.panel') ?? {};
const work = $('#work'), size = (w) => { W.w = Math.max(270, Math.min(innerWidth * 0.6, w)); work.style.setProperty('--panel', W.w + 'px'); store.set('ria.panel', W); };
const solo = (on) => { W.solo = on; work.classList.toggle('solo', on); $('#hide').textContent = on ? 'Show panel' : 'Hide panel'; $('#hide').setAttribute('aria-pressed', String(on)); store.set('ria.panel', W); };
if (W.w) size(W.w);
solo(!!W.solo);
$('#hide').onclick = () => solo(!W.solo);
const sp = $('#split');
sp.onpointerdown = (e) => sp.setPointerCapture(e.pointerId);
sp.onpointermove = (e) => { if (sp.hasPointerCapture(e.pointerId)) size(innerWidth - e.clientX - 3); };
sp.onkeydown = (e) => { const d = { ArrowLeft: 20, ArrowRight: -20 }[e.key]; if (d) { e.preventDefault(); size((W.w ?? 360) + d); } };

const fail = (t) => { $('#title').textContent = t; $('#q').replaceChildren(el('a', { href: 'index.html', textContent: 'All experiments' })); $('#result').hidden = true; };
let m;
try { m = await fetch(`x/${slug}.json`).then((r) => { if (!r.ok) throw r; return r.json(); }); } catch { fail('This experiment does not exist'); throw new Error('no such experiment'); }

document.title = `${m.title}, ${m.yearText ?? m.year}: Run It Again`;
$('#title').textContent = m.title; $('#by').textContent = `${m.who}, ${m.yearText ?? m.year}${m.place ? ', ' + m.place : ''}`; $('#q').textContent = m.question;
const panel = $('#panel');
// on a phone the controls follow the instrument directly
const phone = matchMedia('(max-width:820px)'), place = () => (phone.matches ? $('#stage').after(panel) : work.append(panel));
phone.onchange = place; place();
panel.append(el('h2', { textContent: 'What to do' }), el('ol', { className: 'steps' }, m.steps.map((s) => el('li', { textContent: s }))));

// result: hidden until the visitor has a value of their own
const cmp = $('#cmp'), fmt = (r) => r.text ?? `${num(r.value, r.digits ?? 4)}${r.err ? ` \u00b1 ${num(r.err, 2)}` : ''} ${m.unit}`;
const had = store.get('ria.' + slug);
let mine = had?.value ?? null, mineErr = had?.err ?? null, open = mine !== null;
// two figures of the error, and the value to the same place
const pm = (v, e) => (e > 0 ? `${num(v, Math.max(1, v ? Math.floor(Math.log10(Math.abs(v))) - Math.floor(Math.log10(e)) + 2 : 1))} \u00b1 ${num(e, 2)}` : num(v, m.digits ?? 4));
const story = el('div', {});
function showStory() {
  if (m.story) story.replaceChildren(el('h2', { textContent: 'What happened' }), ...(open ? [m.story].flat() : ['The story gives the result away, so it appears together with the published value.']).map((t) => el('p', { textContent: t })));
}
function showResult() {
  showStory();
  cmp.replaceChildren();
  if (!open) {
    cmp.append(el('p', { className: 'by', textContent: 'The published value appears once you have measured your own.' }), el('button', { type: 'button', textContent: 'Show it now', onclick: () => { open = true; showResult(); } }));
    return;
  }
  const rows = [['You', mine === null ? 'not measured yet' : `${pm(mine, mineErr)} ${m.unit}`], [`${m.who}, ${m.yearText ?? m.year}`, fmt(m.published)]];
  if (m.modern) rows.push([m.modern.label ?? 'Modern value', fmt(m.modern)]);
  cmp.append(...rows.map(([a, b], i) => el('div', { className: 'read' }, el('span', {}, a, ...(i === 1 && m.published.note ? [info(m.published.note)] : i === 2 && m.modern.note ? [info(m.modern.note)] : [])), el('b', { textContent: b }))));
}
showResult();
const ui = makeUI({ stage: $('#stage'), panel, slug, onAnswer(v, e = null) {
  if (!Number.isFinite(v)) return;
  mine = v; mineErr = e; open = true; store.set('ria.' + slug, { value: v, err: e, date: new Date().toISOString().slice(0, 10) }); showResult();
} });

const list = (h, items) => (items?.length ? [el('h2', { textContent: h }), el('ul', {}, items)] : []);
$('#record').append(story,
  ...list('What this version leaves out', m.simplified?.map((t) => el('li', { textContent: t }))),
  ...list('Sources', m.sources.map((s) => el('li', {}, s.url ? el('a', { href: s.url, textContent: s.text, rel: 'noopener' }) : s.text, s.for ? ` (${s.for})` : ''))));

fetch('x/index.json').then((r) => r.json()).then((all) => {
  const i = all.findIndex((q) => q.slug === slug), link = (q, t) => (q ? el('a', { href: `experiment.html?x=${q.slug}`, textContent: t, title: `${q.title}, ${q.yearText ?? q.year}` }) : '');
  $('#pager').append(link(all[i - 1], 'Earlier'), link(all[i + 1], 'Later'));
}).catch(() => {});

try { await (await import(`../x/${slug}.js`)).default(ui, m); } catch (e) { $('#stage').append(el('p', { textContent: 'The instrument could not start in this browser.' })); throw e; }
