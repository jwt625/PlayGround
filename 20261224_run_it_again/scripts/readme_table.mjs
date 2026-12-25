// Rewrites the table of experiments in README.md from web/x/index.json.
import { readFileSync, writeFileSync } from 'node:fs';
const root = new URL('../', import.meta.url), all = JSON.parse(readFileSync(new URL('web/x/index.json', root)));
const show = (r, u) => (!r ? 'N/A' : r.text ?? `${r.value}${r.err ? ` ± ${r.err}` : ''}${u ? ' ' + u : ''}`).replaceAll('|', '/');
const rows = all.map((m) => `| ${m.yearText ?? m.year} | ${m.title} | ${m.who} | ${m.quantity} | ${show(m.published, m.unit)} | ${show(m.modern, m.unit)} |`);
const f = new URL('README.md', root), s = readFileSync(f, 'utf8'), a = '<!-- table -->', b = '<!-- /table -->';
if (!s.includes(a) || !s.includes(b)) throw new Error('no table marks in README.md');
writeFileSync(f, s.slice(0, s.indexOf(a) + a.length) + `\n| Year | Experiment | Who | What you measure | Published | Accepted now, or computed |\n|---|---|---|---|---|---|\n${rows.join('\n')}\n` + s.slice(s.indexOf(b)));
console.log(`${rows.length} rows`);
