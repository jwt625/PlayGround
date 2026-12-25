// Collects web/x/*.json into web/x/index.json and checks that every experiment is complete.
import { readdirSync, readFileSync, writeFileSync, existsSync, statSync } from 'node:fs';
const dir = new URL('../web/x/', import.meta.url), all = [];
let bad = 0;
const complain = (s, t) => { bad++; console.log(`${s}: ${t}`); };
for (const f of readdirSync(dir).filter((q) => q.endsWith('.json') && q !== 'index.json')) {
  const s = f.slice(0, -5); let m;
  try { m = JSON.parse(readFileSync(new URL(f, dir))); } catch (e) { complain(s, e.message); continue; }
  for (const k of ['slug', 'year', 'who', 'title', 'question', 'quantity', 'unit', 'steps', 'published', 'story', 'simplified', 'sources']) if (m[k] === undefined) complain(s, `no ${k}`);
  if (m.slug !== s) complain(s, 'slug differs from file name');
  for (const e of ['.js', '.physics.js', '.png']) if (!existsSync(new URL(s + e, dir))) complain(s, `no ${s}${e}`);
  if (!existsSync(new URL(`../tests/${s}.test.mjs`, import.meta.url))) complain(s, 'no test');
  if (existsSync(new URL(s + '.png', dir)) && statSync(new URL(s + '.png', dir)).size > 2e5) complain(s, 'picture over 200 kB');
  if (/\p{Extended_Pictographic}/u.test(JSON.stringify(m))) complain(s, 'emoji');
  if (!m.sources?.some((q) => q.url)) complain(s, 'no source with a link');
  all.push({ slug: s, year: m.year, yearText: m.yearText, base: m.base, who: m.who, title: m.title, quantity: m.quantity, unit: m.unit, digits: m.digits, published: m.published, modern: m.modern });
}
all.sort((a, b) => a.year - b.year || a.slug.localeCompare(b.slug));
writeFileSync(new URL('index.json', dir), JSON.stringify(all, null, 1));
console.log(`${all.length} experiments, ${bad} problems`);
