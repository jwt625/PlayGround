// Single-file build: node build.mjs [cover|ring|dropin]  -> ../outputs/<page>.html
import { build } from 'esbuild';
import { readFileSync, writeFileSync } from 'node:fs';
const at = (f) => new URL(f, import.meta.url), rd = (f) => readFileSync(at(f), 'utf8');
const [entry, data, out, title] = process.argv[2] === 'dropin' ? ['dropin.js', 'model_dropin.js', 'drop-in-cover', 'Ring light and lens cover for a 10x objective'] : process.argv[2] === 'ring' ? ['ring.js', 'model_ring.js', 'ringlight-adapter', 'Snap ring light adapter for a 10x objective'] : ['main.js', 'model.js', 'objective-cover', ''];
const b = await build({ entryPoints: [at('src/' + entry).pathname], alias: { 'model-data': at('data/' + data).pathname }, bundle: true, minify: true, format: 'iife', write: false, legalComments: 'none' });
const js = b.outputFiles[0].text.replace(/<\/script/gi, '<\\/script');
const html = rd('index.html').replace(/(?<=<title>).*(?=<)/, (t) => title || t).replace('<!--style-->', () => `<style>${rd('src/style.css')}</style>`).replace('<!--script-->', () => `<script>${js}</script>`);
const f = at(`../outputs/${out}.html`); writeFileSync(f, html); console.log(f.pathname, (html.length / 1e6).toFixed(2), 'MB');
