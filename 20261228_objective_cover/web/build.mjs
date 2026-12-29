// Single-file build: node build.mjs [output name]  -> ../outputs/<name>.html
import { build } from 'esbuild';
import { readFileSync, writeFileSync } from 'node:fs';
const at = (f) => new URL(f, import.meta.url), rd = (f) => readFileSync(at(f), 'utf8');
const b = await build({ entryPoints: [at('src/main.js').pathname], bundle: true, minify: true, format: 'iife', write: false, legalComments: 'none' });
const js = b.outputFiles[0].text.replace(/<\/script/gi, '<\\/script');
const html = rd('index.html').replace('<!--style-->', () => `<style>${rd('src/style.css')}</style>`).replace('<!--script-->', () => `<script>${js}</script>`);
const f = at(`../outputs/${process.argv[2] ?? 'objective-cover'}.html`); writeFileSync(f, html); console.log(f.pathname, (html.length / 1e6).toFixed(2), 'MB');
