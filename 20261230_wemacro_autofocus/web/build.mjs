// Single-file build: node build.mjs [output file]  -> ../outputs/xy-stage-assembly.html
import { build } from 'esbuild';
import { readFileSync, readdirSync, writeFileSync } from 'node:fs';
const at = (f) => new URL(f, import.meta.url), rd = (f) => readFileSync(at(f), 'utf8');
const b = await build({ entryPoints: [at('src/main.js').pathname], alias: { 'model-data': at('data/model.js').pathname }, bundle: true, minify: true, format: 'iife', write: false, legalComments: 'none' });
const js = b.outputFiles[0].text.replace(/<\/script/gi, '<\\/script');
// pictures of the controller board (scripts/board_images.py): plain text in the page, decoded only when that view opens
const pics = readdirSync(at('board')).filter((f) => f.endsWith('.webp')).sort().map((f) => `<script type="text/plain" id="board-${f.slice(0, -5)}">${readFileSync(at(`board/${f}`), 'base64')}</script>`).join('\n');
const html = rd('index.html').replace('<!--style-->', () => `<style>${rd('src/style.css')}</style>`).replace('<!--board-->', () => pics).replace('<!--script-->', () => `<script>${js}</script>`);
const f = process.argv[2] ?? at('../outputs/xy-stage-assembly.html').pathname; writeFileSync(f, html); console.log(f, (html.length / 1e6).toFixed(2), 'MB');
