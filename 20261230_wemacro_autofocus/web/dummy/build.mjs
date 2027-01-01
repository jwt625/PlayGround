// node web/dummy/build.mjs -> outputs/dummy-battery-assembly.html (one file, works offline)
import { build } from 'esbuild';
import { readFileSync, writeFileSync } from 'node:fs';
const at = (f) => new URL(f, import.meta.url).pathname;
const b = await build({ entryPoints: [at('main.js')], alias: { parts: at('parts.json') }, bundle: true, minify: true, format: 'iife', write: false, legalComments: 'none' });
const html = readFileSync(at('index.html'), 'utf8').replace('<!--script-->', () => `<script>${b.outputFiles[0].text.replace(/<\/script/gi, '<\\/script')}</script>`);
writeFileSync(at('../../outputs/dummy-battery-assembly.html'), html); console.log((html.length / 1e6).toFixed(2), 'MB');
