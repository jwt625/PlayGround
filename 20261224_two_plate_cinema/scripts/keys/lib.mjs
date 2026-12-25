// Shared by the scripts here: headless Chromium against a local server on port 48635.
// Before running: `uv run python -m http.server 48635` in the project folder, PW = path of playwright-core's index.js,
// CH = path of a Chromium binary. The scripts write next to themselves; published results are in outputs/keys/.
import { createRequire } from 'module';
const { chromium } = createRequire(import.meta.url)(process.env.PW);
export const URL0 = 'http://127.0.0.1:48635/';
export async function open(opts = {}) {
  const b = await chromium.launch({ headless: true, executablePath: process.env.CH, args: ['--use-angle=metal', '--enable-gpu', '--ignore-gpu-blocklist'] });
  const c = await b.newContext({ viewport: { width: 1280, height: 860 }, acceptDownloads: true, ...opts });
  const p = await c.newPage();
  p.errors = [];
  p.on('console', (m) => { if (['error', 'warning'].includes(m.type())) { p.errors.push(m.text()); console.log('[' + m.type() + ']', m.text().slice(0, 500)); } });
  p.on('pageerror', (e) => { p.errors.push(e.message); console.log('[pageerror]', e.stack.slice(0, 700)); });
  p.on('request', (r) => { if (!/^(http:\/\/127\.0\.0\.1:48635|data:|blob:)/.test(r.url())) { p.errors.push('external ' + r.url()); console.log('[external]', r.url()); } });
  return { b, c, p };
}
// words -> pictures, one common size
export const words = `(list, over = 2, win = {w: 96, h: 48}) => { const W = win.w*over, H = win.h*over, c = document.createElement('canvas'); c.width=W; c.height=H;
  const x = c.getContext('2d', {willReadFrequently:true}); return list.map((t) => { x.fillStyle='#000'; x.fillRect(0,0,W,H); x.fillStyle='#fff'; x.textAlign='center'; x.textBaseline='middle';
  let s = H*.8; x.font='bold '+s+'px sans-serif'; s *= Math.min(1, W*.92/x.measureText(t).width); x.font='bold '+s+'px sans-serif'; x.fillText(t, W/2, H/2+s*.05);
  const d = x.getImageData(0,0,W,H).data, o = new Float32Array(W*H); for (let i=0;i<o.length;i++) o[i]=(d[4*i]/255)**2.2; return o; }); }`;
