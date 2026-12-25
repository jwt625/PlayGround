// node scripts/shot.mjs <page with query> <out.png> [width] [height] [seconds] [javascript to run first]
// Needs PW (playwright index.js) and CH (headless Chromium).
const { default: pw } = await import(process.env.PW);
const [url, out, w = 1280, h = 900, s = 2, js] = process.argv.slice(2);
const b = await pw.chromium.launch({ executablePath: process.env.CH, args: ['--use-angle=swiftshader', '--enable-unsafe-swiftshader'] });
const p = await b.newPage({ viewport: { width: +w, height: +h }, deviceScaleFactor: 1 });
p.on('console', (m) => m.type() === 'error' && console.log('console:', m.text())); p.on('pageerror', (e) => console.log('error:', e.message));
await p.goto((process.env.BASE ?? 'http://localhost:48650/') + url, { waitUntil: 'load' }); await p.waitForTimeout(700);
if (js) console.log(await p.evaluate(js));
await p.waitForTimeout(s * 1000);
console.log('overflow', await p.evaluate(() => document.documentElement.scrollWidth - innerWidth));
await p.screenshot({ path: out }); await b.close();
