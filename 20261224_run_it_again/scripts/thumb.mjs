// node scripts/thumb.mjs <slug> [javascript to run first] [seconds]: 640 x 400 picture of the first canvas for the index.
const { default: pw } = await import(process.env.PW);
const [slug, js, s = 1] = process.argv.slice(2);
const b = await pw.chromium.launch({ executablePath: process.env.CH, args: ['--use-angle=swiftshader', '--enable-unsafe-swiftshader'] });
const p = await b.newPage({ viewport: { width: 1100, height: 900 } });
await p.goto(`http://localhost:48650/experiment.html?x=${slug}`); await p.waitForTimeout(800);
if (js) await p.evaluate(js);
await p.waitForTimeout(s * 1000);
const url = await p.evaluate(() => { const c = document.querySelector('#stage canvas'), o = document.createElement('canvas'), k = Math.max(640 / c.width, 400 / c.height); o.width = 640; o.height = 400; const g = o.getContext('2d'); g.fillStyle = '#050505'; g.fillRect(0, 0, 640, 400); g.imageSmoothingQuality = 'high'; g.drawImage(c, (640 - c.width * k) / 2, (400 - c.height * k) / 2, c.width * k, c.height * k); return o.toDataURL('image/png'); });
const { writeFileSync } = await import('node:fs'); writeFileSync(new URL(`../web/x/${slug}.png`, import.meta.url), Buffer.from(url.split(',')[1], 'base64')); await b.close();
