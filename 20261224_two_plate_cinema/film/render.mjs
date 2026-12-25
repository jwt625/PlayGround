// Renders the film from the live engine, frame by frame, into an H.264 file without sound.
//   node film/render.mjs out.mp4 [--scale 0.5] [--from 0] [--to 1230] [--every 1] [--stills dir f1,f2,...]
// Needs a server on web/ (uv run python -m http.server 48633 -d web) and PW (playwright index.js), CH (Chromium) in the environment.
import { createRequire } from 'module';
import { spawn } from 'child_process';
import fs from 'fs';
const { chromium } = createRequire(import.meta.url)(process.env.PW);
const arg = (k, d) => { const i = process.argv.indexOf('--' + k); return i < 0 ? d : process.argv[i + 1]; };
const out = process.argv[2], scale = +arg('scale', 1), every = +arg('every', 1), here = new URL('.', import.meta.url).pathname;
const si = process.argv.indexOf('--stills'), stills = si < 0 ? null : process.argv[si + 2].split(',').map(Number), dir = si < 0 ? null : process.argv[si + 1];
const W = 1080, H = 1350, even = (x) => 2 * Math.round(x / 2);

const b = await chromium.launch({ headless: true, executablePath: process.env.CH, args: ['--use-angle=metal', '--enable-gpu', '--ignore-gpu-blocklist'] });
let ff;
try {
  const p = await (await b.newContext({ viewport: { width: W, height: H }, deviceScaleFactor: scale })).newPage();
  p.on('pageerror', (e) => console.log('[pageerror]', e.stack.slice(0, 500)));
  await p.goto('http://127.0.0.1:48633/index.html?film=1');
  await p.evaluate(async () => { while (!window.cinema?.ready) await new Promise((r) => setTimeout(r, 50)); await cinema.ready; });
  await p.addScriptTag({ path: here + 'timeline.js' });
  await p.evaluate(({ W, H, scale }) => {
    const c = document.createElement('canvas'), g = c.getContext('2d', { alpha: false });
    c.width = 2 * Math.round((W * scale) / 2); c.height = 2 * Math.round((H * scale) / 2);
    const { S, bench } = glassCinema, T = filmTimeline, src = document.querySelector('#bench');
    let present = '';
    const write = (text, x, y, size, alpha, weight = 700) => {
      g.save();
      g.globalAlpha = alpha;
      g.font = `${weight} ${size}px "Helvetica Neue", Helvetica, Arial, sans-serif`;
      g.textAlign = 'center'; g.lineJoin = 'round';
      g.lineWidth = Math.max(3, size * 0.11); g.strokeStyle = '#000'; g.fillStyle = '#fff';
      g.strokeText(text, x, y); g.fillText(text, x, y);
      g.restore();
    };
    window.shoot = async (f, still) => {
      const name = T.reelAt(f)[0];
      if (S.name !== name) { await cinema.setReel(name); present = ''; cinema.setControls({ exposure: name === 'earth' ? 1.25 : 1 }); }
      if (S.name !== name || !S.reel) throw new Error('reel not available: ' + name);
      const t0 = performance.now(), s = T.state(f, S.reel);
      // the plate slides out of the beam: same distance in the optics as in the drawing (1 = plate radius)
      const here = s.lift.map((l) => l < 1.3);
      if (here.join() !== present) { cinema.setPresent(here); present = here.join(); }
      const R = (S.reel.optics.pixels * S.reel.optics.pitch_um) / 2;
      S.shift = s.lift.map((l) => [0, l * R]);
      cinema.setAngles(s.angles);
      bench.setInset(s.strip > 0.001 ? { x: 0, y: H - T.STRIP.h * s.strip, w: W, h: T.STRIP.h } : null);
      bench.insetPlates.forEach((q, i) => {
        q.group.position.y = s.lift[i];
        q.face.material.opacity = 0.93; q.face.material.map = q.face.material.emissiveMap = bench.texes[i]; // the lifted plate stays visible
      });
      { // plates seen more from the side than in the app, to fill the wide strip
        const n = s.angles.length, k = bench.insetCam, v = [-0.62, 0.2, 0.76].map((x) => x * (n === 3 ? 7.6 : 6.9));
        k.position.set(...v); k.lookAt(0, 0, 0); k.updateProjectionMatrix();
        const beam = bench.insetGroup.children.find((m) => m.material === bench.insetBeam);
        beam.scale.x = 4; bench.insetBeam.uniforms.gain.value = 0.13;
      }
      cinema.setCamera(s.camera.pos, s.camera.target, 24);
      cinema.renderOnce();
      g.setTransform(1, 0, 0, 1, 0, 0);
      g.drawImage(src, 0, 0, c.width, c.height);
      g.setTransform(c.width / W, 0, 0, c.height / H, 0, 0);
      if (s.strip > 0.001) { g.fillStyle = '#2a2f34'; g.fillRect(0, H - T.STRIP.h * s.strip, W, 2); }
      if (s.caption) write(s.caption.text, W / 2, 104, 66, s.caption.alpha);
      if (s.card > 0) {
        write('Glass Cinema', W / 2, 1120, 112, s.card);
        write('Simulated wave optics. Not fabricated.', W / 2, 1200, 36, s.card, 500);
        write('Horse: Muybridge, 1887. Earth: NASA.', W / 2, 1250, 36, s.card, 500);
      }
      const t1 = performance.now(), d = c.toDataURL('image/jpeg', 0.96);
      return { d: d.slice(d.indexOf(',') + 1), draw: t1 - t0, read: performance.now() - t1 };
    };
  }, { W, H, scale });
  const list = stills ?? [];
  if (!stills) for (let f = +arg('from', 0), e = +arg('to', await p.evaluate(() => filmTimeline.END)); f < e; f += every) list.push(f);
  if (!stills) {
    ff = spawn('ffmpeg', ['-v', 'error', '-y', '-f', 'image2pipe', '-c:v', 'mjpeg', '-framerate', String(30 / every), '-i', '-',
      '-vf', 'scale=in_range=pc:out_range=tv:out_color_matrix=bt709:flags=lanczos,format=yuv420p', '-color_range', 'tv', '-colorspace', 'bt709', '-color_primaries', 'bt709', '-color_trc', 'bt709',
      '-c:v', 'libx264', '-threads', '4', '-profile:v', 'high', '-preset', scale < 1 ? 'veryfast' : 'slow', '-crf', scale < 1 ? '22' : '19', '-maxrate', '14M', '-bufsize', '28M', '-r', String(30 / every), '-movflags', '+faststart', out], { stdio: ['pipe', 'inherit', 'inherit'] });
  }
  const t0 = Date.now(), sum = { draw: 0, read: 0 };
  for (const [i, f] of list.entries()) {
    const r = await p.evaluate((q) => shoot(q), f), buf = Buffer.from(r.d, 'base64');
    sum.draw += r.draw; sum.read += r.read;
    if (stills) fs.writeFileSync(`${dir}/f${String(f).padStart(4, '0')}.jpg`, buf);
    else if (!ff.stdin.write(buf)) await new Promise((q) => ff.stdin.once('drain', q));
    if (i % 200 === 199) console.log(f, ((Date.now() - t0) / 1000).toFixed(0) + ' s');
  }
  const n = list.length;
  console.log(`${n} frames, per frame ms: draw ${(sum.draw / n).toFixed(0)}, encode and read ${(sum.read / n).toFixed(0)}, total ${((Date.now() - t0) / n).toFixed(0)}`);
  if (ff) { ff.stdin.end(); await new Promise((q) => ff.on('close', q)); }
} finally { await b.close(); }
