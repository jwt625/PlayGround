// Our own controller board: a full-window view like the tilt wedges. Pictures and positions come from ../board (scripts/board_images.py); the pictures are decoded when first shown.
import { AREAS, VIEWS } from '../board/places.js';

const HASH = '#controller-board', BASE = [-2, -6.5, 87.5, 62.5], clamp = (x, a, b) => Math.min(b, Math.max(a, x));
const CSS = `
#bbox { width: 100vw; max-width: none; height: 100dvh; max-height: none; padding: 0; margin: 0; border: 0; overflow: hidden; background: #14181c; color: var(--fg); outline: 0; --sw: 400px; }
#bbox .in { height: 100%; display: grid; grid-template-columns: minmax(0, 1fr) var(--sw); } #bbox.wide .in { grid-template-columns: 1fr; } #bbox.wide .side { display: none; }
#bbox .left { display: grid; grid-template-rows: auto minmax(0, 1fr); min-width: 0; min-height: 0; } #bbox .top { padding: 18px 20px 10px; border-bottom: 1px solid var(--line); }
#bbox .hd { display: flex; align-items: flex-start; gap: 8px; } #bbox .hd > div { flex: 1; min-width: 0; } #bbox h1 { font-size: clamp(22px, 2.2vw, 32px); font-weight: 650; letter-spacing: -.02em; line-height: 1.08; } #bbox .hd p { margin-top: 6px; color: #c3cad2; font-size: 14px; }
#bbox .tabs { display: flex; flex-wrap: wrap; gap: 8px 14px; margin-top: 12px; } #bbox .tabs .b { white-space: nowrap; }
#bbox .pic { position: relative; overflow: hidden; touch-action: none; cursor: grab; } #bbox .pic.drag { cursor: grabbing; } #bbox .pic img { position: absolute; max-width: none; user-select: none; -webkit-user-drag: none; pointer-events: none; }
#bbox .mk { position: absolute; padding: 0; background: transparent; border: 1px solid rgba(255, 255, 255, .5); cursor: help; } #bbox .mk:hover, #bbox .mk:focus-visible, #bbox .mk.hot { background: rgba(120, 180, 255, .3); border-color: #fff; outline: 0; }
#bbox .cap { position: absolute; left: 20px; bottom: 14px; font-size: 13px; color: #c3cad2; background: rgba(20, 24, 28, .85); padding: 2px 8px; pointer-events: none; }
#bbox .side { position: relative; min-height: 0; border-left: 1px solid var(--line); } #bbox .sc { height: 100%; padding: 14px 14px 24px; overflow: auto; overscroll-behavior: contain; font-size: 13px; scrollbar-width: thin; scrollbar-color: #444d58 transparent; } #bbox .grip { position: absolute; left: -4px; top: 0; bottom: 0; width: 8px; z-index: 1; cursor: col-resize; touch-action: none; } #bbox .grip:hover { background: rgba(255, 255, 255, .12); }
#bbox .sc h2 { font-size: 13px; font-weight: 650; margin: 18px 0 6px; } #bbox .sc .close { width: 100%; } #bbox svg { display: block; width: 100%; max-width: 460px; height: auto; font: 13px -apple-system, 'Inter', 'Segoe UI', Roboto, sans-serif; }
#bbox table { width: 100%; border-collapse: collapse; font-variant-numeric: tabular-nums; } #bbox th, #bbox td { padding: 5px 0; vertical-align: top; text-align: left; border-bottom: 1px solid #22282f; } #bbox th { width: 118px; padding-right: 10px; font-weight: 400; color: var(--dim); } #bbox ol { margin: 0; padding: 0; } #bbox li { margin: 0 0 6px 18px; color: #d5dae0; }
#bbox .n { width: 18px; height: 18px; margin-left: 6px; padding: 0; font: italic 600 12px/16px Georgia, serif; color: var(--fg); background: rgba(255, 255, 255, .12); border: 1px solid #66707c; cursor: help; }
#bbox .note { position: fixed; z-index: 3; display: none; max-width: min(320px, calc(100vw - 16px)); background: #181c21; border: 1px solid #4a535e; padding: 7px 10px; font-size: 13px; color: #d5dae0; pointer-events: none; } #bbox .note b { display: block; color: var(--fg); font-weight: 600; }
@media (max-width: 760px) { #bbox .in { grid-template-columns: 1fr; grid-template-rows: 58% 42%; } #bbox.wide .in { grid-template-rows: 1fr; } #bbox .side { border-left: 0; border-top: 1px solid var(--line); } #bbox .grip { display: none; } #bbox .top { padding: 10px 10px 8px; } #bbox .hd p { font-size: 13px; margin-top: 3px; } #bbox .tabs { gap: 6px; margin-top: 8px; } #bbox .tabs .b { padding: 0 8px; font-size: 12px; height: 30px; } #bbox .cap { left: 10px; bottom: 8px; font-size: 12px; } #bbox .sc { padding: 10px 10px 20px; } }`;

const TABS = [['Parts fitted', [['above', 'From above'], ['motor_side', 'Motor plug side'], ['usb_side', 'USB and 24 V side']]], ['Bare board', [['bare_top', 'Bare top'], ['bare_bottom', 'Bare bottom']]], ['Copper layers', [['top_copper', 'Top copper'], ['ground', 'Ground'], ['power', 'Power'], ['bottom_copper', 'Bottom copper']]]];
const CAP = { above: 'Point at or tap an outline to see what it does', bare_bottom: 'Seen from below', ground: 'Seen from above, through the board', power: 'Seen from above, through the board', bottom_copper: 'Seen from above, through the board' };
const driver = (m, i) => [`Motor driver, ${m}`, `TMC2209 chip with its two current-sensing resistors and a 100 \u00b5F capacitor. Drives the ${m} motor, limit ${i} A.`], motor = (m) => [`Motor plug, ${m}`, 'Pin order A2 A1 B1 B2, printed on the board. The first two pins are one coil, the last two the other.'], sw = (m) => [`Switch plug, ${m}`, 'A broken wire reads as \u201cat the limit\u201d.'];
const WHAT = {
  driver_turn: driver('turn', '0.25'), driver_x: driver('stage X', '0.45'), driver_y: driver('stage Y', '0.45'), driver_tilt: driver('tilt', '0.45'),
  motor_turn: motor('turn'), motor_x: motor('stage X'), motor_y: motor('stage Y'), motor_tilt: motor('tilt'),
  switch_x_in: sw('stage X, inner end'), switch_y_in: sw('stage Y, inner end'), switch_x_out: sw('stage X, outer end'), switch_y_out: sw('stage Y, outer end'), switch_tilt_h: sw('tilt'), switch_turn_h: sw('turn'),
  mcu: ['Microcontroller', 'RP2040 with its 12 MHz crystal. Times the steps of all four motors, reads the switches, talks to the computer.'], flash: ['Flash memory', 'Holds the program.'],
  conv5: ['5 V converter', 'Makes 5 V from the 24 V. Tallest part, 10.4 mm.'], reg3: ['3.3 V regulator', 'Makes 3.3 V from 5 V for the microcontroller, the flash and the logic side of the drivers.'],
  protection: ['Fuse and reverse protection', 'Resettable 2 A fuse (green), then a diode that blocks if the 24 V wires are swapped.'], clamp: ['Surge clamp', 'Diode that takes small voltage spikes on the 24 V motor supply.'],
  usb: ['USB-C', 'Link to the computer, with a protection chip. Also powers the logic when the 24 V is off, never the motors.'], terminal: ['24 V terminal', 'Supply after the hand switch. Plus is the lower screw in this picture.'],
  boot: ['BOOT button', 'Hold it, press RST: the board shows up as a drive for loading the program.'], reset: ['RST button', 'Restarts the microcontroller.'], debug: ['Debug pins', 'Not fitted when the board is made. Shown here to mark the place.'],
  light_24: ['24 V light', 'On when 24 V arrives after the fuse.'], light_5: ['5 V light', 'On when the converter gives 5 V. Off on USB alone.'], light_3: ['3.3 V light', 'On when the logic has power.'], light_fw: ['Program light', 'Switched by the program.'],
};
const FACTS = [
  ['Size', '85 x 56 mm, 1.6 mm thick', 'Same outline and screw holes as the SKR Pico, so both fit the same printed box.'],
  ['Copper', '4 layers', 'Top: parts and motor tracks. Second: ground, unbroken. Third: 24 V, 3.3 V and ground. Bottom: slow signals and ground.'],
  ['Motor drivers', '4 x TMC2209'], ['Microcontroller', 'RP2040'],
  ['Current limit', '0.45 A stage and tilt, 0.25 A turn', 'RMS, set in the program. The motors are rated 0.67 A and 0.4 A, but not all four at full current in the closed box.'],
  ['Motor plugs', 'A2 A1 B1 B2', 'Pin 1 to 4. Coil A on the first two, coil B on the last two.'],
  ['Tallest part', '10.4 mm', 'The 5 V converter, measured from the top face.'],
  ['Hottest driver', '76 \u00b0C, calculated', 'Closed box, 25 \u00b0C room, motors at the set current. 120 \u00b0C in the worst case at 35 \u00b0C. Limit of the chip 125 \u00b0C.'],
  ['Design check', '0 rule errors', '54 warnings remain: printed outlines of the plugs and the 24 V terminal reach past the board edge, as the parts do.'], ['Connections', '469 of 469', 'Compared between the finished layout and the circuit.'],
];
const TODO = [
  ['Measure the coil pairs on a real SKR Pico with a meter.', 'The plug order was taken from its drawing. Do this before making motor cables.'],
  ['Print the board 1:1 on paper and lay the real parts on it.', 'Above all the 24 V terminal, the 5 V converter and the USB socket.'],
  ['Check part rotations, stock and the quote in JLCPCB\u2019s preview.', 'About 13 parts probably need their rotation corrected there: flash, capacitors, motor drivers, protection chips, 3.3 V regulator.'],
  ['Labels F1 and D4 stand beside the wrong parts.', 'F1 is printed next to diode D1, D4 next to the 3.3 V light. Only the print is misleading, the parts are right.'],
];
const n = (t) => (t ? `<button class="n" data-n="${t}" aria-label="Details">i</button>` : '');

/** what feeds what, drawn from here: boxes [x, y, w, h, line, line], arrows as point lists */
function blocks() {
  const P = '#e0a94f', S = '#7fb2f5', box = (x, y, w, h, ...t) => `<rect x="${x}" y="${y}" width="${w}" height="${h}" fill="#20262d" stroke="#4a535e"/>${t.map((l, i) => `<text x="${x + w / 2}" y="${y + h / 2 + 4.5 + (i - (t.length - 1) / 2) * 16}" text-anchor="middle" fill="#f2f4f6">${l}</text>`).join('')}`;
  const go = (c, both, ...p) => `<polyline points="${p.join(' ')}" fill="none" stroke="${c}" stroke-width="1.5" marker-end="url(#a${c.slice(1)})"${both ? ` marker-start="url(#a${c.slice(1)})"` : ''}/>`, word = (x, y, t) => `<text x="${x}" y="${y}" fill="#99a2ad" font-size="12">${t}</text>`;
  const m = ['Turn', 'Stage X', 'Stage Y', 'Tilt'], at = (i) => 20 + i * 90;
  return `<svg viewBox="0 0 400 456" role="img" aria-label="Block diagram: 24 V input, protection, motor rail, four drivers and motors; 5 V and 3.3 V supply; USB, microcontroller and switches"><defs>${[P, S].map((c) => `<marker id="a${c.slice(1)}" viewBox="0 0 8 8" refX="7" refY="4" markerWidth="7" markerHeight="7" orient="auto-start-reverse"><path d="M0 0 8 4 0 8z" fill="${c}"/></marker>`).join('')}</defs>`
    + box(1, 1, 110, 40, '24 V input') + box(151, 1, 248, 40, 'Fuse, reverse and surge', 'protection') + go(P, 0, [111, 21], [150, 21]) + go(P, 0, [275, 41], [275, 63])
    + box(1, 64, 398, 26, '24 V motor rail') + go(P, 0, [56, 90], [56, 113]) + box(1, 114, 110, 34, '5 V converter') + box(151, 114, 98, 34, 'USB-C')
    + go(P, 0, [56, 148], [56, 199]) + `<polyline points="180,148 180,172 56,172" fill="none" stroke="${P}" stroke-width="1.5"/>` + word(100, 167, '5 V') + go(S, 1, [225, 149], [225, 199]) + word(232, 178, 'data')
    + box(1, 200, 110, 40, '3.3 V regulator') + box(151, 200, 98, 40, 'Microcontroller', 'and flash') + box(289, 200, 82, 40, 'Six switch', 'plugs') + go(P, 0, [111, 220], [150, 220]) + go(S, 0, [289, 220], [250, 220])
    + `<rect x="8" y="274" width="384" height="78" fill="none" stroke="#4a535e"/>` + word(20, 293, 'Four motor drivers') + go(P, 0, [56, 240], [56, 273]) + word(63, 261, '3.3 V') + go(S, 0, [200, 240], [200, 273]) + word(207, 261, 'step, direction, settings') + go(P, 0, [385, 90], [385, 273])
    + m.map((t, i) => box(at(i), 304, 82, 34, t) + go(P, 0, [at(i) + 41, 338], [at(i) + 41, 385]) + box(at(i), 386, 82, 34, 'Motor')).join('')
    + `<path d="M8 444h22" stroke="${P}" stroke-width="2"/>${word(36, 448, 'Power')}<path d="M92 444h22" stroke="${S}" stroke-width="2"/>${word(120, 448, 'Signals')}</svg>`;
}

/** store: the page's remembered settings */
export function board(store) {
  const css = document.createElement('style'); css.textContent = CSS; document.head.append(css);
  const box = document.createElement('dialog'); box.id = 'bbox'; box.tabIndex = -1; box.setAttribute('aria-label', 'Controller board'); document.body.append(box);
  const imgs = {}, flat = (v) => !/_side$|bare_bottom/.test(v), st = { view: 'above' }, cams = {}; let pic, note, marks, pin = null;
  const phone = () => innerWidth <= 760, key = () => (flat(st.view) ? 'flat' : st.view), area = () => (flat(st.view) ? BASE : VIEWS[st.view]);
  const cam = () => (cams[key()] ??= { z: 1, x: 0, y: 0 }); // zoom 1 fits the window; x, y: shift in window pixels

  function start() {
    if (pic) return;
    box.innerHTML = `<div class="in"><div class="left"><div class="top"><div class="hd"><div><h1>Controller board</h1><p>Not ordered, not built. Heat calculated only.${n('Our own design, one board for all four motors. Nothing has been measured. It takes the place of the four Pololu boards or the SKR Pico.')}</p></div><button class="b" data-fit>Reset view</button><button class="b" data-panel>Panel</button></div>
<div class="tabs">${TABS.map(([g, l]) => `<div class="seg" role="group" aria-label="${g}">${l.map(([v, t]) => `<button class="b" data-view="${v}">${t}</button>`).join('')}</div>`).join('')}</div></div><div class="pic"><div class="marks"></div><div class="cap"></div></div></div>
<div class="side"><div class="grip" title="Drag to resize"></div><div class="sc"><button class="b close" data-x>Back to the full assembly</button><h2>Facts</h2><table>${FACTS.map(([a, b, c]) => `<tr><th>${a}</th><td>${b}${n(c)}</td></tr>`).join('')}</table><h2>What feeds what${n('The microcontroller also watches the 24 V after the fuse and notices at once when the hand switch opens. Every motor stays off until the program switches it on.')}</h2>${blocks()}<h2>Before ordering</h2><ol>${TODO.map(([a, b]) => `<li>${a}${n(b)}</li>`).join('')}</ol></div></div></div><div class="note" role="tooltip"></div>`;
    pic = box.querySelector('.pic'); note = box.querySelector('.note'); marks = box.querySelector('.marks');
    for (const [k, [t]] of Object.entries(WHAT)) { const b = document.createElement('button'); b.className = 'mk'; b.dataset.area = k; b.setAttribute('aria-label', t); marks.append(b); }
    size(+store.get('boardw', 400)); if (store.get('boardpanel', '1') === '0') box.classList.add('wide');
    const grip = box.querySelector('.grip'); grip.addEventListener('pointerdown', (e) => { grip.setPointerCapture(e.pointerId); e.preventDefault(); }); grip.addEventListener('pointermove', (e) => { if (grip.hasPointerCapture(e.pointerId)) { store.set('boardw', size(innerWidth - e.clientX)); draw(); } });
    pointer();
  }
  const size = (w) => { w = Math.round(clamp(w, 300, Math.max(320, innerWidth * 0.5))); box.style.setProperty('--sw', `${w}px`); return w; };
  function picture(v) {
    if (imgs[v]) return imgs[v];
    const i = new Image(); i.alt = ''; i.draggable = false; i.src = 'data:image/webp;base64,' + document.getElementById(`board-${v}`).textContent; pic.prepend(i); return (imgs[v] = i);
  }
  /** window pixels per unit of the area, and the window position of its origin */
  function frame() {
    const [x0, y0, x1, y1] = area(), c = cam(), w = pic.clientWidth, h = pic.clientHeight - (phone() ? 26 : 12), m = phone() ? 6 : 24, s = Math.min((w - 2 * m) / (x1 - x0), (h - 2 * m) / (y1 - y0)) * c.z;
    const lx = Math.max(0, ((x1 - x0) * s) / 2), ly = Math.max(0, ((y1 - y0) * s) / 2); c.x = clamp(c.x, -lx, lx); c.y = clamp(c.y, -ly, ly);
    return { s, x: w / 2 + c.x - ((x0 + x1) / 2) * s, y: h / 2 + c.y - ((y0 + y1) / 2) * s };
  }
  function draw() {
    if (!box.open || !pic.clientWidth) return; const { s, x, y } = frame(), put = (e, r) => { e.style.left = `${x + r[0] * s}px`; e.style.top = `${y + r[1] * s}px`; e.style.width = `${(r[2] - r[0]) * s}px`; e.style.height = `${(r[3] - r[1]) * s}px`; };
    const on = picture(st.view); for (const i of Object.values(imgs)) i.hidden = i !== on; put(on, VIEWS[st.view]);
    marks.hidden = st.view !== 'above'; if (!marks.hidden) for (const b of marks.children) put(b, AREAS[b.dataset.area]);
    const c = box.querySelector('.cap'); c.textContent = CAP[st.view] ?? ''; c.hidden = !c.textContent;
    for (const b of box.querySelectorAll('[data-view]')) { const o = b.dataset.view === st.view; b.classList.toggle('on', o); b.setAttribute('aria-pressed', o); } box.querySelector('[data-panel]').classList.toggle('on', !box.classList.contains('wide'));
  }
  function zoom(f, X, Y) { // the point under the pointer stays where it is
    const c = cam(), a = frame(), w = pic.clientWidth / 2, h = (pic.clientHeight - (phone() ? 26 : 12)) / 2, z = clamp(c.z * f, 1, 16), k = z / c.z; if (k === 1) return; c.x = X - w - (X - w - c.x) * k; c.y = Y - h - (Y - h - c.y) * k; c.z = z; tell(null); draw();
  }
  const words = (e) => (e.dataset.area ? WHAT[e.dataset.area] : [null, e.dataset.n]);
  function tell(e) {
    box.querySelector('.hot')?.classList.remove('hot'); if (!e) { pin = null; note.style.display = 'none'; return; } if (e.dataset.area) e.classList.add('hot');
    const [t, s] = words(e), r = e.getBoundingClientRect(); note.innerHTML = `${t ? `<b>${t}</b>` : ''}${s}`; note.style.display = 'block'; note.style.left = '0px'; const w = note.offsetWidth, h = note.offsetHeight, up = r.top - h - 6;
    note.style.left = `${clamp(r.left + r.width / 2 - w / 2, 8, innerWidth - w - 8)}px`; note.style.top = `${clamp(up >= 8 ? up : r.bottom + 6, 8, innerHeight - h - 8)}px`;
  }
  const noted = (e) => e.target.closest?.('.mk, .n');
  function pointer() {
    const P = new Map(); let span = 0, moved = 0, down = null;
    box.addEventListener('pointerover', (e) => { if (e.pointerType !== 'touch' && !pin && !P.size) tell(noted(e) ?? null); }); box.addEventListener('focusin', (e) => { if (e.target.matches('.mk:focus-visible, .n:focus-visible')) tell(e.target); }); box.addEventListener('focusout', () => { if (!pin) tell(null); });
    box.querySelector('.sc').addEventListener('scroll', () => tell(null), { passive: true });
    pic.addEventListener('wheel', (e) => { const r = pic.getBoundingClientRect(); zoom(Math.exp(-clamp(e.deltaY, -120, 120) * 0.0025), e.clientX - r.left, e.clientY - r.top); });
    pic.addEventListener('pointerdown', (e) => { if (e.button) return; if (!P.size) { moved = 0; down = noted(e); } P.set(e.pointerId, [e.clientX, e.clientY]); pic.setPointerCapture(e.pointerId); span = 0; });
    pic.addEventListener('pointermove', (e) => {
      const o = P.get(e.pointerId); if (!o) return; const dx = e.clientX - o[0], dy = e.clientY - o[1], c = cam(), r = pic.getBoundingClientRect(); moved += Math.abs(dx) + Math.abs(dy); if (moved < 5 && P.size === 1) return; P.set(e.pointerId, [e.clientX, e.clientY]); pic.classList.add('drag');
      if (P.size === 2) { const [a, b] = [...P.values()], d = Math.hypot(a[0] - b[0], a[1] - b[1]); c.x += dx / 2; c.y += dy / 2; if (span) zoom(d / span, (a[0] + b[0]) / 2 - r.left, (a[1] + b[1]) / 2 - r.top); span = d; draw(); } else { c.x += dx; c.y += dy; tell(null); draw(); }
    });
    for (const k of ['pointerup', 'pointercancel']) pic.addEventListener(k, (e) => {
      if (!P.delete(e.pointerId)) return; span = 0; if (P.size) { moved = 99; return; } pic.classList.remove('drag'); if (k === 'pointercancel' || moved >= 5) return;
      const r = pic.getBoundingClientRect(); if (down) { const same = pin === down; tell(null); if (!same) { tell(down); pin = down; } } else if (pin) tell(null); else zoom(e.shiftKey ? 0.5 : 2, e.clientX - r.left, e.clientY - r.top);
    });
  }
  const show = (v) => { st.view = v; tell(null); draw(); };
  function open() { start(); if (!box.open) box.showModal(); draw(); box.focus(); }
  box.addEventListener('close', () => { tell(null); if (location.hash === HASH) history.replaceState(null, '', location.pathname + location.search); });
  box.addEventListener('click', (e) => {
    const b = e.target.closest('button'); if (!b) { if (pin && !pic.contains(e.target)) tell(null); return; } if (b.classList.contains('mk')) { if (!e.detail) { const same = pin === b; tell(null); if (!same) { tell(b); pin = b; } } return; }
    if (b.classList.contains('n')) { const same = pin === b; tell(null); if (!same) { tell(b); pin = b; } return; }
    if ('x' in b.dataset) return box.close(); if (b.dataset.view) return show(b.dataset.view); if ('fit' in b.dataset) { Object.assign(cam(), { z: 1, x: 0, y: 0 }); tell(null); draw(); }
    if ('panel' in b.dataset) { box.classList.toggle('wide'); store.set('boardpanel', box.classList.contains('wide') ? '0' : '1'); tell(null); draw(); }
  });
  box.addEventListener('keydown', (e) => e.stopPropagation()); for (const k of ['wheel', 'touchmove']) box.addEventListener(k, (e) => { e.stopPropagation(); if (!e.target.closest('.sc')) e.preventDefault(); }, { passive: false });
  addEventListener('resize', () => { if (pic) { size(+store.get('boardw', 400)); draw(); } }); addEventListener('hashchange', () => { if (location.hash === HASH) open(); }); if (location.hash === HASH) open();
  return { open, show, st, cam, frame, areas: AREAS, imgs };
}
