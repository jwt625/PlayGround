// The whole film as a pure function of the frame number. 30 fps, 120 beats per minute, 15 frames per beat.
// Runs in the page (capture) and in node (event list for the sound).
(() => {
  const FPS = 30, B = 15, DEG = Math.PI / 180;
  const beat = (b) => Math.round(b * B);
  const clamp = (x, a = 0, b = 1) => Math.min(b, Math.max(a, x));
  const ease = (x) => { x = clamp(x); return x * x * x * (x * (6 * x - 15) + 10); };
  const lerp = (a, b, k) => a + (b - a) * k;
  const wrap = (x) => Math.atan2(Math.sin(x), Math.cos(x));
  const END = beat(78);

  // ---- scenes: which plates are in the beam ----
  const SCENES = [['clock', 0], ['horse', beat(40)], ['earth', beat(52)], ['snow', beat(64)]];
  const reelAt = (f) => SCENES.filter(([, a]) => f >= a).at(-1);

  // ---- clock: list of [frame at which the minute is reached, minute of the dial] ----
  const T = (h, m) => (h % 12) * 60 + m;
  const stops = [[beat(2), T(10, 8)]];
  [4, 6, 8, 10, 11, 12, 13].forEach((b, i) => stops.push([beat(b), T(10, 9 + i)]));
  { // time lapse, every video frame is an exact minute: single minutes, fives, tens, and back
    const steps = [];
    const run = (to, step, hold) => { while (cur < to) { cur += step; steps.push([cur, hold]); } };
    let cur = 10 * 60 + 15;
    steps.push([++cur, 5], [++cur, 4], [++cur, 3], [++cur, 3], [++cur, 2]);
    run(11 * 60, 5, 2);
    run(23 * 60, 10, 1);
    run(23 * 60 + 30, 5, 2);
    run(23 * 60 + 50, 2, 1);
    steps.push([23 * 60 + 51, 2], [23 * 60 + 52, 2], [23 * 60 + 53, 3], [23 * 60 + 54, 4], [23 * 60 + 55, 5], [23 * 60 + 56, 6]);
    const len = steps.reduce((s, [, h]) => s + h, 0), a = beat(24) - 15 - len;
    let f = a;
    for (const [m, h] of steps) { stops.push([f, m % 720]); f += h; }
    var lapse = [a, f];
  }
  [[24, 57], [25, 58], [26, 59]].forEach(([b, m]) => stops.push([beat(b), T(11, m)]));
  stops.push([beat(28), 0]);
  const TURN = 4; // frames a jump takes, landing on the beat

  // plate out of the beam and back: height in plate radii
  const LIFT = [beat(31), beat(32.5), beat(36), beat(37.5)];
  const lift = (f) => 2.9 * (f < LIFT[2] ? ease((f - LIFT[0]) / (LIFT[1] - LIFT[0])) : 1 - ease((f - LIFT[2]) / (LIFT[3] - LIFT[2])));

  function clock(f, reel) {
    const A = reel.angles;
    let i = 0;
    while (i + 1 < stops.length && f >= stops[i + 1][0]) i++;
    let a = [...A[stops[i][1]]];
    const n = stops[i + 1];
    const turn = n && n[1] === 0 ? 9 : TURN; // on the hour both plates turn, the hour plate by 30 degrees
    if (n && f > n[0] - turn && n[0] - stops[i][0] > 2 * TURN) { // the movement between two minutes
      const k = ease((f - n[0] + turn) / turn);
      a.forEach((x, q) => { a[q] += wrap(A[n[1]][q] - x) * k; });
    }
    if (f < beat(2)) a[2] -= (3.2 * (1 - f / beat(2)) ** 1.6 + (f < beat(2) - 1 ? 0.12 : 0)) * DEG; // the search at the start
    const l = lift(f);
    if (l > 0) a[1] += 9 * DEG * Math.sin(Math.PI * clamp((f - LIFT[0]) / (LIFT[3] - LIFT[0]))) ** 2; // the others may turn, still no picture
    const out = f - (beat(40) - 8);
    if (out > 0) a[2] += 5 * DEG * (out / 8) ** 2;
    return { angles: a, lift: [0, 0, l], picture: stops[i][1] };
  }

  // the other reels: list of landings [frame, picture]; short turns in between where there is time for them
  // picture 4, the first hind foot on the ground, falls on a beat, so the stride of 15 pictures starts there
  const HORSE = [[beat(40.5), 12]], GALLOP = beat(44);
  for (let i = 1; i < 8; i++) HORSE.push([beat(40.5 + i / 2), (i + 12) % 15]);
  for (let f = GALLOP + 2, i = 8; f < beat(52); f += 2, i++) HORSE.push([f, (i + 12) % 15]);
  const EARTH = [];
  for (let f = beat(52.5), i = 0; f < beat(64); f += 3, i++) EARTH.push([f, i]);
  const SNOW = [];
  for (let i = 0; i < 16; i++) SNOW.push([beat(64) + 5 + i * 5, i]); // the reel grows up to picture 15 and then melts; the film stops at the full crystal
  const LIST = { horse: HORSE, earth: EARTH, snow: SNOW };

  function reelState(name, f, start, end, reel) {
    const L = LIST[name], n = reel.angles.length;
    let i = 0;
    while (i + 1 < L.length && f >= L[i + 1][0]) i++;
    const p = L[i][1] % n, q = L[i + 1], a = [...reel.angles[p]], last = a.length - 1;
    if (q && q[0] - L[i][0] >= 7 && f > q[0] - 3) {
      a[last] += wrap(reel.angles[q[1] % n][last] - a[last]) * ease((f - q[0] + 3) / 3);
    }
    if (f < L[0][0]) a[last] -= 5 * DEG * ((L[0][0] - f) / (L[0][0] - start)) ** 2;
    const out = f - (end - 6);
    if (out > 0 && name !== 'snow') a[last] += 5 * DEG * (out / 6) ** 2;
    return { angles: a, lift: a.map(() => 0), picture: p };
  }

  // ---- enlarged plates in a strip along the lower edge ----
  const STRIP = { h: 400, in: [beat(4), beat(7)], out: [beat(66.5), beat(69)] };
  const strip = (f) => ease((f - STRIP.in[0]) / (STRIP.in[1] - STRIP.in[0])) * (1 - ease((f - STRIP.out[0]) / (STRIP.out[1] - STRIP.out[0])));

  // ---- camera: keys [frame, position, target], eased between keys ----

  const P = { // position and target, fitted so that the named parts fill the free area
    wide: [[-2297, 1094, 869], [300, 14, 21]],
    clock: [[-1312, 691, 312], [300, 164, 73]],
    horse: [[-2054, 1003, 463], [300, 234, 113]],
    earthw: [[-3364, 1762, 1096], [300, 21, -101]],
    earth: [[-2053, 1000, 417], [300, 231, 67]],
    clockn: [[-112, 510, 155], [300, 388, 106]],
    horsen: [[-809, 759, 239], [300, 429, 107]],
    earthn: [[-537, 723, 204], [300, 475, 105]],
    snown: [[-739, 794, 229], [300, 486, 106]],
    snow: [[-606, 334, 0], [1160, 245, 0]],
  };
  const KEYS = [
    [0, [700, 262, -30], [1160, 240, -30]],
    [beat(0.2), [700, 262, -30], [1160, 240, -30]],
    [beat(1.6), [-60, 330, 20], [1160, 215, 0]],
    [beat(3.4), [-60, 330, 20], [1160, 215, 0]],
    [beat(8.5), ...P.wide],
    [beat(11), ...P.wide],
    [beat(17), ...P.clock],
    [beat(22), ...P.clock],
    [beat(27.5), ...P.clockn],
    [beat(37.8), ...P.clockn],
    [beat(40.8), ...P.horse],
    [beat(43), ...P.horse],
    [beat(47), ...P.horsen],
    [beat(51), ...P.horsen],
    [beat(54), ...P.earthw],
    [beat(55), ...P.earthw],
    [beat(58.5), ...P.earthn],
    [beat(63), ...P.earthn],
    [beat(65), ...P.snown],
    [beat(65.8), ...P.snown],
    [beat(71), ...P.snow],
    [END, ...P.snow],
  ];
  function camera(f, keys = KEYS) {
    let i = 0;
    while (i + 2 < keys.length && f >= keys[i + 1][0]) i++;
    const [fa, pa, ta] = keys[i], [fb, pb, tb] = keys[i + 1], k = ease((f - fa) / (fb - fa));
    return { pos: pa.map((x, q) => lerp(x, pb[q], k)), target: ta.map((x, q) => lerp(x, tb[q], k)) };
  }

  // ---- captions ----
  const CAPTIONS = [
    [beat(5), beat(9), 'Three plates of glass.'],
    [beat(9.5), beat(13.5), 'No hands, no display.'],
    [beat(15), beat(21), '720 minutes, 720 pictures.'],
    [beat(32), beat(36.5), 'Take one plate away: only grain.'],
    [beat(41), beat(46), 'Two plates, one horse, 1887.'],
    [beat(52.7), beat(56.8), 'Three lasers, two plates.'],
  ];
  const CARD = beat(71);

  function state(f, reel) {
    const [name, start] = reelAt(f), end = SCENES.find(([, a]) => a > f)?.[1] ?? END;
    const s = name === 'clock' ? clock(f, reel) : reelState(name, f, start, end, reel);
    const cap = CAPTIONS.find(([a, b]) => f >= a && f < b);
    return {
      name, ...s, camera: camera(f), strip: strip(f),
      caption: cap ? { text: cap[2], alpha: clamp(Math.min((f - cap[0] + 1) / 3, (cap[1] - f) / 3)) } : null,
      card: ease((f - CARD) / 12),
    };
  }

  function events() {
    const t = (f) => f / FPS;
    return {
      fps: FPS, bpm: (60 * FPS) / B, duration: t(END), snap: t(beat(2)),
      ticks: stops.filter(([f]) => f < lapse[0] || f >= beat(24)).map(([f]) => t(f)),
      lapse: lapse.map(t), lapseSteps: stops.filter(([f]) => f >= lapse[0] && f < lapse[1]).map(([f]) => t(f)), noon: t(beat(28)),
      lift: LIFT.map(t), scenes: SCENES.map(([n, f]) => [n, t(f)]),
      horseSteps: HORSE.filter(([f]) => f <= GALLOP).map(([f]) => t(f)), gallop: [t(GALLOP), t(beat(52))],
      footfalls: [0, 4, 8, 14].map(t), // pictures 4, 6, 8 and 11 touch down, 14 to 2 are in the air
      snow: SNOW.map(([f]) => t(f)), card: t(CARD),
    };
  }
  globalThis.filmTimeline = { FPS, END, STRIP, SCENES, state, events, reelAt };
})();
