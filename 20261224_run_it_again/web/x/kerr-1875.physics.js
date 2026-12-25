// An insulator under high voltage between crossed polarising prisms, with a strained glass strip as compensator.
export const DEG = Math.PI / 180;
// Phase between light swinging along and across the lines of force at full voltage, degrees.
// Signs: Kerr 1875 (glass and olive oil as if squeezed along the lines of force, carbon disulphide as if stretched). Sizes are assumed.
export const FULL = { glass: -110, cs2: 160, oil: -70 };
export const RISE = { glass: 10, cs2: 0, oil: 0 }; // seconds, assumed from his description of glass
export const PER_UNIT = 1.8; // degrees of phase for one unit of stress in the strip, stretched positive
export const settled = (kind, volts) => FULL[kind] * (volts / 100) ** 2; // volts in percent of full
export const follow = (now, goal, dt, tau) => (tau ? goal + (now - goal) * Math.exp(-dt / tau) : goal);
// Share of the light that passes: polariser at phi to the lines of force, second prism crossed with it
export const passed = (phi, phase) => Math.sin(2 * phi * DEG) ** 2 * Math.sin(phase * DEG / 2) ** 2;
// The swing [across, along the lines of force] at a point where the wave has the phase t, after a phase difference
export const swing = (phi, phase, t) => [Math.sin(phi * DEG) * Math.cos(t), Math.cos(phi * DEG) * Math.cos(t + phase * DEG)];
export const through2 = (phi, [a, b]) => a * Math.cos(phi * DEG) - b * Math.sin(phi * DEG);
// Phase from the constant: 2 pi K L E^2, radians
export const phaseOf = (K, L, E) => 2 * Math.PI * K * L * E * E;
// Shifts of the strip from its own zero for each substance: [{kind, volts, shift}]. Only substances with a noted zero count.
export function shifts(notes) {
  const r = []; for (const kind of Object.keys(FULL)) {
    const z = notes.filter((n) => n.kind === kind && n.volts === 0); if (!z.length) continue;
    const z0 = z.reduce((s, n) => s + n.strip, 0) / z.length;
    for (const n of notes) if (n.kind === kind && n.volts > 0) r.push({ kind, volts: n.volts, shift: n.strip - z0 });
  } return r;
}
// Power of the voltage: one slope in logarithms, one constant for each substance, each reading good to `unit`
export function power(points, unit = 1) {
  let sxx = 0, sxy = 0, chi = 0, n = 0; const groups = [];
  for (const kind of Object.keys(FULL)) {
    const p = points.filter((q) => q.kind === kind && Math.abs(q.shift) >= 2).map((q) => ({ x: Math.log(q.volts), y: Math.log(Math.abs(q.shift)), w: (q.shift / unit) ** 2 }));
    if (new Set(p.map((q) => q.x)).size < 3) continue;
    const W = p.reduce((s, q) => s + q.w, 0), mx = p.reduce((s, q) => s + q.w * q.x, 0) / W, my = p.reduce((s, q) => s + q.w * q.y, 0) / W;
    for (const q of p) { sxx += q.w * (q.x - mx) ** 2; sxy += q.w * (q.x - mx) * (q.y - my); }
    groups.push({ kind, p, mx, my }); n += p.length;
  }
  if (!groups.length || sxx <= 0) return null;
  const v = sxy / sxx; for (const g of groups) for (const q of g.p) chi += q.w * (q.y - g.my - v * (q.x - g.mx)) ** 2;
  const dof = n - groups.length - 1;
  return { v, err: Math.sqrt(Math.max(1, dof > 0 ? chi / dof : 1) / sxx), lines: groups.map((g) => ({ kind: g.kind, at: (volts) => Math.exp(g.my + v * (Math.log(volts) - g.mx)) })) };
}
