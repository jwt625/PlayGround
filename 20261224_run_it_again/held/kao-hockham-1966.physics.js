// Loss of a clear rod from the light that passes different lengths of it. Losses in dB/km, lengths in cm, distances in km.
export const perCm = (q) => -10 * Math.log10(1 - q) * 1e5; // share lost in one centimetre
export const GLASS = {
  glass: { loss: perCm(0.0005), n: 1.51 },  // 0.05 percent a centimetre, Kao and Hockham
  plastic: { loss: 600, n: 1.49 },          // "about 600", same paper
  quartz: { loss: 5, n: 1.457 },            // Infrasil, Kao's Nobel lecture
};
export const FACE = 0.004, DUST = 0.03;     // dB: error of mounting and polishing, extra loss of a speck; assumed
export const left = (loss, km) => 10 ** (-loss * km / 10);
export const face = (n) => 1 - ((n - 1) / (n + 1)) ** 2;
// Loss in dB of a rod with its two faces, against the beam without a rod
export const rod = (g, cm) => GLASS[g].loss * cm * 1e-5 - 20 * Math.log10(face(GLASS[g].n));
export const reach = (loss, share = 0.01) => -10 * Math.log10(share) / loss;
// Slope of loss against length, in dB/km; the error of one reading is at least the known one
export function slope(p) {
  const n = p.length; if (n < 3) return null;
  const mx = p.reduce((s, q) => s + q[0], 0) / n, my = p.reduce((s, q) => s + q[1], 0) / n, sxx = p.reduce((s, q) => s + (q[0] - mx) ** 2, 0); if (sxx < 50) return null;
  const b = p.reduce((s, q) => s + (q[0] - mx) * (q[1] - my), 0) / sxx, a = my - b * mx, r = Math.sqrt(p.reduce((s, q) => s + (q[1] - a - b * q[0]) ** 2, 0) / (n - 2));
  return { a, b, loss: b * 1e5, err: Math.max(r, FACE) / Math.sqrt(sxx) * 1e5 };
}
