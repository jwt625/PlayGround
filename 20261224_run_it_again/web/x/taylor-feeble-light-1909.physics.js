// Shadow of a needle in the light of a narrow slit, on a photographic plate. Lengths in millimetres, times in seconds.
export const A = 1000, B = 1000, NEEDLE = 1, SLIT = 0.05, BLUE = [410, 430, 450, 470, 490]; // slit to needle, needle to plate, needle width, slit width, colours in nm the plate responds to
export const DIRECT = 10, LONGEST = 2000 * 3600, DIM = (LONGEST / DIRECT) ** 0.25; // seconds in direct light; longest exposure; one smoked glass of four
export const FEEBLE = 5e-6; // erg per second and square centimetre at the plate in the weakest light
const H = 6.62607015e-27, C = 2.99792458e10; // erg s, cm/s
const STEP = 0.01, table = (() => { const n = 1600, c = [0], s = [0], f = (v) => [Math.cos(Math.PI * v * v / 2), Math.sin(Math.PI * v * v / 2)]; for (let i = 1; i <= n; i++) { const a = f((i - 1) * STEP), m = f((i - 0.5) * STEP), b = f(i * STEP); c.push(c[i - 1] + STEP / 6 * (a[0] + 4 * m[0] + b[0])); s.push(s[i - 1] + STEP / 6 * (a[1] + 4 * m[1] + b[1])); } return [c, s]; })();
export function fresnel(v) { const q = Math.min(Math.abs(v) / STEP, 1599), i = Math.floor(q), f = q - i, g = Math.sign(v); return table.map((t) => g * (t[i] + f * (t[i + 1] - t[i]))); }
// Light at plate position x for one wavelength, relative to no needle at all
export function shadow(x, nm) {
  const l = nm * 1e-6, k = Math.sqrt(2 * (A + B) / (l * A * B)), u = x * A / (A + B), [c1, s1] = fresnel(k * (-NEEDLE / 2 - u)), [c2, s2] = fresnel(k * (NEEDLE / 2 - u)), c = 1 - (c2 - c1), s = 1 - (s2 - s1);
  return (c * c + s * s) / 2;
}
// All colours of the plate, blurred by the width of the slit
export function pattern(x) { const w = SLIT * B / A; let t = 0; for (const nm of BLUE) for (const d of [-0.4, -0.2, 0, 0.2, 0.4]) t += shadow(x + d * w, nm); return t / BLUE.length / 5; }
export const strength = (glasses) => DIM ** -glasses; // light left, against direct
export const needed = (glasses) => DIRECT / strength(glasses); // seconds for the same amount of light
// Very weak light blackens a plate somewhat less than the same amount given fast
export const effect = (glasses, seconds) => strength(glasses) * seconds / DIRECT * strength(glasses) ** 0.03;
export const black = (e) => 1 - Math.exp(-1.1 * e);
export const light = (d) => -Math.log(1 - Math.min(0.995, Math.max(0, d))) / 1.1; // back from blackness to amount of light
export const contrast = (bright, dark) => (bright - dark) / (bright + dark);
export const quantum = (nm) => H * C / (nm * 1e-7); // erg
export const perSecond = (glasses, cm2 = 1, nm = 450) => FEEBLE * strength(glasses) / strength(4) * cm2 / quantum(nm);
export const between = (glasses, cm2, nm = 450) => perSecond(glasses, cm2, nm) * (B / 10) / C; // quanta on their way from needle to plate at one moment
export function mean(v) { const m = v.reduce((a, b) => a + b, 0) / v.length; return { m, err: v.length > 1 ? Math.sqrt(v.reduce((s, x) => s + (x - m) ** 2, 0) / (v.length - 1) / v.length) : 0.02 }; }
