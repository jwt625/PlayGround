"""Sound track, synthesized from the event list of timeline.js.  uv run python film/sound.py out.wav"""

import json
import subprocess
import sys
from pathlib import Path

import numpy as np
from scipy.io import wavfile
from scipy.signal import butter, sosfilt, sosfiltfilt

HERE = Path(__file__).resolve().parent
SR = 48000
rng = np.random.default_rng(626)
ev = json.loads(subprocess.check_output(
    ["node", "-e", f"require({json.dumps(str(HERE / 'timeline.js'))});console.log(JSON.stringify(filmTimeline.events()))"]))
N = int(ev["duration"] * SR)
BEAT = 60 / ev["bpm"]
t = np.arange(N) / SR
mix = np.zeros((N, 2))
wet = np.zeros((N, 2))  # sent to the room


def b(x):
    return x * BEAT


def band(x, lo, hi, order=2):
    return sosfilt(butter(order, [lo, hi], "band", fs=SR, output="sos"), x)


def low(x, f, order=2):
    return sosfilt(butter(order, f, "low", fs=SR, output="sos"), x)


def put(x, at, gain=1.0, pan=0.0, room=0.15):
    i = int(round(at * SR))
    x = x[: max(0, N - i)]
    if i < 0 or not len(x):
        return
    st = np.stack([x * np.cos((pan + 1) * np.pi / 4), x * np.sin((pan + 1) * np.pi / 4)], 1) * gain * 1.414
    mix[i:i + len(x)] += st
    wet[i:i + len(x)] += st * room


def env(points):
    """Smooth envelope through (time, value) points."""
    p = np.array(points, float)
    k = np.clip(np.searchsorted(p[:, 0], t, "right") - 1, 0, len(p) - 2)
    x = np.clip((t - p[k, 0]) / np.maximum(1e-6, p[k + 1, 0] - p[k, 0]), 0, 1)
    return p[k, 1] + (p[k + 1, 1] - p[k, 1]) * x * x * (3 - 2 * x)


def ring(freqs, amps, decays, dur, attack=0.0008):
    s = np.arange(int(dur * SR)) / SR
    x = sum(a * np.sin(2 * np.pi * f * s + i) * np.exp(-s / d) for i, (f, a, d) in enumerate(zip(freqs, amps, decays, strict=True)))
    return x * np.minimum(1, s / attack) * np.minimum(1, (dur - s) / 0.01)


def tick(tock=False):
    r = 0.88 if tock else 1.0
    s = np.arange(int(0.09 * SR)) / SR
    x = ring([2350 * r, 3900 * r, 6100 * r, 420 * r], [0.5, 0.35, 0.16, 0.5], [0.010, 0.007, 0.004, 0.018], 0.09)
    return x + 0.35 * band(rng.normal(size=len(s)), 2500, 9000) * np.exp(-s / 0.0025)


def hoof(front=False):
    s = np.arange(int(0.2 * SR)) / SR
    f = 95 if front else 78
    thud = np.sin(2 * np.pi * (f * s + 0.9 * (1 - np.exp(-s / 0.012)))) * np.exp(-s / 0.045)
    clop = ring([620 if front else 540, 1130, 1780], [0.30, 0.16, 0.07], [0.014, 0.010, 0.006], 0.2)
    dirt = band(rng.normal(size=len(s)), 300, 2600) * np.exp(-s / 0.028) * 0.35
    return (thud + clop + dirt) * np.minimum(1, s / 0.002)


def bell(m, dur, bright=1.0):
    f = 440 * 2 ** ((m - 69) / 12)
    return ring([f, 2.0 * f, 2.76 * f, 5.4 * f, 0.5 * f], [0.6, 0.28 * bright, 0.18 * bright, 0.06 * bright, 0.25],
                [dur * 0.42, dur * 0.26, dur * 0.16, dur * 0.06, dur * 0.4], dur, 0.004)


def bass(m, decay, dur, attack):
    return ring([440 * 2 ** ((m - 69) / 12)], [1], [decay], dur, attack)


scene = dict(ev["scenes"])
lift = ev["lift"]

# --- bed: soft triads, crossfaded ---------------------------------------------------------------------------
chords = [(0, [38, 45, 50, 57]), (8, [38, 45, 53, 57]), (16, [36, 43, 52, 55]), (24, [38, 45, 50, 57]), (31, [34, 41]), (37, [38, 45, 50, 57]),
          (40, [38, 45, 50, 53]), (46, [34, 46, 50, 53]), (52, [41, 48, 53, 57, 60]), (58, [36, 43, 52, 55, 60]),
          (64, [34, 46, 50, 57]), (67, [36, 43, 52, 55]), (71, [38, 45, 50, 57, 66])]
bed = np.zeros((N, 2))
for i, (at, notes) in enumerate(chords):
    a, z = b(at), b(chords[i + 1][0]) if i + 1 < len(chords) else ev["duration"] + 3
    e = env([(a - 0.35, 0), (a + 0.55, 1), (z - 0.35, 1), (z + 0.55, 0)]) if i else env([(0, 0), (1.6, 1), (z - 0.35, 1), (z + 0.55, 0)])
    if i:
        e[t < a - 0.35] = 0
    for m in notes:
        for side, cents in ((0, -4), (1, 4)):
            ph = 2 * np.pi * 440 * 2 ** ((m + cents / 100 - 69) / 12) * t + rng.uniform(0, 6.28)
            v = np.sin(ph) + 0.35 * np.sin(2 * ph) + 0.16 * np.sin(3 * ph) + 0.07 * np.sin(4 * ph)
            bed[:, side] += v * e * (0.75 if m < 45 else 0.5) * (1 + 0.15 * np.sin(2 * np.pi * 0.19 * t + m))
bed *= (0.036 * env([(0, 0.7), (b(28), 1.0), (lift[0], 1), (lift[1], 0.6), (lift[2], 0.6), (lift[3], 1.0), (b(82), 1.0)]))[:, None]
mix += bed
wet += bed * 0.25

# --- speckle: airy noise, present whenever there is no picture ------------------------------------------------
air = np.stack([band(rng.normal(size=N), 900, 5200, 1) for _ in range(2)], 1)
grain = low(rng.normal(size=N), 18)
grain = np.clip(1 + 0.35 * grain / grain.std(), 0.3, 1.8)
pts = [(0, 0.0), (0.25, 1.0), (ev["snap"] - 0.12, 0.8), (ev["snap"], 0.0), (lift[0], 0), (lift[1], 0.75), (lift[2], 0.75), (lift[3] - 0.02, 0)]
for s in ("horse", "earth", "snow"):
    pts += [(scene[s] - 0.27, 0), (scene[s], 0.6), (scene[s] + 0.24, 0)]
mix += air * (grain * env(pts) * 0.060)[:, None]

# --- clock ---------------------------------------------------------------------------------------------------
jumps = ev["ticks"]
for k in range(2, 40):
    x = b(k)
    still = lift[0] - 0.01 < x < lift[3] - 0.01 or ev["lapse"][0] < x < ev["lapse"][1]
    if not still and min(abs(x - j) for j in jumps) > 0.05:
        put(tick(k % 2 == 1), x, 0.10, 0.12 * (-1) ** k)
for i, j in enumerate(jumps):
    noon = abs(j - ev["noon"]) < 0.01
    put(tick(i % 2 == 1), j, 0.42 if noon else 0.30, 0, 0.3)
    put(ring([140, 212], [0.7, 0.3], [0.05, 0.03], 0.25, 0.002), j, 0.22)
    if noon:
        put(ring([74, 111, 163], [0.8, 0.4, 0.2], [0.14, 0.09, 0.05], 0.6, 0.003), j, 0.34, 0, 0.3)
    turns = 10 if noon else 4
    for q in range(turns if i else 0):  # the gears turning into place
        put(tick(), j - 0.03 * turns + q * 0.03 - 0.005, 0.03 + 0.008 * q, 0.2)
put(bell(74, 2.0), ev["snap"], 0.10, 0, 0.6)
# time lapse: one click for every picture, plus the whirr of the gears
steps = np.array(ev["lapseSteps"])
rate = 1 / np.gradient(steps)
for i, s in enumerate(steps):
    put(tick(i % 2 == 1), s, 0.17 if rate[i] < 14 else 0.085, 0.25 * np.sin(i * 0.9), 0.2)
speed = sosfiltfilt(butter(2, 1.5, "low", fs=SR, output="sos"), np.interp(t, steps, rate, left=0, right=0))
ph = 2 * np.pi * np.cumsum(60 + speed * 7.5) / SR
whirr = (np.sin(ph) + 0.5 * np.sin(2 * ph + 1) + 0.3 * np.sin(3.02 * ph) + 0.2 * np.sin(5 * ph)) * (0.75 + 0.25 * np.sin(ph / 6))
whirr += 0.9 * band(rng.normal(size=N), 500, 2200)
lap = env([(ev["lapse"][0], 0), (ev["lapse"][0] + 1.1, 1), (ev["lapse"][1] - 1.0, 1), (ev["lapse"][1] - 0.05, 0)])
w = low(whirr, 2600) * lap * np.clip(speed / 30, 0, 1) * 0.055
mix += np.stack([w, np.roll(w, 90)], 1)
for m, g in ((62, 0.16), (69, 0.10), (74, 0.07)):
    put(bell(m, 2.8), ev["noon"], g, 0, 0.6)
put(bell(74, 1.8), lift[3], 0.09, 0, 0.6)

# --- horse: a gallop has four footfalls and then a moment in the air -------------------------------------------
for i, s in enumerate(ev["horseSteps"]):
    put(tick(i % 2 == 1), s, 0.16, 0, 0.25)
    put(hoof(i % 4 > 1), s, 0.10 + 0.02 * i, 0, 0.2)
at = ev["gallop"][0]
while at < ev["gallop"][1] - 0.1:
    for k, d in enumerate(ev["footfalls"]):
        put(hoof(k > 1), at + d, [0.34, 0.27, 0.31, 0.38][k], [-0.25, 0.2, -0.1, 0.25][k], 0.22)
    at += 2 * BEAT
for k in range(44, 52):  # bass on the beat
    put(bass(38 if k < 48 else 34, 0.16, 0.45, 0.008), b(k), 0.16 if k % 2 == 0 else 0.10)

# --- earth: slow broken chord ----------------------------------------------------------------------------------
for i, m in enumerate([65, 69, 72, 77, 72, 69, 65, 72, 69, 72, 77, 64, 67, 72, 76, 72, 67, 64, 72, 67, 72, 76]):
    put(bell(m, 1.6, 0.5), scene["earth"] + b(0.5 + i * 0.5), 0.085 if i % 2 else 0.11, 0.5 * np.sin(i * 1.3), 0.7)
for k in range(53, 64, 2):
    put(bass(41 if k < 58 else 36, 0.4, 0.95, 0.02), b(k), 0.13)

# --- snow: one small glass note per picture, in triplets, rising --------------------------------------------------
scale = [62, 65, 69, 70, 74, 77, 81, 82, 86, 89]
for i, s in enumerate(ev["snow"]):
    m = scale[i // 2] + (12 if i % 3 == 2 else 0)
    put(bell(m, 0.9, 0.7), s, 0.045 + 0.0024 * i + (0.03 if i % 3 == 2 else 0), 0.6 * np.sin(i * 2.1), 0.8)
for m, g, d in ((62, 0.17, 0.0), (69, 0.12, 0.06), (74, 0.11, 0.12), (78, 0.08, 0.18), (86, 0.04, 0.26)):
    put(bell(m, 4.5), ev["card"] + d, g, (m - 74) / 30, 0.7)

# --- room: short diffuse tail ------------------------------------------------------------------------------------
n = int(1.8 * SR)
s = np.arange(n) / SR
L = 1 << int(np.ceil(np.log2(N + n)))
for c in range(2):
    ir = low(rng.normal(size=n), 5200) * np.exp(-s / 0.38) * np.minimum(1, s / 0.012)
    ir /= np.sqrt((ir ** 2).sum())
    mix[:, c] += 0.5 * np.fft.irfft(np.fft.rfft(wet[:, c], L) * np.fft.rfft(ir, L), L)[:N]

mix = sosfiltfilt(butter(2, 32, "high", fs=SR, output="sos"), mix, axis=0)
mix *= (env([(0, 0), (0.06, 1), (ev["duration"] - 1.6, 1), (ev["duration"] - 0.02, 0)]))[:, None]


def loudness(path):
    r = subprocess.run(["ffmpeg", "-hide_banner", "-nostats", "-i", path, "-af", "ebur128=peak=true", "-f", "null", "-"], capture_output=True, text=True)
    tail = r.stderr.rsplit("Summary:", 1)[1]
    return float(tail.split("I:")[1].split("LUFS")[0]), float(tail.split("Peak:")[1].split("dBFS")[0])


out = sys.argv[1]
gain = 0.5 / np.abs(mix).max()
for _ in range(5):  # gain to -16 LUFS with a soft ceiling
    y = mix * gain
    a = np.abs(y)
    y = np.where(a > 0.5, np.sign(y) * (0.5 + 0.3 * np.tanh((a - 0.5) / 0.3)), y)
    wavfile.write(out, SR, (y * 32767).astype(np.int16))
    lufs, peak = loudness(out)
    gain *= 10 ** ((-16 - lufs) / 20)
print(f"{ev['duration']:.2f} s, {lufs:.1f} LUFS, true peak {peak:.1f} dBFS, over the knee {100 * np.mean(a > 0.5):.2f} percent of samples")
