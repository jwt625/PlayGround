"""Fold band envelopes over one bar (main section) to measure rhythmic amplitude gating.
Usage: gate_shape.py <audio> [--t0 -0.019 --bpm 105.98 --start 18.2 --end 81.4]
Prints per band: envelope (dB re max) at 64 points per bar; writes outputs/analysis/gate_shape_<stem>.json"""
import argparse, json
from pathlib import Path
import numpy as np, librosa
from scipy.signal import butter, sosfiltfilt
ap = argparse.ArgumentParser(); ap.add_argument("audio"); ap.add_argument("--t0", type=float, default=-0.019); ap.add_argument("--bpm", type=float, default=105.98)
ap.add_argument("--start", type=float, default=18.2); ap.add_argument("--end", type=float, default=81.4); args = ap.parse_args()
sr = 22050; y, _ = librosa.load(args.audio, sr=sr)
bar = 4 * 60 / args.bpm; N = 64
bands = {"sub 30-65": (30, 65), "bass 65-200": (65, 200), "low-mid 200-500": (200, 500), "mid 500-2k": (500, 2000), "high 2k-8k": (2000, 8000)}
res = {}
for name, (lo, hi) in bands.items():
    x = sosfiltfilt(butter(4, [lo, hi], "bp", fs=sr, output="sos"), y)
    env = np.sqrt(sosfiltfilt(butter(2, 60, "lp", fs=sr, output="sos"), x ** 2).clip(0))
    t = np.arange(len(y)) / sr
    m = (t >= args.start) & (t < args.end)
    ph = (((t[m] - args.t0) / bar) % 1.0 * N).astype(int)
    prof = np.array([env[m][ph == k].mean() for k in range(N)])
    db = 20 * np.log10(prof / prof.max())
    res[name] = [round(float(v), 2) for v in db]
    print(f"{name:16s} depth {-db.min():5.1f} dB | per 16th (4 pts each): " + " ".join(f"{v:4.0f}" for v in db))
Path(f"outputs/analysis/gate_shape_{Path(args.audio).stem}.json").write_text(json.dumps({"points_per_bar": N, "bands_db": res}, indent=1))
