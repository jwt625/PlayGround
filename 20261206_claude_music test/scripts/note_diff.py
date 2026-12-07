"""Per-segment note-level diff: semitone-grid CQT peaks (harmonic part) in reference vs render.

Usage: uv run python scripts/note_diff.py <ref> <render> [--song config/song.yaml] [--thr 18]
For each 2-bar segment prints notes within `thr` dB of the segment max that are local peaks,
and flags notes strong in ref but weak in render (MISSING) and vice versa (EXTRA).
Writes outputs/analysis/note_diff.json.
"""
import argparse, json
from pathlib import Path
import numpy as np, librosa, yaml

ap = argparse.ArgumentParser()
ap.add_argument("ref"); ap.add_argument("render")
ap.add_argument("--song", default="config/song.yaml"); ap.add_argument("--thr", type=float, default=18.0)
ap.add_argument("--gap", type=float, default=8.0, help="dB difference to call a note missing/extra")
args = ap.parse_args()
cfg = yaml.safe_load(Path(args.song).read_text())
sr = 22050; hop = 256; m0 = 21  # A0
bar = cfg["beats_per_bar"] * 60 / cfg["tempo_bpm"]

def notegram(path):
    y, _ = librosa.load(path, sr=sr)
    yh = librosa.effects.harmonic(y, margin=2)
    C = np.abs(librosa.cqt(yh, sr=sr, hop_length=hop, fmin=librosa.midi_to_hz(m0), n_bins=88 * 3, bins_per_octave=36, filter_scale=2))
    C = C.reshape(88, 3, -1).max(1)  # max over the 3 bins of each semitone (+-33 cents)
    return C, librosa.times_like(C, sr=sr, hop_length=hop)

A, t = notegram(args.ref); B, tb = notegram(args.render)
n = min(A.shape[1], B.shape[1]); A, B, t = A[:, :n], B[:, :n], t[:n]
name = lambda k: librosa.midi_to_note(m0 + k, unicode=False)
out = []
t0 = cfg.get("start_offset_s", 0.0)
for i, seg in enumerate(cfg["progression"]):
    t1 = t0 + seg["bars"] * bar
    m = (t >= t0 + 0.25) & (t < t1 - 0.05)
    row = {"seg": i, "t0": round(t0, 2), "chord": seg["chord"], "bass": seg.get("bass"), "top": seg.get("top")}
    print(f"--- seg {i:2d} t={t0:6.2f} chord={seg['chord']} bass={seg.get('bass')} top={seg.get('top')}")
    for reg, (k0, k1) in {"low": (0, 27), "high": (27, 88)}.items():  # A0-B2 | C3-C8
        ea = 20 * np.log10(A[k0:k1, m].mean(1) + 1e-9); eb = 20 * np.log10(B[k0:k1, m].mean(1) + 1e-9)
        ea -= ea.max(); eb -= eb.max()
        L = k1 - k0
        def peaks(e):
            return [k for k in range(L) if e[k] > -args.thr and e[k] >= e[max(k - 1, 0)] and e[k] >= e[min(k + 1, L - 1)]]
        pa, pb = peaks(ea), peaks(eb)
        nm = lambda k: name(k + k0)
        r = {"ref": [f"{nm(k)}:{ea[k]:.0f}" for k in pa], "ren": [f"{nm(k)}:{eb[k]:.0f}" for k in pb],
             "missing": [nm(k) + f"({ea[k]:.0f}/{eb[k]:.0f})" for k in pa if ea[k] - eb[k] > args.gap],
             "extra": [nm(k) + f"({eb[k]:.0f}/{ea[k]:.0f})" for k in pb if eb[k] - ea[k] > args.gap]}
        row[reg] = r
        print(f"  [{reg}] ref:", " ".join(r["ref"]))
        print(f"  [{reg}] ren:", " ".join(r["ren"]))
        print(f"  [{reg}] MISSING:", " ".join(r["missing"]), "| EXTRA:", " ".join(r["extra"]))
    out.append(row)
    t0 = t1
Path("outputs/analysis/note_diff.json").write_text(json.dumps(out, indent=1))
