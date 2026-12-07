"""Bass harmonic profile per main segment: level of partial h (1..16) of the configured bass note, dB re partial 1.
High-resolution STFT (1.35 Hz bins), segment-mean power, peak within +-max(1.2%, 1.5 bins) of h*f0.
Usage: bass_harmonics.py <audio> [--song config/song.yaml]"""
import argparse, json
from pathlib import Path
import numpy as np, librosa, yaml
ap = argparse.ArgumentParser(); ap.add_argument("audio"); ap.add_argument("--song", default="config/song.yaml"); args = ap.parse_args()
cfg = yaml.safe_load(Path(args.song).read_text())
sr = 22050; nfft = 16384; hop = 2048
y, _ = librosa.load(args.audio, sr=sr)
S = np.abs(librosa.stft(y, n_fft=nfft, hop_length=hop)) ** 2
f = librosa.fft_frequencies(sr=sr, n_fft=nfft); t = librosa.times_like(S, sr=sr, hop_length=hop, n_fft=nfft)
bar = cfg["beats_per_bar"] * 60 / cfg["tempo_bpm"]; t0 = cfg.get("start_offset_s", 0.0)
rows = []
for seg in cfg["progression"]:
    t1 = t0 + seg["bars"] * bar
    if seg.get("bass"):
        P = S[:, (t >= t0 + 0.4) & (t < t1 - 0.2)].mean(1)
        f0 = librosa.note_to_hz(seg["bass"])
        lv = []
        for h in range(1, 17):
            w = max(0.012 * h * f0, 1.5 * f[1])
            m = (f > h * f0 - w) & (f < h * f0 + w)
            lv.append(10 * np.log10(P[m].max() + 1e-20))
        lv = np.array(lv) - lv[0]
        rows.append(lv)
        print(f"{seg['bass']:>4} " + " ".join(f"{v:6.1f}" for v in lv))
    t0 = t1
med = np.median(np.array(rows), 0)
print("median " + " ".join(f"{v:6.1f}" for v in med))
Path(f"outputs/analysis/bass_harmonics_{Path(args.audio).stem}.json").write_text(json.dumps({"partials": list(range(1, 17)), "median_db_re_h1": [round(float(v), 1) for v in med], "per_segment": [[round(float(v), 1) for v in r] for r in rows]}, indent=1))
