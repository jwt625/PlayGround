"""Per segment: high-register (C3+) semitone peaks with level and 16th-rate modulation index (raw notegram).
Sustained voices -> low mod; arpeggio notes -> high mod. Usage: note_mod.py <audio> [--song config/song.yaml] [--bars-per-seg N]"""
import argparse
from pathlib import Path
import numpy as np, librosa, yaml
ap = argparse.ArgumentParser(); ap.add_argument("audio"); ap.add_argument("--song", default="config/song.yaml"); ap.add_argument("--thr", type=float, default=16)
args = ap.parse_args()
cfg = yaml.safe_load(Path(args.song).read_text())
sr, hop, m0 = 22050, 128, 21
y, _ = librosa.load(args.audio, sr=sr)
C = np.abs(librosa.cqt(y, sr=sr, hop_length=hop, fmin=librosa.midi_to_hz(m0), n_bins=88 * 3, bins_per_octave=36, filter_scale=2)).reshape(88, 3, -1).max(1)
t = librosa.times_like(C, sr=sr, hop_length=hop)
bar = cfg["beats_per_bar"] * 60 / cfg["tempo_bpm"]; step = bar / 16; nper = int(round(step * sr / hop))
t0 = cfg.get("start_offset_s", 0.0)
for i, seg in enumerate(cfg["progression"]):
    t1 = t0 + seg["bars"] * bar
    i0 = np.searchsorted(t, t0 + 0.25); i1 = np.searchsorted(t, t1 - 0.05)
    i1 = i0 + ((i1 - i0) // nper) * nper
    S = C[27:, i0:i1]
    mean = S.mean(1); db = 20 * np.log10(mean / mean.max())
    e = S.reshape(S.shape[0], -1, nper)
    mod = (e.max(2) - e.min(2)).mean(1) / (mean + 1e-12)
    items = [f"{librosa.midi_to_note(m0 + 27 + k, unicode=False)}:{db[k]:.0f}/{mod[k]:.2f}" for k in range(S.shape[0]) if db[k] > -args.thr and db[k] >= db[max(k-1,0)] and db[k] >= db[min(k+1,S.shape[0]-1)]]
    print(f"seg {i:2d} t={t0:6.2f} {seg.get('bass')}: " + " ".join(items))
    t0 = t1
