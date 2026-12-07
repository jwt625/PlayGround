"""Fit timbre/level parameters by per-segment note-level profile error vs the reference.

Profile: for each progression segment, mean semitone-CQT level of C3..C8 in dB re the segment max.
Error: mean |ref - render| over notes where ref > -16 dB (render clipped at -30), averaged over segments.
Usage: uv run python scripts/fit_tone.py [--only intro|main]   (candidates in CANDS below)
Writes outputs/analysis/fit_tone.json.
"""
import argparse, json, subprocess
from pathlib import Path
import numpy as np, librosa, yaml

ROOT = Path(__file__).resolve().parent.parent
SR, HOP, M0 = 22050, 256, 48  # from C3


def profile(path: str, cfg: dict) -> np.ndarray:
    y, _ = librosa.load(path, sr=SR)
    C = np.abs(librosa.cqt(y, sr=SR, hop_length=HOP, fmin=librosa.midi_to_hz(M0), n_bins=61 * 3, bins_per_octave=36, filter_scale=2)).reshape(61, 3, -1).max(1)
    t = librosa.times_like(C, sr=SR, hop_length=HOP)
    bar = cfg["beats_per_bar"] * 60 / cfg["tempo_bpm"]; t0 = cfg.get("start_offset_s", 0.0); P = []
    for seg in cfg["progression"]:
        t1 = t0 + seg["bars"] * bar
        e = C[:, (t >= t0 + 0.25) & (t < t1 - 0.05)].mean(1)
        P.append(20 * np.log10(e / e.max() + 1e-9)); t0 = t1
    return np.array(P)


def err(R, X, rows):
    out = []
    for i in rows:
        m = R[i] > -16
        out.append(np.mean(np.abs(R[i][m] - np.maximum(X[i][m], -30))))
    return float(np.mean(out))


CANDS = {
    "current": [],
    "held+3dB": ["tracks.held.level=0.42"],
    "held-3dB": ["tracks.held.level=0.21"],
    "bass+2dB": ["tracks.bass.level=0.63"],
    "arp+2dB": ["tracks.arp.level=1.1"],
    "rev+": ["tracks.arp.fx.reverb_send=0.7"],
}

if __name__ == "__main__":
    ap = argparse.ArgumentParser(); ap.add_argument("--extra", action="append", default=[], help="name=set1;set2 extra candidate")
    args = ap.parse_args()
    for e in args.extra:
        k, v = e.split("=", 1); CANDS[k] = v.split(";")
    cfg = yaml.safe_load((ROOT / "config/song.yaml").read_text())
    R = profile(str(ROOT / "SonOfFlynn_loop1x.mp3"), cfg)
    intro = [i for i, s in enumerate(cfg["progression"]) if s["section"] == "intro"]
    main = [i for i, s in enumerate(cfg["progression"]) if s["section"] == "main"]
    res = {}
    for name, sets in CANDS.items():
        a = ["uv", "run", "python", str(ROOT / "scripts/render.py"), "--no-mp3", "--name", "_fit_tone"]
        for s in sets:
            a += ["--set", s]
        subprocess.run(a, check=True, capture_output=True)
        X = profile(str(ROOT / "outputs/render/_fit_tone.wav"), cfg)
        res[name] = {"sets": sets, "err_all_db": round(err(R, X, range(len(R))), 2), "err_intro_db": round(err(R, X, intro), 2), "err_main_db": round(err(R, X, main), 2)}
        print(f"{name:22s} all {res[name]['err_all_db']:.2f}  intro {res[name]['err_intro_db']:.2f}  main {res[name]['err_main_db']:.2f}", flush=True)
    for f in ("_fit_tone.wav", "resolved/_fit_tone.yaml"):
        (ROOT / "outputs/render" / f).unlink(missing_ok=True)
    (ROOT / "outputs/analysis/fit_tone.json").write_text(json.dumps(res, indent=1))
