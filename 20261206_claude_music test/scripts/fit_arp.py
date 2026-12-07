"""Analysis-by-synthesis: render arp-pattern hypotheses (intro only) and score per-16th-step CQT similarity to the reference.

Usage: uv run python scripts/fit_arp.py
"""
import subprocess, sys
from pathlib import Path
import numpy as np, librosa

ROOT = Path(__file__).resolve().parent.parent
sr = 22050; dt = 60 / 105.98 / 4; hop = 128
HYP = {
    'r1_up6_336': ['tracks.arp.pattern.layers=[{octave: 0, level: 1.0}, {octave: 2, level: 0.32}]'],
    'r1_down6_336': ['tracks.arp.pattern.layers=[{octave: 0, level: 1.0}, {octave: 2, level: 0.32}]', 'tracks.arp.pattern.direction=down'],
    'r1_up4_4444': ['tracks.arp.pattern.layers=[{octave: 0, level: 1.0}, {octave: 2, level: 0.32}]', 'tracks.arp.pattern.groups=[4,4,4,4]', 'tracks.arp.pattern.span=4'],
    'r1_up8_88': ['tracks.arp.pattern.layers=[{octave: 0, level: 1.0}, {octave: 2, level: 0.32}]', 'tracks.arp.pattern.groups=[8,8]', 'tracks.arp.pattern.span=8'],
    'r1_updown16': ['tracks.arp.pattern.layers=[{octave: 0, level: 1.0}, {octave: 2, level: 0.32}]', 'tracks.arp.pattern.groups=[16]', 'tracks.arp.pattern.order=[0,1,2,3,4,5,4,3,2,1,0,1,2,3,4,5]'],
    'r1_up6_straight16': ['tracks.arp.pattern.layers=[{octave: 0, level: 1.0}, {octave: 2, level: 0.32}]', 'tracks.arp.pattern.groups=[16]'],
    'r2_L0': ['tracks.arp.pattern.layers=[{octave: 0, level: 1.0}]'],
    'r2_L0+1@0.32': ['tracks.arp.pattern.layers=[{octave: 0, level: 1.0}, {octave: 1, level: 0.32}]'],
    'r2_L0+1@0.6': ['tracks.arp.pattern.layers=[{octave: 0, level: 1.0}, {octave: 1, level: 0.6}]'],
    'r2_L0+1@0.8': ['tracks.arp.pattern.layers=[{octave: 0, level: 1.0}, {octave: 1, level: 0.8}]'],
    'r2_L0+1@1.0': ['tracks.arp.pattern.layers=[{octave: 0, level: 1.0}, {octave: 1, level: 1.0}]'],
    'r2_L0+1+2': ['tracks.arp.pattern.layers=[{octave: 0, level: 1.0}, {octave: 1, level: 0.5}, {octave: 2, level: 0.3}]'],
    'r2_L+1only': ['tracks.arp.pattern.layers=[{octave: 1, level: 1.0}]'],
    'r2_L0+1@0.8_gate0.5': ['tracks.arp.pattern.layers=[{octave: 0, level: 1.0}, {octave: 1, level: 0.8}]', 'tracks.arp.pattern.gate=0.5'],
    'r3_L0+1+2_gate0.5': ['tracks.arp.pattern.layers=[{octave: 0, level: 1.0}, {octave: 1, level: 0.5}, {octave: 2, level: 0.3}]', 'tracks.arp.pattern.gate=0.5'],
    'r3_L0+1+2_gate0.35': ['tracks.arp.pattern.layers=[{octave: 0, level: 1.0}, {octave: 1, level: 0.5}, {octave: 2, level: 0.3}]', 'tracks.arp.pattern.gate=0.35'],
    'r3_L0+1@0.8_gate0.35': ['tracks.arp.pattern.layers=[{octave: 0, level: 1.0}, {octave: 1, level: 0.8}]', 'tracks.arp.pattern.gate=0.35'],
    'r3_L0+1@0.8_gate0.5_ampd0.5': ['tracks.arp.pattern.layers=[{octave: 0, level: 1.0}, {octave: 1, level: 0.8}]', 'tracks.arp.pattern.gate=0.5', 'tracks.arp.patch.amp.d=0.5'],
}


def stepfeat(path: str, nsteps: int = 128) -> np.ndarray:
    y, _ = librosa.load(path, sr=sr, duration=18.2)
    C = np.abs(librosa.cqt(y, sr=sr, hop_length=hop, fmin=librosa.note_to_hz("C3"), n_bins=48 * 3, bins_per_octave=36, filter_scale=2))[::3]  # center bins (fmin is a bin center)
    L = np.log1p(100 * C / C.max())
    t = librosa.times_like(C, sr=sr, hop_length=hop)
    F = []
    for s in range(nsteps):
        i0 = np.searchsorted(t, s * dt - 0.01); i1 = np.searchsorted(t, s * dt + 0.06)
        v = np.maximum(0, L[:, i1] - L[:, i0])  # newly struck energy
        F.append(v / (np.linalg.norm(v) + 1e-9))
    return np.array(F)


ref = stepfeat(str(ROOT / "SonOfFlynn_loop1x.mp3"))
results: dict = {}
for name, sets in HYP.items():
    args = ["uv", "run", "python", str(ROOT / "scripts/render.py"), "--no-mp3", "--name", f"_fit_{name}", "--set", "tracks.bass.mute=true", "--set", "tracks.held.mute=true"]
    for s in sets:
        args += ["--set", s]
    subprocess.run(args, check=True, capture_output=True)
    wav = ROOT / f"outputs/render/_fit_{name}.wav"
    F = stepfeat(str(wav))
    sim = (F * ref).sum(1)
    results[name] = {"mean_step_cosine": round(float(sim.mean()), 4), "per_bar": [round(float(v), 3) for v in sim.reshape(-1, 16).mean(1)]}
    print(f"{name:22s} mean step cosine {sim.mean():.3f}  per-bar {np.round(sim.reshape(-1, 16).mean(1), 2)}")
    wav.unlink()
    (wav.parent / "resolved" / f"_fit_{name}.yaml").unlink(missing_ok=True)

import json
(ROOT / "outputs/analysis/fit_arp.json").write_text(json.dumps({"metric": "mean cosine of per-16th-step positive CQT flux (C3-B6, center bins), arp-only render vs reference intro, 128 steps", "hypotheses": HYP, "results": results}, indent=1))
