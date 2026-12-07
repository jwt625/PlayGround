"""Compare reference vs render: spectrograms, long-term spectrum, band levels per section, chroma similarity.

Usage: uv run python scripts/compare.py <reference> <render> [--out outputs/compare/<render stem>]
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import librosa
import librosa.display
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pyloudnorm as pyln

BANDS = {"sub 20-60": (20, 60), "bass 60-250": (60, 250), "lowmid 250-1k": (250, 1000), "mid 1-4k": (1000, 4000), "high 4-11k": (4000, 11025)}


def load(p: str, sr: int) -> tuple[np.ndarray, np.ndarray]:
    st, _ = librosa.load(p, sr=sr, mono=False)
    n = st.shape[-1]
    return librosa.to_mono(st), st if st.ndim == 2 else np.stack([st, st])


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("ref")
    ap.add_argument("render")
    ap.add_argument("--out", default=None)
    ap.add_argument("--bpm", type=float, default=None, help="default: from <render dir>/resolved/<stem>.yaml, else 105.98")
    args = ap.parse_args()
    sr = 22050
    bpm, split = 105.98, 18.3
    ry = Path(args.render).parent / "resolved" / (Path(args.render).stem + ".yaml")
    if ry.exists():
        import yaml

        rc = yaml.safe_load(ry.read_text())
        bpm = rc["tempo_bpm"]
        bar_s = rc["beats_per_bar"] * 60 / bpm
        split = rc.get("start_offset_s", 0) + bar_s * sum(s["bars"] for s in rc["progression"] if s["section"] == "intro") + 0.2
    bpm = args.bpm or bpm
    sections = {f"intro 0-{split:.1f}": (0, split - 0.3), f"main {split:.1f}-end": (split, 1e9)}
    out = Path(args.out or f"outputs/compare/{Path(args.render).stem}")
    out.mkdir(parents=True, exist_ok=True)
    a, ast = load(args.ref, sr)
    b, bst = load(args.render, sr)
    n = min(len(a), len(b))
    a, b, ast, bst = a[:n], b[:n], ast[:, :n], bst[:, :n]

    nfft, hop = 4096, 512
    A = np.abs(librosa.stft(a, n_fft=nfft, hop_length=hop)) ** 2
    B = np.abs(librosa.stft(b, n_fft=nfft, hop_length=hop)) ** 2
    f = librosa.fft_frequencies(sr=sr, n_fft=nfft)
    t = librosa.times_like(A, sr=sr, hop_length=hop)

    res: dict = {}
    meter = pyln.Meter(sr)
    res["lufs"] = {"ref": round(meter.integrated_loudness(ast.T), 2), "render": round(meter.integrated_loudness(bst.T), 2)}
    res["side_to_mid_db"] = {
        k: round(float(10 * np.log10(np.mean((s[0] - s[1]) ** 2) / np.mean((s[0] + s[1]) ** 2) + 1e-12)), 2) for k, s in (("ref", ast), ("render", bst))
    }
    res["band_db_render_minus_ref"] = {}
    for sname, (s0, s1) in sections.items():
        tm = (t >= s0) & (t < s1)
        row = {}
        for bname, (lo, hi) in BANDS.items():
            fm = (f >= lo) & (f < hi)
            ea = A[np.ix_(fm, tm)].sum(0).mean()
            eb = B[np.ix_(fm, tm)].sum(0).mean()
            row[bname] = round(float(10 * np.log10(eb / ea)), 1)
        res["band_db_render_minus_ref"][sname] = row

    ca = librosa.feature.chroma_cqt(y=a, sr=sr, hop_length=hop, bins_per_octave=36)
    cb = librosa.feature.chroma_cqt(y=b, sr=sr, hop_length=hop, bins_per_octave=36)
    bar = 4 * 60 / bpm
    cors = []
    for k in range(int(t[-1] / bar)):
        m = (t >= k * bar) & (t < (k + 1) * bar)
        va, vb = ca[:, m].mean(1), cb[:, m].mean(1)
        cors.append(round(float(np.corrcoef(va, vb)[0, 1]), 3))
    res["chroma_corr_per_bar"] = cors
    res["chroma_corr_mean"] = round(float(np.mean(cors)), 3)
    Ma = librosa.power_to_db(librosa.feature.melspectrogram(S=A, sr=sr, n_mels=96))
    Mb = librosa.power_to_db(librosa.feature.melspectrogram(S=B, sr=sr, n_mels=96))
    res["mel_db_mae"] = round(float(np.mean(np.abs(np.clip(Ma, Ma.max() - 80, None) - np.clip(Mb, Mb.max() - 80, None)))), 2)
    oa = librosa.onset.onset_strength(y=a, sr=sr, hop_length=hop)
    ob = librosa.onset.onset_strength(y=b, sr=sr, hop_length=hop)
    res["onset_env_corr"] = round(float(np.corrcoef(oa, ob)[0, 1]), 3)
    (out / "metrics.json").write_text(json.dumps(res, indent=1))
    print(json.dumps({k: v for k, v in res.items() if k != "chroma_corr_per_bar"}, indent=1))
    print("chroma corr per bar:", cors)

    fig, ax = plt.subplots(2, 1, figsize=(16, 9), sharex=True, constrained_layout=True)
    for i, (S, lab) in enumerate(((A, "reference"), (B, "render"))):
        librosa.display.specshow(librosa.power_to_db(S, ref=A.max()), sr=sr, hop_length=hop, x_axis="time", y_axis="log", ax=ax[i], cmap="magma", vmin=-90, vmax=0)
        ax[i].set_ylabel(f"{lab}  Hz")
    fig.savefig(out / "spectrograms.png", dpi=100)
    plt.close(fig)

    fig, ax = plt.subplots(1, 2, figsize=(16, 4.5), constrained_layout=True)
    for j, (sname, (s0, s1)) in enumerate(sections.items()):
        tm = (t >= s0) & (t < s1)
        for S, lab in ((A, "reference"), (B, "render")):
            ax[j].semilogx(f[1:], 10 * np.log10(S[1:, tm].mean(1) + 1e-12), lw=0.8, label=lab)
        ax[j].set_xlim(20, 11025)
        ax[j].set_xlabel(f"Hz ({sname} s)")
        ax[j].set_ylabel("dB")
        ax[j].legend()
    fig.savefig(out / "ltas.png", dpi=100)
    plt.close(fig)


if __name__ == "__main__":
    main()
