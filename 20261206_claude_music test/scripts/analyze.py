"""Spectral / musical analysis of an audio file.

Usage: uv run python scripts/analyze.py <audio> [--out outputs/analysis]
Writes analysis.json and figures. Measured quantities only.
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

NOTE_NAMES = ["C", "C#", "D", "D#", "E", "F", "F#", "G", "G#", "A", "A#", "B"]
# Krumhansl-Kessler key profiles
KK_MAJ = np.array([6.35, 2.23, 3.48, 2.33, 4.38, 4.09, 2.52, 5.19, 2.39, 3.66, 2.29, 2.88])
KK_MIN = np.array([6.33, 2.68, 3.52, 5.38, 2.60, 3.53, 2.54, 4.75, 3.98, 2.69, 3.34, 3.17])


def estimate_key(chroma_mean: np.ndarray) -> list[dict]:
    out = []
    for i in range(12):
        for name, prof in (("major", KK_MAJ), ("minor", KK_MIN)):
            r = float(np.corrcoef(chroma_mean, np.roll(prof, i))[0, 1])
            out.append({"key": f"{NOTE_NAMES[i]} {name}", "r": round(r, 3)})
    return sorted(out, key=lambda d: -d["r"])[:5]


def chord_templates() -> tuple[list[str], np.ndarray]:
    names, tmps = [], []
    for root in range(12):
        for q, ivs in (("", (0, 4, 7)), ("m", (0, 3, 7))):
            t = np.zeros(12)
            t[[(root + i) % 12 for i in ivs]] = 1
            names.append(NOTE_NAMES[root] + q)
            tmps.append(t / np.linalg.norm(t))
    return names, np.array(tmps)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("audio")
    ap.add_argument("--out", default="outputs/analysis")
    ap.add_argument("--sr", type=int, default=22050)
    args = ap.parse_args()
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)

    y_st, sr = librosa.load(args.audio, sr=args.sr, mono=False)
    y = librosa.to_mono(y_st)
    dur = len(y) / sr
    hop = 512
    res: dict = {"file": Path(args.audio).name, "sr_analysis": sr, "duration_s": round(dur, 3)}

    # Loudness / stereo
    rms = librosa.feature.rms(y=y, hop_length=hop)[0]
    t_rms = librosa.times_like(rms, sr=sr, hop_length=hop)
    mid, side = (y_st[0] + y_st[1]) / 2, (y_st[0] - y_st[1]) / 2
    res["peak_dbfs"] = round(20 * np.log10(np.max(np.abs(y_st)) + 1e-12), 2)
    res["rms_dbfs"] = round(20 * np.log10(np.sqrt(np.mean(y**2)) + 1e-12), 2)
    res["side_to_mid_db"] = round(10 * np.log10(np.mean(side**2) / np.mean(mid**2)), 2)

    # Tempo / beats
    onset_env = librosa.onset.onset_strength(y=y, sr=sr, hop_length=hop)
    tempo, beats = librosa.beat.beat_track(onset_envelope=onset_env, sr=sr, hop_length=hop)
    beat_t = librosa.frames_to_time(beats, sr=sr, hop_length=hop)
    tg = librosa.feature.tempogram(onset_envelope=onset_env, sr=sr, hop_length=hop)
    ac_tempi = librosa.tempo_frequencies(tg.shape[0], sr=sr, hop_length=hop)
    tg_mean = tg.mean(axis=1)
    valid = (ac_tempi > 40) & (ac_tempi < 220)
    top = np.argsort(-tg_mean * valid)[:6]
    res["tempo_bpm_beat_track"] = round(float(np.atleast_1d(tempo)[0]), 2)
    res["tempo_candidates"] = [{"bpm": round(float(ac_tempi[i]), 1), "strength": round(float(tg_mean[i]), 3)} for i in top]
    res["beat_times_s"] = [round(float(b), 3) for b in beat_t]
    if len(beat_t) > 4:
        ibi = np.diff(beat_t)
        res["beat_interval_median_s"] = round(float(np.median(ibi)), 4)
        res["tempo_bpm_from_median_ibi"] = round(60 / float(np.median(ibi)), 2)

    # 16th-grid fit to intro onsets (before the bass enters), tuning, onset rate per section
    on_t = librosa.onset.onset_detect(y=y, sr=sr, hop_length=128, units="time")
    intro_on = on_t[on_t < 17.9]
    best = (1e9, 0.0, 0.0)
    for dt in np.arange(0.1380, 0.1430, 0.00002):
        for t0 in np.arange(-0.07, 0.07, 0.001):
            err = float(np.mean(np.abs(intro_on - (t0 + np.round((intro_on - t0) / dt) * dt))))
            if err < best[0]:
                best = (err, float(dt), float(t0))
    res["grid_fit_intro"] = {"n_onsets": int(len(intro_on)), "step_s": round(best[1], 5), "bpm": round(60 / (4 * best[1]), 3), "t0_s": round(best[2], 3), "mean_abs_err_ms": round(best[0] * 1000, 2)}
    res["onsets_per_s"] = {f"{a}-{b}": round(float(np.sum((on_t >= a) & (on_t < b)) / (b - a)), 2) for a, b in ((0, 18), (18.3, 50), (50, 81.5))}
    res["tuning_semitones"] = {f"{a}-{b}": round(float(librosa.estimate_tuning(y=y[int(a * sr) : int(b * sr)], sr=sr, resolution=0.01)), 3) for a, b in ((0, 18), (18, 50), (50, 81))}
    res["rms_dbfs_intro_vs_main"] = {
        "0-17.5": round(float(20 * np.log10(np.sqrt(np.mean(y[: int(17.5 * sr)] ** 2)))), 2),
        "18.5-81": round(float(20 * np.log10(np.sqrt(np.mean(y[int(18.5 * sr) :] ** 2)))), 2),
    }

    # HPSS
    y_h, y_p = librosa.effects.hpss(y)
    res["harmonic_energy_frac"] = round(float(np.sum(y_h**2) / np.sum(y**2)), 3)

    # Chroma / key
    chroma = librosa.feature.chroma_cqt(y=y_h, sr=sr, hop_length=hop, bins_per_octave=36)
    cm = chroma.mean(axis=1)
    res["chroma_mean"] = {NOTE_NAMES[i]: round(float(cm[i]), 3) for i in range(12)}
    res["key_candidates"] = estimate_key(cm)

    # Beat-synchronous chords (per beat and per bar of 4)
    names, tmps = chord_templates()
    csync = librosa.util.sync(chroma, beats, aggregate=np.median)
    scores = tmps @ (csync / (np.linalg.norm(csync, axis=0, keepdims=True) + 1e-9))
    res["chords_per_beat"] = [
        {"t": round(float(beat_t[min(i, len(beat_t) - 1)]) if i > 0 else 0.0, 2), "chord": names[int(np.argmax(scores[:, i]))], "score": round(float(scores[:, i].max()), 2)}
        for i in range(scores.shape[1])
    ]

    # Bass line: pyin on low-passed harmonic part
    y_bass = librosa.effects.preemphasis(y_h, coef=-0.97)  # de-emphasis
    f0_b, vflag_b, vprob_b = librosa.pyin(y_bass, fmin=30, fmax=200, sr=sr, hop_length=hop, frame_length=4096)
    # Upper line: pyin 200-2000 Hz
    f0_m, vflag_m, _ = librosa.pyin(y_h, fmin=150, fmax=1500, sr=sr, hop_length=hop, frame_length=2048)
    tt = librosa.times_like(f0_b, sr=sr, hop_length=hop)

    def beat_notes(f0: np.ndarray, vf: np.ndarray) -> list:
        notes = []
        edges = np.concatenate([[0.0], beat_t, [dur]])
        for a, b in zip(edges[:-1], edges[1:]):
            m = (tt >= a) & (tt < b) & vf & np.isfinite(f0)
            if m.sum() < 3:
                notes.append(None)
                continue
            midi = np.round(np.median(librosa.hz_to_midi(f0[m])))
            notes.append(librosa.midi_to_note(int(midi)))
        return notes

    res["bass_note_per_beat"] = beat_notes(f0_b, vflag_b)
    mb = np.isfinite(f0_b) & (tt > 18.5)
    dev = librosa.hz_to_midi(f0_b[mb])
    res["bass_f0_median_dev_semitones"] = round(float(np.median(dev - np.round(dev))), 4)
    res["upper_note_per_beat"] = beat_notes(f0_m, vflag_m)

    # CQT note histogram per register (fine-grained pitch content)
    C = np.abs(librosa.cqt(y_h, sr=sr, hop_length=hop, fmin=librosa.note_to_hz("C1"), n_bins=84))
    Cdb = librosa.amplitude_to_db(C, ref=np.max)
    reg = {}
    for lo, hi, lab in ((0, 24, "C1-B2"), (24, 48, "C3-B4"), (48, 84, "C5-B7")):
        e = C[lo:hi].mean(axis=1)
        idx = np.argsort(-e)[:6] + lo
        reg[lab] = [librosa.midi_to_note(24 + int(i)) for i in idx]
    res["cqt_top_notes_by_register"] = reg

    # 16th-note grid onset pattern for drums (percussive part), folded over one bar
    onset_p = librosa.onset.onset_strength(y=y_p, sr=sr, hop_length=hop)
    # bands: low (kick), mid (snare), high (hat)
    S_p = np.abs(librosa.stft(y_p, hop_length=hop))
    freqs = librosa.fft_frequencies(sr=sr)
    bands = {"low_<150Hz": (20, 150), "mid_150-2k": (150, 2000), "high_>5k": (5000, 11000)}
    tp = librosa.times_like(onset_p, sr=sr, hop_length=hop)
    if len(beat_t) > 8:
        bp = float(np.median(np.diff(beat_t)))
        t0 = beat_t[0]
        grid = {}
        for lab, (lo, hi) in bands.items():
            m = (freqs >= lo) & (freqs < hi)
            env = np.maximum(0, np.diff(S_p[m].sum(axis=0), prepend=0))
            pos = ((tp - t0) / (bp / 4)) % 16
            hist = np.zeros(16)
            cnt = np.zeros(16)
            for p, e in zip(np.round(pos).astype(int) % 16, env):
                hist[p] += e
                cnt[p] += 1
            h = hist / np.maximum(cnt, 1)
            grid[lab] = [round(float(v), 2) for v in h / (h.max() + 1e-9)]
        res["drum_16th_grid_folded_per_bar"] = grid

    # Section energy per 4-beat bar and band energies
    S = np.abs(librosa.stft(y, n_fft=4096, hop_length=hop)) ** 2
    fq = librosa.fft_frequencies(sr=sr, n_fft=4096)
    ts = librosa.times_like(S, sr=sr, hop_length=hop)
    bars = beat_t[::4]
    band_def = {"sub_<60": (20, 60), "bass_60-250": (60, 250), "lowmid_250-2k": (250, 2000), "high_2k-8k": (2000, 8000), "air_>8k": (8000, 11025)}
    rows = []
    for a, b in zip(np.concatenate([[0.0], bars]), np.concatenate([bars, [dur]])):
        m = (ts >= a) & (ts < b)
        if not m.any():
            continue
        row = {"t0": round(float(a), 2)}
        for lab, (lo, hi) in band_def.items():
            fm = (fq >= lo) & (fq < hi)
            row[lab] = round(float(10 * np.log10(S[np.ix_(fm, m)].sum(axis=0).mean() + 1e-12)), 1)
        rows.append(row)
    res["bar_band_energy_db"] = rows
    ltas = S.mean(axis=1)
    res["spectral_centroid_hz_mean"] = round(float(librosa.feature.spectral_centroid(y=y, sr=sr).mean()), 1)

    (out / "analysis.json").write_text(json.dumps(res, indent=1, default=float))

    # Figures
    fig, ax = plt.subplots(5, 1, figsize=(16, 18), sharex=True, constrained_layout=True)
    D = librosa.amplitude_to_db(np.abs(librosa.stft(y, n_fft=4096, hop_length=hop)), ref=np.max)
    librosa.display.specshow(D, sr=sr, hop_length=hop, x_axis="time", y_axis="log", ax=ax[0], cmap="magma", vmin=-80)
    ax[0].set_ylabel("Hz")
    librosa.display.specshow(Cdb, sr=sr, hop_length=hop, x_axis="time", y_axis="cqt_note", fmin=librosa.note_to_hz("C1"), ax=ax[1], cmap="magma", vmin=-60)
    librosa.display.specshow(chroma, sr=sr, hop_length=hop, x_axis="time", y_axis="chroma", ax=ax[2], cmap="magma")
    ax[3].plot(tt, librosa.hz_to_midi(f0_b), ".", ms=1.5, label="bass f0")
    ax[3].plot(tt, librosa.hz_to_midi(f0_m), ".", ms=1.5, label="upper f0")
    ax[3].set_ylabel("MIDI")
    ax[3].legend(loc="upper right")
    ax[4].plot(t_rms, 20 * np.log10(rms + 1e-9), lw=0.8)
    ax[4].vlines(bars, -60, 0, color="0.7", lw=0.4)
    ax[4].set_ylabel("RMS dBFS")
    ax[4].set_xlabel("s")
    fig.savefig(out / "overview.png", dpi=110)
    plt.close(fig)

    fig, ax = plt.subplots(figsize=(10, 4), constrained_layout=True)
    ax.semilogx(fq[1:], 10 * np.log10(ltas[1:] + 1e-12))
    ax.set_xlabel("Hz")
    ax.set_ylabel("dB")
    ax.set_xlim(20, sr / 2)
    fig.savefig(out / "ltas.png", dpi=110)
    plt.close(fig)
    np.savez_compressed(out / "tracks.npz", t=tt, f0_bass=f0_b, f0_upper=f0_m, beat_t=beat_t, chroma=chroma, cqt_db=Cdb)
    print(json.dumps({k: res[k] for k in ("duration_s", "tempo_bpm_beat_track", "tempo_bpm_from_median_ibi", "tempo_candidates", "key_candidates", "cqt_top_notes_by_register", "harmonic_energy_frac", "side_to_mid_db", "rms_dbfs", "peak_dbfs")}, indent=1, default=float))


if __name__ == "__main__":
    main()
