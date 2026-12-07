"""Zoomed CQT piano-roll view with 16th grid. Usage: plot_zoom.py audio t_start t_end out.png [lo_note hi_note]"""
import sys
import numpy as np, librosa, matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
a, t1, t2, out = sys.argv[1], float(sys.argv[2]), float(sys.argv[3]), sys.argv[4]
lo = sys.argv[5] if len(sys.argv) > 5 else "C2"; hi = sys.argv[6] if len(sys.argv) > 6 else "C7"
dt = 0.14154
sr = 22050
y, _ = librosa.load(a, sr=sr, mono=True, offset=t1, duration=t2 - t1)
m0, m1 = librosa.note_to_midi(lo), librosa.note_to_midi(hi)
C = np.abs(librosa.cqt(y, sr=sr, hop_length=128, fmin=librosa.midi_to_hz(m0), n_bins=m1 - m0, bins_per_octave=12))
D = librosa.amplitude_to_db(C, ref=np.max)
fig, ax = plt.subplots(figsize=(22, 11), constrained_layout=True)
ax.imshow(D, origin="lower", aspect="auto", cmap="magma", vmin=-50, extent=[t1, t2, m0 - 0.5, m1 - 0.5])
for k in range(int(np.ceil(t1 / dt)), int(t2 / dt) + 1):
    ax.axvline(k * dt, color="c" if k % 4 == 0 else "0.4", lw=0.8 if k % 4 == 0 else 0.3)
ax.set_yticks(range(m0, m1)); ax.set_yticklabels([librosa.midi_to_note(m, unicode=False) for m in range(m0, m1)], fontsize=6)
ax.grid(axis="y", color="0.3", lw=0.2)
fig.savefig(out, dpi=90)
