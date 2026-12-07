"""Per-bar (2.264 s) pitch content: lowest sounding note above threshold, chroma of upper register, top CQT notes."""
import sys
import numpy as np, librosa
sr = 22050; bar = 16 * 0.14154; t0 = 0.01
y, _ = librosa.load(sys.argv[1], sr=sr, mono=True)
yh = librosa.effects.harmonic(y, margin=2)
hop = 256
C = np.abs(librosa.cqt(yh, sr=sr, hop_length=hop, fmin=librosa.note_to_hz("A0"), n_bins=252, bins_per_octave=36, filter_scale=2))[::3]
t = librosa.times_like(C, sr=sr, hop_length=hop)
NN = ["C","C#","D","D#","E","F","F#","G","G#","A","A#","B"]
nb = int((len(y)/sr - t0) / bar)
for b in range(nb):
    m = (t >= t0 + b*bar + 0.15) & (t < t0 + (b+1)*bar - 0.05)
    e = C[:, m].mean(axis=1); edb = 20*np.log10(e/e.max()+1e-9)
    above = np.where(edb > -14)[0]
    lowest = librosa.midi_to_note(21 + above[0] if len(above) else 0, unicode=False)
    up = e[27:]  # from C3 (midi 48 -> index 27)
    chroma = np.zeros(12)
    for k, v in enumerate(up): chroma[(48 + k) % 12] += v
    chroma /= chroma.max()
    pcs = " ".join(f"{NN[i]}{chroma[i]:.2f}" for i in np.argsort(-chroma)[:5])
    top = [librosa.midi_to_note(21 + k, unicode=False) for k in np.argsort(-e[27:])[:6] + 27]
    print(f"bar {b:2d} t={t0+b*bar:6.2f} lowest={lowest:4s} | upper pcs: {pcs} | top: {' '.join(top)}")
