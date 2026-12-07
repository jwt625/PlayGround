"""Exploratory probe: segment boundaries, intro onset rate, per-segment pitch content."""
import sys
import numpy as np, librosa
sr = 22050
y, _ = librosa.load(sys.argv[1], sr=sr, mono=True)
hop = 256
C = np.abs(librosa.cqt(y, sr=sr, hop_length=hop, fmin=librosa.note_to_hz("A0"), n_bins=88))
t = librosa.times_like(C, sr=sr, hop_length=hop)
# bass pitch per frame in A0..B2
low = C[:26]
bp = np.argmax(low, axis=0)
# boundaries: where smoothed bass index changes
from scipy.ndimage import median_filter
bps = median_filter(bp, size=81)
ch = np.where(np.diff(bps) != 0)[0]
print("bass change times:", [round(float(t[i]), 3) for i in ch])
# intro onsets
oenv = librosa.onset.onset_strength(y=y, sr=sr, hop_length=hop)
on = librosa.onset.onset_detect(onset_envelope=oenv, sr=sr, hop_length=hop, units="time")
intro = on[on < 18]
ioi = np.diff(intro)
print("intro onsets n=", len(intro), "median IOI", np.median(ioi), "IOI pct", np.percentile(ioi, [10, 25, 50, 75, 90]))
print("first onsets", np.round(intro[:40], 3))
# intro: dominant pitch at each onset (A2..C7)
for o in intro[:48]:
    i = np.searchsorted(t, o + 0.04)
    seg = C[24:76, i : i + 6].mean(axis=1)
    k = int(np.argmax(seg)) + 24
    print(f"{o:6.3f} {librosa.midi_to_note(21 + k)}", end=" | ")
print()
