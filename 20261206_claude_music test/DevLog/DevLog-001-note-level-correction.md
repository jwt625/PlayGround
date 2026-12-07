# DevLog-001: Note-level correction after "some of the tones are off"

2026-12-06. Feedback on the DevLog-000 render: not best effort, some tones off. Chord-level metrics (chroma 0.97) had hidden wrong individual notes, a wrong bass timbre and a missing rhythmic pulse.

## TODO
- [x] Note-level diff per segment (note_diff.py)
- [x] Separate sustained vs arpeggiated notes (note_mod.py, 16th-rate modulation index)
- [x] Bass partial profile (bass_harmonics.py)
- [x] Rewrite progression from measurements; replace triad pad with measured held voices
- [x] Bass pulse (16th LFO) measured and modeled
- [x] Multi-metric scoring of variants (score_variants.py)
- [ ] His listening verdict

## Tried and dropped
- basic-pitch (Spotify) transcription: the project env cannot resolve its TensorFlow pin on py3.12. Running it from an isolated uvx env was denied by the permission classifier, so it was not used.
- Harmonic-template NNLS transcription with a learned partial profile: the profile collapsed to near-zero harmonics (activations absorbed the partials). Script removed.

## Findings (measured)
1. Bass timbre: partials re h1 (median over 14 segments): h2 -4.8, h3 -14.0, h4 -8.2, h5 -21.1, h6 -13.2, h7 -25.1, h8 -12.4, h10 -13.0, h12 -15.4, h16 -14.9 dB. Even partials strong, odd weak = sine fundamental + bright saw an octave up. The old patch (low-passed saw) was near-sinusoidal.
2. Most "pad" energy in the main section was bass partials (e.g. over G1: D3, G3, D4, G4 = h3, h4, h6, h8). With those excluded, the reference has no sustained triad pad, only held single notes per segment.
3. Chords corrected (old -> new): Dmaj7/F# -> D/F# (C# was the bass h3); Em -> C7/E (G, Bb, C non-partial; arp has C/E/G/Bb); Eb -> Cm/Eb (C present, Bb was a partial); Dsus4 (bars 30-31) -> Gm/D (Bb5 pulsing, held G4); Gm7/Bb -> Gm/Bb (F was a partial).
4. Main-section arpeggio sits higher (pulsing notes reach D6); now runs start at the lowest chord tone >= F#3.
5. 16th-rate bass pulse: 7.07 Hz sideband comb around every bass partial; envelope rate 7.066 Hz (= 16th rate), phase locked at 0.75 of the step (stable 0.18-0.39 complex phase per segment), raw peak/trough 9-13 dB. These sidebands were the "semitone below" energy in the note diff.
6. A G1 in bar 7 suggested by the 12/36-bin CQT was an artifact (long low-frequency window smearing bar 8): G1 band in bar 7 is -42 dB re bar 8. Not added.

## Fits
- Intro arp: profile error led to layers 0 / +1 at 1.3 / +2 at 0.25, triangle-dominant oscillator, level 0.87 (fit_tone.py, outputs/logs/fit_tone_*.log).
- Bass partial matching (bass-only renders): sine + saw(+1 oct) 1.0 + saw(+2) 0.45 + saw(+3) 0.35, drive 0.6, LP 1 kHz. Final median partials: h2 -3.7, h4 -7.4, h6 -12.6, h8 -9.2, h10 -17.4, h12 -16.0 dB.
- LFO phase check by envelope correlation (65-130 Hz, detrended) vs reference: peak_phase 0.75 +0.39, 0.5 +0.11, 0.0 -0.07, 0.25 -0.34. Depth 9 dB.
- Pitfall: the bass's unfiltered +2/+3 octave saws pulsed in the 4-11 kHz band and dragged onset correlation to 0.19-0.34; a 1 kHz low-pass on the bass fixed it (0.80).

## Result vs reference (final render; DevLog-000 value in brackets)
| Metric | Now | Before |
|---|---|---|
| Per-note level profile error (C3+, per segment) | 4.25 dB | 6.15 dB |
| Chroma corr per bar, mean / min | 0.969 / 0.906 | 0.972 / 0.867 |
| Onset-envelope corr | 0.807 | 0.894 |
| Bass-band 16th pulse envelope corr | +0.40 | none modeled |
| Mel MAE | 6.96 dB | 6.36 dB |
| Side/mid (ref -5.13) | -4.5 dB | -4.45 dB |
| Main bands sub/bass/lowmid/mid/high | -0.1/-1.2/-0.1/-1.0/-2.6 dB | +2.1/-0.2/-1.6/-1.2/+1.4 dB |
| Intro bands | -8.6/+4.9/+3.5/-1.9/-1.4 dB | -18.6/+2.5/+0.9/0.0/+5.0 dB |

Not better on every proxy: onset corr and mel MAE are slightly worse, and the intro 60-1000 Hz is 3.5-5 dB hot. The per-note profile, chord accuracy (min bar), bass timbre and pulse are better. The ear decides.

## Remaining known gaps
- Held voices are generic saw ensembles; reference timbre there not modeled beyond level.
- No melodic motion within segments (the reference has some at 57-60, 65-68, 75-78 s).
- Reverb tail does not wrap at the loop point.
