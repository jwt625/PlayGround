# DevLog-000: Spectral analysis and code resynthesis of a music loop

Started 2026-12-06.

## Goal
Eval of music processing: analyze `SonOfFlynn_loop1x.mp3` (81.5 s, 48 kHz stereo, 320 kb/s), derive its musical content from the audio itself (tempo, key, chords, bass, ostinato, drums, timbre), then rebuild it purely from code (no samples from the original). He listens to both A/B.

Second requirement: the pipeline must be remixable. Later requests ("brighter lead", "half-time drums", "transpose up a third", "replace pad with strings") should be a config edit + one render command, not a code rewrite.

## Architecture
- `scripts/analyze.py` - original audio -> `outputs/analysis/analysis.json` + figures (spectrogram, chroma, onset/tempo, bass/melody pitch tracks, sectional energy). Only measured facts; no prior knowledge of the track is used.
- `config/song.yaml` - the score: tempo, key, sections, chord progression, per-track patterns and patches (oscillators, filter, envelopes, effects), mix levels. All musical assumptions live here.
- `scripts/synth.py` - small numpy/numba synth engine: polyBLEP saw/square, sine, triangle, noise; ADSR; TPT state-variable low-pass (2/4 pole) with envelope; unison detune; chorus; ping-pong delay; convolution reverb with a synthetic IR. Drum voices live in render.py. No sidechain.
- `scripts/render.py` - `song.yaml` (+ optional remix overlay yaml + `--set key=value` overrides) -> wav + mp3, loudness matched to the original.
- `scripts/compare.py` - original vs render: side-by-side spectrograms, chroma correlation, long-term average spectrum, loudness.
- `config/remix/*.yaml` - overlays deep-merged over `song.yaml` for variants.

## TODO
- [x] Analysis pass and figures
- [x] Write score (song.yaml) from analysis
- [x] Synth engine + renderer
- [x] Render v1, compare, iterate on timbre/levels
- [x] Example remix overlays (2)
- [x] README with commands
- [x] Fresh-context audit (2026-12-06, findings and fixes below)
- [ ] His listening A/B verdict (agent cannot listen; all checks below are numeric)

## Findings from the audio (measured)
| Quantity | Value | Method |
|---|---|---|
| Duration | 81.51 s, 48 kHz stereo | ffprobe |
| Tempo | 105.99 BPM (16th = 0.14152 s); config uses 105.98 from the first fit | grid fit to 127 intro onsets, 2.52 ms mean abs error (analysis.json grid_fit_intro); beat_track said 143.6 and tempogram top was 215 (wrong metrical levels) |
| Form | 36 bars of 4/4 = 18 two-bar chord segments; bars 0-7 intro (arpeggio only, nothing below ~120 Hz), bars 8-35 main (sub bass + pad + top voice + arpeggio) | pYIN bass steps (probe_segments log); RMS -25.7 dBFS (0-17.5 s) vs -18.1 dBFS (18.5-81 s) (analysis.json) |
| Key | G minor (KK r 0.72), D minor close second | Krumhansl-Kessler on CQT chroma |
| Tuning | A440 (offset 0.00-0.02 semitone) | analysis.json tuning_semitones; pYIN bass median deviation 0.0064 semitone |
| Arpeggio | rising 6-note chord-tone run, restarting in 6+6+4 sixteenths (3-3-2), with +1 and +2 octave doubles, short gate | onsets 7.05-7.11/s in all sections (analysis.json); zoomed CQT; analysis-by-synthesis (below) |
| Bass (main, pYIN; analysis.json bass_note_per_beat) | G1 F1 Eb1 C1 Bb0 D1 D1 F#1 Bb1 E1 Eb1 D1 C#1 D1 | pYIN 30-200 Hz |
| Chords (probe_chords log) | intro Gm, Dm/F, Cm/Eb, Cm; main Gm, Dm/F, Cm/Eb, Cm, Gm7/Bb, Dsus4, D, Dmaj7/F#, Bb, Em, Eb, Dsus4, A/C#, Dsus4 | 36-bin/oct CQT pitch-class energy per bar above C3, with bass |
| Drums | none (16th-folded band onset grid flat in low/mid/high) | HPSS + band flux |
| Stereo | side/mid -5.1 dB | |

Pitfall: a 12-bin/oct CQT leaked into neighboring semitones (looked like G/F#, D/C# clusters and put the "lowest note" a semitone low). 36 bins/oct with filter_scale 2, center bins only, fixed it.

## Arpeggio hypothesis fit (scripts/fit_arp.py -> outputs/analysis/fit_arp.json)
Metric: mean cosine of per-16th-step positive CQT flux (C3-B6, center bins), arp-only render vs the reference intro, 128 steps.
- Order and grouping (layers 0 + (+2 at 0.32)): up-6 in 3-3-2 0.384; straight-16 up 0.328; up-4 x4 0.300; up-down 0.286; 8x2 0.277; down 0.274.
- Octave layering is weakly resolved: 0.375-0.392 for all layer mixes that include the base octave; +1 only 0.234.
- Gate matters more: 0+1+2 with gate 0.35 scored 0.431 (best), gate 0.5 0.425, gate 0.8 0.392. Chosen: layers 0 / +1 at 0.5 / +2 at 0.3, gate 0.35.
- Earlier numbers (0.48-0.54) came from a CQT bin slice 33 cents off center; superseded. The ranking of order and grouping was the same.

## Reconstruction vs reference (final, outputs/compare/sonofflynn_recon/metrics.json)
- Integrated loudness matched: -16.18 LUFS both. Peak -4.8 dBFS.
- Chroma correlation per bar: mean 0.972, min 0.867 (bars 16-17, Gm7/Bb).
- Onset-envelope correlation 0.894 (grid phase start_offset_s -0.019 from a 29 ms cross-correlation lag).
- Band level render minus ref, main: sub +2.1, bass -0.2, lowmid -1.6, mid -1.2, high +1.4 dB. Intro: bass +2.5, lowmid +0.9, mid 0.0, high +5.0 dB (render has peaky harmonics at 4-6 kHz; the ref is smoother/noisier there); intro sub -18.6 dB is the reference's low-level rumble ~20 dB under the music.
- Side/mid: ref -5.13 dB, render -4.45 dB. Mel-spectrogram MAE 6.36 dB.
- Known gaps: generic subtractive timbres (the ref pad/strings sound orchestral); top voice is one held note per segment (the ref moves melodically at 57-60, 65-68, 75-78 s); reference intro rumble not modeled; reverb tail does not wrap at the loop point; bass 2nd harmonic beats more than in the ref.

## Audit 2026-12-06 (fresh-context subagent) and fixes
Fixed:
1. Limiter tanh'd the whole signal and did not re-match loudness (-9.70 LUFS for a -9 target). Now: identity below a 0.85 knee, compression above it, loudness re-matched (now -9.00).
2. `--set` could not index lists (`progression.3.bass=C2` crashed). Now numeric path parts index lists. Overlays still replace lists whole (documented).
3. An overlay track without `sections` rendered silence. Now it defaults to all sections. A missing `patch` gives a clear error.
4. Drums had no bounds guard (`tail_s=-0.3` crashed). Guard added.
5. Note cache rendered at vel 1.0, so `filter.vel_amt` was dead. Velocity now goes into the cache key when vel_amt != 0. Each track gets its own RNG (seed + crc32 of the name), so muting or adding a track no longer changes the others.
6. Release buffer ended at -40 dB (1% step). The buffer now runs to -60 dB with a 5 ms end fade. `d` changed from a 1/e time constant to time-to-40-dB, the same unit as `r`; all `d` values in the configs were scaled by 4.6 so the sound is unchanged.
7. fit_arp sliced CQT bins 33 cents off center and grouped steps by 14 instead of 16. Fixed, rerun, numbers above.
8. `--set tempo_bpm=1e2` was parsed as a string. Numeric fallback added.
Also: the 105.98 BPM grid fit, tuning, onset rates and section RMS now go into analysis.json; probe outputs are logged to outputs/logs/*_<timestamp>.log; compare.py reads tempo and intro length from `<render>.resolved.yaml`; the DevLog no longer lists DSP that does not exist.
Not changed (caveats): `--stems` writes dry pre-master stems, each peak-normalized (they do not sum to the mix); the chorus is only valid for depth_ms < 12; the sample-peak limiter is not true-peak.

## Progress
- 2026-12-06: uv env (py 3.12, librosa 0.11, numpy, scipy, soundfile, matplotlib, pyyaml, pyloudnorm; numba via librosa). Plan written.
- 2026-12-06: analysis, score, synth, renderer, compare, arp fit, 2 remix overlays (drive_drums, up3_faster_brighter; key check of the latter: A# minor as expected). Render time about 4 s for 81.5 s.
- 2026-12-06: audit fixes applied; arp refit (gate 0.35, +1/+2 layers); bass 4-pole 220 Hz, level 0.5; base and both remixes re-rendered; all four audit crash or mis-target cases re-tested OK.
