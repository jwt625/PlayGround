# DevLog-002: Creative remixes

2026-12-06. Request: about 3 remixed versions, be creative.

## Plan / TODO
- [x] Engine features: master low-pass sweep automation, `amp_lfo.shape: duck` (sidechain), drum step gains, `hat_decay`
- [x] glass_nocturne, grid_run, daybreak overlays
- [x] Verify: key, tempo, sweep, ducking, spectrograms
- [x] Lock all remixes to the reference grid (his request 2026-12-06)
- [ ] His listening verdict

## Notes
- Bug found while checking spectrograms: the pulse-width square oscillator carried a DC offset (2*pw-1), producing low thumps on short notes (Daybreak intro). Removed in synth.py. Base reconstruction does not use a square wave, so it is unaffected. Daybreak intro <100 Hz energy re 100-1000 Hz after the fix: -36 dB.
- Checks (numbers only; agent cannot listen): Daybreak key estimate G major (r 0.785); Glass Nocturne and Grid Run G minor. (Tempo numbers from the first renders at 76/122/112 BPM are superseded; see the grid lock below.) Grid Run >2 kHz level over intro bars 0..6: -37, -32, -25, -20, -13, -6, +1 dB re bar 9. Grid Run 30-70 Hz over one beat: -7 dB dip at the beat start, recovering.
- All renders loudness-matched to the reference (-16.18 LUFS), peaks about -6 dBFS.

## Grid lock (2026-12-06)
He asked that every remix keep the reference pace and beat interval exactly. Changes:
- Removed `tempo_bpm` from all overlays (glass_nocturne 76, grid_run 122, daybreak 112, up3 120); `up3_faster_brighter.yaml` renamed to `up3_brighter.yaml`.
- `song.yaml` `lock_grid: true`; render.py refuses any overlay or `--set` that changes (tempo_bpm, beats_per_bar, start_offset_s, tail_s, total bars); `--unlock-grid` overrides. Tested: `--set tempo_bpm=120` is refused.
- Re-rendered the three remixes. Checks (librosa onsets, hop 64 at 22.05 kHz):

| File | Duration s | Free-fit 16th step ms (BPM) | Onset-envelope xcorr lag vs ref ms |
|---|---|---|---|
| reference | 81.51 | 141.52 (106.00) | 0 |
| recon | 81.51 | 141.55 (105.97) | -2.9 |
| glass_nocturne | 81.51 | 141.54 (105.98) | -2.9 |
| grid_run | 81.51 | 141.53 (105.98) | +2.9 |
| daybreak | 81.51 | 141.54 (105.98) | 0.0 |

The lag resolution is one hop (2.9 ms). Grid phase coherence is 0.97-0.99 for all of them. The mean onset offset vs the nominal grid is +12 ms for the reference and +15 to +19 ms for the renders. That gap comes from detector latency on different attack shapes, not from a grid shift: the envelope cross-correlation shows no shift.
