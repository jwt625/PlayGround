# Music processing eval: spectral analysis and code resynthesis

Analyze a reference loop, transcribe tempo / harmony / bass / arpeggio from the audio, rebuild it from code (numpy + numba synth, no samples), and keep the score and patches in YAML so variants are a config edit.

## Commands
```bash
uv run python scripts/analyze.py SonOfFlynn_loop1x.mp3                 # analysis.json + figures -> outputs/analysis/
uv run python scripts/render.py                                         # base reconstruction -> outputs/render/sonofflynn_recon.mp3
uv run python scripts/compare.py SonOfFlynn_loop1x.mp3 outputs/render/sonofflynn_recon.mp3   # metrics + figures -> outputs/compare/
uv run python scripts/render.py --remix config/remix/drive_drums.yaml   # overlay remix
uv run python scripts/render.py --set transpose=-2 --set tracks.held.mute=true --name test   # ad-hoc overrides
uv run python scripts/render.py --stems                                 # also write per-track stems
uv run python scripts/fit_arp.py                                        # score arp-pattern hypotheses vs the reference intro
```
Every render writes `outputs/render/<name>.mp3` plus `outputs/render/resolved/<name>.yaml` (the exact config used); add `--wav` to keep a 24-bit wav. `--set` paths can index lists (`progression.3.bass=C2`). Overlays replace lists whole, so restate the full `osc` or `progression` list when you override one. `--stems` writes dry pre-master stems, each peak-normalized. Envelopes: `a` = attack time; `d` and `r` = time to -40 dB. Logs go to `outputs/logs/`. Output is loudness-matched to the reference (integrated LUFS) unless `master.target_lufs` is set.

## Layout
- `config/song.yaml` - score (tempo, progression of 2-bar segments: `chord` = arpeggio source, `bass`, `hold` = sustained voices; optional `arp` override) + tracks `arp`, `bass`, `held` (pattern, patch, fx, level, width, eq, `amp_lfo`). Comments mark measured vs fit vs guessed values.
- `config/remix/*.yaml` - overlays, deep-merged over `song.yaml` in order.
- `scripts/synth.py` - oscillators (polyBLEP saw/square, sine, tri, noise), ADSR, TPT state-variable low-pass (2/4 pole, per-sample cutoff), ping-pong delay, chorus, convolution reverb (synthetic IR).
- `scripts/render.py` - pattern generators (`arp`, `hold`, `chord`, `pulse`, `drums`), track fx, master bus, loudness match, mp3 export.
- Analysis: `analyze.py` (tempo grid, key, tuning, pitch tracks), `probe_segments.py`, `probe_chords.py`, `plot_zoom.py`, `note_mod.py` (per-note level + 16th-rate modulation: sustained vs arpeggiated), `bass_harmonics.py` (bass partial profile), `gate_shape.py` (bar/step-folded envelopes).
- Fitting and checks: `compare.py` (A/B metrics), `note_diff.py` (per-segment missing/extra notes), `fit_arp.py` (arp order/gate), `fit_tone.py` (per-note profile error), `score_variants.py` (all metrics for `--set` candidates, appends to `outputs/analysis/score_variants.jsonl`).

## Remix knobs
| Change | Where |
|---|---|
| Key | `transpose` (tempo and grid are locked to the reference; `--unlock-grid` to change) |
| Harmony, bass line, held voices | `progression[*].chord / bass / hold` (`arp:` overrides the arp source per segment) |
| Arp rhythm / order / range | `tracks.arp.pattern.groups`, `order`, `direction`, `span`, `layers`, `step_beats`, `rotate`, `floor`, `floor_by_section` |
| Rhythmic pulse | `tracks.<t>.amp_lfo` (`period_beats`, `depth_db`, `peak_phase`), grid-synced |
| Sidechain pumping | `amp_lfo: {shape: duck, period_beats: 1, depth_db, release}` |
| Filter build-up | `master.sweep: [[bar, hz], ...]` (log-interpolated master low-pass), `master.sweep_q` |
| Drums | `pattern.type: drums`, step lists for `kick` / `snare` / `hat` (values = step gain), `hat_decay` (open hat ~0.11 s) |
| Timbre | `tracks.<t>.patch.osc` (waves, voices, detune), `filter` (cutoff, q, poles, env_oct, env), `amp` ADSR, `vibrato`, `drive` |
| Space | `tracks.<t>.fx` (delay, chorus, reverb_send), `width`, `pan`, `eq`; `master.reverb` |
| New part | add a track with `pattern.type` in arp / hold / chord / pulse / drums |

## Remixes (`config/remix/`)
All remixes keep the reference grid: 105.98 BPM, 4/4, start offset -0.019 s, 36 bars (81.51 s). `lock_grid: true` in song.yaml enforces it.

| File | Idea |
|---|---|
| `glass_nocturne.yaml` | descending music-box arp (sine + tine), soft sub without the pulse, slow string bed, 6 s hall |
| `grid_run.yaml` | club version; intro rises out of a master low-pass over a heartbeat kick; four-on-the-floor, offbeat open hats, claps, offbeat octave bass, sidechained sub and supersaw holds |
| `daybreak.yaml` | reharmonized to G major (borrowed Bb and Cm/Eb kept); 3+3+3+3+4 arp accents; half-time drums; dotted-quarter bell line |
| `drive_drums.yaml`, `up3_brighter.yaml` | earlier examples (not rendered by default) |
