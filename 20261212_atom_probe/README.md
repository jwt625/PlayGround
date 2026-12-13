# Atom probe tomography

[Watch the remix](atom-probe-remix.mp4), [preview the finale](finale.mp4) or [open the offline player](atom-probe-remix.html) in Chrome. The 100-second film runs at 1920 × 1080 and 30 fps. The WebGL 2 player uses the embedded audio as its clock. The earlier 86-second silent cut remains in atom-probe.mp4 and atom-probe.html. The original 720p cut remains in draft.mp4 and review.html.

**Playback note**  At 1:25.2 the music gets louder and the lighting changes rapidly. The first 85.2 seconds follow the technical presentation. For the final 14.8 seconds, the shader bends and twists the two point clouds in time with the music. The camera starts close on the reconstructions. At 1:32.6 it pulls back and shifts focus to the full group. The three instrument assemblies are scaled to 3.25 times their first ensemble size, with articulated bellows, a pivoting manipulator and a moving detector display. These movements and the dance lighting are artistic effects.

## Soundtrack

- 0:00–1:25.2 — [“Clear Air” by Kevin MacLeod](https://incompetech.com/music/royalty-free/index.html?isrc=USUAN1100626) (incompetech.com), ISRC USUAN1100626. [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/). The excerpt is trimmed, faded and level-adjusted. Retain this credit when sharing.
- 1:25.2–1:40 — 李晓杰 & DJ小鱼儿, 《朋友的酒 (ＤJ小鱼儿版)》. The user supplied the recording on Desktop. The excerpt starts 29.538 s into the recording, at the higher melody after the percussion intro. The 32-beat sequence starts on frame 2556 (zero-based). The camera starts pulling back just before beat 17 and lands in full focus on the downbeat at 1:32.6. Music and animation share a 130 BPM clock with no speed change. The loudness of the AAC sections measures about −20.6 and −11.9 LUFS, respectively.

## Shot guide

| Time | View | Tutorial slide |
|---|---|---|
| 00–09 s | Precursor supply, electron-beam seed, ion-beam cap | 4 |
| 09–24 s | Trench, undercut, lift-out, platinum weld and sectioning | 4 |
| 24–36 s | Annular milling, low-voltage cleanup and the 40 nm apex | 5 |
| 36–42 s | Co ion leaving a model surface and passing through the local electrode | 3 |
| 42–54 s | Co, O and Ge flights at a common playback rate | 3, 6 |
| 54–67 s | Position, peak counts and the growing 3D volume | 3, 6, 7 |
| 67–75 s | Full volume and 20 nm slice through two fins | 7, 17, 18 |
| 75–85.2 s | Layered material and comparison | 3 |
| 85.2–92.6 s | Both reconstructions dance with the hardware out of focus | — |
| 92.6–100 s | A fast pullback reveals the FIB-SEM, the mounted needle, the electrode and the detector | — |

The source is Katherine P. Rice’s ISTFA 2026 tutorial in ~/Downloads/istfa2026tp00v1.pdf. PDF pages are two higher than the slide numbers. All geometry and event streams were generated for this film. The illustrative Si/SiGe chemistry of the second specimen is an assumption. The green and blue key is local to this example.

## Physical assumptions

The protective strip follows a two-stage recipe, with a 20 nm seed and 100 nm overlayer chosen for this visualization. Slide 4 leaves the deposition method open. [An APT capping study](https://academic.oup.com/mam/article/31/4/ozaf023/8211637) describes using a gas injection system with both electron and ion beams. A 100 µm nozzle bore, 7.6 µm wedge and 2 µm post span separate camera views. Scale bars measure the plane through the camera focus. Beam colors, gas tracers, flight lines, atom markers and light halos serve as visual guides. The close-up surface uses a curved close-packed patch and a representative 0.25 nm atom spacing.

The electrode has a 40 µm aperture at a 40 µm distance. The detector has an 80 mm active diameter and a 100 mm axial gap. [Reddy et al.](https://doi.org/10.1111/ggr.12313) describe these different length scales. The camera cuts between spatial and temporal scales. The three views of an ion each have a separate time origin.

| View | Estimated time factor | Calculation |
|---|---:|---|
| First 2.07 nm of Co²⁺ motion | 10¹³× slower | 1.59 s on screen for 159 fs. Constant initial field of 50 V/nm, using 10 kV / (5 × 40 nm) and displacement qEt²/(2m). |
| Electrode | 6 × 10⁹× slower | 2.25 s spans 375 ps using the ideal drift velocity. |
| Complete ion flights | 6 × 10⁶× slower | Every screen second advances the clock by 166.67 ns until impact. The result stays visible for the rest of each four-second shot. |

The [APT methods review](https://pmc.ncbi.nlm.nih.gov/articles/PMC10502706/) discusses the field factor and limitations of projection. The model uses straight paths with no trigger delay, a constant 10 kV potential and L = √(gap² + X² + Y²). Flight time is L√(m/2qV). At the chosen positions, ⁵⁹Co²⁺ takes 407.5 ns (2.445 s on screen), ¹⁶O⁺ takes 309.9 ns (1.859 s) and ⁷⁴Ge²⁺ takes 460.7 ns (2.764 s).

Each reconstruction uses 208,934 synthetic detections with one nominal mass peak per species. Detector hits and arrival times feed the projected coordinates and mass assignments. The model uses a prescribed field of view and curved shells with counts proportional to sampled area. The highlighted hit samples a new event 30 times per second during acquisition while all events contribute to the spectrum and volume. The acquisition rate is chosen for presentation. Measured concentration, detector losses, overlapping peaks and trajectory aberrations cannot be inferred from these images. See [Vurpillot et al.](https://pubmed.ncbi.nlm.nih.gov/23607993/) for reconstruction methods.

## Concert animation

The finale is in stage.js and ensemble.js. A separate render of the hardware supplies the reflected image on the floor and allows a focus shift independent of the two point clouds. The moving assemblies include the microscope columns, a gas capillary, a manipulator holding a capped wedge, a sharpened specimen, a local electrode and a position-sensitive detector. The shared timeline in rhythm.js drives the dance, lights, camera and particle bursts. Each half-beat gets its own nearest frame at 30 fps. The dancers land on the attack, compress and rebound between beats. The last two bass hits fall half a beat later than the main pulse, at 1:39.28 and 1:39.74. The lights keep the percussion pulse underneath them. Run npm run verify to check the timing and framing in addition to the offline player and data stream. The previous two-sample finale is archived locally in archive/duet. The smaller equipment and original 150 BPM score are preserved in archive/ensemble150. The FIB-SEM uses a cutaway to show the wafer, a vertical electron column and an angled ion column. The injector nozzle and manipulator swing on independent pivots. The 3D scene and music are embedded in the offline player.

## Rebuild and verify

Use Node.js, Chrome and Python 3. The renderer uses one browser and streams JPEG frames to a four-thread H.264 encoder.

```sh
npm ci
python3 -m venv .venv
.venv/bin/python -m pip install imageio-ffmpeg pillow numpy scipy
# Leave the supplied song on Desktop. Fetch the guitar recording if missing.
test -s music/clear-air.mp3 || curl -fLsS --retry 2 https://incompetech.com/music/royalty-free/mp3-royaltyfree/Clear%20Air.mp3 -o music/clear-air.mp3
test -s "$HOME/Desktop/朋友的酒 (ＤJ小鱼儿版).mp3"
npm run bundle
node verify.mjs
npm run render
```

Use `npm start` for the editable player at http://127.0.0.1:8056. Run `sh check.sh 2 9 26 39 45 60 72 79 84 85.2 92.6 94.1 97.2` for a contact sheet in /tmp/apts.png. The offline HTML and MP4 are generated locally and excluded from Git.

The v2b style follows the November 3 Luxretius two-page deck. The fonts directory contains Playfair Display, Source Serif 4 and their Open Font Licenses. The standalone HTML embeds the fonts and Three.js.
