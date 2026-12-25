# DevLog-001: Spec and interfaces

Read DevLog-000 hard limits first. All agents: they apply to you.

## Physics model (reference: `scripts/core.py`)
Collimated laser -> plate 0 (fixed) -> gap 0 -> plate 1 -> gap 1 -> plate 2 ... -> far field on a wall (focusing lens or distance).
- Plate: P x P square pixels, pitch 4 um, circular clear aperture of radius P*pitch/2. Relief r in waves of retardation at 532 nm.
  Phase at wavelength wl: 2 pi r (532 nm / wl) (n(wl)-1)/(n(532 nm)-1), n = fused silica (Malitson 1965), in `silica_index`.
- Sampling: n = 2P samples across (dx = 2 um), centred: c_i = (i + 0.5 - n/2) dx. Row index increases with +y in plate coordinates.
- Rotation by theta: pixel column = floor(( cos*x + sin*y)/pitch + P/2), row = floor((-sin*x + cos*y)/pitch + P/2), after subtracting any lateral shift.
- Gap: angular spectrum, each layer of thickness d and index n multiplies exp(i 2 pi d (sqrt((n/wl)^2 - f^2) - n/wl)).
- Aperture applied at every plate.
- Wall coordinates (u right, v up) in units of design-wavelength lambda/D, D = P*pitch: kernel exp(-i 2 pi (x u + y v)/D * 532nm/wl).
  Picture window: win_w x win_h centred at (0, win_cy). Zero order at (0,0), outside the picture. One unit at 2 m distance and D = 4.096 mm is 0.26 mm.
- Intensity normalised by (sum of aperture samples * n^2), so summing over the wall at unit spacing gives the fraction of transmitted light.

## Published reel format: `web/data/<reel>/`
- `plate0.png`, `plate1.png`, ...: P x P, 8-bit grey. relief = level/256 * waves. Image row 0 = row index 0 of the array (most negative y).
- `reel.json`: `{title, credit, optics:{wavelength_um,pitch_um,pixels,gaps,colors_um,waves,win_w,win_h,win_cy}, angles:[[rad per plate] per frame], labels:[...], fps, white, metrics}`.
  `white` = intensity (per unit cell, normalised as above) that should display as full white. `colors_um` empty = single 532 nm laser; else order is red, green, blue.
- Reels: horse (2 plates, 15 frames), clock (3 plates, 720 frames), earth (2 plates, 24 frames, 3 lasers), snow (2 plates, 30 frames).
- `ref_<frame>.png` in `tmp/ref/<reel>/`: Python reference pictures for parity tests (not published).

## Browser engine: `web/js/engine.js` (ES module, WebGL2, no dependencies, no build step)
```
const eng = new Engine({maxGrid})            // own offscreen canvas and GL context; throws a readable Error if unsupported
await eng.load(reelJson, [ImageBitmap|HTMLImageElement|Uint8Array...])
eng.set({angles:[...rad], shift:[[dx,dy] um per plate], extraGap: um (added to every gap), wavelength: um|null, present:[bool per plate],
         etch: 1.0 (relief depth multiplier)})
eng.render({u0,u1,v0,v1, width,height, exposure, gamma})  // paints eng.canvas; region in wall units
eng.readIntensity()                          // Float32Array of last rendered region, normalised as above (per colour)
eng.stats                                     // {ms, grid}
```
Cache whatever does not change between calls (for example the field that reaches the first moving plate).

## App: `web/index.html`, `web/js/app.js`, `web/js/bench.js`, `web/css/style.css`
Opens on the working tool: bench view with the live pattern on the wall. See the UI brief given to the agent.
