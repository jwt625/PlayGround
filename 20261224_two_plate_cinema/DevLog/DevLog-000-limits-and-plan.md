# DevLog-000: Limits and plan

| | |
|---|---|
| Started | 2026-12-24 20:44 PST |
| Status | in progress |
| Authors | Claude (Opus 5.6), open-ended brief |

## Hard limits (re-read at every phase change)
1. Stop at 2026-12-25 00:00 PST. Feature freeze 23:15, then audit, docs, handoff.
2. Write only inside this folder. Other repos and folders are read-only inspiration.
3. This will be published: no personal details, no absolute local paths, no secrets.
4. At most 10 subagents in parallel.
5. Shared machine: one heavy compute job at a time, bounded memory, under 1.5 GB total disk, uncommon ports, never kill processes not started here, no windows opened on the desktop.
6. No emoji. No invented numbers, names or citations: every number comes from a script output, every citation is checked at its source.
7. Verify by looking at and measuring results before saying done.
8. uv only for Python. Static page without build step. Dark, sharp corners, no colored edge bars, short visible text, details behind "i" icons, no internal codes in the UI.
9. Local commits limited to this folder; no push.

## Idea
Two passive phase plates in a laser beam. Turning one against the other steps the far-field pattern through the frames of a film. Neither plate alone contains any frame.

## Questions to answer with data
- How many frames fit in two plates of a given pixel count before the picture breaks down?
- Is the film really absent from each plate alone?
- How precisely must the plates be aligned, rotated, spaced and etched?
- Does the design survive an independent simulation on a finer grid (not the grid it was optimized on)?

## Plan
- [x] Prior art, checked at source
- [x] Forward model (hard-edged pixels, gap propagation, oversampled far field) and optimizer
- [x] Reels: Muybridge horse, clock minutes, growing snow crystal
- [x] Independent verification on a finer grid, separate code
- [x] Capacity study, tolerance study
- [x] Browser player: live diffraction in WebGL2, drag to rotate
- [x] Browser designer: type words, watch the plates being computed
- [x] Fresh-context audit, fixes, README

## Scope change, about 20:50
- Generalize to N coaxial plates. Second centrepiece: a clock with three plates (fixed, hour arbor, minute arbor) that projects HH:MM for all 720 minutes.
- Add: 3D bench view with the real computed pattern on the wall, in-browser designer, mask export for fabrication, short film.
- Hard limits unchanged. Optimizer memory stays bounded (small batches).

## Findings so far
- Starting from a vortex-free quadratic wall phase for the first 40 percent of iterations removes most speckle (512 px plates: 16.8 to 21.0 dB; 1024 px: 18.0 to 23.4 dB, 15 frames, twice-oversampled wall).
- Trading light for fidelity is steep: 1024 px plates give 23.4 dB with 8.4 percent of the light in the picture, 32.7 dB with 2.9 percent.
