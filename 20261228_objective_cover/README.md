# Snap covers and ring light holder for a Mitutoyo M Plan Apo 10x

3D-printable PLA parts that hook on the objective's grip ring while it stays mounted. Three design rounds:

1. **Lens covers**: two versions, for an objective without a ring light.
2. **Ring light holder**: carries an AmScope-style 144-LED ring light on the objective.
3. **Drop-in cover**: a lens cover that latches into the ring light holder, so the light stays on when the lens is covered.

| Part | What it does | Fits | Solid weight | Status |
|---|---|---|---|---|
| Side-click cover | Clicks on from the side, slides up 6.5 mm | both noses | 9.7 g | Printed 2026-12-28, works |
| Slide-on cover | Goes straight on along the axis | both noses | 10.4 g | Printed 2026-12-28, works |
| Ring light holder | Snaps over both edges of the grip ring | chamfered nose | 42 g | Printed 2026-12-28, fit not recorded |
| Ring light holder with slots | Same, plus three slots for the drop-in cover | chamfered nose | 41 g | First print 2026-12-30, fit not checked |
| Drop-in cover | Slides in under the nose, clicks up into the slots | the holder with slots | 8.0 g | Printed 2026-12-30, holds too weakly |
| Drop-in cover, stiffer | Same, with 2x or 4x the latch force | the holder with slots | 9.2 g, 10.6 g | Printed 2026-12-30: 2x works well, use this one; 4x result not recorded |

Chamfered nose is the current 378-803-3; the older 378-803-2 has a rubber ring.

Pages, one file each, open from disk: `outputs/objective-cover.html`, `outputs/ringlight-adapter.html`, `outputs/drop-in-cover.html` (ring light and drop-in cover, start to finish).
Forces below are from coarse solves with an assumed friction of 0.3 (range 0.2 to 0.45); good for order of magnitude.

## 1. Lens covers

| | Side-click | Slide-on |
|---|---|---|
| Free space needed below the nose | 10 mm | 44 mm (working distance is 34 mm) |
| Push on / pull off | about 6 N / 10 N | about 4 to 8 N / 6 N |
| Peak strain (PLA breaks at 7.5 to 12 %) | about 0.7 % | about 0.2 % |

CAD: `cad/cover_side_click.*`, `cad/cover_slide_on.*`, print plate `cad/objective_covers_plate.3mf`. Notes: `DevLog/DevLog-000-objective-cover.md`.

## 2. Ring light holder

- Six spring fingers hold the grip ring from behind; a cone rests on its front edge. The nose stays free.
- A rigid outer sleeve carries the light by its three set screws, which drop into countersunk holes and never press on the fingers.
- Push on about 23 N, pull off about 33 N. Light and holder together weigh about 2.9 N.
- The light's bore (60 mm) and height (28 mm) are approximate; adjust `ringlight` and `adapter` in `config/params.yaml` after measuring.

CAD: `cad/ringlight_adapter.*`, print plate `cad/ringlight_adapter_plate.3mf`. Notes: `DevLog/DevLog-001-ringlight-adapter.md`.

## 3. Drop-in cover

A mix of the two covers from round 1: sideways entry from the side-click version, spring legs from the slide-on version.

- **On**: slide it in under the nose until the barrel meets the cradle, then push up 7.5 mm. Three legs click into slots in the holder's front face.
- **Off**: squeeze the three ribbed legs, about 4.5 N each, and lower it. Pulled without squeezing it lets go at about 8 N (7 to 12), well below the holder's 33 N.
- Needs 11 mm below the nose, so the stage can stay at the 34 mm working distance.
- Hangs on the holder only: 0.5 mm from the barrel, 2 mm from the nose. Strain in the legs about 0.2 %.
- Tapered leg tips enter the slots even with the cover 0.5 mm off center against the cradle, or turned by 2 degrees.
- Goes in from any of three directions; the slots sit midway between the set screws.
- The entry side stays open for 6.5 mm above the cup's front edge, beside the barrel. It keeps things off the lens but is not a dust seal.
- Needs the holder with slots; the first holder has none.

**Stiffer versions.** The first print held almost nothing. Two replacements fit the same slots: thicker legs and floor, a 3 mm rounded corner where the legs meet the floor, and legs printed leaning slightly outward so they stay bent once latched. Dots under the floor tell them apart.

| | First | 2x | 4x |
|---|---|---|---|
| Legs / floor | 1.6 / 1.6 mm | 1.7 / 2.0 mm | 2.2 / 2.4 mm |
| Outward lean at the latch | 0 | 0.12 mm | 0.15 mm |
| Latch load, solved | 4.5 N | 9.1 N | 17.7 N |
| Pull off without squeezing, solved | about 8 N | about 17 N | about 33 N |
| Squeeze to release, per leg | 4.5 N | 10 N | 18.5 N |
| Space needed below the nose | 11 mm | 11.5 mm | 12 mm |
| Dots under the floor | none | 2 | 4 |

CAD: `cad/cover_drop_in_x2.*`, `cad/cover_drop_in_x4.*`, print plate `cad/stiffer_covers_plate.3mf` (100 % infill). The animation page shows both side by side in the push and section steps.

CAD: `cad/ringlight_adapter_slots.*`, `cad/cover_drop_in.*`, print plate `cad/drop_in_cover_plate.3mf`. Notes: `DevLog/DevLog-002-drop-in-cover.md`.

## Rebuild

Dimensions with their basis (drawing, measured, estimate): `config/params.yaml`. Sources: `references/`.

```
uv sync
(cd web && pnpm install)
```

Lens covers:

```
uv run python scripts/cad.py                           # solids
uv run python scripts/fem.py side --h 1.5 --hl 0.9     # also: axial, and both with --ver old
uv run python scripts/export_web.py                    # page data and clearance check
(cd web && node build.mjs)
uv run python scripts/check_page.py                    # interaction check
```

Ring light holder:

```
uv run python scripts/adapter.py
uv run python scripts/fem.py adapter --h 1.0 --hl 0.5
uv run python scripts/export_web.py ring
(cd web && node build.mjs ring)
```

Drop-in cover (uses the holder's solve from above):

```
uv run python scripts/dropin.py                        # solids and path check
uv run python scripts/fem.py cap --h 1.4 --hl 0.7      # legs: push, hold, squeeze
uv run python scripts/fem.py adapter_slots --h 1.5 --hl 0.6   # finger next to a slot
uv run python scripts/dropin.py x2                     # stiffer cover, also x4
uv run python scripts/fem.py cap --h 1.4 --hl 0.7 --variant x2
uv run python scripts/export_web.py dropin
(cd web && node build.mjs dropin)
uv run python scripts/check_page.py drop-in-cover
```

`scripts/iterate.py` runs one lens cover variant on a coarse mesh; results so far are in `outputs/generations.jsonl`.
