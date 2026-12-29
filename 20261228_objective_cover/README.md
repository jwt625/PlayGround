# Snap covers for a Mitutoyo M Plan Apo 10x

Two 3D-printable PLA lens covers that go over the front of the objective while it stays mounted, held by flexures that hook behind the 0.9 mm edge of the grip ring. Both fit the current chamfered nose (378-803-3) and the older rubber-ring nose (378-803-2).

| | Side-click | Slide-on |
|---|---|---|
| How it goes on | Clicks on from the side, slides up 6.5 mm | Straight along the axis |
| Free space needed below the nose | 10 mm | 44 mm (working distance is 34 mm) |
| Push on / pull off (coarse solve, friction 0.3) | about 6 N / 10 N | about 4 to 8 N / 6 N |
| Peak strain (PLA breaks at 7.5 to 12 %) | about 0.7 % | about 0.2 % |
| Solid weight | 9.7 g | 10.4 g |

- Page: `outputs/objective-cover.html`, one file, opens from disk. Links to the STL files in `cad/`.
- CAD: `cad/*.step`, `cad/*.stl` for both covers and both objective versions; `cad/objective_covers_plate.3mf` is the two-part plate.
- Dimensions with their basis (drawing, measured, estimate): `config/params.yaml`. Sources: `references/`.

## Rebuild

```
uv sync
uv run python scripts/cad.py                      # solids
uv run python scripts/fem.py side --h 1.5 --hl 0.9     # also: axial, and both with --ver old
uv run python scripts/export_web.py               # page data and clearance check
cd web && pnpm install && node build.mjs          # outputs/objective-cover.html
uv run python scripts/check_page.py               # interaction check
```

`scripts/iterate.py` runs one design variant on a coarse mesh; results so far are in `outputs/generations.jsonl`.

## Ring light adapter

Snaps on the same grip ring and carries an AmScope-style 144-LED ring light by its three set screws. Page: `outputs/ringlight-adapter.html`. CAD: `cad/ringlight_adapter.*`. First print 2026-12-28, fit not checked; notes in `DevLog/DevLog-001-ringlight-adapter.md`.

```
uv run python scripts/adapter.py
cd scripts && uv run python fem.py adapter --h 1.0 --hl 0.5 && uv run python export_web.py ring
cd ../web && node build.mjs ring
```
