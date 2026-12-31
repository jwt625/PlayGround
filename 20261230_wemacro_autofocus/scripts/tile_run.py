"""Take a focus stack at every tile of an area and write positions for stitching in Fiji.

Per tile: move the stage, settle, step the rail through the focus range, take a picture at
each step. Pictures stay on the camera's card; progress.jsonl lists the file names per tile.
Needs camera_link.py running with live view off, and the stage homed. Not yet run on real hardware.

Run: uv run --no-project --with bleak --with numpy --with pillow --with pyyaml --with ticlib --with pyusb \
     python scripts/tile_run.py --area 5 5 --start 10 10 --dry-run
"""

import argparse
import asyncio
import contextlib
import datetime
import json
import math
import os
import pathlib
import urllib.error
import urllib.parse
import urllib.request

import numpy as np

import pictures
import stage as xy
from autofocus import TAKE_UP, TRAVEL_LIMIT
from rail import PULSES_PER_UM, STOP, Rail, message

ROOT = pathlib.Path(__file__).resolve().parent.parent
MAX_FRAMES = 2000  # refuse larger plans
SPARE_SHOTS = 10


class CameraError(RuntimeError):
    pass


class Camera:
    """Shutter requests to camera_link.py."""

    folder, kind = None, "jpeg"  # folder set: every picture is also copied there (pictures.py)

    def __init__(self, url):
        self.url = url

    def _json(self, path, method="GET"):
        try:
            with urllib.request.urlopen(urllib.request.Request(self.url + path, method=method), timeout=90) as r:
                return json.load(r)
        except urllib.error.HTTPError as e:
            if e.code == 409:  # refused or failed, with a reason
                return json.load(e)
            raise CameraError(f"camera program answered {e.code} to {path}") from e
        except OSError as e:
            raise CameraError(f"camera program not reachable: {e}") from e

    def check(self):
        phase, verdict = self._json("/status")["phase"], self._json("/shutter").get("verdict", "no settings yet")
        if phase != "connected, live view off" or not verdict.startswith("ready"):
            raise CameraError(f"camera not ready: {phase}; {verdict}")

    def allow(self, count):
        self._json(f"/shots?allow={count}", "POST")

    def shoot(self):
        return self._json("/shoot", "POST")

    def read(self, handle, size, name, check=False):
        """A picture as bytes; check: ask first whether the handle still belongs to this name and size."""
        query = urllib.parse.urlencode({"handle": handle, "size": size, "name": name, "check": int(check)})
        try:
            with urllib.request.urlopen(f"{self.url}/file?{query}", timeout=180) as r:
                return r.read()
        except urllib.error.HTTPError as e:
            reason = json.load(e)["message"] if e.code == 409 else f"camera program answered {e.code}"
            raise CameraError(reason) from e


def fit_plane(points):
    """Least-squares plane z = a + b x + c y; points are (x mm, y mm, z um)."""
    p = np.array(points, float)
    m = np.column_stack([np.ones(len(p)), p[:, :2]])
    if len(p) < 3 or np.linalg.matrix_rank(m - [0, *p[:, :2].mean(0)], tol=1e-3) < 3:
        raise ValueError("focus plane needs at least 3 points that are not on one line")
    plane = np.linalg.lstsq(m, p[:, 2], rcond=None)[0]
    return plane, float(np.abs(m @ plane - p[:, 2]).max())


def make_plan(area, start, overlap, below, above, step, points, optics, timing, cfg):
    """Everything the run needs, as plain data. Lengths in mm, focus in um from the rail's start."""
    if not (0 <= overlap < 0.9 and step > 0 and below >= 0 and above >= 0):
        raise ValueError("overlap must be 0 to 0.9, step above 0, below and above not negative")
    mm_per_px = optics["pixel_um"] / optics["magnification"] / 1000
    field = [n * mm_per_px for n in optics["image_px"]]
    pitch = [f * (1 - overlap) for f in field]
    cols, rows = (1 + max(0, math.ceil((a - f) / p - 1e-9)) for a, f, p in zip(area, field, pitch))
    to_stage = np.array(optics["stage_from_image"], float)
    plane, worst = fit_plane(points) if points else (np.zeros(3), 0.0)
    offsets = [round(-below + i * step, 3) for i in range(int((below + above) / step + 1e-9) + 1)]
    tiles = []
    for row in range(rows):
        for col in range(cols) if row % 2 == 0 else reversed(range(cols)):
            x, y = np.array(start) + to_stage @ [col * pitch[0], row * pitch[1]]
            focus = float(plane @ [1, x, y])
            tiles.append({"tile": f"tile_r{row:02d}_c{col:02d}", "stage_mm": [float(x), float(y)], "focus_um": focus})
    low, high = cfg["soft_min_mm"], cfg["soft_max_mm"]
    if any(not low <= v <= high for t in tiles for v in t["stage_mm"]):
        raise ValueError(f"area leaves the stage limits {low} to {high} mm; change --start or --area")
    if any(abs(t["focus_um"] + d) > TRAVEL_LIMIT for t in tiles for d in (offsets[0] - TAKE_UP, offsets[-1])):
        raise ValueError(f"focus range leaves the rail limit of {TRAVEL_LIMIT} um")
    frames = len(tiles) * len(offsets)
    if frames > MAX_FRAMES:
        raise ValueError(f"{frames} pictures is over the limit of {MAX_FRAMES}")
    hop = max(pitch) + cfg["take_up_mm"]
    per_tile = hop / cfg["speed_mm_s"] + cfg["settle_s"] + 2 * (TAKE_UP + below + above) / timing["rail_um_s"]
    per_frame = timing["shot_s"] + timing["exposure_s"] + timing["rail_step_s"] + timing["rail_settle_s"]
    return {
        "field_mm": field, "mm_per_px": mm_per_px, "cols": cols, "rows": rows, "overlap": overlap,
        "start_mm": list(start), "stage_from_image": to_stage.tolist(), "focus_worst_um": worst,
        "offsets_um": offsets, "rail_settle_s": timing["rail_settle_s"], "frames": frames,
        "minutes": (len(tiles) * per_tile + frames * per_frame) / 60, "tiles": tiles,
    }  # fmt: skip


def describe(plan):
    """Plan as text, with the values that are not measured yet."""
    o = plan["offsets_um"]
    lines = [
        f"{plan['cols']} x {plan['rows']} = {len(plan['tiles'])} tiles, field {plan['field_mm'][0]:.2f} x "
        f"{plan['field_mm'][1]:.2f} mm, overlap {plan['overlap']:.0%}",
        f"{len(o)} pictures per tile, {o[0]:+g} to {o[-1]:+g} um around focus; {plan['frames']} pictures in total",
        f"about {plan['minutes']:.0f} min; focus points off the fitted plane by up to {plan['focus_worst_um']:.1f} um",
    ]
    lines += [
        f"  {t['tile']}  stage {t['stage_mm'][0]:7.3f}, {t['stage_mm'][1]:7.3f} mm  focus {t['focus_um']:+7.1f} um"
        for t in plan["tiles"]
    ]
    raw = xy.yaml.safe_load((xy.CONFIG / "stage.yaml").read_text())
    lines.append("not measured yet:")
    for group in ("stage", "optics", "timing"):
        used = xy.load(group)
        for name, entry in raw[group].items():
            if "assumption" in entry["basis"] or name == "magnification":
                lines.append(f"  {name} = {used[name]}: {entry['basis']}")
    return "\n".join(lines)


def read_log(folder):
    """Records of progress.jsonl; a last line cut off by a crash is ignored."""
    records, path = [], folder / "progress.jsonl"
    for line in path.read_text().splitlines() if path.exists() else []:
        with contextlib.suppress(json.JSONDecodeError):
            records.append(json.loads(line))
    return records


def write_positions(folder, done):
    """Fiji Grid/Collection stitching, type 'Positions from file', order 'Defined by TileConfiguration'."""
    lines = ["# Define the number of dimensions we are working on", "dim = 2", "", "# Define the image coordinates"]
    lines += [f"{r['tile']}.tif; ; ({r['image_px'][0]:.2f}, {r['image_px'][1]:.2f})" for r in done]
    part = folder / "TileConfiguration.part"
    part.write_text("\n".join(lines) + "\n")
    part.replace(folder / "TileConfiguration.txt")


async def take(camera, log):
    """One picture. Asks again only if the camera said it was busy and took none."""
    for _ in range(3):
        result = await asyncio.to_thread(camera.shoot)
        if result["ok"]:
            if getattr(camera, "folder", None):
                await asyncio.to_thread(pictures.after_shot, camera, camera.folder, camera.kind, result, log)
            return result["file"]
        log(result["message"])
        if not result.get("busy"):
            break
        await asyncio.sleep(1)
    raise CameraError(result["message"])


async def halt_rail(rail):
    """After STOP the rail must not go on moving while the program ends."""
    with contextlib.suppress(Exception):
        await rail._send(message(STOP))


async def wait_points(camera, folder, log):
    """Between tiles or poses: wait while paused from the remote control, or while storage is low."""
    await xy.pause_point(log)
    if getattr(camera, "folder", None):
        await pictures.space_point(folder, log)


def prepare_copies(camera, folder, kind, count):
    """Set up copying if asked for; refuses if the storage may not be enough."""
    if kind:
        try:
            pictures.check_space(folder, count, kind)
        except ValueError as e:
            raise SystemExit(f"Refused: {e}") from e
        camera.folder, camera.kind = folder, kind


async def finish_copies(camera, folder, log):
    if camera.folder:
        await asyncio.to_thread(pictures.copy_missing, camera, folder, log)


async def run(plan, folder, stage, rail, camera, log):
    """Do the tiles that are not finished yet. Stops at the first error, with the rail back at its start."""

    def record(**entry):
        with (folder / "progress.jsonl").open("a") as f:
            f.write(json.dumps({"time": datetime.datetime.now().isoformat(timespec="seconds")} | entry) + "\n")
            f.flush()
            os.fsync(f.fileno())

    rail_known = True

    async def rail_to(um, settle=0.0):
        nonlocal rail_known
        rail_known = False
        await rail.move_to(round(um * PULSES_PER_UM), settle)
        rail_known = True

    async def rail_home():
        await rail_to(-TAKE_UP)
        await rail_to(0)

    done = [r for r in read_log(folder) if r["event"] == "tile_done"]
    todo = [t for t in plan["tiles"] if t["tile"] not in {r["tile"] for r in done}]
    from_stage = np.linalg.inv(plan["stage_from_image"])
    log(f"{len(done)} tiles done before, {len(todo)} to do")
    path = folder / "progress.jsonl"
    if path.exists() and not path.read_text().endswith("\n"):
        path.write_text(path.read_text() + "\n")  # keep a line cut off by a crash apart from the next one
    record(event="started")
    try:
        await asyncio.to_thread(camera.check)
        await asyncio.to_thread(camera.allow, len(todo) * len(plan["offsets_um"]) + SPARE_SHOTS)
        for tile in todo:
            await wait_points(camera, folder, log)
            name, files = tile["tile"], []
            at = await stage.move_to(*tile["stage_mm"])
            await rail_to(tile["focus_um"] + plan["offsets_um"][0] - TAKE_UP)
            for offset in plan["offsets_um"]:
                um = tile["focus_um"] + offset
                await rail_to(um, plan["rail_settle_s"])
                files.append(await take(camera, log))
                record(event="picture", tile=name, rail_um=round(um, 2), file=files[-1])
            px = from_stage @ (np.array(at) - plan["start_mm"]) / plan["mm_per_px"]
            done.append({"tile": name, "stage_mm": list(at), "image_px": px.tolist(), "files": files})
            record(event="tile_done", **done[-1])
            write_positions(folder, done)
            log(f"{name} done, {len(done)} of {len(plan['tiles'])}")
        await rail_home()
        record(event="finished", rail_at_start=True)
    except BaseException as e:
        if xy.halted:
            await halt_rail(rail)
            rail_known = False  # it stays where it is
        if rail_known:
            with contextlib.suppress(Exception):
                await rail_home()
        record(event="stopped", reason=repr(e), rail_at_start=rail_known)
        log(f"stopped: {e!r}; rail back at its start: {rail_known}")
        raise
    finally:
        with contextlib.suppress(CameraError):
            await asyncio.to_thread(camera.allow, 0)


def resumable(folder, confirmed):
    """Refuse to resume if the rail may not be where the focus positions count from."""
    records = read_log(folder)
    if records and not confirmed and not records[-1].get("rail_at_start"):
        raise SystemExit("Rail position was lost. Focus at the first tile's focus reference, then add --rail-at-start.")
    return json.loads((folder / "plan.json").read_text())


async def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--area", nargs=2, type=float, metavar=("W", "H"), help="mm, across and down in the image")
    ap.add_argument("--start", nargs=2, type=float, metavar=("X", "Y"), help="stage mm at the top left tile")
    ap.add_argument("--overlap", type=float, default=0.2)
    ap.add_argument("--below", type=float, default=15, help="um below focus")
    ap.add_argument("--above", type=float, default=15, help="um above focus")
    ap.add_argument("--step", type=float, default=3, help="um; the objective's depth of focus is 3.5")
    ap.add_argument("--focus", nargs=3, type=float, action="append", metavar=("X", "Y", "UM"),
                    help="best focus at a stage position, um from the rail's start; 3 or more, else fixed at 0")  # fmt: skip
    ap.add_argument("--dry-run", action="store_true", help="print the plan only")
    ap.add_argument("--resume", type=pathlib.Path, metavar="FOLDER", help="continue a stopped run")
    ap.add_argument("--rail-at-start", action="store_true", help="the rail is at its start position again")
    ap.add_argument("--download", nargs="?", const="jpeg", choices=pictures.SUFFIX,
                    help="also copy every picture into the run folder; what the camera is set to save, jpeg or raw")  # fmt: skip
    ap.add_argument("--url", default="http://127.0.0.1:47655")
    args = ap.parse_args()
    cfg = xy.load("stage")
    if args.resume:
        folder, plan = args.resume, resumable(args.resume, args.rail_at_start)
    elif args.area and args.start:
        focus = (args.below, args.above, args.step, args.focus)
        try:
            plan = make_plan(args.area, args.start, args.overlap, *focus, xy.load("optics"), xy.load("timing"), cfg)
        except ValueError as e:
            raise SystemExit(f"Plan refused: {e}") from e
    else:
        ap.error("give --area and --start, or --resume")
    kind = args.download or plan.get("download")
    print(describe(plan))
    print(pictures.describe(plan["frames"]))
    if args.dry_run:
        return
    done = sum(r["event"] == "tile_done" for r in read_log(folder)) if args.resume else 0
    camera = Camera(args.url)
    (ROOT / "outputs").mkdir(exist_ok=True)
    prepare_copies(camera, ROOT / "outputs", kind, (len(plan["tiles"]) - done) * len(plan["offsets_um"]))
    stamp = f"{datetime.datetime.now():%Y-%m-%d_%H%M%S}"
    if not args.resume:
        folder = ROOT / "outputs" / f"tile_run_{stamp}"
        folder.mkdir(parents=True)
        (folder / "plan.json").write_text(json.dumps(plan | {"download": kind}, indent=1))
    camera.folder = folder if kind else None
    (ROOT / "logs").mkdir(exist_ok=True)

    def log(msg):
        line = f"{datetime.datetime.now().isoformat(timespec='milliseconds')} {msg}"
        print(line, flush=True)
        for path in (ROOT / "logs" / f"tile_run_{stamp}.log", folder / "run.log"):
            with path.open("a") as f:
                f.write(line + "\n")

    await asyncio.to_thread(camera.check)  # fail early, before anything moves
    async with xy.connect(cfg, log) as stage, Rail(TRAVEL_LIMIT, log) as rail:
        if not stage.homed():
            raise SystemExit("Stage is not homed: run stage.py home, then find the start position again.")
        await rail.slow()
        await run(plan, folder, stage, rail, camera, log)
    await finish_copies(camera, folder, log)
    log(f"saved in outputs/{folder.name}")


if __name__ == "__main__":
    xy.run_command(main)
