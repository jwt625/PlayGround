"""Pictures of a module from many known angles, for 3D Gaussian splatting.

Prints the plan only, unless --run is given. Per pose: tilt and turn the stand around the forbidden poses, move the
XY stage so the subject stays under the lens center, focus, take the pictures, write one line per picture to
poses.jsonl. Finished poses are skipped with --resume. Needs camera_link.py running with live view off, stage and
stand homed, and the rail focused on the subject at the reference pose (tilt 0, turn 0): rail position 0 counts from
there. Pictures stay on the camera's card unless --download is given. Not yet run on real hardware.

Focus, to be chosen for a real run:
  autofocus  sweep the rail at every pose, one picture at best focus
  height     move the rail to the computed height of the subject, one picture
  stack      computed height, then as many pictures as the subject's depth needs at that angle

What poses.jsonl holds: file, time, tilt, turn, stage X and Y (commanded, and reported by the controllers), rail
position (commanded only), slide (typed in by the user), exposure settings, stack index, and camera_to_module (4x4,
frames in stand.py). Nothing in it is measured: the controllers report step counts, the rail has no position sensor,
and lens distance, axis position and picture direction are the values of config/stand_drive.yaml.

At the end the stand is homed again and the step count at the switches compared with the expected one. angle_check in
poses.jsonl is then ok or suspect; "not done" means the run stopped before that or the stand was homed in between.

--export writes COLMAP cameras.txt, images.txt and points3D.txt (https://colmap.github.io/format.html).

Run: uv run --no-project --with bleak --with numpy --with pillow --with pyyaml --with ticlib --with pyusb \
     python scripts/splat_run.py --magnification 2 --carrier osfp --slide 0
"""

import argparse
import asyncio
import contextlib
import datetime
import itertools
import json
import math
import os
import pathlib

import autofocus as af
import numpy as np
import pictures
import shutter
import stage as xy
import stand as st
import tile_run as tr
from rail import PULSES_PER_UM, Rail

ROOT = tr.ROOT
MODES = ("autofocus", "height", "stack")
WAVELENGTH_UM = 0.55
NOTE = "nothing is measured: reported = controller step count; rail = commanded; slide = typed in by the user"


def depth_of_field_um(m, f_number, blur_um):
    """Total depth, pupil ratio 1: 2 N c (m+1) / m^2 plus wavelength / NA^2, with NA = m / (2 N (m+1))."""
    na = m / (2 * f_number * (m + 1))
    return 2 * f_number * blur_um * (m + 1) / m**2 + WAVELENGTH_UM / na**2


def offsets_um(half_depth_mm, step_um):
    """Rail offsets either side of the subject's middle, spaced step_um or less, always an odd number."""
    n = math.ceil(half_depth_mm * 1000 / step_um - 1e-9)
    return [round(i * half_depth_mm * 1000 / n, 2) for i in range(-n, n + 1)] if n else [0.0]


def make_plan(mode, magnification, carrier, slide, subject, cap, geometry, drive, optics, timing, cfg, blocked):
    """Everything the run needs, as plain data. blocked(tilt, turn) gives the reason a pose is forbidden, or None."""
    if mode not in MODES:
        raise ValueError(f"focus must be one of {', '.join(MODES)}")
    g, up = st.Geometry(geometry, magnification), geometry["rail_up"]
    if up not in (1, -1):
        raise ValueError("rail_up must be 1 or -1")
    step = cap["turn_step_deg"]
    if not 0 < step <= 360:
        raise ValueError("turn step must be above 0 and at most 360 degrees")
    endless, sign = drive["turn"]["continuous"], drive["turn"]["sign"]
    low, high = (0, 360 - 1e-6) if endless else drive["turn"]["soft_limits_deg"]
    turns = [low + i * step for i in range(int(min(high - low, 360 - 1e-6) / step + 1e-9) + 1)][
        :: 1 if sign > 0 else -1
    ]
    dof = depth_of_field_um(magnification, cap["f_number"], cap["blur_px"] * optics["pixel_um"])
    ref_z = g.aim(subject, *cap["reference_pose"], slide)[1]
    poses, skipped, lowest = [], [], 0.0
    at, spot = tuple(cap["reference_pose"]), g.aim(subject, *cap["reference_pose"], slide)[0]
    rail, times = 0.0, dict.fromkeys(("stand", "stage", "rail", "autofocus", "pictures"), 0.0)
    for tilt, turn in itertools.product(cap["tilts_deg"], turns):
        if tilt == 0 and turn != turns[0] and cap["one_view_at_zero_tilt"]:
            continue
        if why := blocked(tilt, turn):
            skipped.append({"tilt": tilt, "turn": turn, "why": why})
            continue
        for name, value in (("tilt", tilt), ("turn", turn)):
            limits = drive[name]["soft_limits_deg"] or (-math.inf, math.inf)
            if not limits[0] <= value <= limits[1]:
                raise ValueError(f"{name} {value:g} is outside {limits[0]:g} to {limits[1]:g} degrees")
        stage_mm, z = g.aim(subject, tilt, turn, slide)
        if not all(cfg["soft_min_mm"] <= v <= cfg["soft_max_mm"] for v in stage_mm):
            raise ValueError(
                f"tilt {tilt:g}, turn {turn:g} needs stage {stage_mm.round(2).tolist()} mm, outside its limits"
            )
        rotation = g.module_to_rig(tilt, turn, slide, stage_mm)[2, :3]
        half = float(np.abs(rotation) @ np.array(cap["subject_box_mm"], float)) / 2  # half the depth of the box
        focus = up * (z - ref_z) * 1000
        offsets = offsets_um(half, dof * (1 - cap["stack_overlap"])) if mode == "stack" else [0.0]
        # lowest the lens comes, and how far the stand is from where the forbidden table has it
        reach = af.TRAVEL_LIMIT if mode == "autofocus" else af.TAKE_UP - offsets[0]
        away = np.linalg.norm(g.stage_to_rig @ (stage_mm - geometry["stage_on_axis_mm"]))
        drop = max(0.0, reach / 1000 - (z - g.point[2]))
        room = next((gap for limit, gap in cap["clear_gap_mm"] if tilt <= limit), 0)
        if math.hypot(away, drop) > room:
            raise ValueError(
                f"tilt {tilt:g}, turn {turn:g}: the lens comes {drop:.1f} mm lower and {away:.1f} mm further sideways than "
                f"the forbidden table allows for ({room} mm in total). Slide the subject closer to the axis or use a smaller box"
            )
        if abs(focus) + reach > cap["rail_limit_um"]:
            raise ValueError(
                f"tilt {tilt:g}, turn {turn:g} needs {abs(focus) + reach:.0f} um of rail, over {cap['rail_limit_um']}"
            )
        # time
        (tilt0, turn0), now = at, {"tilt": at[0], "turn": at[1]}
        for axis, angle in st.route(drive, (tilt0, turn0), (tilt, turn), blocked):
            times["stand"] += st.travel(drive[axis], now[axis], angle)[1]
            now[axis] = angle
        times["stand"] += drive["settle_s"]
        hop = float(np.abs(stage_mm - spot).max())
        times["stage"] += (hop + cfg["take_up_mm"]) / cfg["speed_mm_s"] * (hop > 1e-6) + cfg["settle_s"]
        first = focus + offsets[0]
        times["rail"] += (abs(first - af.TAKE_UP - rail) + af.TAKE_UP) / timing["rail_um_s"]
        times["rail"] += (len(offsets) - 1) * timing["rail_step_s"] + len(offsets) * timing["rail_settle_s"]
        times["autofocus"] += cap["autofocus_s"] * (mode == "autofocus")
        times["pictures"] += len(offsets) * (timing["shot_s"] + timing["exposure_s"])
        at, spot, rail, lowest = (tilt, turn), stage_mm, focus + offsets[-1], max(lowest, drop)
        poses.append({
            "pose": f"p{len(poses):04d}_t{tilt:g}_r{turn:g}", "tilt": tilt, "turn": turn, "stage_mm": stage_mm.tolist(),
            "focus_um": round(focus, 2), "offsets_um": offsets, "reference": len(offsets) // 2,
        })  # fmt: skip
    pictures = sum(len(p["offsets_um"]) for p in poses)
    if not poses:
        raise ValueError("no pose is left after the forbidden table")
    if pictures > cap["max_pictures"]:
        raise ValueError(f"{pictures} pictures is over the limit of {cap['max_pictures']}")
    return {
        "focus": mode, "magnification": magnification, "carrier": carrier, "slide_mm": slide, "subject_mm": list(map(float, subject)),
        "f_number": cap["f_number"], "depth_of_field_um": dof, "geometry": geometry, "reference_height_mm": ref_z,
        "rail_limit_um": cap["rail_limit_um"], "rail_settle_s": timing["rail_settle_s"], "optics": optics,
        "pictures": pictures, "seconds": times, "lowest_mm": lowest, "skipped": skipped, "poses": poses,
    }  # fmt: skip


def describe(plan):
    counts = [len(p["offsets_um"]) for p in plan["poses"]]
    total = sum(plan["seconds"].values())
    lines = [f"focus {plan['focus']}: {len(counts)} poses, {plan['pictures']} pictures, about {total / 60:.0f} min"]
    lines.append("  " + ", ".join(f"{k} {v / 60:.1f} min" for k, v in plan["seconds"].items()))
    lines.append("  plus homing the stand again at the end: up to 5 min per axis, set by the homing speeds in the controller")
    if plan["focus"] == "stack":
        lines.append(
            f"  {min(counts)} to {max(counts)} pictures per pose; depth of field {plan['depth_of_field_um']:.0f} um"
        )
    if plan["skipped"]:
        lines.append(f"  {len(plan['skipped'])} poses left out as forbidden:")
        for tilt, group in itertools.groupby(plan["skipped"], lambda s: s["tilt"]):
            lines.append(f"    tilt {tilt:g}, turn " + ", ".join(f"{s['turn']:g}" for s in group))
    lines.append(f"  lens at most {plan['lowest_mm']:.1f} mm lower than when focused on the tilt axis")
    return "\n".join(lines)


def assumptions():
    """Every timing value with its source, then everything not measured yet."""
    raw = st.yaml.safe_load((xy.CONFIG / "stand_drive.yaml").read_text())
    stage = st.yaml.safe_load((xy.CONFIG / "stage.yaml").read_text())
    control = st.yaml.safe_load((xy.CONFIG / "motor_stand.yaml").read_text())["control"]
    used, unsure = [], []
    for axis in ("tilt", "turn"):
        for key in ("max_speed_deg_s", "take_up_deg"):
            used.append((f"{axis} {key}", control[axis][key]))
    used += [(k, raw["drive"][k]) for k in ("tilt_accel_deg_s2", "turn_accel_deg_s2", "settle_s")]
    used += [(f"stage {k}", stage["stage"][k]) for k in ("speed_mm_s", "take_up_mm", "settle_s")]
    used += [(k, e) for k, e in stage["timing"].items()]
    used += [("autofocus_s", raw["capture"]["autofocus_s"])]
    used += [("rail take-up um", {"value": af.TAKE_UP, "basis": "scripts/autofocus.py"})]
    for group in ("drive", "geometry", "capture"):
        for key, e in raw[group].items():
            if "PLACEHOLDER" in e["basis"] or "assumption" in e["basis"]:
                unsure.append((key, e))
    lines = ["times used:"] + [f"  {k} = {st.plain(e)}: {e['basis']}" for k, e in used]
    lines += ["not known or not measured yet:"]
    lines += [f"  {k} = {st.plain(e) if st.plain(e) not in (None, '') else 'empty'}: {e['basis']}" for k, e in unsure]
    want = -np.linalg.inv(np.array(raw["geometry"]["stage_to_rig"]["value"], float))
    right = np.array(raw["geometry"]["image_right"]["value"], float)
    down = np.cross([0, 0, -1.0], right)
    here = want @ np.column_stack([right, down])[:2]
    if not np.allclose(here, stage["optics"]["stage_from_image"]["value"]):
        lines.append(
            f"  stage.yaml stage_from_image is {stage['optics']['stage_from_image']['value']}, the directions here give "
            f"{(here + 0.0).round(3).tolist()}. One is wrong; one picture before and after an X move settles it"
        )
    return "\n".join(lines)


class Camera(tr.Camera, af.Camera):
    """Shutter from tile_run, live view and settings from autofocus, both through camera_link."""

    def exposure(self):
        """Settings the camera last reported; codes step 8 per stop."""
        code = {k: (v or {}).get("value") for k, v in self.settings().items()}
        out = {"codes": {k: code.get(k) for k in ("shutter", "iso", "aperture")}}
        out["seconds"] = shutter.exposure_s(code["shutter"]) if code.get("shutter") else None
        out["iso"] = 100 * 2 ** ((code["iso"] - 0x48) / 8) if code.get("iso") else None
        out["f_number"] = 2 ** ((code["aperture"] - 8) / 16) if code.get("aperture") else None
        return out


class Shifted:
    """The rail with its zero moved, so autofocus searches around the computed height."""

    def __init__(self, rail, zero_um):
        self.rail, self.zero = rail, round(zero_um * PULSES_PER_UM)

    async def move_to(self, pulses, settle=0.3):
        await self.rail.move_to(self.zero + pulses, settle)


async def find_focus(camera, rail, zero_um, log):
    """Autofocus around zero_um; live view off again afterwards. Returns the rail position in um."""
    try:
        await asyncio.to_thread(camera.live, 180)
        best = (await af.focus(camera, Shifted(rail, zero_um), log))[0]
    finally:
        await asyncio.to_thread(camera.live, 0)
    for _ in range(20):  # pictures are refused until live view is off
        try:
            await asyncio.to_thread(camera.check)
            return zero_um + best
        except tr.CameraError as e:
            last = e
            await asyncio.sleep(0.5)
    raise last


def write_line(path, entry):
    with path.open("a") as f:
        f.write(json.dumps(entry) + "\n")
        f.flush()
        os.fsync(f.fileno())


def now():
    return datetime.datetime.now().astimezone().isoformat(timespec="milliseconds")


def mark(folder, ok):
    """Write the result of the homing check into poses.jsonl, for the poses done since the last homing that counts."""
    covered = set()
    for r in tr.read_log(folder):
        if r["event"] in ("reference_lost", "home_check"):
            covered.clear()
        elif r["event"] == "pose_done":
            covered.add(r["pose"])
    path, out = folder / "poses.jsonl", []
    for line in path.read_text().splitlines() if path.exists() else []:
        try:
            entry = json.loads(line)
        except json.JSONDecodeError:
            out.append(line)  # cut off by a crash; kept as it is
            continue
        if entry["pose"] in covered:
            entry["angle_check"] = "ok" if ok else "suspect"
        out.append(json.dumps(entry))
    if out:
        part = path.with_suffix(".part")
        part.write_text("\n".join(out) + "\n")
        part.replace(path)
    return sorted(covered)


async def run(plan, folder, stand, stage, rail, camera, blocked, log):
    """Do the poses that are not finished yet. Stops at the first error; see DevLog-006 for where the rail ends."""
    g, up = st.Geometry(plan["geometry"], plan["magnification"]), plan["geometry"]["rail_up"]
    slide = plan["slide_mm"]

    def record(**entry):
        write_line(folder / "progress.jsonl", {"time": now()} | entry)

    rail_um, rail_known, stand_still = 0.0, True, True

    async def rail_to(um, settle=0.0):
        nonlocal rail_um, rail_known
        rail_known = False
        await rail.move_to(round(um * PULSES_PER_UM), settle)
        rail_um, rail_known = um, True

    async def rail_home():
        await rail_to(-af.TAKE_UP)
        await rail_to(0)

    finished = {r["pose"] for r in tr.read_log(folder) if r["event"] == "pose_done"}
    todo = [p for p in plan["poses"] if p["pose"] not in finished]
    log(f"{len(finished)} poses done before, {len(todo)} to do")
    for path in (folder / "progress.jsonl", folder / "poses.jsonl"):
        if path.exists() and not path.read_text().endswith("\n"):
            path.write_text(path.read_text() + "\n")  # keep a line cut off by a crash apart from the next one
    before = tr.read_log(folder)
    if any(r["event"] == "pose_done" for r in before) and (
        before[-1].get("stand_counts") != stand.counts() or stand.counts() == stand.rest_counts()
    ):
        # homed, moved or powered off since: the end check cannot vouch for those poses
        record(event="reference_lost")
    record(event="started")
    first_exposure = None
    try:
        stand.can_check_home()
        await asyncio.to_thread(camera.check)
        await asyncio.to_thread(camera.allow, sum(len(p["offsets_um"]) for p in todo) + tr.SPARE_SHOTS)
        for pose in todo:
            await tr.wait_points(camera, folder, log)
            name, files = pose["pose"], []
            start = pose["focus_um"] + pose["offsets_um"][0] - af.TAKE_UP
            if up * (start - rail_um) > 0:
                await rail_to(start)  # going up: lens first, then the stand
            stand_still = False
            angles = await stand.move_to(pose["tilt"], pose["turn"], blocked)
            place = await stage.move_to(*pose["stage_mm"])
            stand_still = True
            focus = pose["focus_um"]
            if plan["focus"] == "autofocus":
                rail_known = False
                focus = await find_focus(camera, rail, focus, log)
                rail_um, rail_known = focus, True
            elif rail_um != start:
                await rail_to(start)
            exposure = await asyncio.to_thread(camera.exposure)
            f_number = exposure["f_number"] or plan["f_number"]
            if plan["focus"] == "stack" and abs(f_number / plan["f_number"] - 1) > 0.1:
                raise tr.CameraError(f"camera is at f/{f_number:.1f}, the plan is for f/{plan['f_number']:g}")
            first_exposure = first_exposure or exposure["codes"]
            if exposure["codes"] != first_exposure:
                log(f"exposure changed during the run: {first_exposure} to {exposure['codes']}")
            for index, offset in enumerate(pose["offsets_um"]):
                if plan["focus"] != "autofocus":
                    await rail_to(focus + offset, plan["rail_settle_s"])
                file = await tr.take(camera, log)
                focus_z = plan["reference_height_mm"] + up * rail_um / 1000
                matrix = g.camera_to_module(*angles, slide, place, focus_z)
                write_line(folder / "poses.jsonl", {
                    "file": file, "time": now(), "pose": name, "focus": plan["focus"],
                    "tilt_deg": {"commanded": pose["tilt"], "reported": angles[0]},
                    "turn_deg": {"commanded": pose["turn"], "reported": angles[1]},
                    "stage_x_mm": {"commanded": pose["stage_mm"][0], "reported": place[0]},
                    "stage_y_mm": {"commanded": pose["stage_mm"][1], "reported": place[1]},
                    "rail_um": {"commanded": round(rail_um, 2)}, "slide_mm": {"entered": slide},
                    "magnification": plan["magnification"], "exposure": exposure,
                    "stack": {"index": index, "count": len(pose["offsets_um"]), "reference": pose["reference"]},
                    "camera_to_module": matrix.tolist(), "angle_check": "not done", "note": NOTE,
                })  # fmt: skip
                files.append(file)
            record(event="pose_done", pose=name, files=files)
            finished.add(name)
            log(f"{name} done, {len(finished)} of {len(plan['poses'])}")
        await rail_home()
        stand_still = False
        check = await stand.check_home(blocked)
        stand_still = True
        verdict = mark(folder, check["ok"])
        record(event="home_check", **check, poses=verdict)
        if not check["ok"]:
            log(f"SUSPECT: the stand lost steps during the run; the angles of {len(verdict)} poses may be wrong")
        record(event="finished", rail_at_start=True, stand_counts=stand.counts(), angles_ok=check["ok"])
    except BaseException as e:
        if xy.halted:
            await tr.halt_rail(rail)
        # after STOP, or with the stand in an unknown pose, the lens stays where it is
        home = rail_known and stand_still and not xy.halted
        if home:
            with contextlib.suppress(Exception):
                await rail_home()
        home, counts = home and rail_known, None
        with contextlib.suppress(Exception):
            counts = stand.counts() if stand_still else None
        record(
            event="stopped",
            reason=repr(e),
            rail_at_start=home,
            rail_um=rail_um if rail_known else None,
            stand_counts=counts,
        )
        log(f"stopped: {e!r}; rail back at its start: {home}")
        raise
    finally:
        with contextlib.suppress(tr.CameraError):
            await asyncio.to_thread(camera.allow, 0)


def quaternion(r):
    """Rotation matrix to Hamilton quaternion (w, x, y, z), w not negative."""
    k = np.array([
        [r[0, 0] - r[1, 1] - r[2, 2], 0, 0, 0],
        [r[0, 1] + r[1, 0], r[1, 1] - r[0, 0] - r[2, 2], 0, 0],
        [r[0, 2] + r[2, 0], r[1, 2] + r[2, 1], r[2, 2] - r[0, 0] - r[1, 1], 0],
        [r[2, 1] - r[1, 2], r[0, 2] - r[2, 0], r[1, 0] - r[0, 1], np.trace(r)],
    ])  # fmt: skip
    x, y, z, w = np.linalg.eigh(k / 3)[1][:, -1]  # eigh reads the lower triangle
    q = np.array([w, x, y, z])
    return -q if w < 0 else q


def export(folder, every=False, suspect=False):
    """COLMAP text model of the finished poses, in folder/sparse/0. World = module frame, mm.

    A stack becomes one image named POSE.tif, the result of stacking it with its reference picture as the master.
    every=True lists every picture of the stacks instead. Refuses poses that failed the homing check unless suspect=True."""
    plan = json.loads((folder / "plan.json").read_text())
    done = {r["pose"]: set(r["files"]) for r in tr.read_log(folder) if r["event"] == "pose_done"}
    images = {}
    for line in (folder / "poses.jsonl").read_text().splitlines():
        with contextlib.suppress(json.JSONDecodeError):
            r = json.loads(line)
            if r["file"] not in done.get(r["pose"], ()):
                continue  # from an attempt that was repeated
            if every or r["stack"]["count"] == 1:
                images[r["file"]] = r
            elif r["stack"]["index"] == r["stack"]["reference"]:
                images[r["pose"] + ".tif"] = r
    if not images:
        raise ValueError("no finished pose to export")
    bad = sum(r["angle_check"] == "suspect" for r in images.values())
    if bad and not suspect:
        raise ValueError(
            f"{bad} of {len(images)} images are suspect: the stand lost steps. --include-suspect exports them"
        )
    if unchecked := sum(r["angle_check"] == "not done" for r in images.values()):
        print(f"{unchecked} of {len(images)} images have no homing check: lost steps would not have been noticed")
    optics, m = plan["optics"], plan["magnification"]
    w, h = optics["image_px"]
    focal = m * st.Geometry(plan["geometry"], m).view_distance * 1000 / optics["pixel_um"]
    out = folder / "sparse" / "0"
    out.mkdir(parents=True, exist_ok=True)
    (out / "cameras.txt").write_text(
        "# Camera list with one line of data per camera:\n#   CAMERA_ID, MODEL, WIDTH, HEIGHT, PARAMS[]\n"
        f"# Number of cameras: 1\n1 PINHOLE {w} {h} {focal:.6f} {focal:.6f} {w / 2:g} {h / 2:g}\n"
    )
    lines = [
        "# Image list with two lines of data per image:",
        "#   IMAGE_ID, QW, QX, QY, QZ, TX, TY, TZ, CAMERA_ID, NAME",
        "#   POINTS2D[] as (X, Y, POINT3D_ID)",
        f"# Number of images: {len(images)}, mean observations per image: 0",
    ]
    for number, name in enumerate(sorted(images), 1):
        world_to_camera = st.inverse(np.array(images[name]["camera_to_module"]))
        values = [*quaternion(world_to_camera[:3, :3]), *world_to_camera[:3, 3]]
        lines += [f"{number} " + " ".join(f"{v + 0.0:.12g}" for v in values) + f" 1 {name}", ""]
    (out / "images.txt").write_text("\n".join(lines) + "\n")
    (out / "points3D.txt").write_text("")
    return out


def resumable(folder, confirmed):
    """Refuse to resume if the rail may not be where its positions count from."""
    records = tr.read_log(folder)
    if records and not confirmed and not records[-1].get("rail_at_start"):
        raise SystemExit(
            "Rail position was lost. Go to the reference pose, focus on the subject, then add --rail-at-start."
        )
    return json.loads((folder / "plan.json").read_text())


async def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--run", action="store_true", help="really do it; without this only the plan is printed")
    ap.add_argument("--focus", choices=MODES, help="needed for a real run; see the top of this file")
    ap.add_argument("--magnification", type=float, help="set on the lens, 1 to 5")
    ap.add_argument("--carrier", help="osfp or qsfp; others are not checked for collisions")
    ap.add_argument("--slide", type=float, help="mm, position the module slide is set to by hand")
    ap.add_argument("--centered-at", nargs=2, type=float, metavar=("X", "Y"),
                    help="stage reading with the subject under the lens center at tilt 0, turn 0")  # fmt: skip
    ap.add_argument("--subject-height", type=float, help="mm, subject above the tilt axis at tilt 0")
    ap.add_argument("--box", nargs=3, type=float, metavar=("W", "L", "H"), help="mm around the subject to keep sharp")
    ap.add_argument("--tilts", nargs="+", type=float, help="degrees")
    ap.add_argument("--turn-step", type=float, help="degrees")
    ap.add_argument("--f-number", type=float, help="set on the camera")
    ap.add_argument("--download", nargs="?", const="jpeg", choices=pictures.SUFFIX,
                    help="also copy every picture into the run folder; what the camera is set to save, jpeg or raw")  # fmt: skip
    ap.add_argument("--resume", type=pathlib.Path, metavar="FOLDER", help="continue a stopped run (with --run)")
    ap.add_argument("--rail-at-start", action="store_true", help="the rail is at its start position again")
    ap.add_argument("--export", type=pathlib.Path, metavar="FOLDER", help="write the COLMAP files of a run and stop")
    ap.add_argument("--every-picture", action="store_true", help="with --export: list all pictures of a stack")
    ap.add_argument(
        "--include-suspect", action="store_true", help="with --export: also poses that failed the homing check"
    )
    ap.add_argument("--url", default="http://127.0.0.1:47655")
    args = ap.parse_args()
    if args.export:
        try:
            print(export(args.export, args.every_picture, args.include_suspect))
        except ValueError as e:
            raise SystemExit(str(e)) from e
        return
    try:
        cfg, drive = xy.load("stage"), st.load()
        if args.resume:
            folder, plan = args.resume, resumable(args.resume, args.rail_at_start)
            print(describe(plan))
            print(pictures.describe(plan["pictures"]))
        else:
            if None in (args.magnification, args.carrier, args.slide):
                ap.error("give --magnification, --carrier and --slide")
            geometry, empty = st.settings("geometry")
            cap, _ = st.settings("capture")
            cap["clear_gap_mm"] = st.settings_value("clear_gap_mm")
            given = {"tilts_deg": args.tilts, "turn_step_deg": args.turn_step, "f_number": args.f_number}
            cap |= {k: v for k, v in (given | {"subject_box_mm": args.box}).items() if v is not None}
            needed = [f"{n} in config/stand_drive.yaml" for n in empty]
            for flag in ("focus", "centered_at", "subject_height", "box"):
                needed += [f"--{flag.replace('_', '-')}"] if getattr(args, flag) is None else []
            needed += [p] if (p := st.base_problem()) else []
            if args.run and needed:
                raise SystemExit("A real run needs: " + ", ".join(needed))
            g = st.Geometry(geometry, args.magnification)
            subject = g.subject(args.centered_at or geometry["stage_on_axis_mm"], args.subject_height or 0, args.slide)
            blocked = st.forbidden(args.carrier, args.slide, args.magnification)
            for mode in [args.focus] if args.focus else MODES:
                parts = (cap, geometry, drive, xy.load("optics"), xy.load("timing"), cfg, blocked)
                try:
                    plan = make_plan(mode, args.magnification, args.carrier, args.slide, subject.tolist(), *parts)
                    print(describe(plan))
                    print("  " + pictures.describe(plan["pictures"]))
                except ValueError as e:
                    if args.focus:
                        raise
                    print(f"focus {mode}: refused: {e}")
            print(assumptions())
            if needed:
                print("a real run also needs: " + ", ".join(needed))
    except (ValueError, st.StageError) as e:
        raise SystemExit(f"Plan refused: {e}") from e
    if not args.run:
        print("plan only; nothing was moved. Add --run to do it.")
        return
    if problem := st.base_problem():  # a resumed run too
        raise SystemExit(f"A real run needs: {problem}")
    kind, camera = args.download or plan.get("download"), Camera(args.url)
    done = {r["pose"] for r in tr.read_log(folder) if r["event"] == "pose_done"} if args.resume else set()
    (ROOT / "outputs").mkdir(exist_ok=True)
    left = sum(len(p["offsets_um"]) for p in plan["poses"] if p["pose"] not in done)
    tr.prepare_copies(camera, ROOT / "outputs", kind, left)
    stamp = f"{datetime.datetime.now():%Y-%m-%d_%H%M%S}"
    if not args.resume:
        folder = ROOT / "outputs" / f"splat_run_{stamp}"
        folder.mkdir(parents=True)
        (folder / "plan.json").write_text(json.dumps(plan | {"download": kind}, indent=1))
    camera.folder = folder if kind else None
    (ROOT / "logs").mkdir(exist_ok=True)

    def log(msg):
        line = f"{datetime.datetime.now().isoformat(timespec='milliseconds')} {msg}"
        print(line, flush=True)
        for path in (ROOT / "logs" / f"splat_run_{stamp}.log", folder / "run.log"):
            with path.open("a") as f:
                f.write(line + "\n")

    await asyncio.to_thread(camera.check)  # fail early, before anything moves
    blocked = st.forbidden(plan["carrier"], plan["slide_mm"], plan["magnification"])
    async with (
        xy.connect(cfg, log) as stage,
        st.connect(drive, log) as stand,
        Rail(plan["rail_limit_um"], log) as rail,
    ):
        for name, device in (("stage", stage), ("stand", stand)):
            if not device.homed():
                raise SystemExit(f"The {name} is not homed: home it, then find the start position again.")
        await rail.slow()
        await run(plan, folder, stand, stage, rail, camera, blocked, log)
    await tr.finish_copies(camera, folder, log)
    try:
        export(folder)
    except ValueError as e:
        raise SystemExit(f"No COLMAP files written: {e}") from e
    log(f"saved in outputs/{folder.name}")


if __name__ == "__main__":
    xy.run_command(main)
