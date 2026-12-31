"""Motorized tilt and turn stand: two Pololu Tic controllers over USB, same driver and checks as stage.py.

Angles in degrees. They are the controllers' step counts from the homing switch, not measured angles.
Mechanical values come from config/motor_stand.yaml, control settings from config/stand_drive.yaml.
Not yet run on real hardware.

Frames, all right-handed, mm:
  rig     X to the operator's left, Y toward the operator, Z up; same as config/rig.yaml and the CAD.
  module  fixed to the slide that carries the module. Equal to the rig axes at tilt 0, turn 0, with its origin
          where the tilt and turn axes cross at slide 0 and the turn axis under the lens center.
  camera  X right and Y down in the picture, Z from the lens toward the subject (as in COLMAP). Origin at the
          center of projection, taken `view_distance` above the plane in focus.
A module point goes to the rig by: slide along the slide axis, then turn about the turn axis, then tilt about the
tilt axis (turn rides on tilt), then the XY stage shift. The camera only moves up and down, with the rail.
camera_to_module (4x4) maps camera coordinates to module coordinates; its last column is the camera center.

Run: uv run --no-project --with ticlib --with pyusb --with pyyaml --with numpy python scripts/stand.py \
     list | status | home --lens-clear | goto TILT TURN (--carrier osfp --slide MM --magnification M | --lens-clear)
"""

import argparse
import asyncio
import itertools
import math
import re
import time

import numpy as np
import stage as xy
import yaml
from stage import StageError

SIDES = {"reverse": (0, xy.REVERSE_LIMIT), "forward": (1, xy.FORWARD_LIMIT)}  # homing code, limit flag
SIGN = {"increasing": 1, "decreasing": -1}
MECHANICAL = (
    "motor_steps", "microsteps", "gear_ratio", "soft_limits_deg", "home_direction", "home_offset_deg",
    "approach", "take_up_deg", "max_speed_deg_s",
)  # fmt: skip
SAMPLE_DEG = 1  # spacing of the forbidden-pose check along a move
ON_SAMPLE = (
    0.05  # degrees, mm or magnification: closer than this counts as on the sample (one microstep is 0.03 to 0.045 deg)
)
RATED = re.compile(r"(\d+(?:\.\d+)?) mA of the")  # rated current as written in the basis of control.*.current_ma


def plain(entry):
    """The bare value of {value: ..} or {v: ..}, or the entry itself."""
    if isinstance(entry, dict):
        return entry.get("value", entry.get("v")) if {"value", "v"} & set(entry) else entry
    return entry


def settings(section, folder=xy.CONFIG):
    """One section of stand_drive.yaml: (values, names still empty). Empty ones hold their dry-run value."""
    raw = yaml.safe_load((folder / "stand_drive.yaml").read_text())[section]
    empty = [name for name, entry in raw.items() if entry["value"] in (None, "")]
    return {name: e.get("dry_run") if name in empty else e["value"] for name, e in raw.items()}, empty


def settings_value(name, folder=xy.CONFIG):
    """A single entry at the top level of stand_drive.yaml."""
    return plain(yaml.safe_load((folder / "stand_drive.yaml").read_text())[name])


def load(folder=xy.CONFIG):
    """Drive settings per axis, in the form stage.Axis expects, with degrees in place of mm."""
    path = folder / "motor_stand.yaml"
    if not path.exists():
        raise StageError("config/motor_stand.yaml is missing: it holds the ratios, limits and homing of the stand")
    control = (yaml.safe_load(path.read_text()) or {}).get("control") or {}
    missing = [f"control.{a}.{k}" for a in ("tilt", "turn") for k in MECHANICAL if k not in (control.get(a) or {})]
    values = {a: {k: plain(v) for k, v in (control.get(a) or {}).items()} for a in ("tilt", "turn")}
    for name, cfg in values.items():
        cfg["move_current_ma"], cfg["rated_ma"] = cfg.get("current_ma"), cfg.get("rated_ma") or rated(control, name)
        missing += [] if cfg["move_current_ma"] else [f"control.{name}.current_ma"]
        missing += (
            [] if cfg["rated_ma"] else [f"control.{name}.rated_ma (or '.. mA of the ..' in the basis of current_ma)"]
        )
    # only the turn may have no limits, and that has to be written as an explicit null
    missing += [
        f"control.{a}.{k}" for a, cfg in values.items() for k in MECHANICAL
        if k in cfg and cfg[k] is None and (a, k) != ("turn", "soft_limits_deg")
    ]  # fmt: skip
    if missing:
        raise StageError("config/motor_stand.yaml has no value for: " + ", ".join(missing))
    drive, _ = settings("drive", folder)
    for name, cfg in values.items():
        if cfg["home_direction"] not in SIDES or cfg["approach"] not in SIGN:
            raise StageError(f"{name}: home_direction must be {' or '.join(SIDES)}, approach {' or '.join(SIGN)}")
        cfg |= {
            "name": name, "thimble_mm_per_turn": 360, "speed_mm_s": cfg["max_speed_deg_s"],
            "accel_mm_s2": drive[f"{name}_accel_deg_s2"], "hold_current_ma": drive["hold_current_ma"],
            "continuous": cfg["soft_limits_deg"] is None, "sign": SIGN[cfg["approach"]],
        }  # fmt: skip
        if cfg["move_current_ma"] > cfg["rated_ma"]:
            raise StageError(
                f"{name}: current_ma {cfg['move_current_ma']} is over the motor's rated {cfg['rated_ma']:g} mA"
            )
        if cfg["hold_current_ma"] > cfg["move_current_ma"]:
            raise StageError(f"{name}: hold_current_ma is over current_ma {cfg['move_current_ma']}")
        check_axis(cfg)
    common = {k: drive[k] for k in ("settle_s", "home_check_tolerance_deg")}
    return values | common | {"move_current_ma": None}  # None: each axis has its own


def rated(control, name):
    """Rated motor current, read from the text next to control.*.current_ma."""
    entry = (control.get(name) or {}).get("current_ma")
    found = RATED.search(str(entry.get("basis", ""))) if isinstance(entry, dict) else None
    return float(found[1]) if found else None


def check_axis(cfg):
    name, home, away = cfg["name"], cfg["home_offset_deg"], 1 if cfg["home_direction"] == "reverse" else -1
    if cfg["take_up_deg"] <= 0:
        raise StageError(f"{name}: take_up_deg must be above 0")
    per_deg = cfg["motor_steps"] * cfg["microsteps"] * cfg["gear_ratio"] / 360
    stated = cfg.get("microsteps_per_deg", per_deg)
    if abs(stated / per_deg - 1) > 1e-3:
        raise StageError(f"{name}: microsteps_per_deg {stated} does not match steps and ratio ({per_deg:.4f})")
    if cfg["continuous"]:
        if cfg["sign"] != away:  # the home switch also trips once per turn and blocks motion toward it
            raise StageError(f"{name}: a turn without limits must run away from its home switch")
        return
    low, high = cfg["soft_limits_deg"]
    ends = [low - cfg["take_up_deg"], high] if cfg["sign"] > 0 else [low, high + cfg["take_up_deg"]]
    if not low < high or any(away * (end - home) <= 0 for end in ends):
        raise StageError(f"{name}: limits {low} to {high} with take-up reach the homing switch at {home}")
    stops = cfg.get("hard_stops_deg")
    if stops and not stops[0] < ends[0] < ends[1] < stops[1]:
        raise StageError(f"{name}: limits with take-up reach the hard stops {stops}")


def forward(cfg, a, b):
    """Angle from a to b on an axis that only runs one way."""
    return cfg["sign"] * ((cfg["sign"] * (b - a)) % 360)


def corners(cfg, a, b):
    """Angles an axis passes through from a to b, take-up included."""
    if cfg["continuous"]:
        return [a, a + forward(cfg, a, b)]
    return [a, b - cfg["sign"] * cfg["take_up_deg"], b] if (b - a) * cfg["sign"] < 0 else [a, b]


def travel(cfg, a, b):
    """Degrees moved and seconds needed."""
    points = corners(cfg, a, b)
    legs = [abs(q - p) for p, q in itertools.pairwise(points) if q != p]
    return sum(legs), sum(leg / cfg["speed_mm_s"] + cfg["speed_mm_s"] / cfg["accel_mm_s2"] for leg in legs)


def samples(cfg, a, b):
    points = corners(cfg, a, b)
    return np.concatenate(
        [np.linspace(p, q, 2 + int(abs(q - p) / SAMPLE_DEG))[1:] for p, q in itertools.pairwise(points)]
    )


def route(cfg, now, target, blocked):
    """Moves [(axis, angle)] from now to target, one axis at a time, that touch no forbidden pose on the way.

    Tries turn first, tilt first, then lowering the tilt before turning. Raises ValueError if nothing is clear."""
    (tilt, turn), (to_tilt, to_turn) = now, target
    why = blocked(to_tilt, to_turn)
    if why:
        raise ValueError(f"tilt {to_tilt:g}, turn {to_turn:g} is forbidden: {why}")
    low = cfg["tilt"]["soft_limits_deg"][0]
    plans = [[("turn", to_turn), ("tilt", to_tilt)], [("tilt", to_tilt), ("turn", to_turn)]]
    for flat in np.arange(math.floor(min(tilt, to_tilt) / 5) * 5, low - 1e-9, -5):
        plans.append([("tilt", max(float(flat), low)), ("turn", to_turn), ("tilt", to_tilt)])
    plans.append([("tilt", low), ("turn", to_turn), ("tilt", to_tilt)])
    for plan in plans:
        at, clear = {"tilt": tilt, "turn": turn}, True
        for axis, angle in plan:
            for v in samples(cfg[axis], at[axis], angle):
                pose = at | {axis: float(v)}
                clear = clear and not blocked(pose["tilt"], pose["turn"])
            at[axis] = angle
        if clear:
            return plan
    raise ValueError(f"no clear way from tilt {tilt:.1f}, turn {turn:.1f} to tilt {to_tilt:g}, turn {to_turn:g}")


def forbidden(carrier, slide, magnification, folder=xy.CONFIG):
    """The forbidden list of config/motor_stand.yaml for one setup, as a function (tilt, turn) -> reason or None.

    Refuses a setup outside what the list was computed for: carrier, slide and magnification."""
    path = folder / "motor_stand.yaml"
    rows = plain((yaml.safe_load(path.read_text()) or {}).get("forbidden")) if path.exists() else None
    if not rows:
        raise StageError(
            "config/motor_stand.yaml has no list of forbidden poses; without it the module could hit the lens"
        )
    return check_table(rows, settings_value("forbidden_samples", folder), carrier, slide, magnification)


def base_problem(folder=xy.CONFIG):
    """Why the forbidden list may not fit the stand as it is bolted down, or None.

    The list holds only for the base position it was computed with (forbidden_base_offset_y); compared with the
    measured position (base.offset_y)."""
    doc = yaml.safe_load((folder / "motor_stand.yaml").read_text()) or {}
    entry = (doc.get("base") or {}).get("offset_y")
    measured, made_for = plain(entry), plain(doc.get("forbidden_base_offset_y"))
    basis = str(entry.get("basis", "")) if isinstance(entry, dict) else ""
    if measured is None or not basis.startswith("measured"):
        return "base.offset_y in config/motor_stand.yaml, measured, with a basis that starts with 'measured'"
    if made_for is None:
        return "forbidden_base_offset_y in config/motor_stand.yaml: the base offset the forbidden list was made for"
    if abs(measured - made_for) > ON_SAMPLE:
        return f"a new forbidden list: the base sits at {measured:g} mm, the list was made for {made_for:g} mm"
    return None


def around(value, grid):
    """The value and the samples on either side; only the sample if it is on one. ValueError outside the grid."""
    near = min(grid, key=lambda g: abs(g - value))
    if abs(near - value) <= ON_SAMPLE:
        return [near]
    if not grid[0] < value < grid[-1]:
        raise ValueError(f"{value:g} is outside the checked range {grid[0]:g} to {grid[-1]:g}")
    return [max(g for g in grid if g < value), value, min(g for g in grid if g > value)]


def check_table(rows, samples, carrier, slide, magnification):
    """blocked(tilt, turn). A pose is refused if it, or any sample around it in tilt, turn, slide or magnification, is
    strictly inside a row. Row ends are allowed samples, so between two of them nothing has been checked but both are."""
    keys = {"tilt", "turn", "slide", "magnification"}
    step, grids = samples["turn_step"], {k: samples[k] for k in ("tilt", "slide", "magnification")}
    if carrier not in samples["slide_limit"]:
        raise StageError(f"carrier {carrier}: not checked for collisions, only {', '.join(samples['slide_limit'])}")
    limit = samples["slide_limit"][carrier]
    if not abs(slide) <= limit:
        raise StageError(f"slide {slide:g} mm: only -{limit} to {limit} was checked for the {carrier} carrier")
    try:
        spots = list(itertools.product(around(slide, grids["slide"]), around(magnification, grids["magnification"])))
    except ValueError as e:
        raise StageError(f"slide or magnification not checked for collisions: {e}") from e
    for row in rows:
        if set(row) - keys - {"why"} or not keys & set(row):
            raise StageError(f"forbidden list: cannot read row {row}")
        for key in keys & set(row):
            for end in row[key]:
                on_grid = end is None or (end % step == 0 if key == "turn" else end in grids[key])
                if not on_grid or (key == "turn" and end is None):
                    raise StageError(
                        f"forbidden list: {key} {end} is not on the grid in stand_drive.yaml forbidden_samples"
                    )

    def inside(row, key, value):
        low, high = row.get(key) or (None, None)
        if key == "turn" and row.get(key):
            return high - low >= 360 or 0 < (value - low) % 360 < high - low
        return (low is None or value > low) and (high is None or value < high)

    fixed = [r for r in rows if any(inside(r, "slide", s) and inside(r, "magnification", m) for s, m in spots)]
    lowest, highest = grids["tilt"][0], grids["tilt"][-1]

    def blocked(tilt, turn):
        if tilt > highest + ON_SAMPLE:
            return "beyond the checked range"
        tilts = around(min(max(tilt, lowest), highest), grids["tilt"])
        below = math.floor(turn / step) * step
        turns = around(turn, [below, below + step])
        for r in fixed:
            if any(inside(r, "tilt", a) for a in tilts) and any(inside(r, "turn", b) for b in turns):
                return r.get("why", "in the forbidden list")
        return None

    return blocked


class RotaryAxis(xy.Axis):
    """A stage axis in degrees (`per_mm` is microsteps per degree) with one switch, used for homing."""

    def __init__(self, tic, name, cfg):
        super().__init__(tic, name, cfg)
        self.home_code, self.home_flag = SIDES[cfg["home_direction"]]

    def start(self):
        """As stage.Axis.start, which insists on two switches; the stand has only the homing switch."""
        tic, stored, side = self.tic, self.tic.settings, self.cfg["home_direction"]
        if stored.get_control_mode() != 0:
            raise StageError(f"{self.name}: control mode must be Serial/I2C/USB")
        if not any(getattr(stored, f"get_{pin}_limit_switch_{side}")() for pin in xy.PINS):
            raise StageError(f"{self.name}: no {side} limit switch is set up in the controller")
        same_steps = tic.get_step_mode() == xy.STEP_MODES[self.cfg["microsteps"]]
        tic.set_target_velocity(0)
        tic.set_step_mode(xy.STEP_MODES[self.cfg["microsteps"]])
        tic.set_max_speed(round(self.cfg["speed_mm_s"] * self.per_mm * 10_000))
        for ramp in (tic.set_max_acceleration, tic.set_max_deceleration):
            ramp(round(self.cfg["accel_mm_s2"] * self.per_mm * 100))
        self.hold()
        tic.energize()
        tic.exit_safe_start()
        if not same_steps:
            tic.halt_and_hold()  # marks the position as uncertain

    def current(self, ma):
        """Stage passes one current for all axes while moving; here None stands for the axis' own."""
        super().current(self.cfg["move_current_ma"] if ma is None else ma)

    def mm(self):
        """Angle in degrees; keeps counting past 360."""
        return self.cfg["home_offset_deg"] + super().mm()

    def step(self, angle):
        """Controller position for an angle. Without limits: the next one in the running direction."""
        goal = round((angle - self.cfg["home_offset_deg"]) * self.per_mm)
        if not self.cfg["continuous"]:
            return goal
        now, sign, full = self.tic.get_current_position(), self.cfg["sign"], 360 * self.per_mm
        ahead = (sign * (goal - now)) % full
        return now if ahead > full - 1 else now + sign * round(ahead)

    def check(self):
        """Raise if a switch is on or the position is lost. The home notch of an endless turn is normal."""
        flags = self.tic.get_misc_flags() & (xy.UNCERTAIN | xy.FORWARD_LIMIT | xy.REVERSE_LIMIT)
        if self.cfg["continuous"]:
            flags &= ~self.home_flag
        if flags:
            raise StageError(f"{self.name}: limit switch or position lost (flags {flags:#x})")

    def homing_limit_s(self):
        cfg = self.cfg
        ends = [0, 360] if cfg["continuous"] else cfg.get("hard_stops_deg") or cfg["soft_limits_deg"]
        reach = 1.2 * max(ends[1] - ends[0], *(abs(e - cfg["home_offset_deg"]) for e in ends))
        speed = self.tic.settings.get_homing_speed_towards() / 10_000 / self.per_mm
        if reach / max(speed, 1e-6) + 5 > xy.MAX_HOMING_S:
            need = math.ceil(reach / (xy.MAX_HOMING_S - 10) * self.per_mm * 10_000)
            raise StageError(f"{self.name}: homing speed is {speed:.3f} deg/s; set it to {need} or more in the controller")
        return reach / speed + 5

    async def find_switch(self, stand):
        """Home this axis. Returns the count at the switch edge in the old count, and how far it can be off, in degrees.

        The count is read until the controller sets it to 0 at the edge, so the last reading is a little early: by the
        homing speed times the time between readings."""
        seconds, last = self.homing_limit_s(), None
        speed = self.tic.settings.get_homing_speed_away() / 10_000 / self.per_mm
        longest, before = 0.0, None

        def done(_):
            nonlocal last, longest, before
            count, at, flags = self.tic.get_current_position(), time.monotonic(), self.tic.get_misc_flags()
            if flags & xy.HOMING and flags & xy.UNCERTAIN and flags & self.home_flag:
                last = count
            longest, before = max(longest, at - (before or at)), at
            return not flags & xy.HOMING

        self.tic.go_home(self.home_code)
        await asyncio.sleep(stand.poll)
        await stand._wait([self], done, seconds, True)
        if not self.homed():
            raise StageError(f"{self.name}: homing ended without a position")
        return last, speed * longest


class Stand(xy.Stage):
    """async with Stand(tic_tilt, tic_turn, cfg) as stand: await stand.move_to(tilt, turn, blocked)"""

    def __init__(self, tic_tilt, tic_turn, cfg, log=print, poll=0.05):
        self.axes = [RotaryAxis(tic_tilt, "tilt", cfg["tilt"]), RotaryAxis(tic_turn, "turn", cfg["turn"])]
        self.cfg, self.poll, self.moving = cfg, poll, False
        self.log = lambda text: log(text.replace("stage", "stand", 1))

    def counts(self):
        return [axis.tic.get_current_position() for axis in self.axes]

    def rest_counts(self):
        """The counts right after homing."""
        rest = [max(0, (axis.cfg["soft_limits_deg"] or [0])[0]) for axis in self.axes]
        return [round((r - a.cfg["home_offset_deg"]) * a.per_mm) for r, a in zip(rest, self.axes)]

    def position(self):
        """Tilt and turn from the step counts, turn within 0 to 360 if it has no limits."""
        tilt, turn = (axis.mm() for axis in self.axes)
        return tilt, turn % 360 if self.cfg["turn"]["continuous"] else turn

    async def _wait(self, axes, done, seconds, at_switch=False):
        def checked(axis):
            for each in () if at_switch else axes:
                each.check()
            return done(axis)

        await super()._wait(axes, checked, seconds, True)

    async def _drive(self, axis, step, off_switch=False):
        far = abs(step - axis.tic.get_current_position()) / axis.per_mm
        axis.tic.set_target_position(step)
        seconds = 5 + 2 * (far / axis.cfg["speed_mm_s"] + axis.cfg["speed_mm_s"] / axis.cfg["accel_mm_s2"])
        watch = [axis] if off_switch else self.axes
        await self._wait(watch, lambda a: a is not axis or a.tic.get_current_position() == step, seconds, off_switch)

    async def home(self):
        """Tilt first, then turn, each to its switch; ends at tilt 0 (or the nearest limit), turn 0.

        Sweeps the full range without knowing where it is: the lens has to be out of the way."""
        edges = {}
        with self._motion():
            for axis in self.axes:
                edges[axis.name] = await axis.find_switch(self)
                low, high = axis.cfg["soft_limits_deg"] or (0, 0)
                rest = min(max(0, low), high)
                if (rest - axis.mm()) * axis.cfg["sign"] < 0 and not axis.cfg["continuous"]:
                    await self._drive(axis, axis.step(rest - axis.cfg["sign"] * axis.cfg["take_up_deg"]), True)
                await self._drive(axis, axis.step(rest), True)
        self.log("stage homed")
        return edges

    def can_check_home(self):
        """Raise if the homing speed away from the switch is too fast to compare the count at the switch."""
        for axis in self.axes:
            speed = axis.tic.settings.get_homing_speed_away() / 10_000 / axis.per_mm
            if speed * 2 * self.poll > self.cfg["home_check_tolerance_deg"] / 2:
                need = int(self.cfg["home_check_tolerance_deg"] / 4 / self.poll * axis.per_mm * 10_000)
                raise StageError(
                    f"{axis.name}: homing speed away is {speed:.2f} deg/s; set it to {need} or less in the controller"
                )

    async def check_home(self, blocked):
        """Home again, tilt first, and compare the step count at each switch with the expected one.

        Lost steps, a slipping gear or running into the far tilt end show up here and nowhere else. Afterwards the
        count is right again. Returns {"ok", "tolerance_deg", "tilt", "turn"}, per axis the difference in degrees."""
        self.can_check_home()
        if not self.homed():
            raise StageError("the position is already lost; there is no count to compare")
        (tilt, turn), low = self.position(), self.cfg["tilt"]["soft_limits_deg"][0]
        if any(blocked(float(t), turn) for t in np.arange(low, tilt, SAMPLE_DEG)):
            await self.move_to(low, turn, blocked)  # otherwise homing itself lowers the tilt
        edges, limit = await self.home(), self.cfg["home_check_tolerance_deg"]
        result = {"ok": True, "tolerance_deg": limit}
        for axis in self.axes:
            count, unsure = edges[axis.name]
            off = None
            if count is not None:
                off = count / axis.per_mm
                off = (off + 180) % 360 - 180 if axis.cfg["continuous"] else off
            ok = off is not None and abs(off) + unsure <= limit
            result[axis.name] = {"off_deg": off, "uncertainty_deg": unsure, "ok": ok}
            result["ok"] = result["ok"] and ok
        self.log(f"home check: {result}")
        return result

    async def move_to(self, tilt, turn, blocked):
        """Go to tilt, turn around the forbidden poses, each axis arriving from its approach side.

        blocked(tilt, turn) gives the reason a pose is forbidden, or None. Returns the angles reported."""
        for name, value in (("tilt", tilt), ("turn", turn)):
            low, high = self.cfg[name]["soft_limits_deg"] or (-math.inf, math.inf)
            if not (math.isfinite(value) and low <= value <= high):
                raise ValueError(f"{name} {value:g} is outside {low:g} to {high:g} degrees")
        if not self.homed():
            raise StageError("home the stand first")
        legs = route(self.cfg, self.position(), (tilt, turn), blocked)
        with self._motion():
            for name, angle in legs:
                axis = self.axes[name == "turn"]
                step, sign = axis.step(angle), axis.cfg["sign"]
                if (step - axis.tic.get_current_position()) * sign < 0:
                    await self._drive(axis, axis.step(angle - sign * axis.cfg["take_up_deg"]))
                await self._drive(axis, step)
        await asyncio.sleep(self.cfg["settle_s"])
        self.log("stand at tilt {:.3f}, turn {:.3f} deg".format(*self.position()))
        return self.position()


def about(point, axis, degrees):
    """4x4 rotation about a line, right-hand rule."""
    x, y, z = np.array(axis, float) / np.linalg.norm(axis)
    k = np.array([[0, -z, y], [z, 0, -x], [-y, x, 0]])
    a, m = math.radians(degrees), np.eye(4)
    m[:3, :3] += math.sin(a) * k + (1 - math.cos(a)) * k @ k
    m[:3, 3] = np.array(point) - m[:3, :3] @ point
    return m


def shift(vector):
    m = np.eye(4)
    m[:3, 3] = vector
    return m


def inverse(m):
    out = np.eye(4)
    out[:3, :3] = m[:3, :3].T
    out[:3, 3] = -m[:3, :3].T @ m[:3, 3]
    return out


class Geometry:
    """Where the camera and the module are; frames in the module docstring. Built from plain values."""

    def __init__(self, geometry, magnification):
        self.g, self.point = geometry, np.array(geometry["axis_point"], float)
        self.stage_to_rig = np.array(geometry["stage_to_rig"], float)
        table = sorted((float(k), v) for k, v in geometry["subject_to_sensor_mm"].items())
        if not table[0][0] <= magnification <= table[-1][0]:
            raise ValueError(f"magnification must be {table[0][0]:g} to {table[-1][0]:g}")
        # thin lens: subject to sensor = view distance x (1 + m)
        self.view_distance = float(np.interp(magnification, *zip(*table))) / (1 + magnification)

    def module_to_rig(self, tilt, turn, slide, stage_mm):
        moved = self.stage_to_rig @ (np.array(stage_mm, float) - self.g["stage_on_axis_mm"])
        slid = self.point + slide * np.array(self.g["slide_axis"], float)
        rotated = about(self.point, self.g["tilt_axis"], tilt) @ about(self.point, self.g["turn_axis"], turn)
        return shift([*moved, 0]) @ rotated @ shift(slid)

    def camera_to_rig(self, focus_z):
        """Camera above the axis crossing's home position, plane in focus at height focus_z."""
        right, ahead = np.array(self.g["image_right"], float), np.array([0, 0, -1.0])
        down = np.cross(ahead, right)
        m = np.eye(4)
        m[:3, :3] = np.column_stack([right, down, ahead])
        m[:3, 3] = [self.point[0], self.point[1], focus_z + self.view_distance]
        return m

    def camera_to_module(self, tilt, turn, slide, stage_mm, focus_z):
        return inverse(self.module_to_rig(tilt, turn, slide, stage_mm)) @ self.camera_to_rig(focus_z)

    def aim(self, subject, tilt, turn, slide):
        """Stage reading that puts a module point under the lens center, and the height of that point."""
        at = (self.module_to_rig(tilt, turn, slide, self.g["stage_on_axis_mm"]) @ [*subject, 1])[:3]
        stage = self.g["stage_on_axis_mm"] - np.linalg.inv(self.stage_to_rig) @ (at - self.point)[:2]
        return stage, float(at[2])

    def subject(self, stage_mm, height, slide):
        """Module point that is under the lens center at tilt 0, turn 0 with this stage reading; height above the axis."""
        rig = [self.point[0], self.point[1], self.point[2] + height, 1]
        return (inverse(self.module_to_rig(0, 0, slide, stage_mm)) @ rig)[:3]


def connect(cfg, log=print):
    """Open the two real controllers by serial number, or their two axes on the single board."""
    if xy.single_board():
        import one_board

        xy.take_lock()
        return Stand(*one_board.motors({name: cfg[name] for name in ("tilt", "turn")}), cfg, log)
    from ticlib import TicUSB

    drive, _ = settings("drive")
    stage = xy.load("stage")
    serials = [str(drive["serial_tilt"] or ""), str(drive["serial_turn"] or "")]
    used = [s for s in (*serials, str(stage["serial_x"]), str(stage["serial_y"])) if s]
    if not all(serials) or len(set(used)) < len(used):
        raise SystemExit("Put the two controller serial numbers in config/stand_drive.yaml; see: stand.py list")
    xy.take_lock()
    return Stand(*(TicUSB(serial_number=s) for s in serials), cfg, log)


async def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("command", choices=["list", "status", "home", "goto"])
    ap.add_argument("degrees", nargs="*", type=float, help="tilt and turn for goto")
    ap.add_argument("--carrier", help="osfp or qsfp; others are not checked for collisions")
    ap.add_argument("--slide", type=float, help="mm, position the module slide is set to by hand")
    ap.add_argument("--magnification", type=float)
    ap.add_argument("--lens-clear", action="store_true", help="the lens is raised out of reach; no forbidden poses")
    args = ap.parse_args()
    if args.command == "list":
        import usb.core

        for device in usb.core.find(find_all=True, idVendor=0x1FFB):
            print(device.serial_number, device.product)
        return
    if args.command == "home" and not args.lens_clear:
        ap.error("homing sweeps the full range: raise the lens out of reach, then add --lens-clear")
    if args.command == "goto":
        if len(args.degrees) != 2:
            ap.error("goto needs tilt and turn in degrees")
        if not args.lens_clear and None in (args.carrier, args.slide, args.magnification):
            ap.error("goto needs --carrier, --slide and --magnification for the forbidden poses, or --lens-clear")
    try:
        cfg = load()
        blocked = (lambda *_: None) if args.lens_clear else None
        if args.command == "goto" and not args.lens_clear:
            blocked = forbidden(args.carrier, args.slide, args.magnification)
            if problem := base_problem():
                raise StageError(f"Refused, the module could hit the lens. Needs: {problem}")
    except StageError as e:
        raise SystemExit(str(e)) from e
    stand = connect(cfg)
    if args.command == "status":  # reads only
        for axis in stand.axes:
            print(f"{axis.name}: {axis.mm():.3f} deg by step count, homed {axis.homed()}, fault: {axis.fault()}")
        return
    async with stand:
        await (stand.home() if args.command == "home" else stand.move_to(*args.degrees, blocked))


if __name__ == "__main__":
    xy.run_command(main)
