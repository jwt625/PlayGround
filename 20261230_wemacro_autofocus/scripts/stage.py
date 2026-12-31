"""XY stage: two Pololu Tic T500 controllers over USB, each turning a micrometer through gears.

Commands and flags from the Pololu Tic user's guide (see DevLog-005). Positions in mm from
where the homing switch releases. Every move ends in the same direction, to take up backlash.
Not yet run on real hardware.

Run: uv run --no-project --with ticlib --with pyusb --with pyyaml python scripts/stage.py list | status | home | goto X Y
"""

import argparse
import asyncio
import contextlib
import fcntl
import os
import pathlib
import signal
import time

import yaml

CONFIG = pathlib.Path(__file__).resolve().parent.parent / "config"
T500_MA = [0, 1, 174, 343, 495, 634, 762, 880, 990, 1092, 1189, 1281, 1368, 1452]  # code = index
STEP_MODES = {1: 0, 2: 1, 4: 2, 8: 3}
UNCERTAIN, FORWARD_LIMIT, REVERSE_LIMIT, HOMING = 2, 4, 8, 16  # misc flags
PINS = ("scl", "sda", "tx", "rx", "rc")
ERRORS = (
    "motor off", "motor driver error", "supply voltage low", "kill switch", "input invalid",
    "serial error", "command timeout", "safe start", "ERR line high",
)  # fmt: skip
MAX_HOMING_S = 300
LOCK = CONFIG.parent / "logs" / "motors.lock"
halted = False  # set by SIGTERM: no further motion, not even returning the rail
_lock = None


class StageError(RuntimeError):
    """The stage was stopped; home it again before use."""


def take_lock():
    """One program at a time may use the motors. Held until this process ends; the file names its process id."""
    global _lock
    if _lock:
        return
    LOCK.parent.mkdir(exist_ok=True)
    file = LOCK.open("a+")
    for attempt in range(10):  # rig_server.py holds it for an instant when it looks whether it is taken
        try:
            fcntl.flock(file, fcntl.LOCK_EX | fcntl.LOCK_NB)
            break
        except BlockingIOError:
            if attempt == 9:
                file.close()
                raise SystemExit("Another program is using the motors; wait for it or stop it.") from None
            time.sleep(0.05)
    file.truncate(0)
    file.write(str(os.getpid()))
    file.flush()
    _lock = file


def run_command(main):
    """asyncio.run for the command line. SIGTERM halts the motors and ends the program without any other motion;
    Ctrl-C works as before (a run returns the rail to its start)."""

    async def guarded():
        task = asyncio.current_task()

        def halt():
            global halted
            if not halted:
                halted = True
                task.cancel()

        asyncio.get_running_loop().add_signal_handler(signal.SIGTERM, halt)
        await main()

    try:
        asyncio.run(guarded())
    except asyncio.CancelledError:
        raise SystemExit("stopped on request") from None


async def pause_point(log):
    """Wait here while the file named in RIG_PAUSE exists. Motors stay on and hold."""
    path = pathlib.Path(os.environ.get("RIG_PAUSE") or "/nonexistent")
    if path.exists():
        log("paused")
        while path.exists():
            await asyncio.sleep(0.2)
        log("continuing")


def load(section, folder=CONFIG):
    """Values from stage.yaml; gear ratio and screw pitch from params.yaml if they are there."""
    values = {k: v["value"] for k, v in yaml.safe_load((folder / "stage.yaml").read_text())[section].items()}
    params = folder / "params.yaml"
    if section == "stage" and params.exists():
        drive = (yaml.safe_load(params.read_text()) or {}).get("drive") or {}
        for ours, theirs in (("gear_ratio", "gear_ratio"), ("thimble_mm_per_turn", "pitch_mm_per_turn")):
            if theirs in drive:
                values[ours] = float(drive[theirs]["v"])
    return values


def single_board():
    """True for one board with all four motors, False for the Pololu Tics (config/stage.yaml, controller)."""
    kind = load("controller")["kind"]
    if kind not in ("pololu", "one_board"):
        raise SystemExit(f"config/stage.yaml, controller, kind: pololu or one_board, not {kind}")
    return kind == "one_board"


def current_code(ma):
    return max(i for i, limit in enumerate(T500_MA) if limit <= ma)


class Axis:
    """One Tic. Only reads its stored settings; those are made in Pololu's Control Center."""

    def __init__(self, tic, name, cfg):
        self.tic, self.name, self.cfg = tic, name, cfg
        turns = cfg["gear_ratio"] / cfg["thimble_mm_per_turn"]
        self.per_mm = cfg["motor_steps"] * cfg["microsteps"] * turns

    def start(self):
        """Energize without moving, whatever the last session left behind."""
        tic, stored = self.tic, self.tic.settings
        if stored.get_control_mode() != 0:
            raise StageError(f"{self.name}: control mode must be Serial/I2C/USB")
        for side in ("reverse", "forward"):  # outer switch, used for homing, and inner switch
            if not any(getattr(stored, f"get_{pin}_limit_switch_{side}")() for pin in PINS):
                raise StageError(f"{self.name}: no {side} limit switch is set up in the controller")
        same_steps = tic.get_step_mode() == STEP_MODES[self.cfg["microsteps"]]
        tic.set_target_velocity(0)
        tic.set_step_mode(STEP_MODES[self.cfg["microsteps"]])
        tic.set_max_speed(round(self.cfg["speed_mm_s"] * self.per_mm * 10_000))
        for ramp in (tic.set_max_acceleration, tic.set_max_deceleration):
            ramp(round(self.cfg["accel_mm_s2"] * self.per_mm * 100))
        self.hold()
        tic.energize()
        tic.exit_safe_start()
        if not same_steps:
            tic.halt_and_hold()  # marks the position as uncertain

    def current(self, ma):
        self.tic.set_current_limit(current_code(ma))

    def hold(self):
        self.current(self.cfg["hold_current_ma"])

    def homed(self):
        return not self.tic.get_misc_flags() & UNCERTAIN

    def mm(self):
        return self.tic.get_current_position() / self.per_mm

    def fault(self):
        """Plain description of what is wrong, or None."""
        status = self.tic.get_error_status()
        if status:
            return ", ".join(text for bit, text in enumerate(ERRORS) if status >> bit & 1)
        return None

    def homing_limit_s(self):
        speed = self.tic.settings.get_homing_speed_towards() / 10_000 / self.per_mm
        seconds = 1.2 * self.cfg["home_travel_mm"] / max(speed, 1e-6) + 5
        if seconds > MAX_HOMING_S:
            need = round(0.5 * self.per_mm * 10_000)
            raise StageError(f"{self.name}: homing speed is {speed:.3f} mm/s; set it to about {need} in the controller")
        return seconds


class Stage:
    """async with Stage(tic_x, tic_y, cfg) as stage: await stage.move_to(x, y)"""

    def __init__(self, tic_x, tic_y, cfg, log=print, poll=0.05):
        self.axes = [Axis(tic_x, "X", cfg), Axis(tic_y, "Y", cfg)]
        self.cfg, self.log, self.poll, self.moving = cfg, log, poll, False
        low, high, take_up = cfg["soft_min_mm"], cfg["soft_max_mm"], cfg["take_up_mm"]
        if not 0 < take_up < low < high < 25:
            raise ValueError("limits must satisfy 0 < take-up < soft min < soft max < 25 mm")

    async def __aenter__(self):
        for axis in self.axes:  # a killed program can leave them moving for a second and a half
            axis.tic.set_target_velocity(0)
        await self._standstill()
        for axis in self.axes:
            axis.start()
        self.alive = asyncio.create_task(self._keep_alive())
        await asyncio.sleep(self.poll)
        self.log(f"stage connected; homed: {self.homed()}")
        return self

    async def __aexit__(self, *exc):
        self.alive.cancel()
        with contextlib.suppress(asyncio.CancelledError, Exception):
            await self.alive
        if self.moving:
            self._stop()
        self.log("stage released, position kept unless a knob is turned or power is cut")

    async def _standstill(self, seconds=5):
        """Wait until the counts stay the same: the holding current is too weak for a moving motor."""
        end, last = time.monotonic() + seconds, None
        while (now := [axis.tic.get_current_position() for axis in self.axes]) != last:
            if time.monotonic() > end:
                raise StageError(f"a motor is still moving after {seconds} s; switch off the motor supply")
            last = now
            await asyncio.sleep(0.1)

    async def _keep_alive(self):
        """The Tic stops the motor if it hears nothing for 1 s, so a crash here stops the stage."""
        while True:
            for axis in self.axes:
                axis.tic.reset_command_timeout()
            await asyncio.sleep(0.3)

    def _stop(self):
        for axis in self.axes:
            with contextlib.suppress(Exception):  # one broken link must not keep the other moving
                axis.tic.halt_and_hold()
                axis.hold()
        self.moving = False
        self.log("stage stopped")

    def homed(self):
        return all(axis.homed() for axis in self.axes)

    def position(self):
        return tuple(axis.mm() for axis in self.axes)

    async def _wait(self, axes, done, seconds, at_switch=False):
        """Poll until done(axis) for all; any fault, switch or the time limit raises."""
        end = time.monotonic() + seconds
        while True:
            if self.alive.done():
                raise StageError(f"lost contact with a controller: {self.alive.exception()!r}")
            for axis in axes:
                flags, fault = axis.tic.get_misc_flags(), axis.fault()
                if fault:
                    raise StageError(f"{axis.name}: {fault}")
                if not at_switch and flags & (UNCERTAIN | FORWARD_LIMIT | REVERSE_LIMIT):
                    raise StageError(f"{axis.name}: limit switch or position lost (flags {flags:#x})")
            if all(done(axis) for axis in axes):
                return
            if time.monotonic() > end:
                raise StageError(f"stage did not arrive in {seconds:.0f} s")
            await asyncio.sleep(self.poll)

    @contextlib.contextmanager
    def _motion(self):
        """Full current while moving, low current after; stop on any error."""
        self.moving = True
        try:
            for axis in self.axes:
                axis.current(self.cfg["move_current_ma"])
            yield
            for axis in self.axes:
                axis.hold()
            self.moving = False
        except BaseException:
            self._stop()
            raise

    async def home(self):
        """One axis at a time to its switch at the retracted end, which becomes 0; ends at the soft minimum."""
        with self._motion():
            for axis in self.axes:
                seconds = axis.homing_limit_s()
                axis.tic.go_home(0)
                await asyncio.sleep(self.poll)
                await self._wait([axis], lambda a: not a.tic.get_misc_flags() & HOMING, seconds, True)
                if not axis.homed():
                    raise StageError(f"{axis.name}: homing ended without a position")
            await self._go((self.cfg["soft_min_mm"],) * 2, off_switch=True)
        self.log("stage homed")

    async def _go(self, targets, off_switch=False):
        steps = [round(mm * axis.per_mm) for mm, axis in zip(targets, self.axes)]
        far = max(abs(mm - now) for mm, now in zip(targets, self.position()))
        for axis, step in zip(self.axes, steps):
            axis.tic.set_target_position(step)
        goal = dict(zip(self.axes, steps))
        seconds = 5 + 2 * (far / self.cfg["speed_mm_s"] + self.cfg["speed_mm_s"] / self.cfg["accel_mm_s2"])
        await self._wait(self.axes, lambda a: a.tic.get_current_position() == goal[a], seconds, off_switch)

    async def move_to(self, x, y):
        """Go to x, y in mm, arriving upward on both axes; return the position reached."""
        low, high = self.cfg["soft_min_mm"], self.cfg["soft_max_mm"]
        if not (low <= x <= high and low <= y <= high):
            raise ValueError(f"target {x:.3f}, {y:.3f} mm is outside {low} to {high} mm")
        if not self.homed():
            raise StageError("home the stage first")
        now = self.position()
        down = [round(t * a.per_mm) < round(p * a.per_mm) for t, p, a in zip((x, y), now, self.axes)]
        with self._motion():
            if any(down):
                await self._go([t - self.cfg["take_up_mm"] if d else p for t, p, d in zip((x, y), now, down)])
            await self._go((x, y))
        await asyncio.sleep(self.cfg["settle_s"])
        self.log("stage at {:.4f}, {:.4f} mm".format(*self.position()))
        return self.position()


def connect(cfg, log=print):
    """Open the two real controllers by serial number, or their two axes on the single board."""
    if single_board():
        import one_board

        take_lock()
        return Stage(*one_board.motors({"x": cfg, "y": cfg}), cfg, log)
    from ticlib import TicUSB

    serials = cfg["serial_x"], cfg["serial_y"]
    if not all(serials) or serials[0] == serials[1]:
        raise SystemExit("Put the two controller serial numbers in config/stage.yaml; see: stage.py list")
    take_lock()
    return Stage(*(TicUSB(serial_number=str(s)) for s in serials), cfg, log)


async def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("command", choices=["list", "status", "home", "goto"])
    ap.add_argument("mm", nargs="*", type=float, help="X and Y for goto")
    args = ap.parse_args()
    if args.command == "list":
        import usb.core

        for device in usb.core.find(find_all=True, idVendor=0x1FFB):
            print(device.serial_number, device.product)
        return
    if args.command == "goto" and len(args.mm) != 2:
        ap.error("goto needs X and Y in mm")
    stage = connect(load("stage"))
    if args.command == "status":  # reads only
        for axis in stage.axes:
            print(f"{axis.name}: {axis.mm():.4f} mm, homed {axis.homed()}, fault: {axis.fault()}")
        return
    async with stage:
        await (stage.home() if args.command == "home" else stage.move_to(*args.mm))


if __name__ == "__main__":
    run_command(main)
