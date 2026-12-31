"""Simulated camera shutter and Tic stage controller. Nothing here touches real hardware."""

import struct
import time

import camera_link as cl
import shutter as sh
from test_camera_link import FakeCamera

CARD = 2


def prop(code, value):
    return struct.pack("<IIII", 16, 0xC189, code, value)


def options(code, values):
    return struct.pack(f"<IIIII{len(values)}I", 20 + 4 * len(values), 0xC18A, code, 3, len(values), *values)


def added(handle, name, size, form=0x3801):
    body = struct.pack("<IIHHIIIII", handle, 0x20001, form, 0, 0, 0, size, 0, 0) + name.encode() + b"\0"
    body += bytes(-len(body) % 4)
    return struct.pack("<II", 8 + len(body), 0xC181) + body


class ShootingCamera(FakeCamera):
    """Shutter modes: normal, busy, reject, no_event, drop, stuck, late_raw, folder."""

    def __init__(self, shutter="normal", expose=None, **props):
        self.shutter, self.expose = shutter, expose or (lambda name: b"picture " * 200_000)
        self.props = {sh.SHUTTER: 0x68, sh.MODE: 3, sh.DRIVE: 0, sh.SHOTS_FREE: 900, sh.DESTINATION: CARD} | props
        self.files, self.queue, self.pressed, self.held = {}, [], [], False
        self.reads, self.bad_reads, self.names = 0, set(), {}
        super().__init__(b"", "normal")

    def events(self):
        self.props[sh.DESTINATION] = self.sets.get(sh.DESTINATION, self.props[sh.DESTINATION])
        out = b"".join(prop(c, v) for c, v in self.props.items()) + options(sh.DESTINATION, [CARD, sh.HOST])
        out += b"".join(self.queue)
        self.queue = []
        return out

    def other(self, code, params):
        if code == sh.PRESS:
            self.pressed.append(params)
            if self.shutter == "drop":
                raise ConnectionError
            if self.shutter in ("busy", "refuse"):
                return {"busy": sh.BUSY, "refuse": 0xA005}[self.shutter], None
            self.held = True
        elif code == sh.RELEASE:
            if self.shutter == "stuck":
                return 0xA005, None
            if self.held and self.shutter != "no_event":
                self.save()
            self.held = False
        elif code == sh.FILE_INFO:
            handle = params[0]
            if handle not in self.files:
                return 0x2009, None
            name = self.names.get(handle, f"IMG_{handle:04d}.JPG")
            info = struct.pack("<IHHI", 0x20001, 0x3801, 0, len(self.files[handle])) + bytes(40)
            return cl.OK, info + bytes([len(name) + 1]) + (name + "\0").encode("utf-16le")
        elif code == sh.READ_PART:
            handle, start, size = params
            self.reads += 1
            if self.reads in self.bad_reads:
                return 0x2002, None
            return cl.OK, self.files[handle][start : start + size]
        return cl.OK, None

    def save(self):
        handle = len(self.files) + 1
        name = f"IMG_{handle:04d}"
        self.files[handle] = data = self.expose(name + ".JPG")
        self.queue.append(prop(0xC18B, 1)[:4] + struct.pack("<II", 0xC18B, 0) + bytes(4))
        if self.shutter == "folder" and handle == 1:
            self.queue.append(added(99, "100CANON", 0, sh.FOLDER))
        self.queue.append(added(handle, name + ".JPG", len(data)))
        if self.shutter == "late_raw" and handle == 1:
            self.late = added(500, name + ".CR2", 1)


class Stored:
    """Settings kept in the Tic."""

    def __init__(self, tic):
        self.tic, self.mode, self.homing_speed = tic, 0, 24_000_000
        self.pin, self.forward_pin = "tx", "rx"

    def get_control_mode(self):
        return self.mode

    def get_homing_speed_towards(self):
        return self.homing_speed

    def __getattr__(self, name):
        if name.endswith("_limit_switch_reverse"):
            return lambda: name == f"get_{self.pin}_limit_switch_reverse"
        if name.endswith("_limit_switch_forward"):
            return lambda: name == f"get_{self.forward_pin}_limit_switch_forward"
        raise AttributeError(name)


class SimTic:
    """Moves a little every time its flags are read. `table` is where the load really is, in microsteps."""

    def __init__(self, at=30_000, lash=300, stride=5000):
        self.settings = Stored(self)
        self.motor, self.zero, self.lash, self.stride = at, 0, lash, stride  # motor counts from the switch
        self.table, self.target, self.homing = at, None, None
        self.uncertain, self.off, self.safe, self.error, self.stuck = True, True, True, 0, False
        self.step_mode, self.ma_code, self.heard, self.timeout = 0, 0, time.monotonic(), 1.0
        self.history, self.currents = [], []

    # commands
    def _hear(self):
        self.heard = time.monotonic()

    def set_target_velocity(self, v):
        assert v == 0
        self.target = None
        self._hear()

    def set_target_position(self, p):
        self.target, self.homing = p, None
        self.history.append(p)
        self._hear()

    def set_step_mode(self, m):
        self.step_mode = m

    def set_max_speed(self, v):
        assert 0 < v <= 500_000_000

    def set_max_acceleration(self, v):
        assert 100 <= v <= 0x7FFFFFFF

    set_max_deceleration = set_max_acceleration

    def set_current_limit(self, code):
        assert 0 <= code <= 32
        self.ma_code = code
        self.currents.append(code)

    def energize(self):
        self.off = False

    def exit_safe_start(self):
        self.safe = False
        self._hear()

    def reset_command_timeout(self):
        self._hear()

    def halt_and_hold(self):
        self.target, self.homing, self.uncertain = None, None, True

    def go_home(self, direction):
        assert direction == 0
        self.homing, self.uncertain = "towards", True
        self._hear()

    # variables
    def get_step_mode(self):
        return self.step_mode

    def get_error_status(self):
        late = time.monotonic() - self.heard > self.timeout
        return self.error | (1 if self.off else 0) | (64 if late else 0) | (128 if self.safe else 0)

    def get_current_position(self):
        return self.motor - self.zero

    def _drive(self, goal, stride):
        self.motor += max(-stride, min(stride, goal - self.motor))
        self.table = max(self.table, self.motor - self.lash) if self.motor > self.table else min(self.table, self.motor)

    def get_misc_flags(self):
        if self.get_error_status() == 0 and not self.stuck:
            if self.homing == "towards":
                self._drive(-1, self.stride)
                self.homing = "away" if self.motor < 0 else "towards"
            elif self.homing == "away":
                self._drive(0, 1)
                self.zero, self.homing, self.uncertain = self.motor, None, False
            elif self.target is not None:
                self._drive(self.target + self.zero, self.stride)
        return 2 * self.uncertain + 8 * (self.motor < 0) + 16 * (self.homing is not None)


class SimStandTic(SimTic):
    """Stand axis: one switch on the `side` it homes to, and optionally a home notch once per turn.

    Motor counts from the switch edge, 0 = released; it switches on `differential` counts further in. Driving into the switch halts and loses the position,
    as in the Tic guide 5.4; driving away from it works while it is on."""

    def __init__(self, at=1000, lash=6, stride=200, side="reverse", full_turn=None, notch=40, differential=25):
        super().__init__(at, lash, stride)
        self.sign, self.full_turn, self.notch = 1 if side == "reverse" else -1, full_turn, notch
        self.settings.pin, self.settings.forward_pin = ("tx", "") if side == "reverse" else ("", "tx")
        self.settings.homing_speed = 5_000_000
        self.settings.get_homing_speed_away = lambda: self.away
        self.away = 100_000
        self.passed, self.differential, self.pressed = [], differential, False

    def slip(self, steps):
        """Lose steps: the shaft is `steps` further along than the controller counts."""
        self.motor, self.table, self.zero = self.motor + steps, self.table + steps, self.zero + steps

    def go_home(self, direction):
        assert direction == (0 if self.sign > 0 else 1)
        self.homing, self.uncertain, self.target = "towards", True, None
        self._hear()

    def on_switch(self):
        depth = -self.motor * self.sign
        if self.full_turn:
            depth %= self.full_turn
            depth = depth if depth <= self.notch else 0
        self.pressed = depth > self.differential or (depth > 0 and self.pressed)
        return self.pressed

    def _step(self, goal, stride):
        """Count by count, so that the switch is seen; False if it stopped the motor."""
        for _ in range(min(stride, abs(goal - self.motor))):
            way = 1 if goal > self.motor else -1
            if self.on_switch() and way == -self.sign:
                return False
            self._drive(goal, 1)
        return not (self.on_switch() and goal != self.motor and (goal - self.motor) * self.sign < 0)

    def get_misc_flags(self):
        if self.get_error_status() == 0 and not self.stuck:
            if self.homing == "towards":
                if not self._step(self.motor - self.sign * 10 * self.stride, self.stride):
                    self.homing = "away"
            elif self.homing == "away":
                self._drive(self.motor + self.sign, 1)
                if not self.on_switch():
                    self.zero, self.homing, self.uncertain = self.motor, None, False
            elif self.target is not None and not self._step(self.target + self.zero, self.stride):
                self.target, self.uncertain = None, True
        self.passed.append(self.motor - self.zero)
        limit = (8 if self.sign > 0 else 4) * self.on_switch()
        return 2 * self.uncertain + limit + 16 * (self.homing is not None)
