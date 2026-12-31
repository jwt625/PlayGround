"""One controller board for all four motors (four TMC2209 and an RP2040: SKR Pico or our own), in place of four Tics.

Each Motor answers the calls that stage.py and stand.py make on a Tic (ticlib), so their moves and checks stay the same.
Chosen in config/stage.yaml, section `controller`. The lines on the USB port are described in firmware/protocol.h.
Not yet run on real hardware.

For the first tests on the bench, without stage.py:
  uv run --no-project --with pyserial --with pyyaml python scripts/one_board.py list | status | watch
  ... one_board.py turn AXIS STEPS [--speed STEPS_PER_S] [--ma RMS]     axis x, y, tilt or turn; 1600 steps = one turn
"""

import argparse
import math
import time

import stage as xy

PROTOCOL = 1
AXES = {"x": "x", "y": "y", "tilt": "t", "turn": "r"}  # our names, names on the board
RP2040 = 0x2E8A  # USB maker number of Raspberry Pi
ANSWER_S = 0.4
STEP_CODE = 3  # 1/8 step, the only one the firmware uses
DIRECTIONS = ("normal", "reversed")
_boards = {}  # open boards by serial number: stage and stand share one


class BoardError(xy.StageError):
    """The board refused a command, or did not answer."""


def crc8(data):
    crc = 0
    for byte in data:
        for bit in range(8):
            crc = (crc << 1 ^ (7 if (crc >> 7 ^ byte >> bit) & 1 else 0)) & 0xFF
    return crc


def rms(ma):
    """The Tic limits the peak of the coil current, the TMC2209 is set in RMS (DevLog-009 section 2)."""
    return round(ma / math.sqrt(2))


class Board:
    """Sends one line and waits for the answer with the same number. `port` is a pyserial port."""

    def __init__(self, port, name, log=print):
        self.port, self.number, self.name = port, 0, name
        found, version = self.ask("hello")
        if version != str(PROTOCOL):
            raise BoardError(f"the firmware speaks version {version}, this program {PROTOCOL}")
        if found == "unclear":
            log(
                "The mark of the motor board is unclear: motor current is set for the SKR Pico, about half on our own board"
            )
        elif found != name:
            raise BoardError(
                f"the board says it is {found}, config/stage.yaml says {name}: a mix-up can nearly double the motor current. "
                "On an SKR Pico take the jumper off the probe block (P21) and restart the board"
            )

    def ask(self, *words):
        self.number = self.number % 65535 + 1
        text = " ".join(map(str, (self.number, *words)))
        try:  # the leading line end closes whatever half line a broken session left behind
            self.port.write(f"\n{text}*{crc8(text.encode()):02X}\n".encode())
            end = time.monotonic() + ANSWER_S
            while time.monotonic() < end:
                answer = self._read(self.port.readline())
                if answer and answer[0] == str(self.number):
                    if answer[1:2] == ["ok"]:
                        return answer[2:]
                    raise BoardError(f"refused '{' '.join(map(str, words))}': {' '.join(answer[2:])}")
        except OSError as e:  # includes pyserial's own errors
            raise BoardError(f"lost the USB connection to the motor board: {e}") from e
        raise BoardError(f"no answer from the motor board to '{words[0]}'")

    @staticmethod
    def _read(raw):
        """Words of an undamaged line, else None."""
        text, star, check = raw.decode("ascii", "replace").strip().rpartition("*")
        return text.split() if star and check == f"{crc8(text.encode()):02X}" else None


class Settings:
    """What a Tic keeps in its memory; here from the config, the switches from the board's fixed wiring."""

    def __init__(self, motor):
        self.motor = motor

    def get_control_mode(self):
        return 0

    def get_homing_speed_towards(self):
        return self.motor.toward

    def get_homing_speed_away(self):
        return self.motor.away

    def __getattr__(self, name):
        pin, found, side = name.removeprefix("get_").partition("_limit_switch_")
        if not found:
            raise AttributeError(name)
        fitted = {"reverse": "tx", "forward": "rx" if self.motor.axis in "xy" else None}
        return lambda: pin == fitted[side]


class Motor:
    """One axis of the board with the calls of ticlib. Speeds and ramps in the units of the Tic."""

    def __init__(self, board, name, direction, toward, away, away_most):
        self.board, self.name, self.axis = board, name, AXES[name]
        self.direction, self.reversed = direction, direction == "reversed"
        self.toward, self.away, self.away_most = toward, away, away_most  # steps/s x 10000, twice, and steps
        self.settings, self.ramps = Settings(self), {}

    def _do(self, command, *values):
        return self.board.ask(command, self.axis, *values)

    def _status(self):
        return [int(v) for v in self._do("status")]

    def get_current_position(self):
        return self._status()[0]

    def get_misc_flags(self):
        return self._status()[1]

    def get_error_status(self):
        return self._status()[2]

    def get_step_mode(self):
        return STEP_CODE

    def set_step_mode(self, code):
        if code != STEP_CODE:
            raise BoardError("this board runs at 8 microsteps only")

    def set_max_speed(self, value):
        self._do("speed", value)

    def set_max_acceleration(self, value):
        self.ramps["up"] = value
        self._send_ramps()

    def set_max_deceleration(self, value):
        self.ramps["down"] = value
        self._send_ramps()

    def _send_ramps(self):
        up, down = (self.ramps.get(k) or next(iter(self.ramps.values())) for k in ("up", "down"))
        self._do("ramps", up, down)

    def set_current_limit(self, code):
        self._do("current", rms(xy.T500_MA[code]))

    def energize(self):
        self._do("energize", int(self.reversed), self.board.name)

    def deenergize(self):
        self._do("off")

    def exit_safe_start(self):
        self._do("start")

    def reset_command_timeout(self):
        self._do("alive")

    def set_target_velocity(self, value):
        if value:
            raise BoardError("this board only takes target positions")
        self._do("brake")

    def set_target_position(self, position):
        self._do("go", position)

    def go_home(self, direction):
        if self.direction not in DIRECTIONS:
            raise BoardError(
                f"{self.name} will not home before its direction was checked by hand (DevLog-011, bench part 5): "
                "write normal or reversed into config/stage.yaml, controller, direction"
            )
        self._do("home", 1 if direction else -1, self.toward, self.away, self.away_most)

    def halt_and_hold(self):
        self._do("halt")


def ports():
    from serial.tools import list_ports

    return [p for p in list_ports.comports() if p.vid == RP2040]


def open_board(cfg):
    serial_number = str(cfg["serial"] or "")
    if not serial_number:
        raise SystemExit("Put the serial number of the board in config/stage.yaml, controller; see: one_board.py list")
    if serial_number not in _boards:
        import serial

        found = [p.device for p in ports() if p.serial_number == serial_number]
        if not found:
            raise SystemExit(f"Motor board {serial_number} is not connected; see: one_board.py list")
        port = serial.Serial(found[0], timeout=0.05, write_timeout=ANSWER_S, exclusive=True)
        _boards[serial_number] = Board(port, cfg["board"])
    return _boards[serial_number]


def check_directions(cfg):
    if set(cfg["direction"]) != set(AXES) or not set(cfg["direction"].values()) <= {None, *DIRECTIONS}:
        raise SystemExit(
            "config/stage.yaml, controller, direction: one of null, normal, reversed for x, y, tilt and turn"
        )


def motors(axes, cfg=None, board=None):
    """One Motor per entry of axes: {name: settings as in stage.Axis}. Homing speeds per mm or degree from `controller`."""
    cfg = cfg or xy.load("controller")
    check_directions(cfg)
    board, out = board or open_board(cfg), []
    for name, axis in axes.items():
        per_unit = axis["motor_steps"] * axis["microsteps"] * axis["gear_ratio"] / axis["thimble_mm_per_turn"]
        toward, away = (round(cfg[k][name] * per_unit * 10_000) for k in ("home_toward", "home_away"))
        out.append(
            Motor(board, name, cfg["direction"][name], toward, away, round(cfg["home_release"][name] * per_unit))
        )
    return out


def describe(motor, name):
    position, flags, errors = motor._status()
    words = [t for bit, t in ((4, "forward switch"), (8, "reverse switch"), (16, "homing")) if flags & bit]
    words += [text for bit, text in enumerate(xy.ERRORS) if errors >> bit & 1]
    return f"{name:5}{position:10}  {'uncertain' if flags & 2 else 'homed':10}{', '.join(words)}"


def bench_turn(motor, steps, speed, ma):
    """Turn a bare motor by a number of steps from where it is. No limits: nothing may be mounted on it."""
    motor.set_target_velocity(0)
    last = None
    while (now := motor.get_current_position()) != last:  # left moving by a program that was killed
        last = now
        time.sleep(0.1)
    motor.set_max_speed(speed * 10_000)
    motor.set_max_acceleration(speed * 200)  # full speed after 0.5 s
    motor.set_max_deceleration(speed * 200)
    motor._do("current", ma)
    motor.energize()
    motor.exit_safe_start()
    goal = motor.get_current_position() + steps
    motor.set_target_position(goal)
    try:
        while True:
            motor.reset_command_timeout()
            position, flags, errors = motor._status()
            if errors or position == goal or flags & (4 if steps > 0 else 8):
                break
            time.sleep(0.05)
    except BaseException:
        motor.halt_and_hold()
        raise
    time.sleep(0.5)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("command", choices=["list", "status", "watch", "turn"])
    ap.add_argument("axis", nargs="?", choices=list(AXES))
    ap.add_argument("steps", nargs="?", type=int)
    ap.add_argument("--speed", type=int, default=400, help="steps per second")
    ap.add_argument("--ma", type=int, default=123, help="RMS current; 123 is the holding current, 448 stage and tilt")
    args = ap.parse_args()
    if args.command == "list":
        for p in ports():
            print(p.serial_number, p.device, p.product)
        return
    if args.command == "turn" and not args.steps:
        ap.error("turn needs an axis and a number of steps")
    cfg = xy.load("controller")
    check_directions(cfg)
    xy.take_lock()
    board = open_board(cfg)
    each = {name: Motor(board, name, cfg["direction"][name], 0, 0, 0) for name in AXES}
    if args.command == "turn":
        bench_turn(each[args.axis], args.steps, args.speed, args.ma)
    while True:
        print("\n".join(describe(m, name) for name, m in each.items()), flush=True)
        if args.command != "watch":
            return
        time.sleep(0.5)
        print()


if __name__ == "__main__":
    main()
