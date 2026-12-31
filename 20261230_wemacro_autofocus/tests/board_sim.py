"""The board firmware compiled for this Mac, behind a pretend USB port, with time that only passes when it is used.

The axis, driver and protocol code is the one that goes on the chip; motors, switches and driver chips are made up in
firmware/sim/sim_board.c. main.c, the hardware layer, is not part of this."""

import asyncio
import ctypes
import functools
import pathlib
import selectors
import subprocess
import tempfile
import types

import one_board as ob

FIRMWARE = pathlib.Path(__file__).parent.parent / "firmware"
OHMS = {"skr_pico": 110, "own_board": 220}  # sense resistors in milliohm
OPEN, HIGH, UNCLEAR = range(3)  # what the chip reads on GPIO 22
NOWHERE = 1e12


@functools.cache
def compiled():
    out = pathlib.Path(tempfile.mkdtemp(prefix="board_sim_")) / "board.so"
    sources = [str(FIRMWARE / f) for f in ("axis.c", "motors.c", "protocol.c", "sim/sim_board.c")]
    flags = ["-std=c11", "-O2", "-Wall", "-Wextra", "-Werror", "-fsanitize=undefined", "-fno-sanitize-recover=all"]
    subprocess.run(["clang", *flags, "-shared", "-fPIC", *sources, "-o", str(out)], check=True)
    lib = ctypes.CDLL(str(out))
    lib.sim_axis.argtypes = [ctypes.c_int] + [ctypes.c_double] * 5
    lib.sim_push.argtypes = [ctypes.c_int, ctypes.c_double]
    lib.sim_differential.argtypes = [ctypes.c_int, ctypes.c_double]
    lib.sim_ticks.restype = ctypes.c_uint32
    lib.sim_run.argtypes = [ctypes.c_double]
    lib.sim_shaft.restype = lib.sim_milliamps.restype = ctypes.c_double
    lib.sim_register.restype = ctypes.c_uint32
    return lib


class SimBoard:
    """Also the serial port: write() and readline(). A command and its answer take 1 ms."""

    def __init__(self, name="skr_pico", mark=None):
        self.name, self.lib, self.lines = name, compiled(), []
        self.plugged, self.damage, self.lose = True, 0, 0
        mark = (HIGH if name == "own_board" else OPEN) if mark is None else mark
        self.lib.sim_new(OHMS[name], mark)
        for axis in range(4):
            self.place(axis, 5000)
        self.run(0.3)

    def place(self, axis, shaft, reverse_at=0, forward_at=NOWHERE, turn=0, notch=0):
        """Shaft position and switches in 1/8 steps. turn, notch: a home notch that reads as pressed once per turn."""
        self.lib.sim_axis(axis, shaft, reverse_at, forward_at, turn, notch)

    def run(self, seconds):
        self.lib.sim_run(seconds * 1000)

    @property
    def now(self):
        return self.lib.sim_ticks() / 40_000

    def shaft(self, axis):
        return self.lib.sim_shaft(axis)

    def raw(self, data):
        out = ctypes.create_string_buffer(4096)
        self.lib.sim_send(data, len(data), out, len(out))
        return out.value

    def write(self, data):
        if not self.plugged:
            raise OSError("unplugged")
        self.run(0.001)
        if self.damage:  # one flipped bit on the way to the board
            self.damage -= 1
            data = data[:3] + bytes([data[3] ^ 1]) + data[4:]
        answers = self.raw(data).splitlines(keepends=True)
        if self.lose:
            self.lose, answers = self.lose - 1, []
        self.lines += answers

    def readline(self):
        if not self.plugged:
            raise OSError("unplugged")
        if self.lines:
            return self.lines.pop(0)
        self.run(0.05)
        return b""

    def monotonic(self):
        return self.now


class _Selector(selectors.DefaultSelector):
    def __init__(self, board):
        super().__init__()
        self.board = board

    def select(self, timeout=None):
        if timeout and timeout > 0:
            self.board.run(timeout)
            timeout = 0
        return super().select(timeout)


class Loop(asyncio.SelectorEventLoop):
    """asyncio whose sleeps move the simulated time of the board."""

    def __init__(self, board):
        super().__init__(_Selector(board))
        self.board = board

    def time(self):
        return self.board.now


def play(board, monkeypatch, coroutine):
    """Run a coroutine in simulated time; time.monotonic in our programs follows."""
    import stage
    import stand

    clock = types.SimpleNamespace(monotonic=board.monotonic, sleep=board.run)
    for module in (ob, stage, stand):
        monkeypatch.setattr(module, "time", clock)
    loop = Loop(board)
    try:
        return loop.run_until_complete(coroutine)
    finally:
        loop.close()
