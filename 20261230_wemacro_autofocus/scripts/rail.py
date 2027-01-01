"""WeMacro rail over Bluetooth (HC-08), with a hard travel limit around the start.

Message format read from the WeMacroMac source (see DevLog-000); code written anew.
Never triggers the shutter.
"""

import asyncio
import json
import pathlib
import time

from bleak import BleakClient, BleakScanner

SERIAL = "0000ffe1-0000-1000-8000-00805f9b34fb"
PULSES_PER_UM = 6.4
FORWARD, BACK, STOP, SPEED, BEEP = 0x40, 0x41, 0x20, 0x80, 0x12
DONE = {0xF5, 0xF6}
POSITION = pathlib.Path(__file__).resolve().parent.parent / "logs" / "rail_position.json"


def last_position() -> int:
    """Pulses from the zero of the scene, where the last run left the rail."""
    if not POSITION.exists():
        return 0
    saved = json.loads(POSITION.read_text())
    if saved["moving"]:
        raise RuntimeError("the last rail move was cut off, so its position is not known: check the view, then --zero-here")
    return saved["pulses"]


def save_position(pulses: int, moving=False):
    POSITION.parent.mkdir(exist_ok=True)
    POSITION.write_text(json.dumps({"pulses": pulses, "moving": moving}))


def starts_low(low, high, at) -> bool:
    """A pass over low..high begins at the end nearest to the rail, so no travel is wasted."""
    return abs(at - low) <= abs(at - high)


def crc(data: bytes) -> int:
    value = 0xFFFF
    for byte in data:
        value ^= byte
        for _ in range(8):
            value = (value >> 1) ^ 0xA001 if value & 1 else value >> 1
    return value


def message(command: int, mode: int = 0, pulses: int = 0) -> bytes:
    body = bytes([0xA5, 0x5A, command, mode, 0, 0, 0]) + pulses.to_bytes(3, "big")
    return body + crc(body).to_bytes(2, "little")


class Rail:
    """Positions in pulses from where the rail was when connected.

    With `go_on`, from the zero of the scene instead: the rail may then stay where a run ends.
    """

    def __init__(self, limit_um: float, log=print, go_on=False):
        self.limit = round(limit_um * PULSES_PER_UM)
        self.log, self.pos, self.rx, self.reply = log, 0, bytearray(), asyncio.Event()
        self.replies, self.go_on, self.zero = True, go_on, 0

    async def __aenter__(self):
        if self.go_on:
            self.pos = last_position()
        elif POSITION.exists():  # this run counts from here; the scene still counts from its zero
            self.zero = json.loads(POSITION.read_text())["pulses"]
        device = await BleakScanner.find_device_by_filter(
            lambda d, a: (a.local_name or d.name or "").strip().upper() == "HC-08", timeout=20
        )
        if device is None:
            raise RuntimeError("HC-08 not found: is it on, and is the phone app closed?")
        self.client = BleakClient(device, timeout=15)
        await self.client.connect()
        await self.client.start_notify(SERIAL, self._received)
        self.log("rail connected")
        return self

    async def __aexit__(self, *exc):
        if exc[0] is not None:
            await self._send(message(STOP))
            self.log("rail stop sent")
        await self.client.disconnect()
        self.log("rail disconnected")

    def _received(self, _, data):
        self.log(f"rail reply {bytes(data).hex(' ')}")
        self.rx += data
        while (i := self.rx.find(b"\x5a\xa5")) >= 0 and len(self.rx) > i + 2:
            if self.rx[i + 2] in DONE:
                self.reply.set()
            del self.rx[: i + 3]

    async def _send(self, data: bytes):
        await self.client.write_gatt_char(SERIAL, data, response=False)

    async def beep(self):
        await self._send(message(BEEP))

    async def slow(self):
        await self._send(message(SPEED, 0, 64))
        await asyncio.sleep(0.3)

    async def move_to(self, target: int, settle: float = 0.3):
        delta = target - self.pos
        if abs(target) > self.limit:
            raise ValueError(f"target {target / PULSES_PER_UM:.0f} um is outside the travel limit")
        if delta == 0:
            return
        self.reply.clear()
        start = time.monotonic()
        save_position(self.zero + self.pos, moving=True)
        await self._send(message(FORWARD if delta > 0 else BACK, 0, abs(delta)))
        travel_s = abs(delta) / 640  # twice the time measured in slow mode (0.2 mm/s)
        if self.replies:
            try:
                await asyncio.wait_for(self.reply.wait(), 3 + 2 * travel_s)
            except TimeoutError:
                self.replies = False
                self.log("no 'move done' reply from the rail; waiting by time from here on")
        else:
            await asyncio.sleep(0.4 + 1.5 * travel_s)
        self.pos = target
        save_position(self.zero + target)
        self.log(f"at {target / PULSES_PER_UM:+.1f} um after {time.monotonic() - start:.2f} s")
        await asyncio.sleep(settle)
