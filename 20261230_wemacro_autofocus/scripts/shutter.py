"""Remote shutter for camera_link: one picture per request, saved on the camera's card.

Codes read from libgphoto2 camlibs/ptp2 (see DevLog-005); code written anew. A picture
counts only when the camera's own event reports a new file. The button is pressed once
per request and always released; nothing is retried.
"""

import collections
import queue
import struct
import threading
import time

OK, BUSY = 0x2001, 0x2019
PRESS, RELEASE, KEEP_ON, READ_PART = 0x9128, 0x9129, 0x911D, 0x101B
FILE_INFO = 0x1008
BOTH, NO_AUTOFOCUS = 3, 1  # half and full press in one go, lens focus not used
SHUTTER, MODE, DRIVE, SHOTS_FREE, DESTINATION = 0xD102, 0xD105, 0xD106, 0xD11B, 0xD11C
HOST = 4  # destination value for "computer"; the other listed value is the card
FOLDER = 0x3001
MODES = {0: "P", 1: "Tv", 2: "Av", 3: "M"}
SINGLE = {0x00: "single", 0x06: "single silent", 0x13: "single silent"}
MAX_EXPOSURE_S = 10
EVENT_S = 15  # wait for the new file, on top of the exposure
START_S = 5  # a request not started by then is dropped
MAX_ALLOWED = 5000
READ_BYTES = 1 << 20
REASONS = {
    BUSY: "camera is busy",
    0x2005: "camera does not support the command in this state",
    0x200C: "card is full",
    0x2013: "no card",
    0xA005: "camera refused",
    0xA101: "battery is low",
    0xA102: "camera is not ready",
}

Added = collections.namedtuple("Added", "handle format size name")


class Refused(Exception):
    """No picture was requested from the camera."""


def explain(rc):
    return f"{REASONS.get(rc, 'camera error')} ({rc:#06x})"


def parse_added(event):
    """New-file event (0xC181, 0xC1A7) to Added, or None for folders and short data."""
    kind = struct.unpack_from("<I", event, 4)[0]
    start = 0x2C if kind == 0xC1A7 else 0x28
    if len(event) <= start:
        return None
    handle, _, form = struct.unpack_from("<IIH", event, 8)
    size = struct.unpack_from("<I", event, 0x1C)[0]
    name = event[start:].split(b"\0")[0].decode("ascii", "replace")
    return None if form == FOLDER else Added(handle, form, size, name)


def stem(name):
    return name.rsplit(".", 1)[0]


def exposure_s(code):
    return 2 ** (-(code - 0x38) / 8)


def check(props):
    """Return the exposure time, or raise Refused if the settings are unsafe."""
    code, mode, drive = props.get(SHUTTER), props.get(MODE), props.get(DRIVE)
    if mode not in MODES:
        raise Refused(f"camera mode is {mode}; turn the dial to M")
    if code is None or not 0x10 <= code <= 0xA0:
        raise Refused(f"shutter speed is bulb or unknown ({code})")
    if exposure_s(code) > MAX_EXPOSURE_S:
        raise Refused(f"exposure of {exposure_s(code):.0f} s is over the {MAX_EXPOSURE_S} s limit")
    if drive is not None and drive not in SINGLE:
        raise Refused(f"drive mode {drive} is not single shooting (timer or continuous)")
    if DESTINATION not in props:
        raise Refused("camera did not report where pictures are saved")
    if props.get(SHOTS_FREE) == 0 and props[DESTINATION] != HOST:
        raise Refused("no space on the card, or no card")
    return exposure_s(code)


def report(link):
    """What the camera last reported, for the /shutter page. Sends nothing."""
    try:
        verdict = f"ready, exposure {check(link.props):.4g} s"
    except Refused as e:
        verdict = f"would refuse: {e}"
    names = {"mode": MODE, "shutter": SHUTTER, "drive": DRIVE, "free_shots": SHOTS_FREE, "destination": DESTINATION}
    values = {n: {"value": link.props.get(p), "options": link.options.get(p, [])} for n, p in names.items()}
    return {"verdict": verdict} | values


def use_card(link, log):
    """Send pictures to the card if the camera is set to the computer."""
    if link.props[DESTINATION] != HOST:
        return
    card = next((v for v in link.options.get(DESTINATION, []) if v != HOST), None)
    if card is None:
        raise Refused("camera offers no card to save to")
    rc = link.set_prop(DESTINATION, card)
    log(f"save pictures to the card (value {card}): {rc:#06x}")
    end = time.time() + 2
    while rc == OK and time.time() < end:
        link.poll_events()
        if link.props[DESTINATION] == card:
            return
        time.sleep(0.05)
    raise Refused("camera did not switch to saving on the card")


def wait_idle(link, seconds=5):
    end = time.time() + seconds
    while True:
        link.poll_events()
        if not link.capturing:
            return
        if time.time() > end:
            raise Refused("camera is still working on the previous picture")
        time.sleep(0.1)


def read_file(link, item):
    """Read one file from the camera in 1 MB parts; (data, None) or (None, reason)."""
    data = bytearray()
    while len(data) < item.size:
        rc, part = link.call(READ_PART, item.handle, len(data), min(READ_BYTES, item.size - len(data)))
        if rc != OK or not part:
            return None, f"download failed: {explain(rc)}; the picture is on the card"
        data += part
    return bytes(data), None


def same_file(link, item):
    """Whether the camera still has this name and size under the handle (standard PTP GetObjectInfo)."""
    rc, info = link.call(FILE_INFO, item.handle)
    if rc != OK or len(info) < 53:
        return f"camera does not know the file any more: {explain(rc)}"
    size, count = struct.unpack_from("<I", info, 8)[0], info[52]
    name = info[53 : 53 + 2 * count].decode("utf-16le", "replace").rstrip("\0")
    return None if (name, size) == (item.name, item.size) else f"the camera now has {name} in its place"


def download(link, item, folder):
    data, problem = read_file(link, item)
    if problem:
        return None, problem
    path = folder / item.name.replace("/", "_")
    if path.exists():
        return None, f"{path.name} already exists here; not overwritten"
    part = path.with_name(path.name + ".part")
    part.write_bytes(data)
    part.replace(path)
    return str(path), "downloaded"


def shoot(link, last, log):
    """Take one picture. Return (result, new file or None)."""
    wait_idle(link)
    seconds = check(link.props)
    use_card(link, log)
    check(link.props)  # free space now refers to the card
    late = [a.name for a in link.added]
    if late:
        log(f"files reported before this shot: {late}")
        last = {stem(n) for n in late} | last
    link.added.clear()
    link.call(KEEP_ON)
    begin = time.time()
    rc = link.call(PRESS, BOTH, NO_AUTOFOCUS)[0]
    off = link.call(RELEASE, BOTH)[0]
    log(f"press {rc:#06x}, release {off:#06x}")
    if rc != OK:
        return {"ok": False, "busy": rc == BUSY, "message": f"no picture: {explain(rc)}"}, None
    if off != OK:
        message = f"release failed: {explain(off)}; the shutter may still be held. Switch the camera off and on"
        return {"ok": False, "stuck": True, "message": message}, None
    end = begin + seconds + EVENT_S
    while time.time() < end:
        link.poll_events()
        new = [a for a in link.added if stem(a.name) not in last]
        if new:
            more = time.time() + 1  # RAW first, then the JPEG of the same picture
            while len(new) == 1 and new[0].name.upper().endswith(".CR2") and time.time() < more:
                time.sleep(0.05)
                link.poll_events()
                new = [a for a in link.added if stem(a.name) not in last]
            link.added.clear()
            result = {"ok": True, "file": new[0].name, "handle": new[0].handle, "size": new[0].size}
            result |= {"seconds": round(time.time() - begin, 2)}
            result["files"] = [{"name": a.name, "handle": a.handle, "size": a.size} for a in new]
            return result | {"message": f"picture taken: {', '.join(a.name for a in new)}"}, new[0]
        time.sleep(0.05)
    message = f"camera accepted the command but reported no new file in {time.time() - begin:.0f} s"
    return {"ok": False, "message": message + "; check the card, mirror lockup and self-timer"}, None


class Shot:
    """One request, handed from the web page to the program loop."""

    phase = "taking a picture"
    broken = "connection failed during the shot; it is unknown whether a picture was taken"

    def __init__(self, shutter, save, mirror_up=False):
        self.shutter, self.save, self.mirror_up = shutter, save, mirror_up
        self.expires, self.done, self.started = time.time() + START_S, queue.Queue(), threading.Event()

    def run(self, link, state, live):
        with self.shutter.lock:
            if time.time() > self.expires:
                return
            self.started.set()
        phase, state.phase = state.phase, self.phase
        try:
            self.done.put(self.work(link, state, live))
        except (OSError, struct.error, IndexError) as e:
            message = f"{self.broken}: {e!r}"
            state.log(message)
            self.done.put({"ok": False, "message": message})
            raise
        state.phase = phase

    def work(self, link, state, live):
        return self.shutter.take(link, state, live, self.save, self.mirror_up)


class Read(Shot):
    """Read one file again from the card. Takes no picture."""

    phase, broken = "reading a picture", "connection failed while reading; the picture is on the card"

    def __init__(self, shutter, item, check):
        super().__init__(shutter, False)
        self.item, self.check = item, check

    def work(self, link, state, live):
        if live or state.stop:
            return {"ok": False, "message": "live view is on or the camera program is stopping"}
        problem = same_file(link, self.item) if self.check else None
        data, problem = (None, problem) if problem else read_file(link, self.item)
        return {"ok": problem is None, "message": problem, "data": data}


class Shutter:
    """Counts pictures against an allowance, and passes requests on one at a time."""

    def __init__(self, allowed=0):
        self.left, self.taken, self.last = allowed, 0, set()
        self.lock, self.one = threading.Lock(), threading.Lock()

    def allow(self, count):
        self.left = max(0, min(count, MAX_ALLOWED))
        return self.left

    def take(self, link, state, live, save, mirror_up=False):
        left = self.left
        try:
            if mirror_up and not live:
                raise Refused("live view is off, so the mirror is down; switch it on first")
            if not mirror_up and (live or time.time() < state.live_until):
                raise Refused("live view is on; switch it off first")
            if state.stop:
                raise Refused("the camera program is stopping")
            if self.left < 1:
                raise Refused("no pictures left in the allowance; set one with POST /shots?allow=N")
            self.left -= 1
            result, item = shoot(link, self.last, state.log)
        except Refused as e:
            self.left = left
            result, item = {"ok": False, "refused": True, "message": str(e)}, None
        if item:
            self.taken, self.last = self.taken + 1, {stem(item.name)}
            if save:
                result["saved"], result["download"] = download(link, item, state.save_dir)
        result |= {"taken": self.taken, "left": self.left}
        state.log(f"shot: {result}")
        return result

    def request(self, state, save=False, mirror_up=False):
        """Called from the web page thread; returns the result. `mirror_up` shoots out of running live view."""
        return self.hand_over(state, Shot(self, save, mirror_up), "streaming" if mirror_up else "connected, live view off")

    def read(self, state, item, check):
        return self.hand_over(state, Read(self, item, check))

    def hand_over(self, state, shot, phase="connected, live view off"):
        if state.phase != phase:
            return {"ok": False, "refused": True, "message": f"camera is not ready: {state.phase}"}
        if not self.one.acquire(blocking=False):
            return {"ok": False, "refused": True, "message": "another picture is being taken"}
        try:
            state.jobs.put(shot)
            shot.started.wait(START_S)
            with self.lock:
                if not shot.started.is_set():
                    shot.expires = 0
                    return {"ok": False, "refused": True, "message": "camera program did not take the request"}
            return shot.done.get()  # every path in Shot.run answers
        finally:
            self.one.release()
