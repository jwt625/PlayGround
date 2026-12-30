"""Pair this computer with a Canon EOS camera over Wi-Fi (EOS Utility mode).

Start this first, then put the camera on its pairing screen. It waits for the
camera's network announcement, sends one pairing request, holds it open while
you press OK on the camera, and opens a remote session. Run camera_link.py next.
The computer ID is kept in ~/.gphoto/settings so gphoto2 reuses the pairing.
Takes no picture and changes no exposure settings.
Run: uv run --no-project python scripts/pair_camera.py
"""

import pathlib
import re
import select
import socket
import struct
import sys
import time
import uuid

PORT = 15740
WAIT_CAMERA_S = 540
WAIT_OK_S = 120
SETTINGS = pathlib.Path.home() / ".gphoto" / "settings"
T0 = time.time()


def log(*msg):
    print(f"{time.time() - T0:6.1f}s", *msg, flush=True)


def computer_id() -> bytes:
    text = SETTINGS.read_text() if SETTINGS.exists() else ""
    if m := re.search(r"^ptp2_ip=guid=([0-9a-f:]{47})$", text, re.M):
        return bytes.fromhex(m[1].replace(":", ""))
    guid = uuid.uuid4().bytes
    SETTINGS.parent.mkdir(exist_ok=True)
    with SETTINGS.open("a") as f:
        f.write(f"ptp2_ip=guid={guid.hex(':')}\n")
    return guid


def lan_address() -> str:
    with socket.socket(socket.AF_INET, socket.SOCK_DGRAM) as s:
        s.connect(("192.0.2.1", 9))  # picks the route; sends nothing
        return s.getsockname()[0]


def discovery_sockets():
    """One socket to ask for devices, one to hear the camera's own broadcasts."""
    ip = lan_address()
    ask = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
    ask.bind((ip, 0))
    hear = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
    hear.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
    hear.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEPORT, 1)
    hear.bind(("", 1900))
    group = socket.inet_aton("239.255.255.250") + socket.inet_aton(ip)
    hear.setsockopt(socket.IPPROTO_IP, socket.IP_ADD_MEMBERSHIP, group)
    return ask, hear


def find_camera(ask, hear) -> str | None:
    """Look for the camera for about a second; leaves its control port alone."""
    ask.sendto(
        b"M-SEARCH * HTTP/1.1\r\nHOST: 239.255.255.250:1900\r\n"
        b'MAN: "ssdp:discover"\r\nMX: 1\r\nST: ssdp:all\r\n\r\n',
        ("239.255.255.250", 1900),
    )
    end = time.time() + 1
    while (left := end - time.time()) > 0:
        for s in select.select([ask, hear], [], [], left)[0]:
            data, addr = s.recvfrom(4096)
            if b"WFTEOSSystemService" in data and b"byebye" not in data:
                return addr[0]
    return None


def recv_exact(s, n):
    buf = b""
    while len(buf) < n:
        chunk = s.recv(n - len(buf))
        if not chunk:
            raise ConnectionError("camera closed the connection")
        buf += chunk
    return buf


def recv_packet(s):
    length, kind = struct.unpack("<II", recv_exact(s, 8))
    return kind, recv_exact(s, length - 8)


def send_packet(s, kind, body):
    s.sendall(struct.pack("<II", 8 + len(body), kind) + body)


def command(s, tid, code, *params):
    send_packet(s, 6, struct.pack("<IHI", 1, code, tid) + b"".join(struct.pack("<I", p) for p in params))
    while True:
        kind, data = recv_packet(s)
        if kind == 7:
            return struct.unpack("<H", data[:2])[0]


def pair(host, guid) -> bool:
    name = (socket.gethostname() + "\0").encode("utf-16le")
    with socket.create_connection((host, PORT), 5) as cmd:
        cmd.settimeout(WAIT_OK_S)
        send_packet(cmd, 1, guid + name + struct.pack("<I", 0x00010000))
        log("Pairing request sent. Press OK on the camera if it asks.")
        kind, data = recv_packet(cmd)
        if kind != 2:
            log(f"Camera answered type {kind}, data {data.hex()}")
            return False
        log("Accepted by camera:", data[20:-4].decode("utf-16le", "replace").rstrip("\0"))
        cmd.settimeout(30)
        with socket.create_connection((host, PORT), 5) as evt:
            evt.settimeout(30)
            send_packet(evt, 3, data[:4])
            log("Event channel reply type", recv_packet(evt)[0], "(4 is good)")
            ok = True
            steps = [("open session", 0x1002, 1), ("remote mode on", 0x9114, 1), ("event mode on", 0x9115, 1)]
            for tid, (label, code, arg) in enumerate(steps):
                rc = command(cmd, tid, code, arg)
                ok &= rc == 0x2001
                log(f"{label}: {rc:#06x} (0x2001 is OK)")
            time.sleep(10)  # time to accept the camera's prompt to save the connection
            # Do not close the session: afterwards the camera accepted connections but
            # rejected every command (0x2005) until reconnected from its menu.
            return ok


def main() -> int:
    guid = computer_id()
    ask, hear = discovery_sockets()
    log("Waiting for the camera's pairing screen")
    while time.time() - T0 < WAIT_CAMERA_S:
        if host := find_camera(ask, hear):
            log("Camera found at", host)
            try:
                if pair(host, guid):
                    log("PAIRED")
                    return 0
            except OSError as e:
                log("Failed:", repr(e))
            log("NOT PAIRED. Restart pairing on the camera, then run this again.")
            return 1
    log("Camera never appeared")
    return 1


if __name__ == "__main__":
    sys.exit(main())
