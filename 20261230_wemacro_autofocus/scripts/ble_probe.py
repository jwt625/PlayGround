"""Find the WeMacro controller (HC-08), connect, list services, disconnect.

Read-only: sends nothing to the rail or shutter.
Run: uv run --no-project --with bleak python scripts/ble_probe.py
"""

import asyncio
import sys

from bleak import BleakClient, BleakScanner

NAME = "HC-08"
SCAN_S = 30


async def main() -> int:
    seen: dict[str, tuple[int, str]] = {}

    def match(device, adv) -> bool:
        name = adv.local_name or device.name or ""
        seen[device.address] = (adv.rssi, name)
        return name.strip().upper() == NAME

    device = await BleakScanner.find_device_by_filter(match, timeout=SCAN_S)
    if device is None:
        print(f"{NAME} not found in {SCAN_S} s; {len(seen)} other devices seen.")
        print("Check that it is powered and not connected to the phone app.")
        return 1

    print(f"Found {NAME}, {seen[device.address][0]} dBm")
    async with BleakClient(device, timeout=15) as client:
        print("Connected:", client.is_connected)
        for service in client.services:
            print(service.uuid, service.description)
            for char in service.characteristics:
                print("   ", char.uuid, ", ".join(char.properties))
    print("Disconnected")
    return 0


if __name__ == "__main__":
    sys.exit(asyncio.run(main()))
