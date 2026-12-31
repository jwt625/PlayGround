"""Parts list from the manifest, so the counts cannot drift. Writes cad/bom.json."""
import json
from collections import Counter

from cad_build import PRINTED
from cad_common import ROOT

NAMES = {
    "screw_quarter20_5-8": "Socket head screw 1/4-20 x 5/8 in", "washer_quarter": "Flat washer 1/4 in USS, 18.6 mm outside", "screw_m4x12": "Socket head screw M4 x 12",
    "screw_m4x8": "Socket head screw M4 x 8", "screw_m4x35": "Socket head screw M4 x 35", "nut_m4": "Hex nut M4", "washer_m4": "Washer M4", "screw_m2.5x5": "Socket head screw M2.5 x 5", "screw_m2.5x6": "Socket head screw M2.5 x 6",
    "screw_m3x16": "Socket head screw M3 x 16", "screw_m3x10": "Socket head screw M3 x 10", "screw_m3x8": "Socket head screw M3 x 8", "screw_m3x6": "Socket head screw M3 x 6",
    "nut_m3": "Hex nut M3", "nut_m3_nyloc": "Lock nut M3, DIN 985, 4.0 high", "screw_m2x16": "Socket head screw M2 x 16", "screw_m2x5": "Socket head screw M2 x 5", "screw_m2x12": "Socket head screw M2 x 12", "screw_m2x6": "Socket head screw M2 x 6", "nut_m2": "Hex nut M2", 
    "setscrew_m3x6": "Set screw M3 x 6", "setscrew_m3x8": "Set screw M3 x 8", "setscrew_m3x10": "Set screw M3 x 10", "insert_m3": "Heat-set insert M3 x 5.7, 4.6 mm outside, 4.2 mm hole",
    "screw_m3x10_button": "Button head screw M3 x 10", "screw_m5x30_flat": "Flat head socket screw M5 x 30", "nut_m5_nyloc": "Lock nut M5",
    "pin_4x40": "Dowel pin 4 x 40", "ball_4mm": "Steel ball 4 mm", "spring_4x10": "Compression spring, 4 outside x about 10 free length, light"}
STEPPER = "https://omc-stepperonline.com/nema-11-bipolar-1-8deg-12ncm-17oz-in-0-67a-6-2v-28x28x51mm-4-wires.html"
BOUGHT = [
    {"name": "XY stage Keenso SEMY100-AC", "qty": 1, "usd_each": 113.85, "url": "https://www.amazon.com/Keenso-SEMY100-AC-Translation-Displacement-100x100x40mm/dp/B07QW1KT3S/", "price_basis": "shop page 2026-12-30"},
    {"name": "NEMA 11 motor 11HS20-0674S", "part": "motor_nema11", "usd_each": 10.76, "url": STEPPER, "price_basis": "search snippet, 21.52 for two"},
    {"name": "Pololu Tic T500, soldered (3134)", "part": "tic_t500", "usd_each": 34.95, "url": "https://www.pololu.com/product/3134", "price_basis": "vendor page"},
    {"name": "24 V 60 W supply, Mean Well GST60A24-P1J (AC cord and 2.1 mm jack not included)", "qty": 1, "usd_each": 19.40, "url": "https://www.bravoelectro.com/gst60a24-p1j.html", "price_basis": "vendor page"},
    {"name": "Microswitch Omron SS-01GL", "part": "switch_ss5gl", "usd_each": 4.23, "url": "https://www.digikey.com/en/products/detail/omron-electronics-inc-emc-div/SS-01GL/369830", "price_basis": "search snippet of the shop page 2026-12-30; same size as the SS-5GL, Omron data sheet of the SS series"},
    {"name": "Toggle switch NKK S1A, on-off, 20 A at 30 V DC, M12 bushing; hand switch in the 24 V motor supply", "part": "power_switch", "usd_each": 8.85, "url": "https://www.digikey.com/en/products/detail/nkk-switches/S1A/1049381",
     "price_basis": "search snippet of the shop page, 1 piece, 2026-12-30; ratings and size from https://www.nkkswitches.com/pdf/stoggleslowcap.pdf page A102"},
    {"name": "Electrolytic capacitor 100 uF 50 V, Panasonic ECA-1HM101, 8 x 11.5 mm; one at the motor power terminals of each driver", "part": "cap_100u", "usd_each": None, "cad_each": 0.65, "url": "https://www.digikey.ca/en/products/detail/panasonic-industry/ECA-1HM101/245041", "price_basis": "search snippet of the shop page 2026-12-30, Canadian dollars"},
    {"name": "Raspberry Pi 4 Model B, 1 GB", "part": "pi4", "usd_each": 35.00, "url": "https://pip.raspberrypi.com/documents/RP-008344-DS-raspberry-pi-4-product-brief.pdf", "price_basis": "list price; shops seen were out of stock"},
    {"name": "Raspberry Pi 15 W USB-C power supply", "qty": 1, "usd_each": 8.80, "url": "https://www.pishop.us", "price_basis": "shop page, from config/pi.yaml"},
    {"name": "Raspberry Pi 256 GB A2 microSD card, blank", "qty": 1, "usd_each": 49.95, "url": "https://www.pishop.us/product/official-raspberry-pi-microsd-card-a2-v30-256gb-blank/", "price_basis": "shop page, from config/pi.yaml"},
    {"name": "USB A to Micro-B cable, about 0.3 m", "qty": 2, "usd_each": None, "url": None, "price_basis": "N/A"},
    {"name": f"PLA, about {json.loads((ROOT / 'cad/plates/slicer.json').read_text())['g'] / 1000:.2f} kg", "qty": 1, "usd_each": None, "url": None, "price_basis": "sliced weight of the five plates"}]


def main():
    it = json.loads((ROOT / "cad/manifest_printed.json").read_text())
    n = Counter(i["file"].split("/")[-1][:-4] for i in it)
    out = {"printed": [{"name": next(i["name"] for i in it if i["file"].endswith(f"/{k}.stl")).split(",")[0] if n[k] > 1 else next(i["name"] for i in it if i["file"].endswith(f"/{k}.stl")),
                        "part": k, "qty": n[k], "file": f"cad/printed/{k}.stl"} for k in PRINTED],
           "bought": [{**b, "qty": b.get("qty") or n[b["part"]]} for b in BOUGHT],
           "fasteners": [{"name": v, "part": k, "qty": n[k], "usd_each": None, "url": None} for k, v in NAMES.items() if n[k]]}
    miss = {k for k in n if k not in PRINTED and k not in NAMES and not k.startswith(("stage_", "module_")) and k not in {b.get("part") for b in BOUGHT}}
    assert not miss, miss
    out["priced_total_usd"] = round(sum(b["usd_each"] * b["qty"] for b in out["bought"] if b["usd_each"]), 2)
    (ROOT / "cad/bom.json").write_text(json.dumps(out, indent=1))
    for f in out["fasteners"]:
        print(f["qty"], f["name"])
    print("priced:", out["priced_total_usd"])


if __name__ == "__main__":
    main()
