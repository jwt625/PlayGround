# /// script
# requires-python = ">=3.11"
# dependencies = ["skidl==2.0.1"]
# ///
"""Four-motor controller board: circuit, parts, placement. DevLog-010.
Run from any folder:  uv run electronics/board.py        writes electronics/out/ and prints the checks.
No layout: tracks and copper areas are not drawn. The placement is a plan, not a finished board."""
import csv, math, re, sys
from collections import defaultdict
from pathlib import Path

OUT = Path(__file__).parent / "out"
OUT.mkdir(exist_ok=True)

# ---------------------------------------------------------------- parts: key -> value, LCSC number, KiCad footprint
LIB = {
    "tmc":   ("TMC2209-LA-T", "C2150710", "Package_DFN_QFN:QFN-28-1EP_5x5mm_P0.5mm_EP3.75x3.75mm_ThermalVias"),
    "mcu":   ("RP2040", "C2040", "Package_DFN_QFN:QFN-56-1EP_7x7mm_P0.4mm_EP3.2x3.2mm_ThermalVias"),
    "flash": ("W25Q128JVSIQ", "C97521", "Package_SO:SOIC-8_5.3x5.3mm_P1.27mm"),
    "xtal":  ("ABM8-272-T3 12 MHz", "C20625731", "Crystal:Crystal_SMD_3225-4Pin_3.2x2.5mm"),
    "ldo":   ("ME6211C33M5G-N", "C82942", "Package_TO_SOT_SMD:SOT-23-5"),
    "dcdc":  ("K7805M-1000R3", "C5369649", "Converter_DCDC:Converter_DCDC_RECOM_R-78E-0.5_THT"),
    "esd":   ("SRV05-4", "C7420376", "Package_TO_SOT_SMD:SOT-23-6"),
    "usb":   ("HC-TYPE-C-16P-01A", "C2894897", "Connector_USB:USB_C_Receptacle_HCTL_HC-TYPE-C-16P-01A"),
    "term":  ("KF301-5.0-2P", "C474881", "TerminalBlock:TerminalBlock_MaiXu_MX126-5.0-02P_1x02_P5.00mm"),
    "xh4":   ("S4B-XH-A-1", "C163037", "Connector_JST:JST_XH_S4B-XH-A-1_1x04_P2.50mm_Horizontal"),
    "xh3":   ("S3B-XH-A-1", "C163036", "Connector_JST:JST_XH_S3B-XH-A-1_1x03_P2.50mm_Horizontal"),
    "xh2":   ("S2B-XH-A-1", "C163035", "Connector_JST:JST_XH_S2B-XH-A-1_1x02_P2.50mm_Horizontal"),
    "ptc":   ("PTC fuse 2 A hold 48 V", "C19078744", "Fuse:Fuse_2920_7451Metric"),
    "ss54":  ("SS54", "C22452", "Diode_SMD:D_SMA"),
    "ss14":  ("SS14", "C2480", "Diode_SMD:D_SMA"),
    "clamp": ("B5819W", "C8598", "Diode_SMD:D_SOD-123"),
    "tvs":   ("SMBJ24A", "C19077578", "Diode_SMD:D_SMB"),
    "led":   ("LED red", "C2286", "LED_SMD:LED_0603_1608Metric"),
    "btn":   ("TS-1187A-B-A-B", "C318884", "Button_Switch_SMD:SW_Push_1P1T_XKB_TS-1187A"),
    "c100u": ("100uF 50V", "C3151829", "Capacitor_SMD:CP_Elec_6.3x7.7"),
    "c22u":  ("22uF 25V", "C45783", "Capacitor_SMD:C_0805_2012Metric"),
    "c10u50": ("10uF 50V", "C13585", "Capacitor_SMD:C_1206_3216Metric"),
    "c10u":  ("10uF 25V", "C15850", "Capacitor_SMD:C_0805_2012Metric"),
    "c4u7":  ("4.7uF 25V", "C1779", "Capacitor_SMD:C_0805_2012Metric"),
    "c1u":   ("1uF 50V", "C15849", "Capacitor_SMD:C_0603_1608Metric"),
    "c100n": ("100nF 50V", "C14663", "Capacitor_SMD:C_0603_1608Metric"),
    "c22n":  ("22nF 50V", "C21122", "Capacitor_SMD:C_0603_1608Metric"),
    "c15p":  ("15pF 50V", "C1644", "Capacitor_SMD:C_0603_1608Metric"),
    "r0R22": ("0.22 ohm 1% 1206", "C2907349", "Resistor_SMD:R_1206_3216Metric"),
    "r27":   ("27", "C25190", "Resistor_SMD:R_0603_1608Metric"),
    "r1k":   ("1k", "C21190", "Resistor_SMD:R_0603_1608Metric"),
    "r2k2":  ("2.2k", "C4190", "Resistor_SMD:R_0603_1608Metric"),
    "r5k1":  ("5.1k", "C23186", "Resistor_SMD:R_0603_1608Metric"),
    "r10k":  ("10k", "C25804", "Resistor_SMD:R_0603_1608Metric"),
    "swd":   ("Debug pins, not fitted", "", "Connector_PinHeader_2.54mm:PinHeader_1x03_P2.54mm_Vertical"),
    "tp":    ("Test pad", "", "TestPoint:TestPoint_Pad_D1.5mm"),
}
NOT_FITTED = {"swd", "tp"}
THT = {"dcdc", "term", "xh4", "xh3", "xh2"}

# ---------------------------------------------------------------- pin names, typed in from the data sheets (sources in DevLog-010)
PINS = {
    "tmc": "1 OB2,2 ENN,3 GND,4 CPO,5 CPI,6 VCP,7 SPREAD,8 5VOUT,9 MS1_AD0,10 MS2_AD1,11 DIAG,12 INDEX,13 CLK,14 PDN_UART,15 VCC_IO,16 STEP,"
           "17 VREF,18 GND,19 DIR,20 STDBY,21 OA2,22 VS,23 BRA,24 OA1,25 NC,26 OB1,27 BRB,28 VS,29 EP",
    "mcu": "1 IOVDD,2 GPIO0,3 GPIO1,4 GPIO2,5 GPIO3,6 GPIO4,7 GPIO5,8 GPIO6,9 GPIO7,10 IOVDD,11 GPIO8,12 GPIO9,13 GPIO10,14 GPIO11,15 GPIO12,"
           "16 GPIO13,17 GPIO14,18 GPIO15,19 TESTEN,20 XIN,21 XOUT,22 IOVDD,23 DVDD,24 SWCLK,25 SWD,26 RUN,27 GPIO16,28 GPIO17,29 GPIO18,30 GPIO19,"
           "31 GPIO20,32 GPIO21,33 IOVDD,34 GPIO22,35 GPIO23,36 GPIO24,37 GPIO25,38 GPIO26,39 GPIO27,40 GPIO28,41 GPIO29,42 IOVDD,43 ADC_AVDD,"
           "44 VREG_VIN,45 VREG_VOUT,46 USB_DM,47 USB_DP,48 USB_VDD,49 IOVDD,50 DVDD,51 QSPI_SD3,52 QSPI_SCLK,53 QSPI_SD0,54 QSPI_SD2,55 QSPI_SD1,56 QSPI_CSn,57 GND",
    "flash": "1 CSn,2 IO1,3 IO2,4 GND,5 IO0,6 CLK,7 IO3,8 VCC",
    "ldo": "1 VIN,2 VSS,3 CE,4 NC,5 VOUT",
    "dcdc": "1 VIN,2 GND,3 VOUT",
    "esd": "1 IO1,2 VN,3 IO2,4 IO3,5 VP,6 IO4",
    "xtal": "1 X1,2 GND,3 X2,4 GND",
    "usb": "A1 GND,A4 VBUS,A5 CC1,A6 DP1,A7 DN1,A8 SBU1,A9 VBUS,A12 GND,B1 GND,B4 VBUS,B5 CC2,B6 DP2,B7 DN2,B8 SBU2,B9 VBUS,B12 GND,SH SHIELD",
    "ss54": "1 K,2 A", "ss14": "1 K,2 A", "clamp": "1 K,2 A", "tvs": "1 K,2 A", "led": "1 K,2 A", "c100u": "1 +,2 -",
}
PINS = {k: dict(p.split(" ", 1) for p in v.split(",")) for k, v in PINS.items()}

# ---------------------------------------------------------------- circuit
parts = {}                       # ref -> dict(key, pins {pin: net or None}, xy, rot)
_n = defaultdict(int)


def add(prefix, key, nets, xy, rot=0, ref=None, note=""):
    """nets: dict pin name or number -> net, or a tuple for pins 1, 2, 3. None = left open on purpose."""
    if ref is None:
        _n[prefix] += 1
        ref = f"{prefix}{_n[prefix]}"
    names = PINS.get(key)
    if isinstance(nets, (tuple, list)):
        pins = {str(i + 1): n for i, n in enumerate(nets)}
    else:
        pins = {}
        for want, net in nets.items():
            hit = [p for p, nm in (names or {}).items() if nm == want] or [want]
            for p in hit:
                pins[p] = net
    if names and set(pins) != set(names):
        sys.exit(f"{ref} {key}: pins without a decision {set(names) ^ set(pins)}")
    parts[ref] = dict(key=key, pins=pins, xy=xy, rot=rot, note=note)
    return ref


G, V3, VM = "GND", "+3V3", "+24V_M"
# axis: name, driver column x, STEP, DIR, EN, MS1, MS2. Pin numbers from DevLog-009 section 1
AXES = [("TURN", 12.8, 14, 13, 15, V3, V3), ("X", 25.9, 11, 10, 12, G, G), ("Y", 39.0, 6, 5, 7, G, V3), ("TILT", 52.1, 19, 28, 2, V3, G)]
gpio = {}

# 24 V in: terminal, fuse, diode against reversed wires, clamp
add("J", "term", ("24V_IN", G), (81.3, 3.5), 90, "J1", "24 V supply after the hand switch")
add("F", "ptc", ("24V_IN", "24V_F"), (79.5, 15.0))
add("D", "ss54", {"A": "24V_F", "K": VM}, (79.5, 19.8))
add("D", "tvs", {"K": VM, "A": G}, (70.0, 20.0))
# 24 V sense, 11 to 1: low resistance, so that the leakage of the warm D4 does not pull it down. 24 V: 2.2 mA, 48 mW in R1 (part: 100 mW), 0.9 ms
add("R", "r10k", ("24V_F", "SENSE24"), (66.0, 14.5), 90)
add("R", "r1k", ("SENSE24", G), (67.7, 14.5), 90)
add("C", "c1u", ("SENSE24", G), (69.4, 14.5), 90)
add("R", "r10k", ("24V_F", "LED24"), (71.5, 14.5), 90)
add("D", "led", {"A": "LED24", "K": G}, (73.2, 14.5), 90, note="24 V")
add("D", "clamp", {"A": G, "K": "SENSE24"}, (62.3, 15.0), 90, note="reversed wires")
add("D", "clamp", {"A": G, "K": "LED24"}, (59.5, 15.0), 90, note="reversed wires")
gpio[29] = "SENSE24"                                                     # taken before D1: falls at once when the hand switch opens
# 24 V to 5 V, joined with USB 5 V through two diodes, then 3.3 V
add("U", "dcdc", {"VIN": VM, "GND": G, "VOUT": "+5V_B"}, (69.5, 26.6))
add("C", "c10u50", (VM, G), (64.6, 27.0), 90)
add("C", "c22u", ("+5V_B", G), (75.6, 22.7))
add("D", "ss14", {"A": "+5V_B", "K": "+5V"}, (73.0, 35.4))
add("D", "ss14", {"A": "VBUS", "K": "+5V"}, (68.0, 46.0), 90)
add("C", "c4u7", ("+5V", G), (63.0, 40.6))
add("U", "ldo", {"VIN": "+5V", "VSS": G, "CE": "+5V", "NC": None, "VOUT": V3}, (63.0, 43.7))
add("C", "c10u", (V3, G), (63.0, 47.0))
add("R", "r1k", ("+5V_B", "LED5"), (57.5, 20.0), 90)
add("D", "led", {"A": "LED5", "K": G}, (59.2, 20.0), 90, note="5 V from the 24 V")
add("R", "r1k", (V3, "LED3"), (61.0, 20.0), 90)
add("D", "led", {"A": "LED3", "K": G}, (62.7, 20.0), 90, note="3.3 V")
# USB-C
add("J", "usb", {"GND": G, "SHIELD": G, "VBUS": "VBUS", "CC1": "CC1", "CC2": "CC2", "DP1": "USB_P", "DP2": "USB_P", "DN1": "USB_N", "DN2": "USB_N",
                 "SBU1": None, "SBU2": None}, (82.0, 48.7), 90, "J2", "USB")
add("U", "esd", {"IO1": "USB_P", "VN": G, "IO2": "USB_N", "IO3": "CC1", "VP": "VBUS", "IO4": "CC2"}, (74.5, 48.7), 90)
add("R", "r5k1", ("CC1", G), (71.4, 46.5), 90)
add("R", "r5k1", ("CC2", G), (71.4, 50.5), 90)
add("C", "c1u", ("VBUS", G), (74.5, 52.6))
add("R", "r27", ("USB_P", "MCU_DP"), (39.2, 14.3))
add("R", "r27", ("USB_N", "MCU_DM"), (39.2, 12.7))

# four drivers, one column each under its motor plug
# VREF on GND: a driver that restarts with its default settings gives almost no current, until the firmware clears I_scale_analog
for name, x, step, dir_, en, ms1, ms2 in AXES:
    a = lambda s, n=name: f"{n}_{s}"
    gpio[step], gpio[dir_], gpio[en] = a("STEP"), a("DIR"), a("EN")
    add("U", "tmc", {"OA1": a("A1"), "OA2": a("A2"), "OB1": a("B1"), "OB2": a("B2"), "ENN": a("EN"), "STEP": a("STEP"), "DIR": a("DIR"),
                     "CPO": a("CPO"), "CPI": a("CPI"), "VCP": a("VCP"), "5VOUT": a("5V"), "MS1_AD0": ms1, "MS2_AD1": ms2, "PDN_UART": "UART",
                     "BRA": a("BRA"), "BRB": a("BRB"), "VS": VM, "VCC_IO": V3, "SPREAD": G, "STDBY": G, "CLK": G, "GND": G, "NC": G, "EP": G,
                     "DIAG": None, "INDEX": None, "VREF": G}, (x, 38.0), note=name)
    # same pin order as the SKR Pico: coil A on pins 1 and 2, coil B on 3 and 4
    add("J", "xh4", (a("A2"), a("A1"), a("B1"), a("B2")), (x + 3.75, 52.5), 180, f"JM_{name}", "motor")
    add("R", "r0R22", (a("BRB"), G), (x - 1.5, 43.6), 90)
    add("R", "r0R22", (a("BRA"), G), (x + 1.5, 43.6), 90)
    add("C", "c100n", (VM, G), (x - 4.0, 42.7), 90)
    add("C", "c100n", (VM, G), (x + 4.0, 42.7), 90)
    add("C", "c22n", (a("CPO"), a("CPI")), (x - 4.2, 37.6), 270)
    add("C", "c100n", (a("VCP"), VM), (x - 4.2, 34.5), 270)
    add("R", "r10k", (V3, a("EN")), (x + 4.2, 39.3), 90)
    add("C", "c100n", (V3, G), (x + 4.2, 36.1), 90)
    add("C", "c4u7", (a("5V"), G), (x - 1.5, 33.4))
    add("C", "c100u", {"+": VM, "-": G}, (x, 28.3))

# one serial line for all drivers: TX through 1k, RX listens, idle high
gpio[8], gpio[9] = "UART_TX", "UART_RX"
add("R", "r1k", ("UART_TX", "UART"), (2.0, 20.0), 90)
add("R", "r1k", ("UART_RX", "UART"), (3.7, 20.0), 90)
add("R", "r10k", (V3, "UART"), (5.4, 20.0), 90)
# board mark: high here; on the SKR Pico this pin is open or pulled low
gpio[22] = "BOARD_ID"
add("R", "r10k", (V3, "BOARD_ID"), (7.1, 20.0), 90)
gpio[17] = "LED_FW"
add("R", "r1k", ("LED_FW", "LEDF"), (8.8, 20.0), 90)
add("D", "led", {"A": "LEDF", "K": G}, (10.5, 20.0), 90, note="firmware")

# six switches: 2.2k to 3.3 V at the plug, protection, 1k and 100 nF to the pin
SW = [("X_IN", 26, 11.2, "xh2"), ("Y_IN", 27, 19.8, "xh2"), ("X_OUT", 4, 29.7, "xh3"), ("Y_OUT", 3, 41.0, "xh3"), ("TILT_H", 25, 52.5, "xh3"), ("TURN_H", 16, 70.0, "xh3")]
for name, pin, x, con in SW:
    gpio[pin] = f"SW_{name}"
    raw = f"SWP_{name}"
    # same pin order as the SKR Pico: 2-pin plugs have GND on pin 1, 3-pin plugs the signal; pin 3 there is 5 V, open here
    add("J", con, (G, raw) if con == "xh2" else (raw, G, None), (x - (1.25 if con == "xh2" else 2.5), 3.5), 0, f"JS_{name}", "switch")
    add("R", "r2k2", (V3, raw), (x - 1.5, 9.6), 90)
    add("R", "r1k", (raw, f"SW_{name}"), (x, 9.6), 90)
    add("C", "c100n", (f"SW_{name}", G), (x + 1.5, 9.6), 90)
add("U", "esd", {"IO1": "SWP_X_IN", "IO2": "SWP_Y_IN", "IO3": "SWP_X_OUT", "IO4": "SWP_Y_OUT", "VN": G, "VP": V3}, (24.7, 9.7), 90)
add("U", "esd", {"IO1": "SWP_TILT_H", "IO2": "SWP_TURN_H", "IO3": G, "IO4": G, "VN": G, "VP": V3}, (59.5, 9.7), 90)

# microcontroller, after Raspberry Pi's minimal design
mcu = {"IOVDD": V3, "USB_VDD": V3, "ADC_AVDD": V3, "VREG_VIN": V3, "VREG_VOUT": "+1V1", "DVDD": "+1V1", "GND": G, "TESTEN": G, "XIN": "XIN", "XOUT": "XOUT",
       "SWCLK": "SWCLK", "SWD": "SWDIO", "RUN": "RUN", "USB_DP": "MCU_DP", "USB_DM": "MCU_DM", "QSPI_SD0": "Q0", "QSPI_SD1": "Q1", "QSPI_SD2": "Q2",
       "QSPI_SD3": "Q3", "QSPI_SCLK": "QCLK", "QSPI_CSn": "QCS"}
mcu |= {f"GPIO{i}": gpio.get(i) for i in range(30)}
add("U", "mcu", mcu, (31.0, 18.0), 270)
for x, y, r in [(26.5, 23.4, 0), (29.6, 23.4, 0), (32.7, 23.4, 0), (36.65, 18.0, 0), (26.5, 12.7, 0), (29.6, 12.7, 0), (32.7, 12.7, 0)]:
    add("C", "c100n", (V3, G), (x, y), r)
add("C", "c100n", ("+1V1", G), (26.0, 16.4), 90)
add("C", "c100n", ("+1V1", G), (35.8, 23.4))
add("C", "c1u", (V3, G), (35.7, 12.7))
add("C", "c1u", ("+1V1", G), (36.0, 15.0), 90)
add("Y", "xtal", {"X1": "XIN", "X2": "XTAL2", "GND": G}, (22.5, 18.0), 180)
add("C", "c15p", ("XIN", G), (19.0, 21.5), 90)
add("C", "c15p", ("XTAL2", G), (19.0, 15.5), 90)
add("R", "r1k", ("XOUT", "XTAL2"), (19.0, 18.5), 90)
add("U", "flash", {"CSn": "QCS", "IO0": "Q0", "IO1": "Q1", "IO2": "Q2", "IO3": "Q3", "CLK": "QCLK", "VCC": V3, "GND": G}, (42.3, 19.9), 90)
add("C", "c100n", (V3, G), (46.35, 16.1), 90)
add("R", "r10k", (V3, "QCS"), (46.35, 19.1), 90)
add("R", "r1k", ("QCS", "BOOT"), (46.35, 22.1), 90)
add("S", "btn", ("BOOT", G), (51.0, 21.0), note="BOOT")
add("S", "btn", ("RUN", G), (51.0, 14.8), note="RESET")
add("R", "r10k", (V3, "RUN"), (46.35, 13.1), 90)
add("J", "swd", ("SWCLK", G, "SWDIO"), (14.5, 22.0), 0, "J3", "debug")
for i, (net, xy) in enumerate([("24V_F", (2.5, 9.6)), (VM, (5.2, 9.6)), ("+5V", (2.5, 12.6)), (V3, (5.2, 12.6)), ("+1V1", (2.5, 15.6)), ("UART", (5.2, 15.6)), (G, (8.5, 13.0)), (G, (8.5, 16.0))]):
    add("TP", "tp", (net,), xy, note=net)

# ---------------------------------------------------------------- outline of each part: courtyard and body from the KiCad footprints, y down
SIZE = {  # x0, x1, y0, y1 courtyard; connectors: body plus 0.15
    "tmc": (-3.1, 3.1, -3.1, 3.1), "mcu": (-4.13, 4.13, -4.13, 4.13), "flash": (-4.65, 4.65, -2.9, 2.9), "xtal": (-2.1, 2.1, -1.75, 1.75), "ldo": (-2.05, 2.05, -1.7, 1.7),
    "dcdc": (-3.57, 8.54, -6.75, 2.25), "esd": (-2.05, 2.05, -1.7, 1.7), "usb": (-5.32, 5.32, -4.9, 4.18), "term": (-3.15, 7.65, -4.15, 3.95), "clamp": (-2.35, 2.35, -1.15, 1.15),
    "xh4": (-2.6, 10.1, -4.05, 7.75), "xh3": (-2.6, 7.6, -4.05, 7.75), "xh2": (-2.6, 5.1, -4.05, 7.75), "ptc": (-4.6, 4.6, -2.98, 2.98), "ss54": (-3.5, 3.5, -1.75, 1.75),
    "ss14": (-3.5, 3.5, -1.75, 1.75), "tvs": (-3.65, 3.65, -2.25, 2.25), "btn": (-3.75, 3.75, -2.8, 2.8), "c100u": (-4.7, 4.7, -3.55, 3.55), "c10u50": (-2.3, 2.3, -1.15, 1.15),
    "r0R22": (-2.28, 2.28, -1.13, 1.13), "swd": (-1.77, 1.77, -1.77, 6.85), "tp": (-1.0, 1.0, -1.0, 1.0)}
for k in ("c22u", "c10u", "c4u7"):
    SIZE[k] = (-1.7, 1.7, -0.98, 0.98)
W, H, HOLES = 85.0, 56.0, [(3.5, 3.5), (61.5, 3.5), (3.5, 52.5), (61.5, 52.5)]


def rect(p):
    x0, x1, y0, y1 = SIZE.get(p["key"], (-1.48, 1.48, -0.73, 0.73))
    c, s = [round(f(math.radians(p["rot"]))) for f in (math.cos, math.sin)]
    pts = [(p["xy"][0] + x * c + y * s, p["xy"][1] + x * s - y * c) for x in (x0, x1) for y in (y0, y1)]
    return min(q[0] for q in pts), max(q[0] for q in pts), min(q[1] for q in pts), max(q[1] for q in pts)


def nets():
    n = defaultdict(list)
    for r, p in parts.items():
        for pin, net in p["pins"].items():
            if net:
                n[net].append((r, pin))
    return n


# ---------------------------------------------------------------- checks
def check():
    bad, n = [], nets()
    for net, pins in n.items():
        if len(pins) < 2:
            bad.append(f"net {net} has one pin only: {pins}")
    # exact partners: every net that must reach a named pin
    pin = lambda key, name, note=None: [(r, k) for r, p in parts.items() if p["key"] == key and (note is None or p["note"] == note) for k, nm in PINS[key].items() if nm == name]
    where = {m: net for net, ms in n.items() for m in ms}
    want = {"X": (11, 10, 12, 0), "Y": (6, 5, 7, 2), "TILT": (19, 28, 2, 1), "TURN": (14, 13, 15, 3)}      # DevLog-009, typed again on purpose
    for ax, (s, d, e, addr) in want.items():
        for nm, g in (("STEP", s), ("DIR", d), ("ENN", e)):
            if where[pin("tmc", nm, ax)[0]] != where[pin("mcu", f"GPIO{g}")[0]]:
                bad.append(f"{ax} {nm} is not on GPIO{g}")
        got = sum(b for nm, b in (("MS1_AD0", 1), ("MS2_AD1", 2)) if where[pin("tmc", nm, ax)[0]] == V3)
        if got != addr:
            bad.append(f"{ax} address {got}, wanted {addr}")
    for sw, g in {"X_OUT": 4, "Y_OUT": 3, "TILT_H": 25, "TURN_H": 16, "X_IN": 26, "Y_IN": 27}.items():
        if where[pin("mcu", f"GPIO{g}")[0]] != f"SW_{sw}":
            bad.append(f"switch {sw} is not on GPIO{g}")
    # parts sit on the board, do not touch each other or the screw heads
    R = {r: rect(p) for r, p in parts.items()}
    names = list(R)
    for i, a in enumerate(names):
        x0, x1, y0, y1 = R[a]
        over = parts[a]["key"] in ("xh4", "xh3", "xh2", "usb", "term")
        if not over and (x0 < 0.3 or y0 < 0.3 or x1 > W - 0.3 or y1 > H - 0.3):
            bad.append(f"{a} leaves the board {R[a]}")
        for hx, hy in HOLES:
            dx, dy = max(x0 - hx, 0, hx - x1), max(y0 - hy, 0, hy - y1)
            if math.hypot(dx, dy) < 2.9:
                bad.append(f"{a} {math.hypot(dx, dy):.2f} from the screw at {hx, hy}")
        for b in names[i + 1:]:
            q = R[b]
            if min(x1, q[1]) - max(x0, q[0]) > 1e-6 and min(y1, q[3]) - max(y0, q[2]) > 1e-6:
                bad.append(f"{a} ({parts[a]['key']}) overlaps {b} ({parts[b]['key']})")
    return bad


def skidl_erc():
    """Second, independent look at the wiring by SKiDL's rule check; also writes the KiCad netlist."""
    import os
    os.chdir(OUT)
    from skidl import ERC, SKIDL, TEMPLATE, Net, Part, Pin, generate_netlist
    from skidl.pin import pin_drives, pin_types
    import builtins
    NC = builtins.NC
    T = pin_types
    kind = {("tmc", "VS"): T.PWRIN, ("tmc", "VCC_IO"): T.PWRIN, ("tmc", "GND"): T.PWRIN, ("tmc", "EP"): T.PWRIN, ("tmc", "5VOUT"): T.PWROUT, ("mcu", "IOVDD"): T.PWRIN,
            ("mcu", "DVDD"): T.PWRIN, ("mcu", "USB_VDD"): T.PWRIN, ("mcu", "ADC_AVDD"): T.PWRIN, ("mcu", "VREG_VIN"): T.PWRIN, ("mcu", "VREG_VOUT"): T.PWROUT,
            ("mcu", "GND"): T.PWRIN, ("ldo", "VIN"): T.PWRIN, ("ldo", "VOUT"): T.PWROUT, ("dcdc", "VIN"): T.PWRIN, ("dcdc", "VOUT"): T.PWROUT, ("flash", "VCC"): T.PWRIN,
            ("tmc", "DIAG"): T.OUTPUT, ("tmc", "INDEX"): T.OUTPUT, ("tmc", "PDN_UART"): T.BIDIR, ("tmc", "CPO"): T.OUTPUT}
    for nm in ("OA1", "OA2", "OB1", "OB2"):
        kind["tmc", nm] = T.OUTPUT
    for nm in ("ENN", "STEP", "DIR", "SPREAD", "STDBY", "CLK", "MS1_AD0", "MS2_AD1", "VREF"):
        kind["tmc", nm] = T.INPUT
    for i in range(30):
        kind["mcu", f"GPIO{i}"] = T.BIDIR
    made = {}
    for ref, p in parts.items():
        nm = PINS.get(p["key"], {})
        t = Part(name=p["key"], ref_prefix=ref, tool=SKIDL, dest=TEMPLATE, footprint=LIB[p["key"]][2],
                 pins=[Pin(num=k, name=nm.get(k, k), func=kind.get((p["key"], nm.get(k)), T.PASSIVE)) for k in p["pins"]])
        made[ref] = t(ref=ref, value=LIB[p["key"]][0], tag=ref)
        made[ref].fields["LCSC"] = LIB[p["key"]][1]
    for net, ms in nets().items():
        w = Net(net)
        for r, k in ms:
            w += made[r][k]
        if net in (G, VM, "+5V"):
            w.drive = pin_drives.POWER                                        # fed through a plug or a diode, which the rule check cannot see
    for r, p in parts.items():
        for k, net in p["pins"].items():
            if net is None:
                made[r][k] += NC
    ERC()
    generate_netlist(file_="board.net")
    f = OUT / "board.net"
    txt = re.sub(r'\(source "[^"]*"\)', '(source "board.py")', f.read_text())          # no local paths in the file
    f.write_text(txt)
    got = {(b.split('(name "')[1].split('"')[0], r, k) for b in txt.split("(net (code ")[1:] for r, k in re.findall(r'\(ref "([^"]*)"\) \(pin "([^"]*)"\)', b)}
    want = {(n, r, k) for n, v in nets().items() for r, k in v}
    print("netlist file:", len(got), "connections, same as the circuit:", got == want)
    from skidl.logger import erc_logger
    return erc_logger.error.count, erc_logger.warning.count


# ---------------------------------------------------------------- files
def write():
    rows = defaultdict(list)
    for r, p in parts.items():
        rows[p["key"]].append(r)
    with open(OUT / "bom_jlcpcb.csv", "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["Comment", "Designator", "Footprint", "LCSC Part #", "Quantity", "Mounting"])
        for k, rs in rows.items():
            if k not in NOT_FITTED:
                w.writerow([LIB[k][0], ",".join(rs), LIB[k][2].split(":")[1], LIB[k][1], len(rs), "through hole" if k in THT else "surface"])
    with open(OUT / "placement_plan.csv", "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["Designator", "Part", "x_mm", "y_mm", "rotation_deg", "Note"])
        for r, p in parts.items():
            w.writerow([r, LIB[p["key"]][0], *p["xy"], p["rot"], p["note"]])
    n = nets()
    where = {m: net for net, ms in n.items() for m in ms}
    with open(OUT / "pin_table.csv", "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["Part", "Type", "Pin", "Name in the data sheet", "Net", "Goes to"])
        for r, p in parts.items():
            if p["key"] in PINS and len(p["pins"]) > 2:
                for k, net in p["pins"].items():
                    to = [f"{a}.{b}" for a, b in n.get(net, []) if (a, b) != (r, k)]
                    w.writerow([r, LIB[p["key"]][0], k, PINS[p["key"]][k], net or "open", " ".join(to) if len(to) <= 6 else f"{len(to)} pins"])
    s, m = 12, 9
    col = {"tmc": "#c9d8ea", "mcu": "#c9d8ea", "flash": "#c9d8ea", "ldo": "#c9d8ea", "dcdc": "#e8d3b8", "c100u": "#dcdcdc"}
    X, Y = lambda x: (x + m) * s, lambda y: (H + m - y) * s
    o = [f'<svg xmlns="http://www.w3.org/2000/svg" width="{(W + 2 * m) * s}" height="{(H + 2 * m) * s}" font-family="Helvetica,Arial,sans-serif">',
         '<rect width="100%" height="100%" fill="#fff"/>', f'<rect x="{X(0)}" y="{Y(H)}" width="{W * s}" height="{H * s}" rx="{3 * s}" fill="#f3f6f1" stroke="#222" stroke-width="2"/>']
    for x, y in HOLES:
        o += [f'<circle cx="{X(x)}" cy="{Y(y)}" r="{3 * s}" fill="none" stroke="#999" stroke-dasharray="4 3"/>', f'<circle cx="{X(x)}" cy="{Y(y)}" r="{1.35 * s}" fill="#fff" stroke="#222"/>']
    for r, p in parts.items():
        x0, x1, y0, y1 = rect(p)
        k = p["key"]
        o.append(f'<rect x="{X(x0):.1f}" y="{Y(y1):.1f}" width="{(x1 - x0) * s:.1f}" height="{(y1 - y0) * s:.1f}" fill="{col.get(k, "#e9e9e9" if k not in THT | {"usb"} else "#d9e6d2")}" stroke="#555" stroke-width="0.8"/>')
        big = {"tmc": "TMC2209 " + p["note"], "mcu": "RP2040", "flash": "flash", "dcdc": "24 to 5 V", "usb": "USB-C", "term": "24 V in", "ptc": "fuse", "c100u": "100 uF"}
        t = big.get(k) or (r.split("_", 1)[1].replace("_", " ") if r.startswith(("JM", "JS")) else r)
        fs = 9 if k in big or r.startswith(("JM", "JS")) else 7
        turn = f' transform="rotate(-90 {X((x0 + x1) / 2):.1f} {Y((y0 + y1) / 2):.1f})"' if (y1 - y0) > 1.3 * (x1 - x0) else ""
        o.append(f'<text x="{X((x0 + x1) / 2):.1f}" y="{Y((y0 + y1) / 2) + fs / 3:.1f}" font-size="{fs}" text-anchor="middle"{turn}>{t}</text>')
    o += [f'<text x="{X(W / 2)}" y="{Y(-m + 1.5)}" font-size="13" text-anchor="middle">85 x 56 mm, seen from the top. Placement plan, no tracks.</text>', "</svg>"]
    (OUT / "placement_plan.svg").write_text("\n".join(o))


if __name__ == "__main__":
    write()
    fitted = {r: p for r, p in parts.items() if p["key"] not in NOT_FITTED}
    joints_tht = sum(len(p["pins"]) for p in fitted.values() if p["key"] in THT)
    joints_smd = sum(len(p["pins"]) for p in fitted.values() if p["key"] not in THT)
    print(f"{len(fitted)} fitted parts, {len({p['key'] for p in fitted.values()})} kinds, {len(nets())} nets, solder joints: {joints_smd} surface, {joints_tht} through hole")
    b = check()
    print("own checks:", "no finding" if not b else "\n  " + "\n  ".join(b))
    print("SKiDL rule check, errors and warnings:", skidl_erc())
