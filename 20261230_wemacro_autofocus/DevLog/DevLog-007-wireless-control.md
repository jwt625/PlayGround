# DevLog-007: wireless control of XY, tilt and turn

Asked by Wentao, 2026-12-30: remote control of XY, tilt and turn over Wi-Fi; he chose a Raspberry Pi at the rig. Later the same day he agreed to move the camera and the focus rail to it too, after XY, tilt and turn work from there.

**State: written and tested with simulated devices on the Mac. Nothing has run on a Raspberry Pi or on real motors.**

## Choice
| Item | Choice | USD |
|---|---|---|
| Computer | Raspberry Pi 4 Model B, 1 GB: four USB ports for the four motor controllers, so no hub; Wi-Fi and Bluetooth on board | 35 |
| Power | official 15 W USB-C supply | 8.80 |
| Card | official 256 GB microSD (reason under Pictures) | 49.95 |
| Sum | without shipping, tax and four USB A to Micro-B cables (not priced) | 93.75 |

Prices, sources, dates, board size and holes: `config/pi.yaml`. The 1 GB board was out of stock at Adafruit on 2026-12-30; the 256 GB card was in stock at PiShop.

## How it works
- `scripts/rig_server.py` runs on the Pi as a service. It starts the existing programs (`stage`, `stand`, `tile_run`, `splat_run`, `autofocus`) as processes on the Pi, one at a time, with the same words as by hand.
- `scripts/rig.py` runs on the Mac, sends commands and shows status and log.

| Command on the Mac | Does |
|---|---|
| `rig.py stage home`, `rig.py stage goto X Y`, `rig.py stage status` | XY, shown to the end |
| `rig.py stand home --lens-clear`, `rig.py stand goto TILT TURN --carrier osfp --slide MM --magnification M` | tilt and turn, shown to the end |
| `rig.py tile_run ...`, `rig.py splat_run ... --run` | starts the run on the Pi and returns |
| `rig.py autofocus`, `rig.py camera` | focus with the rail; state of the camera program |
| `rig.py runs`, `rig.py fetch RUN`, `rig.py recopy RUN`, `rig.py clear RUN` | pictures, see below |
| `rig.py status`, `rig.py log`, `rig.py log --follow` | state, progress, output |
| `rig.py pause`, `rig.py resume` | a run waits before its next tile or pose, motors holding |
| `rig.py stop` | halts the motors at once, from any computer that has the token |

**Why not only SSH with the scripts:** SSH alone needs an extra session tool so a dropped link does not end a run, and has no shared lock, no STOP from a second computer, no pause and no answer to "did my command arrive". The server adds these in one file with the standard library only. SSH stays for setup, updates and copying results.

## What happens when
| Event | Result |
|---|---|
| Wi-Fi drops or the Mac sleeps during a hand move | The move ends at its target on the Pi and holds. Every move has a fixed, checked target; there is no "move while a key is held" |
| The same during a run | The run goes on |
| The answer to a start is lost | The client repeats it with the same id; it is not started twice |
| A second client starts something | Refused, with the name, time and address of the job in progress |
| A script is started by hand on the Pi during a job | Refused by a lock in `stage.py` and `stand.py` |
| STOP | Motors halt, no motion follows: the rail is told to stop and stays where it is. The halted axes lose their count: home again. To resume a run, bring the rail back to its start and add `--rail-at-start` |
| Ctrl-C in `rig.py stage` or `stand` | Sends STOP. In `log --follow` it only ends the display |
| A program does not end within 10 s of STOP | It is killed; the motor controllers stop by themselves 1 s after the last command |
| Server restarted | The job in progress is stopped. Nothing starts again by itself; continue with `--resume outputs/...` |
| Pi loses power or crashes | Controllers stop by themselves after 1 s without commands |

**STOP is not an emergency stop.** It needs Wi-Fi, the Pi and the program. The emergency stop is a switch, within reach, that cuts the 24 V motor supply. The limit switches stay wired to the motor controllers and work without the Pi.

**Base position:** a real `splat_run` and `stand goto` with the lens in place are refused unless `base.offset_y` in `config/motor_stand.yaml` has a basis starting with "measured" and equals `forbidden_base_offset_y`, the offset the list of blocked poses was made for. That second entry does not exist yet.

## Security
- Every request needs a random token. It is made on the Pi, readable only by its owner, kept outside the repo. No token, no start of the server.
- Only private network addresses are answered. Do not forward the port in the router.
- The connection is not encrypted: a device already inside the home network could read the token. Stricter: start the server with `--listen 127.0.0.1`, run `ssh -N -L 47661:127.0.0.1:47661 rig` on the Mac and use `127.0.0.1:47661` as the address.
- Whoever has the token can run the programs with any options, read the runs and remove verified picture copies, nothing else.
- The camera program answers only on the Pi itself; its state reaches the Mac through the server.

## Focus rail and camera: on the Pi
Decided by Wentao, 2026-12-30: both move to the Pi, after XY, tilt and turn have worked from there. On the Mac, every rail step and picture would have had to cross the link between Mac and Pi, so a dropout or a sleeping Mac would stop a run.

- `camera_link.py` runs on the Pi as a second service. `tile_run`, `splat_run` and `autofocus` find it at the same local address as on the Mac.
- The rail connects over Bluetooth for the length of a job. Assumed: it accepts one computer at a time.
- STOP during autofocus tells the rail to stop first, then live view goes off.
- The Mac-only way (`focus.sh`, the scripts by hand) still works. Use one computer at a time for the camera.

## Pictures
**The camera's card always keeps the originals. No program here can delete from the camera.** The Pi holds temporary copies, only with `--download`.

1. `--download` (or `--download raw`) with `tile_run` or `splat_run`: after each shot the picture is copied into the run folder, beside the pose log. It is written as `.part`, renamed when complete, and its SHA-256 goes into `pictures.jsonl`. Set the camera to JPEG or to RAW as given; with RAW+JPEG only the first file it reports is copied.
2. If a copy fails, the run goes on and no second picture is taken. The missing ones are tried again at the end of the run, or later with `rig.py recopy RUN`. If the camera no longer knows the file, take it from the card with a card reader.
3. `rig.py fetch RUN` copies the run and its logs to `outputs/` on the Mac. It goes on where it stopped after a dropout, also with a new command, and compares every checksum. It works during a run, then limited to 1 MB per second; full speed when no job is moving.
4. `rig.py clear RUN` reads the files on the Mac again, and removes only those copies on the Pi whose checksum matches. Logs stay.

**Space.** File sizes from the Canon 80D manual, p. 143: large fine JPEG 7.6 MB, RAW 28.9 MB, approximate, at ISO 100. Own pictures at higher ISO are likely to be larger.

| Pictures | JPEG | RAW | RAW with 30 percent margin |
|---|---|---|---|
| 879 | 6.7 GB | 25.4 GB | 33.0 GB |
| 1775 | 13.5 GB | 51.3 GB | 66.7 GB |
| 3299 | 25.1 GB | 95.3 GB | 123.9 GB |

- A run with `--download` is refused if its pictures with 30 percent margin (chosen) would leave less than 4 GB free. If free space falls under 4 GB during a run, it waits before the next tile or pose, motors holding, until fetch and clear have made room.
- **Buy the 256 GB card.** The largest RAW run with margin does not fit beside the system on 128 GB. JPEG only: 64 GB is enough for one run of any of these sizes. A USB drive would need a hub, all four USB ports are taken.
- The card in the camera has to hold the whole run as well; this is not checked.
- **Copy time from camera to Pi over Wi-Fi is not known.** It comes on top of every picture and may set the length of a run. Measure it first, for JPEG and RAW.
- A network cable from the Pi to the router keeps camera and Mac traffic off the Pi's own radio, if the room allows it.

## Setup guide
Replace `NAME` with the user name chosen in step 1. `rig` stands for the Pi's name in your SSH settings.

1. **Card, on the Mac.** Raspberry Pi Imager: Raspberry Pi 4, Raspberry Pi OS Lite (64-bit). In its settings: host name, user name, Wi-Fi, SSH with public key only. Insert the card, connect power.
2. **Programs, on the Pi.**
   ```
   sudo apt update && sudo apt full-upgrade
   sudo apt install libusb-1.0-0 rsync
   ```
   Install uv as on https://docs.astral.sh/uv/getting-started/installation/, open a new session, then
   ```
   uv venv --python 3.12 ~/rig-env
   uv pip install --python ~/rig-env/bin/python bleak numpy pillow pyyaml ticlib pyusb pyserial
   ```
3. **Copy the project, on the Mac,** from this folder: `rsync -av scripts config rig:wemacro/`
4. **USB permission, on the Pi.** Write this line (Pololu's own rule) to `/etc/udev/rules.d/99-pololu.rules`, then unplug and replug the controllers:
   ```
   SUBSYSTEM=="usb", ATTRS{idVendor}=="1ffb", MODE="0666"
   ```
   It gives every user of the Pi access to the controllers.
   With one board for all four motors this rule is not needed; that board is a serial port, so the login user has to be in the group `dialout` (check with `groups`).
5. **Controllers.** Set them up as in DevLog-005 and DevLog-006 first. `~/rig-env/bin/python ~/wemacro/scripts/stage.py list` has to show four serial numbers. Enter them in `config/stage.yaml` and `config/stand_drive.yaml` on the Mac and repeat step 3.
6. **Token, on the Pi:** `~/rig-env/bin/python ~/wemacro/scripts/rig_server.py --new-token`
7. **Token and address, on the Mac:**
   ```
   mkdir -p ~/.config/wemacro-rig && chmod 700 ~/.config/wemacro-rig
   (umask 077; ssh rig cat .config/wemacro-rig/token > ~/.config/wemacro-rig/token)
   echo "PI-HOST-NAME.local:47661" > ~/.config/wemacro-rig/address
   ```
8. **Service, on the Pi.** `/etc/systemd/system/wemacro-rig.service`:
   ```
   [Unit]
   Description=Macro rig remote control
   Wants=network-online.target
   After=network-online.target

   [Service]
   User=NAME
   WorkingDirectory=/home/NAME/wemacro
   ExecStart=/home/NAME/rig-env/bin/python scripts/rig_server.py
   Restart=on-failure
   TimeoutStopSec=20

   [Install]
   WantedBy=multi-user.target
   ```
   then `sudo systemctl daemon-reload && sudo systemctl enable --now wemacro-rig`. Messages: `journalctl -u wemacro-rig`.
9. **First test, motor supply off:** `uv run --no-project python scripts/rig.py status`, then `rig.py stage status`.
10. **Then with the motor supply on,** lens raised, hand on the supply switch: `rig.py stage home`; a long `stage goto` and `rig.py stop` from a second window; the same with the Mac's Wi-Fi switched off during the move; the same for the stand.
11. **Updates, with no job in progress:** step 3, then `sudo systemctl restart wemacro-rig`; system updates as in step 2. A restart stops a job.
12. **Results:** `rig.py runs`, `rig.py fetch RUN`, and when the pictures are safe on the Mac, `rig.py clear RUN`.

**Last stage, only after steps 9 and 10 work for XY, tilt and turn: rail and camera**

13. **Rail.** Close the phone app, no focus program on the Mac. On the Pi: `sudo usermod -aG bluetooth NAME`, `bluetoothctl show` has to say Powered: yes, then `sudo systemctl restart wemacro-rig`. With the rail on, `~/rig-env/bin/python ~/wemacro/scripts/ble_probe.py` lists its services and moves nothing.
14. **End the camera program on the Mac:** `scripts/focus.sh --stop`. Two computers must not hold the camera.
15. **Pair the camera with the Pi, in a second saved setting.** The camera keeps up to three settings for each Wi-Fi function (Canon wireless manual p. 135), so the Mac's stays. Do not use Clear settings: that deletes all of them (p. 141).
    - On the Pi, first: `~/rig-env/bin/python ~/wemacro/scripts/pair_camera.py`. It waits 9 minutes and makes the Pi's own computer ID.
    - On the camera: end the present connection, then Wi-Fi function > Remote control (EOS Utility) > Choose set. > a set marked (not configured). Choose the same Wi-Fi network as the Pi, type its password, start pairing.
    - Press OK on the camera when it shows the Pi's name. The program has to end with PAIRED.
16. **Camera service, on the Pi.** `/etc/systemd/system/wemacro-camera.service`:
    ```
    [Unit]
    Description=Camera connection of the macro rig
    Wants=network-online.target
    After=network-online.target

    [Service]
    User=NAME
    WorkingDirectory=/home/NAME/wemacro
    ExecStart=/home/NAME/rig-env/bin/python -u scripts/camera_link.py --present --http 47655
    Restart=on-failure
    RestartSec=30
    TimeoutStopSec=20

    [Install]
    WantedBy=multi-user.target
    ```
    then `sudo systemctl daemon-reload && sudo systemctl enable --now wemacro-camera`. `rig.py camera` has to say "connected, live view off".
17. **Try in this order:** `rig.py autofocus`; one picture with the smallest `tile_run --download`, noting the copy time in its log, once JPEG, once RAW; `rig.py fetch` and `rig.py clear`; then a small `splat_run`.

**What happens to the pairing with the Mac:** by the manual it stays saved as its own setting. Not tried: whether the Mac connects again without new pairing.

**Back to the Mac:**
1. On the Pi: `sudo systemctl disable --now wemacro-camera`.
2. On the camera: Wi-Fi function > Remote control (EOS Utility) > Choose set. > the Mac's set > Connect.
3. On the Mac: `scripts/focus.sh --check`. If the camera refuses, pair again with `scripts/pair_camera.py`.

The rail needs nothing: it goes to whichever computer connects next.

## TODO
- [x] Choose the Pi, `config/pi.yaml`
- [x] Server, client, lock, STOP, pause; tests with simulated devices
- [x] Setup guide
- [x] Wentao: camera and rail on the Pi: yes, after the motors work from there
- [x] Copies on the Pi, fetch, clear, remote autofocus; tests with simulated devices
- [ ] `forbidden_base_offset_y` in `config/motor_stand.yaml`, written with the list
- [ ] Mount for the board; switch in the 24 V motor supply, within reach
- [ ] Setup on a real Pi, then steps 9 and 10
- [ ] Rail and camera on the Pi, steps 13 to 17
- [ ] Measure: copy time per picture over Wi-Fi, JPEG and RAW; own file sizes at the ISO used; fetch speed during a run and whether it lengthens the time per picture
- [ ] Enter the measured sizes and speed in `config/pi.yaml`, storage

## Not verified
- Everything on Linux and on a real Pi: service, USB permission, speed, whether 1 GB of memory is enough for autofocus.
- USB current of the controllers; the Pi gives 1.2 A for all four ports together.
- Time from `rig.py stop` to standstill on real motors. In simulation the last step came less than 0.5 s after the command was sent.
- Bluetooth from the Pi to the rail, and the camera program and pairing on the Pi.
- Reading files from the real camera at all, and asking it for name and size before a later copy (standard PTP command 0x1008; if the 80D refuses it, the picture stays on the card and has to be taken with a card reader).
- That 1 MB per second during a run is slow enough: tested only against simulated motors.
- Board thickness and parts below the board are not on the official drawing: measure for the mount.

## Progress
- 2026-12-30 18:21: Pi chosen, `config/pi.yaml`, `rig_server.py`, `rig.py` and tests written. Changed: `stage.py` (lock on the motors, halt on SIGTERM, pause point), `tile_run.py` and `splat_run.py` (use them; after STOP the rail stays), `stand.py` (lock, base position check). Ctrl-C and running by hand behave as before.
- 2026-12-30 18:23: 108 tests pass, simulated devices, in four parallel parts: 40 stand and splat run, 31 camera, 23 stage, tile run and autofocus, 14 remote control. ruff clean on the files of this task; `tile_run.py` keeps two older style findings.

## Decision, 2026-12-30
Wentao: yes to connecting the camera and focus rail to the Raspberry Pi as well, once XY, tilt and turn work from it. The present camera pairing stays untouched until that stage. Storage: originals on the camera's card, a temporary copy on the Pi, final copy on the Mac.
- 2026-12-30 18:32: camera, rail and autofocus through the Pi, picture copies, fetch and clear. New: `scripts/pictures.py`, `scripts/focus_remote.py`, `tests/test_pictures.py`. Changed: `rig_server.py`, `rig.py`, `tile_run.py`, `splat_run.py` (`--download [jpeg|raw]`, space check, wait on low storage, `run.log` in the run folder), `shutter.py` and `camera_link.py` (read one file again; downloads through `.part`), `config/pi.yaml` (storage, 256 GB card). 122 tests pass, simulated devices, in five parallel parts: 40 stand and splat run, 31 camera, 23 stage, tile run and autofocus, 14 remote control, 14 pictures.
