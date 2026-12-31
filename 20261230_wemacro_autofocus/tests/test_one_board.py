"""Stage and stand on the real firmware logic, compiled for the Mac (board_sim.py), with faults."""

import asyncio
import re

import numpy as np
import one_board as ob
import pytest
import stage as xy
import stand as st
from board_sim import FIRMWARE, HIGH, OPEN, UNCLEAR, SimBoard, play

X, Y, TILT, TURN = range(4)
STAGE = xy.load("stage") | {"settle_s": 0}
MM = STAGE["motor_steps"] * STAGE["microsteps"] * STAGE["gear_ratio"] / STAGE["thimble_mm_per_turn"]
RELEASE_MM = 3
CONTROL = xy.load("controller") | {"direction": dict.fromkeys(ob.AXES, "normal")}  # as after the check by hand
OFF, DRIVER, SUPPLY, SILENT, SAFE = 1, 2, 4, 64, 128
ENERGIZED, UNCERTAIN, FORWARD, REVERSE, HOMING = 1, 2, 4, 8, 16


@pytest.fixture
def board(monkeypatch):
    b = SimBoard()
    monkeypatch.setattr(ob, "time", b)
    b.sleep = b.run
    return b


def stage_on(board, shafts=(4 * MM, 3 * MM), **change):
    """A stage with both switches per axis, 25 mm apart, over the shared board."""
    for axis, shaft in zip((X, Y), shafts):
        board.place(axis, shaft, 0, 25 * MM)
    cfg = STAGE | change
    return xy.Stage(*ob.motors({"x": cfg, "y": cfg}, CONTROL, ob.Board(board, "skr_pico")), cfg, lambda m: None)


def stand_cfg():
    return st.load() | {"settle_s": 0}


def stand_on(board, cfg, tilt=20, turn=100):
    """Tilt and turn at these angles; the turn has its home notch, 20 degrees, below the switch edge."""
    per = {n: cfg[n]["motor_steps"] * cfg[n]["microsteps"] * cfg[n]["gear_ratio"] / 360 for n in ("tilt", "turn")}
    board.place(TILT, (tilt - cfg["tilt"]["home_offset_deg"]) * per["tilt"])
    board.place(TURN, (turn - cfg["turn"]["home_offset_deg"]) * per["turn"], turn=8000, notch=20 * per["turn"])
    axes = ob.motors({n: cfg[n] for n in ("tilt", "turn")}, CONTROL, ob.Board(board, "skr_pico"))
    return st.Stand(*axes, cfg, lambda m: None)


def ready(board, axis="x", speed=4000, ramp=8000, ma=None):
    """One bare axis, energized, without stage.py."""
    m = ob.Motor(ob.Board(board, board.name), axis, "normal", 4000 * 10_000, 200 * 10_000, 500)
    m.set_target_velocity(0)
    m.set_max_speed(speed * 10_000)
    m.set_max_acceleration(ramp * 100)
    m._do("current", ma or (245 if axis == "turn" else 380))
    m.energize()
    m.exit_safe_start()
    return m


def wait(board, motor, done, seconds=60, alive=True):
    for _ in range(int(seconds / 0.02)):
        if done():
            return
        board.run(0.02)
        if alive:
            motor.reset_command_timeout()
    raise AssertionError(motor._status())


# ---- the programs on the board


def test_stage_homes_moves_and_keeps_its_place(board, monkeypatch):
    async def work():
        async with stage_on(board) as stage:
            assert not stage.homed()
            with pytest.raises(xy.StageError, match="home"):
                await stage.move_to(5, 5)
            await stage.home()
            for x, y in ((5, 2), (3, 4), (3, 4), (22, 1)):
                assert await stage.move_to(x, y) == pytest.approx((x, y), abs=1 / MM)
                assert board.shaft(X) / MM == pytest.approx(x, abs=0.005)
                assert board.shaft(Y) / MM == pytest.approx(y, abs=0.005)
            assert not board.lib.sim_register(X, 0x10) >> 8 & 31 > 3  # holding current again
        async with stage_on(board, (22 * MM, MM)) as stage:  # a new session: place kept
            assert stage.homed() and stage.position() == pytest.approx((22, 1), abs=1 / MM)
            await stage.move_to(21, 2)

    play(board, monkeypatch, work())


def test_stand_homes_turns_on_and_finds_lost_steps(board, monkeypatch):
    cfg = stand_cfg()

    def free(*_):
        return None

    async def work():
        async with stand_on(board, cfg) as stand:
            await stand.home()
            assert [a.mm() for a in stand.axes] == pytest.approx((0, 0), abs=0.05)
            for tilt, turn in ((55, 90), (30, 45), (0, 359), (12, 0), (12, 350)):
                got = await stand.move_to(tilt, turn, free)
                assert got[0] == pytest.approx(tilt, abs=0.05)
                assert (got[1] - turn + 180) % 360 - 180 == pytest.approx(0, abs=0.05)
            assert stand.counts()[1] > 2 * 8000  # over the home notch without stopping
            assert (await stand.check_home(free))["ok"]
            await stand.move_to(30, 90, free)
            board.lib.sim_push(TILT, 32)  # four full steps lost
            check = await stand.check_home(free)
            assert not check["tilt"]["ok"] and check["turn"]["ok"]
            assert check["tilt"]["off_deg"] == pytest.approx(-32 / 49.52, abs=0.2)

    play(board, monkeypatch, work())


def test_stage_and_stand_share_the_board(board, monkeypatch):
    cfg = stand_cfg()

    async def work():
        async with stage_on(board, (MM, MM)) as stage, stand_on(board, cfg, 2, 10) as stand:
            await asyncio.gather(stage.home(), stand.home())
            await asyncio.gather(stage.move_to(2, 2), stand.move_to(10, 20, lambda *_: None))
            assert stage.position() == pytest.approx((2, 2), abs=1 / MM)

    play(board, monkeypatch, work())


@pytest.mark.parametrize("fault", ["cable", "power", "power_blink", "chip", "chip_hot", "restart", "hang", "no_answer"])
def test_faults_in_the_middle_of_a_move(board, monkeypatch, fault):
    async def work():
        stage = stage_on(board)
        async with stage:
            await stage.home()

            async def strike():
                await asyncio.sleep(2)
                assert abs(board.shaft(X) / MM - 10) > 1
                {
                    "cable": lambda: setattr(board, "plugged", False),
                    "power": lambda: board.lib.sim_power(0),
                    "power_blink": lambda: (board.lib.sim_power(0), board.lib.sim_power(1)),
                    "chip": lambda: board.lib.sim_chip(X, 1),
                    "chip_hot": lambda: board.lib.sim_chip_error(X),
                    "restart": board.lib.sim_restart,
                    "hang": board.lib.sim_hang,
                    "no_answer": lambda: setattr(board, "lose", 1),
                }[fault]()

            hit = asyncio.create_task(strike())
            with pytest.raises(xy.StageError):
                await stage.move_to(10, 10)
            await hit
        board.plugged = True
        board.lib.sim_power(1)
        board.run(2.5)
        at = board.shaft(X), board.shaft(Y)
        board.run(3)
        assert (board.shaft(X), board.shaft(Y)) == at and at[0] < 9 * MM  # standing, not at the target
        if fault == "hang":
            return
        x, y = stage.axes
        if fault in ("power", "power_blink", "chip", "chip_hot", "restart", "no_answer"):
            assert not x.homed()
        if fault == "power_blink":
            assert not y.homed() and "supply voltage low" in x.fault() and "motor off" in x.fault()
        if fault == "chip_hot":
            assert "motor driver error" in x.fault()
        board.lib.sim_chip(X, 0)
        board.run(0.3)
        async with stage:  # a new session works after homing
            if fault != "cable":  # there the board braked along the ramp and kept its count
                with pytest.raises(xy.StageError, match="home"):
                    await stage.move_to(5, 5)
            await stage.home()
            await stage.move_to(5, 5)
            assert board.shaft(X) / MM == pytest.approx(5, abs=0.005)

    play(board, monkeypatch, work())


@pytest.mark.parametrize("wire, shaft", [(1, 4), (3, 4), (2, 4), (0, 0.0)])
def test_homing_with_switch_faults(board, monkeypatch, wire, shaft):
    """1: outer wire broken, 3: both switches pressed, 2: inner wire broken. 0: started on the switch, which is fine."""

    async def work():
        async with stage_on(board, (shaft * MM - 400, 4 * MM)) as stage:
            board.lib.sim_wire(X, wire)
            board.run(0.01)
            before = board.shaft(X)
            if wire == 0:
                await stage.home()
                assert stage.position() == pytest.approx((1, 1), abs=1 / MM)
                return
            with pytest.raises(xy.StageError):
                await stage.home()
            assert not stage.axes[0].homed()
            if wire & 1:  # gave up soon, did not run through the travel
                assert abs(board.shaft(X) - before) <= CONTROL["home_release"]["x"] * MM + 1

    play(board, monkeypatch, work())


# ---- the firmware logic alone


def test_switch_blocks_one_way_only(board):
    board.place(X, 1000, 0, 3000)
    m = ready(board)
    for goal, flag in ((-9000, REVERSE), (99000, FORWARD)):
        m.set_target_position(goal)
        wait(board, m, lambda f=flag: m.get_misc_flags() & f)
        at = board.shaft(X)
        assert -8 < at < 0 or 3000 < at < 3008  # within the 0.1 ms the reading takes, and one more step
        assert m.get_misc_flags() & UNCERTAIN and m.get_error_status() == 0
        m.set_target_position(goal)
        board.run(0.5)
        assert board.shaft(X) == at  # further in: not one step
        here = m.get_current_position()
        m.set_target_position(here + (500 if flag == REVERSE else -500))
        wait(board, m, lambda h=here: abs(m.get_current_position() - h) == 500)
        assert not m.get_misc_flags() & flag


def test_pressed_at_start_and_both_pressed(board):
    board.place(X, -50, 0, 3000)
    m = ready(board)
    assert m.get_misc_flags() & REVERSE
    m.set_target_position(m.get_current_position() - 10)
    board.run(0.2)
    assert board.shaft(X) == -50
    board.lib.sim_wire(X, 3)
    board.run(0.01)
    for way in (100, -100):
        m.set_target_position(m.get_current_position() + way)
        board.run(0.2)
        assert board.shaft(X) == -50 and m.get_misc_flags() & (FORWARD | REVERSE) == FORWARD | REVERSE


def test_silence_stops_one_axis_along_the_ramp_and_keeps_the_count(board):
    link = ob.Board(board, "skr_pico")
    ready(board)
    x, y = ready(board), ready(board, "y")
    x.board = y.board = link
    for m in (x, y):
        m.set_target_position(100_000)
    for _ in range(20):  # only y is kept alive
        board.run(0.1)
        y.reset_command_timeout()
    at = board.shaft(X)
    board.run(0.9)
    y.reset_command_timeout()
    assert board.shaft(X) == at and board.lib.sim_enabled(X)  # stands and holds
    # 1 s at 4000 steps/s less the start, then a ramp of v^2 / 2a = 1000
    assert at - 5000 == pytest.approx(4000 * 1 - 1000 + 1000, rel=0.02)
    assert x.get_error_status() == SILENT | SAFE and not x.get_misc_flags() & 0x10
    assert x.get_current_position() == at - 5000
    assert y.get_error_status() == 0
    x.reset_command_timeout()
    board.run(1)
    y.reset_command_timeout()
    assert board.shaft(X) == at  # being heard again does not restart the move
    x.reset_command_timeout()
    with pytest.raises(ob.BoardError, match="safe start"):
        x.set_target_position(0)
    x.exit_safe_start()
    x.set_target_position(0)
    board.run(0.5)
    assert board.shaft(X) < at


def test_ramps_speed_and_exact_arrival(board):
    m = ready(board, speed=3200, ramp=6400)
    m.set_target_position(3200)
    seen = [(board.now, board.shaft(X))]
    while board.shaft(X) < 5000 + 3200:
        board.run(0.02)
        seen.append((board.now, board.shaft(X)))
        assert len(seen) < 100
        if len(seen) == 40:
            m.reset_command_timeout()
    times, steps = np.array(seen).T
    speed = np.diff(steps) / np.diff(times)
    assert 3100 <= max(speed) <= 3300 and min(speed) >= 0
    # 0.5 s up, 0.5 s down, half a second at full speed
    assert times[-1] - times[0] == pytest.approx(1.5, abs=0.05)
    board.run(0.5)
    assert board.shaft(X) == 5000 + 3200  # did not run past
    m.exit_safe_start()  # nobody spoke for a second
    for goal in (3201, 3199, 3199, 0):
        m.set_target_position(goal)
        wait(board, m, lambda g=goal: m.get_current_position() == g)
        board.run(0.2)
        assert board.shaft(X) == 5000 + goal
    m.set_target_position(3000)
    board.run(0.3)
    m.set_target_position(100)  # turned back in the middle of a move
    wait(board, m, lambda: m.get_current_position() == 100)
    board.run(0.2)
    assert board.shaft(X) == 5100
    m.exit_safe_start()
    m.set_target_position(4000)
    wait(board, m, lambda: m.get_current_position() > 1000)
    here = m.get_current_position() + 30
    m.set_target_position(here)  # too near to stop in time: past it along the ramp and back, no sudden stop
    farthest = 0
    for _ in range(200):
        board.run(0.01)
        m.reset_command_timeout()
        farthest = max(farthest, m.get_current_position())
    assert farthest > here + 100 and m.get_current_position() == here and board.shaft(X) == 5000 + here


def test_count_over_long_turns(board):
    m = ready(board, "turn", speed=10000, ramp=50000, ma=245)
    board.place(TURN, 0, turn=8000, notch=400)
    m.set_target_position(50 * 8000)
    wait(board, m, lambda: m.get_current_position() == 400_000)
    assert board.shaft(TURN) == 400_000
    board.lib.sim_count(TURN, 2**31 - 5000)  # as after 268,000 turns
    m.set_target_position(2**31 - 1)
    wait(board, m, lambda: m.get_current_position() == 2**31 - 1)
    assert board.shaft(TURN) == 404_999 and m.get_error_status() == 0
    with pytest.raises(ob.BoardError, match="bad value"):
        m.set_target_position(2**31)
    assert not m.get_misc_flags() & REVERSE
    m.go_home(0)
    wait(board, m, lambda: not m.get_misc_flags() & HOMING)
    assert m.get_current_position() == 0 and not m.get_misc_flags() & UNCERTAIN
    assert board.shaft(TURN) % 8000 in (0, 1)


def test_nothing_moves_before_the_settings_are_read_back():
    board = SimBoard()
    board.lib.sim_power(0)
    board.lib.sim_restart()
    m = ob.Motor(ob.Board(board, "skr_pico"), "x", "normal", 1, 1, 1)
    board.run(0.3)
    assert m.get_error_status() & SUPPLY and m.get_misc_flags() & UNCERTAIN
    m.set_max_speed(10**7)
    m.set_max_acceleration(10**6)
    m.set_current_limit(5)
    for call in (m.energize, m.exit_safe_start, lambda: m.set_target_position(5), lambda: m.go_home(0)):
        with pytest.raises(ob.BoardError, match="supply voltage low"):
            call()
    assert m.get_error_status() & SAFE
    assert not any(board.lib.sim_enabled(i) for i in range(4))
    board.lib.sim_power(1)
    board.run(0.3)
    assert board.lib.sim_register(X, 0x6C) >> 24 & 15 == 5 and board.lib.sim_register(X, 0x00) == 0x1C4
    assert not any(board.lib.sim_enabled(i) for i in range(4))  # set up, but nobody asked for current
    with pytest.raises(ob.BoardError, match="motor off"):
        m.set_target_position(5)


@pytest.mark.parametrize("fault", [1, 2, 3])
def test_a_driver_that_does_not_take_its_settings_stays_off(fault):
    """Silent; one write lost (the write counter tells); step size reads back wrong."""
    board = SimBoard()
    board.lib.sim_power(0)
    board.lib.sim_chip(X, fault)
    board.run(0.2)
    board.lib.sim_power(1)
    board.run(0.5)
    link = ob.Board(board, "skr_pico")
    x, y = (ob.Motor(link, name, "normal", 1, 1, 1) for name in "xy")
    assert x.get_error_status() & DRIVER and not y.get_error_status() & DRIVER
    x.set_max_speed(10**7)
    x.set_max_acceleration(10**6)
    x.set_current_limit(2)
    with pytest.raises(ob.BoardError, match="motor driver error"):
        x.energize()
    assert not board.lib.sim_enabled(X)


def test_a_short_gap_in_the_supply_is_seen(board):
    x, y = ready(board), ready(board, "y")
    y.go_home(0)
    wait(board, y, lambda: not y.get_misc_flags() & HOMING)
    x.reset_command_timeout()
    board.lib.sim_power(0)
    board.lib.sim_power(1)
    board.run(0.12)
    for i, m in ((X, x), (Y, y)):
        assert m.get_misc_flags() & (UNCERTAIN | ENERGIZED) == UNCERTAIN and not board.lib.sim_enabled(i)
        assert m.get_error_status() & (OFF | SUPPLY | SAFE) == OFF | SUPPLY | SAFE
        assert board.lib.sim_register(i, 0x6C) >> 24 & 15 == 5  # settings are back
    x.energize()
    x.exit_safe_start()
    assert x.get_error_status() == 0 and x.get_misc_flags() & UNCERTAIN


def test_silent_drivers_do_not_hold_up_the_main_loop(board):
    """Each unanswered request takes up to 4 ms on the chip."""
    board.lib.sim_power(0)
    board.run(0.2)
    before = board.lib.sim_unanswered()
    board.run(1)
    assert 40 <= board.lib.sim_unanswered() - before <= 80


def per_degree(name):
    axis = stand_cfg()[name]
    return axis["motor_steps"] * axis["microsteps"] * axis["gear_ratio"] / 360


@pytest.mark.parametrize("open_ms", [10, 21, 30, 60, 1000])
def test_a_loose_switch_wire_does_not_make_a_false_zero(board, monkeypatch, open_ms):
    """The tilt, on its way home from 50 degrees, sees its switch wire open for a moment."""
    cfg = stand_cfg()

    async def work():
        async with stand_on(board, cfg, tilt=50) as stand:

            async def loose():
                await asyncio.sleep(2)
                board.lib.sim_wire(TILT, 1)
                await asyncio.sleep(open_ms / 1000)
                board.lib.sim_wire(TILT, 0)

            wire = asyncio.create_task(loose())
            try:
                await stand.home()
            except xy.StageError:
                assert not stand.homed()
                assert board.shaft(TILT) / per_degree("tilt") > 30  # gave up near by, did not go on to the switch
            else:
                real = board.shaft(TILT) / per_degree("tilt") + cfg["tilt"]["home_offset_deg"]
                assert real == pytest.approx(stand.position()[0], abs=0.05)
            await wire

    play(board, monkeypatch, work())


def test_a_wire_that_opens_twice_is_not_taken_for_the_switch(board):
    m = ready(board)
    board.place(X, 15000)
    m.go_home(0)
    for closed_ms in (250, 0):  # the second time within the 500 steps in which the switch has to come back
        wait(board, m, lambda: m.get_misc_flags() & HOMING and board.shaft(X) < 14000)
        board.lib.sim_wire(X, 1)
        board.run(0.08 if closed_ms else 0.4)
        board.lib.sim_wire(X, 0)
        board.run(closed_ms / 1000)
        m.reset_command_timeout()
    wait(board, m, lambda: not m.get_misc_flags() & HOMING)
    assert m.get_misc_flags() & UNCERTAIN


@pytest.mark.parametrize("axis, name", [(X, "x"), (TILT, "tilt"), (TURN, "turn")])
def test_homing_with_real_switch_play(board, axis, name):
    """The lever presses up to 0.8 mm further in than it lets go: 1.4 degrees at the tilt, about 2 at the turn."""
    cfg = {"x": STAGE, **stand_cfg()}[name]
    per = MM if name == "x" else per_degree(name)
    if name == "turn":
        board.place(TURN, 3000, turn=8000, notch=20 * per)
    else:
        board.place(axis, 10 * per)
    board.lib.sim_differential(axis, {"x": 0.8, "tilt": 1.43, "turn": 2}[name] * per)
    m = ob.motors({name: cfg}, CONTROL, ob.Board(board, "skr_pico"))[0]
    m.set_target_velocity(0)
    m.set_max_speed(round(cfg["speed_mm_s"] * per * 10_000))
    m.set_max_acceleration(round(cfg["accel_mm_s2"] * per * 100))
    m._do("current", 243)
    m.energize()
    m.exit_safe_start()
    m.go_home(0)
    wait(board, m, lambda: not m.get_misc_flags() & HOMING)
    assert m.get_misc_flags() & UNCERTAIN == 0 and abs(board.shaft(axis)) <= 1


def test_homing_the_full_travel_is_in_time(board, monkeypatch):
    """25 mm away and the full play of the switch, within the time limit of stage.py."""

    async def work():
        async with stage_on(board, (24.9 * MM, MM)) as stage:
            board.lib.sim_differential(X, 0.8 * MM)
            await stage.home()
            assert stage.position() == pytest.approx((1, 1), abs=1 / MM)

    play(board, monkeypatch, work())


@pytest.mark.parametrize("start", [5, 24.9, 25.5])
@pytest.mark.parametrize("ms", [3, 10, 30])
@pytest.mark.parametrize("play_mm", [0.05, 0.3, 0.8])
def test_bouncing_contacts_do_not_spoil_homing(board, monkeypatch, start, ms, play_mm):
    """Also from the inner switch, whose bounce on release once looked like a second press there."""

    async def work():
        stage = stage_on(board, (start * MM, 4 * MM))
        board.lib.sim_bounce(ms * 40)
        board.lib.sim_differential(X, play_mm * MM)
        board.lib.sim_differential(Y, play_mm * MM)
        async with stage:
            await stage.home()
            assert stage.position()[0] == pytest.approx(board.shaft(X) / MM, abs=0.02)

    try:
        play(board, monkeypatch, work())
    finally:
        board.lib.sim_bounce(0)


@pytest.mark.parametrize("start", [10, 24.5, 25.5])
def test_homing_the_wrong_way_stops_at_the_other_switch(board, monkeypatch, start):
    """Motor turns against the config; also when it starts just before the inner switch, or on it."""

    async def work():
        stage = stage_on(board, (start * MM, 4 * MM))
        stage.axes[0].tic.reversed = True
        async with stage:
            with pytest.raises(xy.StageError):
                await stage.home()
            assert not stage.axes[0].homed()
            limit = 25 if start < 25 else start + CONTROL["home_release"]["x"]
            assert board.shaft(X) / MM <= limit + 0.01

    play(board, monkeypatch, work())


def test_no_homing_before_the_direction_was_checked(board, monkeypatch):
    assert set(xy.load("controller")["direction"].values()) == {None}  # nothing checked yet
    cfg = stand_cfg()

    async def work():
        async with stand_on(board, cfg) as stand:
            stand.axes[0].tic.direction = None
            before = board.shaft(TILT)
            with pytest.raises(xy.StageError, match="direction was checked by hand"):
                await stand.home()
            assert board.shaft(TILT) == before

    play(board, monkeypatch, work())
    link = ob.Board(board, "skr_pico")
    for wrong in ({"x": "normal"}, dict.fromkeys(ob.AXES, "forward")):
        with pytest.raises(SystemExit, match="direction"):
            ob.motors({"x": STAGE}, CONTROL | {"direction": wrong}, link)
    assert ob.motors({"x": STAGE}, CONTROL | {"direction": dict.fromkeys(ob.AXES, "reversed")}, link)[0].reversed


def test_a_new_session_waits_until_the_motor_stands(board, monkeypatch):
    """A program was killed in the middle of a move; the next one must not lower the current while it still runs."""

    async def work():
        async with stage_on(board) as stage:
            await stage.home()
        for tic in (a.tic for a in stage.axes):
            tic.set_current_limit(5)
            tic.exit_safe_start()
            tic.set_target_position(round(20 * MM))
        board.run(0.7)  # no word from anybody
        current = xy.Axis.hold

        def hold(axis):
            i = "xy".index(axis.tic.axis)
            at = board.shaft(i)
            board.run(0.05)
            assert board.shaft(i) == at, "holding current on a moving motor"
            current(axis)

        monkeypatch.setattr(xy.Axis, "hold", hold)
        async with xy.Stage(*(a.tic for a in stage.axes), STAGE, lambda m: None) as again:
            assert again.homed()
            await again.move_to(5, 5)

    play(board, monkeypatch, work())


def test_the_stand_waits_for_standstill_too(board, monkeypatch):
    cfg = stand_cfg()

    async def work():
        async with stand_on(board, cfg) as stand:
            await stand.home()
        tilt = stand.axes[0].tic
        tilt.exit_safe_start()
        tilt.set_target_position(2500)
        board.run(1.1)  # braking since 0.1 s
        assert board.shaft(TILT) < 2500
        seen, hold = [], xy.Axis.hold

        def watched(axis):
            seen.append((board.shaft(TILT), board.run(0.05), board.shaft(TILT)))
            hold(axis)

        monkeypatch.setattr(xy.Axis, "hold", watched)
        async with st.Stand(*(a.tic for a in stand.axes), cfg, lambda m: None):
            assert seen and all(before == after for before, _, after in seen)

    play(board, monkeypatch, work())


@pytest.mark.parametrize("offset_ms", range(0, 40, 3))
def test_reset_drivers_are_switched_off_at_once(offset_ms):
    """SKR Pico: a gap in the 24 V. Until it is noticed the drivers hold with their full current."""
    board = SimBoard()
    board.sleep = board.run
    motors = [ready(board, name) for name in ob.AXES]
    for m in motors:
        m.reset_command_timeout()
    board.run(offset_ms / 1000)
    board.lib.sim_power(0)
    board.lib.sim_power(1)
    board.run(0.012)
    assert not any(board.lib.sim_enabled(i) for i in range(4))
    board.run(0.5)
    for m in motors:
        assert m.get_error_status() & (OFF | SUPPLY) and m.get_misc_flags() & UNCERTAIN
        m.energize()  # all four set up again


def test_homing_is_not_fooled_by_a_disturbance(board):
    m = ready(board)
    m.go_home(0)
    board.run(0.5)
    board.lib.sim_wire(X, 1)
    board.run(0.005)
    board.lib.sim_wire(X, 0)
    assert board.shaft(X) > 1000
    wait(board, m, lambda: not m.get_misc_flags() & HOMING)
    assert abs(board.shaft(X)) <= 1 and m.get_misc_flags() == ENERGIZED


def test_silence_ends_homing(board):
    m = ready(board, ramp=80000)
    board.place(X, 9000, 0)
    m.go_home(0)
    board.run(1.5)
    at = board.shaft(X)
    assert at > 4000 and m.get_misc_flags() == ENERGIZED | UNCERTAIN
    assert m.get_error_status() == SILENT | SAFE
    board.run(1)
    assert board.shaft(X) == at


def test_single_damaged_driver_answers_do_not_stop_a_move(board):
    m = ready(board)
    m.set_target_position(3000)
    for _ in range(10):
        board.lib.sim_spoil(1)
        board.run(0.05)
        m.reset_command_timeout()
    m.set_current_limit(2)
    wait(board, m, lambda: m.get_current_position() == 3000)
    assert m.get_error_status() == 0


@pytest.mark.parametrize("tic_ma, setting", [(634, 14), (343, 7), (174, 3)])
def test_current_in_rms(board, tic_ma, setting):
    """The settings of the table in DevLog-009, section 2."""
    m = ob.Motor(ob.Board(board, "skr_pico"), "x", "normal", 1, 1, 1)
    m.set_current_limit(xy.current_code(tic_ma))
    assert board.lib.sim_register(X, 0x10) == setting << 8 | setting
    with pytest.raises(ob.BoardError, match="over the limit of this motor"):
        m._do("current", 451)
    turn = ob.Motor(m.board, "turn", "normal", 1, 1, 1)
    turn._do("current", 250)
    with pytest.raises(ob.BoardError, match="over the limit of this motor"):
        turn._do("current", 251)


def test_reversed_axis(board):
    m = ready(board)
    m.reversed = True  # as direction: reversed in the config
    with pytest.raises(ob.BoardError, match="motor off"):
        m.energize()
    m.deenergize()
    m.energize()
    m.exit_safe_start()
    m.set_target_position(m.get_current_position() + 100)
    board.run(0.9)
    assert board.shaft(X) == 4900 and m.get_misc_flags() & UNCERTAIN


# ---- the line protocol


def line(text):
    return f"{text}*{ob.crc8(text.encode()):02X}\n".encode()


def test_damaged_lines_do_nothing(board):
    m = ready(board)
    good = line("7 go x 500")
    for bad in (good.replace(b"500", b"900"), b"7 go x 500\n", good[:-2] + b"\n", b"\x00" + good, b"\xff\xfe\n", b"*\n",
                b"*00\n", b"9" * 300 + b"\n", b"9" * 300 + good):  # fmt: skip
        assert board.raw(bad).startswith(b"? error"), bad
    for text in ("7", "7 go", "7 go x", "7 go x 5 5", "7 go q 5", "7 go xy 5", "7 go x 5x", "7 go x --5", "7 go x 1e3",
                 "7 go x 99999999999", "x go x 5", "-1 go x 5", "7 jump x 5", "7 speed x -5", "7 speed x 0",
                 "7 speed x 100010000", "7 ramps x 1 1", "7 home x 0 10000 10000 5", "7 home t 1 10000 10000 5",
                 "7 home x -1 10000 10000 0", "7 energize x 2 skr_pico", "7 energize x 0", "7 go x 1 2 3 4 5 6 7 8 9"):  # fmt: skip
        assert b" error " in board.raw(line(text)), text
    board.run(0.5)
    assert board.shaft(X) == 5000 and m.get_misc_flags() & HOMING == 0
    m.exit_safe_start()
    assert board.raw(line("7 status x")[:4]) == b""
    m.set_target_position(500)  # the half line before it is closed by the driver
    wait(board, m, lambda: m.get_current_position() == 500)


def test_random_characters_never_move_anything(board):
    m, rng = ready(board), np.random.default_rng(1)
    for _ in range(300):
        board.raw(rng.integers(0, 256, 200, dtype=np.uint8).tobytes() + b"\n")
    assert board.shaft(X) == 5000 and m.get_misc_flags() == ENERGIZED | UNCERTAIN


def test_driver_reports_damage_and_stale_answers(board):
    m = ready(board)
    board.damage = 1
    with pytest.raises(ob.BoardError, match="no answer"):
        m.set_target_position(500)
    board.run(0.5)
    assert board.shaft(X) == 5000
    m.exit_safe_start()
    board.lines += [b"3 ok 9 9 9*00\n", b"garbage\n", line("65000 ok 1 2 3")]  # late and damaged answers are skipped
    assert m.get_current_position() == 0


@pytest.mark.parametrize("fitted", ["skr_pico", "own_board"])
@pytest.mark.parametrize("mark", [OPEN, HIGH, UNCLEAR])
@pytest.mark.parametrize("named", ["skr_pico", "own_board"])
def test_a_board_mix_up_never_gives_too_much_current(fitted, mark, named):
    """Every pairing of real resistors, mark and settings file. 448 mA asked."""
    board, said = SimBoard(fitted, mark), {OPEN: "skr_pico", HIGH: "own_board"}.get(mark)
    if said and said != named:
        with pytest.raises(ob.BoardError, match=f"says it is {said}, config/stage.yaml says {named}"):
            ob.Board(board, named)
        board.raw(line("1 current x 448") + line("2 speed x 10000000") + line("3 ramps x 100000 100000"))
        assert b"3 ok" in board.raw(line("3 ramps x 100000 100000"))
        answer = board.raw(line(f"4 energize x 0 {named}"))  # a program that skips the check: the firmware refuses too
        assert b"error the settings name another board" in answer
        assert not board.lib.sim_enabled(X) and board.lib.sim_milliamps(X) == 0
        return
    log = []
    m = ob.Motor(ob.Board(board, named, log.append), "x", "normal", 1, 1, 1)
    m.set_max_speed(10**7)
    m.set_max_acceleration(10**6)
    m.set_current_limit(xy.current_code(634))
    m.energize()
    ma = board.lib.sim_milliamps(X)
    if (fitted, mark, named) == ("skr_pico", HIGH, "own_board"):
        assert ma == pytest.approx(1.85 * 448, rel=0.03)  # mark and settings both wrong: the one case left
    elif (fitted, said) == (named, named) or fitted == "skr_pico":
        assert ma == pytest.approx(448, rel=0.03)
    else:
        assert ma == pytest.approx(448 * 0.13 / 0.24, rel=0.03)  # half: weak, but harmless
    assert bool(log) == (mark == UNCLEAR)
    with pytest.raises(ob.BoardError, match="unknown board name"):
        m._do("energize", 0, "pico")


@pytest.mark.parametrize("tic_ma, setting", [(634, 26), (343, 14), (174, 6)])
def test_current_on_our_own_board(tic_ma, setting):
    """The settings of the table in DevLog-010, section 4; the VREF pin, on ground there, must not count."""
    board = SimBoard("own_board")
    m = ob.Motor(ob.Board(board, "own_board"), "x", "normal", 1, 1, 1)
    m.set_current_limit(xy.current_code(tic_ma))
    assert board.lib.sim_register(X, 0x10) == setting << 8 | setting
    assert board.lib.sim_register(X, 0x00) & 1 == 0


def test_own_board_measures_the_supply():
    board = SimBoard("own_board")
    board.sleep = board.run
    m = ready(board)
    board.lib.sim_power(0)
    board.run(0.002)  # at once, without waiting for a driver to be asked
    assert not board.lib.sim_enabled(X) and m.get_error_status() & SUPPLY and m.get_misc_flags() & UNCERTAIN


def test_checksum_against_the_datasheet_rule():
    """Section 4.2 of the TMC2209 datasheet, written out bit by bit; and the C and Python versions agree by talking."""

    def slow(data):
        crc = [0] * 8
        for byte in data:
            for bit in range(8):
                new = crc[7] ^ (byte >> bit & 1)
                crc = [new, crc[0] ^ new, crc[1] ^ new, *crc[2:7]]
        return sum(b << i for i, b in enumerate(crc))

    for data in (b"\x05\x00\x01", b"12 status x", bytes(range(256))):
        assert ob.crc8(data) == slow(data)


# ---- choosing the controller


def test_controller_choice(board, monkeypatch, tmp_path):
    load = xy.load
    monkeypatch.setattr(xy, "LOCK", tmp_path / "motors.lock")
    monkeypatch.setattr(xy, "take_lock", lambda: None)
    monkeypatch.setitem(ob._boards, "abc", ob.Board(board, "skr_pico"))

    def choose(**values):
        monkeypatch.setattr(xy, "load", lambda s, *a: load(s, *a) | (values if s == "controller" else {}))

    assert load("controller")["kind"] == "pololu"  # the default
    choose(kind="one_board", serial="abc")
    stage, stand = xy.connect(STAGE), st.connect(stand_cfg())
    assert [a.tic.axis for a in (*stage.axes, *stand.axes)] == ["x", "y", "t", "r"]
    assert stage.axes[0].tic.board is stand.axes[1].tic.board
    choose(kind="one_board", serial="")
    with pytest.raises(SystemExit, match="serial number"):
        xy.connect(STAGE)
    choose(kind="own")
    for connect, cfg in ((xy.connect, STAGE), (st.connect, stand_cfg())):
        with pytest.raises(SystemExit, match="pololu or one_board"):
            connect(cfg)


def test_config_fits_the_board():
    """Speeds the firmware accepts, and homing slow enough for the home check of stand.py."""
    cfg = stand_cfg()
    for name, axis in {"x": STAGE, "y": STAGE, "tilt": cfg["tilt"], "turn": cfg["turn"]}.items():
        motor = ob.motors({name: axis}, CONTROL, board=object())[0]
        per = axis["motor_steps"] * axis["microsteps"] * axis["gear_ratio"] / axis["thimble_mm_per_turn"]
        assert 1 <= axis["speed_mm_s"] * per <= 10_000 and axis["accel_mm_s2"] * per >= 10
        assert 10_000 <= motor.away < motor.toward <= 100_000_000
        most = int(re.search(rf"\{{'{motor.axis}'.*, (\d+)\}}", (FIRMWARE / "board.h").read_text())[1])
        assert ob.rms(xy.T500_MA[xy.current_code(axis["move_current_ma"])]) <= most
