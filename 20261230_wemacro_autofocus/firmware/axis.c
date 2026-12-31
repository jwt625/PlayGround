#include "axis.h"

#include <stddef.h>

#define ONE ((uint32_t)TICK_HZ << 16) // phase of one step

void axis_init(axis_t *a, bool has_forward) {
    // a switch counts as pressed until it has been read
    *a = (axis_t){.uncertain = true, .silent = true, .safe_start = true, .broken = DRIVER,
                  .has_forward = has_forward, .reverse = {true, 0}, .forward = {has_forward, 0}};
}

uint32_t axis_errors(const axis_t *a) {
    return (a->energized ? 0 : OFF) | a->broken | a->cause | (a->silent ? SILENT : 0) | (a->safe_start ? SAFE_START : 0);
}

uint32_t axis_flags(const axis_t *a) {
    return (a->energized ? ENERGIZED : 0) | (a->uncertain ? UNCERTAIN : 0) | (a->forward.on ? FORWARD_LIMIT : 0) |
           (a->reverse.on ? REVERSE_LIMIT : 0) | (a->mode >= HOME_TOWARD ? HOMING : 0);
}

// ---- motion

static void stand_still(axis_t *a) {
    a->speed = 0;
    a->phase = 0;
}

static void lose(axis_t *a) {
    stand_still(a);
    a->mode = STOP;
    a->uncertain = true;
}

static uint32_t magnitude(int32_t speed) { return speed < 0 ? -(uint32_t)speed : (uint32_t)speed; }

// True if the ramp needs more than `steps` to stop.
static bool too_fast(const axis_t *a, uint64_t steps) {
    uint64_t v = magnitude(a->speed) >> 12; // steps/s x 16
    return v * v > steps * a->decel * 512;  // v^2 > 2 a d
}

static void read_switch(switch_t *s, bool raw) {
    if (raw == s->on)
        s->changed = 0;
    else if (++s->changed >= SWITCH_TICKS) {
        s->on = raw;
        s->changed = 0;
    }
}

static bool pressed(const axis_t *a, int side) { return side < 0 ? a->reverse.on : a->forward.on; }

static void arrived(axis_t *a) { // at the home switch
    stand_still(a);
    a->mode = HOME_WAIT;
    a->wait = HOME_WAIT_MS;
}

static void released(axis_t *a) { // it let go
    stand_still(a);
    a->steps_left = a->most_steps;
    if (!a->second) {
        a->second = true;
        a->first_edge = a->position;
        a->mode = HOME_AGAIN;
        return;
    }
    int64_t apart = (int64_t)a->position - a->first_edge;
    if ((apart < 0 ? -apart : apart) > a->most_steps / 16) { // two different places: not the switch
        lose(a);
        return;
    }
    a->mode = STOP;
    a->position = 0;
    a->uncertain = false;
}

int axis_tick(axis_t *a, bool reverse_raw, bool forward_raw) {
    read_switch(&a->reverse, reverse_raw);
    if (a->has_forward) read_switch(&a->forward, forward_raw);

    if (a->mode == HOME_AWAY && !pressed(a, a->home_side)) {
        released(a);
        return 0;
    }
    if ((a->mode == HOME_TOWARD || a->mode == HOME_AGAIN) && a->has_forward) {
        bool far = pressed(a, -a->home_side);
        a->far_ticks = far ? 0 : a->far_ticks + 1;
        if (a->far_ticks > 50 * TICK_HZ / 1000) a->far_side_free = true;
        if (far && a->far_side_free) { // reached the far end: the motor turns the wrong way
            lose(a);
            return 0;
        }
    }
    if (!a->energized || a->speed == 0) return 0;
    int way = a->speed < 0 ? -1 : 1;
    if (pressed(a, way)) { // before every step; away from the switch stays possible
        if ((a->mode == HOME_TOWARD || a->mode == HOME_AGAIN) && way == a->home_side)
            arrived(a);
        else
            lose(a);
        return 0;
    }
    a->phase += magnitude(a->speed);
    if (a->phase < ONE) return 0;
    // a switch that does not let go, is not there again, or a far one still pressed: broken wire or wrong direction
    bool short_way = a->mode == HOME_AWAY || a->mode == HOME_AGAIN || (a->mode == HOME_TOWARD && a->has_forward && !a->far_side_free);
    if (short_way && a->steps_left-- == 0) {
        lose(a);
        return 0;
    }
    a->phase -= ONE;
    a->position = (int32_t)((uint32_t)a->position + (uint32_t)way);
    if (a->mode == GO && a->position == a->target && !too_fast(a, 4)) stand_still(a);
    return way;
}

static void ramp(axis_t *a, int32_t want) {
    bool slower = a->speed != 0 && ((a->speed > 0) != (want > 0) || magnitude(want) < magnitude(a->speed));
    int64_t change = slower ? a->slower : a->faster;
    if ((a->speed > 0 && want < 0) || (a->speed < 0 && want > 0)) want = 0; // stand still before reversing
    if (a->speed < want)
        a->speed = a->speed + change < want ? (int32_t)(a->speed + change) : want;
    else
        a->speed = a->speed - change > want ? (int32_t)(a->speed - change) : want;
    if (a->speed == 0) a->phase = 0;
}

void axis_ms(axis_t *a) {
    if (a->quiet < SILENCE_MS)
        a->quiet++;
    else if (!a->silent) { // the program is gone: stop along the ramp, keep holding
        a->silent = a->safe_start = true;
        a->mode = STOP;
    }
    if (!a->energized) return;
    int32_t want = 0;
    switch (a->mode) {
    case STOP:
        break;
    case GO: {
        int64_t left = (int64_t)a->target - a->position;
        bool toward = (left > 0 && a->speed > 0) || (left < 0 && a->speed < 0);
        if (left && !(toward && too_fast(a, (uint64_t)(left < 0 ? -left : left)))) want = left > 0 ? a->most : -a->most;
        break;
    }
    case HOME_TOWARD:
    case HOME_AGAIN:
        if (a->speed == 0 && pressed(a, a->home_side))
            arrived(a);
        else
            want = a->home_side * a->toward;
        break;
    case HOME_WAIT:
        // still pressed after the wait, or it was only a disturbance on the wire: then go on looking
        if (--a->wait) break;
        if (pressed(a, a->home_side)) {
            a->steps_left = a->most_steps;
            a->mode = HOME_AWAY;
        } else
            a->mode = a->second ? HOME_AGAIN : HOME_TOWARD;
        break;
    case HOME_AWAY:
        want = -a->home_side * a->away;
        break;
    }
    ramp(a, want);
}

// ---- driver

void axis_driver(axis_t *a, uint8_t broken) {
    if (broken && !a->broken) a->cause = broken;
    a->broken = broken;
    if (!broken) return;
    a->energized = false;
    a->safe_start = true;
    lose(a);
}

// ---- commands

static const char *not_ready(const axis_t *a) {
    if (a->broken & SUPPLY) return "supply voltage low";
    if (a->broken) return "motor driver error";
    if (!a->energized) return "motor off";
    if (a->safe_start) return "safe start";
    return NULL;
}

void axis_alive(axis_t *a) {
    a->quiet = 0;
    a->silent = false;
}

static bool convert(uint32_t steps_per_10000s, int32_t *speed) {
    if (steps_per_10000s < 10000 || steps_per_10000s > MAX_STEPS_S * 10000u) return false;
    *speed = (int32_t)(((uint64_t)steps_per_10000s << 16) / 10000);
    return true;
}

const char *axis_speed(axis_t *a, uint32_t value) {
    return convert(value, &a->most) ? NULL : "speed outside 1 to 10000 steps per second";
}

const char *axis_ramps(axis_t *a, uint32_t accel, uint32_t decel) {
    if (accel < 1000 || accel > 10000000 || decel < 1000 || decel > 10000000)
        return "ramp outside 10 to 100000 steps per second squared";
    a->decel = decel / 100;
    a->faster = (int32_t)(((uint64_t)accel << 16) / 100000); // divided here, not in the interrupt
    a->slower = (int32_t)(((uint64_t)decel << 16) / 100000);
    return NULL;
}

const char *axis_energize(axis_t *a, bool reversed) {
    if (a->broken) return not_ready(a);
    if (!a->most || !a->faster) return "speed and ramps not set";
    if (reversed != a->reversed) {
        if (a->energized) return "direction can only change with the motor off";
        a->reversed = reversed;
        a->uncertain = true;
    }
    a->energized = true;
    a->cause = 0;
    return NULL;
}

void axis_off(axis_t *a) {
    a->energized = false;
    a->safe_start = true;
    lose(a);
}

const char *axis_exit_safe_start(axis_t *a) {
    axis_alive(a);
    a->safe_start = false;
    const char *why = not_ready(a);
    if (why) a->safe_start = true;
    return why;
}

const char *axis_go(axis_t *a, int32_t target) {
    axis_alive(a);
    const char *why = not_ready(a);
    if (why) return why;
    a->target = target;
    a->mode = GO;
    return NULL;
}

const char *axis_home(axis_t *a, int side, uint32_t toward, uint32_t away, uint32_t most_steps) {
    axis_alive(a);
    const char *why = not_ready(a);
    if (why) return why;
    if (side > 0 && !a->has_forward) return "no forward limit switch";
    int32_t fast, slow;
    if (!convert(toward, &fast) || !convert(away, &slow) || !most_steps) return "bad homing values";
    a->toward = fast;
    a->away = slow;
    a->most_steps = a->steps_left = most_steps;
    a->second = a->far_side_free = false; a->far_ticks = 0;
    a->home_side = side < 0 ? -1 : 1;
    a->uncertain = true;
    a->mode = HOME_TOWARD;
    return NULL;
}

void axis_brake(axis_t *a) {
    axis_alive(a);
    a->mode = STOP;
}

void axis_halt(axis_t *a) {
    axis_alive(a);
    lose(a);
}
