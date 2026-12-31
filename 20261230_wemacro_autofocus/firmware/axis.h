// Motion of one motor, answering like a Pololu Tic. No hardware calls.
// axis_tick runs in the step interrupt, axis_ms once per millisecond in the same interrupt. Everything else is called
// from the main loop between hal_lock and hal_unlock.
#pragma once
#include <stdbool.h>
#include <stdint.h>

#define TICK_HZ 40000
#define MAX_STEPS_S 10000
#define SILENCE_MS 1000
#define HOME_WAIT_MS 20
#define SWITCH_TICKS 4 // equal readings before a switch counts as changed: 0.1 ms

// error bits, same places as in the Tic
enum { OFF = 1, DRIVER = 2, SUPPLY = 4, SILENT = 64, SAFE_START = 128 };
// flag bits, same places as in the Tic
enum { ENERGIZED = 1, UNCERTAIN = 2, FORWARD_LIMIT = 4, REVERSE_LIMIT = 8, HOMING = 16 };

// Homing: toward the switch, wait, away until it lets go. Then the same once more, now within a short distance, so that a
// loose wire cannot pass for the switch: toward again (HOME_AGAIN), wait, away. Zero is where it lets go the second time.
typedef enum { STOP, GO, HOME_TOWARD, HOME_AGAIN, HOME_WAIT, HOME_AWAY } axis_mode_t;

typedef struct {
    bool on;
    uint8_t changed;
} switch_t;

typedef struct {
    axis_mode_t mode;
    int32_t position, target;
    int32_t speed;                          // signed, steps/s x 65536
    uint32_t phase;                         // of the next step
    int32_t most, toward, away;             // steps/s x 65536
    uint32_t decel;                         // steps/s^2
    int32_t faster, slower;                 // the ramps as change of speed per ms
    switch_t reverse, forward;
    bool has_forward;
    int8_t home_side;                       // -1 reverse, 1 forward
    uint32_t most_steps, steps_left;        // within which the switch must let go, or be pressed again
    int32_t first_edge;                     // where it let go the first time
    bool second, far_side_free;             // second round; the other switch has been seen released
    uint32_t far_ticks;
    uint32_t wait, quiet;                   // ms
    bool energized, uncertain, silent, safe_start, reversed;
    uint8_t broken, cause;                  // DRIVER or SUPPLY: now; and what last cut the motor, until energized again
} axis_t;

void axis_init(axis_t *, bool has_forward);
int axis_tick(axis_t *, bool reverse_raw, bool forward_raw); // step to make now: -1, 0 or 1
void axis_ms(axis_t *);

uint32_t axis_errors(const axis_t *);
uint32_t axis_flags(const axis_t *);

void axis_driver(axis_t *, uint8_t broken); // 0 = driver set up and powered, else DRIVER or SUPPLY

// Commands. The text is the reason for a refusal, NULL if done.
void axis_alive(axis_t *);
const char *axis_speed(axis_t *, uint32_t steps_per_10000s);
const char *axis_ramps(axis_t *, uint32_t accel, uint32_t decel); // steps/s per 100 s
const char *axis_energize(axis_t *, bool reversed);
void axis_off(axis_t *);
const char *axis_exit_safe_start(axis_t *);
const char *axis_go(axis_t *, int32_t target);
const char *axis_home(axis_t *, int side, uint32_t toward, uint32_t away, uint32_t most_steps);
void axis_brake(axis_t *); // along the ramp, position kept
void axis_halt(axis_t *);  // at once, position uncertain
