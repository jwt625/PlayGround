#include "motors.h"

#include <stddef.h>
#include <string.h>

#include "hal.h"

axis_t axes[AXES];
const board_t *board = &BOARDS[MARK_UNCLEAR];
static uint32_t ticks;

// ---- step interrupt

uint32_t motors_tick(uint32_t pressed, uint32_t *backward) {
    uint32_t steps = 0;
    for (int i = 0; i < AXES; i++) {
        int way = axis_tick(&axes[i], pressed >> 2 * i & 1, pressed >> (2 * i + 1) & 1);
        if (way) steps |= 1u << i;
        if (way && (way < 0) != axes[i].reversed) *backward |= 1u << i;
        if (way && (way < 0) == axes[i].reversed) *backward &= ~(1u << i);
    }
    uint32_t turn = ticks++ % (TICK_HZ / 1000); // each axis has its own tick for the slower part
    if (turn < AXES) axis_ms(&axes[turn]);
    return steps;
}

uint32_t motors_on(void) {
    uint32_t on = 0;
    for (int i = 0; i < AXES; i++)
        if (axes[i].energized) on |= 1u << i;
    return on;
}

// ---- TMC2209, datasheet rev. 1.09 sections 4 and 5

enum { GCONF = 0x00, GSTAT = 0x01, IFCNT = 0x02, NODECONF = 0x03, IHOLD_IRUN = 0x10, TPOWERDOWN = 0x11, VACTUAL = 0x22,
       CHOPCONF = 0x6C };
// current from the sense resistors and not from the VREF pin (bit 0 clear), SpreadCycle, no standstill reduction by pin, step size from the register,
// step filter. SpreadCycle regulates small currents without the tuning run that StealthChop needs.
#define GCONF_VALUE (1u << 2 | 1u << 6 | 1u << 7 | 1u << 8)
// off time 5, hysteresis start 4, blanking 24 clocks, fine current range, 1/8 step, smoothed to 1/256
#define CHOPCONF_VALUE (5u | 4u << 4 | 1u << 15 | 1u << 17 | 5u << 24 | 1u << 28)
// One driver each time. A gap in the 24 V resets all four, so the next one asked tells: about 11 ms at most, 8 plus the
// 3 ms that one check takes on the line. Until then they would hold with full current.
#define POLL_MS 8
#define POLL_LOW_MS 25 // while the 24 V is known to be off: asking a silent driver takes up to 8 ms

static uint8_t scale[AXES]; // current setting 0 to 31
static bool current_set[AXES];
static uint32_t last_poll;
static int next_driver;

const char *board_refused(const char *name) {
    if (strcmp(name, BOARDS[MARK_OPEN].name) && strcmp(name, BOARDS[MARK_HIGH].name)) return "unknown board name";
    // an unclear mark fits both: the current is then right or too low
    if (board == &BOARDS[MARK_UNCLEAR] || !strcmp(name, board->name)) return NULL;
    return "the settings name another board than the mark on GPIO 22";
}

void motors_init(mark_t mark) {
    board = &BOARDS[mark];
    for (int i = 0; i < AXES; i++) {
        axis_init(&axes[i], WIRING[i].forward_switch >= 0);
        scale[i] = 0;
        current_set[i] = false;
    }
    ticks = last_poll = 0;
    next_driver = 0;
}

uint8_t crc8(const uint8_t *data, int size) {
    uint8_t crc = 0;
    while (size--) {
        uint8_t byte = *data++;
        for (int bit = 0; bit < 8; bit++, byte >>= 1) crc = (uint8_t)(crc << 1 ^ ((crc >> 7 ^ (byte & 1)) ? 7 : 0));
    }
    return crc;
}

static bool read_register(int i, uint8_t reg, uint32_t *value) {
    uint8_t ask[4] = {0x05, WIRING[i].driver, reg}, reply[8];
    ask[3] = crc8(ask, 3);
    for (int attempt = 0; attempt < 2; attempt++) {
        if (hal_uart(ask, 4, reply, 8) && reply[0] == 0x05 && reply[1] == 0xFF && reply[2] == reg &&
            reply[7] == crc8(reply, 7)) {
            *value = (uint32_t)reply[3] << 24 | (uint32_t)reply[4] << 16 | (uint32_t)reply[5] << 8 | reply[6];
            return true;
        }
    }
    return false;
}

static bool write_register(int i, uint8_t reg, uint32_t value) {
    uint32_t before, after;
    uint8_t send[8] = {0x05, WIRING[i].driver, (uint8_t)(reg | 0x80), (uint8_t)(value >> 24), (uint8_t)(value >> 16),
                       (uint8_t)(value >> 8), (uint8_t)value};
    send[7] = crc8(send, 7);
    for (int attempt = 0; attempt < 2; attempt++) // writing twice does no harm
        if (read_register(i, IFCNT, &before) && hal_uart(send, 8, NULL, 0) && read_register(i, IFCNT, &after) &&
            (uint8_t)(after - before) == 1)
            return true;
    return false;
}

static bool write_current(int i) { return write_register(i, IHOLD_IRUN, scale[i] | (uint32_t)scale[i] << 8); }

// All settings, read back. The reset bit is cleared first, so a dropout in between shows at the end.
static bool set_up(int i) {
    uint32_t gconf, chopconf, status;
    return write_register(i, NODECONF, 2 << 8) && write_register(i, GSTAT, 7) &&
           write_register(i, GCONF, GCONF_VALUE) && write_register(i, CHOPCONF, CHOPCONF_VALUE) &&
           write_register(i, VACTUAL, 0) && write_register(i, TPOWERDOWN, 20) && write_current(i) &&
           read_register(i, GCONF, &gconf) && gconf == GCONF_VALUE && read_register(i, CHOPCONF, &chopconf) &&
           chopconf == CHOPCONF_VALUE && read_register(i, GSTAT, &status) && status == 0;
}

static void report(int i, uint8_t broken) {
    uint32_t key = hal_lock();
    axis_driver(&axes[i], broken);
    hal_unlock(key);
}

static void supply_lost(void) { // every driver may have lost its settings: all motors off first
    for (int i = 0; i < AXES; i++) report(i, SUPPLY);
}

static bool supply_known_low(void) {
    for (int i = 0; i < AXES; i++)
        if (axes[i].broken != SUPPLY) return false;
    return true;
}

static bool any_answers(void) {
    uint32_t value;
    for (int i = 0; i < AXES; i++)
        if (read_register(i, IFCNT, &value)) return true;
    return false;
}

void drivers_poll(uint32_t ms) {
    bool low = board->measures_supply && hal_vin_mv() < VIN_LOW_MV;
    if (!low && ms - last_poll < (supply_known_low() ? POLL_LOW_MS : POLL_MS)) return;
    last_poll = ms;
    int i = next_driver = (next_driver + 1) % AXES;
    uint32_t status = 0, gconf = 0;
    bool answered = !low && read_register(i, GSTAT, &status) && read_register(i, GCONF, &gconf);
    if (!low && !answered && supply_known_low()) return; // asking one is enough, each silence costs milliseconds
    if (low || (!answered && !any_answers())) { // no motor supply: every driver has lost its settings
        supply_lost();
        return;
    }
    if (answered && !axes[i].broken) {
        if (status == 0 && gconf == GCONF_VALUE) return;
        if (status == 2 && gconf == GCONF_VALUE)
            report(i, DRIVER); // shut down by heat or a short
        else
            supply_lost(); // reset, or its charge pump is low
    }
    if (!answered) report(i, DRIVER);
    // the motor is off by now
    if (answered) report(i, set_up(i) ? 0 : DRIVER);
}

const char *driver_current(int i, uint32_t ma) {
    if (ma > WIRING[i].most_ma) return "current over the limit of this motor";
    // I = (scale + 1) / 32 x 0.18 V / (sense + 20 mohm) / sqrt 2, datasheet section 9
    uint32_t steps = (uint32_t)(((uint64_t)ma * (board->sense_mohm + 20u) * 452548 + 900000000u) / 1800000000u);
    if (steps < 1 || steps > 32) return "current outside the range of the board";
    scale[i] = (uint8_t)(steps - 1);
    current_set[i] = true;
    if (axes[i].broken || write_current(i)) return NULL;
    report(i, DRIVER);
    return "motor driver error";
}

bool driver_current_set(int i) { return current_set[i]; }
