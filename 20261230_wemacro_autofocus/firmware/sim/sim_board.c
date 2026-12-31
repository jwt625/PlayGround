// Simulated board for the Mac: the real axis, driver and protocol code, with made-up motors, switches and TMC2209 chips.
// Built as a library by tests/test_one_board.py. Time only passes in sim_run.
#include <string.h>

#include "../hal.h"
#include "../motors.h"
#include "../protocol.h"

typedef struct {
    uint32_t reg[128];
    uint8_t count;
    int fault; // 1 silent although powered, 2 loses the current setting, 3 does not keep the step size
} chip_t;

static struct {
    double shaft;               // where the motor really is, in 1/8 steps
    double reverse_at, forward_at; // switch positions
    double turn, notch;         // for the turning axis: length of one turn, and of the home notch below 0
    double differential;         // the switch presses this much further in than it lets go
    bool held;
    int wire;                   // bit 0: reverse switch wire broken, bit 1: forward; reads as pressed
} world[AXES];
static chip_t chips[AXES];
static mark_t mark;
static int sense_mohm; // resistors really fitted
static bool powered, main_loop_hangs;
static uint32_t now_ticks, backward;
static uint32_t bounce, last_clean, edge_at[2 * AXES];
static int spoil;      // number of driver answers still to be damaged
static int unanswered; // requests to a silent driver since sim_new

static void chip_reset(chip_t *c) {
    int fault = c->fault;
    memset(c, 0, sizeof *c);
    c->fault = fault;
    c->reg[0x00] = 0x101; // reset values, datasheet section 5
    c->reg[0x01] = 1;
    c->reg[0x10] = 0x1F10;
    c->reg[0x6C] = 0x10000053;
}

void sim_restart(void) { // of the RP2040 only
    motors_init(mark);
    protocol_init();
    main_loop_hangs = false;
}

void sim_new(int fitted_mohm, int mark_read) {
    sense_mohm = fitted_mohm;
    mark = (mark_t)mark_read;
    memset(world, 0, sizeof world);
    memset(chips, 0, sizeof chips);
    powered = true;
    now_ticks = backward = 0;
    bounce = last_clean = 0;
    memset(edge_at, 0, sizeof edge_at);
    spoil = unanswered = 0;
    for (int i = 0; i < AXES; i++) chip_reset(&chips[i]);
    sim_restart();
}

void sim_power(int on) {
    if (on && !powered)
        for (int i = 0; i < AXES; i++) chip_reset(&chips[i]);
    powered = on;
}

void sim_axis(int i, double shaft, double reverse_at, double forward_at, double turn, double notch) {
    world[i].shaft = shaft;
    world[i].reverse_at = reverse_at;
    world[i].forward_at = forward_at;
    world[i].turn = turn;
    world[i].notch = notch;
}
void sim_wire(int i, int broken) { world[i].wire = broken; }
void sim_push(int i, double steps) { world[i].shaft += steps; }
void sim_differential(int i, double steps) { world[i].differential = steps; }
uint32_t sim_ticks(void) { return now_ticks; }
double sim_shaft(int i) { return world[i].shaft; }
void sim_count(int i, int32_t position) { axes[i].position = position; } // skips a long run
void sim_hang(void) { main_loop_hangs = true; }
void sim_chip(int i, int fault) { chips[i].fault = fault; }
void sim_chip_error(int i) { chips[i].reg[0x01] |= 2; }
void sim_spoil(int answers) { spoil = answers; }
uint32_t sim_register(int i, int reg) { return chips[i].reg[reg]; }
int sim_unanswered(void) { return unanswered; }
// RMS current the chip sends through the motor, from its registers and the fitted resistors, datasheet section 9.
// With I_scale_analog on, VREF counts: to ground on our own board, open (full) on the SKR Pico.
double sim_milliamps(int i) {
    chip_t *c = &chips[i];
    if (!powered || !(motors_on() >> i & 1) || (c->reg[0] & 1 && sense_mohm == 220)) return 0;
    double full = c->reg[0x6C] >> 17 & 1 ? 180 : 325;
    return ((c->reg[0x10] >> 8 & 31) + 1) / 32.0 * full / (sense_mohm + 20) * 1000 / 1.41421356;
}
int sim_enabled(int i) { return motors_on() >> i & 1; }

static void pass(uint32_t ticks);

uint32_t hal_lock(void) { return 0; }
void hal_unlock(uint32_t key) { (void)key; }
int hal_vin_mv(void) { return powered ? 24000 : 300; }

bool hal_uart(const uint8_t *tx, int tx_size, uint8_t *rx, int rx_size) {
    chip_t *c = NULL;
    for (int i = 0; i < AXES; i++)
        if (WIRING[i].driver == tx[1]) c = &chips[i];
    bool heard = powered && c && c->fault != 1 && tx[0] == 0x05 && crc8(tx, tx_size - 1) == tx[tx_size - 1];
    uint8_t reg = tx[2] & 0x7F;
    if (heard && tx_size == 8 && tx[2] & 0x80 && !(c->fault == 2 && reg == 0x10)) {
        uint32_t value = (uint32_t)tx[3] << 24 | (uint32_t)tx[4] << 16 | (uint32_t)tx[5] << 8 | tx[6];
        if (reg == 0x01) value = c->reg[reg] & ~value; // status bits are cleared by writing 1
        if (!(c->fault == 3 && reg == 0x6C)) c->reg[reg] = value;
        c->count++;
    }
    // 115200 baud, ten bits per character, 24 bits before an answer, waits as in main.c
    bool answers = rx_size && heard && tx_size == 4;
    pass((uint32_t)((tx_size * 10 + (answers ? 24 + rx_size * 10 : 0)) / 115200.0 * TICK_HZ) + (rx_size && !answers ? 148 : 4));
    if (!rx_size) return true;
    if (!answers) {
        unanswered++;
        return false;
    }
    uint32_t value = reg == 0x02 ? c->count : c->reg[reg];
    uint8_t reply[8] = {0x05, 0xFF, reg, (uint8_t)(value >> 24), (uint8_t)(value >> 16), (uint8_t)(value >> 8), (uint8_t)value};
    reply[7] = crc8(reply, 7);
    if (spoil > 0) {
        spoil--;
        reply[5] ^= 0x10;
    }
    memcpy(rx, reply, (size_t)rx_size);
    return true;
}

/** contacts chatter for this many ticks after each edge, 1 ms open, 1 ms closed (longer than the filter of read_switch) */
void sim_bounce(int ticks) { bounce = (uint32_t)ticks; }

static uint32_t chatter(uint32_t clean) {
    uint32_t out = clean;
    for (int b = 0; b < 2 * AXES; b++) {
        if ((clean ^ last_clean) >> b & 1) edge_at[b] = now_ticks + 1;
        uint32_t age = now_ticks + 1 - edge_at[b];
        if (bounce && edge_at[b] && age < bounce && (age / 40) & 1) out ^= 1u << b;
    }
    last_clean = clean;
    return out;
}

static uint32_t switches(void) {
    uint32_t pressed = 0;
    for (int i = 0; i < AXES; i++) {
        double at = world[i].shaft;
        bool reverse = at < world[i].reverse_at;
        if (world[i].turn > 0) {
            while (at >= 0) at -= world[i].turn;
            while (at < -world[i].turn) at += world[i].turn;
            reverse = at >= -world[i].notch;
        }
        if (world[i].differential > 0) { // no notch deeper than one turn here
            double in = world[i].turn > 0 ? -at : world[i].reverse_at - at;
            bool inside = world[i].turn > 0 ? in <= world[i].notch : true;
            world[i].held = reverse && inside && (world[i].held || in > world[i].differential);
            reverse = world[i].held;
        }
        if (reverse || world[i].wire & 1) pressed |= 1u << 2 * i;
        if (at > world[i].forward_at || world[i].wire & 2 || WIRING[i].forward_switch < 0) pressed |= 2u << 2 * i;
    }
    return pressed;
}

static void pass(uint32_t ticks) { // step interrupts only; the main loop is busy or waiting
    for (; ticks; ticks--, now_ticks++) {
        uint32_t steps = motors_tick(chatter(switches()), &backward);
        for (int i = 0; i < AXES; i++) {
            uint32_t chop = chips[i].reg[0x6C];
            bool turns = powered && chips[i].fault != 1 && motors_on() >> i & 1;
            if (steps >> i & 1 && turns) // the chip decides how far one pulse goes: full step / 2^(8 - setting)
                world[i].shaft += (backward >> i & 1 ? -1 : 1) * (double)(1 << (chop >> 24 & 15)) / 32;
        }
    }
}

void sim_run(double ms) {
    uint32_t end = now_ticks + (uint32_t)(ms * TICK_HZ / 1000 + 0.5);
    while ((int32_t)(end - now_ticks) > 0) {
        pass(1);
        if (now_ticks % (TICK_HZ / 1000) == 0 && !main_loop_hangs) drivers_poll(now_ticks / (TICK_HZ / 1000));
    }
}

// Characters arriving over USB; what the board sends back is put into `out`.
int sim_send(const char *in, int size, char *out, int room) {
    int used = 0;
    char answer[ANSWER_SIZE];
    for (int i = 0; i < size && !main_loop_hangs; i++)
        if (protocol_character(in[i], answer)) {
            int n = (int)strlen(answer);
            if (used + n < room) memcpy(out + used, answer, (size_t)n);
            used += n;
        }
    out[used < room ? used : room - 1] = 0;
    return used;
}
