// Pins and electrical values, one place for both boards. Sources: DevLog-009 section 1 (pins), section 2 (currents).
#pragma once
#include <stdbool.h>
#include <stdint.h>

#define AXES 4

// One program for both boards. They differ in the sense resistors: a setting meant for 0.22 ohm gives 1.85 times the
// current on 0.11 ohm. The board is told by GPIO 22, read once at the start with the chip's own pull resistors:
//   own board: 10 kohm to 3.3 V, so high even when pulled down (DevLog-010 section 4)
//   SKR Pico: goes only to the middle pin of the jumper block P21 (maker's schematic), so it follows the pull. With a
//     jumper there it can be low, or high from the proximity input: then nothing is certain.
#define MARK_PIN 22
typedef enum { MARK_OPEN, MARK_HIGH, MARK_UNCLEAR } mark_t;

typedef struct {
    const char *name;
    uint16_t sense_mohm;
    bool measures_supply; // on VIN_PIN
} board_t;

static const board_t BOARDS[] = {
    [MARK_OPEN] = {"skr_pico", 110, false},
    [MARK_HIGH] = {"own_board", 220, true},
    [MARK_UNCLEAR] = {"unclear", 110, false}, // the lower current of the two
};

#define VIN_PIN 29         // analog input, own board only
#define VIN_RATIO 11       // 10 kohm over 1 kohm
#define VIN_LOW_MV 18000   // choice: well below the 24 V supply
#define UART_TX_PIN 8
#define UART_RX_PIN 9

typedef struct {
    char name;                             // name in the line protocol
    int8_t step, dir, enable;              // enable: low = on
    uint8_t driver;                        // address on the shared UART
    int8_t reverse_switch, forward_switch; // high = at the limit, also with a broken wire; -1 = none
    uint16_t most_ma;                      // RMS: what the rig uses, rounded up. The motors stand 670 and 400, but not all four in the closed box (DevLog-016)
} wiring_t;

static const wiring_t WIRING[AXES] = {
    {'x', 11, 10, 12, 0, 4, 26, 450},   // 11HS20-0674S, 0.67 A
    {'y', 6, 5, 7, 2, 3, 27, 450},
    {'t', 19, 28, 2, 1, 25, -1, 450},   // tilt
    {'r', 14, 13, 15, 3, 16, -1, 250},  // turn ("r" for rotate), 14HS10-0404S, 0.4 A
};
