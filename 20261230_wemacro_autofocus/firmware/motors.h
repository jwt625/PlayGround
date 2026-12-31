// The four axes together and their TMC2209 drivers.
#pragma once
#include "axis.h"
#include "board.h"

extern axis_t axes[AXES];

extern const board_t *board; // found by its mark

void motors_init(mark_t);
const char *board_refused(const char *name); // reason if the settings name the other board
// One step interrupt. `pressed`: bit 2i = reverse, 2i + 1 = forward switch of axis i.
// Returns the axes to step; `backward` is the level of the direction pins.
uint32_t motors_tick(uint32_t pressed, uint32_t *backward);
uint32_t motors_on(void); // axes whose driver may be enabled

void drivers_poll(uint32_t ms); // call often from the main loop
const char *driver_current(int axis, uint32_t ma_rms);
bool driver_current_set(int axis);
uint8_t crc8(const uint8_t *, int size); // the driver's own check sum, also used in the line protocol
