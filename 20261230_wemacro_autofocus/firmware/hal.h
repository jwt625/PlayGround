// What the logic needs from the outside. main.c does it on the board, sim/sim_board.c on the Mac.
#pragma once
#include <stdbool.h>
#include <stdint.h>

uint32_t hal_lock(void); // keeps the step interrupt out while the main loop touches an axis
void hal_unlock(uint32_t);
// Sends tx on the shared driver line, reads rx_size bytes back (without the echo of tx). False if they do not come.
bool hal_uart(const uint8_t *tx, int tx_size, uint8_t *rx, int rx_size);
int hal_vin_mv(void); // motor supply; only asked on a board that measures it
