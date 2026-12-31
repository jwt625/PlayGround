// Hardware layer for the RP2040: pins, step interrupt, driver line, USB, watchdog.
// NEVER COMPILED FOR THE CHIP AND NEVER RUN (2026-12-30): neither the ARM compiler nor the Pico SDK is installed.
// Build and first test: DevLog-011.
#include <stdio.h>

#include "hal.h"
#include "hardware/adc.h"
#include "hardware/clocks.h"
#include "hardware/gpio.h"
#include "hardware/irq.h"
#include "hardware/pwm.h"
#include "hardware/sync.h"
#include "hardware/uart.h"
#include "hardware/watchdog.h"
#include "motors.h"
#include "pico/stdlib.h"
#include "protocol.h"

#define DRIVER_UART uart1 // GPIO 8 and 9
#define DRIVER_BAUD 115200
#define TIMER_SLICE 7     // PWM block used only as a clock; its pins stay ordinary pins
#define WATCHDOG_MS 500

static uint32_t step_pins;
static volatile uint32_t interrupts;

uint32_t hal_lock(void) { return save_and_disable_interrupts(); }
void hal_unlock(uint32_t key) { restore_interrupts(key); }

bool hal_uart(const uint8_t *tx, int tx_size, uint8_t *rx, int rx_size) {
    while (uart_is_readable(DRIVER_UART)) uart_getc(DRIVER_UART);
    uart_write_blocking(DRIVER_UART, tx, (size_t)tx_size);
    for (int i = 0; i < tx_size + rx_size; i++) { // one wire: what we send comes back first
        if (!uart_is_readable_within_us(DRIVER_UART, 3000)) {
            sleep_us(700); // more than 63 bit times of silence resets the drivers' receivers
            return false;
        }
        uint8_t byte = (uint8_t)uart_getc(DRIVER_UART);
        if (i >= tx_size) rx[i - tx_size] = byte;
    }
    sleep_us(100); // the driver releases the line four bit times after its answer
    return true;
}

int hal_vin_mv(void) {
    uint32_t sum = 0;
    for (int i = 0; i < 16; i++) sum += adc_read();
    return (int)(sum * 3300 / 4096 * VIN_RATIO / 16);
}

// 1 or 0 if GPIO 22 stays there with this pull resistor, -1 if it wavers
static int mark_pulled(bool up) {
    gpio_set_pulls(MARK_PIN, up, !up);
    int high = 0;
    for (int i = 0; i < 20; i++) {
        sleep_ms(1);
        high += gpio_get(MARK_PIN);
    }
    return high == 20 ? 1 : high == 0 ? 0 : -1;
}

static mark_t read_mark(void) {
    gpio_init(MARK_PIN); // input
    int up = mark_pulled(true), down = mark_pulled(false);
    return up == 1 && down == 1 ? MARK_HIGH : up == 1 && down == 0 ? MARK_OPEN : MARK_UNCLEAR;
}

static void step_interrupt(void) {
    pwm_clear_irq(TIMER_SLICE);
    gpio_clr_mask(step_pins); // ends the pulses of the previous interrupt, 25 us long
    uint32_t pins = gpio_get_all(), pressed = 0, on = motors_on();
    static uint32_t backward;
    for (int i = 0; i < AXES; i++) {
        pressed |= (pins >> WIRING[i].reverse_switch & 1) << 2 * i;
        if (WIRING[i].forward_switch >= 0) pressed |= (pins >> WIRING[i].forward_switch & 1) << (2 * i + 1);
        gpio_put((uint)WIRING[i].enable, !(on >> i & 1));
    }
    uint32_t steps = motors_tick(pressed, &backward), mask = 0;
    for (int i = 0; i < AXES; i++) {
        gpio_put((uint)WIRING[i].dir, backward >> i & 1);
        if (steps >> i & 1) mask |= 1u << WIRING[i].step;
    }
    busy_wait_at_least_cycles(20); // direction before step: the driver asks for 20 ns
    gpio_set_mask(mask);
    interrupts++;
}

static void output(int pin, bool level) {
    gpio_init((uint)pin);
    gpio_put((uint)pin, level);
    gpio_set_dir((uint)pin, GPIO_OUT);
}

int main(void) {
    for (int i = 0; i < AXES; i++) { // motors off before anything else
        output(WIRING[i].enable, true);
        output(WIRING[i].step, false);
        output(WIRING[i].dir, false);
        step_pins |= 1u << WIRING[i].step;
        gpio_init((uint)WIRING[i].reverse_switch); // input; pull-up resistors are on the board
        gpio_disable_pulls((uint)WIRING[i].reverse_switch);
        if (WIRING[i].forward_switch >= 0) {
            gpio_init((uint)WIRING[i].forward_switch);
            gpio_disable_pulls((uint)WIRING[i].forward_switch);
        }
    }
    motors_init(read_mark());
    if (board->measures_supply) {
        adc_init();
        adc_gpio_init(VIN_PIN);
        adc_select_input(VIN_PIN - 26);
    }
    uart_init(DRIVER_UART, DRIVER_BAUD);
    gpio_set_function(UART_TX_PIN, GPIO_FUNC_UART);
    gpio_set_function(UART_RX_PIN, GPIO_FUNC_UART);
    stdio_init_all();
    protocol_init();

    pwm_config timer = pwm_get_default_config();
    pwm_config_set_wrap(&timer, (uint16_t)(clock_get_hz(clk_sys) / TICK_HZ - 1));
    pwm_clear_irq(TIMER_SLICE);
    pwm_set_irq_enabled(TIMER_SLICE, true);
    irq_set_exclusive_handler(PWM_IRQ_WRAP, step_interrupt);
    irq_set_priority(PWM_IRQ_WRAP, PICO_HIGHEST_IRQ_PRIORITY);
    irq_set_enabled(PWM_IRQ_WRAP, true);
    pwm_init(TIMER_SLICE, &timer, true);

    watchdog_enable(WATCHDOG_MS, true);
    uint32_t seen = interrupts;
    char answer[ANSWER_SIZE];
    while (true) {
        if (interrupts != seen) { // the chip restarts, motors off, if this loop or the interrupt hangs
            seen = interrupts;
            watchdog_update();
        }
        drivers_poll(to_ms_since_boot(get_absolute_time()));
        for (int n = 0; n < 128; n++) { // a whole line at once: asking silent drivers takes long
            int c = getchar_timeout_us(0);
            if (c == PICO_ERROR_TIMEOUT) break;
            if (protocol_character((char)c, answer)) {
                fputs(answer, stdout);
                stdio_flush();
            }
        }
    }
}
