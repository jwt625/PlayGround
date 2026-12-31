# Firmware for the RP2040. First built 2026-12-31, not yet run on a board. Commands: DevLog-011.
cmake_minimum_required(VERSION 3.13)
include($ENV{PICO_SDK_PATH}/external/pico_sdk_import.cmake)
project(motors C CXX ASM)
set(CMAKE_C_STANDARD 11)
pico_sdk_init()

add_executable(motors main.c axis.c motors.c protocol.c)
target_compile_definitions(motors PRIVATE PICO_STDIO_USB_STDOUT_TIMEOUT_US=10000)
target_compile_options(motors PRIVATE -Wall -Wextra)
target_link_libraries(motors pico_stdlib hardware_adc hardware_clocks hardware_irq hardware_pwm hardware_sync
                      hardware_uart hardware_watchdog)
pico_enable_stdio_usb(motors 1)
pico_enable_stdio_uart(motors 0)
pico_set_program_name(motors "motor board")
# all code runs from RAM: a step interrupt that has to wait for the flash could take longer than its 25 us
pico_set_binary_type(motors copy_to_ram)
pico_add_extra_outputs(motors)
