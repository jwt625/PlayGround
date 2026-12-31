// Text lines over USB, one answer per line.
//
//   to the board:   <number> <command> [axis] [values]*<check>      answer: <number> ok [values]*<check>
//                                                                   or:     <number> error <reason>*<check>
// number: 0 to 65535, repeated in the answer. axis: x, y, t (tilt), r (turn). check: two hex digits, crc8 of all
// characters before the star. A line that cannot be read is not carried out and gets "? error ...".
//
//   hello                                      board found by its mark (skr_pico, own_board, unclear) and protocol version
//   status <axis>                              position, flags, errors (bit values of the Tic)
//   alive <axis>                               the program is still there; needed once a second
//   speed <axis> <steps/s x 10000>             highest speed, unit of the Tic
//   ramps <axis> <up> <down>                   steps/s per 100 s, unit of the Tic
//   current <axis> <mA RMS>                    moving or holding current, whichever is needed now
//   energize <axis> <0|1> <board>              1 = direction reversed; board as named in the settings of the program,
//                                              refused if the mark says otherwise
//   off <axis>
//   start <axis>                               exit safe start
//   go <axis> <position>                       in 1/8 steps
//   home <axis> <-1|1> <toward> <away> <most>  side of the switch, two speeds as above, and the number of steps
//                                              within which the switch must let go, and be found again
//   brake <axis>                               stop along the ramp, position kept
//   halt <axis>                                stop at once, position uncertain
//
// go, home, brake, halt and start also count as alive. status does not.
#pragma once
#include <stdbool.h>

#define PROTOCOL_VERSION 1
#define ANSWER_SIZE 128

void protocol_init(void);
// Takes one character; true if `answer` (with its line end) has to be sent.
bool protocol_character(char c, char answer[ANSWER_SIZE]);
