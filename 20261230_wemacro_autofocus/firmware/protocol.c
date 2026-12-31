#include "protocol.h"

#include <errno.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#include "hal.h"
#include "motors.h"

#define LINE 96
#define WORDS 7

static char line[LINE];
static int length; // LINE = too long, wait for its end

void protocol_init(void) { length = 0; }

static bool number(const char *text, long low, long high, long *value) {
    char *end;
    if (!*text || strspn(text, "-0123456789") != strlen(text)) return false;
    errno = 0;
    *value = strtol(text, &end, 10);
    return !*end && !errno && *value >= low && *value <= high;
}

// number of values each command takes after the axis
static const struct {
    const char *name;
    int values;
} COMMANDS[] = {{"status", 0}, {"alive", 0}, {"speed", 1}, {"ramps", 2}, {"current", 1}, {"energize", 2}, {"off", 0},
                {"start", 0},  {"go", 1},    {"home", 4},  {"brake", 0}, {"halt", 0}};

// Carries out one command. Returns the reason for a refusal or NULL; `text` gets the values of the answer.
static const char *carry_out(char **word, int words, char *text, int size) {
    const char *name = word[0];
    if (!strcmp(name, "hello") && words == 1) {
        snprintf(text, size, " %s %d", board->name, PROTOCOL_VERSION);
        return NULL;
    }
    int values = -1;
    for (unsigned c = 0; c < sizeof COMMANDS / sizeof *COMMANDS; c++)
        if (!strcmp(name, COMMANDS[c].name)) values = COMMANDS[c].values;
    if (values < 0) return "unknown command";
    if (words != values + 2) return "wrong number of values";
    int i = 0;
    while (i < AXES && WIRING[i].name != word[1][0]) i++;
    if (i == AXES || word[1][1]) return "unknown axis";
    long v[4] = {0};
    bool is_signed = !strcmp(name, "go") || !strcmp(name, "home");
    if (!strcmp(name, "energize")) { // its last word is the name of the board
        const char *why = board_refused(word[3]);
        if (why) return why;
        values = 1;
    }
    for (int k = 0; k < values; k++)
        if (!number(word[k + 2], is_signed ? -2147483647L : 0, 2147483647L, &v[k])) return "bad value";

    axis_t *a = &axes[i];
    if (!strcmp(name, "status")) {
        uint32_t key = hal_lock();
        axis_t now = *a;
        hal_unlock(key);
        snprintf(text, size, " %ld %lu %lu", (long)now.position, (unsigned long)axis_flags(&now),
                 (unsigned long)axis_errors(&now));
        return NULL;
    }
    if (!strcmp(name, "current")) return driver_current(i, (uint32_t)v[0]); // talks to the driver: no lock
    if (!strcmp(name, "energize") && !driver_current_set(i)) return "current not set";
    if (!strcmp(name, "energize") && v[0] > 1) return "bad value";
    if (!strcmp(name, "home") && ((v[0] != 1 && v[0] != -1) || v[1] < 0 || v[2] < 0 || v[3] < 0)) return "bad value";

    const char *why = NULL;
    uint32_t key = hal_lock();
    if (!strcmp(name, "alive")) axis_alive(a);
    else if (!strcmp(name, "speed")) why = axis_speed(a, (uint32_t)v[0]);
    else if (!strcmp(name, "ramps")) why = axis_ramps(a, (uint32_t)v[0], (uint32_t)v[1]);
    else if (!strcmp(name, "energize")) why = axis_energize(a, v[0]);
    else if (!strcmp(name, "off")) axis_off(a);
    else if (!strcmp(name, "start")) why = axis_exit_safe_start(a);
    else if (!strcmp(name, "go")) why = axis_go(a, (int32_t)v[0]);
    else if (!strcmp(name, "home")) why = axis_home(a, (int)v[0], (uint32_t)v[1], (uint32_t)v[2], (uint32_t)v[3]);
    else if (!strcmp(name, "brake")) axis_brake(a);
    else if (!strcmp(name, "halt")) axis_halt(a);
    hal_unlock(key);
    return why;
}

static void reply(char *answer, const char *text) {
    snprintf(answer, ANSWER_SIZE, "%s*%02X\n", text, crc8((const uint8_t *)text, (int)strlen(text)));
}

static void handle(char *answer) {
    char text[ANSWER_SIZE - 8], values[48] = "", *word[WORDS + 1];
    char *star = strrchr(line, '*');
    long id;
    if (!star || strlen(star) != 3 || strspn(star + 1, "0123456789ABCDEF") != 2 ||
        strtol(star + 1, NULL, 16) != crc8((const uint8_t *)line, (int)(star - line))) {
        reply(answer, "? error line damaged");
        return;
    }
    *star = 0;
    int words = 0;
    for (char *w = strtok(line, " "); w && words <= WORDS; w = strtok(NULL, " ")) word[words++] = w;
    if (words < 2 || words > WORDS || !number(word[0], 0, 65535, &id)) {
        reply(answer, "? error line not understood");
        return;
    }
    const char *why = carry_out(word + 1, words - 1, values, sizeof values);
    snprintf(text, sizeof text, why ? "%ld error %s" : "%ld ok%s", id, why ? why : values);
    reply(answer, text);
}

bool protocol_character(char c, char answer[ANSWER_SIZE]) {
    if (c == '\r') return false;
    if (c != '\n') {
        if (length < LINE) line[length++] = c;
        return false;
    }
    int size = length;
    length = 0;
    if (size == 0) return false;
    if (size == LINE || memchr(line, 0, (size_t)size)) {
        reply(answer, "? error line damaged");
        return true;
    }
    line[size] = 0;
    handle(answer);
    return true;
}
