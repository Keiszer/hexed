#ifndef SC3_POWER_H
#define SC3_POWER_H
/* How much clock and voltage the engine asks the DSP for: the levels and names of llama.cpp's GGML_HEXAGON_POWER_MODE, from the highest to the lowest. The host puts the number into the header
 * (sc3_header.power_mode; 0, as in every header that does not know it, is burst), the DSP makes its requests from it (sc3_power_vote). */
enum { SC3_POWER_BURST, SC3_POWER_SUSTAINED, SC3_POWER_HIGH, SC3_POWER_BALANCED, SC3_POWER_LOW_BALANCED, SC3_POWER_HIGH_SAVER, SC3_POWER_SAVER, SC3_POWER_LOW_SAVER, SC3_POWER_N };
#define SC3_POWER_NAMES "burst", "sustained_high_performance", "high_performance", "balanced", "low_balanced", "high_power_saver", "power_saver", "low_power_saver"
#ifndef __hexagon__
#include <stdint.h>
#include <stdlib.h>
#include <string.h>
#define SC3_POWER_ENV "HOST_ENGINE_POWER_MODE"
#define SC3_POWER_HELP "burst (default: everything at its highest), high_performance, sustained_high_performance, balanced, low_balanced, high_power_saver, power_saver, low_power_saver"
static uint32_t sc3_power_mode; /* for the header */
static const char *const sc3_power_name[SC3_POWER_N] = { SC3_POWER_NAMES };
/* the level called s ("default" is burst), or without s the one in the environment, or burst; -1: no such level */
static inline int sc3_power_pick(const char *s) {
    if (!s) s = getenv(SC3_POWER_ENV);
    if (!s || !*s || !strcmp(s, "default")) { sc3_power_mode = SC3_POWER_BURST; return 0; }
    for (uint32_t i = 0; i < SC3_POWER_N; i++) if (!strcmp(s, sc3_power_name[i])) { sc3_power_mode = i; return 0; }
    return -1;
}
#endif
#endif
