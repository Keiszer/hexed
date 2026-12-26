#include "fake.h"
/* 2112 MHz; 1056 with FAKE_BUG=slow */
static inline uint64_t HAP_perf_get_pcycles(void) { static uint64_t t0, c; const uint64_t t = qurt_timer_get_ticks(); const char *b = getenv("FAKE_BUG"); if (t0) c += (t - t0) * (b && !strcmp(b, "slow") ? 1056u : 2112u); t0 = t; return c; }
