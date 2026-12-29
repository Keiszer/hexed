/* which matrices go in 8 bits: a line for every answer of sc3_qk_bytes_ok that is yes. MORE: as a session of steps sets it */
#include <stdio.h>
#include "sc3_quasar_kern.h"
unsigned long long qurt_timer_timetick_to_us(unsigned long long t) { return 0; } unsigned long long qurt_timer_get_ticks(void) { return 0; }
int qurt_hvx_lock(qurt_hvx_mode_t m) { return 0; } int qurt_hvx_unlock(void) { return 0; }
int main(void) {
#ifdef MORE
    sc3_qk_more = MORE;
#endif
    for (uint32_t m = 0; m < 1024u; m++) for (uint32_t o = 0; o < 2u; o++) { uint32_t n = 0, last = 0; for (uint32_t K = 0; K <= 16384u; K += 32u) if (sc3_qk_bytes_ok(m, K, o)) { n++; last = K; } if (n) printf("%u order %u: %u sizes up to %u\n", (unsigned)m, (unsigned)o, (unsigned)n, (unsigned)last); }
    puts("END"); return 0; }
