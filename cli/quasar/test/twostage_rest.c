/* sc3_ts_may and sc3_ts_learn (sc3_twostage.h): where the short output layer is not certain too often, it rests, and it comes back. Processor only; the engine's header needs Hexagon's, so its lines come by twostage_rest.sh as rest.inc. FAULT=1: never learns; 2: never tries again */
#include <stdio.h>
#include <stdint.h>
#include <stdlib.h>
struct sc3_ts_file { uint32_t vocab; uint64_t bytes; }; struct sc3_ts { const struct sc3_ts_file *f; uint32_t K, bytes, rest, pause, keep; float credit; };
#include "rest.inc"
#ifndef FAULT
#define FAULT 0
#endif
static uint32_t rnd(void) { static uint32_t x = 12345; x ^= x << 13; x ^= x >> 17; x ^= x << 5; return x; }
/* n requests of M rows, of which a share fails: whole matrices read a request */
static double cost(struct sc3_ts *o, uint32_t n, uint32_t M, double share, uint32_t *tried) {
    const double one = (double)o->f->bytes / (o->f->vocab / 32. * o->bytes) + (double)M * o->K / (o->f->vocab / 32.); double all = 0; *tried = 0;
    for (uint32_t i = 0; i < n; i++) { if (!sc3_ts_may(o, M)) { all += 1; if (FAULT == 2) o->rest = 1000; continue; } ++*tried; const int sure = rnd() / 4294967296. >= share; all += one + !sure; if (FAULT != 1) sc3_ts_learn(o, M, sure); } return all / n; }
int main(void) {
    static const struct sc3_ts_file f = { 262144u, 226508800ull }; struct sc3_ts o = { &f, 256u, 52224u }; int bad = 0; uint32_t t; const double one = 226508800. / (8192. * 52224.) + 256. / 8192.;
#define SAY(what, c, most) do { const double x = c; const int ok = x <= (most); bad += !ok; printf("%s %-58s %.3f of a whole matrix a row, at most %.3f; tried %u\n", ok ? "ok  " : "FAIL", what, x, (double)(most), (unsigned)t); } while (0)
    sc3_ts_fresh(&o, 0); SAY("always certain", cost(&o, 4000, 1, 0, &t), one + 1e-6); if (t != 4000) { bad++; puts("FAIL it rested without a reason"); }
    sc3_ts_fresh(&o, 0); SAY("one of twenty fails", cost(&o, 4000, 1, .05, &t), one + .05 + .02);
    sc3_ts_fresh(&o, 0); SAY("never certain", cost(&o, 4000, 1, 1, &t), 1.015); SAY("then certain again", cost(&o, 4000, 1, 0, &t), one + .04);
    sc3_ts_fresh(&o, 0); SAY("nine of ten fail", cost(&o, 4000, 1, .9, &t), 1.03);
    sc3_ts_fresh(&o, 0); SAY("a short bad stretch of 40 rows, then good", (cost(&o, 40, 1, 1, &t) * 40 + cost(&o, 400, 1, 0, &t) * 400) / 440, .75);
    sc3_ts_fresh(&o, 0); SAY("checks of 5 rows, never certain", cost(&o, 4000, 5, 1, &t), 1.06);
    sc3_ts_fresh(&o, 1); (void)cost(&o, 100, 1, 1, &t); if (t != 100) { bad++; puts("FAIL it rested although told not to"); }
    puts(bad ? "FAIL rest" : "PASS rest"); return bad != 0; }
