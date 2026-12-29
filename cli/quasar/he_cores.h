/* he_cores.h: the threads that hand a token from one NPU session to the next, on the fast cores. In power-saving profiles Linux may prefer the slow ones, and a token waits for these threads about five times.
 * QUASAR_FAST_CORES: 0 off (default); 1 on; N >= 2: on and off in turns of N requests, to compare within one answer. Cores the user did not allow (taskset) are never taken. Test: test/cores_test.c */
#ifndef HE_CORES_H
#define HE_CORES_H
#include <sched.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#ifndef HE_CORES_SYS
#define HE_CORES_SYS "/sys/devices/system/cpu/cpu%d/cpu_capacity"
#endif
static struct { uint32_t every; int on; cpu_set_t all, fast; double sum[2]; uint32_t n[2], last; } hc_;
/* the fastest of the allowed cores into *fast; how many, 0 if all are alike or nothing is known */
static int cores_fast(const cpu_set_t *all, cpu_set_t *fast) {
    int cap[CPU_SETSIZE], most = 0, n = 0, k = 0; CPU_ZERO(fast);
    for (int i = 0; i < CPU_SETSIZE; i++) { cap[i] = 0; if (!CPU_ISSET(i, all)) continue; char p[96]; snprintf(p, sizeof p, HE_CORES_SYS, i); FILE *f = fopen(p, "r"); if (f) { if (fscanf(f, "%d", &cap[i]) != 1) cap[i] = 0; fclose(f); } if (cap[i] > most) most = cap[i]; n++; }
    for (int i = 0; most && i < CPU_SETSIZE; i++) if (cap[i] * 10 >= most * 9) { CPU_SET(i, fast); k++; }
    return k == n ? 0 : k; }
/* before the sessions are forked, while the thread still has the cores the user gave. 0, or -1: not a number */
static int cores_open(void) {
    const char *e = getenv("QUASAR_FAST_CORES"); char *z; if (!e || !*e) return 0;
    const long v = strtol(e, &z, 10); if (*z || v < 0 || v > 100000) return -1;
    if (sched_getaffinity(0, sizeof hc_.all, &hc_.all) || !cores_fast(&hc_.all, &hc_.fast)) return 0;
    hc_.every = (uint32_t)v; return 0; }
/* before request number n, by the thread that makes it; both processes count alike */
static void cores_turn(uint32_t n) {
    if (!hc_.every) return;
    const int on = hc_.every == 1u || (n / hc_.every & 1u); hc_.last = hc_.every > 1u && n % hc_.every < 2u; /* the first two after a change count for neither */
    if (on != hc_.on && !sched_setaffinity(0, sizeof hc_.all, on ? &hc_.fast : &hc_.all)) hc_.on = on; }
/* Packing the weights, below v81: not on the fastest cores. On an AYN Odin 3 Portal the hottest sensor rose to 103 C with every start, and to 45 C at most with the processor held back (2026-12-26 and 27).
 * QUASAR_PACK_CORES: slow or all; not given: slow where `cool` says so. on = 1 before, 0 after; the threads that pack get the cores of the one that starts them. How many cores, 0: nothing changed */
static int cores_pack(int on, int cool) {
    static cpu_set_t was; static int set; const char *e = getenv("QUASAR_PACK_CORES"); if (e && *e) cool = !strcmp(e, "slow");
    if (!on) { if (set) sched_setaffinity(0, sizeof was, &was); set = 0; return 0; }
    cpu_set_t fast, rest; if (!cool || sched_getaffinity(0, sizeof was, &was) || !cores_fast(&was, &fast)) return 0;
    CPU_XOR(&rest, &was, &fast); if (CPU_COUNT(&rest) < 2 || sched_setaffinity(0, sizeof rest, &rest)) return 0; /* one slow core alone would take minutes */
    set = 1; return CPU_COUNT(&rest); }
static void cores_note(double us) { if (hc_.every > 1u && !hc_.last) { hc_.sum[hc_.on] += us; hc_.n[hc_.on]++; } }
static void cores_report(FILE *f) { if (hc_.n[0] && hc_.n[1]) fprintf(f, "CORES outside the DSP, single tokens: any core %.0f us (%u), fast cores %.0f us (%u)\n", hc_.sum[0] / hc_.n[0], hc_.n[0], hc_.sum[1] / hc_.n[1], hc_.n[1]); }
#endif
