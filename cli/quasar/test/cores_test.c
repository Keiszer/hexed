/* cores_test.c: he_cores.h with made-up capacities in a folder, then for real. gcc -O2 -o t cli/quasar/test/cores_test.c && ./t FOLDER. -DFAULT=1..5: planted errors, which must FAIL */
#define _GNU_SOURCE
#include <stdint.h>
#include <stdio.h>
#include <string.h>
#include <sys/stat.h>
static char dir[200]; static const char *path(void) { static char p[260]; snprintf(p, sizeof p, "%s/cpu%%d", dir); return p; }
#define HE_CORES_SYS path()
#include "../he_cores.h"
#ifndef FAULT
#define FAULT 0
#endif
static int bad, n; static void ok(int x, const char *w) { n++; if (!x) { bad++; printf("FAIL %s\n", w); } }
static void put(int i, int c) { char p[260]; snprintf(p, sizeof p, path(), i); FILE *f = fopen(p, "w"); if (f) { fprintf(f, "%d\n", c); fclose(f); } }
int main(int c, char **v) {
    if (c < 2) return 2; snprintf(dir, sizeof dir, "%s", v[1]); mkdir(dir, 0700); cpu_set_t all, f; CPU_ZERO(&all); for (int i = 0; i < 8; i++) { put(i, i < 6 ? 647 : FAULT == 1 && i == 7 ? 500 : 1024); CPU_SET(i, &all); }
    ok(cores_fast(&all, &f) == 2 && CPU_ISSET(6, &f) && CPU_ISSET(7, &f) && !CPU_ISSET(5, &f), "the two fast ones of eight"); CPU_CLR(6, &all); CPU_CLR(7, &all); ok(cores_fast(&all, &f) == 0, "only slow ones allowed: all alike, nothing to do");
    CPU_SET(7, &all); ok(cores_fast(&all, &f) == 1 && !CPU_ISSET(6, &f), "a core the user did not allow is not taken"); CPU_SET(40, &all); ok(cores_fast(&all, &f) == 1, "a core without a file");
    cpu_set_t was, now; sched_getaffinity(0, sizeof was, &was); int a = -1, b = -1; for (int i = 0; i < CPU_SETSIZE; i++) if (CPU_ISSET(i, &was)) { put(i, a < 0 ? 1024 : 600); if (a < 0) a = i; else b = i; }
    if (b >= 0) { setenv("QUASAR_FAST_CORES", FAULT == 2 ? "1" : "10", 1); ok(!cores_open() && hc_.every, "opened"); int right = 1; for (uint32_t k = 1; k < 100; k++) { cores_turn(k); sched_getaffinity(0, sizeof now, &now); right &= (k / 10 & 1) ? CPU_COUNT(&now) == 1 && CPU_ISSET(a, &now) : CPU_EQUAL(&now, &was); cores_note(FAULT == 3 ? 5 : hc_.on ? 7 : 9); }
        ok(right, "in turns of ten"); ok(hc_.n[0] == 40 && hc_.n[1] == 40 && hc_.sum[0] == 9. * hc_.n[0] && hc_.sum[1] == 7. * hc_.n[1], "counted for the right side"); cores_report(stdout); cores_turn(200); sched_getaffinity(0, sizeof now, &now); ok(CPU_EQUAL(&now, &was), "the user's cores are back"); }
    CPU_CLR(a, &was); const int others = CPU_COUNT(&was); CPU_SET(a, &was); unsetenv("QUASAR_PACK_CORES");
    if (others >= 2) { const int k = cores_pack(1, FAULT == 4 ? 0 : 1); sched_getaffinity(0, sizeof now, &now); ok(k == others && CPU_COUNT(&now) == others && !CPU_ISSET(a, &now), "packing: all but the fastest"); if (FAULT != 5) cores_pack(0, 0); sched_getaffinity(0, sizeof now, &now); ok(CPU_EQUAL(&now, &was), "packing: all cores are back"); cores_pack(0, 0);
        ok(!cores_pack(1, 0), "packing: v81 stays as it is"); setenv("QUASAR_PACK_CORES", "all", 1); ok(!cores_pack(1, 1), "packing: all, by the variable"); setenv("QUASAR_PACK_CORES", "slow", 1); ok(cores_pack(1, 0) == others, "packing: slow, by the variable"); cores_pack(0, 0); unsetenv("QUASAR_PACK_CORES");
        for (int i = 0; i < CPU_SETSIZE; i++) if (CPU_ISSET(i, &was)) put(i, 1024); ok(!cores_pack(1, 1), "packing: all cores alike, nothing to do"); sched_getaffinity(0, sizeof now, &now); ok(CPU_EQUAL(&now, &was), "packing: nothing changed"); }
    for (const char *const *e = (const char *const[]){ "x", "-1", "1x", "100001", NULL }; *e; e++) { setenv("QUASAR_FAST_CORES", *e, 1); ok(cores_open() == -1, "refused"); } memset(&hc_, 0, sizeof hc_); unsetenv("QUASAR_FAST_CORES"); ok(!cores_open() && !hc_.every, "off without the variable");
    printf("%s, %d of %d\n", bad ? "FAIL" : "PASS", n - bad, n); return bad != 0; }
