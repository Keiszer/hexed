/* cores_test.c: he_cores.h with made-up processors in a folder, then for real. gcc -O2 -pthread -o t cli/quasar/test/cores_test.c && ./t FOLDER. -DFAULT=1..12: planted errors, which must FAIL */
#define _GNU_SOURCE
#include <stdint.h>
#include <stdio.h>
#include <string.h>
#include <sys/stat.h>
#include <sys/wait.h>
static char dir[200]; static const char *form(const char *w) { static char p[4][260]; static int k; char *q = p[k++ & 3]; snprintf(q, 260, "%s/%s%%d", dir, w); return q; }
#define HE_CORES_SYS form("cap")
#define HE_CORES_HZ form("hz")
#define HE_CORES_GROUP form("group")
static const char *flat(const char *w) { static char p[2][260]; static int k; char *q = p[k++ & 1]; snprintf(q, 260, "%s/%s", dir, w); return q; }
#define HE_CORES_PRESENT flat("present")
#define HE_CORES_ONLINE flat("online")
#ifndef FAULT
#define FAULT 0
#endif
#define HC_FAULT_KEEP (FAULT == 12)
#include "../he_cores.h"
static int bad, n; static void ok(int x, const char *w) { n++; if (!x) { bad++; printf("FAIL %s\n", w); } }
static void put(const char *w, int i, int c) { char p[320]; snprintf(p, sizeof p, form(w), i); if (c < 0) { (void)remove(p); return; } FILE *f = fopen(p, "w"); if (f) { fprintf(f, "%d\n", c); fclose(f); } }
static void put_list(const char *w, int from, int to) { FILE *f = fopen(flat(w), "w"); if (f) { fprintf(f, "%d-%d\n", from, to); fclose(f); } }
/* a processor: capacities, clocks and groups of its cores; the cores it should give, as a mask */
struct chip { const char *name; int cores, cap[18], hz[18], group[18], most; uint32_t may, want; };
static const struct chip C[] = {
    { "X2 Elite, everything allowed: four of one group", 18, { 647, 647, 647, 647, 647, 647, 1024, 1024, 1024, 1024, 1024, 1024, 1024, 1024, 1024, 1024, 1024, 1024 }, { 0 }, { 1, 1, 1, 1, 1, 1, 2, 2, 2, 2, 2, 2, 3, 3, 3, 3, 3, 3 }, 4, 0x3ffff, 0x3c0 },
    { "X2 Elite in Power Saver: two", 18, { 647, 647, 647, 647, 647, 647, 1024, 1024, 1024, 1024, 1024, 1024, 1024, 1024, 1024, 1024, 1024, 1024 }, { 0 }, { 0 }, 4, 0xff, 0xc0 },
    { "X2 Elite, taskset 10-13: over two groups", 18, { 647, 647, 647, 647, 647, 647, 1024, 1024, 1024, 1024, 1024, 1024, 1024, 1024, 1024, 1024, 1024, 1024 }, { 0 }, { 1, 1, 1, 1, 1, 1, 2, 2, 2, 2, 2, 2, 3, 3, 3, 3, 3, 3 }, 4, 0x3c00, 0x3c00 },
    { "X2 Elite, one fast core left: the other kind", 18, { 647, 647, 647, 647, 647, 647, 1024, 1024, 1024, 1024, 1024, 1024, 1024, 1024, 1024, 1024, 1024, 1024 }, { 0 }, { 0 }, 4, 0x7f, 0x0f },
    { "the same with HEXED_CORES=1: the fast one", 18, { 647, 647, 647, 647, 647, 647, 1024, 1024, 1024, 1024, 1024, 1024, 1024, 1024, 1024, 1024, 1024, 1024 }, { 0 }, { 0 }, 1, 0x7f, 0x40 },
    { "8 Elite: the two fast ones", 8, { 680, 680, 680, 680, 680, 680, 1024, 1024 }, { 0 }, { 0 }, 4, 0xff, 0xc0 },
    { "three kinds, one prime core (1 + 5 + 2): four of the middle kind", 8, { 300, 300, 790, 790, 800, 800, 800, 1024 }, { 0 }, { 0 }, 4, 0xff, 0x3c },
    { "one prime, one second, six small ones", 8, { 300, 300, 300, 300, 300, 300, 700, 1024 }, { 0 }, { 0 }, 4, 0xff, 0x0f },
    { "all alike: four", 8, { 1024, 1024, 1024, 1024, 1024, 1024, 1024, 1024 }, { 3000, 3000, 3000, 3000, 3000, 3000, 3000, 3000 }, { 1, 1, 2, 2, 2, 2, 1, 1 }, 4, 0xff, 0xc3 },
    { "capacities say nothing, clocks do", 8, { 1024, 1024, 1024, 1024, 1024, 1024, 1024, 1024 }, { 2000, 2000, 2000, 2000, 2000, 3500, 4000, 4000 }, { 0 }, 4, 0xff, 0xc0 },
    { "nothing known: no choice", 4, { -1, -1, -1, -1 }, { -1, -1, -1, -1 }, { 0 }, 4, 0xf, 0 },
    { "every core of another kind: no choice", 3, { 200, 500, 1000 }, { 0 }, { 0 }, 4, 0x7, 0 },
    { "a single core allowed: no choice", 8, { 680, 680, 680, 680, 680, 680, 1024, 1024 }, { 0 }, { 0 }, 4, 0x80, 0 } };
static void build(const struct chip *c) { for (int i = 0; i < 18; i++) { put("cap", i, i < c->cores ? c->cap[i] : -1); put("hz", i, i < c->cores ? c->hz[i] : -1); put("group", i, i < c->cores ? c->group[i] : -1); } }
static cpu_set_t mask(uint32_t m) { cpu_set_t s; CPU_ZERO(&s); for (int i = 0; i < 32; i++) if (m >> i & 1u) CPU_SET(i, &s); return s; }
static cpu_set_t of(pid_t t) { cpu_set_t s; CPU_ZERO(&s); (void)sched_getaffinity(t, sizeof s, &s); return s; }
static long light(int cpu) { char p[128]; long v = -1; snprintf(p, sizeof p, "/sys/devices/system/cpu/cpu%d/cpuidle/state0/usage", cpu); FILE *f = fopen(p, "r"); if (f) { if (fscanf(f, "%ld", &v) != 1) v = -1; fclose(f); } return v; }
/* is there a thread besides the first one on exactly this core? */
static int kept(int cpu) { int k = 0; DIR *d = opendir("/proc/self/task"); for (struct dirent *t; d && (t = readdir(d)); ) if (t->d_name[0] != '.' && atoi(t->d_name) != getpid()) { cpu_set_t s = of(atoi(t->d_name)); k += CPU_COUNT(&s) == 1 && CPU_ISSET(cpu, &s); } if (d) closedir(d); return k; }
static void *idle(void *a) { (void)a; for (;;) pause(); return NULL; }
static cpu_set_t helped; static void *helper(void *a) { (void)a; if (FAULT != 8) cores_helper(); helped = of(0); return NULL; }
int main(int c, char **v) {
    if (c < 2) return 2; snprintf(dir, sizeof dir, "%s", v[1]); mkdir(dir, 0700);
    for (size_t i = 0; i < sizeof C / sizeof *C; i++) { build(C + i); cpu_set_t may = mask(C[i].may), want = mask(C[i].want), got; const int k = cores_pick(&may, C[i].most, &got); if (FAULT == 1 && i == 6) CPU_SET(7, &got); if (k != CPU_COUNT(&want) || !CPU_EQUAL(&got, &want)) { printf("%d cores:", k); for (int j = 0; j < 18; j++) if (CPU_ISSET(j, &got)) printf(" %d", j); puts(""); } ok(k == CPU_COUNT(&want) && CPU_EQUAL(&got, &want), C[i].name); }
    /* packing (below v81): all but the fastest */
    build(C + 5); cpu_set_t all = mask(0xff), f; ok(cores_fast(&all, &f) == 2 && CPU_ISSET(6, &f) && CPU_ISSET(7, &f), "the two fast ones of eight"); all = mask(0x3f); ok(cores_fast(&all, &f) == 0, "only slow ones allowed: all alike");
    const cpu_set_t was = of(0); cpu_set_t now; int a = -1, b = -1, last = -1; for (int i = 0; i < CPU_SETSIZE; i++) if (CPU_ISSET(i, &was)) { if (a < 0) a = i; else if (b < 0) b = i; last = i; }
    const int have = CPU_COUNT(&was); if (have < 4) { printf("FAIL: needs four cores\n"); return 1; }
    for (int i = 0; i < CPU_SETSIZE; i++) if (CPU_ISSET(i, &was)) { put("cap", i, i == a ? 1024 : 600); put("group", i, 0); }
    unsetenv("QUASAR_PACK_CORES"); { const int k = cores_pack(1, 1); now = of(0); ok(k == have - 1 && CPU_COUNT(&now) == have - 1 && !CPU_ISSET(a, &now), "packing: all but the fastest"); if (FAULT != 2) cores_pack(0, 0); now = of(0); ok(CPU_EQUAL(&now, &was), "packing: all cores are back"); cores_pack(0, 0);
        ok(!cores_pack(1, 0), "packing: v81 stays as it is"); setenv("QUASAR_PACK_CORES", "all", 1); ok(!cores_pack(1, 1), "packing: all, by the variable"); setenv("QUASAR_PACK_CORES", "slow", 1); ok(cores_pack(1, 0) == have - 1, "packing: slow, by the variable"); cores_pack(0, 0); unsetenv("QUASAR_PACK_CORES"); }
    /* for real: a child with two threads, a request, its end. The first and the last allowed core are the fast kind */
    for (int i = 0; i < CPU_SETSIZE; i++) if (CPU_ISSET(i, &was)) put("cap", i, i == a || i == last ? 1024 : 600);
    cpu_set_t want; CPU_ZERO(&want); CPU_SET(a, &want); CPU_SET(last, &want); int up[2]; if (pipe(up)) return 1;
    const pid_t kid = fork(); if (!kid) { prctl(PR_SET_PDEATHSIG, SIGKILL); pthread_t t; pthread_create(&t, NULL, idle, NULL); (void)!write(up[1], "x", 1); idle(NULL); }
    char x; (void)!read(up[0], &x, 1); pthread_t mine; pthread_create(&mine, NULL, idle, NULL); unsetenv("HEXED_CORES"); ok(!cores_open(), "opened"); if (FAULT != 3) cores_child(kid);
    now = of(0); ok(CPU_EQUAL(&now, &was), "before the first request: all cores"); cores_begin(); if (FAULT == 4) sched_setaffinity(0, sizeof was, &was);
    int right = 1, seen = 0; for (int k = 0; k < 2; k++) { char p[64]; snprintf(p, sizeof p, "/proc/%d/task", (int)(k ? kid : getpid())); DIR *d = opendir(p); for (struct dirent *t; d && (t = readdir(d)); ) if (t->d_name[0] != '.') { now = of(atoi(t->d_name)); cpu_set_t in; CPU_AND(&in, &now, &want); right &= CPU_EQUAL(&in, &now) && CPU_COUNT(&now) > 0; seen++; } if (d) closedir(d); }
    ok(right && seen >= 4, "every thread of both processes on the two fast cores");
    { const cpu_set_t p0 = of(0), p1 = of(kid); cpu_set_t both; CPU_AND(&both, &p0, &p1); ok(CPU_COUNT(&p0) == 1 && CPU_COUNT(&p1) == 1 && !CPU_COUNT(&both), "the two processes watch on cores of their own"); } { pthread_t t; pthread_create(&t, NULL, helper, NULL); pthread_join(t, NULL); ok(CPU_EQUAL(&helped, &want), "a helper that starts now: all our cores"); } usleep(20000); if (FAULT == 5) hc_awake(0);
    { const long d0 = light(last); usleep(400000); const long d1 = light(last); ok(d0 < 0 || d1 - d0 >= 250, "awake while answering: light sleep again and again"); }
    if (FAULT != 6) cores_end(); usleep(5000); { const long g = atomic_load(&hc_.go); ok(!(g & 1), "the end lets them sleep"); }
    cores_begin(); now = of(0); ok(CPU_ISSET(a, &now) && CPU_COUNT(&now) == 1, "the next request: the same core"); cores_end();
    /* another profile: fewer cores, then all again */
    cpu_set_t less = was; CPU_CLR(last, &less); hc_.base = less; cores_begin(); now = of(0); ok(!CPU_ISSET(a, &now) && !CPU_ISSET(last, &now) && CPU_COUNT(&now) == (have - 2 < 4 ? have - 2 : 4) / 2, "one fast core left: up to four of the other kind"); cores_end();
    hc_.base = was; cores_begin(); now = of(0); ok((CPU_ISSET(a, &now) && CPU_COUNT(&now) == 1) == (FAULT != 7), "all allowed again: the two fast ones"); cores_end();
    memset(&hc_.may, 0, sizeof hc_.may); hc_.turns = 1; hc_.asked = 0; right = 1; for (int k = 0; k < 6; k++) { cores_begin(); now = of(0); right &= (k % 3 ? CPU_ISSET(a, &now) && CPU_COUNT(&now) == 1 : CPU_EQUAL(&now, &was)) && (int)(atomic_load(&hc_.go) % 2u) == (k % 3 == 2); cores_end(); } ok(right, "in turns: free, chosen, chosen and awake"); hc_.turns = 0;
    right = 1; for (int k = 0; k < 6; k++) { memset(&hc_.may, 0, sizeof hc_.may); cores_begin(); usleep(3000); right &= kept(a) == 1 && kept(last) == 1; cores_end(); usleep(k % 2 ? 3000 : 0); } ok(right, "moved again, at once or later: the threads that keep the cores awake are on one core each");
    /* a list of three, two others in between, back: the third of those threads had nothing to do meanwhile and still remembers its core */
    { int x[4], m = 0; for (int i = 0; i < CPU_SETSIZE && m < 4; i++) if (CPU_ISSET(i, &was)) x[m++] = i; const cpu_set_t base = hc_.base; hc_.list = 1; right = 1;
        for (int k = 0; k < 3; k++) { CPU_ZERO(&hc_.named); for (int i = k == 1 ? 1 : 0; i < (k == 1 ? 4 : 3); i += k == 1 ? 2 : 1) CPU_SET(x[i], &hc_.named); memset(&hc_.may, 0, sizeof hc_.may); cores_begin(); usleep(3000); if (k != 1) for (int i = 0; i < 3; i++) right &= kept(x[i]) == 1; cores_end(); usleep(3000); }
        ok(right, "three cores, two others, three again: every one is kept awake"); hc_.list = 0; hc_.base = base; memset(&hc_.may, 0, sizeof hc_.may); }
    cpu_set_t p; CPU_ZERO(&p); { char l[300]; snprintf(l, sizeof l, "%s/list", dir); FILE *o = fopen(l, "w"); if (o) { fputs("0-2,5,7-8\n", o); fclose(o); } ok(hc_list(l, &p) && CPU_COUNT(&p) == 6 && CPU_ISSET(2, &p) && CPU_ISSET(5, &p) && !CPU_ISSET(6, &p) && CPU_ISSET(8, &p), "a list of cores"); }
    { const int n_ = hc_.n; cpu_set_t s; hc_.n = 4; for (int i = 0; i < 4; i++) hc_.core[i] = 6 + i; int fine = 1; for (int k = 0; k < 2; k++) { hc_share(k, 2, &s); fine &= CPU_COUNT(&s) == 2 && CPU_ISSET(6 + 2 * k, &s) && CPU_ISSET(7 + 2 * k, &s); } ok(fine, "four cores, two processes: two each");
        hc_.n = 2; fine = 1; for (int k = 0; k < 4; k++) { hc_share(k, 4, &s); fine &= CPU_COUNT(&s) == 1 && CPU_ISSET(6 + k % 2, &s); } ok(fine, "two cores, four processes: neighbours differ"); hc_.n = n_; }
    for (const char *const *e = (const char *const[]){ "x", "-1", "1x", "0", "65", NULL }; *e; e++) { setenv("HEXED_CORES", *e, 1); ok(cores_open() != NULL, "refused"); }
    /* a list of cores. a, b and last are allowed; one more core exists and is switched off, the one behind it does not exist */
    { char l[64], t[200]; const char *w; const int out = last + 1; put_list("present", 0, out); put_list("online", 0, last); sched_setaffinity(0, sizeof was, &was);
        for (const char *const *e = (const char *const[]){ "3,", ",3", "5-3", "3,,4", "3-", "3;4", "3,4x", "-3,4", "3-4-5", NULL }; *e; e++) { setenv("HEXED_CORES", *e, 1); w = cores_open(); ok(w && !strcmp(w, HC_USAGE), *e); }
        snprintf(l, sizeof l, "%d,%d", a, out + 1); setenv("HEXED_CORES", l, 1); w = cores_open(); ok(w && strstr(w, "does not exist"), "a core that does not exist"); setenv("HEXED_CORES", "0-99999999999", 1); w = cores_open(); ok(w && strstr(w, "does not exist"), "far too many");
        snprintf(l, sizeof l, "%d,%d", a, out); setenv("HEXED_CORES", l, 1); w = cores_open(); ok(w && strstr(w, "switched off now: "), "a core that is switched off");
        cpu_set_t few = was; CPU_CLR(last, &few); snprintf(l, sizeof l, "%d,%d", a, last); setenv("HEXED_CORES", l, 1); sched_setaffinity(0, sizeof few, &few); w = cores_open(); snprintf(t, sizeof t, "not allowed now: %d. ", last); ok(w && strstr(w, t), "a core that is not allowed, at the start"); sched_setaffinity(0, sizeof was, &was);
        /* a fast and a slow core, in another order and with a space: exactly these, although of two kinds */
        put("cap", a, 1024); put("cap", b, 600); snprintf(l, sizeof l, "%d, %d", b, a); setenv("HEXED_CORES", l, 1); ok(!cores_open() && hc_.list, "a list is taken"); memset(&hc_.may, 0, sizeof hc_.may); cpu_set_t two; CPU_ZERO(&two); CPU_SET(a, &two); CPU_SET(b, &two); if (FAULT == 9) hc_.list = 0;
        cores_begin(); ok(hc_.n == 2 && CPU_EQUAL(&hc_.all, &two), "exactly the named cores"); { const cpu_set_t p0 = of(0), p1 = of(kid); cpu_set_t both, any; CPU_AND(&both, &p0, &p1); CPU_OR(&any, &p0, &p1); ok(!CPU_COUNT(&both) && CPU_EQUAL(&any, &two), "one for each process"); } cores_end();
        /* the profile takes one away while it runs: the engine's own choice (the one fast core left out, up to four others). And gives it back */
        few = was; CPU_CLR(b, &few); hc_.base = few; if (FAULT == 10) CPU_CLR(b, &hc_.named); for (int i = 0; i < CPU_SETSIZE; i++) if (CPU_ISSET(i, &few)) put("cap", i, i == a ? 1024 : 600); cpu_set_t self; const int k = cores_pick(&few, HC_MOST, &self); cores_begin();
        ok(k == (have - 2 < 4 ? have - 2 : 4) && hc_.n == k && CPU_EQUAL(&hc_.all, &self) && !CPU_ISSET(a, &hc_.all) && (atomic_load(&hc_.go) & 1u), "a named core is taken away: its own choice, awake"); cores_end(); cores_begin(); ok(CPU_EQUAL(&hc_.all, &self), "and the next request as well"); cores_end();
        hc_.base = was; cores_begin(); ok(hc_.n == 2 && CPU_EQUAL(&hc_.all, &two), "the core is back: the named ones again"); cores_end(); sched_setaffinity(0, sizeof was, &was);
        snprintf(l, sizeof l, "%d-%d", last, last); setenv("HEXED_CORES", l, 1); ok(!cores_open() && CPU_COUNT(&hc_.named) == 1 && CPU_ISSET(last, &hc_.named), "one particular core"); setenv("HEXED_CORES", FAULT == 11 ? "2-2" : "2", 1); ok(!cores_open() && !hc_.list && hc_.most == 2, "a number alone is still how many");
        CPU_ZERO(&p); for (int i = 3; i < 6; i++) CPU_SET(i, &p); CPU_SET(8, &p); ok(!strcmp(hc_text(&p, t, sizeof t), "3-5,8"), "a set as text"); }
    setenv("HEXED_CORES", "off", 1); sched_setaffinity(0, sizeof was, &was); ok(!cores_open() && !hc_.most, "off"); cores_begin(); now = of(0); ok(CPU_EQUAL(&now, &was), "off: nothing changes"); cores_end();
    kill(kid, SIGKILL); waitpid(kid, NULL, 0); printf("%s, %d of %d\n", bad ? "FAIL" : "PASS", n - bad, n); return bad != 0; }
