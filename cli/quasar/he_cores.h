/* he_cores.h: which processor cores the engine works on, and how they stay awake while it answers. A token is handed from process to process about five times; each time a core has to wake up and see it.
 * The rule: up to HC_MOST cores of the fastest kind. If those are fewer than the processes of the engine (or than two), the next kinds give what is missing, so that every process has a core of its own; the first and the last process, which do more than hand on, get the fastest.
 * Measured in docs/development.md, "Cores": two processes on one fast core are slower than each on its own core of two kinds.
 * Cores of one kind are within 10 % of the best of them by the kernel's cpu_capacity, or by the highest clock where that says nothing. Cores the user (taskset) or the power profile does not allow are never taken; that is asked again
 * before every request, so a change of the profile is followed. Loading uses all cores as before.
 * Each process that runs a part of the model on the NPU has cores of its own among them: it watches for its answer, and two that watch on one core wait for each other's time slice (0.5 to 0.9 ms a token, 2026-12-29).
 * Threads named HC_APART (they read experts from the SSD while the NPU waits for them, swap_reader.h) get the other allowed cores: on ours they would take turns with threads that never sleep.
 * HEXED_CORES: auto (default), off, 1 to 64 (at most so many; 1 also takes a single one), turns (tests: one request as with off, one on our cores, one on our cores kept awake, and again).
 * A list (3,4,5 or 6-9; one particular core: 3-3) takes exactly these, of any kind. A core that does not exist, is switched off or not allowed (power profile, taskset) is an error at the start, before anything is loaded.
 * When one is taken away later (the user switches to Power Saver), the rule above chooses until all of them are back.
 * HEXED_CORES_AWAKE=0: the cores may sleep deeply between two steps. Test: test/cores_test.c */
#ifndef HE_CORES_H
#define HE_CORES_H
#include <dirent.h>
#include <linux/futex.h>
#include <pthread.h>
#include <sched.h>
#include <signal.h>
#include <stdatomic.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/prctl.h>
#include <sys/syscall.h>
#include <time.h>
#include <unistd.h>
#ifndef HE_CORES_SYS
#define HE_CORES_SYS "/sys/devices/system/cpu/cpu%d/cpu_capacity"
#define HE_CORES_HZ "/sys/devices/system/cpu/cpu%d/cpufreq/cpuinfo_max_freq"
#define HE_CORES_GROUP "/sys/devices/system/cpu/cpu%d/topology/cluster_id"
#endif
#ifndef HE_CORES_PRESENT
#define HE_CORES_PRESENT "/sys/devices/system/cpu/present"
#define HE_CORES_ONLINE "/sys/devices/system/cpu/online"
#endif
#ifndef HC_APART
#define HC_APART "hexed-ssd"
#endif
#define HC_MOST 4
#define HC_KEEP 64 /* threads that keep cores awake, at most */
static int hc_read(const char *form, int cpu) { char p[320]; int v = 0; snprintf(p, sizeof p, form, cpu); FILE *f = fopen(p, "r"); if (f) { if (fscanf(f, "%d", &v) != 1) v = 0; fclose(f); } return v > 0 ? v : 0; }
/* the fastest of the allowed cores into *fast; how many, 0 if all are alike or nothing is known */
static int cores_fast(const cpu_set_t *all, cpu_set_t *fast) {
    int cap[CPU_SETSIZE], most = 0, n = 0, k = 0; CPU_ZERO(fast);
    for (int i = 0; i < CPU_SETSIZE; i++) { cap[i] = CPU_ISSET(i, all) ? n++, hc_read(HE_CORES_SYS, i) : 0; if (cap[i] > most) most = cap[i]; }
    for (int i = 0; most && i < CPU_SETSIZE; i++) if (cap[i] * 10 >= most * 9) { CPU_SET(i, fast); k++; }
    return k == n ? 0 : k; }
/* up to `most` of the allowed cores into *out, by the rule above; `need`: how many it takes for every process to have one, at least two. Of one kind, those that share a cache first. order: the same cores, the fastest kind first; of two kinds, the second one changes places with the last (0.04 to 0.06 ms a step on an 8 Elite). How many, 0: nothing known, or a single core for all */
static int cores_pick(const cpu_set_t *may, int most, int need, cpu_set_t *out, int *order) {
    static int v[CPU_SETSIZE], g[CPU_SETSIZE]; int one = 1, first = 0, n = 0, kinds = 0; CPU_ZERO(out); if (most < 1) return 0;
    for (int i = 0; i < CPU_SETSIZE; i++) { v[i] = g[i] = 0; if (!CPU_ISSET(i, may)) continue; v[i] = hc_read(HE_CORES_SYS, i); g[i] = hc_read(HE_CORES_GROUP, i); if (!first) first = v[i]; one &= v[i] == first; }
    if (one) { static int hz[CPU_SETSIZE]; int all = 1; for (int i = 0; i < CPU_SETSIZE; i++) if (CPU_ISSET(i, may)) all &= (hz[i] = hc_read(HE_CORES_HZ, i)) > 0; /* no capacities, or the same for all: some kernels do not know them */
        for (int i = 0; all && i < CPU_SETSIZE; i++) if (CPU_ISSET(i, may)) v[i] = hz[i]; }
    if (need < 2) need = 2;
    if (need > most) need = most;
    for (int room = most; room > 0; room = need - n) { /* a kind at a time */
        int top = 0; for (int i = 0; i < CPU_SETSIZE; i++) if (v[i] > top) top = v[i];
        if (!top) break;
        kinds++; cpu_set_t kind, mine; CPU_ZERO(&kind); CPU_ZERO(&mine); for (int i = 0; i < CPU_SETSIZE; i++) if ((int64_t)v[i] * 10 >= (int64_t)top * 9) { CPU_SET(i, &kind); v[i] = 0; }
        while (room) { int group = -1, size = 0; for (int i = 0; i < CPU_SETSIZE; i++) if (CPU_ISSET(i, &kind)) { int k = 0; for (int j = 0; j < CPU_SETSIZE; j++) k += CPU_ISSET(j, &kind) && g[j] == g[i]; if (k > size) { size = k; group = g[i]; } }
            if (!size) break;
            for (int i = 0; i < CPU_SETSIZE && room; i++) if (CPU_ISSET(i, &kind) && g[i] == group) { CPU_SET(i, &mine); CPU_CLR(i, &kind); room--; } }
        for (int i = 0; i < CPU_SETSIZE; i++) if (CPU_ISSET(i, &mine)) { CPU_SET(i, out); order[n++] = i; } }
    if (n == 1 && most > 1) { CPU_ZERO(out); n = 0; }
    if (kinds > 1 && n > 2) { const int i = order[1]; order[1] = order[n - 1]; order[n - 1] = i; }
    return n; }
/* Packing the weights, below v81: not on the fastest cores. On an AYN Odin 3 Portal the hottest sensor rose to 103 C with every start, and to 45 C at most with the processor held back (2026-12-26 and 27).
 * QUASAR_PACK_CORES: slow or all; not given: slow where `cool` says so. on = 1 before, 0 after; the threads that pack get the cores of the one that starts them. How many cores, 0: nothing changed */
static int cores_pack(int on, int cool) {
    static cpu_set_t was; static int set; const char *e = getenv("QUASAR_PACK_CORES"); if (e && *e) cool = !strcmp(e, "slow");
    if (!on) { if (set) sched_setaffinity(0, sizeof was, &was); set = 0; return 0; }
    cpu_set_t fast, rest; if (!cool || sched_getaffinity(0, sizeof was, &was) || !cores_fast(&was, &fast)) return 0;
    CPU_XOR(&rest, &was, &fast); if (CPU_COUNT(&rest) < 2 || sched_setaffinity(0, sizeof rest, &rest)) return 0; /* one slow core alone would take minutes */
    set = 1; return CPU_COUNT(&rest); }
/* A core sleeps the deeper the longer nothing is due on it, and from deep sleep it needs up to 0.5 ms to wake up. A thread on each of our cores that asks for a wake-up every 0.8 ms keeps it in light sleep (1 us); that takes
 * 0.3 % of the core and no rights. Only while a request is at work */
#define HC_NAP 800000l
#ifndef HC_FAULT_KEEP
#define HC_FAULT_KEEP 0 /* tests */
#endif
static struct { int most, grow, turns, awake, n, threads, said; uint32_t asked; cpu_set_t base, may, set, all, named; int list; char why[400]; int core[HC_KEEP]; _Atomic uint32_t go; pid_t kid[16]; int kids; } hc_;
static void *hc_keep(void *a) { const int k = (int)(intptr_t)a; int at = -1; uint32_t seen = 0; prctl(PR_SET_TIMERSLACK, 1000ul);
    for (;;) { const uint32_t g = atomic_load(&hc_.go); if (!(g & 1u) || k >= hc_.n) { syscall(SYS_futex, &hc_.go, FUTEX_WAIT_PRIVATE, g, NULL, NULL, 0); continue; }
        if (g != seen) { seen = g; at = HC_FAULT_KEEP ? at : -1; } /* another request: hc_move() may have given this thread all cores meanwhile */
        if (at != hc_.core[k]) { cpu_set_t s; CPU_ZERO(&s); CPU_SET(hc_.core[k], &s); at = hc_.core[k]; (void)sched_setaffinity(0, sizeof s, &s); }
        const struct timespec t = { 0, HC_NAP }; nanosleep(&t, NULL); }
    return NULL; }
static void hc_awake(int on) { const uint32_t g = atomic_load(&hc_.go); if ((int)(g & 1u) == on) return;
    if (on) { sigset_t all, was; sigfillset(&all); pthread_sigmask(SIG_BLOCK, &all, &was); for (; hc_.threads < hc_.n; hc_.threads++) { pthread_t t; if (pthread_create(&t, NULL, hc_keep, (void *)(intptr_t)hc_.threads)) break; pthread_detach(t); } pthread_sigmask(SIG_SETMASK, &was, NULL); }
    atomic_store(&hc_.go, g + 1u); if (on) syscall(SYS_futex, &hc_.go, FUTEX_WAKE_PRIVATE, INT32_MAX, NULL, NULL, 0); }
static int hc_list(const char *file, cpu_set_t *s) { char b[4096]; FILE *f = fopen(file, "r"); if (!f) return 0; const char *p = fgets(b, sizeof b, f); fclose(f); CPU_ZERO(s); int n = 0; /* "0-7,9" */
    while (p && *p >= '0' && *p <= '9') { char *z; long a = strtol(p, &z, 10), e = a; if (*z == '-') e = strtol(z + 1, &z, 10); for (; a <= e && a < CPU_SETSIZE; a++) { CPU_SET((int)a, s); n++; } p = *z == ',' ? z + 1 : z; } return n; }
#ifndef HE_CORES_CGROUP
#define HE_CORES_CGROUP "/sys/fs/cgroup"
#endif
/* the cores that the power profile leaves to this program (cpuset of its control group or of the nearest one above that has one) */
static int hc_profile(cpu_set_t *s) { char l[1024], p[1200], *w = NULL; FILE *f = fopen("/proc/self/cgroup", "r"); while (f && fgets(l, sizeof l, f)) if (!strncmp(l, "0::/", 4)) { w = l + 3; w[strcspn(w, "\n")] = 0; break; } if (f) fclose(f);
    for (; w; ) { snprintf(p, sizeof p, HE_CORES_CGROUP "%s/cpuset.cpus.effective", w); if (hc_list(p, s)) return 1; char *c = strrchr(w, '/'); if (!c) break; *c = 0; } return 0; }
/* a set as "0-7,9" */
static const char *hc_text(const cpu_set_t *s, char *t, size_t size) { size_t at = 0; t[0] = 0; for (int i = 0; i < CPU_SETSIZE; i++) if (CPU_ISSET(i, s)) { int e = i; while (e + 1 < CPU_SETSIZE && CPU_ISSET(e + 1, s)) e++;
        const int k = snprintf(t + at, size - at, e > i ? "%s%d-%d" : "%s%d", at ? "," : "", i, e); if (k < 0 || (size_t)k >= size - at) break; at += (size_t)k; i = e; } if (!at) snprintf(t, size, "none"); return t; }
#define HC_USAGE "HEXED_CORES: auto, off, how many cores at most (4), or a list of cores (3,4,5 or 6-9)"
/* "3,4,5", "6-9", "3, 6-7" into hc_.named. NULL, or what is wrong */
static const char *hc_parse(const char *p) { CPU_ZERO(&hc_.named); cpu_set_t there; const int known = hc_list(HE_CORES_PRESENT, &there); char t[200];
    for (;;) { long v[2]; for (int k = 0; k < 2; k++) { while (*p == ' ') p++; if (*p < '0' || *p > '9') return HC_USAGE; char *z; v[k] = strtol(p, &z, 10); p = z; while (*p == ' ') p++; if (k) break; if (*p != '-') { v[1] = v[0]; break; } p++; }
        if (v[1] < v[0]) return HC_USAGE;
        for (long i = v[0]; i <= v[1]; i++) { if (i >= CPU_SETSIZE || (known && !CPU_ISSET((int)i, &there))) { snprintf(hc_.why, sizeof hc_.why, "HEXED_CORES: core %ld does not exist, this processor has %s", i, known ? hc_text(&there, t, sizeof t) : "fewer"); return hc_.why; } CPU_SET((int)i, &hc_.named); }
        if (!*p) break;
        if (*p++ != ',') return HC_USAGE; }
    if (CPU_COUNT(&hc_.named) > HC_KEEP) { snprintf(hc_.why, sizeof hc_.why, "HEXED_CORES: at most %d cores", HC_KEEP); return hc_.why; }
    return NULL; }
/* are all named cores among the allowed ones? NULL, or which are not, and why */
static const char *hc_missing(const cpu_set_t *may) { cpu_set_t on, off, no; char a[120], b[120]; CPU_AND(&on, &hc_.named, may); CPU_XOR(&no, &hc_.named, &on); if (!CPU_COUNT(&no)) return NULL;
    if (hc_list(HE_CORES_ONLINE, &on)) { CPU_AND(&on, &on, &no); CPU_XOR(&off, &no, &on); if (CPU_COUNT(&off)) { snprintf(hc_.why, sizeof hc_.why, "HEXED_CORES: switched off now: %s", hc_text(&off, a, sizeof a)); return hc_.why; } }
    snprintf(hc_.why, sizeof hc_.why, "HEXED_CORES: not allowed now: %s. The power profile (such as Power Saver) or taskset leaves only %s", hc_text(&no, a, sizeof a), hc_text(may, b, sizeof b)); return hc_.why; }
/* before the first request, by the process that answers them. NULL, or what is wrong with HEXED_CORES */
static const char *cores_open(void) { hc_.list = hc_.turns = 0; const char *e = getenv("HEXED_CORES"), *a = getenv("HEXED_CORES_AWAKE"); hc_.most = HC_MOST; hc_.grow = 1; hc_.awake = !(a && !strcmp(a, "0"));
    if (e && *e && strcmp(e, "auto")) { char *z; const long v = strtol(e, &z, 10); if (!strcmp(e, "off")) hc_.most = 0; else if (*e >= '0' && *e <= '9' && strpbrk(e, ",-")) { const char *w = hc_parse(e); if (w) return w; hc_.list = 1; } else if (!strcmp(e, "turns")) hc_.turns = 1; else if (*z || v < 1 || v > HC_KEEP) return HC_USAGE; else { hc_.most = (int)v; hc_.grow = 0; } }
    cpu_set_t p; if (sched_getaffinity(0, sizeof hc_.base, &hc_.base)) { hc_.most = hc_.list = 0; return NULL; }
    if (hc_.list) { const char *w = hc_missing(&hc_.base); if (w) return w; }
    if (hc_profile(&p) && CPU_EQUAL(&p, &hc_.base)) for (int i = 0; i < CPU_SETSIZE; i++) CPU_SET(i, &hc_.base); /* only the profile sets a limit, which may be another one later; else the user does, and that stays */
    return NULL; }
static void cores_child(pid_t p) { if (hc_.kids < 16) hc_.kid[hc_.kids++] = p; }
/* the cores of process k of `of`, out of the n chosen ones: a share of its own; with fewer cores than processes, neighbours differ */
static void hc_share(int k, int of, cpu_set_t *s) { const int n = hc_.n, z = n >= of ? n / of : 1; CPU_ZERO(s); for (int i = 0; i < z; i++) CPU_SET(hc_.core[(k * z + i) % n], s); }
/* all threads of this process and of its children; what they start later begins with the cores of the thread that starts it. The first thread of a process is the one that talks to the NPU */
static int hc_apart(pid_t p, pid_t t) { char f[80], n[32] = ""; snprintf(f, sizeof f, "/proc/%d/task/%d/comm", (int)p, (int)t); FILE *c = fopen(f, "r"); if (c) { if (!fgets(n, sizeof n, c)) *n = 0; fclose(c); } return !strcmp(n, HC_APART "\n"); }
static void hc_move(const cpu_set_t *set) { cpu_set_t rest = *set; if (hc_.n) { CPU_XOR(&rest, &hc_.may, set); if (CPU_COUNT(&rest) < 2) rest = hc_.may; } hc_.all = *set; for (int k = 0; k <= hc_.kids; k++) { const pid_t p = k ? hc_.kid[k - 1] : getpid(); cpu_set_t own = *set; if (hc_.n) hc_share(k, hc_.kids + 1, &own); if (!k) hc_.set = own;
        for (int again = 0; again < 2; again++) { char f[64]; snprintf(f, sizeof f, "/proc/%d/task", (int)p); DIR *d = opendir(f); if (!d) break;
            for (struct dirent *t; (t = readdir(d)); ) if (t->d_name[0] != '.') { const pid_t i = (pid_t)atoi(t->d_name); (void)sched_setaffinity(i, sizeof own, i == p ? &own : hc_apart(p, i) ? &rest : set); }
            closedir(d); } } }
/* first in a thread that helps the first process during a request (rows from the SSD, tokens to the reader): any of our cores. Else it would begin on those of the thread that starts it, which may be a single one, and watching */
static void cores_helper(void) { if (hc_.n) (void)sched_setaffinity(0, sizeof hc_.all, &hc_.all); }
/* around every request */
static void cores_begin(void) { if (!hc_.most) return;
    const uint32_t turn = hc_.turns ? hc_.asked++ % 3u : 2u; const int free_ = turn == 0u, up = hc_.awake && turn == 2u; cpu_set_t may, set; if (sched_setaffinity(0, sizeof hc_.base, &hc_.base) || sched_getaffinity(0, sizeof may, &may)) return;
    int n = 0, order[HC_KEEP]; const int need = hc_.kids + 1, most = hc_.grow && need > hc_.most ? need : hc_.most; if (free_) CPU_ZERO(&hc_.may); else if (CPU_EQUAL(&may, &hc_.may)) { (void)sched_setaffinity(0, sizeof hc_.set, &hc_.set); if (hc_.n && up) hc_awake(1); return; } else { hc_.may = may; const char *w = hc_.list ? hc_missing(&may) : NULL; if (w) printf("%s; the engine chooses by itself until they are back\n", w); if (hc_.list && !w) { set = hc_.named; for (int i = 0; i < CPU_SETSIZE; i++) if (CPU_ISSET(i, &set)) order[n++] = i; } else n = cores_pick(&may, most, need, &set, order); }
    if (!n) set = hc_.base;
    for (hc_.n = 0; hc_.n < n; hc_.n++) hc_.core[hc_.n] = order[hc_.n];
    hc_move(&set); if (n && up) hc_awake(1);
    if (!hc_.turns || hc_.said < 2) { hc_.said++; printf("CORES"); for (int i = 0; i < n; i++) printf(" %d", hc_.core[i]); printf(n ? " of %d allowed%s\n" : " all %d allowed%s\n", CPU_COUNT(&may), n && hc_.awake ? ", kept awake while answering" : ""); } }
static void cores_end(void) { hc_awake(0); }
#endif
