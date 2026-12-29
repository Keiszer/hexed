/* he_room.h: room for the weights. They cannot go to swap, other programs can: before the engine gives up for lack of memory it has their idle memory moved to zram and swap.
 * First by asking the user's own control groups (gentle: only memory of programs, no file pages). In a Distrobox container those of the host lie under /run/host; until 2026-12-27 only the usual place was
 * looked at, so on an AYN Odin 3 Portal it was always the helper. Where that is not possible or not enough, a helper process takes DMA memory, which cannot
 * be swapped, piece by piece until the kernel has made the room, and gives it back. If memory runs out in the middle, the kernel ends the helper first, not one of the user's programs. */
#ifndef HE_ROOM_H
#define HE_ROOM_H
#include <fcntl.h>
#include <linux/dma-heap.h>
#include <pthread.h>
#include <signal.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/ioctl.h>
#include <sys/wait.h>
#include <time.h>
#include <unistd.h>
#define HR_HEAP "/dev/dma_heap/system"
#define HR_KEEP 400000000ull /* memory of programs that is in use all the time and would only come back */
#define HR_STEP (16ull << 20)
#ifndef HR_ROOTS /* tests have their own */
#define HR_ROOTS "", "/run/host"
#define HR_SWAPS "/proc/swaps"
#define HR_WAITS "/proc/pressure/memory"
#define HR_ASK 40.0      /* s to ask for memory that there is no start without */
#define HR_ASK_SOFT 20.0 /* s with another way out: with full memory on an X2 Elite all had come after 16 s (2026-12-29) */
#endif
#define HR_WAIT_MAX 100000ull /* us in 2 s: 5 % */
static int hr_way; /* how room was made: bit 0 by the control groups, bit 1 by the helper, bit 2: which stopped because programs had to wait */
static const char *hr_how(void) { static const char *const t[] = { "nothing done", "asked for, gently", "pressed out by the helper", "asked for, the rest pressed out by the helper" }; return hr_way & 4 ? "asked for, and pressed only until programs had to wait" : t[hr_way & 3]; }
/* us since the start of the system in which all programs with work to do waited for memory. The averages in the same line come up to 2 s late. 0: unknown */
static uint64_t hr_waits(void) { FILE *f = fopen(HR_WAITS, "r"); char l[200], *p; unsigned long long v = 0; while (f && fgets(l, sizeof l, f)) if (!strncmp(l, "full ", 5) && (p = strstr(l, "total="))) v = strtoull(p + 6, NULL, 10) + 1u; if (f) fclose(f); return v; }
static uint64_t mem_line(const char *what); /* bytes, from /proc/meminfo */
static double hr_now(void) { struct timespec t; clock_gettime(CLOCK_MONOTONIC, &t); return (double)t.tv_sec + 1e-9 * (double)t.tv_nsec; }
static void hr_swaps(uint64_t *zram, uint64_t *disk) { /* free bytes */
    FILE *f = fopen(HR_SWAPS, "r"); char l[512], n[256], t[32]; unsigned long long z, u; *zram = *disk = 0;
    while (f && fgets(l, sizeof l, f)) if (sscanf(l, "%255s %31s %llu %llu", n, t, &z, &u) == 4 && z >= u) *(strstr(n, "zram") ? zram : disk) += (z - u) << 10;
    if (f) fclose(f);
}
/* About what can be gained: idle memory of programs, less what it still takes when compressed */
static uint64_t hr_gain(void) {
    if (getenv("QUASAR_GEN_TEST_FREE")) return 0;
    uint64_t zram, disk, used = mem_line("AnonPages:") + mem_line("Shmem:"); hr_swaps(&zram, &disk); used = used > HR_KEEP ? used - HR_KEEP : 0;
    double r = 2.5; FILE *f = fopen("/sys/block/zram0/mm_stat", "r"); unsigned long long o, c, m; if (f) { if (fscanf(f, "%llu %llu %llu", &o, &c, &m) == 3 && o > (256ull << 20) && m) r = (double)o / (double)m; fclose(f); }
    if (r < 1.5) r = 1.5; else if (r > 4) r = 4;
    const uint64_t a = used < zram ? used : zram, b = used - a < disk ? used - a : disk; return (uint64_t)((double)a * (1 - 1 / r)) + b;
}
/* One thread that asks one group, until there is `need`, or it was refused `tries` times. A refusal means that the kernel went round 16 times and found nothing. Every thread opens the file for itself:
 * the kernel does requests through the same open file one after the other. O_APPEND changes nothing for the kernel, and lets the test count */
struct hr_job { const char *path; uint64_t need; double until; int mb, tries, done; };
static void *hr_asker(void *v) {
    struct hr_job *j = v; char q[40]; const int len = snprintf(q, sizeof q, "%dM swappiness=max", j->mb), fd = open(j->path, O_WRONLY | O_APPEND | O_CLOEXEC); if (fd < 0) return NULL;
    for (int bad = 0; bad < j->tries && mem_line("MemAvailable:") < j->need && hr_now() < j->until; ) { uint64_t z, d; hr_swaps(&z, &d); if (z + d < (300ull << 20)) break; if (write(fd, q, (size_t)len) < 0) bad++; else j->done++; }
    close(fd); return NULL; }
/* QUASAR_ROOM_ASKERS: threads that ask at the same time, 1 to 8, default 4; together never more than 256 MB asked for at once. One alone made 60 MB of room a second on an AYN Odin 3 Portal: it compresses every page itself */
static int hr_askers(void) { const char *e = getenv("QUASAR_ROOM_ASKERS"); const int n = e ? atoi(e) : 0; return n >= 1 && n <= 8 ? n : 4; }
static int hr_group(const char *path, uint64_t need, double until, int tries) { /* how many requests were met */
    if (access(path, W_OK)) return 0;
    struct hr_job j[8]; pthread_t t[8]; int up[8] = { 0 }, done = 0; const int n = hr_askers();
    for (int i = 0; i < n; i++) { j[i] = (struct hr_job){ path, need, until, 256 / n, tries, 0 }; if (i) up[i] = !pthread_create(&t[i], NULL, hr_asker, &j[i]); }
    hr_asker(&j[0]); done = j[0].done; for (int i = 1; i < n; i++) if (up[i]) { pthread_join(t[i], NULL); done += j[i].done; }
    return done; }
static void hr_ask(uint64_t need, int soft) { /* the user's applications first, then the desktop as well. soft: there is another way out */
    static const char *const root[] = { HR_ROOTS }, *const part[] = { "app.slice/", "" }; const unsigned u = (unsigned)getuid(); const double t0 = hr_now();
    for (size_t i = 0; i < 2 * sizeof root / sizeof *root; i++) { char p[400]; snprintf(p, sizeof p, "%s/sys/fs/cgroup/user.slice/user-%u.slice/user@%u.service/%smemory.reclaim", root[i / 2], u, u, part[i % 2]);
        if (hr_group(p, need, t0 + (soft ? HR_ASK_SOFT : HR_ASK), i % 2 ? 3 : 1)) hr_way |= 1; }
}
static uint64_t hr_low(void) { /* where the kernel begins to free memory by itself: bytes, all zones. Below lie the reserves that drivers and the network live on */
    FILE *f = fopen("/proc/zoneinfo", "r"); char l[256]; unsigned long long v, z = 0; while (f && fgets(l, sizeof l, f)) if (sscanf(l, " low %llu", &v) == 1) z += v; if (f) fclose(f);
    z *= (unsigned long long)sysconf(_SC_PAGESIZE); return z > (64ull << 20) ? z : 64ull << 20;
}
/* pages: until that much is really free, file pages that could go do not count. Gently: a piece only while there is three quarters of hr_low() free. That is little enough for the kernel to
 * begin, and far above its reserves: taking memory as fast as it comes left the drivers of an AYN Odin 3 Portal without any, and the device restarted (2026-12-26). */
static int hr_hold(uint64_t need, int pages, int soft) { /* the helper; 0: there is room. soft: 2 as soon as programs have to wait */
    { const int fd = open("/proc/self/oom_score_adj", O_WRONLY | O_CLOEXEC); if (fd < 0 || write(fd, "1000", 4) != 4) return 1; close(fd); }
    const int h = open(HR_HEAP, O_RDONLY | O_CLOEXEC); if (h < 0) return 1;
    const uint64_t calm = hr_low() / 4u * 3u + HR_STEP; const char *const what = pages ? "MemFree:" : "MemAvailable:"; uint64_t held = 0, w0 = soft ? hr_waits() : 0; double t = hr_now(), tw = t;
    while (held + mem_line(what) < need) {
        uint64_t z, d; hr_swaps(&z, &d); if (z + d < (300ull << 20) || held >= need) return 1;
        if (soft) { const uint64_t w = hr_waits(); if (w > w0 + HR_WAIT_MAX) return 2; if (hr_now() - tw > 2) { w0 = w; tw = hr_now(); } }
        if (mem_line("MemFree:") < calm) { if (hr_now() - t > 3) return 1; usleep(5000); continue; } /* the kernel is at work; 3 s without a piece: nothing goes out any more */
        struct dma_heap_allocation_data a = { .len = HR_STEP, .fd_flags = O_RDWR | O_CLOEXEC }; if (ioctl(h, DMA_HEAP_IOCTL_ALLOC, &a)) return 1;
        held += HR_STEP; t = hr_now(); }
    return 0; /* its end gives everything back */
}
static void hr_help(uint64_t need, int pages, int soft) {
    fflush(NULL); const pid_t p = fork(); if (!p) { signal(SIGTERM, SIG_DFL); signal(SIGINT, SIG_DFL); _exit(hr_hold(need, pages, soft)); } if (p < 0) return;
    const double t0 = hr_now(); int st; while (waitpid(p, &st, WNOHANG) == 0) { if (hr_now() - t0 > 60) kill(p, SIGKILL); usleep(10000); }
    if (WIFEXITED(st) && WEXITSTATUS(st) == 2) hr_way |= 4;
    for (int i = 0; i < 50 && mem_line(pages ? "MemFree:" : "MemAvailable:") < need; i++) usleep(20000); /* freeing takes a moment */
}
/* Before a large block of memory that cannot be swapped: the kernel has its pages ready, and need not look for them while everybody else waits */
static void hr_ready(uint64_t bytes) { const uint64_t n = bytes + 2u * hr_low(); if (!getenv("QUASAR_GEN_TEST_FREE") && mem_line("MemFree:") < n) hr_help(n, 1, 0); }
/* Until `need` bytes are available, or no more can be done. The caller looks at what is available then. must: what it cannot do without. The helper is for that only: the kernel moves nothing before free memory is
 * nearly gone, so the helper has to use it up. For the reserve of 1 GB it did so, too, until 2026-12-28, also where nothing was to be had: 52 MB were available for a moment on an AYN Odin 3 Portal */
static void hr_make(uint64_t need, uint64_t must) {
    if (getenv("QUASAR_GEN_TEST_FREE")) return;
    hr_way = 0; hr_ask(need, 0); if (mem_line("MemAvailable:") >= (must < need ? must : need)) return;
    hr_way |= 2;
    hr_help(must < need ? must : need, 0, 0);
}
/* For a caller that has another way out (experts on the SSD): asks, and presses only if what is idle then would do, and only until programs have to wait. With the laptop's memory filled on purpose, hr_make
 * left 0.5 GB for 5 s, and programs waited up to 18 % of the time for something that was not needed (2026-12-29). A kernel that does not count the waiting: only asking */
static void hr_try(uint64_t need) {
    if (getenv("QUASAR_GEN_TEST_FREE")) return;
    hr_way = 0; hr_ask(need, 1); const uint64_t have = mem_line("MemAvailable:"); if (have >= need || have + hr_gain() < need || !hr_waits()) return;
    hr_way |= 2; hr_help(need, 0, 1);
}
#endif
