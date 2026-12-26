/* he_room.h: room for the weights. They cannot go to swap, other programs can: before the engine gives up for lack of memory it has their idle memory moved to zram and swap.
 * First by asking the user's own control groups (gentle: only memory of programs, no file pages). Where that is not possible, as in a container, a helper process takes DMA memory, which cannot
 * be swapped, piece by piece until the kernel has made the room, and gives it back. If memory runs out in the middle, the kernel ends the helper first, not one of the user's programs. */
#ifndef HE_ROOM_H
#define HE_ROOM_H
#include <fcntl.h>
#include <linux/dma-heap.h>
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
static uint64_t mem_line(const char *what); /* bytes, from /proc/meminfo */
static double hr_now(void) { struct timespec t; clock_gettime(CLOCK_MONOTONIC, &t); return (double)t.tv_sec + 1e-9 * (double)t.tv_nsec; }
static void hr_swaps(uint64_t *zram, uint64_t *disk) { /* free bytes */
    FILE *f = fopen("/proc/swaps", "r"); char l[512], n[256], t[32]; unsigned long long z, u; *zram = *disk = 0;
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
static void hr_ask(uint64_t need) {
    char p[2][200]; const unsigned u = (unsigned)getuid(); snprintf(p[0], sizeof p[0], "/sys/fs/cgroup/user.slice/user-%u.slice/user@%u.service/app.slice/memory.reclaim", u, u); snprintf(p[1], sizeof p[1], "/sys/fs/cgroup/user.slice/user-%u.slice/user@%u.service/memory.reclaim", u, u);
    const double t0 = hr_now();
    for (int i = 0; i < 2; i++) { const int fd = open(p[i], O_WRONLY | O_CLOEXEC); if (fd < 0) continue;
        for (int bad = 0; bad < 3 && mem_line("MemAvailable:") < need && hr_now() - t0 < 40; ) { uint64_t z, d; hr_swaps(&z, &d); if (z + d < (300ull << 20)) break; static const char q[] = "256M swappiness=max"; if (write(fd, q, sizeof q - 1) < 0) bad++; }
        close(fd); }
}
static uint64_t hr_low(void) { /* where the kernel begins to free memory by itself: bytes, all zones. Below lie the reserves that drivers and the network live on */
    FILE *f = fopen("/proc/zoneinfo", "r"); char l[256]; unsigned long long v, z = 0; while (f && fgets(l, sizeof l, f)) if (sscanf(l, " low %llu", &v) == 1) z += v; if (f) fclose(f);
    z *= (unsigned long long)sysconf(_SC_PAGESIZE); return z > (64ull << 20) ? z : 64ull << 20;
}
/* pages: until that much is really free, file pages that could go do not count. Gently: a piece only while there is three quarters of hr_low() free. That is little enough for the kernel to
 * begin, and far above its reserves: taking memory as fast as it comes left the drivers of an AYN Odin 3 Portal without any, and the device restarted (2026-12-26). */
static int hr_hold(uint64_t need, int pages) { /* the helper; 0: there is room */
    { const int fd = open("/proc/self/oom_score_adj", O_WRONLY | O_CLOEXEC); if (fd < 0 || write(fd, "1000", 4) != 4) return 1; close(fd); }
    const int h = open(HR_HEAP, O_RDONLY | O_CLOEXEC); if (h < 0) return 1;
    const uint64_t calm = hr_low() / 4u * 3u + HR_STEP; const char *const what = pages ? "MemFree:" : "MemAvailable:"; uint64_t held = 0; double t = hr_now();
    while (held + mem_line(what) < need) {
        uint64_t z, d; hr_swaps(&z, &d); if (z + d < (300ull << 20) || held >= need) return 1;
        if (mem_line("MemFree:") < calm) { if (hr_now() - t > 3) return 1; usleep(5000); continue; } /* the kernel is at work; 3 s without a piece: nothing goes out any more */
        struct dma_heap_allocation_data a = { .len = HR_STEP, .fd_flags = O_RDWR | O_CLOEXEC }; if (ioctl(h, DMA_HEAP_IOCTL_ALLOC, &a)) return 1;
        held += HR_STEP; t = hr_now(); }
    return 0; /* its end gives everything back */
}
static void hr_help(uint64_t need, int pages) {
    fflush(NULL); const pid_t p = fork(); if (!p) { signal(SIGTERM, SIG_DFL); signal(SIGINT, SIG_DFL); _exit(hr_hold(need, pages)); } if (p < 0) return;
    const double t0 = hr_now(); int st; while (waitpid(p, &st, WNOHANG) == 0) { if (hr_now() - t0 > 60) kill(p, SIGKILL); usleep(10000); }
    for (int i = 0; i < 50 && mem_line(pages ? "MemFree:" : "MemAvailable:") < need; i++) usleep(20000); /* freeing takes a moment */
}
/* Before a large block of memory that cannot be swapped: the kernel has its pages ready, and need not look for them while everybody else waits */
static void hr_ready(uint64_t bytes) { const uint64_t n = bytes + 2u * hr_low(); if (!getenv("QUASAR_GEN_TEST_FREE") && mem_line("MemFree:") < n) hr_help(n, 1); }
/* Until `need` bytes are available, or no more can be done. The caller looks at what is available then */
static void hr_make(uint64_t need) {
    if (getenv("QUASAR_GEN_TEST_FREE")) return;
    hr_ask(need); if (mem_line("MemAvailable:") >= need) return;
    hr_help(need, 0);
}
#endif
