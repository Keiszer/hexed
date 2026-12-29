/* sc3_heap_2mb.h: areas of weights that begin on 2 MB in physical memory.
 * The DSP's address translation takes 2 MB at once only where physical and device address both lie on 2 MB, else 4 KB at a time. The heap hands out pieces of 1 MB at most, so one loose piece in front of an area shifts
 * all of it. Proven with another model (architectures session, 2026-12-28, Muse-Glimmer-30B, within one load): shifted areas are read at 93 to 95 GB/s, the others at 114 to 121, and writing falls by a quarter.
 * Here: the areas that every token reads are asked for first. Before each, h2_align() takes loose pieces of 1 MB until a new block of 2 MB begins; /proc/buddyinfo shows it: a piece that cuts a larger block leaves one more
 * loose piece behind, and that one is taken as well. Then the pieces go back, and what is read little (states, work area) uses them up. Physical addresses are not visible without root, only these counts.
 * The counts are the whole system's: only one process at a time may ask, so h2_lock() holds the heap's device file (flock; gone with the process). Other programs can still disturb: that costs speed, never a result. */
#ifndef SC3_HEAP_2MB_H
#define SC3_HEAP_2MB_H
#include <errno.h>
#include <fcntl.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/file.h>
#include <sys/ioctl.h>
#include <time.h>
#include <unistd.h>
#include <linux/dma-heap.h>
#define H2_HEAP "/dev/dma_heap/system"
#define H2_KEEP (1ull << 30) /* bytes that stay available for everybody else while pieces are held */
#define H2_MOST 200          /* pieces of memory held at once, each with a file descriptor */
#define H2_WAIT 30.          /* s for the lock; then without alignment */
static struct { int heap, fd[H2_MOST], n; } h2 = { .heap = -1 };
static double h2_now(void) { struct timespec t; clock_gettime(CLOCK_MONOTONIC, &t); return (double)t.tv_sec + (double)t.tv_nsec / 1e9; }
/* free memory of all zones: loose pieces of 1 MB, and larger blocks counted in pieces of 2 MB. When a zone has no large blocks left, the kernel goes on to the next */
struct h2_free { long loose, large; };
static struct h2_free h2_free(void) {
    struct h2_free v = { 0, 0 }; FILE *f = fopen("/proc/buddyinfo", "r"); char l[512], z[16]; int at; const uint64_t page = (uint64_t)sysconf(_SC_PAGESIZE);
    while (f && fgets(l, sizeof l, f)) { if (sscanf(l, "Node %*d, zone %15s%n", z, &at) != 1) continue; char *p = l + at, *e; uint64_t b = page;
        for (unsigned long n; n = strtoul(p, &e, 10), e != p; p = e, b *= 2) { if (b == 1048576u) v.loose += (long)n; else if (b > 1048576u) v.large += (long)(n * (b / 2097152u)); } }
    if (f) fclose(f);
    return v;
}
static uint64_t h2_avail(void) { FILE *m = fopen("/proc/meminfo", "r"); char l[128]; unsigned long long v = 0; while (m && fgets(l, sizeof l, m)) if (sscanf(l, "MemAvailable: %llu", &v) == 1) break; if (m) { fclose(m); } return v << 10; }
static int h2_take(long mb) { struct dma_heap_allocation_data a = { .len = (uint64_t)mb << 20, .fd_flags = O_RDWR | O_CLOEXEC }; if (h2.heap < 0 || h2.n == H2_MOST || ioctl(h2.heap, DMA_HEAP_IOCTL_ALLOC, &a)) return 0; h2.fd[h2.n++] = (int)a.fd; return 1; }
static void h2_drop(void) { close(h2.fd[--h2.n]); }
static void h2_release(void) { while (h2.n) h2_drop(); }
/* The loose pieces go back, and instead `bytes` of large blocks are held: for the processes that ask later. While the loose ones are still held, the heap cuts large blocks. 0: not enough memory, nothing is held */
static int h2_keep_only(uint64_t bytes) {
#ifdef MOCK_QUASAR
    bytes = ~0ull - H2_KEEP; /* the stand-in takes no memory for others */
#endif
    const int n = h2.n, ok = h2_avail() > bytes + H2_KEEP && h2_take((long)((bytes + 1048575u) >> 20)); for (int i = 0; i < n; i++) close(h2.fd[i]);
    if (ok) h2.fd[0] = h2.fd[n];
    h2.n = ok; return ok;
}
/* gives back all that is held but one: number i (h2.n - 1 right after its h2_take()) */
static void h2_only(int i) { for (int k = 0; k < h2.n; k++) if (k != i) close(h2.fd[k]);
    h2.fd[0] = h2.fd[i]; h2.n = 1; }
static int h2_lock(void) { /* 1: this process alone asks now */
    const double t0 = h2_now(); if (h2.heap < 0) h2.heap = open(H2_HEAP, O_RDONLY | O_CLOEXEC); if (h2.heap < 0) return 0;
    while (flock(h2.heap, LOCK_EX | LOCK_NB)) { if ((errno != EWOULDBLOCK && errno != EINTR) || h2_now() - t0 > H2_WAIT) { close(h2.heap); h2.heap = -1; return 0; } { const struct timespec w = { 0, 2000000 }; nanosleep(&w, NULL); } }
    return 1;
}
static void h2_let_ask(void) { if (h2.heap >= 0) close(h2.heap); h2.heap = -1; } /* others may ask; what is held stays held until h2_release() */
static void h2_unlock(void) { h2_release(); h2_let_ask(); }
/* 1: the next piece asked for begins a block of 2 MB. need: bytes of the areas that still have to come before the pieces go back. 0: no large blocks left, too little memory, or too much going on */
static int h2_align(uint64_t need) {
#ifdef MOCK_QUASAR
    (void)need; return 0; /* the stand-in's areas do not come from the heap */
#else
    const uint64_t f = h2_avail(), keep = need + H2_KEEP; long room = f > keep ? (long)((f - keep) >> 20) : 0, most = 1024;
    for (int k = 0; k < 64; k++) {
        const struct h2_free v = h2_free(); if (!v.large) return 0;
        long n = (v.loose + 1) / 2; if (n > most) n = most; if (n > room - 1) n = room - 1; if (n < 1) n = 1;
        if (n + 1 > room || !h2_take(n)) return 0;
        const long d = h2_free().loose - v.loose;
        if (d == -n) { room -= n; continue; } /* all of them loose ones */
        if (n > 1) { h2_drop(); most = n / 2; continue; } /* larger blocks were cut: fewer at a time */
        room--; if (d == 1 && h2_take(1)) { room--; if (h2_free().loose == v.loose) return 1; } } /* one block was cut, and its other half is taken as well */
    return 0;
#endif
}
#endif
