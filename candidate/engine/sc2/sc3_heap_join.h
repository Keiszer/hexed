/* sc3_heap_join.h: memory for a model's weights in large pieces that the kernel has joined for us, as dma-bufs for the DSP. For every device with Linux; nothing here knows a chip.
 * Why: an IOMMU reads fastest through entries of 2 MB, and the system heap hands out pieces of 1 MB at most, which only sometimes lie side by side. Its memory cannot be moved either, so that each model leaves the free memory more scattered than before.
 * How: pages of a memfd are joined by MADV_COLLAPSE into pieces of one page middle directory (2 MB with pages of 4 KB) and pinned at once by /dev/udmabuf, no root needed. What is missing is asked for again, after waking kswapd, which lets the kernel try blocks again that it had given up.
 * Without /dev/udmabuf (a kernel may lack it) the pieces cannot become dma-bufs. They are then only held and given back area by area, each time right before the system heap is asked for that area, which finds them.
 * Use: sj_open() for all weights together, then for one area after the other, the most read first, sj_take(); NULL: no dma-buf, call sj_give() and take the area from the system heap. sj_done() gives back what is left over. sj_free() for an area. Without MADV_COLLAPSE sj_open() finds 0 bytes and all goes the old way; P.end says why. */
#ifndef SC3_HEAP_JOIN_H
#define SC3_HEAP_JOIN_H
#include <errno.h>
#include <fcntl.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>
#include <unistd.h>
#include <sys/ioctl.h>
#include <sys/mman.h>
#include <sys/syscall.h>
#include <linux/udmabuf.h>
#ifndef MADV_COLLAPSE
#define MADV_COLLAPSE 25
#endif
/* from linux/fs.h, which brings names of its own that clash with others (MS_...) and is too old on some systems: which pages of a range are huge */
struct sj_region { uint64_t start, end, kinds; };
struct sj_scan { uint64_t size, flags, start, end, walk_end, vec, vec_len, max_pages, inverted, mask, any_of, give; };
#define SJ_SCAN _IOWR('f', 16, struct sj_scan)
#define SJ_PRESENT 8u
#define SJ_HUGE 64u
#define SJ_BATCH 32u /* pieces pinned together while the others are still being joined */
#define SJ_FAILS 64 /* refusals that end a round: each makes the kernel push out some memory of others. A piece that was joined and lost again by pinning does not make up for one */
/* The search ends after SJ_ROUNDS rounds and SJ_PAUSE ms that did not bring SJ_GAIN. The gain comes in bursts, 10 to 12 rounds and up to 2 s apart (measured), because the kernel puts attempts off after failures. Many short rounds are better than long ones: with 1,024 refusals a round it found less and pushed out more */
#define SJ_GAIN (128u << 20)
#define SJ_PAUSE 2000
#define SJ_ROUNDS 24
struct sj_pool { int mfd, dev, pm; uint32_t n, got, used; size_t piece; char *base; uint8_t *ok; int *pin; double ms, swapped; int rounds, hold; const char *end; }; /* hold: pieces are only held, there is no udmabuf */
static int sj_no_pin; /* 1, a test: as if there were no udmabuf */
static double sj_ms(void) { struct timespec t; clock_gettime(CLOCK_MONOTONIC, &t); return (double)t.tv_sec * 1e3 + (double)t.tv_nsec / 1e6; }
/* the number behind KEY in a file of /proc or /sys; -1: not there */
static double sj_num(const char *file, const char *key) { FILE *f = fopen(file, "r"); char l[256], *q; double v = -1; if (!f) return v; while (v < 0 && fgets(l, sizeof l, f)) if ((q = strstr(l, key)) && (q == l || *key == 'a')) v = atof(q + strlen(key)); fclose(f); return v; }
/* one request for 2 MB of the kernel's own memory: when no such block is free it wakes kswapd */
static void sj_wake(void) { uint32_t q[64] = { 0 }; /* struct io_uring_params, 120 bytes */ const int f = (int)syscall(__NR_io_uring_setup, 32768, q); if (f >= 0) close(f); }
static int sj_whole(const struct sj_pool *P, uint32_t i) { struct sj_region g[2]; char *const a = P->base + i * P->piece; struct sj_scan s = { .size = sizeof s, .start = (uint64_t)(uintptr_t)a, .end = (uint64_t)(uintptr_t)(a + P->piece), .vec = (uint64_t)(uintptr_t)g, .vec_len = 2, .mask = SJ_PRESENT | SJ_HUGE, .give = SJ_HUGE };
    return ioctl(P->pm, SJ_SCAN, &s) == 1 && g[0].start == s.start && g[0].end == s.end; }
/* a dma-buf of the pieces id[0..k); they are pinned as long as it is open */
static int sj_buf(const struct sj_pool *P, const uint32_t *id, uint32_t k) { struct udmabuf_create_list *l = malloc(sizeof *l + k * sizeof l->list[0]); if (!l) return -1; uint32_t m = 0; for (uint32_t i = 0; i < k; i++) { const uint64_t o = (uint64_t)id[i] * P->piece; if (m && l->list[m - 1].offset + l->list[m - 1].size == o) l->list[m - 1].size += P->piece; else l->list[m++] = (struct udmabuf_create_item){ .memfd = (uint32_t)P->mfd, .offset = o, .size = P->piece }; }
    l->flags = UDMABUF_FLAGS_CLOEXEC; l->count = m; const int f = ioctl(P->dev, UDMABUF_CREATE_LIST, l); free(l); return f; }
/* joins and pins what is missing in one batch. Pinning may move a piece and split it (out of a CMA area): then it is missing again */
static int sj_batch(struct sj_pool *P, uint32_t b, int *fails) { const uint32_t a = b * SJ_BATCH, e = a + SJ_BATCH < P->n ? a + SJ_BATCH : P->n; int more = 0; for (uint32_t i = a; i < e && *fails < SJ_FAILS; i++) if (!P->ok[i]) { char *const q = P->base + i * P->piece; *(volatile char *)q = 1; if (!madvise(q, P->piece, MADV_COLLAPSE)) P->ok[i] = 1, more = 1; else ++*fails; }
    if (P->hold) return 0;
    for (int again = 0; more && again < 3; again++) { uint32_t id[SJ_BATCH], k = 0; for (uint32_t i = a; i < e; i++) if (P->ok[i]) id[k++] = i; const int f = k ? sj_buf(P, id, k) : -1; if (P->pin[b] >= 0) close(P->pin[b]); P->pin[b] = f; if (k && f < 0) return -1; more = 0; for (uint32_t i = 0; i < k; i++) if (!sj_whole(P, id[i])) P->ok[id[i]] = 0, more = 1; }
    return 0; }
static void sj_done(struct sj_pool *P) { if (!P->end) return; /* never opened: its file numbers are 0, not -1 */ if (P->pin) for (uint32_t b = 0; b * SJ_BATCH < P->n; b++) if (P->pin[b] >= 0) close(P->pin[b]);
    if (P->base && P->mfd >= 0) for (uint32_t i = 0; i < P->n; i++) if (P->ok[i] != 2) (void)fallocate(P->mfd, FALLOC_FL_PUNCH_HOLE | FALLOC_FL_KEEP_SIZE, (off_t)(i * P->piece), (off_t)P->piece);
    if (P->base) munmap(P->base, P->n * P->piece); if (P->mfd >= 0) close(P->mfd); if (P->dev >= 0) close(P->dev); if (P->pm >= 0) close(P->pm); free(P->ok); free(P->pin); P->base = NULL; P->ok = NULL; P->pin = NULL; P->n = 0; P->mfd = P->dev = P->pm = -1; }
/* joins up to `bytes`, for `most_ms` at most, and never goes below `keep` bytes of available memory; returns the bytes that are there in whole pieces */
static uint64_t sj_open(struct sj_pool *P, uint64_t bytes, double most_ms, uint64_t keep) { memset(P, 0, sizeof *P); P->mfd = P->dev = P->pm = -1; P->end = "not possible here"; const double t0 = sj_ms(), size = sj_num("/sys/kernel/mm/transparent_hugepage/hpage_pmd_size", ""); if (size < 65536 || size > 64e6) return 0; P->piece = (size_t)size;
    const double av = sj_num("/proc/meminfo", "MemAvailable:") * 1024.; if (av < (double)keep + (double)P->piece) { P->end = "too little memory"; return 0; } if ((double)bytes > av - (double)keep) bytes = (uint64_t)(av - (double)keep); const uint32_t n = (uint32_t)((bytes + P->piece - 1) / P->piece); const size_t len = (size_t)n * P->piece;
    P->dev = open("/dev/udmabuf", O_RDWR | O_CLOEXEC); P->pm = open("/proc/self/pagemap", O_RDONLY | O_CLOEXEC); P->mfd = memfd_create("weights", MFD_ALLOW_SEALING | MFD_CLOEXEC); P->ok = calloc(n, 1); P->pin = malloc((n / SJ_BATCH + 1) * sizeof *P->pin); if (sj_no_pin && P->dev >= 0) { close(P->dev); P->dev = -1; } P->hold = P->dev < 0 || P->mfd < 0 || ftruncate(P->mfd, (off_t)len) || fcntl(P->mfd, F_ADD_SEALS, F_SEAL_SHRINK); if (P->hold && P->mfd >= 0) { close(P->mfd); P->mfd = -1; } if (P->pm < 0 || !P->ok || !P->pin) { sj_done(P); return 0; }
    char *const r = mmap(NULL, len + P->piece, PROT_NONE, MAP_PRIVATE | MAP_ANONYMOUS | MAP_NORESERVE, -1, 0); if (r == MAP_FAILED) { sj_done(P); return 0; } char *const p = (char *)(((uintptr_t)r + P->piece - 1) & ~(uintptr_t)(P->piece - 1)); if (p > r) munmap(r, (size_t)(p - r)); if (r + P->piece > p) munmap(p + len, (size_t)(r + P->piece - p));
    if (mmap(p, len, PROT_READ | PROT_WRITE, P->hold ? MAP_PRIVATE | MAP_ANONYMOUS | MAP_FIXED | MAP_NORESERVE : MAP_SHARED | MAP_FIXED, P->mfd, 0) == MAP_FAILED) { munmap(p, len); sj_done(P); return 0; } P->base = p; P->n = n; for (uint32_t b = 0; b <= n / SJ_BATCH; b++) P->pin[b] = -1;
    const double sw0 = sj_num("/proc/vmstat", "pswpout "), page = (double)sysconf(_SC_PAGESIZE); double grown = t0; uint32_t first = 0, last = 0; int since = 0; const uint32_t much = (uint32_t)(SJ_GAIN / P->piece) + 1; P->end = "all there";
    for (;;) { int bad = 0, fails = 0; for (uint32_t b = 0; !bad && fails < SJ_FAILS && b * SJ_BATCH < n && !(P->rounds && sj_ms() - t0 > most_ms); b++) { uint32_t miss = 0; for (uint32_t i = b * SJ_BATCH; i < n && i < (b + 1) * SJ_BATCH; i++) miss += !P->ok[i]; if (miss) bad = sj_batch(P, b, &fails); }
        P->got = 0; for (uint32_t i = 0; i < n; i++) { if (P->ok[i] && P->hold) { P->ok[i] = (uint8_t)sj_whole(P, i); if (P->ok[i]) *(volatile char *)(P->base + i * P->piece) = 1; } P->got += P->ok[i]; } /* what is only held may be swapped out; being used again and again keeps it */
        const double now = sj_ms(); P->rounds++; P->swapped = (sj_num("/proc/vmstat", "pswpout ") - sw0) * page; if (P->rounds == 1) first = P->got; if (P->got >= last + much) grown = now, last = P->got, since = P->rounds;
        if (P->got == n) break; if (bad) { P->end = "refused"; break; } if (now - t0 > most_ms) { P->end = "time"; break; }
        if (P->rounds - since >= SJ_ROUNDS && now - grown > SJ_PAUSE) { P->end = "hardly any more to join"; break; }
        if (P->swapped > 256e6 + (double)(P->got > first ? P->got - first : 0) * (double)P->piece / 16) { P->end = "too much swapped out for what was joined"; break; } if (sj_num("/proc/pressure/memory", "avg10=") > 40) { P->end = "memory pressure"; break; }
        if (sj_num("/proc/meminfo", "MemAvailable:") * 1024. < (double)keep / 2) { P->end = "too little memory"; break; } sj_wake(); const struct timespec w = { 0, 5000000 }; nanosleep(&w, NULL); }
    P->ms = sj_ms() - t0; return (uint64_t)P->got * P->piece; }
/* an area of `bytes` in whole pieces, mapped in one stretch; *fd is its dma-buf. NULL: not enough pieces left */
static uint8_t *sj_take(struct sj_pool *P, uint64_t bytes, int *fd) { const uint32_t k = P->piece && !P->hold ? (uint32_t)((bytes + P->piece - 1) / P->piece) : 0; if (!k || P->got - P->used < k) return NULL; uint32_t *id = malloc(k * sizeof *id), m = 0; if (!id) return NULL; for (uint32_t i = 0; i < P->n && m < k; i++) if (P->ok[i] == 1) id[m++] = i; const size_t len = (size_t)k * P->piece; char *r = m == k ? mmap(NULL, len + P->piece, PROT_NONE, MAP_PRIVATE | MAP_ANONYMOUS | MAP_NORESERVE, -1, 0) : MAP_FAILED; if (r == MAP_FAILED) { free(id); return NULL; }
    char *const p = (char *)(((uintptr_t)r + P->piece - 1) & ~(uintptr_t)(P->piece - 1)); if (p > r) munmap(r, (size_t)(p - r)); if (r + P->piece > p) munmap(p + len, (size_t)(r + P->piece - p)); int bad = 0; for (uint32_t i = 0; i < k && !bad;) { uint32_t j = i + 1; while (j < k && id[j] == id[j - 1] + 1) j++; bad = mmap(p + i * P->piece, (j - i) * P->piece, PROT_READ | PROT_WRITE, MAP_SHARED | MAP_FIXED, P->mfd, (off_t)(id[i] * P->piece)) == MAP_FAILED; i = j; }
    const int f = bad ? -1 : sj_buf(P, id, k); if (f < 0) { munmap(p, len); free(id); return NULL; } for (uint32_t i = 0; i < k; i++) P->ok[id[i]] = 2; P->used += k; free(id); *fd = f; return (uint8_t *)p; }
/* gives back `bytes` of what is only held, right before the system heap is asked for as much */
static void sj_give(struct sj_pool *P, uint64_t bytes) { if (!P->hold || !P->n) return; uint32_t k = (uint32_t)((bytes + P->piece - 1) / P->piece); for (uint32_t i = 0; i < P->n && k; i++) if (P->ok[i] == 1) { madvise(P->base + i * P->piece, P->piece, MADV_DONTNEED); P->ok[i] = 0; P->used++; k--; } }
static void sj_free(const struct sj_pool *P, uint8_t *p, uint64_t bytes, int fd) { munmap(p, (size_t)((bytes + P->piece - 1) / P->piece * P->piece)); close(fd); }
#endif
