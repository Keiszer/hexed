/* join_test.c [PART]: sc3_area_join.h on this computer's real memory, no NPU: two processes, one after the other, get the areas of a QUASAR session, 1/PART of their size (default 4), as sc3_quasar_dev_main.c asks for them.
 * SCATTER=GB: beforehand so much memory is taken and every second 16 KB of it given back, as after hours of use. It checks that the areas made lie in huge pages throughout, that the dma-buf has the same bytes in the same order as the
 * processor's view, that process 1 still gets what every token reads (its matrices), and that all memory comes back. JOIN=0: the heap alone, for comparison. LEAST=N: at least N areas of 32 must be made
 * gcc -O2 -w -Icandidate/engine/sc2 -o t cli/quasar/test/join_test.c && SCATTER=18 ./t 4 */
#define _GNU_SOURCE
#include "sc3_area_join.h"
#include <sys/wait.h>
static int ask(uint64_t n) { struct dma_heap_allocation_data a = { .len = n, .fd_flags = O_RDWR | O_CLOEXEC }; const int h = open(H2_HEAP, O_RDONLY | O_CLOEXEC); if (h < 0) return -1; const int r = ioctl(h, DMA_HEAP_IOCTL_ALLOC, &a); close(h); return r ? -1 : (int)a.fd; }
/* what is available, and what programs hold in ordinary memory: a compiler that starts meanwhile then is no loss of ours, whose memory lies in a memfd or comes from the heap */
static uint64_t ours(void) { return h2_avail() + (uint64_t)(sj_num("/proc/meminfo", "AnonPages:") * 1024.); }
static void show(const char *w) { const struct h2_free f = h2_free(); printf("%s: %.2f GB free in blocks of 2 MB, %ld loose MB, %.1f GB available\n", w, (double)f.large * 2.097152e-3, f.loose, (double)h2_avail() / 1e9); }
static int huge(int pm, const uint8_t *p, size_t n) { struct sj_region g[2]; struct sj_scan s = { .size = sizeof s, .start = (uint64_t)(uintptr_t)p, .end = (uint64_t)(uintptr_t)(p + n), .vec = (uint64_t)(uintptr_t)g, .vec_len = 2, .mask = SJ_PRESENT | SJ_HUGE, .give = SJ_HUGE }; return ioctl(pm, SJ_SCAN, &s) == 1 && g[0].start == s.start && g[0].end == s.end; }
int main(int c, char **v) {
    const int part = c > 1 ? atoi(v[1]) : 4, join = !getenv("JOIN") || atoi(getenv("JOIN")), least = getenv("LEAST") ? atoi(getenv("LEAST")) : 0; setvbuf(stdout, NULL, _IOLBF, 0); show("before"); const uint64_t m0 = h2_avail();
    if (getenv("SCATTER")) { const uint64_t n = (uint64_t)(atof(getenv("SCATTER")) * 1e9) & ~((1ull << 21) - 1); if (n + (3ull << 30) > m0) { puts("NOT TESTED: too little memory to scatter"); return 2; }
        char *p = mmap(NULL, n, PROT_READ | PROT_WRITE, MAP_PRIVATE | MAP_ANONYMOUS | MAP_NORESERVE, -1, 0); madvise(p, n, MADV_NOHUGEPAGE); for (uint64_t i = 0; i < n; i += 4096) p[i] = 1; for (uint64_t i = 0; i < n; i += 32768) madvise(p + i, 16384, MADV_DONTNEED); /* kept until the end */ show("scattered"); }
    const uint64_t m1 = ours();
    const int mb[] = { 901, 432, 420, 432, 432, 436, 468, 444, 444, 456, 456, 444, 444, 456, 456, 448, 701 }; enum { N = 17, HOT = 16 }; /* weights without experts, 15 areas of experts; states */
    int all = 0, done[2], go[2]; int *const made = mmap(NULL, 4096, PROT_READ | PROT_WRITE, MAP_SHARED | MAP_ANONYMOUS, -1, 0); if (pipe(done) || pipe(go)) return 1; int bad = 0;
    for (int me = 0; me < 2; me++) { if (!fork()) { close(go[1]); uint8_t *ar[N] = { 0 }; uint64_t sz[N], hot = 0; int jf[N] = { 0 }, ord[N], fd[N], wrong = 0; const double t = h2_now(); for (int i = 0; i < N; i++) { ord[i] = i; sz[i] = ((uint64_t)mb[i] << 20) / part; sz[i] = i ? sz[i] / 2097152u * 2097152u : (sz[i] + 4095) & ~4095ull; if (i < HOT) hot += sz[i]; }
            if (!h2_lock()) { puts("no lock"); _exit(1); } const int n = join ? aj_areas(ar, sz, jf, ord, 1, HOT, me ? 0 : sz[0], sz[N - 1] + H2_KEEP, 12000) : 0; const double held = (double)aj_spare() / 1e9;
            for (int i = 0; i < N; i++) if (!jf[i] && (fd[i] = ask(sz[i])) < 0) { puts("no memory"); _exit(1); } aj_done(); h2_unlock(); const double t1 = h2_now(); const int pm = open("/proc/self/pagemap", O_RDONLY);
            for (int i = 0; i < HOT; i++) if (jf[i]) { const uint64_t m = aj_whole(sz[i]); for (uint64_t q = 0; q < sz[i]; q += 4096) *(uint64_t *)(ar[i] + q) = q ^ (uint64_t)(i + 32 * me + 1) << 48; if (((uintptr_t)ar[i] & 2097151u) || !huge(pm, ar[i], m)) { printf("part %d area %d: not in huge pages\n", me, i); wrong = 1; } /* after writing: before, no page is there */
                const uint8_t *const d = mmap(NULL, m, PROT_READ, MAP_SHARED, jf[i] - 1, 0); if (d == MAP_FAILED) { printf("part %d area %d: the dma-buf cannot be mapped\n", me, i); wrong = 1; continue; } uint64_t q = 0; while (q < sz[i] && *(const uint64_t *)(d + q) == (q ^ (uint64_t)(i + 32 * me + 1) << 48)) q += 4096; if (q < sz[i]) { printf("part %d area %d: other bytes in the dma-buf from %llu on\n", me, i, (unsigned long long)q); wrong = 1; } munmap((void *)d, m); }
            printf("part %d: %d of %d areas in pieces of 2 MB, the matrices %s; %.2f of %.2f GB joined in %.2f s, %d rounds (%s), %.0f MB swapped out, %.2f GB held for the next; %.2f s in all\n", me, n, HOT, jf[0] ? "among them" : "NOT", (double)aj_pool.got * (double)aj_pool.piece / 1e9, (double)hot / 1e9, aj_pool.ms / 1e3, aj_pool.rounds, aj_pool.end, aj_pool.swapped / 1e6, held, t1 - t);
            made[me] = n; if (join && !jf[0]) wrong = 1; { char x = (char)wrong; (void)!write(done[1], &x, 1); (void)!read(go[0], &x, 1); } for (int i = 0; i < N; i++) if (jf[i]) aj_free(ar[i], sz[i], jf[i]); else close(fd[i]); _exit(wrong); }
        char x = 1; if (read(done[0], &x, 1) != 1 || x) bad = 1; }
    show("with both in place"); close(go[1]); int st; while (wait(&st) > 0) bad |= !WIFEXITED(st) || WEXITSTATUS(st); usleep(500000); const uint64_t m2 = ours(); show("after"); if (m2 + (300u << 20) < m1) { printf("MEMORY LOST: %.2f GB\n", (double)(m1 - m2) / 1e9); bad = 1; } all = made[0] + made[1]; if (all < least) { printf("only %d areas, %d wanted\n", all, least); bad = 1; }
    printf("%d of %d areas\n%s\n", all, 2 * HOT, bad ? "FAIL" : "PASS"); return bad;
}
