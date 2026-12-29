/* scatter.c LEAVE_GB [KB]: scatters the free memory, as after hours of use, and holds it so until it is ended: takes all available memory but LEAVE_GB, then gives it back except for one page of 4 KB in every KB (default 128), so that
 * hardly a free block is larger than half of that. It holds 1/32 of the memory. For measurements of memory that is joined (QUASAR_JOIN) on a computer that was just started. gcc -O2 -w -o scatter cli/quasar/test/scatter.c */
#define _GNU_SOURCE
#include <signal.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/mman.h>
#include <sys/prctl.h>
#include <unistd.h>
int main(int c, char **v) {
    if (c < 2) return 2; unsigned long long a = 0; char l[128]; FILE *f = fopen("/proc/meminfo", "r"); while (f && fgets(l, sizeof l, f)) if (sscanf(l, "MemAvailable: %llu", &a) == 1) break; if (f) fclose(f);
    const double leave = atof(v[1]) * 1e9, all = (double)a * 1024.; const uint64_t step = (uint64_t)(c > 2 ? atoi(v[2]) : 128) << 10; if (leave < 1e9 || all < leave + 1e9 || step < 8192) { puts("SCATTER: nothing done"); return 2; }
    const uint64_t n = (uint64_t)(all - leave) / step * step; prctl(PR_SET_PDEATHSIG, SIGKILL); char *const p = mmap(NULL, n, PROT_READ | PROT_WRITE, MAP_PRIVATE | MAP_ANONYMOUS | MAP_NORESERVE, -1, 0); if (p == MAP_FAILED) return 1; madvise(p, n, MADV_NOHUGEPAGE);
    for (uint64_t i = 0; i < n; i += 4096) p[i] = 1; for (uint64_t i = 0; i < n; i += step) madvise(p + i + 4096, step - 4096, MADV_DONTNEED);
    printf("SCATTER: %.1f GB scattered, %.2f GB of it held\n", (double)n / 1e9, (double)(n / step) * 4096 / 1e9); fflush(stdout); for (;;) pause();
}
