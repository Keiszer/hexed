/* kbench4 so passes windows rounds [2:]CASE.bin ...: like kbench3, for any number of kernels, and all of them read the SAME memory. Some places of the physical memory are read a quarter slower than others
 * (sc3_heap_2mb.h), so with a buffer for each case two kernels could differ by their places alone. PLACES buffers are timed first with the first case and the fastest one is used; every case is copied into it
 * before its turn. "2:" in front: two inputs at once (build with TWO=1). One KB4 line a case: median, best and mean time of a pass, GB/s and the share of LIMIT GB/s, the most the memory gave to DMA alone. */
#include <math.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <stdint.h>
#include "rpcmem.h"
#include "remote.h"
#include "AEEStdErr.h"
#include "kb_iface.h"
#ifndef CDSP_DOMAIN_ID
#define CDSP_DOMAIN_ID 3
#endif
#define UP(x) (((x) + 4095) & ~4095ull)
enum { CASES = 96, PLACES = 6 }; static const double LIMIT = 127.;
struct kase { const char *name; int two, skip; uint64_t m, R, K, W; uint8_t *w; float *x; double *ref, worst; float *us; uint32_t n; };
static int cmp(const void *a, const void *b) { const float x = *(const float *)a, y = *(const float *)b; return (x > y) - (x < y); }
static struct kase c[CASES]; static uint32_t passes, windows; static uint64_t size; static remote_handle64 s;
static int turn(struct kase *k, uint8_t *b, int fd, float *us) { /* 0, 1 the kernel refuses, 2 failed */
    const uint64_t RP = (k->R + 31) & ~31ull, xo = UP(k->W), oo = UP(xo + k->K * 4), wo = UP(oo + RP * 4), x2 = wo + 4096, o2 = UP(x2 + k->K * 4), need = UP(o2 + RP * 4); if (need > size) return 2;
    memcpy(b, k->w, k->W); memcpy(b + xo, k->x, k->K * 4); float *y = (float *)(b + x2), *out = (float *)(b + oo); for (uint64_t j = 0; j < k->K; j++) y[j] = k->x[k->K - 1 - j]; for (uint64_t j = 0; j < k->R; j++) out[j] = -7.5f; __sync_synchronize();
    uint64 o0 = 0, o1 = 0, e2 = 0; int32 st = 0; const int e = kb_iface_test(s, (uint32_t)k->m | (uint32_t)k->two << 16, (uint32_t)fd, need, k->R, k->K, passes | 2ull << 16 | (uint64_t)windows << 32, &o0, &o1, &e2, &st);
    if (!e && st == 8) return 1;
    if (e || st != 6 || e2) { printf("FAIL mode %llu rc=%d stage=%d err=%d\n", (unsigned long long)k->m, e, st, (int)(int32_t)e2); return 2; }
    const uint64_t *q = (const uint64_t *)(b + wo); for (uint32_t w = 0; w < windows; w++) us[w] = (float)q[3 * w] / (float)passes;
    for (uint64_t j = 0; j < k->R; j++) { const double d = fabs(out[j] - k->ref[j]) / (k->ref[k->R + j] + 1e-300); if (!(d <= k->worst)) k->worst = d; } return 0; }
int main(int ac, char **av) {
    const uint32_t n = ac > 5 ? (uint32_t)ac - 5 : 0; if (!n || n > CASES) { fprintf(stderr, "usage: %s so passes windows rounds [2:]case ... (%d at most)\n", av[0], CASES); return 2; }
    passes = (uint32_t)atoi(av[2]); windows = (uint32_t)atoi(av[3]); const uint32_t rounds = (uint32_t)atoi(av[4]); if (!passes || passes > 65535 || !windows || windows > 128 || !rounds) return 2;
    for (uint32_t i = 0; i < n; i++) { struct kase *k = c + i; k->name = av[5 + i]; if (!strncmp(k->name, "2:", 2)) { k->two = 1; k->name += 2; } k->us = malloc(sizeof(float) * windows * rounds);
        for (uint32_t j = 0; j < i && !k->w; j++) if (!strcmp(c[j].name, k->name)) { k->m = c[j].m; k->R = c[j].R; k->K = c[j].K; k->W = c[j].W; k->w = c[j].w; k->x = c[j].x; k->ref = c[j].ref; }
        if (!k->w) { FILE *f = fopen(k->name, "rb"); uint64_t h[16]; if (!f || fread(h, 8, 16, f) != 16) { printf("no case %s\n", k->name); return 2; } k->m = h[0]; k->R = h[1]; k->K = h[2]; k->W = h[3]; k->w = malloc(k->W); k->x = malloc(k->K * 4); k->ref = malloc(k->R * 16);
            if (!k->w || !k->x || !k->ref || fread(k->x, 4, k->K, f) != k->K || fread(k->ref, 8, 2 * k->R, f) != 2 * k->R || fseek(f, (ftell(f) + 127) & ~127l, SEEK_SET) || fread(k->w, 1, k->W, f) != k->W) { printf("short case\n"); return 2; } fclose(f); }
        const uint64_t q = k->W + 4 * (2 * k->K + 2 * k->R) + 8 * 4096; if (q > size) size = UP(q); }
    struct remote_rpc_control_unsigned_module um = { .domain = CDSP_DOMAIN_ID, .enable = 1 }; int e = remote_session_control(DSPRPC_CONTROL_UNSIGNED_MODULE, &um, sizeof um), fails = 0, wrong = 0; if (e) { printf("unsigned rc=%d\n", e); return 1; } rpcmem_init();
    char p[4096], uri[4400]; if (!realpath(av[1], p)) return 1; snprintf(uri, sizeof uri, "file:///%s?kb_iface_skel_handle_invoke&_modver=1.0&_dom=cdsp", p); e = kb_iface_open(uri, &s); printf("open rc=%d\n", e); if (e) return 1;
    uint8_t *b[PLACES] = { 0 }; int fd[PLACES], best = -1; float t[128], least = 0;
    for (int i = 0; i < PLACES && !fails; i++) { b[i] = rpcmem_alloc2(RPCMEM_HEAP_ID_SYSTEM, RPCMEM_DEFAULT_FLAGS, size); fd[i] = b[i] ? rpcmem_to_fd(b[i]) : -1; if (fd[i] < 0 || fastrpc_mmap(CDSP_DOMAIN_ID, fd[i], b[i], 0, size, FASTRPC_MAP_FD_DELAYED)) { printf("no memory at place %d\n", i); fails++; break; }
        if (turn(c, b[i], fd[i], t)) { fails++; break; } qsort(t, windows, 4, cmp); printf("PLACE %d: %.1f GB/s with mode %llu\n", i, (double)c[0].W / t[windows / 2] / 1000, (unsigned long long)c[0].m); if (best < 0 || t[windows / 2] < least) { best = i; least = t[windows / 2]; } }
    for (uint32_t r = 0; r < rounds && !fails; r++) for (uint32_t i = 0; i < n && !fails; i++) { struct kase *k = c + i; if (k->skip) continue; const int g = turn(k, b[best], fd[best], k->us + k->n); if (g == 1) { k->skip = 1; printf("mode %llu%s: refused\n", (unsigned long long)k->m, k->two ? " two inputs" : ""); } else if (g) { printf("FAIL %s\n", k->name); fails++; } else k->n += windows; }
    for (uint32_t i = 0; i < n; i++) { struct kase *k = c + i; if (!k->n) continue; double sum = 0; for (uint32_t j = 0; j < k->n; j++) sum += k->us[j]; qsort(k->us, k->n, 4, cmp); const double med = k->us[k->n / 2], gb = (double)k->W / med / 1000;
        printf("KB4 mode=%llu inputs=%d R=%llu K=%llu bytes/256=%.1f median_us=%.1f best_us=%.1f mean_us=%.1f GB/s=%.1f limit=%.0f%% windows=%u worst=%.2e %s\n", (unsigned long long)k->m, k->two + 1, (unsigned long long)k->R, (unsigned long long)k->K, (double)k->W * 256 / (double)(((k->R + 31) & ~31ull) * k->K), med, k->us[0], sum / k->n, gb, 100 * gb / LIMIT, k->n, k->worst, k->worst < 5e-7 ? "right" : "WRONG"); if (!(k->worst < 5e-7)) wrong++; }
    for (int i = 0; i < PLACES; i++) if (b[i]) { fastrpc_munmap(CDSP_DOMAIN_ID, fd[i], b[i], size); rpcmem_free(b[i]); } e = kb_iface_close(s); printf("close rc=%d\n", e); rpcmem_deinit(); printf("%s, %d with wrong results\n", fails || e || wrong ? "FAIL" : "PASS", wrong); return fails || e || wrong; }
