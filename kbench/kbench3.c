/* kbench3 so passes windows rounds [2:]CASE.bin ...: several kernels in turns in ONE session (round 1: case 1, case 2, ..; round 2: the same), so that clock and heat are the same for all.
 * CASE.bin is sim-test/qk/qk_ref.c's. "2:" in front: two inputs at once (needs a build with TWO=1; the second input is the first one turned around). One KB3 line per case: median, best and mean time of a pass over
 * all windows, GB/s, and whether the results have the same bits as those of the first case of the same matrix and input. */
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
struct kase { const char *name; int two, fd, bad; uint64_t m, R, K, W, xo, oo, wo, x2, o2, size; uint8_t *b; double *ref, worst; float *us; uint32_t n; };
static int cmp(const void *a, const void *b) { const float x = *(const float *)a, y = *(const float *)b; return (x > y) - (x < y); }
int main(int ac, char **av) {
    if (ac < 6 || ac > 5 + 16) { fprintf(stderr, "usage: %s so passes windows rounds [2:]case ... (16 at most)\n", av[0]); return 2; }
    const uint32_t passes = (uint32_t)atoi(av[2]), windows = (uint32_t)atoi(av[3]), rounds = (uint32_t)atoi(av[4]), n = (uint32_t)ac - 5; if (!passes || passes > 65535 || !windows || windows > 128 || !rounds) return 2;
    static struct kase c[16]; struct remote_rpc_control_unsigned_module um = { .domain = CDSP_DOMAIN_ID, .enable = 1 }; int e = remote_session_control(DSPRPC_CONTROL_UNSIGNED_MODULE, &um, sizeof um), fails = 0; if (e) { printf("unsigned rc=%d\n", e); return 1; }
    rpcmem_init();
    for (uint32_t i = 0; i < n; i++) { struct kase *k = c + i; k->name = av[5 + i]; if (!strncmp(k->name, "2:", 2)) { k->two = 1; k->name += 2; }
        FILE *f = fopen(k->name, "rb"); uint64_t h[16]; if (!f || fread(h, 8, 16, f) != 16) { printf("no case %s\n", k->name); return 2; }
        k->m = h[0]; k->R = h[1]; k->K = h[2]; k->W = h[3]; const uint64_t RP = (k->R + 31) & ~31ull; k->xo = UP(k->W); k->oo = UP(k->xo + k->K * 4); k->wo = UP(k->oo + RP * 4); k->x2 = k->wo + 4096; k->o2 = UP(k->x2 + k->K * 4); k->size = UP(k->o2 + RP * 4);
        k->b = rpcmem_alloc2(RPCMEM_HEAP_ID_SYSTEM, RPCMEM_DEFAULT_FLAGS, k->size); k->ref = malloc(k->R * 16); k->us = malloc(sizeof(float) * windows * rounds); if (!k->b || !k->ref || !k->us) { printf("no memory\n"); return 1; }
        if (fread(k->b + k->xo, 4, k->K, f) != k->K || fread(k->ref, 8, 2 * k->R, f) != 2 * k->R || fseek(f, (ftell(f) + 127) & ~127l, SEEK_SET) || fread(k->b, 1, k->W, f) != k->W) { printf("short case\n"); return 2; } fclose(f);
        const float *x = (const float *)(k->b + k->xo); float *y = (float *)(k->b + k->x2); for (uint64_t j = 0; j < k->K; j++) y[j] = x[k->K - 1 - j]; k->fd = rpcmem_to_fd(k->b); if (k->fd < 0) return 1; }
    char p[4096], uri[4400]; if (!realpath(av[1], p)) return 1; snprintf(uri, sizeof uri, "file:///%s?kb_iface_skel_handle_invoke&_modver=1.0&_dom=cdsp", p);
    remote_handle64 s = 0; e = kb_iface_open(uri, &s); printf("open rc=%d\n", e); if (e) return 1;
    for (uint32_t i = 0; i < n; i++) { e = fastrpc_mmap(CDSP_DOMAIN_ID, c[i].fd, c[i].b, 0, c[i].size, FASTRPC_MAP_FD_DELAYED); if (e) { printf("mmap %u rc=%d\n", i, e); kb_iface_close(s); return 1; } }
    for (uint32_t r = 0; r < rounds && !fails; r++) for (uint32_t i = 0; i < n && !fails; i++) { struct kase *k = c + i; float *out = (float *)(k->b + k->oo); for (uint64_t j = 0; j < k->R; j++) out[j] = -7.5f;
        uint64 o0 = 0, o1 = 0, o2 = 0; int32 st = 0; e = kb_iface_test(s, (uint32_t)k->m | (uint32_t)k->two << 16, (uint32_t)k->fd, k->size, k->R, k->K, passes | 2ull << 16 | (uint64_t)windows << 32, &o0, &o1, &o2, &st);
        if (e || st != 6 || o2) { printf("FAIL case %u mode %llu rc=%d stage=%d err=%d\n", i, (unsigned long long)k->m, e, st, (int)(int32_t)o2); fails++; break; }
        const uint64_t *q = (const uint64_t *)(k->b + k->wo); for (uint32_t w = 0; w < windows; w++) k->us[k->n++] = (float)q[3 * w] / (float)passes;
        for (uint64_t j = 0; j < k->R; j++) { const double d = fabs(out[j] - k->ref[j]) / (k->ref[k->R + j] + 1e-300); if (!(d <= k->worst)) k->worst = d; } if (!(k->worst < 5e-7)) { k->bad = 1; fails++; } }
    for (uint32_t i = 0; i < n; i++) { struct kase *k = c + i; if (!k->n) continue; double sum = 0; for (uint32_t j = 0; j < k->n; j++) sum += k->us[j]; qsort(k->us, k->n, 4, cmp); const double med = k->us[k->n / 2]; const char *same = "first";
        for (uint32_t j = 0; j < i; j++) if (c[j].R == k->R && c[j].K == k->K && !memcmp(c[j].b + c[j].xo, k->b + k->xo, k->K * 4) && !memcmp(c[j].ref, k->ref, k->R * 16)) { same = memcmp(c[j].b + c[j].oo, k->b + k->oo, k->R * 4) ? "other bits" : "same bits"; break; }
        printf("KB3 mode=%llu%s R=%llu K=%llu bytes/256=%.1f median_us=%.1f best_us=%.1f mean_us=%.1f GB/s=%.1f windows=%u worst=%.2e results: %s %s\n", (unsigned long long)k->m, k->two ? " two inputs" : "", (unsigned long long)k->R, (unsigned long long)k->K, (double)k->W * 256 / (double)(((k->R + 31) & ~31ull) * k->K), med, k->us[0], sum / k->n, (double)k->W / med / 1000, k->n, k->worst, same, k->bad ? "FAIL" : "PASS"); }
    e = kb_iface_close(s); printf("close rc=%d\n", e); for (uint32_t i = 0; i < n; i++) { fastrpc_munmap(CDSP_DOMAIN_ID, c[i].fd, c[i].b, c[i].size); rpcmem_free(c[i].b); } rpcmem_deinit(); printf("%s\n", fails || e ? "FAIL" : "PASS"); return fails || e; }
