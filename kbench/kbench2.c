/* kbench2 so CASE.bin passes windows rounds: one token and two tokens through the same matrix in one DSP session, taking turns.
 * Per round: one token (input 1), two tokens, one token (input 2). The two-token results must be the one-token ones bit for bit; the first is also checked against qk_ref's exact results. */
#include <math.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <stdint.h>
#include <unistd.h>
#include "rpcmem.h"
#include "remote.h"
#include "AEEStdErr.h"
#include "kb_iface.h"
#ifndef CDSP_DOMAIN_ID
#define CDSP_DOMAIN_ID 3
#endif
int main(int ac, char **av) {
    if (ac != 6) { fprintf(stderr, "usage: %s so case passes windows rounds\n", av[0]); return 2; }
    FILE *f = fopen(av[2], "rb"); uint64_t h[16]; if (!f || fread(h, 8, 16, f) != 16) return 2; const uint64_t m = h[0], R = h[1], K = h[2], W = h[3], RP = (R + 31) & ~31ull, xo = (W + 4095) & ~4095ull, oo = (xo + K * 4 + 4095) & ~4095ull, wo = (oo + RP * 4 + 4095) & ~4095ull, x2o = wo + 4096, o2o = (x2o + K * 4 + 4095) & ~4095ull, size = (o2o + RP * 4 + 4095) & ~4095ull;
    const uint32_t passes = (uint32_t)atoi(av[3]), windows = (uint32_t)atoi(av[4]), rounds = (uint32_t)atoi(av[5]); double *ref = malloc(R * 16); float *one[2] = { malloc(RP * 4), malloc(RP * 4) }; if (!ref || !one[0] || !one[1] || !passes || !windows || windows > 128 || !rounds) return 2;
    struct remote_rpc_control_unsigned_module um = { .domain = CDSP_DOMAIN_ID, .enable = 1 }; int e = remote_session_control(DSPRPC_CONTROL_UNSIGNED_MODULE, &um, sizeof um); if (e) { printf("unsigned rc=%d\n", e); return 1; }
    rpcmem_init(); uint8_t *b = rpcmem_alloc2(RPCMEM_HEAP_ID_SYSTEM, RPCMEM_DEFAULT_FLAGS, size); if (!b) return 1;
    if (fread(b + xo, 4, K, f) != K || fread(ref, 8, 2 * R, f) != 2 * R || fseek(f, (ftell(f) + 127) & ~127l, SEEK_SET) || fread(b, 1, W, f) != W) { printf("short case\n"); return 2; } fclose(f);
    const float *x = (const float *)(b + xo); float *x2 = (float *)(b + x2o); for (uint64_t i = 0; i < K; i++) x2[i] = x[(i * 7u + 5u) % K] * (0.3f + 0.01f * (float)(i % 50)) - 0.02f;
    const int fd = rpcmem_to_fd(b); char p[4096], uri[4400]; if (fd < 0 || !realpath(av[1], p)) return 1; snprintf(uri, sizeof uri, "file:///%s?kb_iface_skel_handle_invoke&_modver=1.0&_dom=cdsp", p);
    remote_handle64 s = 0; e = kb_iface_open(uri, &s); printf("open rc=%d\n", e); if (e) return 1;
    e = fastrpc_mmap(CDSP_DOMAIN_ID, fd, b, 0, size, FASTRPC_MAP_FD_DELAYED); printf("mmap rc=%d\n", e); if (e) return 1;
    int bad = 0; double worst = 0; uint64_t calls = 0;
    for (uint32_t r = 0; r < rounds && !bad; r++) for (int c = 0; c < 3 && !bad; c++) {
        static const uint32_t flag[3] = { 0, 1, 2 }; float *o1 = (float *)(b + oo), *o2 = (float *)(b + o2o); for (uint64_t i = 0; i < RP; i++) o1[i] = o2[i] = -7.5f; memset(b + wo, 0, 4096);
        uint64 u0 = 0, u1 = 0, u2 = 0; int32 st = 0; e = kb_iface_test(s, (uint32_t)m | flag[c] << 16, (uint32_t)fd, size, R, K, passes | 2ull << 16 | (uint64_t)windows << 32, &u0, &u1, &u2, &st); calls++;
        if (e || st != 6 || u2) { printf("KB2 call failed rc=%d stage=%d err=%lld\n", e, st, (long long)(int32_t)u2); bad++; break; }
        const uint64_t *q = (const uint64_t *)(b + wo); for (uint32_t i = 0; i < windows; i++) printf("KB2WIN round=%u kind=%s us=%.2f mhz=%.0f\n", r, c == 1 ? "two" : "one", (double)q[3 * i] / passes, q[3 * i + 2] ? (double)q[3 * i + 1] / (double)q[3 * i + 2] : 0.0);
        if (c == 0) { if (r && memcmp(one[0], o1, R * 4)) { printf("KB2 one-token results changed\n"); bad++; } memcpy(one[0], o1, R * 4); for (uint64_t i = 0; i < R; i++) { double d = fabs(o1[i] - ref[i]) / (ref[R + i] + 1e-300); if (!(d <= worst)) worst = d; } }
        if (c == 2) { if (r && memcmp(one[1], o2, R * 4)) { printf("KB2 one-token results changed\n"); bad++; } memcpy(one[1], o2, R * 4); }
        static float *keep[2]; if (c == 1) { for (int k = 0; k < 2; k++) { if (!keep[k]) keep[k] = malloc(R * 4); memcpy(keep[k], k ? o2 : o1, R * 4); } }
        if (c == 2) for (int k = 0; k < 2; k++) if (memcmp(keep[k], one[k], R * 4)) { printf("KB2 token %d differs from the one-token kernel\n", k); bad++; }
    }
    const int ok = !bad && worst < 5e-7 && memcmp(one[0], one[1], R * 4);
    e = kb_iface_close(s); fastrpc_munmap(CDSP_DOMAIN_ID, fd, b, size); rpcmem_free(b); rpcmem_deinit();
    printf("KB2 mode=%llu R=%llu K=%llu rounds=%u calls=%llu worst=%.2e close=%d %s\n", (unsigned long long)m, (unsigned long long)R, (unsigned long long)K, rounds, (unsigned long long)calls, worst, e, ok && !e ? "PASS" : "FAIL"); return !(ok && !e); }
