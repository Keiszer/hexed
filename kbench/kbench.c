/* kbench so CASE.bin passes staged windows : "passes" per window; one KBWIN line per window with its time per pass and clock. CASE.bin is sim-test/qk/qk_ref.c's (weights, inputs, exact results). One DSP session. */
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
    if (ac != 6) { fprintf(stderr, "usage: %s so case passes staged windows\n", av[0]); return 2; }
    FILE *f = fopen(av[2], "rb"); uint64_t h[16]; if (!f || fread(h, 8, 16, f) != 16) return 2; const uint64_t m = h[0], R = h[1], K = h[2], W = h[3], RP = (R + 31) & ~31ull, xo = (W + 4095) & ~4095ull, oo = (xo + K * 4 + 4095) & ~4095ull, wo = (oo + RP * 4 + 4095) & ~4095ull, size = wo + 4096; const uint32_t passes = (uint32_t)atoi(av[3]), staged = (uint32_t)atoi(av[4]), windows = (uint32_t)atoi(av[5]);
    double *ref = malloc(R * 16);
    struct remote_rpc_control_unsigned_module um = { .domain = CDSP_DOMAIN_ID, .enable = 1 }; int e = remote_session_control(DSPRPC_CONTROL_UNSIGNED_MODULE, &um, sizeof um); if (e) { printf("unsigned rc=%d\n", e); return 1; }
    rpcmem_init(); uint8_t *b = rpcmem_alloc2(RPCMEM_HEAP_ID_SYSTEM, RPCMEM_DEFAULT_FLAGS, size); if (!b || !ref) return 1;
    if (fread(b + xo, 4, K, f) != K || fread(ref, 8, 2 * R, f) != 2 * R || fseek(f, (ftell(f) + 127) & ~127l, SEEK_SET) || fread(b, 1, W, f) != W) { printf("short case\n"); return 2; } fclose(f);
    float *out = (float *)(b + oo); for (uint64_t i = 0; i < RP; i++) out[i] = -7.5f;
    /* p starts with a slash, and the DSP loader drops "file:///", so there must be four */
    const int fd = rpcmem_to_fd(b); char p[4096], uri[4400]; if (fd < 0 || !realpath(av[1], p)) return 1; snprintf(uri, sizeof uri, "file:///%s?kb_iface_skel_handle_invoke&_modver=1.0&_dom=cdsp", p);
    remote_handle64 s = 0; e = kb_iface_open(uri, &s); printf("open rc=%d\n", e); if (e) return 1;
/* the engine's mapping: with rpc library 1.0.10 the EXTENDED ones are accepted but the DSP cannot open the buffer */
    e = fastrpc_mmap(CDSP_DOMAIN_ID, fd, b, 0, size, FASTRPC_MAP_FD_DELAYED); printf("mmap rc=%d\n", e); if (e) return 1;
    uint64 o0 = 0, o1 = 0, o2 = 0; int32 st = 0; e = kb_iface_test(s, (uint32_t)m, (uint32_t)fd, size, R, K, passes | (uint64_t)staged << 16 | (uint64_t)windows << 32, &o0, &o1, &o2, &st);
    double w = 0; uint64_t at = 0; for (uint64_t r = 0; r < R; r++) { double d = fabs(out[r] - ref[r]) / (ref[R + r] + 1e-300); if (!(d <= w)) { w = d; at = r; } }
    const uint64_t *q = (const uint64_t *)(b + wo); if (!e && st == 6) for (uint32_t i = 0; i < windows; i++) printf("KBWIN %u us=%.2f mhz=%.0f\n", i, (double)q[3 * i] / passes, q[3 * i + 2] ? (double)q[3 * i + 1] / (double)q[3 * i + 2] : 0.0);
    const int ok = !e && st == 6 && o2 == 0 && w < 5e-7;
    printf("KB mode=%llu R=%llu K=%llu rc=%d stage=%d err=%lld windows=%u passes=%u us=%llu staged_passes=%u staged_us=%llu worst=%.2e row=%llu %s\n", (unsigned long long)m, (unsigned long long)R, (unsigned long long)K, e, st, (long long)(int32_t)o2, windows, passes, (unsigned long long)o0, staged - 1, (unsigned long long)o1, w, (unsigned long long)at, ok ? "PASS" : "FAIL");
    e = kb_iface_close(s); printf("close rc=%d\n", e); fastrpc_munmap(CDSP_DOMAIN_ID, fd, b, size); rpcmem_free(b); rpcmem_deinit(); return !(ok && !e); }
