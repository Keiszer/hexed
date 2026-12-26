/* S-C2 factored-dispatch parity REFERENCE generator (host tool; adapted from S-C1).
 * For each parity case (deterministic inputs from sc2_parity_gen.h,
 * staged with the Slice-B writers in sc2_writers.h) this tool runs the
 * STOCK m2 body (m2_iface_test invoke on libm2-v81.so, nth=8) and dumps
 * the f32 output (+ act scale for 628) to a reference file. sc2_host.c
 * stages the identical inputs through the engine PD's first
 * gemv_kernels_run_tiled caller and compares per-element (bitwise);
 * checksum alone is never a pass.
 * Usage: sc2_parity_m2 <libm2-v81.so> <702|628> <refdir>
 * The m2 session follows the proven Slice-B pattern (unsigned module,
 * DELAYED_EXTENDED-first mmap ladder for the invoke staging arena --
 * this arena never rides a dspqueue packet). */
#define _DEFAULT_SOURCE 1
#define _POSIX_C_SOURCE 200809L
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <stdint.h>
#include <math.h>
#include <limits.h>
#include <unistd.h>
#include "remote.h"
#include "rpcmem.h"
#include "AEEStdDef.h"
#include "m2_iface.h"
#define GGML_COMMON_IMPL_C 1
#include "ggml-quants.h"
#include "sc2_layout.h"
#include "sc2_writers.h"
#include "sc2_parity_gen.h"

struct case_def { const char *name; int R, K; uint64_t seed; };
static const struct case_def CASES[] = {
    { "A512x512", 512, 512, 0x5C10000000000001ull },
    { "B2112x512", 2112, 512, 0x5C10000000000002ull },
};
/* A0-K8192 opt-in Tier-1 case (SC2_A0_K8192=1 or argv4 "k8192"):
 * generates ONLY this case from the hash-pinned STOCK m2 lib
 * (its sources are only read).
 * Seed/R/K/name MUST match sc2_host.c's K8192 staging exactly. */
static const struct case_def K8192_CASES[] = {
    { "K12096x8192", 12096, 8192, 0x5C10000000000003ull },
};

int main(int argc, char **argv) {
    setbuf(stdout, NULL);
    if (argc < 4) { fprintf(stderr, "usage: %s <libm2.so> <702|628> <refdir>\n", argv[0]); return 2; }
    const char *so = argv[1];
    uint32_t mode = (uint32_t)atoi(argv[2]);
    const char *refdir = argv[3];
    if (mode != SC2_MODE_F32 && mode != SC2_MODE_Q40) {
        fprintf(stderr, "sc2_parity_m2: bad mode %u (explicit 702|628 only)\n", mode);
        return 2;
    }
    char abs_path[PATH_MAX];
    if (realpath(so, abs_path) == NULL) {
        char cwd[PATH_MAX]; getcwd(cwd, sizeof cwd);
        snprintf(abs_path, sizeof abs_path, "%s/%s", cwd, so);
    }
    char uri[1024];
    snprintf(uri, sizeof uri, "file:///%s?m2_iface_skel_handle_invoke&_modver=1.0&_dom=cdsp", abs_path);
    struct remote_rpc_control_unsigned_module um = { .domain = CDSP_DOMAIN_ID, .enable = 1 };
    int err = remote_session_control(DSPRPC_CONTROL_UNSIGNED_MODULE, (void *)&um, sizeof(um));
    printf("parity_m2: unsigned_module rc=%d\n", err);
    if (err) return 1;
    rpcmem_init();

    const char *k8192_env = getenv("SC2_A0_K8192");
    const int use_k8192 = (k8192_env && strcmp(k8192_env, "1") == 0) ||
                          (argc > 4 && strcmp(argv[4], "k8192") == 0);
    const struct case_def *cases = use_k8192 ? K8192_CASES : CASES;
    const size_t ncases = use_k8192 ? sizeof K8192_CASES / sizeof K8192_CASES[0]
                                    : sizeof CASES / sizeof CASES[0];
    printf("parity_m2: case_set=%s ncases=%zu (stock m2 lib %s)\n",
           use_k8192 ? "K8192" : "baseline", ncases, so);
    int fails = 0;
    for (size_t ci = 0; ci < ncases; ci++) {
        const int R = cases[ci].R, K = cases[ci].K;
        const int nth = 8;
        float *Wf = malloc((size_t)R * K * 4);
        float *act = malloc((size_t)K * 4);
        float *resid = malloc((size_t)R * 4);
        uint8_t *wq = NULL;
        int8_t *qa = malloc((size_t)K);
        if (!Wf || !act || !resid || !qa) { fprintf(stderr, "parity_m2: OOM\n"); return 1; }
        sc2pg_case(cases[ci].seed, R, K, Wf, act, resid);
        float asc = 1.0f;
        if (mode == SC2_MODE_Q40) {
            float amax = 0.0f;
            for (int i = 0; i < K; i++) { float a = fabsf(act[i]); if (a > amax) amax = a; }
            asc = amax > 0.0f ? amax / 127.0f : 1.0f;
            for (int i = 0; i < K; i++) {
                int v = (int)lroundf(act[i] / asc);
                if (v > 127) v = 127; else if (v < -127) v = -127;
                qa[i] = (int8_t)v;
            }
            wq = malloc((size_t)R * (K/32) * 18);
            if (!wq) { fprintf(stderr, "parity_m2: OOM wq\n"); return 1; }
            for (int r = 0; r < R; r++)
                quantize_row_q4_0_ref(Wf + (size_t)r * K,
                                      (block_q4_0 *)(wq + (size_t)r * (K/32) * 18), K);
        }
        const uint64_t blob = sc2_blob_bytes(mode, R, K, nth);
        const uint64_t actb = sc2_act_bytes(mode, K);
        uint64_t out_off = (blob + actb + 7) & ~7ull;
        size_t arena = (size_t)(out_off + (uint64_t)R * 4 + 4096);
        void *base = rpcmem_alloc2(RPCMEM_HEAP_ID_SYSTEM, RPCMEM_DEFAULT_FLAGS, arena);
        if (!base) { fprintf(stderr, "parity_m2: rpcmem_alloc2 failed\n"); return 1; }
        int fd = rpcmem_to_fd(base);
        memset(base, 0xAB, arena);
        memset(base, 0, (size_t)blob); /* tile padding rows zero */
        uint8_t *p = (uint8_t *)base;
        if (mode == SC2_MODE_F32) {
            sc2_write_blob_702(p, Wf, R, K, nth);
            sc2_write_act_702(p + blob, act, K);
        } else {
            sc2_write_blob_628(p, wq, R, K, nth);
            sc2_write_act_628(p + blob, qa, K);
        }
        remote_handle64 handle = 0;
        err = m2_iface_open(uri, &handle);
        if (err) { fprintf(stderr, "parity_m2: open rc=%d\n", err); return 1; }
        static const struct { const char *name; int flags; } tries[] = {
            { "FASTRPC_MAP_FD_DELAYED_EXTENDED", FASTRPC_MAP_FD_DELAYED_EXTENDED },
            { "FASTRPC_MAP_FD_EXTENDED", FASTRPC_MAP_FD_EXTENDED },
            { "FASTRPC_MAP_FD_DELAYED", FASTRPC_MAP_FD_DELAYED },
            { "FASTRPC_MAP_FD", FASTRPC_MAP_FD } };
        err = -1;
        for (size_t t = 0; t < sizeof tries / sizeof tries[0] && err != 0; t++) {
            err = fastrpc_mmap(CDSP_DOMAIN_ID, fd, base, 0, arena, tries[t].flags);
            printf("parity_m2: fastrpc_mmap(%s) rc=%d\n", tries[t].name, err);
        }
        if (err) return 1;
        uint64_t arg2 = 1ull | ((uint64_t)nth << 16);
        uint64 o0 = 0, o1 = 0, o2 = 0; int32 stage = 0;
        err = m2_iface_test(handle, mode, (uint32_t)fd, (uint64)arena,
                            (uint64)R, (uint64)K, arg2, &o0, &o1, &o2, &stage);
        unsigned bad = (unsigned)(o2 & 0xFF);
        const float *y = (const float *)(p + out_off);
        int poisoned = 0;
        for (int r = 0; r < R; r++)
            if (((const uint32_t *)y)[r] == 0xABABABABul) poisoned++;
        char refpath[PATH_MAX];
        snprintf(refpath, sizeof refpath, "%s/ref-%u-%s.bin", refdir, mode, cases[ci].name);
        FILE *f = fopen(refpath, "wb");
        if (!f) { fprintf(stderr, "parity_m2: cannot write %s\n", refpath); return 1; }
        uint32_t hdr[5] = { 0x53433252u /*SC1R*/, mode, (uint32_t)R, (uint32_t)K, 0 };
        memcpy(&hdr[4], &asc, 4);
        fwrite(hdr, 4, 5, f);
        fwrite(y, 4, (size_t)R, f);
        fclose(f);
        printf("PARITYREF mode=%u case=%s R=%d K=%d rc=%d stage=%d bad=%u poisoned=%d asc=%.9g file=%s\n",
               mode, cases[ci].name, R, K, err, (int)stage, bad, poisoned, (double)asc, refpath);
        if (err != 0 || stage != 6 || bad != 0 || poisoned) fails++;
        m2_iface_close(handle);
        fastrpc_munmap(CDSP_DOMAIN_ID, fd, base, arena);
        rpcmem_free(base);
        free(Wf); free(act); free(resid); free(wq); free(qa);
    }
    rpcmem_deinit();
    printf("RESULT overall=%s\n", fails ? "FAIL" : "PASS");
    return fails ? 1 : 0;
}
