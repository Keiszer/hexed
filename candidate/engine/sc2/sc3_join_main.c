/* sc3_join_main.c - S-C3 S0 join hardware probe driver (host).
 *
 * One process = one PD = one arm-group (s0 positives A1..A7 in fixed
 * order, or one sacrificial neg-djN invoke). Lifecycle cloned from
 * the P1 arena probe (engine/sc2/sc3_arena_probe_main.c): both-lock
 * runner owns flocking; this binary does rpcmem_init -> alloc W
 * exact (1,072,926,720 B) + S exact (plan.tsv layout total) ->
 * fill before registration (W zero header + streamed blobs.bin via
 * <=8 MiB bounce, slice-tensor FNV vs P1 plan; S poisoned 0xAB with
 * zero page zeroed) -> FASTRPC_MAP_FD_DELAYED both arenas (single
 * flag, no ladder, no EXTENDED alternative) -> DSP map_slot mode 0
 * slot0=W slot1=S -> ping -> join_gemv invokes -> per-invoke dumps
 * of staged act + out+guard -> single cleanup path (stats ->
 * unmap_all(2) -> munmap both -> iface_close -> free both ->
 * deinit). On a DSP fault signature (rc 0x8000040d/e or rc 39 after
 * a successful map) further invokes cease; cleanup is attempted
 * once each step and logged.
 *
 * The verifier is sc3_join_ref verify (separate host tool): this
 * driver only invokes and dumps. Exit: 0 PASS / INVOKE_OK (neg),
 * 1 FAIL, 2 BLOCKED (plan/args). Sizes uint64_t end to end; any
 * arena >= 2 GiB is refused before allocation.
 */
#define _DEFAULT_SOURCE 1
#define _POSIX_C_SOURCE 200809L
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <stdint.h>
#include <inttypes.h>
#include <limits.h>
#include <errno.h>
#include <unistd.h>
#include <fcntl.h>
#include <signal.h>
#include <sys/stat.h>
#include "remote.h"
#include "rpcmem.h"
#include "AEEStdDef.h"
#include "sc3join_iface.h"

#define JOIN_W_BYTES 1072926720ULL
#define JOIN_BLOBS_BYTES 1072795648ULL
#define JOIN_HDR_RESERVE 131072ULL
#define JOIN_LIMIT_2GIB 2147483648ULL
#define JOIN_RESERVE_BYTES 2147483648ULL
#define JOIN_BOUNCE_BYTES (1024UL * 1024UL)
#define JOIN_GUARD_BYTES 4096ULL

static volatile sig_atomic_t g_stop = 0;
static void on_signal(int sig) { (void)sig; g_stop = 1; }

/* ---- word-wise FNV-1a (P1 dma_sum definition) ---- */
static uint64_t fnv_of(const uint8_t *p, uint64_t len) {
    uint64_t h = 14695981039346656037ULL;
    uint64_t i = 0;
    while (i + 8 <= len) { uint64_t w; memcpy(&w, p + i, 8); h ^= w; h *= 1099511628211ULL; i += 8; }
    while (i < len) { h ^= p[i]; h *= 1099511628211ULL; i++; }
    return h;
}

/* ---- MemAvailable gate (fail closed) ---- */
static int mem_available_bytes(uint64_t *out) {
    FILE *f = fopen("/proc/meminfo", "r");
    if (!f) return -1;
    char line[256]; long long found = -1;
    while (fgets(line, sizeof(line), f)) {
        if (!strncmp(line, "MemAvailable:", 13)) {
            char *end = NULL; errno = 0;
            long long kb = strtoll(line + 13, &end, 10);
            if (errno == 0 && end != line + 13 && kb >= 0) found = kb;
            break;
        }
    }
    fclose(f);
    if (found < 0) return -1;
    *out = (uint64_t)found * 1024ULL;
    return 0;
}
static int memgate(uint64_t need_bytes, const char *phase, uint64_t arena_no) {
    uint64_t avail = 0; int rd = mem_available_bytes(&avail);
    int ok = (rd == 0 && avail >= need_bytes + JOIN_RESERVE_BYTES);
    printf("SC3JOINMEMGATE phase=%s arena=%" PRIu64 " need=%" PRIu64 " reserve=%" PRIu64
           " avail=%" PRIu64 " readable=%d ok=%d\n",
           phase, arena_no, need_bytes, (uint64_t)JOIN_RESERVE_BYTES, rd == 0 ? avail : 0, rd == 0, ok);
    fflush(stdout);
    return ok ? 0 : -1;
}
static int memgate_post(uint64_t arena_no) {
    uint64_t avail = 0; int rd = mem_available_bytes(&avail);
    int ok = (rd == 0 && avail >= JOIN_RESERVE_BYTES);
    printf("SC3JOINMEMGATE phase=post_alloc arena=%" PRIu64 " need=0 reserve=%" PRIu64
           " avail=%" PRIu64 " readable=%d ok=%d\n",
           arena_no, (uint64_t)JOIN_RESERVE_BYTES, rd == 0 ? avail : 0, rd == 0, ok);
    fflush(stdout);
    return ok ? 0 : -1;
}
static int check_size_host(uint64_t size) {
    int ok = size < JOIN_LIMIT_2GIB;
    printf("SC3JOINCHECK_SIZE size=%" PRIu64 " verdict=%s\n", size, ok ? "OK_LT_2GIB" : "REFUSED_GE_2GIB");
    fflush(stdout);
    return ok ? 0 : 2;
}

/* ---- verdict / fault state ---- */
static char g_fail_rung[96];
static int g_blocked = 0;
static int g_dsp_fault = 0;
static int g_any_mapped = 0;
static void set_fail(const char *rung) {
    if (!g_fail_rung[0]) snprintf(g_fail_rung, sizeof(g_fail_rung), "%s", rung);
}
static void note_fault(int rc) {
    uint32_t u = (uint32_t)rc;
    if (u == 0x8000040du || u == 0x8000040eu || (rc == 39 && g_any_mapped)) {
        if (!g_dsp_fault) { char buf[64]; snprintf(buf, sizeof(buf), "fault(rc=%d)", rc); set_fail(buf); }
        g_dsp_fault = 1;
    }
}

/* ---- plan.tsv ---- */
typedef struct {
    char arm[16], tensor[160], base[16];
    uint32_t mode, kernel_mode, cls, epi_kind, neg_flag, pattern_p1, asc_bits;
    int64_t blob_delta; int flip, is_neg;
    uint64_t R, K, blob_off, vtcm_need, staged_bytes, out_bytes;
} planarm_t;
typedef struct {
    uint64_t off_stats, off_act, off_stage, off_resid, off_zero, off_out, total;
    uint64_t stage_alloc;
} slayout_t;
static planarm_t g_arms[16]; static int g_narms = 0;
static slayout_t g_layout;
static uint64_t parse_u64_token(const char *s, int *ok) {
    if (!s || !*s) { *ok = 0; return 0; }
    char *end = NULL; errno = 0;
    unsigned long long v = strtoull(s, &end, 0);
    if (errno != 0 || !end || *end != '\0') { *ok = 0; return 0; }
    *ok = 1; return (uint64_t)v;
}
static int kv_u64(const char *tok, const char *key, uint64_t *v) {
    size_t kl = strlen(key);
    if (strncmp(tok, key, kl) || tok[kl] != '=') return -1;
    *v = strtoull(tok + kl + 1, NULL, 10);
    return 0;
}
static int kv_str(const char *tok, const char *key, char *out, size_t cap) {
    size_t kl = strlen(key);
    if (strncmp(tok, key, kl) || tok[kl] != '=') return -1;
    snprintf(out, cap, "%s", tok + kl + 1);
    return 0;
}
static int parse_plan(const char *path) {
    FILE *f = fopen(path, "r");
    if (!f) { printf("SC3JOINPLAN_FAIL file=%s reason=open_failed\n", path); return -1; }
    char line[2048];
    int seen_layout = 0;
    while (fgets(line, sizeof line, f)) {
        char *fields[24]; int nf = 0; char *sv = NULL;
        char *tok = strtok_r(line, "\t\r\n", &sv);
        while (tok && nf < 24) { fields[nf++] = tok; tok = strtok_r(NULL, "\t\r\n", &sv); }
        if (nf < 1) continue;
        if (!strcmp(fields[0], "#S_LAYOUT")) {
            uint64_t v;
            for (int i = 1; i < nf; i++) {
                if (!kv_u64(fields[i], "stats_off", &v)) g_layout.off_stats = v;
                else if (!kv_u64(fields[i], "act_off", &v)) g_layout.off_act = v;
                else if (!kv_u64(fields[i], "stage_off", &v)) g_layout.off_stage = v;
                else if (!kv_u64(fields[i], "stage_alloc_bytes", &v)) g_layout.stage_alloc = v;
                else if (!kv_u64(fields[i], "resid_off", &v)) g_layout.off_resid = v;
                else if (!kv_u64(fields[i], "zero_off", &v)) g_layout.off_zero = v;
                else if (!kv_u64(fields[i], "out_off", &v)) g_layout.off_out = v;
                else if (!kv_u64(fields[i], "total_bytes", &v)) g_layout.total = v;
            }
            seen_layout = 1;
        } else if (!strcmp(fields[0], "#ARM") || !strcmp(fields[0], "#NEGARM")) {
            if (g_narms >= 16) { fclose(f); printf("SC3JOINPLAN_FAIL reason=too_many_arms\n"); return -1; }
            planarm_t *pa = &g_arms[g_narms]; memset(pa, 0, sizeof *pa);
            pa->is_neg = !strcmp(fields[0], "#NEGARM");
            for (int i = 1; i < nf; i++) {
                uint64_t v; char sbuf[160];
                if (!kv_str(fields[i], "arm", pa->arm, sizeof pa->arm)) {}
                else if (!kv_str(fields[i], "tensor", pa->tensor, sizeof pa->tensor)) {}
                else if (!kv_str(fields[i], "base", pa->base, sizeof pa->base)) {}
                else if (!kv_u64(fields[i], "mode", &v)) pa->mode = pa->kernel_mode = (uint32_t)v;
                else if (!kv_u64(fields[i], "kernel_mode", &v)) pa->kernel_mode = (uint32_t)v;
                else if (!kv_u64(fields[i], "cls", &v)) pa->cls = (uint32_t)v;
                else if (!kv_u64(fields[i], "epi_kind", &v)) pa->epi_kind = (uint32_t)v;
                else if (!kv_u64(fields[i], "neg_flag", &v)) pa->neg_flag = (uint32_t)v;
                else if (!kv_u64(fields[i], "R", &v)) pa->R = v;
                else if (!kv_u64(fields[i], "K", &v)) pa->K = v;
                else if (!kv_u64(fields[i], "blob_off", &v)) pa->blob_off = v;
                else if (!kv_u64(fields[i], "vtcm_need", &v)) pa->vtcm_need = v;
                else if (!kv_u64(fields[i], "staged_bytes", &v)) pa->staged_bytes = v;
                else if (!kv_u64(fields[i], "out_bytes", &v)) pa->out_bytes = v;
                else if (sscanf(fields[i], "blob_delta=%" PRIi64, &pa->blob_delta) == 1) {}
                else if (sscanf(fields[i], "flip=%d", &pa->flip) == 1) {}
                else if (!kv_str(fields[i], "pattern", sbuf, sizeof sbuf)) pa->pattern_p1 = !strcmp(sbuf, "P1");
                else if (sscanf(fields[i], "asc_bits=%x", &pa->asc_bits) == 1) {}
            }
            g_narms++;
        }
    }
    fclose(f);
    if (!seen_layout || g_layout.total == 0 || g_layout.total >= JOIN_LIMIT_2GIB) {
        printf("SC3JOINPLAN_FAIL reason=layout\n"); return -1;
    }
    int npos = 0, nneg = 0;
    for (int i = 0; i < g_narms; i++) { if (g_arms[i].is_neg) nneg++; else npos++; }
    if (npos != 7 || nneg != 6) { printf("SC3JOINPLAN_FAIL reason=arm_counts pos=%d neg=%d\n", npos, nneg); return -1; }
    printf("SC3JOINPLAN_OK arms=%d layout_total=%" PRIu64 " stage_off=%" PRIu64 " out_off=%" PRIu64 "\n",
           g_narms, g_layout.total, g_layout.off_stage, g_layout.off_out);
    fflush(stdout);
    return 0;
}
static const planarm_t *find_arm(const char *name) {
    for (int i = 0; i < g_narms; i++) if (!strcmp(g_arms[i].arm, name)) return &g_arms[i];
    return NULL;
}

/* ---- session helpers ---- */
static const char *g_so_abs = NULL;
static remote_handle64 g_handle = 0;
static int g_rpcmem_inited = 0;
static int sess_open_default(void) {
    uint32_t eff = CDSP_DOMAIN_ID;
    struct remote_rpc_control_unsigned_module um = { .domain = eff, .enable = 1 };
    int err = remote_session_control(DSPRPC_CONTROL_UNSIGNED_MODULE, (void *)&um, sizeof(um));
    printf("SC3JOINSESSION step=unsigned_module eff=%" PRIu32 " rc=%d\n", eff, err);
    fflush(stdout);
    if (err != 0) { note_fault(err); return -1; }
    rpcmem_init(); g_rpcmem_inited = 1;
    char uri[1024];
    snprintf(uri, sizeof(uri), "file:///%s?w11_iface_skel_handle_invoke&_modver=1.0&_dom=cdsp", g_so_abs);
    err = w11_iface_open(uri, &g_handle);
    printf("SC3JOINSESSION step=open_default eff=%" PRIu32 " rc=%d handle=%p\n", eff, err, (void *)g_handle);
    fflush(stdout);
    if (err != 0) { note_fault(err); return -1; }
    return 0;
}
static int sess_ping(const char *tag) {
    uint32_t y = 0;
    int rc = w11_iface_ping(g_handle, 0x1234u, &y);
    int ok = (rc == 0 && y == (0x1234u ^ 0xE2C00000u));
    printf("SC3JOINPING tag=%s rc=%d y=0x%x ok=%d\n", tag, rc, y, ok);
    fflush(stdout);
    if (rc != 0) note_fault(rc);
    return ok ? 0 : -1;
}

struct arena {
    uint64_t size; void *base; int fd; uint32_t eff;
    int registered, dsp_mapped; uint32_t slot; uint64_t va;
};
static int cleanup_all(struct arena *arenas, int narenas, int expect_mapped) {
    int teardown_fail = 0;
    if (g_handle && !g_dsp_fault) {
        uint64 cnt = 0, tot = 0; int32 st = -1;
        int rc = w11_iface_stats(g_handle, &cnt, &tot, &st);
        printf("SC3JOINTD step=stats rc=%d stage=%d count=%" PRIu64 " total_bytes=%" PRIu64 "\n",
               rc, st, (uint64_t)cnt, (uint64_t)tot);
        fflush(stdout);
        if (rc != 0 || st != 0) { teardown_fail = 1; set_fail("teardown(stats)"); }
    } else if (g_handle && g_dsp_fault) {
        printf("SC3JOINTD step=stats rc=0 stage=0 skipped=dsp_fault\n"); fflush(stdout);
    }
    if (g_handle) {
        uint64 cnt = 0; int32 st = -1;
        int rc = w11_iface_unmap_all(g_handle, &cnt, &st);
        printf("SC3JOINTD step=unmap_all rc=%d stage=%d count=%" PRIu64 " expect_count=%d\n",
               rc, st, (uint64_t)cnt, expect_mapped);
        fflush(stdout);
        if (rc != 0 || st != 0 || cnt != (uint64)expect_mapped) { teardown_fail = 1; set_fail("teardown(unmap_all)"); }
        for (int i = 0; i < narenas; i++) arenas[i].dsp_mapped = 0;
    }
    for (int i = narenas - 1; i >= 0; i--) {
        if (!arenas[i].registered) continue;
        errno = 0;
        int rc = fastrpc_munmap(arenas[i].eff, arenas[i].fd, arenas[i].base, (size_t)arenas[i].size);
        printf("SC3JOINTD step=munmap arena=%d eff=%" PRIu32 " fd=%d size=%" PRIu64 " rc=%d errno=%d\n",
               i, arenas[i].eff, arenas[i].fd, arenas[i].size, rc, errno);
        fflush(stdout);
        if (rc == 0) arenas[i].registered = 0;
        else { teardown_fail = 1; set_fail("teardown(munmap)"); }
    }
    if (g_handle) {
        int rc = w11_iface_close(g_handle);
        printf("SC3JOINTD step=iface_close rc=%d\n", rc); fflush(stdout);
        if (rc != 0) { teardown_fail = 1; set_fail("teardown(iface_close)"); }
        g_handle = 0;
    }
    for (int i = 0; i < narenas; i++) {
        if (arenas[i].base) {
            rpcmem_free(arenas[i].base);
            printf("SC3JOINTD step=rpcmem_free arena=%d rc=0\n", i); fflush(stdout);
            arenas[i].base = NULL; arenas[i].fd = -1; arenas[i].registered = 0;
        }
    }
    if (g_rpcmem_inited) {
        rpcmem_deinit();
        printf("SC3JOINTD step=rpcmem_deinit rc=0\n"); fflush(stdout);
        g_rpcmem_inited = 0;
    }
    return teardown_fail;
}

/* ---- file helpers (dumps are O_EXCL create-only) ---- */
static int read_exact_file(const char *path, void *dst, uint64_t len) {
    int fd = open(path, O_RDONLY);
    if (fd < 0) return -1;
    uint64_t got = 0;
    while (got < len) {
        ssize_t r = pread(fd, (uint8_t *)dst + got, (size_t)(len - got), (off_t)got);
        if (r < 0) { if (errno == EINTR && !g_stop) continue; close(fd); return -1; }
        if (r == 0) { close(fd); return -1; }
        got += (uint64_t)r;
    }
    close(fd);
    return 0;
}
static int dump_excl(const char *path, const void *src, uint64_t len) {
    int fd = open(path, O_WRONLY | O_CREAT | O_EXCL, 0644);
    if (fd < 0) return -1;
    uint64_t done = 0;
    while (done < len) {
        ssize_t r = write(fd, (const uint8_t *)src + done, (size_t)(len - done));
        if (r < 0) { if (errno == EINTR && !g_stop) continue; close(fd); return -1; }
        done += (uint64_t)r;
    }
    return close(fd) == 0 ? 0 : -1;
}

/* ---- P1 plan slice FNVs (host arena readback gate) ---- */
typedef struct { char name[160]; uint64_t pack_cs; } p1slice_t;
static int check_slice_fnvs(const char *p1plan_path, const uint8_t *w_base,
                            const planarm_t *const *slices, int nslices) {
    FILE *f = fopen(p1plan_path, "r");
    if (!f) { printf("SC3JOINP1PLAN_FAIL open=%s\n", p1plan_path); return -1; }
    p1slice_t want[8]; int nwant = 0;
    for (int i = 0; i < nslices && nwant < 8; i++) {
        int dup = 0;
        for (int j = 0; j < nwant; j++) if (!strcmp(want[j].name, slices[i]->tensor)) dup = 1;
        if (!dup) { snprintf(want[nwant].name, sizeof want[nwant].name, "%s", slices[i]->tensor); want[nwant].pack_cs = 0; nwant++; }
    }
    char line[1024];
    while (fgets(line, sizeof line, f)) {
        if (line[0] < '0' || line[0] > '9') continue;
        char *fields[8]; int nf = 0; char *sv = NULL;
        char *tok = strtok_r(line, "\t\r\n", &sv);
        while (tok && nf < 8) { fields[nf++] = tok; tok = strtok_r(NULL, "\t\r\n", &sv); }
        if (nf != 8) continue;
        for (int j = 0; j < nwant; j++)
            if (!strcmp(want[j].name, fields[1])) want[j].pack_cs = strtoull(fields[7], NULL, 0);
    }
    fclose(f);
    int bad = 0;
    for (int j = 0; j < nwant; j++) {
        const planarm_t *pa = NULL;
        for (int i = 0; i < nslices; i++) if (!strcmp(slices[i]->tensor, want[j].name)) { pa = slices[i]; break; }
        /* pack length from arena_off delta is not in plan rows; use the
         * manifest-derived lengths via out blob extent: recompute from
         * mode: len = 8*ntiles*nkt*tb -- instead read from pa fields:
         * pa carries R/K/mode, tb switch below. */
        uint64_t tb = pa->mode == 628 ? 576 : (pa->mode == 731 ? 768 : 896);
        uint64_t rows_per = pa->R / 8, ntiles = (rows_per + 31) / 32, nkt = pa->K / 32;
        uint64_t len = 8 * ntiles * nkt * tb;
        uint64_t fnv = fnv_of(w_base + pa->blob_off, len);
        int match = (fnv == want[j].pack_cs);
        printf("SC3JOINHOSTFNVS tensor=%s len=%" PRIu64 " fnv=0x%016" PRIx64 " pack_cs=0x%016" PRIx64 " match=%d\n",
               want[j].name, len, fnv, want[j].pack_cs, match);
        fflush(stdout);
        if (!match) bad = 1;
    }
    return bad ? -1 : 0;
}

static int g_invokes_ok = 0;
static int g_invokes_expect = 0;
static void print_result(const char *arm, int teardown_fail) {
    const char *verdict; char rung[96];
    int neg = !strncmp(arm, "neg-", 4);
    if (g_blocked) { verdict = "BLOCKED"; snprintf(rung, sizeof rung, "%s", g_fail_rung[0] ? g_fail_rung : "preflight"); }
    else if (!g_fail_rung[0] && !teardown_fail && g_invokes_ok == g_invokes_expect && g_invokes_expect > 0) {
        verdict = neg ? "INVOKE_OK" : "PASS";
        snprintf(rung, sizeof rung, "none");
    } else {
        verdict = "FAIL";
        snprintf(rung, sizeof rung, "%s", g_fail_rung[0] ? g_fail_rung : "teardown");
    }
    printf("SC3JOINRESULT arm=%s verdict=%s rung=%s invokes_ok=%d invokes_expect=%d teardown_fail=%d dsp_fault=%d\n",
           arm, verdict, rung, g_invokes_ok, g_invokes_expect, teardown_fail, g_dsp_fault);
    fflush(stdout);
}
static int exit_code_for_verdict(const char *arm) {
    if (g_blocked) return 2;
    if (!g_fail_rung[0] && g_invokes_ok == g_invokes_expect && g_invokes_expect > 0) return 0;
    (void)arm;
    return 1;
}

/* one invoke: act/resid staged from refs, stage/out poisoned, DSP call, dumps */
static int do_invoke(struct arena *arenas, const char *refs_dir, const char *dumps_dir,
                     const planarm_t *inv, const planarm_t *base, int neg_flip) {
    uint8_t *Sbase = (uint8_t *)arenas[1].base;
    uint8_t *Wbase = (uint8_t *)arenas[0].base;
    uint64_t K = base->K, R = base->R;
    /* poison stage (full alloc extent incl DJ3 pad) + out+guard */
    memset(Sbase + g_layout.off_stage, 0xAB, (size_t)g_layout.stage_alloc);
    memset(Sbase + g_layout.off_out, 0xAB, (size_t)(R * 4 + JOIN_GUARD_BYTES));
    /* zero page (628 in-body mode-2 resid) */
    memset(Sbase + g_layout.off_zero, 0, 8192);
    /* act_f32 from refs (base arm name) */
    char path[1200];
    snprintf(path, sizeof path, "%s/%s.actf32.bin", refs_dir, base->arm);
    if (read_exact_file(path, Sbase + g_layout.off_act, K * 4) != 0) {
        printf("SC3JOINACTREAD_FAIL arm=%s file=%s\n", inv->arm, path);
        return -1;
    }
    /* resid for 731 base arms */
    if (base->mode == 731) {
        snprintf(path, sizeof path, "%s/%s.resid.bin", refs_dir, base->arm);
        if (read_exact_file(path, Sbase + g_layout.off_resid, R * 4) != 0) {
            printf("SC3JOINRESIDREAD_FAIL arm=%s file=%s\n", inv->arm, path);
            return -1;
        }
    }
    if (neg_flip) {
        uint64_t foff = inv->blob_off;
        uint8_t oldb = Wbase[foff];
        Wbase[foff] = (uint8_t)(oldb ^ 0xFFu);
        printf("SC3JOINFLIP arm=%s off=%" PRIu64 " old=0x%02x new=0x%02x\n",
               inv->arm, foff, oldb, Wbase[foff]);
        fflush(stdout);
    }
    uint64_t asc_bits = 0, prep_us = 0, ticks = 0, need = 0, granted = 0;
    int32_t tbad = -1, stage = -1;
    int rc = w11_iface_join_gemv(g_handle, inv->kernel_mode, inv->cls, inv->neg_flag,
                                 inv->epi_kind, inv->blob_off, R, K,
                                 g_layout.off_act, g_layout.off_stage, g_layout.off_out,
                                 g_layout.off_resid, g_layout.off_zero,
                                 (uint64 *)&asc_bits, (uint64 *)&prep_us, (uint64 *)&ticks,
                                 (uint64 *)&need, (uint64 *)&granted, &tbad, &stage);
    note_fault(rc);
    uint64_t staged_bytes = (K / 32) * (inv->cls == 0 ? 1152ull : 1024ull);
    int asc_match = ((uint32_t)asc_bits & 0xFFFFFFFFu) == base->asc_bits;
    int need_match = (need == base->vtcm_need);
    printf("SC3JOININVOKE arm=%s tensor=%s kernel_mode=%u cls=%u epi=%u neg=%u blob_off=%" PRIu64
           " R=%" PRIu64 " K=%" PRIu64 " rc=%d stage=%d tbad=%d asc_bits=0x%08" PRIx64
           " asc_plan_bits=0x%08x asc_match=%d prep_us=%" PRIu64 " ticks=%" PRIu64
           " need=%" PRIu64 " need_plan=%" PRIu64 " need_match=%d granted=%" PRIu64 "\n",
           inv->arm, base->tensor, inv->kernel_mode, inv->cls, inv->epi_kind, inv->neg_flag,
           inv->blob_off, R, K, rc, stage, tbad, (uint64_t)(asc_bits & 0xFFFFFFFFu),
           base->asc_bits, asc_match, prep_us, ticks, need, base->vtcm_need, need_match, granted);
    fflush(stdout);
    if (rc != 0 || stage != 0 || tbad != 0) {
        char buf[64]; snprintf(buf, sizeof buf, "invoke(%s,stage=%d,tbad=%d)", inv->arm, stage, tbad);
        set_fail(buf);
        return -1;
    }
    /* Neg arms: asc/need mismatches are logged only (DJ2's 682 need
     * legitimately differs from the 731 base need); the verify gate
     * against the correct positive ref is the negative's test. */
    if (!inv->is_neg && !asc_match) { set_fail("prep_asc_bits"); return -1; }
    if (!inv->is_neg && !need_match) { set_fail("vtcm_need_disagree"); return -1; }
    if (g_dsp_fault) { set_fail("fault"); return -1; }
    /* dumps (create-only) */
    snprintf(path, sizeof path, "%s/%s.act.bin", dumps_dir, inv->arm);
    if (dump_excl(path, Sbase + g_layout.off_stage, staged_bytes) != 0) {
        printf("SC3JOINDUMP_FAIL arm=%s file=%s\n", inv->arm, path);
        set_fail("dump"); return -1;
    }
    snprintf(path, sizeof path, "%s/%s.out.bin", dumps_dir, inv->arm);
    if (dump_excl(path, Sbase + g_layout.off_out, R * 4 + JOIN_GUARD_BYTES) != 0) {
        printf("SC3JOINDUMP_FAIL arm=%s file=%s\n", inv->arm, path);
        set_fail("dump"); return -1;
    }
    g_invokes_ok++;
    return 0;
}

static int run_arm(const char *arm, const char *blobs_path, const char *p1plan_path,
                   const char *refs_dir, const char *dumps_dir) {
    struct arena arenas[2];
    memset(arenas, 0, sizeof arenas);
    arenas[0].fd = -1; arenas[1].fd = -1;
    int mapped_count = 0;
    int is_neg = !strncmp(arm, "neg-", 4);
    /* resolve invoke list */
    const planarm_t *inv_list[7]; const planarm_t *base_list[7]; int n_inv = 0;
    if (!is_neg) {
        static const char *order[7] = { "A1", "A2", "A3", "A4", "A5", "A6", "A7" };
        for (int i = 0; i < 7; i++) {
            inv_list[i] = find_arm(order[i]); base_list[i] = inv_list[i];
            if (!inv_list[i]) { g_blocked = 1; set_fail("plan_arm_missing"); print_result(arm, 0); return 2; }
        }
        n_inv = 7;
    } else {
        /* arm form neg-dj1 -> DJ1 */
        char dj[8]; snprintf(dj, sizeof dj, "DJ%c", arm[6]);
        const planarm_t *neg = find_arm(dj);
        if (!neg) { g_blocked = 1; set_fail("plan_neg_missing"); print_result(arm, 0); return 2; }
        const planarm_t *base = find_arm(neg->base);
        if (!base) { g_blocked = 1; set_fail("plan_neg_base_missing"); print_result(arm, 0); return 2; }
        inv_list[0] = neg; base_list[0] = base; n_inv = 1;
    }
    g_invokes_expect = n_inv;
    int bfd = open(blobs_path, O_RDONLY);
    if (bfd < 0) { printf("SC3JOINBLOBS_FAIL errno=%d\n", errno); g_blocked = 1; set_fail("blobs_open"); print_result(arm, 0); return 2; }
    struct stat st;
    if (fstat(bfd, &st) != 0 || (uint64_t)st.st_size != JOIN_BLOBS_BYTES) {
        printf("SC3JOINBLOBS_FAIL size=%lld want=%" PRIu64 "\n", (long long)st.st_size, (uint64_t)JOIN_BLOBS_BYTES);
        close(bfd); g_blocked = 1; set_fail("blobs_size"); print_result(arm, 0); return 2;
    }
    arenas[0].size = JOIN_W_BYTES; arenas[0].slot = 0;
    arenas[1].size = g_layout.total; arenas[1].slot = 1;
    arenas[0].eff = arenas[1].eff = CDSP_DOMAIN_ID;
    if (check_size_host(arenas[0].size) != 0 || check_size_host(arenas[1].size) != 0) {
        g_blocked = 1; set_fail("alloc_size_refused"); close(bfd); print_result(arm, 0); return 2;
    }
    if (sess_open_default() != 0) {
        set_fail("session");
        int tf = cleanup_all(arenas, 2, 0);
        close(bfd); print_result(arm, tf); return exit_code_for_verdict(arm);
    }
    if (sess_ping("initial") != 0) set_fail("session");
    /* alloc both */
    const uint64_t sizes[2] = { JOIN_W_BYTES, g_layout.total };
    for (int a = 0; a < 2 && !g_fail_rung[0] && !g_stop; a++) {
        uint64_t remaining = sizes[a] + (a == 0 ? sizes[1] : 0);
        if (memgate(remaining, "pre_alloc", (uint64_t)a) != 0) {
            if (a == 0) { g_blocked = 1; set_fail("memgate"); } else set_fail("alloc");
            break;
        }
        errno = 0;
        arenas[a].base = rpcmem_alloc2(RPCMEM_HEAP_ID_SYSTEM, RPCMEM_DEFAULT_FLAGS, (size_t)sizes[a]);
        printf("SC3JOINALLOC arena=%d size=%" PRIu64 " base=%p errno=%d\n", a, sizes[a], arenas[a].base, errno);
        fflush(stdout);
        if (!arenas[a].base) { set_fail("alloc"); break; }
        if (memgate_post((uint64_t)a) != 0) { set_fail("alloc"); break; }
        arenas[a].fd = rpcmem_to_fd(arenas[a].base);
        printf("SC3JOINALLOC arena=%d fd=%d errno=%d\n", a, arenas[a].fd, errno);
        fflush(stdout);
        if (arenas[a].fd < 0) { set_fail("alloc"); break; }
    }
    if (g_stop && !g_fail_rung[0]) set_fail("signal");
    uint8_t *bounce = malloc((size_t)JOIN_BOUNCE_BYTES);
    if (!bounce && !g_fail_rung[0]) set_fail("fill");
    uint8_t *Wbase = (uint8_t *)arenas[0].base;
    uint8_t *Sbase = (uint8_t *)arenas[1].base;
    if (!g_fail_rung[0]) {
        memset(Wbase, 0, (size_t)JOIN_HDR_RESERVE);
        uint64_t done = 0;
        while (done < JOIN_BLOBS_BYTES && !g_stop) {
            uint64_t chunk = JOIN_BLOBS_BYTES - done;
            if (chunk > JOIN_BOUNCE_BYTES) chunk = JOIN_BOUNCE_BYTES;
            uint64_t got = 0;
            while (got < chunk) {
                ssize_t r = pread(bfd, bounce + got, (size_t)(chunk - got), (off_t)(done + got));
                if (r < 0) { if (errno == EINTR && !g_stop) continue; break; }
                if (r == 0) break;
                got += (uint64_t)r;
            }
            if (got != chunk) { set_fail("fill"); break; }
            memcpy(Wbase + JOIN_HDR_RESERVE + done, bounce, (size_t)chunk);
            done += chunk;
        }
        if (!g_fail_rung[0] && done != JOIN_BLOBS_BYTES) set_fail("fill");
    }
    /* S poison + zero page before registration */
    if (!g_fail_rung[0]) {
        memset(Sbase, 0xAB, (size_t)arenas[1].size);
        memset(Sbase + g_layout.off_zero, 0, 8192);
    }
    /* slice FNV host gate (pre-hostmap) */
    if (!g_fail_rung[0]) {
        const planarm_t *slices[7]; int ns = 0;
        for (int i = 0; i < n_inv; i++) {
            int dup = 0;
            for (int j = 0; j < ns; j++) if (!strcmp(slices[j]->tensor, base_list[i]->tensor)) dup = 1;
            if (!dup) slices[ns++] = base_list[i];
        }
        if (check_slice_fnvs(p1plan_path, Wbase, slices, ns) != 0) set_fail("fill_slice_fnv");
    }
    /* host registration: DELAYED both, single flag */
    if (!g_fail_rung[0]) {
        for (int a = 0; a < 2; a++) {
            errno = 0;
            int rc = fastrpc_mmap(arenas[a].eff, arenas[a].fd, arenas[a].base, 0,
                                  (size_t)arenas[a].size, FASTRPC_MAP_FD_DELAYED);
            printf("SC3JOINHOSTMAP arena=%d eff=%" PRIu32 " fd=%d size=%" PRIu64
                   " flags=DELAYED(%d) rc=%d errno=%d\n",
                   a, arenas[a].eff, arenas[a].fd, arenas[a].size,
                   (int32_t)FASTRPC_MAP_FD_DELAYED, rc, errno);
            fflush(stdout);
            if (rc == 0) arenas[a].registered = 1;
            else { set_fail("hostmap"); break; }
        }
    }
    /* DSP map mode 0 both slots */
    if (!g_fail_rung[0]) {
        for (int a = 0; a < 2; a++) {
            uint64 va = 0; int32 api = -1, stage = -1;
            int rc = w11_iface_map_slot(g_handle, arenas[a].slot, (uint32_t)arenas[a].fd,
                                        arenas[a].size, 0, 0, &va, &api, &stage);
            printf("SC3JOINDSPMAP arena=%d slot=%" PRIu32 " fd=%d size=%" PRIu64
                   " mode=0 rc=%d api_rc=%d stage=%d va=0x%" PRIx64 "\n",
                   a, arenas[a].slot, arenas[a].fd, arenas[a].size, rc, api, stage, (uint64_t)va);
            fflush(stdout);
            note_fault(rc);
            if (rc == 0 && stage == 0 && api == 0 && va != 0) {
                arenas[a].dsp_mapped = 1; arenas[a].va = va; mapped_count++; g_any_mapped = 1;
            } else { set_fail("dspmap"); break; }
            if (va >= 0x100000000ULL) { set_fail("vaclass"); break; }
        }
    }
    if (!g_fail_rung[0]) {
        for (int a = 0; a < 2; a++) {
            uint64 va2 = 0, len2 = 0; int32 fl = -1, arc = -1, st2 = -1;
            int rc = w11_iface_fd_info(g_handle, arenas[a].slot, &va2, &len2, &fl, &arc, &st2);
            printf("SC3JOINFDINFO arena=%d slot=%" PRIu32 " rc=%d stage=%d api_rc=%d va=0x%" PRIx64
                   " len=%" PRIu64 " flags=%d\n", a, arenas[a].slot, rc, st2, arc, (uint64_t)va2, (uint64_t)len2, fl);
            fflush(stdout);
            note_fault(rc);
            if (rc != 0 || st2 != 0 || arc != 0 || va2 != arenas[a].va || len2 != arenas[a].size) { set_fail("fdinfo"); break; }
            if (va2 >= 0x100000000ULL) { set_fail("vaclass"); break; }
        }
    }
    if (!g_fail_rung[0]) {
        int disjoint_ok = 1;
        uint64_t e0 = arenas[0].va + arenas[0].size, e1 = arenas[1].va + arenas[1].size;
        if (!(e0 <= arenas[1].va || e1 <= arenas[0].va)) disjoint_ok = 0;
        printf("SC3JOINVA va0=0x%" PRIx64 " va1=0x%" PRIx64 " disjoint=%d\n",
               arenas[0].va, arenas[1].va, disjoint_ok);
        fflush(stdout);
        if (!disjoint_ok) set_fail("vaclass");
    }
    if (!g_fail_rung[0] && sess_ping("before_invoke") != 0) set_fail("session");
    /* DJ6 flip happens inside do_invoke (neg only), after DSP map. */
    for (int i = 0; i < n_inv && !g_fail_rung[0] && !g_stop && !g_dsp_fault; i++) {
        const planarm_t *inv = inv_list[i];
        const planarm_t *base = base_list[i];
        /* neg blob_off: NEGARM rows carry no blob_off (delta only) */
        planarm_t inv_eff = *inv;
        if (inv->is_neg) inv_eff.blob_off = base->blob_off + (uint64_t)inv->blob_delta;
        if (do_invoke(arenas, refs_dir, dumps_dir, &inv_eff, base, inv->flip) != 0) break;
        if (g_stop) { set_fail("signal"); break; }
    }
    free(bounce);
    close(bfd);
    int tf = cleanup_all(arenas, 2, mapped_count);
    print_result(arm, tf);
    return exit_code_for_verdict(arm);
}

static void usage(const char *a0) {
    fprintf(stderr,
      "usage: %s <abs-dsp-so> --arm s0|neg-dj1..neg-dj6 --plan P --refs DIR --dumps DIR --blobs B --p1plan P\n", a0);
}
int main(int argc, char **argv) {
    signal(SIGINT, on_signal);
    signal(SIGTERM, on_signal);
    if (argc < 2 || argv[1][0] != '/') { usage(argv[0]); return 2; }
    g_so_abs = argv[1];
    const char *arm = NULL, *plan = NULL, *refs = NULL, *dumps = NULL, *blobs = NULL, *p1plan = NULL;
    for (int i = 2; i < argc; i++) {
        if (!strcmp(argv[i], "--arm") && i + 1 < argc) arm = argv[++i];
        else if (!strcmp(argv[i], "--plan") && i + 1 < argc) plan = argv[++i];
        else if (!strcmp(argv[i], "--refs") && i + 1 < argc) refs = argv[++i];
        else if (!strcmp(argv[i], "--dumps") && i + 1 < argc) dumps = argv[++i];
        else if (!strcmp(argv[i], "--blobs") && i + 1 < argc) blobs = argv[++i];
        else if (!strcmp(argv[i], "--p1plan") && i + 1 < argc) p1plan = argv[++i];
        else { usage(argv[0]); return 2; }
    }
    if (!arm || !plan || !refs || !dumps || !blobs || !p1plan) { usage(argv[0]); return 2; }
    int arm_ok = !strcmp(arm, "s0");
    if (!arm_ok) {
        for (int d = 1; d <= 6; d++) {
            char want[16]; snprintf(want, sizeof want, "neg-dj%d", d);
            if (!strcmp(arm, want)) arm_ok = 1;
        }
    }
    if (!arm_ok) { usage(argv[0]); return 2; }
    if (parse_plan(plan) != 0) return 2;
    return run_arm(arm, blobs, p1plan, refs, dumps);
}
