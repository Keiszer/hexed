/* sc3_actb_main.c - S-C3 ACTB M1 hardware prep probe driver (host).
 *
 * One process = one PD = the prep arm (22 prep invokes in plan
 * order). Lifecycle cloned from the S0 join driver
 * (engine/sc2/sc3_join_main.c), trimmed to prep-only: single S
 * arena (slot 1) -> poison 0xAB -> FASTRPC_MAP_FD_DELAYED ->
 * DSP map_slot mode 0 slot 1 -> ping -> actb_prep invokes ->
 * per-invoke staged dump (O_EXCL) + stage-guard tail check ->
 * single cleanup path (stats -> unmap_all(1) -> munmap -> close ->
 * free -> deinit). The verifier is sc3_actb_ref verify (separate
 * host tool): this driver only invokes and dumps. There is no W
 * arena, no GEMV, and no VTCM use in M1. Exit: 0 PASS, 1 FAIL,
 * 2 BLOCKED (plan/args). Sizes uint64_t end to end; any arena
 * >= 2 GiB is refused before allocation.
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
#include <sys/ioctl.h>
#include <linux/dma-buf.h>
#include "remote.h"
#include "rpcmem.h"
#include "AEEStdDef.h"
#include "sc3actb_iface.h"

#define ACTB_LIMIT_2GIB 2147483648ULL
#define ACTB_RESERVE_BYTES 2147483648ULL

static volatile sig_atomic_t g_stop = 0;
static void on_signal(int sig) { (void)sig; g_stop = 1; }

/* ---- MemAvailable gate (fail closed) ---- */
static int mem_available_bytes(uint64_t *out) {
    FILE *f = fopen("/proc/meminfo", "r");
    if (!f) return -1;
    char line[256]; long long found = -1;
    while (fgets(line, sizeof line, f)) {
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
static int memgate(uint64_t need_bytes, const char *phase) {
    uint64_t avail = 0; int rd = mem_available_bytes(&avail);
    int ok = (rd == 0 && avail >= need_bytes + ACTB_RESERVE_BYTES);
    printf("SC3ACTBMEMGATE phase=%s arena=1 need=%" PRIu64 " reserve=%" PRIu64
           " avail=%" PRIu64 " readable=%d ok=%d\n",
           phase, need_bytes, (uint64_t)ACTB_RESERVE_BYTES, rd == 0 ? avail : 0, rd == 0, ok);
    fflush(stdout);
    return ok ? 0 : -1;
}
static int memgate_post(void) {
    uint64_t avail = 0; int rd = mem_available_bytes(&avail);
    int ok = (rd == 0 && avail >= ACTB_RESERVE_BYTES);
    printf("SC3ACTBMEMGATE phase=post_alloc arena=1 need=0 reserve=%" PRIu64
           " avail=%" PRIu64 " readable=%d ok=%d\n",
           (uint64_t)ACTB_RESERVE_BYTES, rd == 0 ? avail : 0, rd == 0, ok);
    fflush(stdout);
    return ok ? 0 : -1;
}
static int check_size_host(uint64_t size) {
    int ok = size < ACTB_LIMIT_2GIB;
    printf("SC3ACTBCHECK_SIZE size=%" PRIu64 " verdict=%s\n", size, ok ? "OK_LT_2GIB" : "REFUSED_GE_2GIB");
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
typedef struct { char arm[16], act_file[64]; uint32_t cls, kmode; uint64_t K, staged_bytes; } planarm_t;
typedef struct {
    uint64_t off_stats, off_act, off_stage, off_resid, off_zero, off_out, total, stage_alloc;
} slayout_t;
static planarm_t g_arms[32]; static int g_narms = 0;
static int g_expect_arms = 22;        /* 22 strict prep, 6 witness */
static slayout_t g_layout;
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
static uint64_t align128u(uint64_t x) { return (x + 127ull) & ~127ull; }
static int parse_plan(const char *path) {
    FILE *f = fopen(path, "r");
    if (!f) { printf("SC3ACTBPLAN_FAIL file=%s reason=open_failed\n", path); return -1; }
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
        } else if (!strcmp(fields[0], "#ARM")) {
            if (g_narms >= 32) { fclose(f); printf("SC3ACTBPLAN_FAIL reason=too_many_arms\n"); return -1; }
            planarm_t *pa = &g_arms[g_narms]; memset(pa, 0, sizeof *pa);
            for (int i = 1; i < nf; i++) {
                uint64_t v;
                if (!kv_str(fields[i], "arm", pa->arm, sizeof pa->arm)) {}
                else if (!kv_str(fields[i], "act_file", pa->act_file, sizeof pa->act_file)) {}
                else if (!kv_u64(fields[i], "cls", &v)) pa->cls = (uint32_t)v;
                else if (!kv_u64(fields[i], "kernel_mode", &v)) pa->kmode = (uint32_t)v;
                else if (!kv_u64(fields[i], "K", &v)) pa->K = v;
                else if (!kv_u64(fields[i], "staged_bytes", &v)) pa->staged_bytes = v;
            }
            g_narms++;
        }
    }
    fclose(f);
    if (!seen_layout || g_layout.total == 0 || g_layout.total >= ACTB_LIMIT_2GIB) {
        printf("SC3ACTBPLAN_FAIL reason=layout\n"); return -1;
    }
    if (g_layout.stage_alloc != 245952ull || g_layout.off_resid < g_layout.off_stage + 245952ull) {
        printf("SC3ACTBPLAN_FAIL reason=stage_region stage_alloc=%" PRIu64 " resid_gap=%" PRIu64 "\n",
               g_layout.stage_alloc, g_layout.off_resid - g_layout.off_stage);
        return -1;
    }
    if (g_narms != g_expect_arms) { printf("SC3ACTBPLAN_FAIL reason=arm_counts n=%d expect=%d\n", g_narms, g_expect_arms); return -1; }
    for (int i = 0; i < g_narms; i++) {
        if (align128u(g_arms[i].staged_bytes) + 8ull > g_layout.stage_alloc) {
            printf("SC3ACTBPLAN_FAIL reason=arm_extent arm=%s\n", g_arms[i].arm);
            return -1;
        }
    }
    printf("SC3ACTBPLAN_OK arms=%d layout_total=%" PRIu64 " stage_off=%" PRIu64 " stage_alloc=%" PRIu64 "\n",
           g_narms, g_layout.total, g_layout.off_stage, g_layout.stage_alloc);
    fflush(stdout);
    return 0;
}

/* ---- session helpers ---- */
static const char *g_so_abs = NULL;
static remote_handle64 g_handle = 0;
static int g_rpcmem_inited = 0;
static int sess_open_default(void) {
    uint32_t eff = CDSP_DOMAIN_ID;
    struct remote_rpc_control_unsigned_module um = { .domain = eff, .enable = 1 };
    int err = remote_session_control(DSPRPC_CONTROL_UNSIGNED_MODULE, (void *)&um, sizeof(um));
    printf("SC3ACTBSESSION step=unsigned_module eff=%" PRIu32 " rc=%d\n", eff, err);
    fflush(stdout);
    if (err != 0) { note_fault(err); return -1; }
    rpcmem_init(); g_rpcmem_inited = 1;
    char uri[1024];
    snprintf(uri, sizeof(uri), "file:///%s?w11_iface_skel_handle_invoke&_modver=1.0&_dom=cdsp", g_so_abs);
    err = w11_iface_open(uri, &g_handle);
    printf("SC3ACTBSESSION step=open_default eff=%" PRIu32 " rc=%d handle=%p\n", eff, err, (void *)g_handle);
    fflush(stdout);
    if (err != 0) { note_fault(err); return -1; }
    return 0;
}
static int sess_ping(const char *tag) {
    uint32_t y = 0;
    int rc = w11_iface_ping(g_handle, 0x1234u, &y);
    int ok = (rc == 0 && y == (0x1234u ^ 0xE2C00000u));
    printf("SC3ACTBPING tag=%s rc=%d y=0x%x ok=%d\n", tag, rc, y, ok);
    fflush(stdout);
    if (rc != 0) note_fault(rc);
    return ok ? 0 : -1;
}

struct arena {
    uint64_t size; void *base; int fd; uint32_t eff;
    int registered, dsp_mapped; uint32_t slot; uint64_t va;
};
static int cleanup_all(struct arena *a, int expect_mapped) {
    int teardown_fail = 0;
    if (g_handle && !g_dsp_fault) {
        uint64 cnt = 0, tot = 0; int32 st = -1;
        int rc = w11_iface_stats(g_handle, &cnt, &tot, &st);
        printf("SC3ACTBTD step=stats rc=%d stage=%d count=%" PRIu64 " total_bytes=%" PRIu64 "\n",
               rc, st, (uint64_t)cnt, (uint64_t)tot);
        fflush(stdout);
        if (rc != 0 || st != 0) { teardown_fail = 1; set_fail("teardown(stats)"); }
    } else if (g_handle && g_dsp_fault) {
        printf("SC3ACTBTD step=stats rc=0 stage=0 skipped=dsp_fault\n"); fflush(stdout);
    }
    if (g_handle) {
        uint64 cnt = 0; int32 st = -1;
        int rc = w11_iface_unmap_all(g_handle, &cnt, &st);
        printf("SC3ACTBTD step=unmap_all rc=%d stage=%d count=%" PRIu64 " expect_count=%d\n",
               rc, st, (uint64_t)cnt, expect_mapped);
        fflush(stdout);
        if (rc != 0 || st != 0 || cnt != (uint64)expect_mapped) { teardown_fail = 1; set_fail("teardown(unmap_all)"); }
        a->dsp_mapped = 0;
    }
    if (a->registered) {
        errno = 0;
        int rc = fastrpc_munmap(a->eff, a->fd, a->base, (size_t)a->size);
        printf("SC3ACTBTD step=munmap arena=1 eff=%" PRIu32 " fd=%d size=%" PRIu64 " rc=%d errno=%d\n",
               a->eff, a->fd, a->size, rc, errno);
        fflush(stdout);
        if (rc == 0) a->registered = 0;
        else { teardown_fail = 1; set_fail("teardown(munmap)"); }
    }
    if (g_handle) {
        int rc = w11_iface_close(g_handle);
        printf("SC3ACTBTD step=iface_close rc=%d\n", rc); fflush(stdout);
        if (rc != 0) { teardown_fail = 1; set_fail("teardown(iface_close)"); }
        g_handle = 0;
    }
    if (a->base) {
        rpcmem_free(a->base);
        printf("SC3ACTBTD step=rpcmem_free arena=1 rc=0\n"); fflush(stdout);
        a->base = NULL; a->fd = -1; a->registered = 0;
    }
    if (g_rpcmem_inited) {
        rpcmem_deinit();
        printf("SC3ACTBTD step=rpcmem_deinit rc=0\n"); fflush(stdout);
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
    /* exact-size assertion: one extra byte must not exist */
    uint8_t extra;
    ssize_t r = pread(fd, &extra, 1, (off_t)len);
    close(fd);
    return r == 0 ? 0 : -1;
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

static int g_invokes_ok = 0;
static int g_invokes_expect = 0;

/* ---- M1F1 treatment (runner-pinned env; defaults are the untreated
 * cell, and the runner recompute fails any drift from its pin) ---- */
static int g_ap_publish = 0;          /* ACTB_AP_PUBLISH 0|1 (B invokes) */
static uint32_t g_dsp_cache_mode = 0; /* ACTB_DSP_CACHE_MODE 0|1 (B invokes) */
static const char *g_ap_mech = "dmabuf"; /* ACTB_AP_MECH: dmabuf only */
#define ACTB_TINY_AMAX_MAIN 1e-30f

/* Whole-fd DMA_BUF_IOCTL_SYNC bracket step. There is no ranged
 * variant of this ioctl; claims are whole-fd publish / whole-fd
 * acquire only. Returns 0 on rc==0, -1 otherwise (errno printed). */
static int dma_sync(int fd, const char *prefix, const char *flagname, uint64_t flags) {
    struct dma_buf_sync s;
    memset(&s, 0, sizeof s);
    s.flags = flags;
    errno = 0;
    int rc = ioctl(fd, DMA_BUF_IOCTL_SYNC, &s);
    int e = errno;
    printf("%s flag=%s rc=%d errno=%d\n", prefix, flagname, rc, e);
    fflush(stdout);
    return rc == 0 ? 0 : -1;
}
/* Host-side tiny-block refusal scan over the staged act bytes,
 * before any invoke: a per-32 block with nonzero amax < 1e-30 is
 * refused (see ref tool same rule). Returns offending kt+1 or 0. */
static uint64_t act_tiny_block(const uint8_t *actbytes, uint64_t K) {
    for (uint64_t base = 0; base < K; base += 32) {
        uint32_t ab = 0;
        uint64_t n = (K - base < 32) ? (K - base) : 32;
        for (uint64_t j = 0; j < n; j++) {
            uint32_t u; memcpy(&u, actbytes + (base + j) * 4, 4);
            uint32_t b = u & 0x7fffffffu;
            if (b > ab) ab = b;
        }
        if (ab != 0) {
            float amax; memcpy(&amax, &ab, 4);
            if (amax < ACTB_TINY_AMAX_MAIN) return base / 32 + 1;
        }
    }
    return 0;
}
static void print_result(const char *arm, int teardown_fail) {
    const char *verdict; char rung[96];
    if (g_blocked) { verdict = "BLOCKED"; snprintf(rung, sizeof rung, "%s", g_fail_rung[0] ? g_fail_rung : "preflight"); }
    else if (!g_fail_rung[0] && !teardown_fail && g_invokes_ok == g_invokes_expect && g_invokes_expect > 0) {
        verdict = "PASS";
        snprintf(rung, sizeof rung, "none");
    } else {
        verdict = "FAIL";
        snprintf(rung, sizeof rung, "%s", g_fail_rung[0] ? g_fail_rung : "teardown");
    }
    printf("SC3ACTBRESULT arm=%s verdict=%s rung=%s invokes_ok=%d invokes_expect=%d teardown_fail=%d dsp_fault=%d\n",
           arm, verdict, rung, g_invokes_ok, g_invokes_expect, teardown_fail, g_dsp_fault);
    fflush(stdout);
}
static int exit_code_for_verdict(void) {
    if (g_blocked) return 2;
    if (!g_fail_rung[0] && g_invokes_ok == g_invokes_expect && g_invokes_expect > 0) return 0;
    return 1;
}

/* Abort cleanup after a publish WRITE|START has succeeded: close the
 * whole-fd write bracket with WRITE|END. Returns 0 if no bracket was
 * open or WRITE|END succeeded; on failure returns -1 and reports
 * ap_sync_write_end (a primary rung already recorded is preserved;
 * the secondary failure is printed explicitly). */
static int abort_write_end(struct arena *a, int publish, const char *why) {
    if (!publish) return 0;
    if (dma_sync(a->fd, "SC3ACTBSYNC", "WRITE_END",
                 DMA_BUF_SYNC_WRITE | DMA_BUF_SYNC_END) != 0) {
        printf("SC3ACTBSYNC_ABORT why=%s rung=ap_sync_write_end primary=%s\n",
               why, g_fail_rung[0] ? g_fail_rung : "none");
        fflush(stdout);
        set_fail("ap_sync_write_end");
        return -1;
    }
    return 0;
}

/* One prep invoke with the M1F2 whole-fd ordering (adjust sec B):
 * publish WRITE bracket only when publish=1 (publish-off means zero
 * write-window ioctls) -> poison stage -> write act -> tiny-block
 * refusal scan -> publish WRITE|END -> DSP invoke (cache_mode) ->
 * acquire READ|START (always) -> guard scan (+ prime memcmp when
 * is_prime) -> dump -> acquire READ|END. Any sync rc!=0 aborts the
 * sequence via set_fail; a failed publish means the invoke is never
 * attempted, a failed acquire means guard/dump are not validated.
 * Abort paths after WRITE|START (act read failure, tiny-block
 * refusal) close the open write window through abort_write_end: the
 * primary rung is actread / tiny_unsafe_act_block and a cleanup
 * WRITE|END failure is reported as secondary ap_sync_write_end; no
 * DSP invoke, guard credit or dump occurs on any abort path (prime
 * not observed also aborts before dump and stops later pairs). */
static int do_invoke(struct arena *a, const char *refs_dir, const char *dumps_dir,
                     const planarm_t *pa, int publish, uint32_t cache_mode,
                     int is_prime, const char *golden_dir) {
    uint8_t *Sbase = (uint8_t *)a->base;
    char path[1200];
    if (publish) {
        if (dma_sync(a->fd, "SC3ACTBSYNC", "WRITE_START",
                     DMA_BUF_SYNC_WRITE | DMA_BUF_SYNC_START) != 0) {
            set_fail("ap_sync_write_start");
            return -1;
        }
    }
    /* poison full stage alloc extent (incl. guard tail) */
    memset(Sbase + g_layout.off_stage, 0xAB, (size_t)g_layout.stage_alloc);
    snprintf(path, sizeof path, "%s/%s", refs_dir, pa->act_file);
    if (read_exact_file(path, Sbase + g_layout.off_act, pa->K * 4) != 0) {
        printf("SC3ACTBACTREAD_FAIL arm=%s file=%s\n", pa->arm, path);
        fflush(stdout);
        set_fail("actread");
        (void)abort_write_end(a, publish, "actread");
        return -1;
    }
    uint64_t tiny_kt = act_tiny_block(Sbase + g_layout.off_act, pa->K);
    if (tiny_kt != 0) {
        printf("SC3ACTBTINY arm=%s kt=%" PRIu64 " refused=1\n", pa->arm, tiny_kt);
        fflush(stdout);
        set_fail("tiny_unsafe_act_block");
        (void)abort_write_end(a, publish, "tiny_unsafe_act_block");
        return -1;
    }
    if (publish) {
        if (dma_sync(a->fd, "SC3ACTBSYNC", "WRITE_END",
                     DMA_BUF_SYNC_WRITE | DMA_BUF_SYNC_END) != 0) {
            set_fail("ap_sync_write_end");
            return -1;
        }
    }
    printf("SC3ACTBCACHECFG arm=%s ap_publish=%d ap_mech=%s dsp_cache_mode=%u\n",
           pa->arm, publish, g_ap_mech, cache_mode);
    fflush(stdout);
    uint64_t asc_word = 0, prep_us = 0, ticks = 0;
    int32_t stage = -1;
    int rc = w11_iface_actb_prep(g_handle, pa->kmode, pa->cls, 1, pa->K,
                                 g_layout.off_act, g_layout.off_stage, cache_mode,
                                 (uint64 *)&asc_word, (uint64 *)&prep_us,
                                 (uint64 *)&ticks, &stage);
    note_fault(rc);
    int asc_zero_ok = (pa->cls < 6) || ((uint32_t)asc_word == 0);
    printf("SC3ACTBINVOKE arm=%s kernel_mode=%u cls=%u K=%" PRIu64
           " rc=%d stage=%d asc_word=0x%08" PRIx64 " asc_word_zero_ok=%d prep_us=%" PRIu64 " ticks=%" PRIu64 " cache_mode=%u\n",
           pa->arm, pa->kmode, pa->cls, pa->K, rc, stage,
           (uint64_t)(asc_word & 0xFFFFFFFFull), asc_zero_ok, prep_us, ticks, cache_mode);
    fflush(stdout);
    if (rc != 0 || stage != 0) {
        char buf[64]; snprintf(buf, sizeof buf, "invoke(%s,stage=%d)", pa->arm, stage);
        set_fail(buf);
        return -1;
    }
    if (!asc_zero_ok) { set_fail("prep_asc_word_nonzero"); return -1; }
    if (g_dsp_fault) { set_fail("fault"); return -1; }
    /* acquire window: whole-fd READ bracket (always, mech=dmabuf) */
    if (dma_sync(a->fd, "SC3ACTBSYNC", "READ_START",
                 DMA_BUF_SYNC_READ | DMA_BUF_SYNC_START) != 0) {
        set_fail("ap_sync_read_start");
        return -1;
    }
    int fail = 0;
    /* guard lifecycle: tail beyond staged+align128 stats tick must
     * still be 0xAB poison (DSP prep must not spill past its extent) */
    uint64_t guard_begin = g_layout.off_stage + align128u(pa->staged_bytes) + 8ull;
    uint64_t guard_end = g_layout.off_stage + g_layout.stage_alloc;
    uint64_t guard_bad = 0;
    for (uint64_t x = guard_begin; x < guard_end; x++)
        if (Sbase[x] != 0xAB) guard_bad++;
    printf("SC3ACTBGUARD arm=%s guard_begin=%" PRIu64 " guard_end=%" PRIu64
           " guard_bytes=%" PRIu64 " guard_bad=%" PRIu64 " ok=%d\n",
           pa->arm, guard_begin, guard_end, guard_end - guard_begin, guard_bad, guard_bad == 0);
    fflush(stdout);
    if (guard_bad != 0) { set_fail("stage_guard_spill"); fail = 1; }
    if (is_prime) {
        /* Uniform prime must be observably delivered A before any B
         * write/invoke may proceed (adjust sec A). Golden staged
         * bytes come from witness-plan. */
        int prime_ok = 0;
        uint8_t *gold = malloc((size_t)pa->staged_bytes);
        char gpath[1200];
        snprintf(gpath, sizeof gpath, "%s/%s.staged.bin", golden_dir, pa->arm);
        if (gold && read_exact_file(gpath, gold, pa->staged_bytes) == 0 &&
            memcmp(Sbase + g_layout.off_stage, gold, (size_t)pa->staged_bytes) == 0)
            prime_ok = 1;
        free(gold);
        printf("SC3ACTBPRIME arm=%s ok=%d\n", pa->arm, prime_ok);
        fflush(stdout);
        if (!prime_ok) { set_fail("prime_not_observed"); fail = 1; }
    }
    if (!fail) {
        snprintf(path, sizeof path, "%s/%s.act.bin", dumps_dir, pa->arm);
        if (dump_excl(path, Sbase + g_layout.off_stage, pa->staged_bytes) != 0) {
            printf("SC3ACTBDUMP_FAIL arm=%s file=%s\n", pa->arm, path);
            set_fail("dump"); fail = 1;
        }
    }
    if (dma_sync(a->fd, "SC3ACTBSYNC", "READ_END",
                 DMA_BUF_SYNC_READ | DMA_BUF_SYNC_END) != 0) {
        set_fail("ap_sync_read_end");
        return -1;
    }
    if (fail) return -1;
    g_invokes_ok++;
    return 0;
}

static int run_arm(const char *refs_dir, const char *dumps_dir,
                   const char *golden_dir, int witness) {
    struct arena a;
    memset(&a, 0, sizeof a);
    a.fd = -1;
    int mapped_count = 0;
    g_invokes_expect = g_narms;
    a.size = g_layout.total; a.slot = 1;
    a.eff = CDSP_DOMAIN_ID;
    if (check_size_host(a.size) != 0) {
        g_blocked = 1; set_fail("alloc_size_refused"); print_result("prep", 0); return 2;
    }
    if (sess_open_default() != 0) {
        set_fail("session");
        int tf = cleanup_all(&a, 0);
        print_result("prep", tf); return exit_code_for_verdict();
    }
    if (sess_ping("initial") != 0) set_fail("session");
    if (!g_fail_rung[0] && !g_stop) {
        if (memgate(a.size, "pre_alloc") != 0) { set_fail("alloc"); }
        else {
            errno = 0;
            a.base = rpcmem_alloc2(RPCMEM_HEAP_ID_SYSTEM, RPCMEM_DEFAULT_FLAGS, (size_t)a.size);
            printf("SC3ACTBALLOC arena=1 size=%" PRIu64 " base=%p errno=%d\n", a.size, a.base, errno);
            fflush(stdout);
            if (!a.base) set_fail("alloc");
            else if (memgate_post() != 0) set_fail("alloc");
            else {
                a.fd = rpcmem_to_fd(a.base);
                printf("SC3ACTBALLOC arena=1 fd=%d errno=%d\n", a.fd, errno);
                fflush(stdout);
                if (a.fd < 0) set_fail("alloc");
            }
        }
    }
    if (g_stop && !g_fail_rung[0]) set_fail("signal");
    uint8_t *Sbase = (uint8_t *)a.base;
    if (!g_fail_rung[0]) {
        memset(Sbase, 0xAB, (size_t)a.size);
    }
    /* host registration: DELAYED, single flag */
    if (!g_fail_rung[0]) {
        errno = 0;
        int rc = fastrpc_mmap(a.eff, a.fd, a.base, 0, (size_t)a.size, FASTRPC_MAP_FD_DELAYED);
        printf("SC3ACTBHOSTMAP arena=1 eff=%" PRIu32 " fd=%d size=%" PRIu64
               " flags=DELAYED(%d) rc=%d errno=%d\n",
               a.eff, a.fd, a.size, (int32_t)FASTRPC_MAP_FD_DELAYED, rc, errno);
        fflush(stdout);
        if (rc == 0) a.registered = 1;
        else set_fail("hostmap");
    }
    /* DSP map mode 0 slot 1 */
    if (!g_fail_rung[0]) {
        uint64 va = 0; int32 api = -1, stage = -1;
        int rc = w11_iface_map_slot(g_handle, a.slot, (uint32_t)a.fd, a.size, 0, 0, &va, &api, &stage);
        printf("SC3ACTBDSPMAP arena=1 slot=%" PRIu32 " fd=%d size=%" PRIu64
               " mode=0 rc=%d api_rc=%d stage=%d va=0x%" PRIx64 "\n",
               a.slot, a.fd, a.size, rc, api, stage, (uint64_t)va);
        fflush(stdout);
        note_fault(rc);
        if (rc == 0 && stage == 0 && api == 0 && va != 0) {
            a.dsp_mapped = 1; a.va = va; mapped_count++; g_any_mapped = 1;
        } else set_fail("dspmap");
        if (!g_fail_rung[0] && va >= 0x100000000ULL) set_fail("vaclass");
    }
    if (!g_fail_rung[0]) {
        uint64 va2 = 0, len2 = 0; int32 fl = -1, arc = -1, st2 = -1;
        int rc = w11_iface_fd_info(g_handle, a.slot, &va2, &len2, &fl, &arc, &st2);
        printf("SC3ACTBFDINFO arena=1 slot=%" PRIu32 " rc=%d stage=%d api_rc=%d va=0x%" PRIx64
               " len=%" PRIu64 " flags=%d\n", a.slot, rc, st2, arc, (uint64_t)va2, (uint64_t)len2, fl);
        fflush(stdout);
        note_fault(rc);
        if (rc != 0 || st2 != 0 || arc != 0 || va2 != a.va || len2 != a.size) set_fail("fdinfo");
        else if (va2 >= 0x100000000ULL) set_fail("vaclass");
    }
    if (!g_fail_rung[0] && sess_ping("before_invoke") != 0) set_fail("session");
    if (witness) {
        /* Per pair: uniform prime (publish on + cache_mode=1, both
         * verified in-process against golden A) then B under the
         * cell treatment from env. A prime failure aborts the loop
         * immediately: no B write/invoke for that pair, no later
         * pairs. */
        for (int i = 0; i + 1 < g_narms && !g_fail_rung[0] && !g_stop && !g_dsp_fault; i += 2) {
            if (do_invoke(&a, refs_dir, dumps_dir, &g_arms[i], 1, 1, 1, golden_dir) != 0) break;
            if (g_stop) { set_fail("signal"); break; }
            if (do_invoke(&a, refs_dir, dumps_dir, &g_arms[i + 1],
                          g_ap_publish, g_dsp_cache_mode, 0, NULL) != 0) break;
            if (g_stop) { set_fail("signal"); break; }
        }
    } else {
        for (int i = 0; i < g_narms && !g_fail_rung[0] && !g_stop && !g_dsp_fault; i++) {
            if (do_invoke(&a, refs_dir, dumps_dir, &g_arms[i],
                          g_ap_publish, g_dsp_cache_mode, 0, NULL) != 0) break;
            if (g_stop) { set_fail("signal"); break; }
        }
    }
    int tf = cleanup_all(&a, mapped_count);
    print_result(witness ? "witness" : "prep", tf);
    return exit_code_for_verdict();
}

/* AN10 Step 1 (host-only, no session/DSP invoke): real-fd
 * applicability of DMA_BUF_IOCTL_SYNC on an rpcmem fd of the same
 * alloc shape as the prep arena. Exit 0 iff all four ioctls rc==0,
 * else 3. No alternate mechanism exists in this slice. */
static int run_syncprobe(void) {
    rpcmem_init(); g_rpcmem_inited = 1;
    errno = 0;
    void *base = rpcmem_alloc2(RPCMEM_HEAP_ID_SYSTEM, RPCMEM_DEFAULT_FLAGS, (size_t)65536);
    printf("SC3ACTBSYNCPROBEALLOC base=%p errno=%d\n", base, errno);
    fflush(stdout);
    if (!base) { rpcmem_deinit(); return 3; }
    int fd = rpcmem_to_fd(base);
    struct stat st;
    memset(&st, 0, sizeof st);
    int frc = (fd >= 0) ? fstat(fd, &st) : -1;
    printf("SC3ACTBSYNCPROBEFD fd=%d fstat_rc=%d mode=0%o size=%lld\n",
           fd, frc, (unsigned)(fd >= 0 ? st.st_mode : 0),
           (long long)(fd >= 0 ? st.st_size : 0));
    fflush(stdout);
    static const struct { const char *name; uint64_t flags; } steps[4] = {
        { "WRITE_START", DMA_BUF_SYNC_WRITE | DMA_BUF_SYNC_START },
        { "WRITE_END", DMA_BUF_SYNC_WRITE | DMA_BUF_SYNC_END },
        { "READ_START", DMA_BUF_SYNC_READ | DMA_BUF_SYNC_START },
        { "READ_END", DMA_BUF_SYNC_READ | DMA_BUF_SYNC_END },
    };
    int all_ok = (fd >= 0 && frc == 0);
    for (int i = 0; i < 4; i++) {
        int rc = dma_sync(fd, "SC3ACTBSYNCPROBE", steps[i].name, steps[i].flags);
        if (rc != 0) all_ok = 0;
    }
    printf("SC3ACTBSYNCPROBEVERDICT ap_mech=%s ok=%d\n", all_ok ? "dmabuf" : "none", all_ok ? 1 : 0);
    fflush(stdout);
    rpcmem_free(base);
    rpcmem_deinit();
    g_rpcmem_inited = 0;
    return all_ok ? 0 : 3;
}
static int parse_treatment_env(void) {
    const char *v;
    v = getenv("ACTB_AP_PUBLISH");
    if (v && *v) {
        if (!strcmp(v, "0")) g_ap_publish = 0;
        else if (!strcmp(v, "1")) g_ap_publish = 1;
        else {fprintf(stderr, "bad ACTB_AP_PUBLISH=%s\n", v); return 2;}
    }
    v = getenv("ACTB_DSP_CACHE_MODE");
    if (v && *v) {
        if (!strcmp(v, "0")) g_dsp_cache_mode = 0;
        else if (!strcmp(v, "1")) g_dsp_cache_mode = 1;
        else {fprintf(stderr, "bad ACTB_DSP_CACHE_MODE=%s\n", v); return 2;}
    }
    v = getenv("ACTB_AP_MECH");
    if (v && *v) {
        if (strcmp(v, "dmabuf")) {fprintf(stderr, "bad ACTB_AP_MECH=%s (dmabuf only)\n", v); return 2;}
        g_ap_mech = "dmabuf";
    }
    return 0;
}

/* ================= S-C3 ACTB M2 opt-in --arm bench / bench-neg ================= */
#define ACTB_W_BYTES 1072926720ULL
#define ACTB_BLOBS_BYTES 1072795648ULL
#define ACTB_HDR_RESERVE 131072ULL
#define ACTB_BOUNCE_BYTES (1024UL * 1024UL)
#define ACTB_GUARD_BYTES 4096ULL

static uint64_t actb_fnv_of(const uint8_t *p, uint64_t len) {
    uint64_t h = 14695981039346656037ULL;
    uint64_t i = 0;
    while (i + 8 <= len) { uint64_t w; memcpy(&w, p + i, 8); h ^= w; h *= 1099511628211ULL; i += 8; }
    while (i < len) { h ^= p[i]; h *= 1099511628211ULL; i++; }
    return h;
}

typedef struct {
    char arm[24], tensor[128], act_file[96], resid_file[96], aclass[16];
    uint32_t kmode, cls, asc_plan_bits;
    uint64_t blob_off, R, K, vtcm_need, staged_bytes;
    int has_resid;
} barm_t;
static barm_t g_barms[32];
static int g_nbarms = 0;

static int parse_bench_plan(const char *path) {
    FILE *f = fopen(path, "r");
    if (!f) { printf("SC3ACTBPLAN_FAIL file=%s reason=open_failed\n", path); return -1; }
    char line[2048];
    int seen_layout = 0;
    g_nbarms = 0;
    while (fgets(line, sizeof line, f)) {
        char *fields[32]; int nf = 0; char *sv = NULL;
        char *tok = strtok_r(line, "\t\r\n", &sv);
        while (tok && nf < 32) { fields[nf++] = tok; tok = strtok_r(NULL, "\t\r\n", &sv); }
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
        } else if (!strcmp(fields[0], "#BARM")) {
            if (g_nbarms >= 32) { fclose(f); printf("SC3ACTBPLAN_FAIL reason=too_many_barms\n"); return -1; }
            barm_t *ba = &g_barms[g_nbarms]; memset(ba, 0, sizeof *ba);
            for (int i = 1; i < nf; i++) {
                uint64_t v;
                if (!kv_str(fields[i], "arm", ba->arm, sizeof ba->arm)) {}
                else if (!kv_str(fields[i], "class", ba->aclass, sizeof ba->aclass)) {}
                else if (!kv_str(fields[i], "tensor", ba->tensor, sizeof ba->tensor)) {}
                else if (!kv_str(fields[i], "act_file", ba->act_file, sizeof ba->act_file)) {}
                else if (!kv_str(fields[i], "resid_file", ba->resid_file, sizeof ba->resid_file)) {}
                else if (!kv_u64(fields[i], "cls", &v)) ba->cls = (uint32_t)v;
                else if (!kv_u64(fields[i], "kernel_mode", &v)) ba->kmode = (uint32_t)v;
                else if (!kv_u64(fields[i], "blob_off", &v)) ba->blob_off = v;
                else if (!kv_u64(fields[i], "R", &v)) ba->R = v;
                else if (!kv_u64(fields[i], "K", &v)) ba->K = v;
                else if (!kv_u64(fields[i], "vtcm_need", &v)) ba->vtcm_need = v;
                else if (!kv_u64(fields[i], "staged_bytes", &v)) ba->staged_bytes = v;
                else if (!kv_u64(fields[i], "has_resid", &v)) ba->has_resid = (int)v;
                else if (!strncmp(fields[i], "asc_bits=", 9)) ba->asc_plan_bits = (uint32_t)strtoul(fields[i] + 9, NULL, 0);
            }
            g_nbarms++;
        }
    }
    fclose(f);
    if (!seen_layout || g_layout.total == 0 || g_layout.total >= ACTB_LIMIT_2GIB) {
        printf("SC3ACTBPLAN_FAIL reason=layout\n"); return -1;
    }
    if (g_layout.stage_alloc != 245952ull || g_layout.off_resid < g_layout.off_stage + 245952ull) {
        printf("SC3ACTBPLAN_FAIL reason=stage_region\n"); return -1;
    }
    if (g_nbarms != 27) {
        printf("SC3ACTBPLAN_FAIL reason=barm_counts n=%d expect=27\n", g_nbarms); return -1;
    }
    for (int i = 0; i < g_nbarms; i++) {
        if (align128u(g_barms[i].staged_bytes) + 8ull > g_layout.stage_alloc) {
            printf("SC3ACTBPLAN_FAIL reason=barm_extent arm=%s\n", g_barms[i].arm); return -1;
        }
    }
    printf("SC3ACTBBENCHPLAN_OK arms=%d layout_total=%" PRIu64 " stage_off=%" PRIu64 " stage_alloc=%" PRIu64 "\n",
           g_nbarms, g_layout.total, g_layout.off_stage, g_layout.stage_alloc);
    fflush(stdout);
    return 0;
}

static uint64_t bench_tb_for_mode(uint32_t mode) {
    if (mode == 628 || mode == 734) return 576ull;
    if (mode == 731 || mode == 735) return 768ull;
    if (mode == 670 || mode == 736) return 896ull;
    return 0ull;
}

static int check_bench_slice_fnvs(const char *p1plan_path, const uint8_t *w_base) {
    FILE *f = fopen(p1plan_path, "r");
    if (!f) { printf("SC3ACTBP1PLAN_FAIL open=%s\n", p1plan_path); return -1; }
    char want_name[8][160]; uint64_t want_cs[8]; int nwant = 0;
    for (int i = 0; i < g_nbarms && nwant < 8; i++) {
        int dup = 0;
        for (int j = 0; j < nwant; j++) if (!strcmp(want_name[j], g_barms[i].tensor)) dup = 1;
        if (!dup) { snprintf(want_name[nwant], sizeof want_name[nwant], "%s", g_barms[i].tensor); want_cs[nwant] = 0; nwant++; }
    }
    char line[1024];
    while (fgets(line, sizeof line, f)) {
        if (line[0] < '0' || line[0] > '9') continue;
        char *fields[8]; int nf = 0; char *sv = NULL;
        char *tok = strtok_r(line, "\t\r\n", &sv);
        while (tok && nf < 8) { fields[nf++] = tok; tok = strtok_r(NULL, "\t\r\n", &sv); }
        if (nf != 8) continue;
        for (int j = 0; j < nwant; j++)
            if (!strcmp(want_name[j], fields[1])) want_cs[j] = strtoull(fields[7], NULL, 0);
    }
    fclose(f);
    int bad = 0;
    for (int j = 0; j < nwant; j++) {
        const barm_t *ba = NULL;
        for (int i = 0; i < g_nbarms; i++) if (!strcmp(g_barms[i].tensor, want_name[j])) { ba = &g_barms[i]; break; }
        uint64_t tb = bench_tb_for_mode(ba->kmode);
        uint64_t rows_per = ba->R / 8ull, ntiles = (rows_per + 31ull) / 32ull, nkt = ba->K / 32ull;
        uint64_t len = 8ull * ntiles * nkt * tb;
        uint64_t fnv = actb_fnv_of(w_base + ba->blob_off, len);
        int match = (want_cs[j] != 0 && fnv == want_cs[j]);
        printf("SC3ACTBHOSTFNVS tensor=%s len=%" PRIu64 " fnv=0x%016" PRIx64 " pack_cs=0x%016" PRIx64 " match=%d\n",
               want_name[j], len, fnv, want_cs[j], match);
        fflush(stdout);
        if (!match) bad = 1;
    }
    return bad ? -1 : 0;
}

static int cleanup_two(struct arena *arenas, int narenas, int expect_mapped) {
    int teardown_fail = 0;
    if (g_handle && !g_dsp_fault) {
        uint64 cnt = 0, tot = 0; int32 st = -1;
        int rc = w11_iface_stats(g_handle, &cnt, &tot, &st);
        printf("SC3ACTBTD step=stats rc=%d stage=%d count=%" PRIu64 " total_bytes=%" PRIu64 "\n",
               rc, st, (uint64_t)cnt, (uint64_t)tot);
        fflush(stdout);
        if (rc != 0 || st != 0) { teardown_fail = 1; set_fail("teardown(stats)"); }
    } else if (g_handle && g_dsp_fault) {
        printf("SC3ACTBTD step=stats rc=0 stage=0 skipped=dsp_fault\n"); fflush(stdout);
    }
    if (g_handle) {
        uint64 cnt = 0; int32 st = -1;
        int rc = w11_iface_unmap_all(g_handle, &cnt, &st);
        printf("SC3ACTBTD step=unmap_all rc=%d stage=%d count=%" PRIu64 " expect_count=%d\n",
               rc, st, (uint64_t)cnt, expect_mapped);
        fflush(stdout);
        if (rc != 0 || st != 0 || cnt != (uint64)expect_mapped) { teardown_fail = 1; set_fail("teardown(unmap_all)"); }
        for (int i = 0; i < narenas; i++) arenas[i].dsp_mapped = 0;
    }
    for (int i = narenas - 1; i >= 0; i--) {
        if (!arenas[i].registered) continue;
        errno = 0;
        int rc = fastrpc_munmap(arenas[i].eff, arenas[i].fd, arenas[i].base, (size_t)arenas[i].size);
        printf("SC3ACTBTD step=munmap arena=%d eff=%" PRIu32 " fd=%d size=%" PRIu64 " rc=%d errno=%d\n",
               i, arenas[i].eff, arenas[i].fd, arenas[i].size, rc, errno);
        fflush(stdout);
        if (rc == 0) arenas[i].registered = 0;
        else { teardown_fail = 1; set_fail("teardown(munmap)"); }
    }
    if (g_handle) {
        int rc = w11_iface_close(g_handle);
        printf("SC3ACTBTD step=iface_close rc=%d\n", rc); fflush(stdout);
        if (rc != 0) { teardown_fail = 1; set_fail("teardown(iface_close)"); }
        g_handle = 0;
    }
    for (int i = 0; i < narenas; i++) {
        if (arenas[i].base) {
            rpcmem_free(arenas[i].base);
            printf("SC3ACTBTD step=rpcmem_free arena=%d rc=0\n", i); fflush(stdout);
            arenas[i].base = NULL; arenas[i].fd = -1; arenas[i].registered = 0;
        }
    }
    if (g_rpcmem_inited) {
        rpcmem_deinit();
        printf("SC3ACTBTD step=rpcmem_deinit rc=0\n"); fflush(stdout);
        g_rpcmem_inited = 0;
    }
    return teardown_fail;
}

static int do_bench_invoke(struct arena *s_arena, const char *refs_dir,
                           const char *dumps_dir, const barm_t *ba,
                           int publish, uint32_t cache_mode) {
    uint8_t *Sbase = (uint8_t *)s_arena->base;
    char path[1200];
    if (publish) {
        if (dma_sync(s_arena->fd, "SC3ACTBSYNC", "WRITE_START",
                     DMA_BUF_SYNC_WRITE | DMA_BUF_SYNC_START) != 0) {
            set_fail("ap_sync_write_start"); return -1;
        }
    }
    memset(Sbase + g_layout.off_stage, 0xAB, (size_t)g_layout.stage_alloc);
    memset(Sbase + g_layout.off_out, 0xAB, (size_t)(ba->R * 4ull + ACTB_GUARD_BYTES));
    memset(Sbase + g_layout.off_zero, 0, 8192);
    snprintf(path, sizeof path, "%.1000s/%.95s", refs_dir, ba->act_file);
    if (read_exact_file(path, Sbase + g_layout.off_act, ba->K * 4ull) != 0) {
        printf("SC3ACTBACTREAD_FAIL arm=%s file=%s\n", ba->arm, path);
        set_fail("actread");
        (void)abort_write_end(s_arena, publish, "actread");
        return -1;
    }
    uint64_t tiny_kt = act_tiny_block(Sbase + g_layout.off_act, ba->K);
    if (tiny_kt != 0) {
        printf("SC3ACTBTINY arm=%s kt=%" PRIu64 " refused=1\n", ba->arm, tiny_kt);
        set_fail("tiny_unsafe_act_block");
        (void)abort_write_end(s_arena, publish, "tiny_unsafe_act_block");
        return -1;
    }
    if (ba->has_resid) {
        snprintf(path, sizeof path, "%.1000s/%.95s", refs_dir, ba->resid_file);
        if (read_exact_file(path, Sbase + g_layout.off_resid, ba->R * 4ull) != 0) {
            printf("SC3ACTBRESIDREAD_FAIL arm=%s file=%s\n", ba->arm, path);
            set_fail("residread");
            (void)abort_write_end(s_arena, publish, "residread");
            return -1;
        }
    }
    if (publish) {
        if (dma_sync(s_arena->fd, "SC3ACTBSYNC", "WRITE_END",
                     DMA_BUF_SYNC_WRITE | DMA_BUF_SYNC_END) != 0) {
            set_fail("ap_sync_write_end"); return -1;
        }
    }
    printf("SC3ACTBCACHECFG arm=%s ap_publish=%d ap_mech=%s dsp_cache_mode=%u\n",
           ba->arm, publish, g_ap_mech, cache_mode);
    fflush(stdout);
    uint64_t asc_word = 0, prep_us = 0, ticks = 0, need = 0, granted = 0;
    int32_t tbad = -1, stage = -1;
    int rc = w11_iface_actb_gemv(g_handle, ba->kmode, ba->cls, 0, 0,
                                 ba->blob_off, ba->R, ba->K,
                                 g_layout.off_act, g_layout.off_stage,
                                 g_layout.off_out, g_layout.off_resid,
                                 g_layout.off_zero, cache_mode,
                                 (uint64 *)&asc_word, (uint64 *)&prep_us,
                                 (uint64 *)&ticks, (uint64 *)&need,
                                 (uint64 *)&granted, &tbad, &stage);
    note_fault(rc);
    int asc_ok = (ba->cls >= 6) ? ((uint32_t)asc_word == 0) : ((uint32_t)asc_word == ba->asc_plan_bits);
    int need_match = (need == ba->vtcm_need);
    printf("SC3ACTBGEMVINVOKE arm=%s tensor=%s kernel_mode=%u cls=%u epi=0 neg=0 blob_off=%" PRIu64
           " R=%" PRIu64 " K=%" PRIu64 " rc=%d stage=%d tbad=%d asc_word=0x%08" PRIx64
           " asc_ok=%d need=%" PRIu64 " need_plan=%" PRIu64 " need_match=%d granted=%" PRIu64
           " prep_us=%" PRIu64 " ticks=%" PRIu64 "\n",
           ba->arm, ba->tensor, ba->kmode, ba->cls, ba->blob_off, ba->R, ba->K,
           rc, stage, tbad, (uint64_t)(asc_word & 0xFFFFFFFFull), asc_ok,
           need, ba->vtcm_need, need_match, granted, prep_us, ticks);
    fflush(stdout);
    if (rc != 0 || stage != 0 || tbad != 0) {
        char buf[64]; snprintf(buf, sizeof buf, "gemv(%.23s,stage=%d,tbad=%d)", ba->arm, stage, tbad);
        set_fail(buf); return -1;
    }
    if (!asc_ok) { set_fail("gemv_asc_mismatch"); return -1; }
    if (!need_match) { set_fail("vtcm_need_disagree"); return -1; }
    if (g_dsp_fault) { set_fail("fault"); return -1; }
    if (dma_sync(s_arena->fd, "SC3ACTBSYNC", "READ_START",
                 DMA_BUF_SYNC_READ | DMA_BUF_SYNC_START) != 0) {
        set_fail("ap_sync_read_start"); return -1;
    }
    int fail = 0;
    uint64_t guard_begin = g_layout.off_stage + align128u(ba->staged_bytes) + 8ull;
    uint64_t guard_end = g_layout.off_stage + g_layout.stage_alloc;
    uint64_t guard_bad = 0;
    for (uint64_t x = guard_begin; x < guard_end; x++)
        if (Sbase[x] != 0xAB) guard_bad++;
    uint64_t out_guard_begin = g_layout.off_out + ba->R * 4ull;
    for (uint64_t x = out_guard_begin; x < out_guard_begin + ACTB_GUARD_BYTES; x++)
        if (Sbase[x] != 0xAB) guard_bad++;
    printf("SC3ACTBGUARD arm=%s guard_begin=%" PRIu64 " guard_end=%" PRIu64
           " guard_bytes=%" PRIu64 " guard_bad=%" PRIu64 " ok=%d\n",
           ba->arm, guard_begin, guard_end, guard_end - guard_begin, guard_bad, guard_bad == 0);
    fflush(stdout);
    if (guard_bad != 0) { set_fail("guard_spill"); fail = 1; }
    if (!fail) {
        snprintf(path, sizeof path, "%.1000s/%.23s.act.bin", dumps_dir, ba->arm);
        if (dump_excl(path, Sbase + g_layout.off_stage, ba->staged_bytes) != 0) {
            printf("SC3ACTBDUMP_FAIL arm=%s file=%s\n", ba->arm, path);
            set_fail("dump"); fail = 1;
        }
    }
    if (!fail) {
        snprintf(path, sizeof path, "%.1000s/%.23s.out.bin", dumps_dir, ba->arm);
        if (dump_excl(path, Sbase + g_layout.off_out, ba->R * 4ull + ACTB_GUARD_BYTES) != 0) {
            printf("SC3ACTBDUMP_FAIL arm=%s file=%s\n", ba->arm, path);
            set_fail("dump"); fail = 1;
        }
    }
    if (dma_sync(s_arena->fd, "SC3ACTBSYNC", "READ_END",
                 DMA_BUF_SYNC_READ | DMA_BUF_SYNC_END) != 0) {
        set_fail("ap_sync_read_end"); return -1;
    }
    if (fail) return -1;
    g_invokes_ok++;
    return 0;
}

static int run_bench_arm(const char *blobs_path, const char *p1plan_path,
                         const char *refs_dir, const char *dumps_dir,
                         const char *neg_kind) {
    struct arena arenas[2];
    memset(arenas, 0, sizeof arenas);
    arenas[0].fd = -1; arenas[1].fd = -1;
    int mapped_count = 0;
    int is_neg = (neg_kind != NULL);
    g_invokes_expect = is_neg ? 1 : g_nbarms;
    int bfd = open(blobs_path, O_RDONLY);
    if (bfd < 0) { g_blocked = 1; set_fail("blobs_open"); print_result(is_neg ? "bench-neg" : "bench", 0); return 2; }
    struct stat st;
    if (fstat(bfd, &st) != 0 || (uint64_t)st.st_size != ACTB_BLOBS_BYTES) {
        close(bfd); g_blocked = 1; set_fail("blobs_size"); print_result(is_neg ? "bench-neg" : "bench", 0); return 2;
    }
    arenas[0].size = ACTB_W_BYTES; arenas[0].slot = 0;
    arenas[1].size = g_layout.total; arenas[1].slot = 1;
    arenas[0].eff = arenas[1].eff = CDSP_DOMAIN_ID;
    if (check_size_host(arenas[0].size) != 0 || check_size_host(arenas[1].size) != 0) {
        close(bfd); g_blocked = 1; set_fail("alloc_size_refused"); print_result(is_neg ? "bench-neg" : "bench", 0); return 2;
    }
    if (sess_open_default() != 0) {
        set_fail("session");
        int tf = cleanup_two(arenas, 2, 0);
        close(bfd); print_result(is_neg ? "bench-neg" : "bench", tf); return exit_code_for_verdict();
    }
    if (sess_ping("initial") != 0) set_fail("session");
    const uint64_t sizes[2] = { ACTB_W_BYTES, g_layout.total };
    for (int a = 0; a < 2 && !g_fail_rung[0] && !g_stop; a++) {
        uint64_t remaining = sizes[a] + (a == 0 ? sizes[1] : 0);
        if (memgate(remaining, "pre_alloc") != 0) { set_fail("alloc"); break; }
        errno = 0;
        arenas[a].base = rpcmem_alloc2(RPCMEM_HEAP_ID_SYSTEM, RPCMEM_DEFAULT_FLAGS, (size_t)sizes[a]);
        printf("SC3ACTBALLOC arena=%d size=%" PRIu64 " base=%p errno=%d\n", a, sizes[a], arenas[a].base, errno);
        fflush(stdout);
        if (!arenas[a].base || memgate_post() != 0) { set_fail("alloc"); break; }
        arenas[a].fd = rpcmem_to_fd(arenas[a].base);
        printf("SC3ACTBALLOC arena=%d fd=%d errno=%d\n", a, arenas[a].fd, errno);
        fflush(stdout);
        if (arenas[a].fd < 0) { set_fail("alloc"); break; }
    }
    uint8_t *bounce = malloc((size_t)ACTB_BOUNCE_BYTES);
    if (!bounce && !g_fail_rung[0]) set_fail("fill");
    uint8_t *Wbase = (uint8_t *)arenas[0].base;
    uint8_t *Sbase = (uint8_t *)arenas[1].base;
    if (!g_fail_rung[0]) {
        memset(Wbase, 0, (size_t)ACTB_HDR_RESERVE);
        uint64_t done = 0;
        while (done < ACTB_BLOBS_BYTES && !g_stop) {
            uint64_t chunk = ACTB_BLOBS_BYTES - done;
            if (chunk > ACTB_BOUNCE_BYTES) chunk = ACTB_BOUNCE_BYTES;
            uint64_t got = 0;
            while (got < chunk) {
                ssize_t r = pread(bfd, bounce + got, (size_t)(chunk - got), (off_t)(done + got));
                if (r < 0) { if (errno == EINTR && !g_stop) continue; break; }
                if (r == 0) break;
                got += (uint64_t)r;
            }
            if (got != chunk) { set_fail("fill"); break; }
            memcpy(Wbase + ACTB_HDR_RESERVE + done, bounce, (size_t)chunk);
            done += chunk;
        }
        if (!g_fail_rung[0] && done != ACTB_BLOBS_BYTES) set_fail("fill");
    }
    if (!g_fail_rung[0]) {
        memset(Sbase, 0xAB, (size_t)arenas[1].size);
        memset(Sbase + g_layout.off_zero, 0, 8192);
        if (!is_neg && check_bench_slice_fnvs(p1plan_path, Wbase) != 0) set_fail("fill_slice_fnv");
    }
    if (!g_fail_rung[0]) {
        for (int a = 0; a < 2; a++) {
            errno = 0;
            int rc = fastrpc_mmap(arenas[a].eff, arenas[a].fd, arenas[a].base, 0, (size_t)arenas[a].size, FASTRPC_MAP_FD_DELAYED);
            printf("SC3ACTBHOSTMAP arena=%d eff=%" PRIu32 " fd=%d size=%" PRIu64 " flags=DELAYED(%d) rc=%d errno=%d\n",
                   a, arenas[a].eff, arenas[a].fd, arenas[a].size, (int32_t)FASTRPC_MAP_FD_DELAYED, rc, errno);
            fflush(stdout);
            if (rc == 0) arenas[a].registered = 1;
            else { set_fail("hostmap"); break; }
        }
    }
    if (!g_fail_rung[0]) {
        for (int a = 0; a < 2; a++) {
            uint64 va = 0; int32 api = -1, stage = -1;
            int rc = w11_iface_map_slot(g_handle, arenas[a].slot, (uint32_t)arenas[a].fd, arenas[a].size, 0, 0, &va, &api, &stage);
            printf("SC3ACTBDSPMAP arena=%d slot=%" PRIu32 " fd=%d size=%" PRIu64 " mode=0 rc=%d api_rc=%d stage=%d va=0x%" PRIx64 "\n",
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
            printf("SC3ACTBFDINFO arena=%d slot=%" PRIu32 " rc=%d stage=%d api_rc=%d va=0x%" PRIx64 " len=%" PRIu64 " flags=%d\n",
                   a, arenas[a].slot, rc, st2, arc, (uint64_t)va2, (uint64_t)len2, fl);
            fflush(stdout);
            note_fault(rc);
            if (rc != 0 || st2 != 0 || arc != 0 || va2 != arenas[a].va || len2 != arenas[a].size) { set_fail("fdinfo"); break; }
            if (va2 >= 0x100000000ULL) { set_fail("vaclass"); break; }
        }
    }
    if (!g_fail_rung[0]) {
        uint64_t e0 = arenas[0].va + arenas[0].size, e1 = arenas[1].va + arenas[1].size;
        int disjoint = (e0 <= arenas[1].va || e1 <= arenas[0].va);
        printf("SC3ACTBVA va0=0x%" PRIx64 " va1=0x%" PRIx64 " disjoint=%d\n", arenas[0].va, arenas[1].va, disjoint);
        fflush(stdout);
        if (!disjoint) set_fail("vaclass");
    }
    if (!g_fail_rung[0] && sess_ping("before_invoke") != 0) set_fail("session");
    if (!g_fail_rung[0] && !is_neg) {
        for (int i = 0; i < g_nbarms && !g_fail_rung[0] && !g_stop && !g_dsp_fault; i++) {
            if (do_bench_invoke(&arenas[1], refs_dir, dumps_dir, &g_barms[i],
                                g_ap_publish, g_dsp_cache_mode) != 0) break;
            if (g_stop) { set_fail("signal"); break; }
        }
    } else if (!g_fail_rung[0] && is_neg) {
        int ok = 1;
        if (!strcmp(neg_kind, "N1")) {
            static const uint32_t bad_pairs[6][2] = {
                {735,6},{734,7},{736,6},{628,6},{731,7},{670,8}
            };
            for (int i = 0; i < 6; i++) {
                uint64 a=0,p=0,t=0,nd=0,gr=0; int32 tb=0,sg=-1;
                int rc = w11_iface_actb_gemv(g_handle, bad_pairs[i][0], bad_pairs[i][1], 0, 0,
                                             0, 2048, 2048, g_layout.off_act, g_layout.off_stage,
                                             g_layout.off_out, g_layout.off_resid, g_layout.off_zero, 1,
                                             &a, &p, &t, &nd, &gr, &tb, &sg);
                int c = (rc == 0 && sg == 51);
                printf("SC3ACTBNEG id=N1 mode=%u cls=%u rc=%d stage=%d expect=51 ok=%d\n",
                       bad_pairs[i][0], bad_pairs[i][1], rc, sg, c);
                if (!c) ok = 0;
            }
        } else if (!strcmp(neg_kind, "N2")) {
            static const uint32_t prep_pairs[5][2] = {
                {734,6},{735,7},{736,8},{628,1},{731,0}
            };
            for (int i = 0; i < 5; i++) {
                uint64 a=0,p=0,t=0; int32 sg=-1;
                int rc = w11_iface_actb_prep(g_handle, prep_pairs[i][0], prep_pairs[i][1], 0,
                                             2048, g_layout.off_act, g_layout.off_stage, 1,
                                             &a, &p, &t, &sg);
                int c = (rc == 0 && sg == 51);
                printf("SC3ACTBNEG id=N2 mode=%u cls=%u prep_only=0 rc=%d stage=%d expect=51 ok=%d\n",
                       prep_pairs[i][0], prep_pairs[i][1], rc, sg, c);
                if (!c) ok = 0;
            }
        } else if (!strcmp(neg_kind, "N3")) {
            uint64 a=0,p=0,t=0,nd=0,gr=0; int32 tb=0,sg=-1;
            int rc = w11_iface_actb_gemv(g_handle, 734, 6, 0, 0,
                                         0, 2048, 2048, g_layout.off_act, g_layout.off_stage,
                                         g_layout.off_out, g_layout.off_resid, g_layout.off_zero, 2,
                                         &a, &p, &t, &nd, &gr, &tb, &sg);
            int c = (rc == 0 && sg == 51);
            printf("SC3ACTBNEG id=N3 cache_mode=2 rc=%d stage=%d expect=51 ok=%d\n", rc, sg, c);
            if (!c) ok = 0;
        } else if (!strcmp(neg_kind, "N4")) {
            uint64 a=0,p=0,t=0,nd=0,gr=0; int32 tb=0,sg=-1;
            int rc = w11_iface_actb_gemv(g_handle, 734, 6, 0, 0,
                                         0, 2048, 2048, g_layout.off_act + 64, g_layout.off_stage,
                                         g_layout.off_out, g_layout.off_resid, g_layout.off_zero, 1,
                                         &a, &p, &t, &nd, &gr, &tb, &sg);
            int c = (rc == 0 && sg == 51);
            printf("SC3ACTBNEG id=N4 in_off_misalign=64 rc=%d stage=%d expect=51 ok=%d\n", rc, sg, c);
            if (!c) ok = 0;
        } else {
            ok = 0;
        }
        fflush(stdout);
        if (ok) g_invokes_ok = 1;
        else set_fail("bench_neg_failed");
    }
    free(bounce);
    close(bfd);
    int tf = cleanup_two(arenas, 2, mapped_count);
    print_result(is_neg ? "bench-neg" : "bench", tf);
    return exit_code_for_verdict();
}

static void usage(const char *a0) {
    fprintf(stderr,
      "usage: %s <abs-dsp-so> --arm prep --plan P --refs DIR --dumps DIR\n"
      "       %s <abs-dsp-so> --arm witness --plan P --refs DIR --golden DIR --dumps DIR\n"
      "       %s <abs-dsp-so> --arm bench --plan P --refs DIR --dumps DIR --blobs B --p1plan P1\n"
      "       %s <abs-dsp-so> --arm bench-neg --neg N1|N2|N3|N4 --plan P --blobs B\n"
      "       %s <abs-dsp-so> --arm syncprobe\n", a0, a0, a0, a0, a0);
}
int main(int argc, char **argv) {
    signal(SIGINT, on_signal);
    signal(SIGTERM, on_signal);
    if (argc < 2 || argv[1][0] != '/') { usage(argv[0]); return 2; }
    g_so_abs = argv[1];
    const char *arm = NULL, *plan = NULL, *refs = NULL, *dumps = NULL, *golden = NULL;
    const char *blobs = NULL, *p1plan = NULL, *neg = NULL;
    for (int i = 2; i < argc; i++) {
        if (!strcmp(argv[i], "--arm") && i + 1 < argc) arm = argv[++i];
        else if (!strcmp(argv[i], "--plan") && i + 1 < argc) plan = argv[++i];
        else if (!strcmp(argv[i], "--refs") && i + 1 < argc) refs = argv[++i];
        else if (!strcmp(argv[i], "--dumps") && i + 1 < argc) dumps = argv[++i];
        else if (!strcmp(argv[i], "--golden") && i + 1 < argc) golden = argv[++i];
        else if (!strcmp(argv[i], "--blobs") && i + 1 < argc) blobs = argv[++i];
        else if (!strcmp(argv[i], "--p1plan") && i + 1 < argc) p1plan = argv[++i];
        else if (!strcmp(argv[i], "--neg") && i + 1 < argc) neg = argv[++i];
        else { usage(argv[0]); return 2; }
    }
    if (!arm) { usage(argv[0]); return 2; }
    if (parse_treatment_env() != 0) return 2;
    if (!strcmp(arm, "syncprobe")) {
        if (plan || refs || dumps || golden || blobs || p1plan || neg) { usage(argv[0]); return 2; }
        return run_syncprobe();
    }
    if (!strcmp(arm, "bench")) {
        if (!plan || !refs || !dumps || !blobs || !p1plan) { usage(argv[0]); return 2; }
        if (parse_bench_plan(plan) != 0) return 2;
        return run_bench_arm(blobs, p1plan, refs, dumps, NULL);
    }
    if (!strcmp(arm, "bench-neg")) {
        if (!plan || !blobs || !neg) { usage(argv[0]); return 2; }
        if (parse_bench_plan(plan) != 0) return 2;
        return run_bench_arm(blobs, NULL, NULL, NULL, neg);
    }
    if (!plan || !refs || !dumps) { usage(argv[0]); return 2; }
    int witness = 0;
    if (!strcmp(arm, "witness")) {
        witness = 1; g_expect_arms = 6;
        if (!golden) { usage(argv[0]); return 2; }
    } else if (strcmp(arm, "prep")) { usage(argv[0]); return 2; }
    if (parse_plan(plan) != 0) return 2;
    return run_arm(refs, dumps, golden, witness);
}
