/* sc3_arena_probe_main.c - S-C3 Phase 2 D-ARENA hardware probe.
 *
 * One process = one arm = one PD (default PD). Donor lifecycle shape:
 * gguf2/W11 executor (session open, alloc, fill before registration,
 * hostmap, DSP map_slot, triple FNV proof, single cleanup path) with
 * the corrected Phase-2 contract (the sc3-residency design note):
 *   p1: single arena 1072926720 B, FASTRPC_MAP_FD_DELAYED host flag,
 *       DSP map_slot mode 0, actual Phase-1 packed bytes, all-310
 *       proof (Python host_pack_cs == host arena-VA FNV == DSP
 *       dma_sum FNV per tensor) plus two separated full-arena
 *       passes with stable VA.
 *   f3: three arenas 534668288 / 510052352 / 28468224 B, same flag
 *       pair, all three mapped simultaneously, same all-310 proof,
 *       per-arena full passes x2.
 *   neg-dn1..neg-dn4: small (64 MiB) patterned negative arms behind
 *       explicit --arm neg-* flags only. DN1 is the sole place the
 *       extended host flag token appears. No other arm tries it,
 *       and EXTENDED is never a pass class here.
 * Host-only dry modes (no session, no DSP): --check-size N,
 * --neg-memgate --need N [--meminfo-file F].
 *
 * Cleanup is a single path reached from every failure: stats (record)
 * -> unmap_all -> host munmap (registered only) -> iface_close ->
 * rpcmem_free -> rpcmem_deinit. Every step rc is logged. On a DSP
 * fault signature (invoke rc 0x8000040d/0x8000040e, or rc 39 after a
 * successful map) further proof invokes cease; cleanup steps are
 * still attempted once each and logged.
 *
 * Sizes are uint64_t/size_t end to end; any arena >= 2 GiB is refused
 * before allocation (host side; DSP stage 50 is the second wall).
 * Exit codes: 0 verdict PASS, 1 verdict FAIL, 2 verdict BLOCKED.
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
#include "sc3_iface.h"

#define SC3_HEADER_RESERVE 131072UL
#define SC3_BLOBS_TOTAL 1072795648UL
#define SC3_P1_TOTAL 1072926720UL
#define SC3_LIMIT_2GIB 2147483648UL
#define SC3_RESERVE_BYTES 2147483648UL
#define SC3_NTENSORS 310
#define SC3_MAX_ARENAS 3
#define SC3_BOUNCE_BYTES (1024UL * 1024UL)
#define SC3_NEG_BYTES (64UL * 1024UL * 1024UL)
#define SC3_FNV_INIT 14695981039346656037ULL
#define SC3_FNV_PRIME 1099511628211ULL

static volatile sig_atomic_t g_stop = 0;
static void on_signal(int sig) { (void)sig; g_stop = 1; }

/* ---- word-wise FNV-1a (must match DSP dma_sum and plan.py) ---- */
typedef struct { uint64_t h; uint8_t tail[8]; int tail_len; } cs_t;
static void cs_init(cs_t *c) { c->h = SC3_FNV_INIT; c->tail_len = 0; }
static uint64_t load64le(const uint8_t *p) {
    uint64_t w; memcpy(&w, p, 8); return w;
}
static void cs_feed(cs_t *c, const uint8_t *data, size_t len) {
    size_t i = 0;
    if (c->tail_len) {
        while (c->tail_len < 8 && i < len) c->tail[c->tail_len++] = data[i++];
        if (c->tail_len == 8) {
            c->h ^= load64le(c->tail);
            c->h *= SC3_FNV_PRIME;
            c->tail_len = 0;
        }
        if (i >= len) return;
    }
    while (i + 8 <= len) {
        c->h ^= load64le(data + i);
        c->h *= SC3_FNV_PRIME;
        i += 8;
    }
    while (i < len) c->tail[c->tail_len++] = data[i++];
}
static uint64_t cs_finalize(const cs_t *c) {
    uint64_t h = c->h;
    for (int i = 0; i < c->tail_len; i++) { h ^= c->tail[i]; h *= SC3_FNV_PRIME; }
    return h;
}
static uint64_t cs_of_buffer(const uint8_t *data, uint64_t len) {
    cs_t c; cs_init(&c);
    uint64_t off = 0;
    while (off < len) {
        uint64_t chunk = len - off;
        if (chunk > SC3_BOUNCE_BYTES) chunk = SC3_BOUNCE_BYTES;
        cs_feed(&c, data + off, (size_t)chunk);
        off += chunk;
    }
    return cs_finalize(&c);
}

/* ---- MemAvailable gate (fail closed, D7) ---- */
static const char *g_meminfo_file = "/proc/meminfo";
static int mem_available_bytes(uint64_t *out) {
    FILE *f = fopen(g_meminfo_file, "r");
    if (!f) return -1;
    char line[256];
    long long found = -1;
    while (fgets(line, sizeof(line), f)) {
        if (!strncmp(line, "MemAvailable:", 13)) {
            char *end = NULL;
            errno = 0;
            long long kb = strtoll(line + 13, &end, 10);
            if (errno == 0 && end != line + 13 && kb >= 0)
                found = kb;
            break;
        }
    }
    fclose(f);
    if (found < 0) return -1;
    *out = (uint64_t)found * 1024ULL;
    return 0;
}
/* ok iff readable and avail >= need + 2 GiB. Returns 0 ok, -1 refuse. */
static int memgate(uint64_t need_bytes, const char *phase, uint64_t arena_no) {
    uint64_t avail = 0;
    int rd = mem_available_bytes(&avail);
    int ok = (rd == 0 && avail >= need_bytes + SC3_RESERVE_BYTES);
    printf("SC3MEMGATE phase=%s arena=%" PRIu64 " need=%" PRIu64
           " reserve=%" PRIu64 " avail=%" PRIu64 " readable=%d ok=%d\n",
           phase, arena_no, need_bytes, SC3_RESERVE_BYTES,
           rd == 0 ? avail : (uint64_t)0, rd == 0, ok);
    fflush(stdout);
    return ok ? 0 : -1;
}
/* post-alloc: readable and avail >= 2 GiB. */
static int memgate_post(uint64_t arena_no) {
    uint64_t avail = 0;
    int rd = mem_available_bytes(&avail);
    int ok = (rd == 0 && avail >= SC3_RESERVE_BYTES);
    printf("SC3MEMGATE phase=post_alloc arena=%" PRIu64 " need=0 reserve=%" PRIu64
           " avail=%" PRIu64 " readable=%d ok=%d\n",
           arena_no, SC3_RESERVE_BYTES, rd == 0 ? avail : (uint64_t)0, rd == 0, ok);
    fflush(stdout);
    return ok ? 0 : -1;
}

static int check_size_host(uint64_t size) {
    int ok = size < SC3_LIMIT_2GIB;
    printf("SC3CHECK_SIZE size=%" PRIu64 " verdict=%s\n", size,
           ok ? "OK_LT_2GIB" : "REFUSED_GE_2GIB");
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
        if (!g_dsp_fault) {
            char buf[64];
            snprintf(buf, sizeof(buf), "fault(rc=%d)", rc);
            set_fail(buf);
        }
        g_dsp_fault = 1;
    }
}

/* ---- plan ---- */
struct tensor {
    int idx;
    char name[160];
    char mode[16];
    uint64_t pack_off, pack_len, arena_off, pack_cs;
    uint32_t arena_id;
    uint64_t stream_cs, host_cs;
};
struct arena {
    uint64_t size;
    void *base;
    int fd;
    uint32_t eff;
    int registered;
    int dsp_mapped;
    uint32_t slot;
    uint64_t va;
    uint64_t host_full_cs;
};
static const uint64_t g_p1_totals[1] = { SC3_P1_TOTAL };
static const uint64_t g_f3_totals[3] = { 534668288ULL, 510052352ULL, 28468224ULL };

static uint64_t parse_u64_token(const char *s, int *ok) {
    if (!s || !*s) { *ok = 0; return 0; }
    char *end = NULL;
    errno = 0;
    unsigned long long v = strtoull(s, &end, 0);
    if (errno != 0 || !end || *end != '\0') { *ok = 0; return 0; }
    *ok = 1;
    return (uint64_t)v;
}

static int parse_plan(const char *path, const char *arm,
                      struct tensor *tensors, int *ntensors_out,
                      uint64_t *arena_totals, int *narenas_out) {
    int want_narenas = !strcmp(arm, "p1") ? 1 : 3;
    const uint64_t *want_totals = !strcmp(arm, "p1") ? g_p1_totals : g_f3_totals;
    FILE *f = fopen(path, "r");
    if (!f) {
        printf("SC3PLAN_PARSE_FAIL file=%s reason=open_failed\n", path);
        return -1;
    }
    char line[1024];
    if (!fgets(line, sizeof(line), f) || strncmp(line, "#SC3PLAN\t", 9)) {
        printf("SC3PLAN_PARSE_FAIL file=%s reason=missing_header\n", path);
        fclose(f);
        return -1;
    }
    /* header fields key=value, tab separated */
    char *save = NULL;
    char hdr[1024];
    snprintf(hdr, sizeof(hdr), "%s", line);
    char *tok = strtok_r(hdr, "\t\r\n", &save);
    int seen_arm = 0, seen_blobs = 0, seen_narenas = 0, seen_reserve = 0;
    int seen_total[SC3_MAX_ARENAS] = { 0, 0, 0 };
    uint64_t blobs_total = 0, reserve = 0;
    int narenas = -1;
    while ((tok = strtok_r(NULL, "\t\r\n", &save)) != NULL) {
        char *eq = strchr(tok, '=');
        if (!eq) continue;
        *eq = '\0';
        const char *val = eq + 1;
        int ok = 1;
        if (!strcmp(tok, "arm")) { seen_arm = !strcmp(val, arm); }
        else if (!strcmp(tok, "blobs_total")) { blobs_total = parse_u64_token(val, &ok); seen_blobs = ok; }
        else if (!strcmp(tok, "arenas")) { uint64_t v = parse_u64_token(val, &ok); narenas = (ok && v <= 3) ? (int32_t)v : -1; seen_narenas = ok; }
        else if (!strncmp(tok, "arena", 5)) {
            int ai = -1;
            if (sscanf(tok, "arena%d_total", &ai) == 1 && ai >= 0 && ai < SC3_MAX_ARENAS) {
                uint64_t v = parse_u64_token(val, &ok);
                if (ok && v == want_totals[ai]) { arena_totals[ai] = v; seen_total[ai] = 1; }
            }
        }
        else if (!strcmp(tok, "header_reserve")) { reserve = parse_u64_token(val, &ok); seen_reserve = ok; }
    }
    int hdr_ok = seen_arm && seen_blobs && seen_narenas && seen_reserve
                 && blobs_total == SC3_BLOBS_TOTAL && reserve == SC3_HEADER_RESERVE
                 && narenas == want_narenas;
    for (int i = 0; i < want_narenas; i++) hdr_ok = hdr_ok && seen_total[i];
    if (!hdr_ok) {
        printf("SC3PLAN_PARSE_FAIL file=%s reason=header_mismatch arm=%s\n", path, arm);
        fclose(f);
        return -1;
    }

    int mode_counts[4] = { 0, 0, 0, 0 }; /* 628,731,670,RAW_1D */
    uint64_t pack_cursor = 0;
    uint64_t arena_cursor[SC3_MAX_ARENAS];
    for (int i = 0; i < SC3_MAX_ARENAS; i++) arena_cursor[i] = SC3_HEADER_RESERVE;
    int n = 0;
    int bad = 0;
    while (fgets(line, sizeof(line), f)) {
        if (line[0] == '#') continue;
        if (n >= SC3_NTENSORS) { bad = 1; break; }
        struct tensor *t = &tensors[n];
        memset(t, 0, sizeof(*t));
        char *fields[8];
        int nf = 0;
        char *sv = NULL;
        char *ft = strtok_r(line, "\t\r\n", &sv);
        while (ft && nf < 8) { fields[nf++] = ft; ft = strtok_r(NULL, "\t\r\n", &sv); }
        if (nf != 8) { bad = 1; break; }
        int ok1, ok2, ok3, ok4, ok5, ok6;
        uint64_t idx = parse_u64_token(fields[0], &ok1);
        uint64_t poff = parse_u64_token(fields[3], &ok2);
        uint64_t plen = parse_u64_token(fields[4], &ok3);
        uint64_t aid = parse_u64_token(fields[5], &ok4);
        uint64_t aoff = parse_u64_token(fields[6], &ok5);
        uint64_t cs = parse_u64_token(fields[7], &ok6);
        if (!(ok1 && ok2 && ok3 && ok4 && ok5 && ok6)) bad = 1;
        if (bad) break;
        snprintf(t->name, sizeof(t->name), "%s", fields[1]);
        snprintf(t->mode, sizeof(t->mode), "%s", fields[2]);
        t->pack_off = poff; t->pack_len = plen;
        t->arena_id = (uint32_t)aid; t->arena_off = aoff; t->pack_cs = cs;
        if (idx != (uint64_t)n || aid >= (uint64_t)want_narenas || plen == 0
            || (plen % 8) != 0 || poff != pack_cursor
            || poff + plen > SC3_BLOBS_TOTAL
            || aoff != arena_cursor[aid]
            || aoff + plen > want_totals[aid]) { bad = 1; break; }
        t->idx = (int32_t)idx;
        if (!strcmp(t->mode, "628")) mode_counts[0]++;
        else if (!strcmp(t->mode, "731")) mode_counts[1]++;
        else if (!strcmp(t->mode, "670")) mode_counts[2]++;
        else if (!strcmp(t->mode, "RAW_1D")) mode_counts[3]++;
        else { bad = 1; break; }
        for (int j = 0; j < n; j++)
            if (!strcmp(tensors[j].name, t->name)) { bad = 1; break; }
        if (bad) break;
        pack_cursor += plen;
        arena_cursor[aid] += plen;
        n++;
    }
    fclose(f);
    if (bad || n != SC3_NTENSORS || pack_cursor != SC3_BLOBS_TOTAL
        || mode_counts[0] != 193 || mode_counts[1] != 3
        || mode_counts[2] != 1 || mode_counts[3] != 113) {
        printf("SC3PLAN_PARSE_FAIL file=%s reason=rows_or_counts n=%d "
               "counts628=%d counts731=%d counts670=%d countsRAW=%d pack_cursor=%" PRIu64 "\n",
               path, n, mode_counts[0], mode_counts[1], mode_counts[2],
               mode_counts[3], pack_cursor);
        return -1;
    }
    for (int i = 0; i < want_narenas; i++) {
        if (arena_cursor[i] != want_totals[i]) {
            printf("SC3PLAN_PARSE_FAIL file=%s reason=arena_cursor arena=%d cursor=%" PRIu64 "\n",
                   path, i, arena_cursor[i]);
            return -1;
        }
        arena_totals[i] = want_totals[i];
    }
    *ntensors_out = n;
    *narenas_out = want_narenas;
    printf("SC3PLAN_OK arm=%s tensors=%d arenas=%d blobs=%" PRIu64 "\n",
           arm, n, want_narenas, SC3_BLOBS_TOTAL);
    fflush(stdout);
    return 0;
}

/* ---- session helpers (donor gguf2/W11 shape, default PD only) ---- */
static const char *g_so_abs = NULL;
static remote_handle64 g_handle = 0;
static int g_rpcmem_inited = 0;

static int sess_open_default(void) {
    uint32_t eff = CDSP_DOMAIN_ID;
    struct remote_rpc_control_unsigned_module um = { .domain = eff, .enable = 1 };
    int err = remote_session_control(DSPRPC_CONTROL_UNSIGNED_MODULE, (void *)&um, sizeof(um));
    printf("SC3SESSION step=unsigned_module eff=%" PRIu32 " rc=%d\n", eff, err);
    fflush(stdout);
    if (err != 0) { note_fault(err); return -1; }
    rpcmem_init();
    g_rpcmem_inited = 1;
    char uri[1024];
    snprintf(uri, sizeof(uri), "file:///%s?w11_iface_skel_handle_invoke&_modver=1.0&_dom=cdsp", g_so_abs);
    err = w11_iface_open(uri, &g_handle);
    printf("SC3SESSION step=open_default eff=%" PRIu32 " rc=%d handle=%p uri=%s\n",
           eff, err, (void *)g_handle, uri);
    fflush(stdout);
    if (err != 0) { note_fault(err); return -1; }
    return 0;
}
static int sess_ping(const char *tag) {
    uint32_t y = 0;
    int rc = w11_iface_ping(g_handle, 0x1234u, &y);
    int ok = (rc == 0 && y == (0x1234u ^ 0xE2C00000u));
    printf("SC3PING tag=%s rc=%d y=0x%x ok=%d\n", tag, rc, y, ok);
    fflush(stdout);
    if (rc != 0) note_fault(rc);
    return ok ? 0 : -1;
}

/* ---- cleanup: single path, every rc logged ---- */
static int cleanup_all(struct arena *arenas, int narenas, int expect_mapped) {
    int teardown_fail = 0;
    if (g_handle && !g_dsp_fault) {
        uint64 cnt = 0, tot = 0; int32 st = -1;
        int rc = w11_iface_stats(g_handle, &cnt, &tot, &st);
        printf("SC3CLEANUP step=stats rc=%d stage=%d count=%" PRIu64
               " total_bytes=%" PRIu64 "\n", rc, st, (uint64_t)cnt, (uint64_t)tot);
        fflush(stdout);
        if (rc != 0 || st != 0) { teardown_fail = 1; set_fail("teardown(stats)"); }
    } else if (g_handle && g_dsp_fault) {
        printf("SC3CLEANUP step=stats rc=0 stage=0 skipped=dsp_fault\n");
        fflush(stdout);
    }
    if (g_handle) {
        uint64 cnt = 0; int32 st = -1;
        int rc = w11_iface_unmap_all(g_handle, &cnt, &st);
        printf("SC3CLEANUP step=unmap_all rc=%d stage=%d count=%" PRIu64
               " expect_count=%d\n", rc, st, (uint64_t)cnt, expect_mapped);
        fflush(stdout);
        if (rc != 0 || st != 0 || cnt != (uint64)expect_mapped) {
            teardown_fail = 1; set_fail("teardown(unmap_all)");
        }
        for (int i = 0; i < narenas; i++) arenas[i].dsp_mapped = 0;
    }
    for (int i = narenas - 1; i >= 0; i--) {
        if (!arenas[i].registered) continue;
        errno = 0;
        int rc = fastrpc_munmap(arenas[i].eff, arenas[i].fd, arenas[i].base,
                                (size_t)arenas[i].size);
        printf("SC3CLEANUP step=munmap arena=%d eff=%" PRIu32 " fd=%d size=%" PRIu64
               " rc=%d errno=%d\n", i, arenas[i].eff, arenas[i].fd,
               arenas[i].size, rc, errno);
        fflush(stdout);
        if (rc == 0) arenas[i].registered = 0;
        else { teardown_fail = 1; set_fail("teardown(munmap)"); }
    }
    if (g_handle) {
        int rc = w11_iface_close(g_handle);
        printf("SC3CLEANUP step=iface_close rc=%d\n", rc);
        fflush(stdout);
        if (rc != 0) { teardown_fail = 1; set_fail("teardown(iface_close)"); }
        g_handle = 0;
    }
    for (int i = 0; i < narenas; i++) {
        if (arenas[i].base) {
            rpcmem_free(arenas[i].base);
            printf("SC3CLEANUP step=rpcmem_free arena=%d rc=0\n", i);
            fflush(stdout);
            arenas[i].base = NULL; arenas[i].fd = -1; arenas[i].registered = 0;
        }
    }
    if (g_rpcmem_inited) {
        rpcmem_deinit();
        printf("SC3CLEANUP step=rpcmem_deinit rc=0\n");
        fflush(stdout);
        g_rpcmem_inited = 0;
    }
    return teardown_fail;
}

static int g_result_tensors = 310;
static void print_result(const char *arm, int host_match, int dsp_match,
                         int full_match, int full_expect, int teardown_fail) {
    const char *verdict;
    char rung[96];
    if (g_blocked) {
        verdict = "BLOCKED";
        snprintf(rung, sizeof(rung), "%s", g_fail_rung[0] ? g_fail_rung : "preflight");
    } else if (!g_fail_rung[0] && !teardown_fail) {
        verdict = "PASS";
        snprintf(rung, sizeof(rung), "none");
    } else {
        verdict = "FAIL";
        snprintf(rung, sizeof(rung), "%s", g_fail_rung[0] ? g_fail_rung : "teardown");
    }
    printf("SC3RESULT arm=%s verdict=%s rung=%s host310_match=%d dsp310_match=%d "
           "full_match=%d full_expect=%d teardown_fail=%d dsp_fault=%d tensors=%d\n",
           arm, verdict, rung, host_match, dsp_match, full_match, full_expect,
           teardown_fail, g_dsp_fault, g_result_tensors);
    fflush(stdout);
}
static int exit_code_for_verdict(void) {
    if (g_blocked) return 2;
    if (!g_fail_rung[0]) return 0;
    return 1;
}

/* pread exactly len bytes into dst via bounce-feeding cs_out. */
static int fill_tensor(int bfd, uint8_t *dst, uint64_t src_off, uint64_t len,
                       uint8_t *bounce, cs_t *cs_out) {
    uint64_t done = 0;
    while (done < len) {
        uint64_t chunk = len - done;
        if (chunk > SC3_BOUNCE_BYTES) chunk = SC3_BOUNCE_BYTES;
        uint64_t got = 0;
        while (got < chunk) {
            ssize_t r = pread(bfd, bounce + got, (size_t)(chunk - got),
                              (off_t)(src_off + done + got));
            if (r < 0) {
                if (errno == EINTR && !g_stop) continue;
                return -1;
            }
            if (r == 0) return -1;
            got += (uint64_t)r;
        }
        memcpy(dst + done, bounce, (size_t)chunk);
        cs_feed(cs_out, bounce, (size_t)chunk);
        done += chunk;
        if (g_stop) return -2;
    }
    return 0;
}

static uint8_t pat_byte(uint32_t seed, uint64_t i) {
    uint32_t ii = (uint32_t)i;
    return (uint8_t)(seed + ii * 31u + (ii >> 8) * 17u + (ii >> 16) + (ii >> 24));
}

/* ---- real-bytes arms p1 / f3 ---- */
static int run_real_arm(const char *arm, const char *plan_path, const char *blobs_path) {
    static struct tensor tensors[SC3_NTENSORS];
    uint64_t arena_totals[SC3_MAX_ARENAS] = { 0, 0, 0 };
    int ntensors = 0, narenas = 0;
    struct arena arenas[SC3_MAX_ARENAS];
    memset(arenas, 0, sizeof(arenas));
    for (int i = 0; i < SC3_MAX_ARENAS; i++) arenas[i].fd = -1;

    if (parse_plan(plan_path, arm, tensors, &ntensors, arena_totals, &narenas) != 0) {
        g_blocked = 1; set_fail("plan_parse");
        print_result(arm, 0, 0, 0, 0, 0);
        return 2;
    }
    int bfd = open(blobs_path, O_RDONLY);
    if (bfd < 0) {
        printf("SC3BLOBS_OPEN_FAIL path=%s errno=%d\n", blobs_path, errno);
        g_blocked = 1; set_fail("blobs_open");
        print_result(arm, 0, 0, 0, 0, 0);
        return 2;
    }
    struct stat st;
    if (fstat(bfd, &st) != 0 || (uint64_t)st.st_size != SC3_BLOBS_TOTAL) {
        printf("SC3BLOBS_SIZE_FAIL path=%s size=%lld want=%" PRIu64 "\n",
               blobs_path, (long long)(st.st_size), SC3_BLOBS_TOTAL);
        close(bfd);
        g_blocked = 1; set_fail("blobs_size");
        print_result(arm, 0, 0, 0, 0, 0);
        return 2;
    }
    for (int i = 0; i < narenas; i++) {
        arenas[i].size = arena_totals[i];
        arenas[i].slot = (uint32_t)i;
        arenas[i].eff = CDSP_DOMAIN_ID;
    }
    int full_expect = 2 * narenas;
    int host_match = 0, dsp_match = 0, full_match = 0;
    int mapped_count = 0;

    if (sess_open_default() != 0) {
        set_fail("session");
        int tf = cleanup_all(arenas, narenas, 0);
        print_result(arm, 0, 0, 0, full_expect, tf);
        close(bfd);
        return exit_code_for_verdict();
    }
    if (sess_ping("initial") != 0) set_fail("session");

    /* alloc all arenas (memgate on remaining bytes), fill later */
    for (int a = 0; a < narenas && !g_fail_rung[0] && !g_stop; a++) {
        uint64_t remaining = 0;
        for (int j = a; j < narenas; j++) remaining += arena_totals[j];
        if (check_size_host(arena_totals[a]) != 0) {
            if (a == 0) { g_blocked = 1; set_fail("alloc_size_refused"); }
            else set_fail("alloc");
            break;
        }
        if (memgate(remaining, "pre_alloc", (uint64_t)a) != 0) {
            if (a == 0) { g_blocked = 1; set_fail("memgate"); }
            else set_fail("alloc");
            break;
        }
        errno = 0;
        arenas[a].base = rpcmem_alloc2(RPCMEM_HEAP_ID_SYSTEM, RPCMEM_DEFAULT_FLAGS,
                                       (size_t)arena_totals[a]);
        printf("SC3ALLOC arena=%d size=%" PRIu64 " base=%p errno=%d\n",
               a, arena_totals[a], arenas[a].base, errno);
        fflush(stdout);
        if (!arenas[a].base) { set_fail("alloc"); break; }
        if (memgate_post((uint64_t)a) != 0) { set_fail("alloc"); break; }
        arenas[a].fd = rpcmem_to_fd(arenas[a].base);
        printf("SC3ALLOC arena=%d fd=%d errno=%d\n", a, arenas[a].fd, errno);
        fflush(stdout);
        if (arenas[a].fd < 0) { set_fail("alloc"); break; }
    }
    if (g_stop && !g_fail_rung[0]) set_fail("signal");

    uint8_t *bounce = malloc((size_t)SC3_BOUNCE_BYTES);
    if (!bounce) set_fail("fill");

    /* fill before registration */
    if (!g_fail_rung[0]) {
        for (int a = 0; a < narenas; a++)
            memset(arenas[a].base, 0, (size_t)SC3_HEADER_RESERVE);
        for (int i = 0; i < ntensors && !g_stop; i++) {
            struct tensor *t = &tensors[i];
            cs_t cs; cs_init(&cs);
            uint8_t *dst = (uint8_t *)arenas[t->arena_id].base + t->arena_off;
            if (fill_tensor(bfd, dst, t->pack_off, t->pack_len, bounce, &cs) != 0) {
                printf("SC3FILL_FAIL idx=%d name=%s\n", t->idx, t->name);
                set_fail("fill");
                break;
            }
            t->stream_cs = cs_finalize(&cs);
        }
        if (g_stop && !g_fail_rung[0]) set_fail("signal");
    }

    /* host re-read checksums before hostmap */
    if (!g_fail_rung[0]) {
        for (int i = 0; i < ntensors; i++) {
            struct tensor *t = &tensors[i];
            const uint8_t *src = (const uint8_t *)arenas[t->arena_id].base + t->arena_off;
            t->host_cs = cs_of_buffer(src, t->pack_len);
            int match = (t->stream_cs == t->host_cs && t->host_cs == t->pack_cs) ? 1 : 0;
            host_match += match;
            printf("SC3HOST310 idx=%d name=%s arena=%" PRIu32 " off=%" PRIu64
                   " len=%" PRIu64 " stream_cs=0x%016" PRIx64 " host_cs=0x%016" PRIx64
                   " pack_cs=0x%016" PRIx64 " match=%d\n",
                   t->idx, t->name, t->arena_id, t->arena_off, t->pack_len,
                   t->stream_cs, t->host_cs, t->pack_cs, match);
            fflush(stdout);
            if (!match) set_fail("fill");
        }
    }
    if (!g_fail_rung[0]) {
        for (int a = 0; a < narenas; a++) {
            arenas[a].host_full_cs = cs_of_buffer((const uint8_t *)arenas[a].base,
                                                  arenas[a].size);
            printf("SC3HOSTFULL arena=%d size=%" PRIu64 " host_cs=0x%016" PRIx64 "\n",
                   a, arenas[a].size, arenas[a].host_full_cs);
            fflush(stdout);
        }
    }

    /* host registration: one flag, DELAYED normal, no ladder */
    if (!g_fail_rung[0]) {
        for (int a = 0; a < narenas; a++) {
            errno = 0;
            int rc = fastrpc_mmap(arenas[a].eff, arenas[a].fd, arenas[a].base, 0,
                                  (size_t)arenas[a].size, FASTRPC_MAP_FD_DELAYED);
            printf("SC3HOSTMAP arena=%d eff=%" PRIu32 " fd=%d size=%" PRIu64
                   " flags=DELAYED(%d) rc=%d errno=%d\n",
                   a, arenas[a].eff, arenas[a].fd, arenas[a].size,
                   (int32_t)FASTRPC_MAP_FD_DELAYED, rc, errno);
            fflush(stdout);
            if (rc == 0) arenas[a].registered = 1;
            else { set_fail("hostmap"); break; }
        }
    }

    /* DSP acquisition mode 0 per arena, then fd_info + VA class */
    if (!g_fail_rung[0]) {
        for (int a = 0; a < narenas; a++) {
            uint64 va = 0; int32 api = -1, stage = -1;
            int rc = w11_iface_map_slot(g_handle, arenas[a].slot,
                                        (uint32_t)arenas[a].fd, arenas[a].size, 0, 0,
                                        &va, &api, &stage);
            printf("SC3DSPMAP arena=%d slot=%" PRIu32 " fd=%d size=%" PRIu64
                   " mode=0 rc=%d api_rc=%d stage=%d va=0x%" PRIx64 "\n",
                   a, arenas[a].slot, arenas[a].fd, arenas[a].size, rc, api, stage, (uint64_t)va);
            fflush(stdout);
            note_fault(rc);
            if (rc == 0 && stage == 0 && api == 0 && va != 0) {
                arenas[a].dsp_mapped = 1;
                arenas[a].va = va;
                mapped_count++;
                g_any_mapped = 1;
            } else { set_fail("dspmap"); break; }
            if (va >= 0x100000000ULL) { set_fail("vaclass"); break; }
        }
    }
    if (!g_fail_rung[0]) {
        for (int a = 0; a < narenas; a++) {
            uint64 va2 = 0, len2 = 0; int32 fl = -1, arc = -1, st2 = -1;
            int rc = w11_iface_fd_info(g_handle, arenas[a].slot, &va2, &len2, &fl, &arc, &st2);
            printf("SC3FDINFO phase=initial arena=%d slot=%" PRIu32 " rc=%d stage=%d"
                   " api_rc=%d va=0x%" PRIx64 " len=%" PRIu64 " flags=%d\n",
                   a, arenas[a].slot, rc, st2, arc, (uint64_t)va2, (uint64_t)len2, fl);
            fflush(stdout);
            note_fault(rc);
            if (rc != 0 || st2 != 0 || arc != 0 || va2 != arenas[a].va
                || len2 != arenas[a].size) { set_fail("fdinfo"); break; }
            if (va2 >= 0x100000000ULL) { set_fail("vaclass"); break; }
        }
    }
    if (!g_fail_rung[0]) {
        int disjoint_ok = 1;
        for (int i = 0; i < narenas; i++)
            for (int j = i + 1; j < narenas; j++) {
                uint64_t i_end = arenas[i].va + arenas[i].size;
                uint64_t j_end = arenas[j].va + arenas[j].size;
                if (!(i_end <= arenas[j].va || j_end <= arenas[i].va) || i_end < arenas[i].va || j_end < arenas[j].va)
                    disjoint_ok = 0;
            }
        printf("SC3VA_DISJOINT arenas=%d ok=%d\n", narenas, disjoint_ok);
        fflush(stdout);
        if (!disjoint_ok) set_fail("vaclass");
    }

    /* DSP proof: all 310 tensors */
    if (!g_fail_rung[0]) {
        for (int i = 0; i < ntensors && !g_stop; i++) {
            struct tensor *t = &tensors[i];
            uint64 csd = 0, tk = 0; int32 stage = -1;
            int rc = w11_iface_dma_sum(g_handle, t->arena_id, t->arena_off,
                                       t->pack_len, &csd, &tk, &stage);
            note_fault(rc);
            int match = (rc == 0 && stage == 0 && csd == t->host_cs
                         && csd == t->pack_cs) ? 1 : 0;
            dsp_match += match;
            printf("SC3DSP310 idx=%d name=%s arena=%" PRIu32 " off=%" PRIu64
                   " len=%" PRIu64 " dsp_cs=0x%016" PRIx64 " host_cs=0x%016" PRIx64
                   " pack_cs=0x%016" PRIx64 " rc=%d stage=%d ticks_us=%" PRIu64
                   " match=%d\n", t->idx, t->name, t->arena_id, t->arena_off,
                   t->pack_len, (uint64_t)csd, t->host_cs, t->pack_cs, rc, stage, (uint64_t)tk, match);
            fflush(stdout);
            if (!match) {
                char buf[64];
                snprintf(buf, sizeof(buf), "dsp310(idx=%d)", t->idx);
                set_fail(buf);
                break;
            }
            if (g_dsp_fault) break;
        }
        if (g_stop && !g_fail_rung[0]) set_fail("signal");
    }

    /* full-arena passes x2 separated by ping; then VA re-check */
    if (!g_fail_rung[0]) {
        for (int pass = 1; pass <= 2 && !g_fail_rung[0] && !g_stop; pass++) {
            if (pass == 2 && sess_ping("between_full_passes") != 0) {
                set_fail("full");
                break;
            }
            for (int a = 0; a < narenas; a++) {
                uint64 csd = 0, tk = 0; int32 stage = -1;
                int rc = w11_iface_dma_sum(g_handle, arenas[a].slot, 0, arenas[a].size,
                                           &csd, &tk, &stage);
                note_fault(rc);
                int match = (rc == 0 && stage == 0 && csd == arenas[a].host_full_cs) ? 1 : 0;
                full_match += match;
                printf("SC3FULL arena=%d pass=%d slot=%" PRIu32 " off=0 len=%" PRIu64
                       " dsp_cs=0x%016" PRIx64 " host_cs=0x%016" PRIx64
                       " rc=%d stage=%d ticks_us=%" PRIu64 " match=%d\n",
                       a, pass, arenas[a].slot, arenas[a].size, (uint64_t)csd,
                       arenas[a].host_full_cs, rc, stage, (uint64_t)tk, match);
                fflush(stdout);
                if (!match) { set_fail("full"); break; }
                if (g_dsp_fault) break;
            }
        }
    }
    if (!g_fail_rung[0]) {
        for (int a = 0; a < narenas; a++) {
            uint64 va2 = 0, len2 = 0; int32 fl = -1, arc = -1, st2 = -1;
            int rc = w11_iface_fd_info(g_handle, arenas[a].slot, &va2, &len2, &fl, &arc, &st2);
            printf("SC3FDINFO phase=after_full arena=%d slot=%" PRIu32 " rc=%d stage=%d"
                   " api_rc=%d va=0x%" PRIx64 " len=%" PRIu64 " flags=%d\n",
                   a, arenas[a].slot, rc, st2, arc, (uint64_t)va2, (uint64_t)len2, fl);
            fflush(stdout);
            note_fault(rc);
            if (rc != 0 || st2 != 0 || arc != 0 || va2 != arenas[a].va
                || len2 != arenas[a].size) { set_fail("fdinfo"); break; }
        }
    }
    if (!g_fail_rung[0]
        && (host_match != SC3_NTENSORS || dsp_match != SC3_NTENSORS
            || full_match != full_expect))
        set_fail("dsp310(incomplete)");

    free(bounce);
    close(bfd);
    int tf = cleanup_all(arenas, narenas, mapped_count);
    print_result(arm, host_match, dsp_match, full_match, full_expect, tf);
    return exit_code_for_verdict();
}

/* ---- patterned negative arms (64 MiB, neg-only branches) ---- */
static int neg_setup(struct arena *a, uint32_t seed) {
    memset(a, 0, sizeof(*a));
    a->fd = -1; a->size = SC3_NEG_BYTES; a->slot = 0; a->eff = CDSP_DOMAIN_ID;
    if (memgate(SC3_NEG_BYTES, "pre_alloc_neg", 0) != 0) {
        g_blocked = 1; set_fail("memgate");
        return -1;
    }
    a->base = rpcmem_alloc2(RPCMEM_HEAP_ID_SYSTEM, RPCMEM_DEFAULT_FLAGS,
                            (size_t)SC3_NEG_BYTES);
    printf("SC3ALLOC arena=0 size=%" PRIu64 " base=%p errno=%d neg_pattern=1\n",
           SC3_NEG_BYTES, a->base, errno);
    fflush(stdout);
    if (!a->base) { set_fail("alloc"); return -1; }
    if (memgate_post(0) != 0) { set_fail("alloc"); return -1; }
    a->fd = rpcmem_to_fd(a->base);
    printf("SC3ALLOC arena=0 fd=%d errno=%d neg_pattern=1\n", a->fd, errno);
    fflush(stdout);
    if (a->fd < 0) { set_fail("alloc"); return -1; }
    uint8_t *p = (uint8_t *)a->base;
    for (uint64_t i = 0; i < SC3_NEG_BYTES; i++) p[i] = pat_byte(seed, i);
    return 0;
}

static int run_neg_arm(const char *arm, uint64_t flip_off) {
    g_result_tensors = 1;
    struct arena a;
    memset(&a, 0, sizeof(a));
    a.fd = -1;
    int mapped_count = 0;
    int host_match = 0, full_match = 0;

    if (sess_open_default() != 0) {
        set_fail("session");
        int tf = cleanup_all(&a, 1, 0);
        print_result(arm, 0, 0, 0, 0, tf);
        return exit_code_for_verdict();
    }
    if (sess_ping("neg_initial") != 0) set_fail("session");

    if (!g_fail_rung[0] && neg_setup(&a, 7u) != 0) {
        /* neg_setup already set alloc/memgate state */
    }
    uint64_t orig_cs = 0;
    if (!g_fail_rung[0]) {
        a.host_full_cs = cs_of_buffer((const uint8_t *)a.base, SC3_NEG_BYTES);
        orig_cs = a.host_full_cs;
        host_match = 1;
        printf("SC3HOST310 idx=0 name=neg_pattern arena=0 off=0 len=%" PRIu64
               " stream_cs=0x%016" PRIx64 " host_cs=0x%016" PRIx64
               " pack_cs=0x%016" PRIx64 " match=1 neg=1\n",
               SC3_NEG_BYTES, orig_cs, orig_cs, orig_cs);
        fflush(stdout);
    }

    if (!strcmp(arm, "neg-dn2") && !g_fail_rung[0]) {
        if (flip_off >= SC3_NEG_BYTES) flip_off = SC3_NEG_BYTES - 1;
        uint8_t *p = (uint8_t *)a.base;
        uint8_t oldb = p[flip_off];
        p[flip_off] = (uint8_t)(oldb ^ 0xFFu);
        uint64_t flipped_cs = cs_of_buffer((const uint8_t *)a.base, SC3_NEG_BYTES);
        printf("SC3NEGFLIP arm=%s off=%" PRIu64 " old=0x%02x new=0x%02x"
               " orig_cs=0x%016" PRIx64 " flipped_host_cs=0x%016" PRIx64 "\n",
               arm, flip_off, oldb, p[flip_off], orig_cs, flipped_cs);
        fflush(stdout);
    }

    /* NEG-ONLY DN1 begin: the sole extended-flag branch in this file.
       Host registers DELAYED_EXTENDED while DSP mode 0 is tried;
       the proven pairing matrix says the DSP map must fail and the
       runner must record FAIL. This is never a pass candidate. */
    int host_flags = FASTRPC_MAP_FD_DELAYED;
    const char *host_flags_name = "DELAYED";
    if (!strcmp(arm, "neg-dn1")) {
        host_flags = FASTRPC_MAP_FD_DELAYED_EXTENDED;
        host_flags_name = "DELAYED_EXTENDED";
    }
    /* NEG-ONLY DN1 end. */
    if (!g_fail_rung[0]) {
        errno = 0;
        int rc = fastrpc_mmap(a.eff, a.fd, a.base, 0, (size_t)a.size, host_flags);
        printf("SC3HOSTMAP arena=0 eff=%" PRIu32 " fd=%d size=%" PRIu64
               " flags=%s(%d) rc=%d errno=%d neg=%s\n",
               a.eff, a.fd, a.size, host_flags_name, host_flags, rc, errno, arm);
        fflush(stdout);
        if (rc == 0) a.registered = 1;
        else set_fail("hostmap");
    }

    if (!g_fail_rung[0]) {
        uint64 va = 0; int32 api = -1, stage = -1;
        int rc = w11_iface_map_slot(g_handle, 0, (uint32_t)a.fd, a.size, 0, 0,
                                    &va, &api, &stage);
        printf("SC3DSPMAP arena=0 slot=0 fd=%d size=%" PRIu64 " mode=0 rc=%d"
               " api_rc=%d stage=%d va=0x%" PRIx64 " neg=%s\n",
               a.fd, a.size, rc, api, stage, (uint64_t)va, arm);
        fflush(stdout);
        note_fault(rc);
        if (rc == 0 && stage == 0 && api == 0 && va != 0) {
            a.dsp_mapped = 1; a.va = va; mapped_count = 1; g_any_mapped = 1;
            if (va >= 0x100000000ULL) set_fail("vaclass");
        } else {
            set_fail("dspmap");
        }
    }

    if (!g_fail_rung[0] && !strcmp(arm, "neg-dn2")) {
        uint64 csd = 0, tk = 0; int32 stage = -1;
        int rc = w11_iface_dma_sum(g_handle, 0, 0, SC3_NEG_BYTES, &csd, &tk, &stage);
        note_fault(rc);
        int match = (rc == 0 && stage == 0 && csd == orig_cs) ? 1 : 0;
        full_match = match;
        printf("SC3DSP310 idx=0 name=neg_pattern arena=0 off=0 len=%" PRIu64
               " dsp_cs=0x%016" PRIx64 " host_cs=0x%016" PRIx64
               " pack_cs=0x%016" PRIx64 " rc=%d stage=%d ticks_us=%" PRIu64
               " match=%d neg=1\n", SC3_NEG_BYTES, (uint64_t)csd, orig_cs, orig_cs,
               rc, stage, (uint64_t)tk, match);
        fflush(stdout);
        if (!match) set_fail("dsp310(idx=0)");
    }

    if (!g_fail_rung[0] && !strcmp(arm, "neg-dn3")) {
        uint64 csd = 0, tk = 0; int32 stage = -1;
        int rc = w11_iface_dma_sum(g_handle, 0, SC3_NEG_BYTES, 1, &csd, &tk, &stage);
        printf("SC3NEG_OOB rc=%d stage=%d expect_stage=77 csd=0x%" PRIx64 "\n",
               rc, stage, (uint64_t)csd);
        fflush(stdout);
        note_fault(rc);
        int stage1 = stage;
        csd = 0; tk = 0; stage = -1;
        rc = w11_iface_dma_sum(g_handle, 1, 0, 1, &csd, &tk, &stage);
        printf("SC3NEG_INACTIVE rc=%d stage=%d expect_stage=8 csd=0x%" PRIx64 "\n",
               rc, stage, (uint64_t)csd);
        fflush(stdout);
        note_fault(rc);
        if (stage1 != 77 || stage != 8) set_fail("neg_unexpected_stage");
        else set_fail("neg_oob_expected");
    }

    if (!g_fail_rung[0] && !strcmp(arm, "neg-dn4")) {
        uint64 va = 0; int32 api = -1, stage = -1;
        int rc = w11_iface_map_slot(g_handle, 0, (uint32_t)a.fd, a.size, 0, 0,
                                    &va, &api, &stage);
        printf("SC3NEG_DOUBLEMAP rc=%d api_rc=%d stage=%d expect_stage=9 va=0x%" PRIx64 "\n",
               rc, api, stage, (uint64_t)va);
        fflush(stdout);
        note_fault(rc);
        if (stage != 9) set_fail("neg_unexpected_stage");
        else set_fail("neg_doublemap_expected");
    }

    if (!strcmp(arm, "neg-dn1") && !g_fail_rung[0]) {
        /* Extended host registration paired with mode 0 unexpectedly
           mapped: fall through to FAIL via a full-pattern check so
           an unexpected PASS here is visible to the runner. */
        uint64 csd = 0, tk = 0; int32 stage = -1;
        int rc = w11_iface_dma_sum(g_handle, 0, 0, SC3_NEG_BYTES, &csd, &tk, &stage);
        int match = (rc == 0 && stage == 0 && csd == orig_cs) ? 1 : 0;
        printf("SC3FULL arena=0 pass=1 slot=0 off=0 len=%" PRIu64 " dsp_cs=0x%016" PRIx64
               " host_cs=0x%016" PRIx64 " rc=%d stage=%d ticks_us=%" PRIu64
               " match=%d neg=1\n", SC3_NEG_BYTES, (uint64_t)csd, orig_cs, rc, stage, (uint64_t)tk, match);
        fflush(stdout);
        full_match = match;
        /* Deliberately no set_fail on match: if DN1 passes DSP map
           and checksum, print_result will say PASS and the runner
           must STOP (verdict logic trap). */
    }

    int tf = cleanup_all(&a, 1, mapped_count);
    /* For neg arms, dsp_match mirrors the single pattern check. */
    int dsp_match = (!strcmp(arm, "neg-dn2") || !strcmp(arm, "neg-dn1")) ? full_match : 0;
    print_result(arm, host_match, dsp_match, full_match,
                 (!strcmp(arm, "neg-dn2") || !strcmp(arm, "neg-dn1")) ? 1 : 0, tf);
    return exit_code_for_verdict();
}

static void usage(const char *argv0) {
    fprintf(stderr,
        "usage:\n"
        "  %s <abs-dsp-so> --arm p1|f3 --plan F --blobs F [--meminfo-file F]\n"
        "  %s <abs-dsp-so> --arm neg-dn1|neg-dn2|neg-dn3|neg-dn4 [--neg-flip-offset N] [--meminfo-file F]\n"
        "  %s --check-size N\n"
        "  %s --neg-memgate --need N [--meminfo-file F]\n", argv0, argv0, argv0, argv0);
}

int main(int argc, char **argv) {
    signal(SIGINT, on_signal);
    signal(SIGTERM, on_signal);

    if (argc >= 3 && !strcmp(argv[1], "--check-size")) {
        int ok; uint64_t v = parse_u64_token(argv[2], &ok);
        if (!ok) { usage(argv[0]); return 2; }
        return check_size_host(v);
    }
    if (argc >= 2 && !strcmp(argv[1], "--neg-memgate")) {
        uint64_t need = 0; int have_need = 0;
        for (int i = 2; i < argc; i++) {
            if (!strcmp(argv[i], "--meminfo-file") && i + 1 < argc) g_meminfo_file = argv[++i];
            else if (!strcmp(argv[i], "--need") && i + 1 < argc) {
                int ok; need = parse_u64_token(argv[++i], &ok); have_need = ok;
            } else { usage(argv[0]); return 2; }
        }
        if (!have_need) { usage(argv[0]); return 2; }
        int rc = memgate(need, "neg_memgate", 0);
        printf("SC3NEG_MEMGATE need=%" PRIu64 " verdict=%s\n", need,
               rc == 0 ? "OK" : "REFUSED");
        return rc == 0 ? 0 : 2;
    }

    if (argc < 2 || argv[1][0] != '/') { usage(argv[0]); return 2; }
    g_so_abs = argv[1];

    const char *arm = NULL, *plan = NULL, *blobs = NULL;
    uint64_t flip_off = 12345;
    for (int i = 2; i < argc; i++) {
        if (!strcmp(argv[i], "--arm") && i + 1 < argc) arm = argv[++i];
        else if (!strcmp(argv[i], "--plan") && i + 1 < argc) plan = argv[++i];
        else if (!strcmp(argv[i], "--blobs") && i + 1 < argc) blobs = argv[++i];
        else if (!strcmp(argv[i], "--meminfo-file") && i + 1 < argc) g_meminfo_file = argv[++i];
        else if (!strcmp(argv[i], "--neg-flip-offset") && i + 1 < argc) {
            int ok; flip_off = parse_u64_token(argv[++i], &ok);
            if (!ok) { usage(argv[0]); return 2; }
        }
        else if (!strcmp(argv[i], "--check-size") && i + 1 < argc) {
            int ok; uint64_t v = parse_u64_token(argv[++i], &ok);
            if (!ok) { usage(argv[0]); return 2; }
            return check_size_host(v);
        }
        else { usage(argv[0]); return 2; }
    }
    if (!arm) { usage(argv[0]); return 2; }

    if (!strcmp(arm, "p1") || !strcmp(arm, "f3")) {
        if (!plan || !blobs) { usage(argv[0]); return 2; }
        return run_real_arm(arm, plan, blobs);
    }
    if (!strncmp(arm, "neg-", 4)) {
        if (strcmp(arm, "neg-dn1") && strcmp(arm, "neg-dn2")
            && strcmp(arm, "neg-dn3") && strcmp(arm, "neg-dn4")) {
            usage(argv[0]); return 2;
        }
        return run_neg_arm(arm, flip_off);
    }
    usage(argv[0]);
    return 2;
}
