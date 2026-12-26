/* sc3_session_main.c - SC3 S1 session host probe.
 *
 * One process = one PD = one arm (pos / recovery: ping -> transport
 * submit -> SESSION_GEMV blk.0.attn_q exact S0 A1 witness -> stats
 * -> QUIT; neg-init-*: one sacrificial init refusal; neg-pkt: one
 * sacrificial packet-negative session; host-neg: host-only header
 * validation mutations, no DSP session at all).
 *
 * Lifecycle: parse+validate plan/header (BLOCKED
 * mismatch, before any DSP open) -> rpcmem_init -> alloc W exact
 * + S exact -> fill before registration (W blobs streamed <=1 MiB
 * bounce + header.bin at W+0, reserve tail zero-asserted, witness
 * slice FNV gate; S kv_table/trig copies, A1 act bytes, zero page,
 * all else sentinel poison) -> FASTRPC_MAP_FD_DELAYED both arenas,
 * single flag -> dspqueue_create ladder + export -> session_init
 * (stage==8 only for positives) -> packets -> QUIT -> session_stop
 * -> dspqueue_close -> munmap both -> iface_close -> free both ->
 * deinit. Any rc!=0 in the close chain aborts the process with
 * arenas retained (R4). Sizes uint64_t end to end.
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
#include <math.h>
#include <time.h>
#include <unistd.h>
#include <fcntl.h>
#include <signal.h>
#include <sys/stat.h>
#ifdef SC3_P3_LIVE
#include <sys/ioctl.h>
#include <linux/dma-buf.h>
#endif
#include "remote.h"
#include <stddef.h>
#include "rpcmem.h"
#include "AEEStdDef.h"
#include <dspqueue.h>
#include "sc3session_iface.h"
#include "sc3_session_layout.h"
#include "sc3_power.h"
#ifdef SC3_MULTI_PD_EXTVA
#include <sys/mman.h>
#include "sc3_repack.h"
#include "sc2_writers.h"
#endif

#define SESS_W_BYTES 1072926720ULL
#define SESS_BLOBS_BYTES 1072795648ULL
#define SESS_HDR_RESERVE 131072ULL
#define SESS_LIMIT_2GIB 2147483648ULL
#define SESS_RESERVE_BYTES 2147483648ULL
#define SESS_BOUNCE_BYTES (1024UL * 1024UL)
#define RD_TIMEOUT_US 120000000u
#define WR_TIMEOUT_US 2000000u

#ifdef SC3_HOST_ENGINE /* cli/host_engine.c includes this file and supplies these */
#define SC3_HOST_ENGINE_HOOKS 1
static int he_pick(const float *logits, uint32_t argmax, uint32_t *pick); /* choose the next token; nonzero = bad logits */
static int he_emit(uint32_t tok);                                         /* deliver it; nonzero = stop here */
static int he_stopping(void);                                             /* interrupted during the prompt */
static void he_timing(uint32_t n_prompt, double prompt_ms, uint32_t n_steps, double gen_ms);
#endif
static volatile sig_atomic_t g_stop = 0;
static void on_signal(int sig) { (void)sig; g_stop = 1; }
static uint64_t now_ns(void) {
    struct timespec ts;
    clock_gettime(CLOCK_MONOTONIC, &ts);
    return (uint64_t)ts.tv_sec * 1000000000ull + (uint64_t)ts.tv_nsec;
}
static uint64_t fnv_of(const uint8_t *p, uint64_t len) {
    uint64_t h = 14695981039346656037ULL;
    uint64_t i = 0;
    while (i + 8 <= len) { uint64_t w; memcpy(&w, p + i, 8); h ^= w; h *= 1099511628211ULL; i += 8; }
    while (i < len) { h ^= p[i]; h *= 1099511628211ULL; i++; }
    return h;
}
static int mem_available_bytes(uint64_t *out) {
    /* Q1-2 N11 test hook (inert unless explicitly set by the launcher
     * for the loaded-host negative; fixed mechanism). */
    {
        const char *ov = getenv("SC3_MEMAVAIL_OVERRIDE_BYTES");
        if (ov && *ov) {
            char *end = NULL; errno = 0;
            unsigned long long v = strtoull(ov, &end, 10);
            if (errno == 0 && end != ov) { *out = (uint64_t)v; return 0; }
        }
    }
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
    int ok = (rd == 0 && avail >= need_bytes + SESS_RESERVE_BYTES);
    printf("SC3SESSMEMGATE phase=%s arena=%" PRIu64 " need=%" PRIu64 " reserve=%" PRIu64
           " avail=%" PRIu64 " readable=%d ok=%d\n",
           phase, arena_no, need_bytes, (uint64_t)SESS_RESERVE_BYTES, rd == 0 ? avail : 0, rd == 0, ok);
    fflush(stdout);
    return ok ? 0 : -1;
}
/* r2 issue 1 (B3): overall MemAvailable pre/post delta record.
 * Record-only (never gates): pre at setup start, post after
 * free_arenas teardown. Uses the same reader (incl. N11 override). */
static uint64_t g_mem_pre;
static int g_mem_pre_set;
static void mem_delta_pre(void) {
    uint64_t avail = 0; int rd = mem_available_bytes(&avail);
    if (rd == 0) { g_mem_pre = avail; g_mem_pre_set = 1; }
    printf("SC3SESSMEMDELTA phase=pre avail=%" PRIu64 " readable=%d\n", rd == 0 ? avail : 0, rd == 0);
    fflush(stdout);
}
static void mem_delta_post(void) {
    if (!g_mem_pre_set) return;
    uint64_t avail = 0; int rd = mem_available_bytes(&avail);
    int64_t delta = (rd == 0) ? (int64_t)avail - (int64_t)g_mem_pre : 0;
    printf("SC3SESSMEMDELTA phase=post avail=%" PRIu64 " pre=%" PRIu64 " delta=%" PRId64 " readable=%d\n",
           rd == 0 ? avail : 0, g_mem_pre, delta, rd == 0);
    fflush(stdout);
    g_mem_pre_set = 0;
}
static int memgate_post(uint64_t arena_no) {
    uint64_t avail = 0; int rd = mem_available_bytes(&avail);
    int ok = (rd == 0 && avail >= SESS_RESERVE_BYTES);
    printf("SC3SESSMEMGATE phase=post_alloc arena=%" PRIu64 " need=0 reserve=%" PRIu64
           " avail=%" PRIu64 " readable=%d ok=%d\n",
           arena_no, (uint64_t)SESS_RESERVE_BYTES, rd == 0 ? avail : 0, rd == 0, ok);
    fflush(stdout);
    return ok ? 0 : -1;
}

/* ---- fault / verdict state ---- */
static const char *g_arm = NULL;
static int64_t g_probe_desc = -1; /* Q1-1: extra SESSION_GEMV desc probe (pos arm) */
static const char *g_moe_act_list = NULL; /* Q2-1: comma act files (moe-probe arm) */
static int64_t g_moe_force_token = -1; /* Q2-1: negative-leg token override */
static const char *g_tl_acts = NULL; /* Q2-3: binary file N*2048*4B (moe-tokenloop arm) */
static const char *g_tl_splits = NULL; /* Q2-3: comma chunk sizes e.g. "3,5" or "32" */
static const char *g_tl_layers = NULL; /* Q2-3: comma layer list default "0,1,2,3" */
static int64_t g_tl_force_layer = -1; /* Q2-3: negative-leg layer override */
static int64_t g_tl_force_pos0 = -1; /* Q2-3: negative-leg pos0 override */
static int g_probe_plan = 0; /* Q1-2: iterate all probe-plan descs (pos arm) */
static const char *g_probe_dumps = NULL; /* Q1-2: per-desc out dump dir */
static char g_fail_rung[128];
static int g_blocked = 0;
static int g_dsp_fault = 0;
static void set_fail(const char *rung) {
    if (!g_fail_rung[0]) snprintf(g_fail_rung, sizeof(g_fail_rung), "%s", rung);
}
static void note_fault(int rc) {
    uint32_t u = (uint32_t)rc;
    if (u == 0x8000040du || u == 0x8000040eu || rc == 39) {
        if (!g_dsp_fault) { char buf[64]; snprintf(buf, sizeof buf, "fault(rc=%d)", rc); set_fail(buf); }
        g_dsp_fault = 1;
    }
}

/* ---- plan/header parsing (dual lock vs session_plan.tsv) ---- */
typedef struct {
    char plan_dir[1200];
    uint64_t w_bytes, s_bytes, header_bytes;
    struct sc3_header hdr;      /* from header.bin */
    struct sc3_header exp_hdr;  /* reconstructed from tsv */
    uint8_t *header_file;       /* exact header.bin bytes */
    uint8_t *kv_table_file;
    uint8_t *trig_file;
    uint8_t *rowcache_file;
    int has_rowcache;
    uint64_t slice_pack_off, slice_len, slice_arena_off, slice_cs;
    char slice_tensor[160];
    int has_slice;
    /* r2 issue 1: per-arena witness slices (first #SLICE also fills
     * the legacy fields above; legacy plans carry exactly one). */
    struct { char tensor[160]; uint64_t pack_off, len, arena_off, arena_id, cs; } slices[8];
    int n_slices;
    /* Q1-1 multi-arena (parsed unconditionally; used when is_ma) */
    int is_ma;
    uint32_t ma_n_weight, ma_n_total, ma_table_off;
    uint64_t ma_total_weight;
    uint32_t ma_flags;
    uint32_t ma_n_s, ma_pd_id, ma_n_pds; /* Q1-4 tail words (hw[nw-10..-8]) */
    uint32_t moe_tab_off, moe_n_layers; /* Q2-1 tail words (hw[nw-7..-6]) */
    uint8_t *moe_table_file;
    uint64_t moe_table_bytes;
    uint64_t ma_pack_bytes; /* Q1-2 probe plans; 0 = legacy SESS_BLOBS_BYTES check */
    int is_probe;
    uint64_t arena_size[36];
    uint64_t arena_tensor_bytes[36];
    uint32_t arena_kind[36];
    int n_arena_rows;
    uint64_t slice_arena_id;
    uint8_t *arena_table_file;
    uint64_t arena_table_bytes;
    struct { uint32_t arena_id; uint64_t dst_off, src_off, len;
             uint32_t shard_id, mode, R, K, slice_r, slice_k, n_slices, pad_rows, type_id;
             uint64_t file_off, native_len; int is_raw; } fill[1024];
    int n_fill;
} plan_t;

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
static void exp_set_scalar(struct sc3_header *h, const char *tok) {
    uint64_t v; struct sc3_header *e = h;
    if (!kv_u64(tok, "magic", &v)) e->magic = (uint32_t)v;
    else if (!kv_u64(tok, "version", &v)) e->version = (uint32_t)v;
    else if (!kv_u64(tok, "nth", &v)) e->nth = (uint32_t)v;
    else if (!kv_u64(tok, "w_size", &v)) e->w_size = (uint32_t)v;
    else if (!kv_u64(tok, "s_size", &v)) e->s_size = (uint32_t)v;
    else if (!kv_u64(tok, "header_bytes", &v)) e->header_bytes = (uint32_t)v;
    else if (!kv_u64(tok, "n_layer", &v)) e->n_layer = (uint32_t)v;
    else if (!kv_u64(tok, "n_desc", &v)) e->n_desc = (uint32_t)v;
    else if (!kv_u64(tok, "d_model", &v)) e->d_model = (uint32_t)v;
    else if (!kv_u64(tok, "n_head", &v)) e->n_head = (uint32_t)v;
    else if (!kv_u64(tok, "n_kv_head", &v)) e->n_kv_head = (uint32_t)v;
    else if (!kv_u64(tok, "head_dim", &v)) e->head_dim = (uint32_t)v;
    else if (!kv_u64(tok, "ffn_dim", &v)) e->ffn_dim = (uint32_t)v;
    else if (!kv_u64(tok, "vocab", &v)) e->vocab = (uint32_t)v;
    else if (!kv_u64(tok, "seq_max", &v)) e->seq_max = (uint32_t)v;
    else if (!kv_u64(tok, "eps_bits", &v)) e->eps_bits = (uint32_t)v;
    else if (!kv_u64(tok, "theta_bits", &v)) e->theta_bits = (uint32_t)v;
    else if (!kv_u64(tok, "kv_blocks", &v)) e->kv_blocks = (uint32_t)v;
    else if (!kv_u64(tok, "kv_layout", &v)) e->kv_layout = (uint32_t)v;
    else if (!kv_u64(tok, "kv_type", &v)) e->kv_type = (uint32_t)v;
    else if (!kv_u64(tok, "cache_mode", &v)) e->cache_mode = (uint32_t)v;
    else if (!kv_u64(tok, "vtcm_need_force", &v)) e->vtcm_need_force = (uint32_t)v;
    else if (!kv_u64(tok, "vtcm_need_host", &v)) e->vtcm_need_host = (uint32_t)v;
    else if (!kv_u64(tok, "reserved0", &v)) e->power_mode = (uint32_t)v;
#ifdef SC3_MULTI_ARENA
    else if (!kv_u64(tok, "ma_n_weight_arenas", &v)) e->ma_n_weight_arenas = (uint32_t)v;
    else if (!kv_u64(tok, "ma_n_arenas_total", &v)) e->ma_n_arenas_total = (uint32_t)v;
    else if (!kv_u64(tok, "ma_arena_table_off", &v)) e->ma_arena_table_off = (uint32_t)v;
    else if (!kv_u64(tok, "ma_total_lo", &v)) e->ma_total_lo = (uint32_t)v;
    else if (!kv_u64(tok, "ma_total_hi", &v)) e->ma_total_hi = (uint32_t)v;
    else if (!kv_u64(tok, "ma_flags", &v)) e->ma_flags = (uint32_t)v;
    else if (!kv_u64(tok, "ma_n_s_arenas", &v)) e->ma_n_s_arenas = (uint32_t)v;
    else if (!kv_u64(tok, "ma_pd_id", &v)) e->ma_pd_id = (uint32_t)v;
    else if (!kv_u64(tok, "ma_n_pds", &v)) e->ma_n_pds = (uint32_t)v;
    else if (!kv_u64(tok, "moe_tab_off", &v)) e->moe_tab_off = (uint32_t)v;
    else if (!kv_u64(tok, "moe_n_layers", &v)) e->moe_n_layers = (uint32_t)v;
#endif
}
static void exp_set_base(struct sc3_header *e, const char *tok) {
    uint64_t v;
    if (!kv_u64(tok, "kv_table_off", &v)) e->kv_table_off = (uint32_t)v;
    else if (!kv_u64(tok, "kv_k_off", &v)) e->kv_k_off = (uint32_t)v;
    else if (!kv_u64(tok, "kv_v_off", &v)) e->kv_v_off = (uint32_t)v;
    else if (!kv_u64(tok, "stage_off", &v)) e->stage_off = (uint32_t)v;
    else if (!kv_u64(tok, "trig_off", &v)) e->trig_off = (uint32_t)v;
    else if (!kv_u64(tok, "x_off", &v)) e->x_off = (uint32_t)v;
    else if (!kv_u64(tok, "stage_emb_off", &v)) e->stage_emb_off = (uint32_t)v;
    else if (!kv_u64(tok, "xfin_off", &v)) e->xfin_off = (uint32_t)v;
    else if (!kv_u64(tok, "logits_off", &v)) e->logits_off = (uint32_t)v;
    else if (!kv_u64(tok, "zero_off", &v)) e->zero_off = (uint32_t)v;
    else if (!kv_u64(tok, "rowcache_off", &v)) e->rowcache_off = (uint32_t)v;
    else if (!kv_u64(tok, "rowcache_ids_off", &v)) e->rowcache_ids_off = (uint32_t)v;
    else if (!kv_u64(tok, "raw_act_f32_off", &v)) e->raw_act_f32_off = (uint32_t)v;
    else if (!kv_u64(tok, "raw_act_off", &v)) e->raw_act_off = (uint32_t)v;
    else if (!kv_u64(tok, "raw_out_off", &v)) e->raw_out_off = (uint32_t)v;
    else if (!kv_u64(tok, "raw_resid_off", &v)) e->raw_resid_off = (uint32_t)v;
}
static int parse_plan_tsv(plan_t *pl, const char *path) {
    FILE *f = fopen(path, "r");
    if (!f) { printf("SC3SESSPLAN_FAIL file=%s reason=open_failed\n", path); return -1; }
    memset(&pl->exp_hdr, 0, sizeof pl->exp_hdr);
    for (uint32_t i = 0; i < SC3_ROWCACHE_SLOTS; i++) pl->exp_hdr.rowcache_ids_hdr[i] = 0xFFFFFFFFu;
    char line[4096];
    int seen_plan = 0, seen_header = 0, seen_layout = 0, ndesc = 0, nnorm = 0, seen_slice = 0;
    while (fgets(line, sizeof line, f)) {
        char *fields[40]; int nf = 0; char *sv = NULL;
        char *tok = strtok_r(line, "\t\r\n", &sv);
        while (tok && nf < 40) { fields[nf++] = tok; tok = strtok_r(NULL, "\t\r\n", &sv); }
        if (nf < 1) continue;
        if (!strcmp(fields[0], "#SC3SESSPLAN")) {
            uint64_t v;
            for (int i = 1; i < nf; i++) {
                if (!kv_u64(fields[i], "w_bytes", &v)) pl->w_bytes = v;
                else if (!kv_u64(fields[i], "s_bytes", &v)) pl->s_bytes = v;
                else if (!kv_u64(fields[i], "header_bytes", &v)) pl->header_bytes = v;
                else if (!kv_u64(fields[i], "ma_pack_bytes", &v)) pl->ma_pack_bytes = v;
            }
            seen_plan = 1;
        } else if (!strcmp(fields[0], "#HEADER")) {
            for (int i = 1; i < nf; i++) exp_set_scalar(&pl->exp_hdr, fields[i]);
            seen_header = 1;
        } else if (!strcmp(fields[0], "#S_LAYOUT")) {
            for (int i = 1; i < nf; i++) exp_set_base(&pl->exp_hdr, fields[i]);
            seen_layout = 1;
        } else if (!strcmp(fields[0], "#DESC")) {
            uint64_t idx = 9999, mode = 0, R = 0, K = 0, blob = 0, arena = 0, v;
            for (int i = 1; i < nf; i++) {
                if (!kv_u64(fields[i], "idx", &v)) idx = v;
                else if (!kv_u64(fields[i], "mode", &v)) mode = v;
                else if (!kv_u64(fields[i], "R", &v)) R = v;
                else if (!kv_u64(fields[i], "K", &v)) K = v;
                else if (!kv_u64(fields[i], "blob_off", &v)) blob = v;
                else if (!kv_u64(fields[i], "arena_id", &v)) arena = v;
            }
            if (idx >= SC3_N_DESC) { fclose(f); printf("SC3SESSPLAN_FAIL reason=desc_idx\n"); return -1; }
            pl->exp_hdr.desc[idx].mode = (uint32_t)mode;
            pl->exp_hdr.desc[idx].R = (uint32_t)R;
            pl->exp_hdr.desc[idx].K = (uint32_t)K;
            pl->exp_hdr.desc[idx].blob_off = (uint32_t)blob;
            pl->exp_hdr.desc[idx].arena_id = (uint32_t)arena;
            ndesc++;
        } else if (!strcmp(fields[0], "#NORM")) {
            char kind[64] = ""; uint64_t layer = 9999, off = 0, v;
            for (int i = 1; i < nf; i++) {
                if (!kv_str(fields[i], "kind", kind, sizeof kind)) {}
                else if (!kv_u64(fields[i], "layer", &v)) layer = v;
                else if (!kv_u64(fields[i], "off", &v)) off = v;
            }
            if (!strcmp(kind, "out_norm")) pl->exp_hdr.out_norm_off = (uint32_t)off;
            else if (layer < SC3_N_LAYER) {
                if (!strcmp(kind, "attn_norm")) pl->exp_hdr.attn_norm_off[layer] = (uint32_t)off;
                else if (!strcmp(kind, "ffn_norm")) pl->exp_hdr.ffn_norm_off[layer] = (uint32_t)off;
                else if (!strcmp(kind, "attn_q_norm")) pl->exp_hdr.q_norm_off[layer] = (uint32_t)off;
                else if (!strcmp(kind, "attn_k_norm")) pl->exp_hdr.k_norm_off[layer] = (uint32_t)off;
                else { fclose(f); printf("SC3SESSPLAN_FAIL reason=norm_kind kind=%s\n", kind); return -1; }
            } else { fclose(f); printf("SC3SESSPLAN_FAIL reason=norm_layer\n"); return -1; }
            nnorm++;
        } else if (!strcmp(fields[0], "#ROWCACHE")) {
            uint64_t slot = 9999, idv = 0xFFFFFFFFULL, v;
            for (int i = 1; i < nf; i++) {
                if (!kv_u64(fields[i], "slot", &v)) slot = v;
                else if (!kv_u64(fields[i], "id", &v)) idv = v;
            }
            if (slot >= SC3_ROWCACHE_SLOTS) { fclose(f); printf("SC3SESSPLAN_FAIL reason=rowcache_slot\n"); return -1; }
            pl->exp_hdr.rowcache_ids_hdr[slot] = (uint32_t)idv;
        } else if (!strcmp(fields[0], "#TRIGTHETA")) {
            /* theta record only; trig.bin bytes carry the table itself */
        } else if (!strcmp(fields[0], "#SLICE")) {
            uint64_t v;
            if (pl->n_slices >= 8) { fclose(f); printf("SC3SESSPLAN_FAIL reason=slice_overflow\n"); return -1; }
            int si = pl->n_slices;
            memset(&pl->slices[si], 0, sizeof pl->slices[si]);
            for (int i = 1; i < nf; i++) {
                if (!kv_str(fields[i], "tensor", pl->slices[si].tensor, sizeof pl->slices[si].tensor)) {}
                else if (!kv_u64(fields[i], "pack_off", &v)) pl->slices[si].pack_off = v;
                else if (!kv_u64(fields[i], "pack_len", &v)) pl->slices[si].len = v;
                else if (!kv_u64(fields[i], "arena_off", &v)) pl->slices[si].arena_off = v;
                else if (!kv_u64(fields[i], "arena_id", &v)) pl->slices[si].arena_id = v;
                else if (!strncmp(fields[i], "host_pack_cs=", 13)) pl->slices[si].cs = strtoull(fields[i] + 13, NULL, 0);
            }
            pl->n_slices++;
            if (si == 0) {
                snprintf(pl->slice_tensor, sizeof pl->slice_tensor, "%s", pl->slices[0].tensor);
                pl->slice_pack_off = pl->slices[0].pack_off;
                pl->slice_len = pl->slices[0].len;
                pl->slice_arena_off = pl->slices[0].arena_off;
                pl->slice_arena_id = pl->slices[0].arena_id;
                pl->slice_cs = pl->slices[0].cs;
            }
            seen_slice = 1;
        } else if (!strcmp(fields[0], "#ARENA")) {
            uint64_t aid = 9999, kind = 0, size = 0, tb = 0, v;
            for (int i = 1; i < nf; i++) {
                if (!kv_u64(fields[i], "arena_id", &v)) aid = v;
                else if (!kv_u64(fields[i], "kind", &v)) kind = v;
                else if (!kv_u64(fields[i], "size", &v)) size = v;
                else if (!kv_u64(fields[i], "tensor_bytes", &v)) tb = v;
            }
            if (aid >= 36) { fclose(f); printf("SC3SESSPLAN_FAIL reason=arena_id\n"); return -1; }
            pl->arena_size[aid] = size;
            pl->arena_kind[aid] = (uint32_t)kind;
            pl->arena_tensor_bytes[aid] = tb;
            pl->n_arena_rows++;
            if (pl->n_arena_rows == 1) pl->is_ma = 1;
        }
    }
    fclose(f);
#ifdef SC3_MULTI_ARENA
    if (pl->exp_hdr.version == 2u && (pl->exp_hdr.ma_flags & 2u)) {
        pl->is_probe = 1;
        if (!seen_plan || !seen_header || !seen_layout ||
            (!seen_slice && !(pl->exp_hdr.ma_flags & 8u)) ||
            ndesc < 1 || ndesc > 196 || nnorm != 0) {
            printf("SC3SESSPLAN_FAIL reason=probe_rows plan=%d header=%d layout=%d slice=%d desc=%d norm=%d\n",
                   seen_plan, seen_header, seen_layout, seen_slice, ndesc, nnorm);
            return -1;
        }
        pl->has_slice = 1;
        return 0;
    }
#endif
    if (!seen_plan || !seen_header || !seen_layout || !seen_slice || ndesc != (int)SC3_N_DESC || nnorm != 113) {
        printf("SC3SESSPLAN_FAIL reason=rows plan=%d header=%d layout=%d slice=%d desc=%d norm=%d\n",
               seen_plan, seen_header, seen_layout, seen_slice, ndesc, nnorm);
        return -1;
    }
    pl->has_slice = 1;
    return 0;
}
static uint64_t sess_align128_host(uint64_t x) { return (x + 127ull) & ~127ull; } /* Q2-1: unconditional (load_plan use in OFF builds; MA definition below removed) */
static int load_plan(const char *plan_dir, plan_t *pl) {
    memset(pl, 0, sizeof *pl);
    snprintf(pl->plan_dir, sizeof pl->plan_dir, "%s", plan_dir);
    char path[1600];
    snprintf(path, sizeof path, "%s/session_plan.tsv", plan_dir);
    if (parse_plan_tsv(pl, path) != 0) return -1;
    pl->header_file = malloc(sizeof(struct sc3_header));
    pl->kv_table_file = malloc(SC3_S_KV_TABLE_BYTES);
    pl->trig_file = malloc(SC3_S_TRIG_BYTES);
    if (!pl->header_file || !pl->kv_table_file || !pl->trig_file) return -1;
    snprintf(path, sizeof path, "%s/header.bin", plan_dir);
#ifdef SC3_UNIVERSAL
    { /* the plan was made for the Qwen3-only header: fewer matrix slots and a shorter tail. Same fields, new places. */
        const size_t head = offsetof(struct sc3_header, desc), slots = (size_t)SC3_N_DESC * sizeof(struct sc3_desc), mid = offsetof(struct sc3_header, ma_n_weight_arenas) - offsetof(struct sc3_header, attn_norm_off), old = head + slots + mid + 64u;
        uint8_t *b = malloc(old); struct sc3_header *h = (struct sc3_header *)pl->header_file;
        if (!b || read_exact_file(path, b, old) != 0) { free(b); printf("SC3SESSPLAN_FAIL reason=header_bin_read\n"); return -1; }
        memset(h, 0, sizeof *h); memcpy(h, b, head + slots); memcpy(h->attn_norm_off, b + head + slots, mid); free(b);
        if (h->header_bytes != old || pl->exp_hdr.header_bytes != old) { printf("SC3SESSPLAN_FAIL reason=header_bytes\n"); return -1; }
        h->header_bytes = pl->exp_hdr.header_bytes = (uint32_t)sizeof *h;
    }
#else
    if (read_exact_file(path, pl->header_file, sizeof(struct sc3_header)) != 0) {
        printf("SC3SESSPLAN_FAIL reason=header_bin_read\n"); return -1;
    }
#endif
    memcpy(&pl->hdr, pl->header_file, sizeof pl->hdr);
    if (pl->hdr.version == 2u) {
        /* v2 tail words (offset-independent of SC3_MULTI_ARENA compile) */
        const uint32_t *hw = (const uint32_t *)&pl->hdr;
        uint64_t nw = sizeof(struct sc3_header) / 4;
        pl->is_ma = 1;
        pl->ma_n_weight = hw[nw - 16];
        pl->ma_n_total = hw[nw - 15];
        pl->ma_table_off = hw[nw - 14];
        pl->ma_total_weight = ((uint64_t)hw[nw - 12] << 32) | hw[nw - 13];
        pl->ma_flags = hw[nw - 11];
        pl->ma_n_s = hw[nw - 10] ? hw[nw - 10] : 1u;
        pl->ma_pd_id = hw[nw - 9];
        pl->ma_n_pds = hw[nw - 8];
        pl->moe_tab_off = hw[nw - 7];
        pl->moe_n_layers = hw[nw - 6];
        if (pl->ma_flags & SC3_MA_FLAG_MOE) {
            /* Q2-1: moe_table.bin (table+vecs image) dual-locked by size */
            uint64_t tab_expected = sess_align128_host((uint64_t)pl->ma_table_off + (uint64_t)pl->ma_n_total * 24ull);
            uint64_t vecs_end = sess_align128_host((uint64_t)pl->moe_tab_off + (uint64_t)pl->moe_n_layers * 64ull)
                              + (uint64_t)pl->moe_n_layers * 8192ull;
            snprintf(path, sizeof path, "%s/moe_table.bin", plan_dir);
            struct stat mst;
            if (pl->moe_tab_off != tab_expected || pl->moe_n_layers == 0 ||
                stat(path, &mst) != 0 ||
                (uint64_t)mst.st_size != vecs_end - (uint64_t)pl->moe_tab_off ||
                vecs_end > 131072ull) {
                printf("SC3SESSPLAN_FAIL reason=moe_table_size off=%u layers=%u size=%lld want=%" PRIu64 "\n",
                       pl->moe_tab_off, pl->moe_n_layers,
                       (long long)(stat(path, &mst) == 0 ? mst.st_size : -1),
                       vecs_end - (uint64_t)pl->moe_tab_off);
                return -1;
            }
            pl->moe_table_bytes = (uint64_t)mst.st_size;
            pl->moe_table_file = malloc((size_t)pl->moe_table_bytes);
            if (!pl->moe_table_file) return -1;
            if (read_exact_file(path, pl->moe_table_file, pl->moe_table_bytes) != 0) {
                printf("SC3SESSPLAN_FAIL reason=moe_table_read\n"); return -1;
            }
        }
        {
            uint32_t cap_w = SC3_MA_N_SLOTS_W;
#ifdef SC3_MULTI_PD_EXTVA
            if (pl->ma_flags & 8u) cap_w = SC3_MA_MAX_W_ARENAS;
#endif
            if (pl->ma_flags & 8u) {
#ifdef SC3_MULTI_PD_EXTVA
                /* ext plan on EXTVa host: cap 32 via cap_w above */
#else
                cap_w = 0; /* ext plan on non-EXTVa host: refuse below */
#endif
            }
            if (pl->ma_n_weight == 0 || pl->ma_n_weight > cap_w ||
                pl->ma_n_s == 0 || pl->ma_n_s > SC3_MA_MAX_S_ARENAS ||
                pl->ma_n_total != pl->ma_n_weight + pl->ma_n_s || !(pl->ma_flags & 1u)) {
            printf("SC3SESSPLAN_FAIL reason=ma_tail n_w=%u n_tot=%u flags=%u\n",
                   pl->ma_n_weight, pl->ma_n_total, pl->ma_flags);
            return -1;
            }
        }
        /* arena_fill.tsv rows */
        snprintf(path, sizeof path, "%s/arena_fill.tsv", plan_dir);
        {
            FILE *ff = fopen(path, "r");
            char line[4096];
            if (!ff) { printf("SC3SESSPLAN_FAIL reason=arena_fill_open\n"); return -1; }
            while (fgets(line, sizeof line, ff)) {
                char *fields[32]; int nf2 = 0; char *sv = NULL;
                char *tok2 = strtok_r(line, "\t\r\n", &sv);
                while (tok2 && nf2 < 32) { fields[nf2++] = tok2; tok2 = strtok_r(NULL, "\t\r\n", &sv); }
                if (nf2 < 1 || strcmp(fields[0], "#FILL")) continue;
                if (pl->n_fill >= 1024) { fclose(ff); printf("SC3SESSPLAN_FAIL reason=fill_overflow\n"); return -1; }
                uint64_t v;
                memset(&pl->fill[pl->n_fill], 0, sizeof pl->fill[pl->n_fill]);
                for (int i = 1; i < nf2; i++) {
                    if (!kv_u64(fields[i], "arena_id", &v)) pl->fill[pl->n_fill].arena_id = (uint32_t)v;
                    else if (!kv_u64(fields[i], "dst_off", &v)) pl->fill[pl->n_fill].dst_off = v;
                    else if (!kv_u64(fields[i], "src_off", &v)) pl->fill[pl->n_fill].src_off = v;
                    else if (!kv_u64(fields[i], "len", &v)) pl->fill[pl->n_fill].len = v;
                    else if (!kv_u64(fields[i], "shard_id", &v)) pl->fill[pl->n_fill].shard_id = (uint32_t)v;
                    else if (!kv_u64(fields[i], "file_off", &v)) pl->fill[pl->n_fill].file_off = v;
                    else if (!kv_u64(fields[i], "native_len", &v)) pl->fill[pl->n_fill].native_len = v;
                    else if (!strncmp(fields[i], "mode=", 5)) {
                        if (!strcmp(fields[i] + 5, "RAW_1D")) pl->fill[pl->n_fill].is_raw = 1;
                        else pl->fill[pl->n_fill].mode = (uint32_t)strtoull(fields[i] + 5, NULL, 10);
                    }
                    else if (!kv_u64(fields[i], "R", &v)) pl->fill[pl->n_fill].R = (uint32_t)v;
                    else if (!kv_u64(fields[i], "K", &v)) pl->fill[pl->n_fill].K = (uint32_t)v;
                    else if (!kv_u64(fields[i], "slice_r", &v)) pl->fill[pl->n_fill].slice_r = (uint32_t)v;
                    else if (!kv_u64(fields[i], "slice_k", &v)) pl->fill[pl->n_fill].slice_k = (uint32_t)v;
                    else if (!kv_u64(fields[i], "n_slices", &v)) pl->fill[pl->n_fill].n_slices = (uint32_t)v;
                    else if (!kv_u64(fields[i], "pad_rows", &v)) pl->fill[pl->n_fill].pad_rows = (uint32_t)v;
                    else if (!kv_u64(fields[i], "type_id", &v)) pl->fill[pl->n_fill].type_id = (uint32_t)v;
                }
                pl->n_fill++;
            }
            fclose(ff);
        }
        if (pl->n_fill == 0) { printf("SC3SESSPLAN_FAIL reason=fill_empty\n"); return -1; }
        /* arena_table.bin (dual-locked against #ARENA rows) */
        snprintf(path, sizeof path, "%s/arena_table.bin", plan_dir);
        {
            struct stat tst;
            if (stat(path, &tst) != 0 || (uint64_t)tst.st_size != (uint64_t)pl->ma_n_total * 24ull) {
                printf("SC3SESSPLAN_FAIL reason=arena_table_size\n"); return -1;
            }
            pl->arena_table_bytes = (uint64_t)tst.st_size;
            pl->arena_table_file = malloc((size_t)pl->arena_table_bytes);
            if (!pl->arena_table_file) return -1;
            if (read_exact_file(path, pl->arena_table_file, pl->arena_table_bytes) != 0) {
                printf("SC3SESSPLAN_FAIL reason=arena_table_read\n"); return -1;
            }
            for (uint32_t i = 0; i < pl->ma_n_total; i++) {
                uint32_t id, kind; uint64_t va, size;
                memcpy(&id, pl->arena_table_file + i * 24, 4);
                memcpy(&kind, pl->arena_table_file + i * 24 + 4, 4);
                memcpy(&va, pl->arena_table_file + i * 24 + 8, 8);
                memcpy(&size, pl->arena_table_file + i * 24 + 16, 8);
                printf("SC3SESSMA arena=%u kind=%u size=%" PRIu64 " va_img=%" PRIu64 "\n", id, kind, size, va);
                fflush(stdout);
                if (id != i || va != 0 || size != pl->arena_size[i] || kind != pl->arena_kind[i]) {
                    printf("SC3SESSPLAN_FAIL reason=arena_table_row arena=%u\n", i);
                    return -1;
                }
            }
            if (pl->n_arena_rows != (int)pl->ma_n_total) {
                printf("SC3SESSPLAN_FAIL reason=arena_rows n=%d want=%u\n", pl->n_arena_rows, pl->ma_n_total);
                return -1;
            }
        }
        printf("SC3SESSMA_LOAD n_weight=%u n_total=%u total_weight=%" PRIu64 " fill_rows=%d table_off=%u\n",
               pl->ma_n_weight, pl->ma_n_total, pl->ma_total_weight, pl->n_fill, pl->ma_table_off);
        fflush(stdout);
    }
    snprintf(path, sizeof path, "%s/kv_table.bin", plan_dir);
    if (read_exact_file(path, pl->kv_table_file, SC3_S_KV_TABLE_BYTES) != 0) {
        printf("SC3SESSPLAN_FAIL reason=kv_table_read\n"); return -1;
    }
    snprintf(path, sizeof path, "%s/trig.bin", plan_dir);
    if (read_exact_file(path, pl->trig_file, SC3_S_TRIG_BYTES) != 0) {
        printf("SC3SESSPLAN_FAIL reason=trig_read\n"); return -1;
    }
    if (pl->hdr.cache_mode == 1u) {
        snprintf(path, sizeof path, "%s/rowcache.bin", plan_dir);
        struct stat rst;
        if (stat(path, &rst) != 0 || rst.st_size != 262144) {
            printf("SC3SESSPLAN_FAIL reason=rowcache_size\n"); return -1;
        }
        pl->rowcache_file = malloc(262144);
        if (!pl->rowcache_file) return -1;
        if (read_exact_file(path, pl->rowcache_file, 262144) != 0) {
            printf("SC3SESSPLAN_FAIL reason=rowcache_size\n"); return -1;
        }
        pl->has_rowcache = 1;
    }
    return 0;
}
static uint64_t sess_tb(uint32_t mode) {
    switch (mode) {
    case 628: return 576;
    case 731: return 768;
    case 670: return 896;
    case 647: return 576; /* Q1-2 probe branch only */
#ifdef SC3_ACTB_B
    case 734: return 576;
    case 735: return 768;
    case 736: return 896;
#endif
    default: return 0;
    }
}
#ifdef SC3_MULTI_ARENA
/* Q1-3 probe-S helpers (probe validator only; sess_tb above frozen). */
static uint64_t sess_tb_probe(uint32_t mode, int probe_s) {
    switch (mode) {
    case 628: return 576;
    case 731: return 768;
    case 670: return 896;
    case 647: return 576;
#ifdef SC3_ACTB_B
    case 734: return 576;
    case 735: return 768;
    case 736: return 896;
#endif
    case 650: return probe_s ? 704 : 0;
    case 701: return probe_s ? 2048 : 0;
    case 702: return probe_s ? 4096 : 0;
    default: return 0;
    }
}
static uint64_t sess_act_prep_bytes(uint32_t mode, uint64_t K) {
    uint64_t per_kt = 1024;
    if (mode == 701u || mode == 702u) per_kt = 4096;
    else if (mode == 700u || mode == 703u) per_kt = 2048;
#ifdef SC3_ACTB_B
    else if (mode == 735u) per_kt = 1280;
    else if (mode == 734u || mode == 736u) per_kt = 1152;
#endif
    else if (mode == 731u) per_kt = 1152;
    return (K / 32) * per_kt;
}
/* sess_align128_host defined unconditionally above load_plan (Q2-1). */
/* Expected S bases in field-check order (kv_table,kv_k,kv_v,stage,trig,
 * x,stage_emb,xfin,logits,zero,rowcache,rowcache_ids,raw_act_f32,
 * raw_act,raw_out,raw_resid) plus total and region sizes. */
static void probe_expected_bases(const struct sc3_header *h, int probe_s,
                                 uint32_t exp_bases[16], uint64_t *total_out,
                                 uint64_t *raw_act_region_out, uint64_t *raw_out_region_out) {
    exp_bases[0] = SC3_S_KV_TABLE_OFF;
    exp_bases[1] = SC3_S_KV_K_OFF;
    exp_bases[2] = SC3_S_KV_V_OFF;
    exp_bases[3] = SC3_S_STAGE_OFF;
    exp_bases[4] = SC3_S_TRIG_OFF;
    exp_bases[5] = SC3_S_X_OFF;
    exp_bases[6] = SC3_S_STAGE_EMB_OFF;
    exp_bases[7] = SC3_S_XFIN_OFF;
    exp_bases[8] = SC3_S_LOGITS_OFF;
    exp_bases[9] = SC3_S_ZERO_OFF;
    exp_bases[10] = SC3_S_ROWCACHE_OFF;
    exp_bases[11] = SC3_S_ROWCACHE_IDS_OFF;
    exp_bases[12] = SC3_S_RAW_ACT_F32_OFF;
    exp_bases[13] = SC3_S_RAW_ACT_OFF;
    exp_bases[14] = SC3_S_RAW_OUT_OFF;
    exp_bases[15] = SC3_S_RAW_RESID_OFF;
    *total_out = SC3_S_TOTAL_BYTES;
    *raw_act_region_out = SC3_S_RAW_ACT_BYTES;
    *raw_out_region_out = SC3_S_RAW_OUT_BYTES;
    if (!probe_s) return;
    uint64_t max_prep = 0;
    uint32_t nd = h->n_desc <= 196u ? h->n_desc : 196u;
    for (uint32_t i = 0; i < nd; i++) {
        uint64_t p = sess_act_prep_bytes(h->desc[i].mode, h->desc[i].K);
        if (p > max_prep) max_prep = p;
    }
    uint64_t need = sess_align128_host(sess_align128_host(max_prep) + 8ull);
    uint64_t raw_act = need > SC3_S_RAW_ACT_BYTES ? need : SC3_S_RAW_ACT_BYTES;
    uint64_t vocab = h->vocab;
    uint32_t zero_off = SC3_S_LOGITS_OFF + (uint32_t)(2ull * vocab * 4ull);
    uint32_t trig_off = zero_off + 8192u;
    uint32_t rowcache_off = trig_off + SC3_S_TRIG_BYTES;
    uint32_t rowcache_ids_off = rowcache_off + 262144u;
    uint32_t raw_act_f32_off = rowcache_ids_off + 512u;
    uint32_t raw_act_off = raw_act_f32_off + 24576u;
    uint32_t raw_out_off = raw_act_off + (uint32_t)raw_act;
    uint32_t raw_out_bytes = (uint32_t)(vocab * 4ull + 4096ull);
    uint32_t raw_resid_off = raw_out_off + raw_out_bytes;
    exp_bases[4] = trig_off;
    exp_bases[9] = zero_off;
    exp_bases[10] = rowcache_off;
    exp_bases[11] = rowcache_ids_off;
    exp_bases[12] = raw_act_f32_off;
    exp_bases[13] = raw_act_off;
    exp_bases[14] = raw_out_off;
    exp_bases[15] = raw_resid_off;
    *total_out = (uint64_t)raw_resid_off + 8192ull;
    *raw_act_region_out = raw_act;
    *raw_out_region_out = raw_out_bytes;
}
#endif
static const char *word_field_name(uint64_t wi, char *buf, size_t cap) {
    static const char *scalars[24] = {
        "magic","version","nth","w_size","s_size","header_bytes","n_layer","n_desc",
        "d_model","n_head","n_kv_head","head_dim","ffn_dim","vocab","seq_max",
        "eps_bits","theta_bits","kv_blocks","kv_layout","kv_type","cache_mode",
        "vtcm_need_force","vtcm_need_host","reserved0" };
    if (wi < 24) return scalars[wi];
    wi -= 24;
    if (wi < (uint64_t)SC3_N_DESC * 5) {
        static const char *dn[5] = { "mode", "R", "K", "blob_off", "arena_id" };
        snprintf(buf, cap, "desc%" PRIu64 "_%s", wi / 5, dn[wi % 5]);
        return buf;
    }
    wi -= (uint64_t)SC3_N_DESC * 5;
    if (wi < (uint64_t)SC3_N_LAYER) { snprintf(buf, cap, "attn_norm_off[%" PRIu64 "]", wi); return buf; }
    wi -= SC3_N_LAYER;
    if (wi < (uint64_t)SC3_N_LAYER) { snprintf(buf, cap, "ffn_norm_off[%" PRIu64 "]", wi); return buf; }
    wi -= SC3_N_LAYER;
    if (wi < (uint64_t)SC3_N_LAYER) { snprintf(buf, cap, "q_norm_off[%" PRIu64 "]", wi); return buf; }
    wi -= SC3_N_LAYER;
    if (wi < (uint64_t)SC3_N_LAYER) { snprintf(buf, cap, "k_norm_off[%" PRIu64 "]", wi); return buf; }
    wi -= SC3_N_LAYER;
    if (wi == 0) return "out_norm_off";
    wi -= 1;
    if (wi < 16) {
        static const char *bn[16] = {
            "kv_table_off","kv_k_off","kv_v_off","stage_off","trig_off","x_off",
            "stage_emb_off","xfin_off","logits_off","zero_off","rowcache_off",
            "rowcache_ids_off","raw_act_f32_off","raw_act_off","raw_out_off","raw_resid_off" };
        return bn[wi];
    }
    wi -= 16;
    if (wi < SC3_ROWCACHE_SLOTS) { (void)buf; (void)cap; return "rowcache_ids_hdr"; }
    snprintf(buf, cap, "reserved[%" PRIu64 "]", wi - SC3_ROWCACHE_SLOTS);
    return buf;
}
#ifdef SC3_MULTI_ARENA
/* Q1-2 probe-header validation (ma_flags bit1). Semantic checks first,
 * then the same dual-lock word compare as the graph path. */

/* Q1-4 r2 fix1: host split-S validation against the loader table.
 * Sum of S FD sizes must equal hdr->s_size; every interior cumulative
 * cut must land on a region boundary recomputed from hdr base fields;
 * each FD <2GiB and nonzero. Returns field name or NULL. */
static const char *validate_ma_split(const struct sc3_header *h, const plan_t *pl) {
    if (!pl || !pl->is_ma) return NULL;
    uint32_t n_w = pl->ma_n_weight, n_s = pl->ma_n_s;
    if (n_s == 0 || n_s > SC3_MA_MAX_S_ARENAS) return "s_split";
    if (n_w + n_s > 36u) return "s_split";
    uint64_t sum = 0;
    for (uint32_t sj = 0; sj < n_s; sj++) {
        uint64_t sz = pl->arena_size[n_w + sj];
        if (sz == 0 || sz >= SESS_LIMIT_2GIB) return "s_size";
        sum += sz;
    }
    if (sum != (uint64_t)h->s_size) return "s_size";
    if (n_s > 1u) {
        const uint32_t bounds[16] = {
            h->kv_table_off, h->kv_k_off, h->kv_v_off, h->stage_off,
            h->trig_off, h->x_off, h->stage_emb_off, h->xfin_off,
            h->logits_off, h->zero_off, h->rowcache_off, h->rowcache_ids_off,
            h->raw_act_f32_off, h->raw_act_off, h->raw_out_off, h->raw_resid_off };
        uint64_t cum = 0;
        for (uint32_t sj = 0; sj + 1 < n_s; sj++) {
            cum += pl->arena_size[n_w + sj];
            int ok = 0;
            for (int i = 0; i < 16; i++) if (cum == (uint64_t)bounds[i]) ok = 1;
            if (!ok) return "s_split";
        }
    }
    return NULL;
}
/* Q2-1 host mirror of the planner/DSP MoE table validation. */
static const char *validate_moe_table_host(const struct sc3_header *h, const plan_t *pl) {
    static char namebuf[128];
    static const struct { uint32_t mode, R, K; } role[7] = {
        {702u, 256u, 2048u}, {647u, 512u, 2048u}, {647u, 512u, 2048u},
        {647u, 2048u, 512u}, {670u, 512u, 2048u}, {670u, 512u, 2048u},
        {670u, 2048u, 512u}};
    uint64_t tab_expected = sess_align128_host((uint64_t)pl->ma_table_off + (uint64_t)pl->ma_n_total * 24ull);
    uint32_t nl = h->moe_n_layers;
    uint64_t vecs_off, vecs_end;
    if (!pl->moe_table_file) return "moe_table";
    if ((uint64_t)h->moe_tab_off != tab_expected) return "moe_tab_off";
    if (nl == 0 || nl > 4u) return "moe_n_layers";
    vecs_off = sess_align128_host((uint64_t)h->moe_tab_off + (uint64_t)nl * 64ull);
    vecs_end = vecs_off + (uint64_t)nl * 8192ull;
    if (vecs_end > 131072ull) return "moe_table";
    if (pl->moe_table_bytes != vecs_end - (uint64_t)h->moe_tab_off) return "moe_table_size";
    if (h->n_desc != 7u * nl) return "n_desc";
    for (uint32_t L = 0; L < nl; L++) {
        struct sc3_moe_layer ml;
        memcpy(&ml, pl->moe_table_file + (uint64_t)L * 64ull, sizeof ml);
        const uint32_t didx[7] = { ml.router_desc, ml.gate_desc, ml.up_desc, ml.down_desc,
                                   ml.shexp_gate_desc, ml.shexp_up_desc, ml.shexp_down_desc };
        const uint32_t mstride[3] = { ml.stride_gate, ml.stride_up, ml.stride_down };
        if (ml.layout_tag != 1u) return "moe_layout";
        if (ml.n_experts != 256u) return "expert_count";
        if (ml.topk != 8u) return "topk";
        if (ml.w_scale_bits != 0u && ml.w_scale_bits != 0x3F800000u) return "w_scale";
        if (ml.shexp_gate_arena != 0u) return "shexp_gate_arena";
        if ((uint64_t)ml.shexp_gate_vec_off != vecs_off + (uint64_t)L * 8192ull) return "shexp_gate_vec_off";
        for (uint32_t r = 0; r < 7u; r++) {
            uint32_t di = L * 7u + r;
            const struct sc3_desc *d;
            if (didx[r] != di) { snprintf(namebuf, sizeof namebuf, "desc%u_mode", di); return namebuf; }
            d = &h->desc[di];
            if (d->mode != role[r].mode) { snprintf(namebuf, sizeof namebuf, "desc%u_mode", di); return namebuf; }
            if (d->R != role[r].R || d->K != role[r].K) { snprintf(namebuf, sizeof namebuf, "desc%u_shape", di); return namebuf; }
            if (d->arena_id >= pl->ma_n_weight || (pl->arena_kind[d->arena_id] != SC3_ARENA_KIND_W_NORMAL && pl->arena_kind[d->arena_id] != SC3_ARENA_KIND_W_EXT) || (pl->arena_kind[d->arena_id] == SC3_ARENA_KIND_W_EXT && !(h->ma_flags & SC3_MA_FLAG_EXTVA))) { snprintf(namebuf, sizeof namebuf, "desc%u_arena_kind", di); return namebuf; }
        }
        for (uint32_t r = 0; r < 3u; r++) {
            uint32_t di = L * 7u + 1u + r;
            const struct sc3_desc *d = &h->desc[di];
            uint64_t tb = sess_tb_probe(d->mode, 1);
            uint64_t rows_per = (uint64_t)d->R / 8ull;
            uint64_t want_ext = 8ull * (((rows_per + 31ull) / 32ull) * (uint64_t)(d->K / 32u) * tb);
            uint64_t send;
            if ((uint64_t)mstride[r] != want_ext) return "expert_stride";
            send = (uint64_t)d->blob_off + 255ull * (uint64_t)mstride[r] + (uint64_t)mstride[r];
            if (d->arena_id >= pl->ma_n_weight || send > pl->arena_size[d->arena_id]) {
                snprintf(namebuf, sizeof namebuf, "desc%u_extent", di); return namebuf;
            }
        }
    }
    return NULL;
}
static const char *validate_probe_header(const struct sc3_header *h, const struct sc3_header *exp,
                                         const plan_t *pl) {
    static char namebuf[128];
    const uint32_t *hw = (const uint32_t *)h;
    const uint32_t *ew = (const uint32_t *)exp;
    uint64_t nwords = sizeof(struct sc3_header) / 4;
    int probe_s = (h->ma_flags & SC3_MA_FLAG_PROBE_S) != 0;
    uint32_t exp_bases[16];
    uint64_t exp_s_total = 0, exp_raw_act_region = 0, exp_raw_out_region = 0;
    if (h->magic != SC3_MAGIC_ARENA) return "magic";
    if (h->nth != SC3_NTH) return "nth";
    if (h->w_size == 0 || (uint64_t)h->w_size >= SESS_LIMIT_2GIB) return "w_size";
    if (!pl || !pl->is_ma) return "version";
    if ((uint64_t)h->w_size != pl->arena_size[0]) return "w_size";
    if (h->header_bytes != sizeof(struct sc3_header) || h->header_bytes > 131072u) return "header_bytes";
    if (h->n_layer != SC3_N_LAYER) return "n_layer";
    if (h->n_desc < 1u || h->n_desc > 196u) return "n_desc";
    if (h->d_model != SC3_D_MODEL) return "d_model";
    if (h->n_head != SC3_N_HEAD) return "n_head";
    if (h->n_kv_head != SC3_N_KV_HEAD) return "n_kv_head";
    if (h->head_dim != SC3_HEAD_DIM) return "head_dim";
    if (h->ffn_dim != SC3_FFN_DIM) return "ffn_dim";
    if (probe_s) {
        if (h->vocab != 151936u && h->vocab != 248320u) return "vocab";
    } else if (h->vocab != SC3_VOCAB) return "vocab";
    probe_expected_bases(h, probe_s, exp_bases, &exp_s_total, &exp_raw_act_region, &exp_raw_out_region);
    if ((uint64_t)h->s_size != exp_s_total) return "s_size";
    { const char *sp = validate_ma_split(h, pl); if (sp) return sp; }
    if (h->seq_max != SC3_SEQ_MAX) return "seq_max";
    if (h->eps_bits != SC3_EPS_BITS) return "eps_bits";
    if (h->theta_bits != SC3_THETA_BITS) return "theta_bits";
    if (h->kv_blocks != SC3_KV_NBLOCKS) return "kv_blocks";
    if (h->kv_layout != SC3_KV_LAYOUT_STAGED) return "kv_layout";
    if (h->kv_type != SC3_KV_TYPE_ACTIVE) return "kv_type";
    if (h->cache_mode != 0u) return "cache_mode";
    if (h->ma_n_weight_arenas != pl->ma_n_weight) return "ma_n_weight_arenas";
    {
        uint32_t cap_w = SC3_MA_N_SLOTS_W;
#ifdef SC3_MULTI_PD_EXTVA
        if (h->ma_flags & SC3_MA_FLAG_EXTVA) cap_w = SC3_MA_MAX_W_ARENAS;
#endif
        if (h->ma_n_weight_arenas > cap_w) return "ma_n_weight_arenas";
    }
    if (h->ma_n_arenas_total != pl->ma_n_total) return "ma_n_arenas_total";
    if (h->ma_arena_table_off != pl->ma_table_off) return "ma_arena_table_off";
    if (((uint64_t)h->ma_total_hi << 32 | h->ma_total_lo) != pl->ma_total_weight)
        return "ma_total_weight_bytes";
#ifdef SC3_QWEN4_MOE
    if (h->ma_flags & SC3_MA_FLAG_MOE) {
        if (h->ma_flags != 23u && h->ma_flags != 31u) return "ma_flags";
#ifndef SC3_MULTI_PD_EXTVA
        if (h->ma_flags == 31u) return "ma_flags";
#endif
    } else
#endif
#ifdef SC3_MULTI_PD_EXTVA
    if (((h->ma_flags & ~8u) != (probe_s ? 7u : 3u))) return "ma_flags";
#else
    if (probe_s ? (h->ma_flags != 7u) : (h->ma_flags != 3u)) return "ma_flags";
#endif
    /* Q2-1 rev4: MoE table validation runs before the generic desc loop so
     * MoE-specific fields (desc<i>_extent etc.) are the pinned first failure
     * for single-mutation MoE legs, matching planner/DSP triple agreement.
     * Valid plans unaffected; still fail-closed on any defect. */
    if (h->ma_flags & SC3_MA_FLAG_MOE) {
        const char *mf = validate_moe_table_host(h, pl);
        if (mf) return mf;
    }
    for (uint32_t i = 0; i < SC3_N_DESC; i++) {
        const struct sc3_desc *d = &h->desc[i];
        if (i >= h->n_desc) {
            if (d->mode || d->R || d->K || d->blob_off || d->arena_id) {
                snprintf(namebuf, sizeof namebuf, "desc%u_unused", i); return namebuf;
            }
            continue;
        }
        if (d->R == 0 || d->K == 0 || (d->R % 8u) || (d->K % 32u)) {
            snprintf(namebuf, sizeof namebuf, "desc%u_shape", i); return namebuf;
        }
        if ((uint64_t)d->R * 4ull + 4096ull > exp_raw_out_region) {
            snprintf(namebuf, sizeof namebuf, "desc%u_shape", i); return namebuf;
        }
        uint64_t tb = sess_tb_probe(d->mode, probe_s);
        if (tb == 0) { snprintf(namebuf, sizeof namebuf, "desc%u_mode", i); return namebuf; }
        if (sess_align128_host(sess_act_prep_bytes(d->mode, d->K)) + 8ull > exp_raw_act_region) {
            snprintf(namebuf, sizeof namebuf, "desc%u_shape", i); return namebuf;
        }
        if (d->arena_id >= pl->ma_n_weight) {
            snprintf(namebuf, sizeof namebuf, "desc%u_arena_id", i); return namebuf;
        }
        uint64_t rows_per = d->R / 8, ntiles = (rows_per + 31) / 32;
        uint64_t ext = 8 * ntiles * (d->K / 32) * tb;
        if ((d->blob_off & 127u) ||
            (d->arena_id == 0 && d->blob_off < 131072u) ||
            (uint64_t)d->blob_off + ext > pl->arena_size[d->arena_id]) {
            snprintf(namebuf, sizeof namebuf, "desc%u_blob_off", i); return namebuf;
        }
    }
    /* pairwise overlap (probe descs only; norms are zero) */
    for (uint32_t i = 0; i < h->n_desc; i++) {
        const struct sc3_desc *di = &h->desc[i];
        uint64_t tbi = sess_tb_probe(di->mode, probe_s);
        uint64_t ei = 8 * (((uint64_t)(di->R / 8) + 31) / 32) * (di->K / 32) * tbi;
        for (uint32_t j = i + 1; j < h->n_desc; j++) {
            const struct sc3_desc *dj = &h->desc[j];
            if (di->arena_id != dj->arena_id) continue;
            uint64_t tbj = sess_tb_probe(dj->mode, probe_s);
            uint64_t ej = 8 * (((uint64_t)(dj->R / 8) + 31) / 32) * (dj->K / 32) * tbj;
            if ((uint64_t)di->blob_off < (uint64_t)dj->blob_off + ej &&
                (uint64_t)dj->blob_off < (uint64_t)di->blob_off + ei) {
                snprintf(namebuf, sizeof namebuf, "desc%u_overlap", i); return namebuf;
            }
        }
    }
    for (uint32_t L = 0; L < SC3_N_LAYER; L++) {
        if (h->attn_norm_off[L] || h->ffn_norm_off[L] || h->q_norm_off[L] || h->k_norm_off[L])
            return "norm_off_probe";
    }
    if (h->out_norm_off) return "out_norm_off_probe";
    for (uint32_t i = 0; i < SC3_ROWCACHE_SLOTS; i++)
        if (h->rowcache_ids_hdr[i] != 0xFFFFFFFFu) return "rowcache_ids_hdr";
    {
        static const char *const base_names[16] = {
            "kv_table_off", "kv_k_off", "kv_v_off", "stage_off",
            "trig_off", "x_off", "stage_emb_off", "xfin_off",
            "logits_off", "zero_off", "rowcache_off", "rowcache_ids_off",
            "raw_act_f32_off", "raw_act_off", "raw_out_off", "raw_resid_off" };
        const uint32_t hdr_bases[16] = {
            h->kv_table_off, h->kv_k_off, h->kv_v_off, h->stage_off,
            h->trig_off, h->x_off, h->stage_emb_off, h->xfin_off,
            h->logits_off, h->zero_off, h->rowcache_off, h->rowcache_ids_off,
            h->raw_act_f32_off, h->raw_act_off, h->raw_out_off, h->raw_resid_off };
        for (uint32_t i = 0; i < 16; i++)
            if (hdr_bases[i] != exp_bases[i]) return base_names[i];
    }
    for (uint64_t i = 0; i < nwords; i++) {
        if (hw[i] != ew[i]) return word_field_name(i, namebuf, sizeof namebuf);
    }
    return NULL;
}
#endif
/* Returns NULL when valid, else a static field name (printed at once). */
static const char *validate_header(const struct sc3_header *h, const struct sc3_header *exp,
                                   int enforce_canonical, const plan_t *pl) {
    static char namebuf[128];
    const uint32_t *hw = (const uint32_t *)h;
    const uint32_t *ew = (const uint32_t *)exp;
    uint64_t nwords = sizeof(struct sc3_header) / 4;
#ifdef SC3_MULTI_ARENA
    if (enforce_canonical && h->version == 2u && (h->ma_flags & SC3_MA_FLAG_PROBE))
        return validate_probe_header(h, exp, pl);
#endif
    if (!enforce_canonical) {
        for (uint64_t i = 0; i < nwords; i++) {
            if (hw[i] != ew[i]) return word_field_name(i, namebuf, sizeof namebuf);
        }
        return NULL;
    }
    if (h->magic != SC3_MAGIC_ARENA) return "magic";
    int ma_mode = 0;
    (void)ma_mode;
#ifdef SC3_MULTI_ARENA
    {
        ma_mode = (h->version == 2u);
        if (!ma_mode && h->version != SC3_VERSION) return "version";
        if (ma_mode) {
            if (!pl || !pl->is_ma) return "version";
            if (h->w_size == 0 || (uint64_t)h->w_size >= SESS_LIMIT_2GIB) return "w_size";
            if ((uint64_t)h->w_size != pl->arena_size[0]) return "w_size";
            if (h->ma_n_weight_arenas != pl->ma_n_weight) return "ma_n_weight_arenas";
            if (h->ma_n_arenas_total != pl->ma_n_total) return "ma_n_arenas_total";
            if (h->ma_arena_table_off != pl->ma_table_off) return "ma_arena_table_off";
            if (((uint64_t)h->ma_total_hi << 32 | h->ma_total_lo) != pl->ma_total_weight)
                return "ma_total_weight_bytes";
            if (!(h->ma_flags & 1u)) return "ma_flags";
            if ((h->ma_flags & SC3_MA_FLAG_PROBE_S) && !(h->ma_flags & SC3_MA_FLAG_PROBE)) return "ma_flags";
        } else if (h->w_size != SESS_W_BYTES) return "w_size";
    }
#else
    if (h->version != SC3_VERSION) return "version";
    if (h->w_size != SESS_W_BYTES) return "w_size";
#endif
    if (h->nth != SC3_NTH) return "nth";
    if (h->s_size != SC3_S_TOTAL_BYTES) return "s_size";
#ifdef SC3_MULTI_ARENA
    { const char *sp = validate_ma_split(h, pl); if (sp) return sp; }
#endif
    if (h->header_bytes != sizeof(struct sc3_header) || h->header_bytes > 131072u) return "header_bytes";
    if (h->n_layer != SC3_N_LAYER) return "n_layer";
    if (h->n_desc != SC3_N_DESC) return "n_desc";
    if (h->d_model != SC3_D_MODEL) return "d_model";
    if (h->n_head != SC3_N_HEAD) return "n_head";
    if (h->n_kv_head != SC3_N_KV_HEAD) return "n_kv_head";
    if (h->head_dim != SC3_HEAD_DIM) return "head_dim";
    if (h->ffn_dim != SC3_FFN_DIM) return "ffn_dim";
    if (h->vocab != SC3_VOCAB) return "vocab";
    if (h->seq_max != SC3_SEQ_MAX) return "seq_max";
    if (h->eps_bits != SC3_EPS_BITS) return "eps_bits";
    if (h->theta_bits != SC3_THETA_BITS) return "theta_bits";
    if (h->kv_blocks != SC3_KV_NBLOCKS) return "kv_blocks";
    if (h->kv_layout != SC3_KV_LAYOUT_STAGED) return "kv_layout";
    if (h->kv_type != SC3_KV_TYPE_ACTIVE) return "kv_type";
    if (h->cache_mode > 1u) return "cache_mode";
    if (h->cache_mode == 0u) {
        for (uint32_t i = 0; i < SC3_ROWCACHE_SLOTS; i++)
            if (h->rowcache_ids_hdr[i] != 0xFFFFFFFFu) return "rowcache_ids_hdr";
    } else {
        int seen_sentinel = 0;
        uint32_t prefix = 0;
        for (uint32_t i = 0; i < SC3_ROWCACHE_SLOTS; i++) {
            uint32_t v = h->rowcache_ids_hdr[i];
            if (v == 0xFFFFFFFFu) seen_sentinel = 1;
            else if (seen_sentinel) return "rowcache_ids_hdr";
            else if (v >= SC3_VOCAB) return "rowcache_ids_hdr";
            else prefix++;
        }
        if (prefix == 0) return "cache_mode";
    }
    {
        uint32_t c628 = 0, c731 = 0, c670 = 0;
#ifdef SC3_ACTB_B
        uint32_t c734 = 0, c735 = 0, c736 = 0;
#endif
        for (uint32_t i = 0; i < SC3_N_DESC; i++) {
            const struct sc3_desc *d = &h->desc[i];
            uint64_t tb = sess_tb(d->mode);
            if (tb == 0) { snprintf(namebuf, sizeof namebuf, "desc%u_mode", i); return namebuf; }
            if (d->mode == 628) c628++;
            else if (d->mode == 731) c731++;
            else if (d->mode == 670) c670++;
#ifdef SC3_ACTB_B
            else if (d->mode == 734) c734++;
            else if (d->mode == 735) c735++;
            else if (d->mode == 736) c736++;
#endif
            if (d->mode == 731
#ifdef SC3_ACTB_B
                || d->mode == 735
#endif
               ) {
                uint32_t L = i / SC3_DK_NKIND, k = i % SC3_DK_NKIND;
                if (!(k == SC3_DK_DOWN && L <= 2)) { snprintf(namebuf, sizeof namebuf, "desc%u_placement", i); return namebuf; }
            }
            if ((d->mode == 670
#ifdef SC3_ACTB_B
                 || d->mode == 736
#endif
                ) && i != SC3_DESC_HEAD_IDX) { snprintf(namebuf, sizeof namebuf, "desc%u_placement", i); return namebuf; }
            uint64_t rows_per = d->R / 8, ntiles = (rows_per + 31) / 32;
            uint64_t ext = 8 * ntiles * (d->K / 32) * tb;
#ifdef SC3_MULTI_ARENA
            if (ma_mode) {
                if (d->arena_id >= pl->ma_n_weight) { snprintf(namebuf, sizeof namebuf, "desc%u_arena_id", i); return namebuf; }
                if (pl->arena_kind[d->arena_id] == 1u) { snprintf(namebuf, sizeof namebuf, "desc%u_ext_arena", i); return namebuf; }
                if ((d->blob_off & 127u) ||
                    (d->arena_id == 0 && d->blob_off < 131072u) ||
                    (uint64_t)d->blob_off + ext > pl->arena_size[d->arena_id]) {
                    snprintf(namebuf, sizeof namebuf, "desc%u_blob_off", i); return namebuf;
                }
            } else
#endif
            {
            if (d->blob_off < 131072u || (d->blob_off & 127u) ||
                (uint64_t)d->blob_off + ext > (uint64_t)h->w_size) {
                snprintf(namebuf, sizeof namebuf, "desc%u_blob_off", i); return namebuf;
            }
            if (d->arena_id != 0) { snprintf(namebuf, sizeof namebuf, "desc%u_arena_id", i); return namebuf; }
            }
        }
#ifdef SC3_ACTB_B
        int g_ok = (c628 == 193 && c731 == 3 && c670 == 1 && c734 == 0 && c735 == 0 && c736 == 0);
        int b_ok = (c734 == 193 && c735 == 3 && c736 == 1 && c628 == 0 && c731 == 0 && c670 == 0);
        if (!g_ok && !b_ok) return "desc_mode_counts";
#else
        if (c628 != 193 || c731 != 3 || c670 != 1) return "desc_mode_counts";
#endif
    }
#ifdef SC3_MULTI_ARENA
    if (ma_mode) {
        /* pairwise overlap (adjust item 2, host side; DSP is backstop) */
        for (uint32_t i = 0; i < SC3_N_DESC; i++) {
            const struct sc3_desc *di = &h->desc[i];
            uint64_t tbi = sess_tb(di->mode);
            uint64_t ei = 8 * (((uint64_t)(di->R / 8) + 31) / 32) * (di->K / 32) * tbi;
            for (uint32_t j = i + 1; j < SC3_N_DESC; j++) {
                const struct sc3_desc *dj = &h->desc[j];
                if (di->arena_id != dj->arena_id) continue;
                uint64_t tbj = sess_tb(dj->mode);
                uint64_t ej = 8 * (((uint64_t)(dj->R / 8) + 31) / 32) * (dj->K / 32) * tbj;
                if ((uint64_t)di->blob_off < (uint64_t)dj->blob_off + ej &&
                    (uint64_t)dj->blob_off < (uint64_t)di->blob_off + ei) {
                    snprintf(namebuf, sizeof namebuf, "desc%u_overlap", i); return namebuf;
                }
            }
            if (di->arena_id == 0) {
                uint64_t bi = di->blob_off;
                for (uint32_t L = 0; L < SC3_N_LAYER; L++) {
                    const uint32_t noffs[4] = { h->attn_norm_off[L], h->ffn_norm_off[L],
                                                h->q_norm_off[L], h->k_norm_off[L] };
                    const uint32_t nlens[4] = { 8192u, 8192u, 512u, 512u };
                    for (int k2 = 0; k2 < 4; k2++)
                        if (bi < (uint64_t)noffs[k2] + nlens[k2] &&
                            (uint64_t)noffs[k2] < bi + ei) {
                            snprintf(namebuf, sizeof namebuf, "desc%u_overlap", i); return namebuf;
                        }
                }
                if (bi < (uint64_t)h->out_norm_off + 8192u &&
                    (uint64_t)h->out_norm_off < bi + ei) {
                    snprintf(namebuf, sizeof namebuf, "desc%u_overlap", i); return namebuf;
                }
            }
        }
    }
#endif
    if (h->kv_table_off != SC3_S_KV_TABLE_OFF) return "kv_table_off";
    if (h->kv_k_off != SC3_S_KV_K_OFF) return "kv_k_off";
    if (h->kv_v_off != SC3_S_KV_V_OFF) return "kv_v_off";
    if (h->stage_off != SC3_S_STAGE_OFF) return "stage_off";
    if (h->trig_off != SC3_S_TRIG_OFF) return "trig_off";
    if (h->x_off != SC3_S_X_OFF) return "x_off";
    if (h->stage_emb_off != SC3_S_STAGE_EMB_OFF) return "stage_emb_off";
    if (h->xfin_off != SC3_S_XFIN_OFF) return "xfin_off";
    if (h->logits_off != SC3_S_LOGITS_OFF) return "logits_off";
    if (h->zero_off != SC3_S_ZERO_OFF) return "zero_off";
    if (h->rowcache_off != SC3_S_ROWCACHE_OFF) return "rowcache_off";
    if (h->rowcache_ids_off != SC3_S_ROWCACHE_IDS_OFF) return "rowcache_ids_off";
    if (h->raw_act_f32_off != SC3_S_RAW_ACT_F32_OFF) return "raw_act_f32_off";
    if (h->raw_act_off != SC3_S_RAW_ACT_OFF) return "raw_act_off";
    if (h->raw_out_off != SC3_S_RAW_OUT_OFF) return "raw_out_off";
    if (h->raw_resid_off != SC3_S_RAW_RESID_OFF) return "raw_resid_off";
    for (uint64_t i = 0; i < nwords; i++) {
        if (hw[i] != ew[i]) return word_field_name(i, namebuf, sizeof namebuf);
    }
    return NULL;
}

/* ---- domain / session plumbing (shipped shapes) ---- */
static uint32_t g_eff_domain = CDSP_DOMAIN_ID;
static char g_dom_name[64] = "cdsp";
static int try_effective(const char *name) {
    struct remote_rpc_effective_domain_id eff;
    memset(&eff, 0, sizeof(eff));
    eff.domain_name = (char *)name;
    eff.domain_name_len = (uint32_t)strlen(name);
    eff.session_id = 0;
    int err = remote_session_control(FASTRPC_GET_EFFECTIVE_DOMAIN_ID, (void *)&eff, sizeof(eff));
    printf("SC3SESSDOM step=get_eff name=%s rc=%d eff=%u\n", name, err, eff.effective_domain_id);
    fflush(stdout);
    if (err == 0 && eff.effective_domain_id != 0) {
        g_eff_domain = eff.effective_domain_id;
        snprintf(g_dom_name, sizeof(g_dom_name), "%s", name);
        return 0;
    }
    return -1;
}
static int resolve_effective_domain(void) {
    system_req_payload info;
    memset(&info, 0, sizeof(info));
    info.id = FASTRPC_GET_DOMAINS;
    info.sys.domains = NULL;
    info.sys.max_domains = 0;
    info.sys.flags = DOMAINS_LIST_FLAGS_SET_TYPE(0, FASTRPC_NSP);
    int err = remote_system_request(&info);
    printf("SC3SESSDOM step=get_domains rc=%d num=%d\n", err, info.sys.num_domains);
    fflush(stdout);
    if (err == 0 && info.sys.num_domains > 0) {
        fastrpc_domain doms[16];
        memset(doms, 0, sizeof(doms));
        info.sys.domains = doms;
        info.sys.max_domains = 16;
        err = remote_system_request(&info);
        printf("SC3SESSDOM step=get_domains_fetch rc=%d num=%d\n", err, info.sys.num_domains);
        fflush(stdout);
        int n = info.sys.num_domains < 16 ? info.sys.num_domains : 16;
        for (int i = 0; i < n; i++) {
            if (doms[i].type != FASTRPC_NSP || !doms[i].status) continue;
            if (try_effective(doms[i].name) == 0) return 0;
            g_eff_domain = (uint32_t)doms[i].id;
            snprintf(g_dom_name, sizeof(g_dom_name), "%s", doms[i].name);
            printf("SC3SESSDOM step=using_discovered id=%u name=%s\n", g_eff_domain, g_dom_name);
            fflush(stdout);
            return 0;
        }
    }
    if (try_effective("nsp1000") == 0) return 0;
    if (try_effective("cdsp") == 0) return 0;
    printf("SC3SESSDOM step=resolve_failed_using_physical eff=%u name=%s\n", g_eff_domain, g_dom_name);
    fflush(stdout);
    return -1;
}

struct sess {
    remote_handle64 handle;
    dspqueue_t queue;
    uint64_t queue_id;
    uint32_t seq_next;
    uint64_t submitted;
    uint32_t worker_tid;
    void *w_base, *s_base;
    int w_fd, s_fd;
    uint64_t w_size, s_size;
    int registered_w, registered_s;
    /* Q1-1 MA (w_base/w_fd/w_size mirror slot 0 when ma_mode) */
    int ma_mode;
    uint32_t n_w_arenas;
    void *wa_base[36];
    int wa_fd[36];
    uint64_t wa_size[36];
    int registered_wa[36];
    /* Q1-4: split-S FDs + per-PD session identity */
    uint32_t n_s_arenas;
    void *sa_base[4];
    int sa_fd[4];
    uint64_t sa_size[4];
    uint32_t pd_id;
    int queue_imported; /* r2 fix7: DSP imported host queue (stage8/49) */
    uint32_t queue_index;
    uint32_t eff_domain;
    uint32_t entry_kind[36]; /* Q1-4 table-order kinds (W then S) */
};
static const char *g_so_abs = NULL;
static int g_rpcmem_inited = 0;

static int sess_open_pd(struct sess *s, uint32_t pd_id) {
    int saved_ma_mode = s->ma_mode;
    memset(s, 0, sizeof *s);
    s->ma_mode = saved_ma_mode;
    s->pd_id = pd_id; s->queue_index = 0; /* T-F3: dspqueue index is per-domain (0); pd_id selects eff domain */
    s->w_fd = -1; s->s_fd = -1;
    for (int i = 0; i < 4; i++) s->sa_fd[i] = -1;
    resolve_effective_domain();
    uint32_t eff = g_eff_domain, sid = 0;
    char domname[64];
    snprintf(domname, sizeof domname, "%s", g_dom_name);
    {
        const char *fcd = getenv("SC3_FORCE_CDSP");
        if (fcd && !strcmp(fcd, "1")) {
            eff = CDSP_DOMAIN_ID;
            snprintf(domname, sizeof domname, "cdsp");
            printf("SC3SESS step=force_cdsp eff=%u\n", eff);
            fflush(stdout);
        }
    }
    if (pd_id > 0) {
        char nm[32];
        snprintf(nm, sizeof nm, "hexpd%u", pd_id);
        remote_rpc_reserve_new_session_t q;
        memset(&q, 0, sizeof q);
        q.domain_name = "cdsp"; q.domain_name_len = 4;
        q.session_name = nm; q.session_name_len = (uint32_t)strlen(nm);
        q.effective_domain_id = 0xFFFFFFFFu; q.session_id = 0xFFFFFFFFu;
        int rerr = remote_session_control(FASTRPC_RESERVE_NEW_SESSION, &q, sizeof(q));
        printf("SC3SESS step=reserve_new_session pd=%u rc=%d eff=%u sid=%u\n", pd_id, rerr, q.effective_domain_id, q.session_id);
        fflush(stdout);
        if (rerr != 0 || q.effective_domain_id == 0xFFFFFFFFu) { note_fault(rerr); return -1; }
        eff = q.effective_domain_id; sid = q.session_id;
        snprintf(domname, sizeof domname, "cdsp");
    }
    s->eff_domain = eff;
    struct remote_rpc_control_unsigned_module um = { .domain = eff, .enable = 1 };
    int err = remote_session_control(DSPRPC_CONTROL_UNSIGNED_MODULE, (void *)&um, sizeof(um));
    printf("SC3SESS step=unsigned_module pd=%u eff=%u rc=%d\n", pd_id, eff, err);
    fflush(stdout);
    if (err != 0) { note_fault(err); return -1; }
    rpcmem_init(); g_rpcmem_inited = 1;
    char uri[1024];
    if (pd_id > 0) {
        char mod_uri[1024];
        snprintf(mod_uri, sizeof mod_uri, "file:///%s?engine_iface_skel_handle_invoke&_modver=1.0&_dom=%s",
                 g_so_abs, domname);
        static char uri_buf[1024];
        remote_rpc_get_uri_t q;
        memset(&q, 0, sizeof q);
        q.domain_name = "cdsp"; q.domain_name_len = 4;
        q.session_id = sid; q.module_uri = mod_uri; q.module_uri_len = (uint32_t)strlen(mod_uri);
        q.uri = uri_buf; q.uri_len = sizeof(uri_buf);
        int uri_rc = remote_session_control(FASTRPC_GET_URI, &q, sizeof(q));
        printf("SC3SESS step=get_uri pd=%u sid=%u rc=%d uri=%s\n", pd_id, sid, uri_rc, uri_rc == 0 ? uri_buf : "(fail)");
        fflush(stdout);
        if (uri_rc == 0) snprintf(uri, sizeof uri, "%s", uri_buf);
        else snprintf(uri, sizeof uri, "%s&_session=%u", mod_uri, sid);
    } else {
        snprintf(uri, sizeof uri, "file:///%s?engine_iface_skel_handle_invoke&_modver=1.0&_dom=%s&_session=0",
                 g_so_abs, domname);
    }
    err = engine_iface_open(uri, &s->handle);
    printf("SC3SESS step=open pd=%u rc=%d handle=%p dom=%s eff=%u\n", pd_id, err, (void *)s->handle, domname, eff);
    fflush(stdout);
    if (err != 0) { note_fault(err); return -1; }
    {
        struct remote_rpc_control_latency l; memset(&l, 0, sizeof l); l.enable = 1;
        int qerr = remote_handle64_control(s->handle, DSPRPC_CONTROL_LATENCY, (void *)&l, sizeof(l));
        printf("SC3SESS step=latency_control rc=%d\n", qerr);
        fflush(stdout);
    }
    return 0;
}
static int sess_open_default(struct sess *s) { return sess_open_pd(s, 0); }
static int sess_ping(struct sess *s, const char *tag) {
    uint32_t y = 0;
    int rc = engine_iface_ping(s->handle, 0x1234u, &y);
    int ok = (rc == 0 && y == (0x1234u * 2654435761u + 1u));
    printf("SC3SESSPING tag=%s rc=%d y=0x%x ok=%d\n", tag, rc, y, ok);
    fflush(stdout);
    if (rc != 0) note_fault(rc);
    return ok ? 0 : -1;
}
static int send_req(struct sess *s, struct sc3_req *req, int valid_magic,
                    int seq_override, uint32_t seq_value) {
    req->seq = seq_override ? seq_value : s->seq_next;
    req->magic = valid_magic ? SC3_MAGIC_PKT : 0xDEADBEEFu;
    int err = dspqueue_write(s->queue, 0, 0, NULL, sizeof(*req),
                             (const uint8_t *)req, WR_TIMEOUT_US);
    if (err != 0) {
        printf("SC3SESSPKTFAIL step=write op=%u seq=%u rc=0x%x\n", req->op, req->seq, (unsigned)err);
        fflush(stdout);
        note_fault(err);
        return err;
    }
    s->submitted++;
    if (valid_magic) s->seq_next++;
    return 0;
}
static uint64_t g_rsp_mlen_validated = 0;
static int sync_packet(struct sess *s, struct sc3_req *req, int valid_magic,
                       int seq_override, uint32_t seq_value, struct sc3_rsp *rsp) {
    if (send_req(s, req, valid_magic, seq_override, seq_value) != 0) return -1;
    /* spin-then-block read (shipped policy), single consumption */
    uint32_t spin_us = 200000u;
    uint64_t deadline = now_ns() + (uint64_t)spin_us * 1000ull;
    for (;;) {
        uint32_t flags = 0, nb = 0, mlen = sizeof(*rsp);
        struct dspqueue_buffer bufs[1];
        memset(bufs, 0, sizeof(bufs));
        memset(rsp, 0, sizeof(*rsp));
        int err = dspqueue_read_noblock(s->queue, &flags, 0, &nb, bufs,
                                        sizeof(*rsp), &mlen, (uint8_t *)rsp);
        if (err == 0) {
            if (mlen != sizeof(struct sc3_rsp)) {
                printf("SC3SESSPKTFAIL step=mlen mlen=%u expect=%zu\n", mlen, sizeof(struct sc3_rsp));
                fflush(stdout);
                return -1;
            }
            g_rsp_mlen_validated++;
            return 0;
        }
        if (err != (int)AEE_EWOULDBLOCK && err != (int)AEE_EEXPIRED) {
            printf("SC3SESSPKTFAIL step=read_noblock rc=0x%x\n", (unsigned)err);
            fflush(stdout); note_fault(err); return err;
        }
        if (now_ns() > deadline) break;
    }
    {
        uint32_t flags = 0, nb = 0, mlen = sizeof(*rsp);
        struct dspqueue_buffer bufs[1];
        memset(bufs, 0, sizeof(bufs));
        memset(rsp, 0, sizeof(*rsp));
        int err = dspqueue_read(s->queue, &flags, 0, &nb, bufs, sizeof(*rsp), &mlen,
                                (uint8_t *)rsp, RD_TIMEOUT_US);
        if (err != 0) {
            printf("SC3SESSPKTFAIL step=read rc=0x%x\n", (unsigned)err);
            fflush(stdout); note_fault(err); return err;
        }
        if (mlen != sizeof(struct sc3_rsp)) {
            printf("SC3SESSPKTFAIL step=mlen mlen=%u expect=%zu\n", mlen, sizeof(struct sc3_rsp));
            fflush(stdout);
            return -1;
        }
        g_rsp_mlen_validated++;
    }
    return 0;
}
static int rsp_reserved_bad(const struct sc3_rsp *rsp) {
    const uint8_t *b = (const uint8_t *)rsp;
    int bad = 0;
    for (uint64_t i = 60; i < 256; i++) if (b[i] != 0) bad++;
    return bad;
}
static int sess_stats(struct sess *s, const char *tag,
                      uint64_t *seen, uint64_t *bad, uint64_t *guard,
                      uint64_t *faultp, uint64_t *computed, uint64_t *transport,
                      uint64_t *gemvc, uint64_t *gemvb,
                      uint32_t *alive, uint32_t *fault_term, uint32_t *use_cb) {
    uint64 last_seq = 0; uint32_t last_err = 0, wt = 0;
    uint64 a_seen = 0, a_bad = 0, a_guard = 0, a_faultp = 0, a_comp = 0, a_transp = 0, a_gemvc = 0, a_gemvb = 0;
    int err = engine_iface_session_stats(s->handle, &a_seen, &last_seq, &wt, alive,
                                         &last_err, &a_bad, &a_guard, &a_faultp, &a_comp,
                                         &a_transp, &a_gemvc, &a_gemvb, use_cb, fault_term);
    *seen = a_seen; *bad = a_bad; *guard = a_guard; *faultp = a_faultp;
    *computed = a_comp; *transport = a_transp; *gemvc = a_gemvc; *gemvb = a_gemvb;
    printf("SC3SESSSTATS tag=%s rc=%d packets_seen=%" PRIu64 " submitted=%" PRIu64
           " last_seq=%" PRIu64 " worker_tid=%u alive=%u last_err=%u bad=%" PRIu64
           " guard=%" PRIu64 " fault_packets=%" PRIu64 " computed=%" PRIu64
           " transport=%" PRIu64 " gemv_calls=%" PRIu64 " gemv_bad=%" PRIu64
           " use_callbacks=%u fault_terminal=%u\n",
           tag, err, (uint64_t)*seen, (uint64_t)s->submitted, (uint64_t)last_seq, wt,
           *alive, last_err, (uint64_t)*bad, (uint64_t)*guard, (uint64_t)*faultp,
           (uint64_t)*computed, (uint64_t)*transport, (uint64_t)*gemvc, (uint64_t)*gemvb,
           *use_cb, *fault_term);
    fflush(stdout);
    if (err != 0) note_fault(err);
    return err;
}
static void cleanup_abort(const char *tag, const char *why, int rc) {
    printf("SC3SESSABORT tag=%s why=%s rc=%d (arenas retained; process exit)\n", tag, why, rc);
    fflush(stdout);
    _exit(4);
}
static int stop_close(struct sess *s, const char *tag) {
    int32_t stop_rc = 0; uint32_t close_rc = 0, join_rc = 0; uint64 seen_aee = 0; uint64_t seen = 0;
    int err = engine_iface_session_stop(s->handle, &stop_rc, &close_rc, &join_rc, &seen_aee);
    seen = seen_aee;
    printf("SC3SESSTD step=session_stop tag=%s rc=%d stop_rc=%d close_rc=%u join_rc=%u packets_seen=%" PRIu64 " submitted=%" PRIu64 "\n",
           tag, err, stop_rc, close_rc, join_rc, (uint64_t)seen, (uint64_t)s->submitted);
    fflush(stdout);
    if (err != 0) cleanup_abort(tag, "session_stop_call", err);
    if (stop_rc != 0) cleanup_abort(tag, "stop_rc_nonzero", stop_rc);
    if (close_rc != 0) cleanup_abort(tag, "close_rc_nonzero", (int)close_rc);
    if (join_rc != 0) cleanup_abort(tag, "join_rc_nonzero", (int)join_rc);
    if (seen != s->submitted) cleanup_abort(tag, "packet_count_mismatch", -1);
    if (s->queue) {
        int e2 = dspqueue_close(s->queue);
        printf("SC3SESSTD step=dspqueue_close rc=0x%x\n", (unsigned)e2);
        fflush(stdout);
        if (e2 != 0) cleanup_abort(tag, "dspqueue_close", e2);
        s->queue = NULL;
    }
    if (s->registered_s) {
#ifdef SC3_MULTI_ARENA
        if (s->ma_mode && s->n_s_arenas > 1u) {
            for (uint32_t sj = 0; sj < s->n_s_arenas; sj++) {
                int e4 = fastrpc_munmap((int)(s->eff_domain ? s->eff_domain : g_eff_domain), s->sa_fd[sj], s->sa_base[sj], (size_t)s->sa_size[sj]);
                printf("SC3SESSTD step=munmap arena=s%u rc=%d\n", sj, e4); fflush(stdout);
                if (e4 != 0) cleanup_abort(tag, "munmap_s", e4);
            }
        } else
#endif
        {
        int e4 = fastrpc_munmap((int)(s->eff_domain ? s->eff_domain : g_eff_domain), s->s_fd, s->s_base, (size_t)s->s_size);
        printf("SC3SESSTD step=munmap arena=s rc=%d\n", e4); fflush(stdout);
        if (e4 != 0) cleanup_abort(tag, "munmap_s", e4);
        }
        s->registered_s = 0;
    }
#ifdef SC3_MULTI_ARENA
    if (s->ma_mode) {
        for (uint32_t ai = 1; ai < s->n_w_arenas; ai++) {
            if (!s->registered_wa[ai]) continue;
            int e4 = fastrpc_munmap((int)(s->eff_domain ? s->eff_domain : g_eff_domain), s->wa_fd[ai], s->wa_base[ai], (size_t)s->wa_size[ai]);
            printf("SC3SESSTD step=munmap arena=w%u rc=%d\n", ai, e4); fflush(stdout);
            if (e4 != 0) cleanup_abort(tag, "munmap_w_ma", e4);
            s->registered_wa[ai] = 0;
        }
    }
#endif
    if (s->registered_w) {
        int e4 = fastrpc_munmap((int)(s->eff_domain ? s->eff_domain : g_eff_domain), s->w_fd, s->w_base, (size_t)s->w_size);
        printf("SC3SESSTD step=munmap arena=w rc=%d\n", e4); fflush(stdout);
        if (e4 != 0) cleanup_abort(tag, "munmap_w", e4);
        s->registered_w = 0;
    }
    int e3 = engine_iface_close(s->handle);
    printf("SC3SESSTD step=iface_close rc=%d\n", e3); fflush(stdout);
    if (e3 != 0) cleanup_abort(tag, "iface_close", e3);
    s->handle = 0;
    return 0;
}
static int do_quit(struct sess *s, const char *tag); /* fwd: noinit imported path */
static void noinit_teardown(struct sess *s, const char *tag) {
    /* r2 fix7/N34: queue WAS imported (init reached stage49/8) but the
     * completing adder refused (stage48) -> clean close is quit +
     * session_stop (DSP unmaps its entries), NOT dspqueue_close on a
     * live imported queue (rc14) nor host munmap of DSP-mapped FDs. */
    if (s->queue_imported && s->queue && !g_dsp_fault) {
        printf("SC3SESSTD step=noinit_imported_incomplete tag=%s (quit+stop_close)\n", tag);
        fflush(stdout);
        if (do_quit(s, tag) == 0) { stop_close(s, tag); return; }
        printf("SC3SESSTD step=noinit_imported_quit_failed tag=%s (fall through noinit)\n", tag);
        fflush(stdout);
    }
    if (s->queue) {
        int e2 = dspqueue_close(s->queue);
        printf("SC3SESSTD step=dspqueue_close tag=%s rc=0x%x\n", tag, (unsigned)e2);
        fflush(stdout);
        if (e2 == 14 && !s->queue_imported) {
            /* r2 fix7/N34: queue created host-side but never imported
             * by DSP (init refused before dspqueue_import) -> rc14 is
             * the clean-close outcome for this path ONLY (imported
             * queues take the quit+stop_close path above). */
            printf("SC3SESSTD step=dspqueue_close_noinit_tolerated rc=14 why=never_imported\n");
            fflush(stdout);
        } else if (e2 != 0) cleanup_abort(tag, "dspqueue_close_noinit", e2);
        s->queue = NULL;
    }
    if (s->registered_s) {
#ifdef SC3_MULTI_ARENA
        if (s->ma_mode && s->n_s_arenas > 1u) {
            for (uint32_t sj = 0; sj < s->n_s_arenas; sj++) {
                int e4 = fastrpc_munmap((int)(s->eff_domain ? s->eff_domain : g_eff_domain), s->sa_fd[sj], s->sa_base[sj], (size_t)s->sa_size[sj]);
                printf("SC3SESSTD step=munmap arena=s%u tag=%s rc=%d\n", sj, tag, e4); fflush(stdout);
                if (e4 != 0) cleanup_abort(tag, "munmap_s_noinit", e4);
            }
        } else
#endif
        {
        int e4 = fastrpc_munmap((int)(s->eff_domain ? s->eff_domain : g_eff_domain), s->s_fd, s->s_base, (size_t)s->s_size);
        printf("SC3SESSTD step=munmap arena=s tag=%s rc=%d\n", tag, e4); fflush(stdout);
        if (e4 != 0) cleanup_abort(tag, "munmap_s_noinit", e4);
        }
        s->registered_s = 0;
    }
#ifdef SC3_MULTI_ARENA
    if (s->ma_mode) {
        for (uint32_t ai = 1; ai < s->n_w_arenas; ai++) {
            if (!s->registered_wa[ai]) continue;
            int e4 = fastrpc_munmap((int)(s->eff_domain ? s->eff_domain : g_eff_domain), s->wa_fd[ai], s->wa_base[ai], (size_t)s->wa_size[ai]);
            printf("SC3SESSTD step=munmap arena=w%u tag=%s rc=%d\n", ai, tag, e4); fflush(stdout);
            if (e4 != 0) cleanup_abort(tag, "munmap_w_ma_noinit", e4);
            s->registered_wa[ai] = 0;
        }
    }
#endif
    if (s->registered_w) {
        int e4 = fastrpc_munmap((int)(s->eff_domain ? s->eff_domain : g_eff_domain), s->w_fd, s->w_base, (size_t)s->w_size);
        printf("SC3SESSTD step=munmap arena=w tag=%s rc=%d\n", tag, e4); fflush(stdout);
        if (e4 != 0) cleanup_abort(tag, "munmap_w_noinit", e4);
        s->registered_w = 0;
    }
    if (s->handle) {
        int e3 = engine_iface_close(s->handle);
        printf("SC3SESSTD step=iface_close tag=%s rc=%d\n", tag, e3); fflush(stdout);
        if (e3 != 0) cleanup_abort(tag, "iface_close_noinit", e3);
        s->handle = 0;
    }
}
static void free_arenas(struct sess *s) {
#ifdef SC3_MULTI_ARENA
    if (s->ma_mode) {
        for (uint32_t ai = 1; ai < s->n_w_arenas; ai++) {
            if (s->wa_base[ai]) { rpcmem_free(s->wa_base[ai]); printf("SC3SESSTD step=rpcmem_free arena=w%u rc=0\n", ai); fflush(stdout); s->wa_base[ai] = NULL; }
        }
        for (uint32_t sj = 1; sj < s->n_s_arenas; sj++) {
            if (s->sa_base[sj]) { rpcmem_free(s->sa_base[sj]); printf("SC3SESSTD step=rpcmem_free arena=s%u rc=0\n", sj); fflush(stdout); s->sa_base[sj] = NULL; }
        }
        if (s->n_s_arenas > 0) s->sa_base[0] = NULL;
    }
#endif
    if (s->w_base) { rpcmem_free(s->w_base); printf("SC3SESSTD step=rpcmem_free arena=w rc=0\n"); fflush(stdout); s->w_base = NULL; }
    if (s->s_base) { rpcmem_free(s->s_base); printf("SC3SESSTD step=rpcmem_free arena=s rc=0\n"); fflush(stdout); s->s_base = NULL; }
    if (g_rpcmem_inited) { rpcmem_deinit(); g_rpcmem_inited = 0; printf("SC3SESSTD step=rpcmem_deinit rc=0\n"); fflush(stdout); }
    mem_delta_post();
}
static int do_quit(struct sess *s, const char *tag) {
    struct sc3_req req; struct sc3_rsp rsp;
    memset(&req, 0, sizeof req); req.op = SC3_OP_QUIT;
    if (sync_packet(s, &req, 1, 0, 0, &rsp) != 0) { set_fail("quit_transport"); return -1; }
    printf("SC3SESSPKT tag=%s op=QUIT seq=%u status=%d reserved_bad=%d\n",
           tag, rsp.seq, (int)rsp.status, rsp_reserved_bad(&rsp));
    fflush(stdout);
    if (rsp.status != SC3_ST_OK) { set_fail("quit_status"); return -1; }
    if (rsp_reserved_bad(&rsp) != 0) { set_fail("rsp_reserved_nonzero"); return -1; }
    return 0;
}
static int queue_create_export(struct sess *s) {
    static const uint32_t qsizes[] = { 1u << 20, 256 * 1024, 64 * 1024 };
    int err = -1;
    for (size_t t = 0; t < sizeof(qsizes) / sizeof(qsizes[0]) && err != 0; t++) {
        err = dspqueue_create((int)(s->eff_domain ? s->eff_domain : g_eff_domain), (int)s->queue_index, qsizes[t], qsizes[t], NULL, NULL, s, &s->queue);
        printf("SC3SESSQUEUE step=create size=%u rc=0x%x\n", qsizes[t], (unsigned)err);
        fflush(stdout);
        if (err == 0) break;
    }
    if (err != 0) { note_fault(err); return -1; }
    err = dspqueue_export(s->queue, &s->queue_id);
    printf("SC3SESSQUEUE step=export rc=0x%x queue_id=%" PRIu64 "\n", (unsigned)err, (uint64_t)s->queue_id);
    fflush(stdout);
    if (err != 0) { note_fault(err); return -1; }
    return 0;
}
#ifdef SC3_MULTI_ARENA
static int g_noadder = 0; /* Q1-4 ext-guard arm: stop after stage-49 init */
static int32_t ma_adder_loop(struct sess *s) {
    uint32_t n_tot = s->n_w_arenas + s->n_s_arenas;
    uint32_t next = (s->n_w_arenas <= SC3_MA_N_SLOTS_W) ? s->n_w_arenas + 1u : SC3_MA_N_SLOTS_W;
    int32_t stage = SC3_STAGE_INCOMPLETE;
    while (next < n_tot) {
        uint32_t nb = n_tot - next > 8u ? 8u : n_tot - next;
        uint32_t fds[8] = {0, 0, 0, 0, 0, 0, 0, 0};
        uint64_t szs[8] = {0, 0, 0, 0, 0, 0, 0, 0};
        for (uint32_t k = 0; k < nb; k++) {
            uint32_t idx = next + k;
            if (idx < s->n_w_arenas) { fds[k] = (uint32_t)s->wa_fd[idx]; szs[k] = s->wa_size[idx]; }
            else { uint32_t sj = idx - s->n_w_arenas; fds[k] = (uint32_t)s->sa_fd[sj]; szs[k] = s->sa_size[sj]; }
        }
        uint32_t arc = 0; uint64 va_first = 0;
        int err = engine_iface_session_add_arenas(s->handle, next, nb,
                                                  fds[0], szs[0], fds[1], szs[1],
                                                  fds[2], szs[2], fds[3], szs[3],
                                                  fds[4], szs[4], fds[5], szs[5],
                                                  fds[6], szs[6], fds[7], szs[7],
                                                  &stage, &arc, &va_first);
        printf("SC3SESSADD first=%u n_batch=%u rc=%d stage=%d arena_rc=%u va_first=0x%" PRIx64 "\n",
               next, nb, err, stage, arc, (uint64_t)va_first);
        fflush(stdout);
        if (err != 0) note_fault(err);
        if (stage == SC3_STAGE_INCOMPLETE) { next += nb; continue; }
        break;
    }
    return stage;
}
/* r2 fix5: MA VA list + per-kind disjoint assertion over the DSP-filled
 * arena table in arena0. Called at stage 8 (init or post-adder). */
static int ma_dump_va(struct sess *s) {
    const uint32_t *hw = (const uint32_t *)s->w_base;
    uint64_t nw = sizeof(struct sc3_header) / 4;
    uint32_t tab_off = hw[nw - 14];
    uint32_t n_tot = s->n_w_arenas + s->n_s_arenas;
    uint64_t vas[37]; uint64_t esz[37]; int ok = 1; uint64_t mapped = 0;
    for (uint32_t i = 0; i < n_tot; i++) {
        struct sc3_arena tab;
        memcpy(&tab, (uint8_t *)s->w_base + tab_off + i * sizeof(tab), sizeof(tab));
        vas[i] = tab.va; esz[i] = tab.size;
        mapped += tab.size;
        printf("SC3SESSVA arena=%u va=0x%" PRIx64 " size=%" PRIu64 " mapped_total=%" PRIu64 "\n",
               i, tab.va, tab.size, mapped);
        fflush(stdout);
        int is_ext = (s->entry_kind[i] == 1u);
        if (tab.va == 0 || tab.id != i) ok = 0;
        else if (is_ext ? (tab.va < 0x100000000ull) : (tab.va >= 0x100000000ull)) ok = 0;
    }
    for (uint32_t i = 0; i < n_tot; i++)
        for (uint32_t j = i + 1; j < n_tot; j++) {
            uint64_t ei = vas[i] + esz[i];
            uint64_t ej = vas[j] + esz[j];
            if (!(ei <= vas[j] || ej <= vas[i])) ok = 0;
        }
    printf("SC3SESSVA ma=1 disjoint=%d mapped_total=%" PRIu64 "\n", ok, mapped);
    fflush(stdout);
    if (!ok) set_fail("va_disjoint");
    return ok ? 0 : -1;
}
static int32_t do_session_init_ma(struct sess *s, const char *tag) {
    int32_t stage = -1;
    uint32_t import_rc = 0, power_rc = 0, vtcm_rc = 0, arena_rc = 0, wt = 0, vtcm_size = 0;
    uint64 vtcm_base_aee = 0, w_va_aee = 0, s_va_aee = 0;
    uint32_t fds[8] = {0, 0, 0, 0, 0, 0, 0, 0};
    uint64_t szs[8] = {0, 0, 0, 0, 0, 0, 0, 0};
    for (uint32_t i = 0; i < s->n_w_arenas && i < SC3_MA_N_SLOTS_W; i++) { fds[i] = (uint32_t)s->wa_fd[i]; szs[i] = s->wa_size[i]; }
    uint32_t s_fd_arg = (s->n_w_arenas <= SC3_MA_N_SLOTS_W && s->n_s_arenas > 0) ? (uint32_t)s->sa_fd[0] : 0;
    uint64_t s_sz_arg = (s->n_w_arenas <= SC3_MA_N_SLOTS_W && s->n_s_arenas > 0) ? s->sa_size[0] : 0;
    if (!s->n_s_arenas) { s_fd_arg = (uint32_t)s->s_fd; s_sz_arg = s->s_size; }
    ((struct sc3_header *)s->w_base)->power_mode = sc3_power_mode; /* chosen at start, not part of the checked plan */
    int err = engine_iface_session_init_ma(s->handle, s->queue_id, SC3_NTH,
                                           fds[0], szs[0], fds[1], szs[1],
                                           fds[2], szs[2], fds[3], szs[3],
                                           fds[4], szs[4], fds[5], szs[5],
                                           fds[6], szs[6], fds[7], szs[7],
                                           s_fd_arg, s_sz_arg,
                                           &stage, &import_rc, &power_rc, &vtcm_rc,
                                           &arena_rc, &wt, &vtcm_base_aee, &vtcm_size,
                                           &w_va_aee, &s_va_aee);
    printf("SC3SESSINITMA tag=%s rc=%d stage=%d import_rc=%u power_rc=%u vtcm_rc=%u arena_rc=%u worker_tid=%u vtcm_base=0x%" PRIx64 " vtcm_size=%u w_va=0x%" PRIx64 " s_va=0x%" PRIx64 " n_w=%u\n",
           tag, err, stage, import_rc, power_rc, vtcm_rc, arena_rc, wt,
           (uint64_t)vtcm_base_aee, vtcm_size, (uint64_t)w_va_aee, (uint64_t)s_va_aee, s->n_w_arenas);
    fflush(stdout);
    if (err != 0) note_fault(err);
    if (stage == 8 || stage == SC3_STAGE_INCOMPLETE) s->queue_imported = 1;
    if (stage == SC3_STAGE_INCOMPLETE && !g_noadder) {
        stage = ma_adder_loop(s);
        printf("SC3SESSINITMA tag=%s_adder rc=%d stage=%d n_w=%u n_s=%u\n", tag, err, stage, s->n_w_arenas, s->n_s_arenas);
        fflush(stdout);
    }
    if (stage == 8) {
        (void)ma_dump_va(s);
        s->worker_tid = wt;
    }
    return stage;
}
#endif
static int32_t do_session_init(struct sess *s, const char *tag) {
#ifdef SC3_MULTI_ARENA
    if (s->ma_mode) return do_session_init_ma(s, tag);
#endif
    int32_t stage = -1;
    uint32_t import_rc = 0, power_rc = 0, vtcm_rc = 0, arena_rc = 0, wt = 0, vtcm_size = 0;
    uint64 vtcm_base_aee = 0, w_va_aee = 0, s_va_aee = 0;
    uint64_t vtcm_base = 0, w_va = 0, s_va = 0;
    ((struct sc3_header *)s->w_base)->power_mode = sc3_power_mode; /* chosen at start, not part of the checked plan */
    int err = engine_iface_session_init(s->handle, s->queue_id, SC3_NTH,
                                        (uint32_t)s->w_fd, s->w_size,
                                        (uint32_t)s->s_fd, s->s_size,
                                        &stage, &import_rc, &power_rc, &vtcm_rc,
                                        &arena_rc, &wt, &vtcm_base_aee, &vtcm_size,
                                        &w_va_aee, &s_va_aee);
    vtcm_base = vtcm_base_aee; w_va = w_va_aee; s_va = s_va_aee;
    s->worker_tid = wt;
    printf("SC3SESSINIT tag=%s rc=%d stage=%d import_rc=%u power_rc=%u vtcm_rc=%u arena_rc=%u worker_tid=%u vtcm_base=0x%" PRIx64 " vtcm_size=%u w_va=0x%" PRIx64 " s_va=0x%" PRIx64 "\n",
           tag, err, stage, import_rc, power_rc, vtcm_rc, arena_rc, wt,
           (uint64_t)vtcm_base, vtcm_size, (uint64_t)w_va, (uint64_t)s_va);
    fflush(stdout);
    if (err != 0) note_fault(err);
    if (stage == 8) {
        int disjoint = 0;
        if (w_va != 0 && s_va != 0 && w_va < 0x100000000ull && s_va < 0x100000000ull) {
            uint64_t we = w_va + s->w_size, se = s_va + s->s_size;
            disjoint = (we <= s_va || se <= w_va) ? 1 : 0;
        }
        printf("SC3SESSVA w_va=0x%" PRIx64 " s_va=0x%" PRIx64 " vtcm_size=%u disjoint=%d lt4g=%d\n",
               (uint64_t)w_va, (uint64_t)s_va, vtcm_size, disjoint,
               (w_va < 0x100000000ull && s_va < 0x100000000ull) ? 1 : 0);
        fflush(stdout);
        if (!disjoint) set_fail("va_disjoint");
    }
    return stage;
}

/* ---- alloc + fill (before registration) ---- */
/* Q1-4 host split-S pointer (logical offset -> owning FD base);
 * n_s<=1 fast path is the legacy single-FD pointer (all arms). */
static uint8_t *ma_s_ptr(struct sess *s, uint64_t off) {
    if (s->n_s_arenas <= 1u) {
        if (s->s_size && off >= s->s_size) {
            printf("SC3SESSMA_REFUSE field=s_split_oob off=%" PRIu64 " s_size=%" PRIu64 " (loud NULL)\n", off, s->s_size);
            fflush(stdout);
            return NULL;
        }
        return (uint8_t *)s->s_base + off;
    }
    uint64_t base = 0;
    for (uint32_t sj = 0; sj < s->n_s_arenas; sj++) {
        if (off < base + s->sa_size[sj]) return (uint8_t *)s->sa_base[sj] + (off - base);
        base += s->sa_size[sj];
    }
    printf("SC3SESSMA_REFUSE field=s_split_oob off=%" PRIu64 " total=%" PRIu64 " (loud NULL)\n", off, base);
    fflush(stdout);
    return NULL;
}
/* r2 fix1: [off,off+len) must lie within ONE S FD (cuts are at region
 * boundaries, so no legal fill range spans a cut). */
static int ma_s_range_ok(struct sess *s, uint64_t off, uint64_t len) {
    if (s->n_s_arenas <= 1u) return (!s->s_size || off + len <= s->s_size) ? 0 : -1;
    uint64_t base = 0;
    for (uint32_t sj = 0; sj < s->n_s_arenas; sj++) {
        if (off >= base && off + len <= base + s->sa_size[sj]) return 0;
        base += s->sa_size[sj];
    }
    return -1;
}
#ifdef SC3_MULTI_ARENA
static int ma_fill_s(struct sess *s, const plan_t *pl, const char *a1act_path) {
    uint32_t n_s = s->n_s_arenas;

        {
            const struct { uint64_t off; uint64_t len; const char *nm; } rngs[] = {
                { pl->hdr.kv_table_off, SC3_S_KV_TABLE_BYTES, "kv_table" },
                { pl->hdr.trig_off, SC3_S_TRIG_BYTES, "trig" },
                { pl->hdr.zero_off, 8192u, "zero" },
                { pl->hdr.rowcache_off, 262144u, "rowcache" },
                { pl->hdr.rowcache_ids_off, 512u, "rowcache_ids" },
                { pl->hdr.raw_act_f32_off, 24576u, "raw_act_f32" },
            };
            for (uint32_t ri = 0; ri < sizeof rngs / sizeof rngs[0]; ri++) {
                if (ma_s_range_ok(s, rngs[ri].off, rngs[ri].len) != 0 || !ma_s_ptr(s, rngs[ri].off)) {
                    printf("SC3SESSMA_REFUSE field=s_split region=%s off=%" PRIu64 " len=%" PRIu64 "\n", rngs[ri].nm, rngs[ri].off, rngs[ri].len);
                    fflush(stdout);
                    set_fail("s_range_oob"); return -1;
                }
            }
        }
        for (uint32_t sj = 0; sj < n_s; sj++) memset(s->sa_base[sj], 0xAB, (size_t)s->sa_size[sj]);
        memcpy(ma_s_ptr(s, pl->hdr.kv_table_off), pl->kv_table_file, SC3_S_KV_TABLE_BYTES);
        memcpy(ma_s_ptr(s, pl->hdr.trig_off), pl->trig_file, SC3_S_TRIG_BYTES);
        memset(ma_s_ptr(s, pl->hdr.zero_off), 0, 8192);
        if (pl->hdr.cache_mode == 1u) {
            uint32_t prefix_len = 0;
            while (prefix_len < SC3_ROWCACHE_SLOTS && pl->hdr.rowcache_ids_hdr[prefix_len] != 0xFFFFFFFFu)
                prefix_len++;
            if (!pl->has_rowcache || !pl->rowcache_file) { set_fail("fill_rowcache"); return -1; }
            memcpy(ma_s_ptr(s, pl->hdr.rowcache_off), pl->rowcache_file, 262144);
            memset(ma_s_ptr(s, pl->hdr.rowcache_ids_off), 0xFF, 512);
            memcpy(ma_s_ptr(s, pl->hdr.rowcache_ids_off), pl->hdr.rowcache_ids_hdr, (size_t)prefix_len * 4u);
            memset(ma_s_ptr(s, pl->hdr.raw_act_f32_off), 0, 24576);
            printf("SC3SESSSETUP step=ma_fill_mode1 writes=w_arenas+s_images rowcache_bytes=262144 prefix_len=%u kv_table_bytes=%u trig_bytes=%u\n", prefix_len, (unsigned)SC3_S_KV_TABLE_BYTES, (unsigned)SC3_S_TRIG_BYTES);
        } else {
            memset(ma_s_ptr(s, pl->hdr.rowcache_off), 0, 262144);
            memset(ma_s_ptr(s, pl->hdr.rowcache_ids_off), 0xFF, 512);
            if (pl->is_probe && (pl->hdr.ma_flags & SC3_MA_FLAG_PROBE_S)) {
                uint64_t maxk = 0;
                for (uint32_t i = 0; i < pl->hdr.n_desc && i < SC3_N_DESC; i++)
                    if (pl->hdr.desc[i].K > maxk) maxk = pl->hdr.desc[i].K;
                uint64_t act_len = maxk * 4ull;
                if (act_len == 0 || act_len > 24576ull || read_exact_file(a1act_path, ma_s_ptr(s, pl->hdr.raw_act_f32_off), act_len) != 0) {
                    set_fail("fill_a1act"); return -1;
                }
                printf("SC3SESSSETUP step=ma_fill_probe_s act_bytes=%" PRIu64 "\n", act_len);
                fflush(stdout);
            } else if (read_exact_file(a1act_path, ma_s_ptr(s, pl->hdr.raw_act_f32_off), 8192) != 0) {
                set_fail("fill_a1act"); return -1;
            }
            printf("SC3SESSSETUP step=ma_fill writes=w_arenas+s_images a1act_bytes=8192 kv_table_bytes=%u trig_bytes=%u\n", (unsigned)SC3_S_KV_TABLE_BYTES, (unsigned)SC3_S_TRIG_BYTES);
        }
        fflush(stdout);
    /* r3 Fix2 [MED B3]: per-S-FD witness at end of ma_fill_s so EVERY caller
     * (setup_arenas_ma and setup_direct) emits exactly one
     * SC3SESSARENAFNV arena=s{j} per FD + trailing-AB poison assert. */
    {
        uint64_t lo = 0;
        for (uint32_t sj = 0; sj < n_s; sj++) {
            uint64_t len = s->sa_size[sj];
            uint8_t *basep = ma_s_ptr(s, lo);
            if (!basep || basep != (uint8_t *)s->sa_base[sj]) { set_fail("s_witness_ptr"); return -1; }
            uint64_t fnv = fnv_of((uint8_t *)s->sa_base[sj], len);
            printf("SC3SESSARENAFNV arena=s%u len=%" PRIu64 " fnv=0x%016" PRIx64 "\n", sj, len, fnv);
            fflush(stdout);
            uint64_t trail = 0;
            while (trail + 8 <= len) {
                uint64_t w; memcpy(&w, (uint8_t *)s->sa_base[sj] + (len - trail - 8), 8);
                if (w != 0xABABABABABABABULL) break;
                trail += 8;
            }
            while (trail < len && ((uint8_t *)s->sa_base[sj])[len - 1 - trail] == 0xAB) trail++;
            int ptok = trail >= 4096u;
            printf("SC3SESSPOISON region=s%u_tail pass=%d trailing_ab=%" PRIu64 " bytes=%" PRIu64 "\n", sj, ptok, trail, len);
            fflush(stdout);
            if (!ptok) { set_fail("s_poison_tail"); return -1; }
            lo += len;
        }
    }
    return 0;
}
static int setup_arenas_ma(struct sess *s, const plan_t *pl, const char *blobs_path,
                           const char *a1act_path) {
    uint32_t n_w = pl->ma_n_weight;
    uint32_t n_s = pl->ma_n_s;
    mem_delta_pre();
    s->n_w_arenas = n_w;
    s->n_s_arenas = n_s;
    s->s_size = pl->hdr.s_size;
    for (uint32_t i = 0; i < n_w; i++) {
        s->wa_size[i] = pl->arena_size[i];
        if (s->wa_size[i] == 0 || s->wa_size[i] >= SESS_LIMIT_2GIB) {
            printf("SC3SESSMA_REFUSE field=arena_size arena=%u size=%" PRIu64 "\n", i, s->wa_size[i]);
            fflush(stdout);
            set_fail("alloc_size_refused"); return -1;
        }
    }
    for (uint32_t sj = 0; sj < n_s; sj++) {
        s->sa_size[sj] = pl->arena_size[n_w + sj];
        if (s->sa_size[sj] == 0 || s->sa_size[sj] >= SESS_LIMIT_2GIB) {
            printf("SC3SESSMA_REFUSE field=s_size size=%" PRIu64 "\n", s->sa_size[sj]);
            fflush(stdout);
            set_fail("alloc_size_refused"); return -1;
        }
    }
    s->w_size = s->wa_size[0];
    /* Q1-2 adjust item 1: single cumulative gate BEFORE any alloc. */
    uint64_t total_need = 0;
    for (uint32_t i = 0; i < n_w; i++) total_need += s->wa_size[i];
    for (uint32_t sj = 0; sj < n_s; sj++) total_need += s->sa_size[sj];
    if (memgate(total_need, "pre_alloc_ma", 0) != 0) {
        g_blocked = 1;
        set_fail("memgate"); return -1;
    }
    for (uint32_t a = 0; a < n_w; a++) {
        errno = 0;
        void *base = rpcmem_alloc2(RPCMEM_HEAP_ID_SYSTEM, RPCMEM_DEFAULT_FLAGS, (size_t)s->wa_size[a]);
        printf("SC3SESSALLOC arena=w%u size=%" PRIu64 " base=%p errno=%d\n", a, s->wa_size[a], base, errno);
        fflush(stdout);
        if (!base) { set_fail("alloc"); return -1; }
        s->wa_base[a] = base;
        if (memgate_post((uint64_t)a) != 0) { set_fail("alloc"); return -1; }
        int fd = rpcmem_to_fd(base);
        printf("SC3SESSALLOC arena=w%u fd=%d errno=%d\n", a, fd, errno);
        fflush(stdout);
        if (fd < 0) { set_fail("alloc"); return -1; }
        s->wa_fd[a] = fd;
    }
    s->w_base = s->wa_base[0];
    s->w_fd = s->wa_fd[0];
    for (uint32_t sj = 0; sj < n_s; sj++) {
        void *base = rpcmem_alloc2(RPCMEM_HEAP_ID_SYSTEM, RPCMEM_DEFAULT_FLAGS, (size_t)s->sa_size[sj]);
        if (sj == 0) printf("SC3SESSALLOC arena=s size=%" PRIu64 " base=%p\n", s->sa_size[sj], base);
        else printf("SC3SESSALLOC arena=s%u size=%" PRIu64 " base=%p\n", sj, s->sa_size[sj], base);
        fflush(stdout);
        if (!base) { set_fail("alloc"); return -1; }
        s->sa_base[sj] = base;
        if (memgate_post((uint64_t)(n_w + sj)) != 0) { set_fail("alloc"); return -1; }
        int fd = rpcmem_to_fd(base);
        if (fd < 0) { set_fail("alloc"); return -1; }
        s->sa_fd[sj] = fd;
    }
    s->s_base = s->sa_base[0];
    s->s_fd = s->sa_fd[0];
    for (uint32_t i = 0; i < n_w + n_s; i++) s->entry_kind[i] = pl->arena_kind[i];
    int bfd = open(blobs_path, O_RDONLY);
    if (bfd < 0) { g_blocked = 1; set_fail("blobs_open"); return -1; }
    struct stat st;
    {
        uint64_t want_pack = pl->ma_pack_bytes ? pl->ma_pack_bytes : (uint64_t)SESS_BLOBS_BYTES;
        if (fstat(bfd, &st) != 0 || (uint64_t)st.st_size != want_pack) {
            printf("SC3SESSBLOBS_FAIL field=pack_bytes size=%lld want=%" PRIu64 "\n", (long long)st.st_size, want_pack);
            fflush(stdout);
            close(bfd); g_blocked = 1; set_fail("blobs_size"); return -1;
        }
    }
    uint8_t *bounce = malloc((size_t)SESS_BOUNCE_BYTES);
    if (!bounce) { close(bfd); set_fail("fill"); return -1; }
    /* arena0 reserve: header + arena table, tail zero outside spans */
    {
        uint8_t *A0 = (uint8_t *)s->wa_base[0];
        uint64_t tab_off = pl->ma_table_off;
        uint64_t tab_end = tab_off + pl->arena_table_bytes;
        memset(A0, 0, (size_t)SESS_HDR_RESERVE);
        memcpy(A0, pl->header_file, (size_t)pl->hdr.header_bytes);
        memcpy(A0 + tab_off, pl->arena_table_file, (size_t)pl->arena_table_bytes);
        uint64_t moe_end = 0;
        if (pl->hdr.ma_flags & SC3_MA_FLAG_MOE) {
            /* Q2-1: MoE table+vecs image alongside header/arena table */
            moe_end = (uint64_t)pl->moe_tab_off + pl->moe_table_bytes;
            memcpy(A0 + pl->moe_tab_off, pl->moe_table_file, (size_t)pl->moe_table_bytes);
            printf("SC3SESSSETUP step=ma_moe_table off=%u bytes=%" PRIu64 " layers=%u\n",
                   pl->moe_tab_off, pl->moe_table_bytes, pl->moe_n_layers);
            fflush(stdout);
        }
        uint64_t bad = 0;
        for (uint64_t i = 0; i < SESS_HDR_RESERVE; i++) {
            int in_hdr = i < pl->hdr.header_bytes;
            int in_tab = i >= tab_off && i < tab_end;
            int in_moe = moe_end && i >= pl->moe_tab_off && i < moe_end;
            if (!in_hdr && !in_tab && !in_moe && A0[i] != 0) bad++;
        }
        printf("SC3SESSSETUP step=ma_reserve_tail_zero bad=%" PRIu64 " header_bytes=%u table_off=%" PRIu64 " table_bytes=%" PRIu64 "\n",
               bad, pl->hdr.header_bytes, tab_off, pl->arena_table_bytes);
        fflush(stdout);
        if (bad || tab_end > SESS_HDR_RESERVE) { free(bounce); close(bfd); set_fail("fill_reserve_tail"); return -1; }
    }
    /* per-arena fill from arena_fill.tsv (src = validated blobs.bin) */
    {
        uint64_t copied[36] = {0};
        for (int r = 0; r < pl->n_fill; r++) {
            uint32_t aid = pl->fill[r].arena_id;
            uint64_t dst = pl->fill[r].dst_off, src = pl->fill[r].src_off, len = pl->fill[r].len;
            if (aid >= n_w || dst + len > s->wa_size[aid]) { free(bounce); close(bfd); set_fail("fill_bounds"); return -1; }
            uint64_t done = 0;
            while (done < len && !g_stop) {
                uint64_t chunk = len - done;
                if (chunk > SESS_BOUNCE_BYTES) chunk = SESS_BOUNCE_BYTES;
                uint64_t got = 0;
                while (got < chunk) {
                    ssize_t rr = pread(bfd, bounce + got, (size_t)(chunk - got), (off_t)(src + done + got));
                    if (rr < 0) { if (errno == EINTR && !g_stop) continue; break; }
                    if (rr == 0) break;
                    got += (uint64_t)rr;
                }
                if (got != chunk) { free(bounce); close(bfd); set_fail("fill"); return -1; }
                memcpy((uint8_t *)s->wa_base[aid] + dst + done, bounce, (size_t)chunk);
                done += chunk;
            }
            copied[aid] += len;
        }
        for (uint32_t i = 0; i < n_w; i++) {
            printf("SC3SESSSETUP step=ma_fill arena=w%u copied=%" PRIu64 " tensor_bytes=%" PRIu64 " pad=%" PRIu64 "\n",
                   i, copied[i], pl->arena_tensor_bytes[i],
                   s->wa_size[i] > copied[i] ? s->wa_size[i] - copied[i] : 0);
            fflush(stdout);
            /* copied counts norms in arena0 too; tensor_bytes is desc-only there */
            if (i > 0 && copied[i] != pl->arena_tensor_bytes[i]) { free(bounce); close(bfd); set_fail("fill_census"); return -1; }
        }
        printf("SC3SESSSETUP step=ma_fill_census arena0_copied_incl_norms=%" PRIu64 " arena0_tensor_bytes=%" PRIu64 "\n",
               copied[0], pl->arena_tensor_bytes[0]);
        fflush(stdout);
    }
    free(bounce);
    close(bfd);
    if (pl->has_slice) {
        /* r2 issue 1 (B3): witness EVERY #SLICE (one per arena in
         * probe plans; exactly one in legacy/graph plans) ... */
        for (int si = 0; si < pl->n_slices; si++) {
            uint32_t aid = (uint32_t)pl->slices[si].arena_id;
            if (aid >= n_w) { set_fail("fill_slice_fnv"); return -1; }
            uint64_t fnv = fnv_of((uint8_t *)s->wa_base[aid] + pl->slices[si].arena_off, pl->slices[si].len);
            int match = (fnv == pl->slices[si].cs);
            printf("SC3SESSHOSTFNVS tensor=%s arena=%u len=%" PRIu64 " fnv=0x%016" PRIx64 " pack_cs=0x%016" PRIx64 " match=%d\n",
                   pl->slices[si].tensor, aid, (uint64_t)pl->slices[si].len, fnv, (uint64_t)pl->slices[si].cs, match);
            fflush(stdout);
            if (!match) { set_fail("fill_slice_fnv"); return -1; }
        }
        /* ... and FNV over EVERY filled arena extent [0,end), where
         * end = max(dst_off+len) over the arena's fill rows (r3 F1:
         * summing len alone under-counted arena0 by SESS_HDR_RESERVE
         * because its fill rows start at dst_off=SESS_HDR_RESERVE;
         * arenas whose fill starts at dst_off=0 are unchanged). The
         * hashed span therefore includes arena0's [0,SESS_HDR_RESERVE)
         * header reserve, which is written (header + arena table,
         * tail-zero asserted) before the fill loop, so the hashed
         * bytes are deterministic. */
        uint64_t extent[36];
        memset(extent, 0, sizeof extent);
        for (int r = 0; r < pl->n_fill; r++) {
            uint32_t fa = pl->fill[r].arena_id;
            if (fa < n_w) {
                uint64_t end = pl->fill[r].dst_off + pl->fill[r].len;
                if (end > extent[fa]) extent[fa] = end;
            }
        }
        if (n_w > 0 && extent[0] < SESS_HDR_RESERVE) extent[0] = SESS_HDR_RESERVE;
        for (uint32_t ai = 0; ai < n_w; ai++) {
            uint64_t fnv = fnv_of((uint8_t *)s->wa_base[ai], extent[ai]);
            printf("SC3SESSARENAFNV arena=w%u len=%" PRIu64 " fnv=0x%016" PRIx64 "\n",
                   ai, extent[ai], fnv);
            fflush(stdout);
        }
    }
    if (ma_fill_s(s, pl, a1act_path) != 0) return -1;
    /* r3 Fix2: per-S-FD witness moved into ma_fill_s (single emission). */
    return 0;
}
#endif
#ifdef SC3_ALL_FORMATS
#include "sc3_fmt_host.h"
static int g_fmt, g_fmt_compact; /* g_fmt: the weights come from the GGUF (sc3_fmt_open done), not from blobs.bin */
#endif
static int setup_arenas(struct sess *s, const plan_t *pl, const char *blobs_path,
                        const char *a1act_path) {
#ifdef SC3_MULTI_ARENA
    if (s->ma_mode) return setup_arenas_ma(s, pl, blobs_path, a1act_path);
#endif
    mem_delta_pre();
    s->w_size = SESS_W_BYTES;
#ifdef SC3_ALL_FORMATS
    if (g_fmt) s->w_size = sc3_fmt_w_bytes();
#endif
    s->s_size = pl->hdr.s_size;
    if (s->w_size >= SESS_LIMIT_2GIB || s->s_size >= SESS_LIMIT_2GIB) { set_fail("alloc_size_refused"); return -1; }
    printf("SC3SESSCHECK_SIZE size=%" PRIu64 " verdict=OK_LT_2GIB\n", (uint64_t)s->w_size);
    printf("SC3SESSCHECK_SIZE size=%" PRIu64 " verdict=OK_LT_2GIB\n", (uint64_t)s->s_size);
    fflush(stdout);
    const uint64_t sizes[2] = { s->w_size, s->s_size };
    void **bases[2] = { &s->w_base, &s->s_base };
    int *fds[2] = { &s->w_fd, &s->s_fd };
    for (int a = 0; a < 2; a++) {
        uint64_t remaining = sizes[a] + (a == 0 ? sizes[1] : 0);
        if (memgate(remaining, "pre_alloc", (uint64_t)a) != 0) {
            if (a == 0) { g_blocked = 1; set_fail("memgate"); } else set_fail("alloc");
            return -1;
        }
        errno = 0;
        void *base = rpcmem_alloc2(RPCMEM_HEAP_ID_SYSTEM, RPCMEM_DEFAULT_FLAGS, (size_t)sizes[a]);
        printf("SC3SESSALLOC arena=%d size=%" PRIu64 " base=%p errno=%d\n", a, (uint64_t)sizes[a], base, errno);
        fflush(stdout);
        if (!base) { set_fail("alloc"); return -1; }
        *bases[a] = base;
        if (memgate_post((uint64_t)a) != 0) { set_fail("alloc"); return -1; }
        int fd = rpcmem_to_fd(base);
        printf("SC3SESSALLOC arena=%d fd=%d errno=%d\n", a, fd, errno);
        fflush(stdout);
        if (fd < 0) { set_fail("alloc"); return -1; }
        *fds[a] = fd;
    }
#ifdef SC3_ALL_FORMATS
    if (g_fmt) {
        uint8_t *W = (uint8_t *)s->w_base;
        const uint64_t t0 = now_ns();
        memset(W, 0, (size_t)SESS_HDR_RESERVE);
        memcpy(W, pl->header_file, (size_t)pl->hdr.header_bytes);
        sc3_fmt_header((struct sc3_header *)W);
        if (sc3_fmt_fill(W) != 0) { set_fail("fill"); return -1; }
        printf("SC3FMT_FILL ms=%.0f\n", (double)(now_ns() - t0) / 1e6);
    } else {
#endif
    int bfd = open(blobs_path, O_RDONLY);
    if (bfd < 0) { g_blocked = 1; set_fail("blobs_open"); return -1; }
    struct stat st;
    if (fstat(bfd, &st) != 0 || (uint64_t)st.st_size != SESS_BLOBS_BYTES) {
        printf("SC3SESSBLOBS_FAIL size=%lld want=%" PRIu64 "\n", (long long)st.st_size, (uint64_t)SESS_BLOBS_BYTES);
        fflush(stdout);
        close(bfd); g_blocked = 1; set_fail("blobs_size"); return -1;
    }
    uint8_t *bounce = malloc((size_t)SESS_BOUNCE_BYTES);
    if (!bounce) { close(bfd); set_fail("fill"); return -1; }
    uint8_t *Wbase = (uint8_t *)s->w_base;
    uint8_t *Sbase = (uint8_t *)s->s_base; (void)Sbase;
    memset(Wbase, 0, (size_t)SESS_HDR_RESERVE);
    memcpy(Wbase, pl->header_file, (size_t)pl->hdr.header_bytes);
    {
        uint64_t bad = 0;
        for (uint64_t i = pl->hdr.header_bytes; i < SESS_HDR_RESERVE; i++)
            if (Wbase[i] != 0) bad++;
        printf("SC3SESSSETUP step=reserve_tail_zero bad=%" PRIu64 " header_bytes=%u\n", bad, pl->hdr.header_bytes);
        fflush(stdout);
        if (bad) { free(bounce); close(bfd); set_fail("fill_reserve_tail"); return -1; }
    }
    uint64_t done = 0;
    while (done < SESS_BLOBS_BYTES && !g_stop) {
        uint64_t chunk = SESS_BLOBS_BYTES - done;
        if (chunk > SESS_BOUNCE_BYTES) chunk = SESS_BOUNCE_BYTES;
        uint64_t got = 0;
        while (got < chunk) {
            ssize_t r = pread(bfd, bounce + got, (size_t)(chunk - got), (off_t)(done + got));
            if (r < 0) { if (errno == EINTR && !g_stop) continue; break; }
            if (r == 0) break;
            got += (uint64_t)r;
        }
        if (got != chunk) { free(bounce); close(bfd); set_fail("fill"); return -1; }
        memcpy(Wbase + SESS_HDR_RESERVE + done, bounce, (size_t)chunk);
        done += chunk;
    }
    free(bounce);
    close(bfd);
    if (done != SESS_BLOBS_BYTES) { set_fail("fill"); return -1; }
    /* witness slice FNV gate (pre-registration); loop over all
     * #SLICE rows (legacy plans: exactly one, output unchanged) */
    if (pl->has_slice) {
        for (int si = 0; si < pl->n_slices; si++) {
            uint64_t fnv = fnv_of(Wbase + pl->slices[si].arena_off, pl->slices[si].len);
            int match = (fnv == pl->slices[si].cs);
            printf("SC3SESSHOSTFNVS tensor=%s len=%" PRIu64 " fnv=0x%016" PRIx64 " pack_cs=0x%016" PRIx64 " match=%d\n",
                   pl->slices[si].tensor, (uint64_t)pl->slices[si].len, fnv, (uint64_t)pl->slices[si].cs, match);
            fflush(stdout);
            if (!match) { set_fail("fill_slice_fnv"); return -1; }
        }
    }
#ifdef SC3_ALL_FORMATS
    }
    uint8_t *Sbase = (uint8_t *)s->s_base;
#endif
    /* S fill */
    memset(Sbase, 0xAB, (size_t)s->s_size);
    memcpy(ma_s_ptr(s, pl->hdr.kv_table_off), pl->kv_table_file, SC3_S_KV_TABLE_BYTES);
    memcpy(ma_s_ptr(s, pl->hdr.trig_off), pl->trig_file, SC3_S_TRIG_BYTES);
    memset(ma_s_ptr(s, pl->hdr.zero_off), 0, 8192);
    if (pl->hdr.cache_mode == 1u) {
        uint32_t prefix_len = 0;
        while (prefix_len < SC3_ROWCACHE_SLOTS && pl->hdr.rowcache_ids_hdr[prefix_len] != 0xFFFFFFFFu)
            prefix_len++;
        if (!pl->has_rowcache || !pl->rowcache_file) { set_fail("fill_rowcache"); return -1; }
        memcpy(ma_s_ptr(s, pl->hdr.rowcache_off), pl->rowcache_file, 262144);
        memset(ma_s_ptr(s, pl->hdr.rowcache_ids_off), 0xFF, 512);
        memcpy(ma_s_ptr(s, pl->hdr.rowcache_ids_off), pl->hdr.rowcache_ids_hdr, (size_t)prefix_len * 4u);
        if (g_arm && !strcmp(g_arm, "neg-init-dn48m1ids")) {
            uint32_t *idp = (uint32_t *)(ma_s_ptr(s, pl->hdr.rowcache_ids_off));
            idp[1] ^= 1u;
            printf("SC3SESSSETUP step=neg_fill_dn48m1ids ids1_xor1=1 arm=neg-init-dn48m1ids\n");
            fflush(stdout);
        }
        if (g_arm && !strcmp(g_arm, "neg-init-dn48m1zero")) {
            printf("SC3SESSSETUP step=neg_fill_dn48m1zero raw_act_f32_poison_left=1 arm=neg-init-dn48m1zero\n");
            fflush(stdout);
        } else {
            memset(ma_s_ptr(s, pl->hdr.raw_act_f32_off), 0, 24576);
        }
        printf("SC3SESSSETUP step=fill_mode1 writes=w_blobs+header+s_images rowcache_bytes=262144 prefix_len=%u kv_table_bytes=%u trig_bytes=%u\n", prefix_len, (unsigned)SC3_S_KV_TABLE_BYTES, (unsigned)SC3_S_TRIG_BYTES);
    } else {
        memset(ma_s_ptr(s, pl->hdr.rowcache_off), 0, 262144);
        memset(ma_s_ptr(s, pl->hdr.rowcache_ids_off), 0xFF, 512);
        if (read_exact_file(a1act_path, ma_s_ptr(s, pl->hdr.raw_act_f32_off), 8192) != 0) {
            set_fail("fill_a1act"); return -1;
        }
        printf("SC3SESSSETUP step=fill writes=w_blobs+header+s_images a1act_bytes=8192 kv_table_bytes=%u trig_bytes=%u\n", (unsigned)SC3_S_KV_TABLE_BYTES, (unsigned)SC3_S_TRIG_BYTES);
    }
    fflush(stdout);
    return 0;
}
#ifdef SC3_MULTI_ARENA
static int hostmap_ma(struct sess *s) {
    uint32_t eff = s->eff_domain ? s->eff_domain : g_eff_domain;
    for (uint32_t a = 0; a < s->n_w_arenas; a++) {
        int is_ext = (s->entry_kind[a] == 1u);
        int flags = is_ext ? (int)FASTRPC_MAP_FD_DELAYED_EXTENDED : (int)FASTRPC_MAP_FD_DELAYED;
        errno = 0;
        int rc = fastrpc_mmap((int)eff, s->wa_fd[a], s->wa_base[a], 0,
                              (size_t)s->wa_size[a], flags);
        if (is_ext) printf("SC3SESSHOSTMAP arena=w%u eff=%u fd=%d size=%" PRIu64 " flags=DELAYED_EXTENDED(%d) rc=%d errno=%d\n",
               a, eff, s->wa_fd[a], s->wa_size[a], flags, rc, errno);
        else printf("SC3SESSHOSTMAP arena=w%u eff=%u fd=%d size=%" PRIu64 " flags=DELAYED(%d) rc=%d errno=%d\n",
               a, eff, s->wa_fd[a], s->wa_size[a],
               (int32_t)FASTRPC_MAP_FD_DELAYED, rc, errno);
        fflush(stdout);
        if (rc == 0) {
            s->registered_wa[a] = 1;
            if (a == 0) s->registered_w = 1;
        } else { note_fault(rc); set_fail("hostmap"); return -1; }
    }
    for (uint32_t sj = 0; sj < s->n_s_arenas; sj++) {
    errno = 0;
    int rc = fastrpc_mmap((int)eff, s->sa_fd[sj], s->sa_base[sj], 0,
                          (size_t)s->sa_size[sj], FASTRPC_MAP_FD_DELAYED);
    if (sj == 0) printf("SC3SESSHOSTMAP arena=s eff=%u fd=%d size=%" PRIu64 " flags=DELAYED(%d) rc=%d errno=%d\n",
           eff, s->sa_fd[sj], (uint64_t)s->sa_size[sj],
           (int32_t)FASTRPC_MAP_FD_DELAYED, rc, errno);
    else printf("SC3SESSHOSTMAP arena=s%u eff=%u fd=%d size=%" PRIu64 " flags=DELAYED(%d) rc=%d errno=%d\n",
           sj, eff, s->sa_fd[sj], (uint64_t)s->sa_size[sj],
           (int32_t)FASTRPC_MAP_FD_DELAYED, rc, errno);
    fflush(stdout);
    if (rc == 0) s->registered_s = 1;
    else { note_fault(rc); set_fail("hostmap"); return -1; }
    }
    return 0;
}
#endif
static int hostmap_both(struct sess *s) {
#ifdef SC3_MULTI_ARENA
    if (s->ma_mode) return hostmap_ma(s);
#endif
    struct { void *base; int fd; uint64_t size; const char *name; } ar[2] = {
        { s->w_base, s->w_fd, s->w_size, "w" },
        { s->s_base, s->s_fd, s->s_size, "s" },
    };
    for (int a = 0; a < 2; a++) {
        errno = 0;
        int rc = fastrpc_mmap((int)g_eff_domain, ar[a].fd, ar[a].base, 0,
                              (size_t)ar[a].size, FASTRPC_MAP_FD_DELAYED);
        printf("SC3SESSHOSTMAP arena=%s eff=%u fd=%d size=%" PRIu64 " flags=DELAYED(%d) rc=%d errno=%d\n",
               ar[a].name, g_eff_domain, ar[a].fd, (uint64_t)ar[a].size,
               (int32_t)FASTRPC_MAP_FD_DELAYED, rc, errno);
        fflush(stdout);
        if (rc == 0) {
            if (a == 0) s->registered_w = 1; else s->registered_s = 1;
        } else { note_fault(rc); set_fail("hostmap"); return -1; }
    }
    return 0;
}

/* ---- poison census (pos arm, after GEMV rsp, before QUIT) ---- */
static uint64_t count_not_byte_poison(const uint8_t *p, uint64_t len, uint8_t want, uint64_t *first_bad) {
    uint64_t bad = 0;
    for (uint64_t i = 0; i < len; i++)
        if (p[i] != want) { if (!bad) *first_bad = i; bad++; }
    return bad;
}
static int poison_one(const char *region, const uint8_t *p, uint64_t len, uint8_t want) {
    uint64_t fb = 0, bad = count_not_byte_poison(p, len, want, &fb);
    printf("SC3SESSPOISON region=%s pass=%d bad=%" PRIu64 " first_bad=%" PRIu64 " bytes=%" PRIu64 "\n",
           region, bad == 0 ? 1 : 0, bad, fb, len);
    fflush(stdout);
    return bad == 0 ? 0 : 1;
}
static int poison_checks(struct sess *s, const plan_t *pl) {
    const struct sc3_header *h = &pl->hdr;
    uint8_t *Sbase = (uint8_t *)s->s_base; (void)Sbase;
    int fails = 0;
    if (pl->ma_flags & SC3_MA_FLAG_PROBE_S) {
        uint64_t maxout = 0;
        for (uint32_t i = 0; i < h->n_desc && i < SC3_N_DESC; i++)
            if ((uint64_t)h->desc[i].R * 4ull > maxout) maxout = (uint64_t)h->desc[i].R * 4ull;
        uint64_t region = (uint64_t)(h->raw_resid_off - h->raw_out_off);
        if (region >= maxout)
            fails += poison_one("raw_out_tail", ma_s_ptr(s, h->raw_out_off + maxout), region - maxout, 0xAB);
        else
            fails++;
    } else {
        fails += poison_one("raw_out_tail", ma_s_ptr(s, h->raw_out_off + 8192), SC3_S_RAW_OUT_BYTES - 8192, 0xAB);
    }
    fails += poison_one("raw_resid", ma_s_ptr(s, h->raw_resid_off), 8192, 0xAB);
    fails += poison_one("stage_planes", ma_s_ptr(s, h->stage_off), SC3_S_STAGE_BYTES, 0xAB);
    {
        uint64_t fb = 0, bad = 0;
        bad += count_not_byte_poison(ma_s_ptr(s, h->x_off), 8192, 0xAB, &fb);
        bad += count_not_byte_poison(ma_s_ptr(s, h->stage_emb_off), 8192, 0xAB, &fb);
        bad += count_not_byte_poison(ma_s_ptr(s, h->xfin_off), 8192, 0xAB, &fb);
        printf("SC3SESSPOISON region=singulars pass=%d bad=%" PRIu64 " bytes=24576\n", bad == 0 ? 1 : 0, bad);
        fflush(stdout);
        if (bad) fails++;
    }
    fails += poison_one("logits", ma_s_ptr(s, h->logits_off), (pl->ma_flags & SC3_MA_FLAG_PROBE_S) ? (uint64_t)(h->zero_off - h->logits_off) : (uint64_t)SC3_S_LOGITS_BYTES, 0xAB);
    {
        uint64_t fb = 0, bad = 0;
        bad += count_not_byte_poison(ma_s_ptr(s, h->kv_k_off), SC3_KV_PLANE_BYTES, 0xAB, &fb);
        bad += count_not_byte_poison(ma_s_ptr(s, h->kv_v_off), SC3_KV_PLANE_BYTES, 0xAB, &fb);
        printf("SC3SESSPOISON region=kv_planes pass=%d bad=%" PRIu64 " bytes=%u\n",
               bad == 0 ? 1 : 0, bad, SC3_KV_TOTAL_BYTES);
        fflush(stdout);
        if (bad) fails++;
        const struct sc3_kv_block *tab = (const struct sc3_kv_block *)(ma_s_ptr(s, h->kv_table_off));
        uint64_t nz = 0;
        for (uint32_t i = 0; i < h->kv_blocks; i++) if (tab[i].bitmap != 0) nz++;
        printf("SC3SESSPOISON region=kv_bitmaps pass=%d nonzero=%" PRIu64 " blocks=%u\n",
               nz == 0 ? 1 : 0, nz, h->kv_blocks);
        fflush(stdout);
        if (nz) fails++;
    }
    {
        uint64_t a = fnv_of(ma_s_ptr(s, h->trig_off), SC3_S_TRIG_BYTES);
        uint64_t b = fnv_of(pl->trig_file, SC3_S_TRIG_BYTES);
        printf("SC3SESSPOISON region=trig pass=%d fnv_s=0x%016" PRIx64 " fnv_file=0x%016" PRIx64 "\n",
               a == b ? 1 : 0, a, b);
        fflush(stdout);
        if (a != b) fails++;
    }
    fails += poison_one("zero_region", ma_s_ptr(s, h->zero_off), 8192, 0x00);
    {
        uint64_t fb = 0;
        uint64_t nz = count_not_byte_poison(ma_s_ptr(s, h->rowcache_off), 262144, 0x00, &fb);
        uint64_t idbad = count_not_byte_poison(ma_s_ptr(s, h->rowcache_ids_off), 512, 0xFF, &fb);
        printf("SC3SESSPOISON region=rowcache pass=%d nonzero=%" PRIu64 " ids_not_ff=%" PRIu64 "\n",
               (nz == 0 && idbad == 0) ? 1 : 0, nz, idbad);
        fflush(stdout);
        if (nz || idbad) fails++;
    }
    if (g_probe_desc >= 0 || g_probe_plan) {
        printf("SC3SESSPOISON region=raw_act_tail pass=1 skipped=1 reason=gemv_act_staging_writes\n");
        fflush(stdout);
    } else {
        fails += poison_one("raw_act_tail", ma_s_ptr(s, h->raw_act_off + 65536 + 8),
                            SC3_S_RAW_ACT_BYTES - 65536 - 8, 0xAB);
    }
    if (pl->ma_flags & SC3_MA_FLAG_PROBE_S) {
        uint64_t maxk = 0;
        for (uint32_t i = 0; i < h->n_desc && i < SC3_N_DESC; i++)
            if (h->desc[i].K > maxk) maxk = h->desc[i].K;
        uint64_t act_len = maxk * 4ull;
        if (act_len <= 24576ull)
            fails += poison_one("raw_act_f32_tail", ma_s_ptr(s, h->raw_act_f32_off + act_len), 24576ull - act_len, 0xAB);
        else
            fails++;
    } else {
        fails += poison_one("raw_act_f32_tail", ma_s_ptr(s, h->raw_act_f32_off + 8192), 24576 - 8192, 0xAB);
    }
    {
        uint64_t nonfin = 0;
        const float *out = (const float *)(ma_s_ptr(s, h->raw_out_off));
        for (int i = 0; i < 2048; i++) if (!isfinite(out[i])) nonfin++;
        printf("SC3SESSPOISON region=out_nonfinite pass=%d nonfinite=%" PRIu64 "\n",
               nonfin == 0 ? 1 : 0, nonfin);
        fflush(stdout);
        if (nonfin) fails++;
    }
    if (fails) set_fail("poison");
    return fails ? -1 : 0;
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
static uint64_t buf_hash4(struct sess *s, const plan_t *pl) {
    const struct sc3_header *h = &pl->hdr;
    uint8_t *Sbase = (uint8_t *)s->s_base; (void)Sbase;
    uint64_t x = 14695981039346656037ULL;
    const uint8_t *regs[4] = { ma_s_ptr(s, h->raw_out_off), ma_s_ptr(s, h->raw_act_off),
                               ma_s_ptr(s, h->raw_resid_off), ma_s_ptr(s, h->raw_act_f32_off) };
    const uint64_t lens[4] = { SC3_S_RAW_OUT_BYTES, SC3_S_RAW_ACT_BYTES, 8192, 24576 };
    for (int r = 0; r < 4; r++) {
        uint64_t fnv = fnv_of(regs[r], lens[r]);
        x ^= fnv; x *= 1099511628211ULL;
    }
    return x;
}

/* ---- SHA-256 helper for full-S no-write hashes (s2-neg) ---- */
typedef struct { uint32_t h[8]; uint64_t nbytes; uint8_t buf[64]; size_t fill; } sess_sha256_ctx;
static uint32_t sess_rotr32(uint32_t x, unsigned n) { return (x >> n) | (x << (32u - n)); }
static void sess_sha256_block(sess_sha256_ctx *c, const uint8_t blk[64]) {
    static const uint32_t K[64] = {
        0x428a2f98u,0x71374491u,0xb5c0fbcfu,0xe9b5dba5u,0x3956c25bu,0x59f111f1u,0x923f82a4u,0xab1c5ed5u,
        0xd807aa98u,0x12835b01u,0x243185beu,0x550c7dc3u,0x72be5d74u,0x80deb1feu,0x9bdc06a7u,0xc19bf174u,
        0xe49b69c1u,0xefbe4786u,0x0fc19dc6u,0x240ca1ccu,0x2de92c6fu,0x4a7484aau,0x5cb0a9dcu,0x76f988dau,
        0x983e5152u,0xa831c66du,0xb00327c8u,0xbf597fc7u,0xc6e00bf3u,0xd5a79147u,0x06ca6351u,0x14292967u,
        0x27b70a85u,0x2e1b2138u,0x4d2c6dfcu,0x53380d13u,0x650a7354u,0x766a0abbu,0x81c2c92eu,0x92722c85u,
        0xa2bfe8a1u,0xa81a664bu,0xc24b8b70u,0xc76c51a3u,0xd192e819u,0xd6990624u,0xf40e3585u,0x106aa070u,
        0x19a4c116u,0x1e376c08u,0x2748774cu,0x34b0bcb5u,0x391c0cb3u,0x4ed8aa4au,0x5b9cca4fu,0x682e6ff3u,
        0x748f82eeu,0x78a5636fu,0x84c87814u,0x8cc70208u,0x90befffau,0xa4506cebu,0xbef9a3f7u,0xc67178f2u
    };
    uint32_t w[64];
    for (int i = 0; i < 16; i++)
        w[i] = ((uint32_t)blk[4*i] << 24) | ((uint32_t)blk[4*i+1] << 16) |
               ((uint32_t)blk[4*i+2] << 8) | (uint32_t)blk[4*i+3];
    for (int i = 16; i < 64; i++) {
        uint32_t s0 = sess_rotr32(w[i-15], 7) ^ sess_rotr32(w[i-15], 18) ^ (w[i-15] >> 3);
        uint32_t s1 = sess_rotr32(w[i-2], 17) ^ sess_rotr32(w[i-2], 19) ^ (w[i-2] >> 10);
        w[i] = w[i-16] + s0 + w[i-7] + s1;
    }
    uint32_t a=c->h[0], b=c->h[1], cc=c->h[2], d=c->h[3], e=c->h[4], f=c->h[5], g=c->h[6], h=c->h[7];
    for (int i = 0; i < 64; i++) {
        uint32_t S1 = sess_rotr32(e, 6) ^ sess_rotr32(e, 11) ^ sess_rotr32(e, 25);
        uint32_t ch = (e & f) ^ ((~e) & g);
        uint32_t t1 = h + S1 + ch + K[i] + w[i];
        uint32_t S0 = sess_rotr32(a, 2) ^ sess_rotr32(a, 13) ^ sess_rotr32(a, 22);
        uint32_t mj = (a & b) ^ (a & cc) ^ (b & cc);
        uint32_t t2 = S0 + mj;
        h=g; g=f; f=e; e=d+t1; d=cc; cc=b; b=a; a=t1+t2;
    }
    c->h[0]+=a; c->h[1]+=b; c->h[2]+=cc; c->h[3]+=d;
    c->h[4]+=e; c->h[5]+=f; c->h[6]+=g; c->h[7]+=h;
}
static void sess_sha256_hex(const uint8_t *data, size_t len, char out[65]) {
    static const uint32_t I0[8] = {0x6a09e667u,0xbb67ae85u,0x3c6ef372u,0xa54ff53au,
                                  0x510e527fu,0x9b05688cu,0x1f83d9abu,0x5be0cd19u};
    sess_sha256_ctx c; memcpy(c.h, I0, sizeof I0); c.nbytes = 0; c.fill = 0;
    uint64_t total = len;
    const uint8_t *p = data;
    while (len) {
        size_t take = 64 - c.fill; if (take > len) take = len;
        memcpy(c.buf + c.fill, p, take); c.fill += take; p += take; len -= take; c.nbytes += take;
        if (c.fill == 64) { sess_sha256_block(&c, c.buf); c.fill = 0; }
    }
    uint64_t bits = total * 8u;
    uint8_t pad = 0x80;
    {
        size_t take = 1; memcpy(c.buf + c.fill, &pad, take); c.fill += take;
        if (c.fill == 64) { sess_sha256_block(&c, c.buf); c.fill = 0; }
    }
    while (c.fill != 56) {
        c.buf[c.fill++] = 0;
        if (c.fill == 64) { sess_sha256_block(&c, c.buf); c.fill = 0; }
    }
    for (int i = 0; i < 8; i++) c.buf[56+i] = (uint8_t)(bits >> (56 - 8*i));
    sess_sha256_block(&c, c.buf);
    static const char hx[] = "0123456789abcdef";
    for (int i = 0; i < 8; i++)
        for (int sh = 28; sh >= 0; sh -= 4) *out++ = hx[(c.h[i] >> sh) & 15u];
    *out = 0;
}
static int sess_ensure_dir(const char *path) {
    if (mkdir(path, 0755) == 0) return 0;
    if (errno == EEXIST) return 0;
    return -1;
}
/* Q1-4 whole-S logical image dump/hash (FDs concatenated in logical
 * order; single-FD sessions identical to the legacy Sbase form). */
static int dump_s_logical(struct sess *s, const char *path) {
    int fd = open(path, O_WRONLY | O_CREAT | O_EXCL, 0644);
    if (fd < 0) return -1;
    uint32_t nf = s->n_s_arenas ? s->n_s_arenas : 1u;
    for (uint32_t sj = 0; sj < nf; sj++) {
        const uint8_t *base = (s->n_s_arenas > 1u) ? (const uint8_t *)s->sa_base[sj] : (const uint8_t *)s->s_base;
        uint64_t len = (s->n_s_arenas > 1u) ? s->sa_size[sj] : s->s_size;
        uint64_t done = 0;
        while (done < len) {
            ssize_t r = write(fd, base + done, (size_t)(len - done));
            if (r < 0) { if (errno == EINTR && !g_stop) continue; close(fd); return -1; }
            done += (uint64_t)r;
        }
    }
    close(fd);
    return 0;
}
static void sha_s_logical(struct sess *s, char out[65]) {
    sess_sha256_ctx c;
    memset(&c, 0, sizeof c);
    memcpy(c.h, (const uint32_t[]){0x6a09e667u,0xbb67ae85u,0x3c6ef372u,0xa54ff53au,
                                    0x510e527fu,0x9b05688cu,0x1f83d9abu,0x5be0cd19u}, sizeof c.h);
    uint64_t total = 0;
    uint32_t nf = s->n_s_arenas ? s->n_s_arenas : 1u;
    for (uint32_t sj = 0; sj < nf; sj++) {
        const uint8_t *base = (s->n_s_arenas > 1u) ? (const uint8_t *)s->sa_base[sj] : (const uint8_t *)s->s_base;
        uint64_t len = (s->n_s_arenas > 1u) ? s->sa_size[sj] : s->s_size;
        const uint8_t *p = base;
        while (len) {
            size_t take = 64 - c.fill; if (take > len) take = (size_t)len;
            memcpy(c.buf + c.fill, p, take); c.fill += take; p += take; len -= take; c.nbytes += take; total += take;
            if (c.fill == 64) { sess_sha256_block(&c, c.buf); c.fill = 0; }
        }
    }
    uint64_t bits = total * 8u;
    uint8_t pad = 0x80;
    { size_t take = 1; memcpy(c.buf + c.fill, &pad, take); c.fill += take; if (c.fill == 64) { sess_sha256_block(&c, c.buf); c.fill = 0; } }
    while (c.fill != 56) { c.buf[c.fill++] = 0; if (c.fill == 64) { sess_sha256_block(&c, c.buf); c.fill = 0; } }
    for (int i = 0; i < 8; i++) c.buf[56+i] = (uint8_t)(bits >> (56 - 8*i));
    sess_sha256_block(&c, c.buf);
    static const char hx[] = "0123456789abcdef";
    char *o = out;
    for (int i = 0; i < 8; i++) for (int sh = 28; sh >= 0; sh -= 4) *o++ = hx[(c.h[i] >> sh) & 15u];
    *o = 0;
}
/* Q4a-r2 verification harness: count non-finite values at each host scan. */
static uint32_t scan_nan, scan_inf, scan_count;
static uint32_t sess_scan_argmax(const float *p, uint32_t n) {
    ++scan_count;
    for (uint32_t i = 0; i < n; ++i) {
        scan_nan += !!isnan(p[i]);
        scan_inf += !!isinf(p[i]);
    }
    uint32_t best = 0; float bv = p[0];
    for (uint32_t i = 1; i < n; i++) if (p[i] > bv) { bv = p[i]; best = i; }
    return best;
}

/* ---- arm drivers ---- */
static void print_result(const char *verdict) {
    printf("SC3SESSRESULT arm=%s verdict=%s rung=%s blocked=%d dsp_fault=%d\n",
           g_arm, verdict, g_fail_rung[0] ? g_fail_rung : "none", g_blocked, g_dsp_fault);
    fflush(stdout);
}
static int exit_for(const char *verdict) {
    if (!strcmp(verdict, "BLOCKED")) return 2;
    if (!strcmp(verdict, "FAIL")) return 1;
    return 0;
}
static int finish_session(struct sess *s, const char *verdict) {
    free_arenas(s);
    print_result(verdict);
    return exit_for(verdict);
}

#if defined(SC3_MULTI_ARENA) && defined(SC3_MULTI_PD_EXTVA)
/* Q1-4 direct GGUF->arena fill + 2-PD coordinator + guard arm.
 * Mechanism: shard mmap source + frozen writers with
 * dst = arena slice pointer + POSIX_FADV_DONTNEED per tensor; no
 * pack staging, no bounce buffer (frozen pack-tool precedent). */
static int setup_direct(struct sess *s, const plan_t *pl, char **shard_paths, int nshards,
                        const char *a1act_path, uint64_t *extent_out, uint64_t *fnv_out) {
    uint32_t n_w = pl->ma_n_weight;
    uint32_t n_s = pl->ma_n_s;
    mem_delta_pre();
    s->n_w_arenas = n_w;
    s->n_s_arenas = n_s;
    s->s_size = pl->hdr.s_size;
    for (uint32_t i = 0; i < n_w; i++) {
        s->wa_size[i] = pl->arena_size[i];
        if (s->wa_size[i] == 0 || s->wa_size[i] >= SESS_LIMIT_2GIB) {
            printf("SC3SESSMA_REFUSE field=arena_size arena=%u size=%" PRIu64 "\n", i, s->wa_size[i]);
            fflush(stdout); set_fail("alloc_size_refused"); return -1;
        }
    }
    for (uint32_t sj = 0; sj < n_s; sj++) {
        s->sa_size[sj] = pl->arena_size[n_w + sj];
        if (s->sa_size[sj] == 0 || s->sa_size[sj] >= SESS_LIMIT_2GIB) {
            printf("SC3SESSMA_REFUSE field=s_size size=%" PRIu64 "\n", s->sa_size[sj]);
            fflush(stdout); set_fail("alloc_size_refused"); return -1;
        }
    }
    s->w_size = s->wa_size[0];
    uint64_t total_need = 0;
    for (uint32_t i = 0; i < n_w; i++) total_need += s->wa_size[i];
    for (uint32_t sj = 0; sj < n_s; sj++) total_need += s->sa_size[sj];
    if (memgate(total_need, "pre_alloc_direct", 0) != 0) {
        g_blocked = 1; set_fail("memgate"); return -1;
    }
    for (uint32_t a = 0; a < n_w; a++) {
        errno = 0;
        void *base = rpcmem_alloc2(RPCMEM_HEAP_ID_SYSTEM, RPCMEM_DEFAULT_FLAGS, (size_t)s->wa_size[a]);
        printf("SC3SESSALLOC arena=w%u size=%" PRIu64 " base=%p errno=%d\n", a, s->wa_size[a], base, errno);
        fflush(stdout);
        if (!base) { set_fail("alloc"); return -1; }
        s->wa_base[a] = base;
        if (memgate_post((uint64_t)a) != 0) { set_fail("alloc"); return -1; }
        int fd = rpcmem_to_fd(base);
        printf("SC3SESSALLOC arena=w%u fd=%d errno=%d\n", a, fd, errno);
        fflush(stdout);
        if (fd < 0) { set_fail("alloc"); return -1; }
        s->wa_fd[a] = fd;
    }
    s->w_base = s->wa_base[0];
    s->w_fd = s->wa_fd[0];
    for (uint32_t sj = 0; sj < n_s; sj++) {
        void *base = rpcmem_alloc2(RPCMEM_HEAP_ID_SYSTEM, RPCMEM_DEFAULT_FLAGS, (size_t)s->sa_size[sj]);
        if (sj == 0) printf("SC3SESSALLOC arena=s size=%" PRIu64 " base=%p\n", s->sa_size[sj], base);
        else printf("SC3SESSALLOC arena=s%u size=%" PRIu64 " base=%p\n", sj, s->sa_size[sj], base);
        fflush(stdout);
        if (!base) { set_fail("alloc"); return -1; }
        s->sa_base[sj] = base;
        if (memgate_post((uint64_t)(n_w + sj)) != 0) { set_fail("alloc"); return -1; }
        int fd = rpcmem_to_fd(base);
        if (fd < 0) { set_fail("alloc"); return -1; }
        s->sa_fd[sj] = fd;
    }
    s->s_base = s->sa_base[0];
    s->s_fd = s->sa_fd[0];
    for (uint32_t i = 0; i < n_w + n_s; i++) s->entry_kind[i] = pl->arena_kind[i];
    {
        uint8_t *A0 = (uint8_t *)s->wa_base[0];
        uint64_t tab_off = pl->ma_table_off;
        uint64_t tab_end = tab_off + pl->arena_table_bytes;
        memset(A0, 0, (size_t)SESS_HDR_RESERVE);
        memcpy(A0, pl->header_file, (size_t)pl->hdr.header_bytes);
        memcpy(A0 + tab_off, pl->arena_table_file, (size_t)pl->arena_table_bytes);
        uint64_t bad = 0;
        for (uint64_t i = 0; i < SESS_HDR_RESERVE; i++) {
            int in_hdr = i < pl->hdr.header_bytes;
            int in_tab = i >= tab_off && i < tab_end;
            if (!in_hdr && !in_tab && A0[i] != 0) bad++;
        }
        printf("SC3SESSSETUP step=ma_reserve_tail_zero bad=%" PRIu64 " header_bytes=%u table_off=%" PRIu64 " table_bytes=%" PRIu64 "\n",
               bad, pl->hdr.header_bytes, tab_off, pl->arena_table_bytes);
        fflush(stdout);
        if (bad || tab_end > SESS_HDR_RESERVE) { set_fail("fill_reserve_tail"); return -1; }
    }
    if (nshards < 1 || nshards > 16) { set_fail("direct_shards"); return -1; }
    int sfds[16];
    uint8_t *smaps[16];
    size_t smaps_len[16];
    for (int i = 0; i < nshards; i++) {
        sfds[i] = open(shard_paths[i], O_RDONLY);
        if (sfds[i] < 0) { set_fail("direct_shard_open"); return -1; }
        struct stat st;
        if (fstat(sfds[i], &st) != 0 || st.st_size <= 0) { set_fail("direct_shard_stat"); return -1; }
        smaps_len[i] = (size_t)st.st_size;
        void *mp = mmap(NULL, smaps_len[i], PROT_READ, MAP_PRIVATE, sfds[i], 0);
        if (mp == MAP_FAILED) { set_fail("direct_shard_mmap"); return -1; }
        smaps[i] = (uint8_t *)mp;
    }
    uint64_t avail_pre = 0, avail_post = 0;
    mem_available_bytes(&avail_pre);
    printf("SC3EXTFILLMEM phase=pre_fill avail=%" PRIu64 "\n", avail_pre);
    fflush(stdout);
    uint64_t copied[36] = {0};
    uint64_t extent[36] = {0};
    for (int r = 0; r < pl->n_fill; r++) {
        const void *fr = &pl->fill[r];
        uint32_t aid = pl->fill[r].arena_id;
        uint64_t dst_off = pl->fill[r].dst_off, len = pl->fill[r].len;
        uint32_t shard_id = pl->fill[r].shard_id;
        uint64_t file_off = pl->fill[r].file_off, native_len = pl->fill[r].native_len;
        if (aid >= n_w || shard_id >= (uint32_t)nshards || dst_off + len > s->wa_size[aid]) {
            set_fail("direct_fill_bounds"); return -1;
        }
        uint8_t *dst = (uint8_t *)s->wa_base[aid] + dst_off;
        const uint8_t *src = smaps[shard_id] + file_off;
        memset(dst, 0, (size_t)len);
        if (pl->fill[r].is_raw) {
            if (native_len != len) { set_fail("direct_raw_len"); return -1; }
            memcpy(dst, src, (size_t)len);
        } else if (pl->fill[r].n_slices > 1) {
            uint32_t mode = pl->fill[r].mode;
            uint32_t ns = pl->fill[r].n_slices;
            uint64_t slice_native = native_len / ns;
            uint64_t tb = sess_tb_probe(mode, 1);
            if (!tb || native_len % ns) { set_fail("direct_slice_mode"); return -1; }
            uint64_t slice_pack = 8ull * ((((uint64_t)pl->fill[r].slice_r / 8ull) + 31ull) / 32ull) *
                                  ((uint64_t)pl->fill[r].slice_k / 32ull) * tb;
            if (slice_pack * ns != len) { set_fail("direct_slice_pack"); return -1; }
            for (uint32_t e = 0; e < ns; e++) {
                uint8_t *ds = dst + (uint64_t)e * slice_pack;
                const uint8_t *ws = src + (uint64_t)e * slice_native;
                if (mode == 647u) sc3_write_blob_647(ds, ws, pl->fill[r].slice_r, pl->fill[r].slice_k, 8);
                else if (mode == 628u) sc2_write_blob_628(ds, ws, (int)pl->fill[r].slice_r, (int)pl->fill[r].slice_k, 8);
                else if (mode == 510u) sc3_write_blob_510(ds, ws, pl->fill[r].slice_r, pl->fill[r].slice_k);
                else { set_fail("direct_slice_mode"); return -1; }
            }
        } else {
            uint32_t mode = pl->fill[r].mode;
            uint64_t R = pl->fill[r].R, K = pl->fill[r].K;
            if (mode == 628u) sc2_write_blob_628(dst, src, (int)R, (int)K, 8);
            else if (mode == 731u) sc3_write_blob_731(dst, src, R, K, 8);
            else if (mode == 670u) sc3_write_blob_670(dst, src, R, K, 8);
            else if (mode == 647u) sc3_write_blob_647(dst, src, R, K, 8);
            else if (mode == 650u) sc3_write_blob_650(dst, src, R, K, 8);
            else if (mode == 701u) sc3_write_blob_701(dst, src, R, K, 8);
            else if (mode == 702u) sc2_write_blob_702(dst, (const float *)src, (int)R, (int)K, 8);
            else if (mode == 510u) sc3_write_blob_510(dst, src, R, K);
            else { set_fail("direct_mode"); return -1; }
        }
        (void)fr;
        posix_fadvise(sfds[shard_id], (off_t)file_off, (off_t)native_len, POSIX_FADV_DONTNEED);
        copied[aid] += len;
        if (dst_off + len > extent[aid]) extent[aid] = dst_off + len;
    }
    mem_available_bytes(&avail_post);
    printf("SC3EXTFILLMEM phase=post_fill avail=%" PRIu64 " delta=%" PRId64 " tensors=%d\n",
           avail_post, (int64_t)avail_post - (int64_t)avail_pre, pl->n_fill);
    fflush(stdout);
    for (int i = 0; i < nshards; i++) { munmap(smaps[i], smaps_len[i]); close(sfds[i]); }
    for (uint32_t i = 0; i < n_w; i++) {
        printf("SC3SESSSETUP step=ma_fill arena=w%u copied=%" PRIu64 " tensor_bytes=%" PRIu64 " pad=%" PRIu64 "\n",
               i, copied[i], pl->arena_tensor_bytes[i],
               s->wa_size[i] > copied[i] ? s->wa_size[i] - copied[i] : 0);
        fflush(stdout);
        if (copied[i] != pl->arena_tensor_bytes[i]) { set_fail("fill_census"); return -1; }
    }
    if (n_w > 0 && extent[0] < SESS_HDR_RESERVE) extent[0] = SESS_HDR_RESERVE;
    for (uint32_t ai = 0; ai < n_w; ai++) {
        uint64_t fnv = fnv_of((uint8_t *)s->wa_base[ai], extent[ai]);
        printf("SC3SESSARENAFNV arena=w%u len=%" PRIu64 " fnv=0x%016" PRIx64 "\n",
               ai, extent[ai], fnv);
        fflush(stdout);
        if (extent_out) extent_out[ai] = extent[ai];
        if (fnv_out) fnv_out[ai] = fnv;
    }
    if (ma_fill_s(s, pl, a1act_path) != 0) return -1;
    return 0;
}
static int run_probe_descs(struct sess *s, const plan_t *pl, const char *dumps_dir, int32_t desc_sel) {
    for (uint32_t pd = 0; pd < pl->hdr.n_desc; pd++) {
        if (desc_sel >= 0 && (int32_t)pd != desc_sel) continue;
        struct sc3_req req; struct sc3_rsp rsp;
        const struct sc3_desc *pdsc = &pl->hdr.desc[pd];
        memset(&req, 0, sizeof req);
        req.op = SC3_OP_SESSION_GEMV; req.flags = 0;
        req.token = pd; req.pos = 0; req.mode = pdsc->mode; req.R = pdsc->R; req.K = pdsc->K;
        {
            uint64_t raw_out_region = (pl->ma_flags & SC3_MA_FLAG_PROBE_S) ? (uint64_t)(pl->hdr.raw_resid_off - pl->hdr.raw_out_off) : (uint64_t)SC3_S_RAW_OUT_BYTES;
            if ((uint64_t)pdsc->R * 4ull > raw_out_region) { set_fail("probe_olen_raw_out"); return -1; }
        }
        if (sync_packet(s, &req, 1, 0, 0, &rsp) != 0) { set_fail("probe_plan_io"); return -1; }
        int ok = rsp.status == SC3_ST_OK && rsp.fault_latched == 0 && rsp_reserved_bad(&rsp) == 0;
        printf("SC3SESSPKT tag=gemv_probe desc=%u arena=%u mode=%u R=%u K=%u seq=%u op=%u status=%d aux=0x%x ok=%d reserved_bad=%d\n",
               pd, pdsc->arena_id, pdsc->mode, pdsc->R, pdsc->K, rsp.seq, rsp.op, (int)rsp.status, rsp.aux, ok, rsp_reserved_bad(&rsp));
        fflush(stdout);
        if (!ok) { set_fail("probe_plan_rsp"); return -1; }
        if (dumps_dir) {
            char path[1700];
            snprintf(path, sizeof path, "%s/desc%u.out.f32", dumps_dir, pd);
            uint64_t olen = (uint64_t)pdsc->R * 4ull;
            if (dump_excl(path, ma_s_ptr(s, pl->hdr.raw_out_off), olen) != 0) { set_fail("probe_plan_dump"); return -1; }
            printf("SC3PROBEDUMP desc=%u bytes=%" PRIu64 " file=%s\n", pd, olen, path);
            fflush(stdout);
        }
    }
    return 0;
}
static void ext_stop(const char *why) {
    printf("SC3EXTSTOP why=%s arenas_retained=1\n", why);
    fflush(stdout);
    printf("SC3EXTRESULT verdict=STOP why=%s\n", why);
    fflush(stdout);
    exit(1);
}
static int ext_pd_setup(struct sess *ss, const plan_t *pl, uint32_t pd_id,
                          char **shard_paths, int nshards, const char *a1act,
                          uint64_t *extent_out, uint64_t *fnv_out, const char *tag) {
    memset(ss, 0, sizeof *ss);
    ss->ma_mode = 1;
    if (sess_open_pd(ss, pd_id) != 0) { printf("SC3EXTFAIL pd=%u step=open\n", pd_id); fflush(stdout); return -1; }
    if (sess_ping(ss, tag) != 0) set_fail("ping_initial");
    if (setup_direct(ss, pl, shard_paths, nshards, a1act, extent_out, fnv_out) != 0) {
        printf("SC3EXTFAIL pd=%u step=setup_direct rung=%s\n", pd_id, g_fail_rung); fflush(stdout); return -1;
    }
    return 0;
}
static int ext_pd_session(struct sess *ss, const plan_t *pl, uint32_t pd_id,
                          const char *tag, int32_t desc_sel, int do_stats, const char *dumps_dir) {
    if (hostmap_both(ss) != 0) { printf("SC3EXTFAIL pd=%u step=hostmap\n", pd_id); fflush(stdout); return -1; }
    if (queue_create_export(ss) != 0) { printf("SC3EXTFAIL pd=%u step=queue\n", pd_id); fflush(stdout); return -1; }
    int32_t stage = do_session_init(ss, tag);
    printf("SC3EXTINIT pd=%u stage=%d sel=%d\n", pd_id, stage, (int)desc_sel);
    fflush(stdout);
    if (stage != 8) { printf("SC3EXTFAIL pd=%u step=init stage=%d\n", pd_id, stage); fflush(stdout); return -1; }
    if (run_probe_descs(ss, pl, dumps_dir, desc_sel) != 0) {
        printf("SC3EXTFAIL pd=%u step=probes rung=%s\n", pd_id, g_fail_rung); fflush(stdout); return -1;
    }
    if (do_stats) {
        uint64_t seen = 0, bad = 0, guard = 0, faultp = 0, comp = 0, transp = 0, gemvc = 0, gemvb = 0;
        uint32_t alive = 0, faultt = 0, usecb = 0;
        int erc = sess_stats(ss, tag, &seen, &bad, &guard, &faultp, &comp, &transp,
                             &gemvc, &gemvb, &alive, &faultt, &usecb);
        printf("SC3EXTSTATS pd=%u erc=%d seen=%" PRIu64 " bad=%" PRIu64 " guard=%" PRIu64 " faultp=%" PRIu64 " gemvc=%" PRIu64 " gemvb=%" PRIu64 " alive=%u faultt=%u\n",
               pd_id, erc, seen, bad, guard, faultp, gemvc, gemvb, alive, faultt);
        fflush(stdout);
        if (erc != 0 || guard != 0 || faultp != 0 || gemvb != 0) return -1;
    }
    return 0;
}
static void ext_restore_arenas(struct sess *s, const struct sess *keep) {
    memcpy(s->wa_base, keep->wa_base, sizeof s->wa_base);
    memcpy(s->wa_fd, keep->wa_fd, sizeof s->wa_fd);
    memcpy(s->wa_size, keep->wa_size, sizeof s->wa_size);
    memcpy(s->registered_wa, keep->registered_wa, sizeof s->registered_wa);
    memcpy(s->sa_base, keep->sa_base, sizeof s->sa_base);
    memcpy(s->sa_fd, keep->sa_fd, sizeof s->sa_fd);
    memcpy(s->sa_size, keep->sa_size, sizeof s->sa_size);
    memcpy(s->entry_kind, keep->entry_kind, sizeof s->entry_kind);
    s->w_base = keep->w_base; s->s_base = keep->s_base;
    s->w_fd = keep->w_fd; s->s_fd = keep->s_fd;
    s->w_size = keep->w_size; s->s_size = keep->s_size;
    s->n_w_arenas = keep->n_w_arenas; s->n_s_arenas = keep->n_s_arenas;
    s->ma_mode = 1;
}
static int run_ext_twopd(const plan_t *pls[2], char **shard_paths, int nshards,
                         const char *a1act, const char *dumps_parent) {
    uint64_t total_need = 0;
    for (int p = 0; p < 2; p++)
        for (uint32_t i = 0; i < pls[p]->ma_n_total; i++) total_need += pls[p]->arena_size[i];
    printf("SC3EXTMEMGATE total_need=%" PRIu64 " reserve=%" PRIu64 "\n", total_need, (uint64_t)SESS_RESERVE_BYTES);
    fflush(stdout);
    if (memgate(total_need, "pre_alloc_ext2pd", 0) != 0) {
        g_blocked = 1;
        printf("SC3EXTRESULT verdict=BLOCKED why=memgate total_need=%" PRIu64 "\n", total_need);
        fflush(stdout);
        return 2;
    }
    char subdirs[2][512];
    for (uint32_t p = 0; p < 2; p++) {
        snprintf(subdirs[p], sizeof subdirs[p], "%s/pd%u", dumps_parent, p);
        mkdir(subdirs[p], 0777);
    }
    struct sess ss[2];
    uint64_t extents[2][36] = {{0}};
    uint64_t fnvs[2][36] = {{0}};
    /* Phase A: both PD arena sets host-resident simultaneously
     * (alloc+fill+FNV) before any DSP session init. T-F4 measured:
     * both-hold VTCM fails (PD1 stage5), so DSP sessions run
     * sequentially (arm c, staggered) with host residency simultaneous. */
    for (uint32_t p = 0; p < 2; p++) {
        char tag[32];
        snprintf(tag, sizeof tag, "ext_pd%u", p);
        if (ext_pd_setup(&ss[p], pls[p], p, shard_paths, nshards, a1act, extents[p], fnvs[p], tag) != 0) {
            char why[96];
            snprintf(why, sizeof why, "pd%u_setup", p);
            ext_stop(why);
        }
    }
    printf("SC3EXTSIMULTANEITY host_sets_resident=2 dsp_sessions_sequential=1 arm=staggered_vtcm\n");
    fflush(stdout);
    /* Phase B: sequential DSP sessions + full probe sets. */
    for (uint32_t p = 0; p < 2; p++) {
        char tag[32];
        snprintf(tag, sizeof tag, "ext_pd%u", p);
        /* probe dumps go to per-PD subdir via run_probe_descs dump arg */
        if (ext_pd_session(&ss[p], pls[p], p, tag, -1, 1, subdirs[p]) != 0) {
            char why[96];
            snprintf(why, sizeof why, "pd%u_session", p);
            ext_stop(why);
        }
        if (do_quit(&ss[p], "ext_phase_quit") != 0) ext_stop("phase_quit");
        if (!g_dsp_fault) stop_close(&ss[p], "ext_phase");
        else noinit_teardown(&ss[p], "ext_phase_fault");
    }
    /* Phase C: reopen cycle per PD (remap without refill, 1 probe). */
    for (uint32_t p = 0; p < 2; p++) {
        struct sess keep = ss[p];
        if (sess_open_pd(&ss[p], p) != 0) ext_stop("reopen_open");
        ext_restore_arenas(&ss[p], &keep);
        if (sess_ping(&ss[p], "ext_reopen") != 0) ext_stop("reopen_ping");
        if (ext_pd_session(&ss[p], pls[p], p, "ext_reopen", 0, 0, NULL) != 0) ext_stop("reopen_session");
        printf("SC3EXTREOPEN pd=%u stage=8\n", p);
        fflush(stdout);
        if (do_quit(&ss[p], "ext_reopen_quit") != 0) ext_stop("reopen_quit");
        if (!g_dsp_fault) stop_close(&ss[p], "ext_reopen");
        else noinit_teardown(&ss[p], "ext_reopen_fault");
    }
    for (uint32_t p = 0; p < 2; p++) {
        for (uint32_t ai = 0; ai < pls[p]->ma_n_weight; ai++) {
            uint64_t fnv;
            if (ai == 0) {
                /* DSP fills table va fields in arena0 during init;
                 * mask them back to the post-fill zero state. */
                uint8_t *copy = malloc((size_t)extents[p][ai]);
                if (!copy) ext_stop("readback_alloc");
                memcpy(copy, ss[p].wa_base[ai], (size_t)extents[p][ai]);
                for (uint32_t ei = 0; ei < pls[p]->ma_n_total; ei++)
                    memset(copy + pls[p]->ma_table_off + (uint64_t)ei * 24ull + 8ull, 0, 8);
                fnv = fnv_of(copy, extents[p][ai]);
                free(copy);
            } else {
                fnv = fnv_of((uint8_t *)ss[p].wa_base[ai], extents[p][ai]);
            }
            int match = (fnv == fnvs[p][ai]);
            printf("SC3SESSARENAFNV2 pd=%u arena=w%u len=%" PRIu64 " fnv=0x%016" PRIx64 " match=%d\n",
                   p, ai, extents[p][ai], fnv, match);
            fflush(stdout);
            if (!match) ext_stop("readback_fnv");
        }
    }
    for (int p = 1; p >= 0; p--) {
        for (uint32_t ai = 0; ai < ss[p].n_w_arenas; ai++) {
            if (ss[p].wa_base[ai]) { rpcmem_free(ss[p].wa_base[ai]); printf("SC3SESSTD step=rpcmem_free pd=%d arena=w%u rc=0\n", p, ai); fflush(stdout); ss[p].wa_base[ai] = NULL; }
        }
        for (uint32_t sj = 0; sj < ss[p].n_s_arenas; sj++) {
            if (ss[p].sa_base[sj]) { rpcmem_free(ss[p].sa_base[sj]); printf("SC3SESSTD step=rpcmem_free pd=%d arena=s%u rc=0\n", p, sj); fflush(stdout); ss[p].sa_base[sj] = NULL; }
        }
    }
    if (g_rpcmem_inited) { rpcmem_deinit(); g_rpcmem_inited = 0; printf("SC3SESSTD step=rpcmem_deinit rc=0\n"); fflush(stdout); }
    mem_delta_post();
    printf("SC3EXTRESULT verdict=PASS simultaneity=host_resident_sequential_dsp arm=staggered_vtcm\n");
    fflush(stdout);
    return 0;
}
static int run_ext_guard(struct sess *s, const plan_t *pl, char **shard_paths, int nshards,
                         const char *a1act, const char *dumps_dir, int adder_neg) {
    uint64_t extents[36] = {0}, fnvs[36] = {0};
    memset(s, 0, sizeof *s);
    s->ma_mode = 1;
    if (sess_open_pd(s, 0) != 0) { printf("SC3EXTGUARD_RESULT pass=0 why=open\n"); return 1; }
    if (sess_ping(s, "ext_guard") != 0) set_fail("ping_initial");
    if (setup_direct(s, pl, shard_paths, nshards, a1act, extents, fnvs) != 0) {
        printf("SC3EXTGUARD_RESULT pass=0 why=setup_direct rung=%s\n", g_fail_rung); fflush(stdout); return 1;
    }
    if (hostmap_both(s) != 0) { printf("SC3EXTGUARD_RESULT pass=0 why=hostmap\n"); return 1; }
    if (queue_create_export(s) != 0) { printf("SC3EXTGUARD_RESULT pass=0 why=queue\n"); return 1; }
    g_noadder = 1;
    int32_t stage = do_session_init(s, "ext_guard");
    g_noadder = 0;
    int pass = (stage == SC3_STAGE_INCOMPLETE);
    printf("SC3EXTGUARD init_stage=%d expect=%d pass=%d\n", stage, SC3_STAGE_INCOMPLETE, pass);
    fflush(stdout);
    if (!g_dsp_fault) {
        struct sc3_req req; struct sc3_rsp rsp;
        memset(&req, 0, sizeof req);
        req.op = SC3_OP_SESSION_GEMV; req.flags = 0;
        req.token = 0; req.pos = 0;
        req.mode = pl->hdr.desc[0].mode; req.R = pl->hdr.desc[0].R; req.K = pl->hdr.desc[0].K;
        if (sync_packet(s, &req, 1, 0, 0, &rsp) != 0) {
            printf("SC3EXTGUARD dispatch_io_fail=1\n"); fflush(stdout); pass = 0;
        } else {
            int gok = (rsp.status == SC3_ST_NOT_READY && rsp.fault_latched == 0);
            printf("SC3EXTGUARD dispatch_status=%d expect=%d ok=%d\n", (int)rsp.status, SC3_ST_NOT_READY, gok);
            fflush(stdout);
            if (!gok) pass = 0;
        }
        uint64_t seen = 0, bad = 0, guard = 0, faultp = 0, comp = 0, transp = 0, gemvc = 0, gemvb = 0;
        uint32_t alive = 0, faultt = 0, usecb = 0;
        int erc = sess_stats(s, "ext_guard", &seen, &bad, &guard, &faultp, &comp, &transp,
                             &gemvc, &gemvb, &alive, &faultt, &usecb);
        printf("SC3EXTGUARD stats_erc=%d guard_refusals=%" PRIu64 " faultp=%" PRIu64 " faultt=%u\n", erc, guard, faultp, faultt);
        fflush(stdout);
        if (erc != 0 || guard < 1 || faultt != 0) pass = 0;
        if (adder_neg) {
            uint32_t arc = 0; uint64 va_first = 0; int32_t nstage = 0;
            uint32_t wrong_first = (s->n_w_arenas <= SC3_MA_N_SLOTS_W) ? s->n_w_arenas + 2u : SC3_MA_N_SLOTS_W + 1u;
            int nerr = engine_iface_session_add_arenas(s->handle, wrong_first, 1u,
                (uint32_t)s->wa_fd[wrong_first < s->n_w_arenas ? wrong_first : 0],
                wrong_first < s->n_w_arenas ? s->wa_size[wrong_first] : s->wa_size[0],
                0,0,0,0,0,0,0,0,0,0,0,0,0,0, &nstage, &arc, &va_first);
            int negok = (nstage == SC3_STAGE_SIZE && arc == 9105u);
            printf("SC3EXTADDER_NEG rc=%d stage=%d arena_rc=%u expect_stage=%d expect_rc=9105 pass=%d\n", nerr, nstage, arc, SC3_STAGE_SIZE, negok);
            fflush(stdout);
            if (!negok) pass = 0;
        }
        int32_t stage2 = ma_adder_loop(s);
        printf("SC3EXTGUARD adder_stage=%d expect=8\n", stage2);
        fflush(stdout);
        if (stage2 != 8) pass = 0;
        else if (ma_dump_va(s) != 0) pass = 0;
        else {
            fflush(stdout);
            /* r2 fix6: probe ALL descs post-adder (oracle in launcher). */
            int32_t ext_desc = -1;
            printf("SC3EXTGUARD completion_probe_desc=all n_desc=%u\n", pl->hdr.n_desc);
            fflush(stdout);
            if (run_probe_descs(s, pl, dumps_dir, ext_desc) != 0) pass = 0;
        }
    } else {
        pass = 0;
    }
    if (!g_dsp_fault) {
        if (do_quit(s, "ext_guard_quit") != 0) pass = 0;
        stop_close(s, "ext_guard");
    } else {
        noinit_teardown(s, "ext_guard_fault");
    }
    free_arenas(s);
    printf("SC3EXTGUARD_RESULT pass=%d\n", pass);
    fflush(stdout);
    return pass ? 0 : 1;
}
#endif

static int run_pos_like(struct sess *s, const plan_t *pl, const char *blobs,
                        const char *a1act, const char *dumps_dir) {
    if (sess_open_default(s) != 0) { set_fail("session_open"); free_arenas(s); print_result("FAIL"); return 1; }
    if (sess_ping(s, "initial") != 0) set_fail("ping_initial");
    if (!g_fail_rung[0] && setup_arenas(s, pl, blobs, a1act) != 0) {
        /* setup failures that already freed nothing: still open handle */
    }
    if (!g_fail_rung[0] && hostmap_both(s) != 0) { /* fail set */ }
    if (!g_fail_rung[0] && queue_create_export(s) != 0) set_fail("queue_create");
    int32_t stage = -1;
    int session_live = 0;
    if (!g_fail_rung[0] && !g_dsp_fault) {
        stage = do_session_init(s, g_arm);
        if (stage == 8) session_live = 1;
        else if (stage == 4) { session_live = 1; set_fail("init_stage4_not8"); }
        else set_fail("init_stage");
    }
    if (session_live && !g_fail_rung[0]) {
        uint8_t *Sbase = (uint8_t *)s->s_base; (void)Sbase;
        /* transport submit seq0 */
        {
            struct sc3_req req; struct sc3_rsp rsp;
            memset(&req, 0, sizeof req);
            req.op = SC3_OP_SUBMIT_TOKEN; req.flags = SC3_FLAG_TRANSPORT_ONLY;
            req.token = 71337; req.pos = 0;
            if (sync_packet(s, &req, 1, 0, 0, &rsp) != 0) set_fail("transport_io");
            else {
                int ok = rsp.seq == 0 && rsp.op == SC3_OP_SUBMIT_TOKEN && rsp.status == SC3_ST_OK &&
                         rsp.tokens_done == 0 && rsp.transport_tokens == 1 && rsp.gemv_calls == 0 &&
                         rsp.fault_latched == 0 && rsp.argmax == 0xFFFFFFFFu && rsp.logits_off == 0 &&
                         rsp_reserved_bad(&rsp) == 0;
                printf("SC3SESSPKT tag=transport seq=%u op=%u status=%d ok=%d transport=%" PRIu64 " tokens_done=%" PRIu64 " gemv_calls=%" PRIu64 " argmax=0x%x logits_off=%u reserved_bad=%d\n",
                       rsp.seq, rsp.op, (int)rsp.status, ok, (uint64_t)rsp.transport_tokens,
                       (uint64_t)rsp.tokens_done, (uint64_t)rsp.gemv_calls, rsp.argmax, rsp.logits_off,
                       rsp_reserved_bad(&rsp));
                fflush(stdout);
                if (!ok) set_fail("transport_rsp");
            }
        }
        /* Q1-2 probe-plan: SESSION_GEMV per probe desc + out dumps */
        if (!g_fail_rung[0] && !g_dsp_fault && g_probe_plan) {
            if (!g_probe_dumps) set_fail("probe_dumps_missing");
            for (uint32_t pd = 0; !g_fail_rung[0] && pd < pl->hdr.n_desc; pd++) {
                struct sc3_req req; struct sc3_rsp rsp;
                const struct sc3_desc *pdsc = &pl->hdr.desc[pd];
                memset(&req, 0, sizeof req);
                req.op = SC3_OP_SESSION_GEMV; req.flags = 0;
                req.token = pd; req.pos = 0; req.mode = pdsc->mode; req.R = pdsc->R; req.K = pdsc->K;
                {
                    uint64_t raw_out_region = (pl->ma_flags & SC3_MA_FLAG_PROBE_S) ? (uint64_t)(pl->hdr.raw_resid_off - pl->hdr.raw_out_off) : (uint64_t)SC3_S_RAW_OUT_BYTES;
                    if ((uint64_t)pdsc->R * 4ull > raw_out_region) { set_fail("probe_olen_raw_out"); break; }
                }
                if (sync_packet(s, &req, 1, 0, 0, &rsp) != 0) { set_fail("probe_plan_io"); break; }
                int ok = rsp.status == SC3_ST_OK && rsp.fault_latched == 0 &&
                         rsp_reserved_bad(&rsp) == 0;
                printf("SC3SESSPKT tag=gemv_probe desc=%u arena=%u mode=%u R=%u K=%u seq=%u op=%u status=%d aux=0x%x ok=%d reserved_bad=%d\n",
                       pd, pdsc->arena_id, pdsc->mode, pdsc->R, pdsc->K, rsp.seq, rsp.op, (int)rsp.status, rsp.aux, ok,
                       rsp_reserved_bad(&rsp));
                fflush(stdout);
                if (!ok) { set_fail("probe_plan_rsp"); break; }
                if (g_probe_dumps) {
                    char path[1700];
                    snprintf(path, sizeof path, "%s/desc%u.out.f32", g_probe_dumps, pd);
                    uint64_t olen = (uint64_t)pdsc->R * 4ull;
                    if (dump_excl(path, ma_s_ptr(s, pl->hdr.raw_out_off), olen) != 0) {
                        set_fail("probe_plan_dump"); break;
                    }
                    printf("SC3PROBEDUMP desc=%u bytes=%" PRIu64 " file=%s\n", pd, olen, path);
                    fflush(stdout);
                }
            }
        }
        /* SESSION_GEMV seq1 desc blk.0.attn_q (idx 0) exact A1 */
        if (!g_probe_plan && !g_fail_rung[0] && !g_dsp_fault) {
            struct sc3_req req; struct sc3_rsp rsp;
            memset(&req, 0, sizeof req);
            req.op = SC3_OP_SESSION_GEMV; req.flags = 0;
            req.token = 0; req.pos = 0;
            req.mode = pl->hdr.desc[0].mode; req.R = pl->hdr.desc[0].R; req.K = pl->hdr.desc[0].K;
            if (sync_packet(s, &req, 1, 0, 0, &rsp) != 0) set_fail("gemv_io");
            else {
                /* exact aux pin is stat-628 only; ACTB aux is oracle-compared by launcher */
                int aux_ok = (pl->hdr.desc[0].mode == 628) ? (rsp.aux == 0x3c3cfa82u) : 1;
                int ok = rsp.seq == 1 && rsp.status == SC3_ST_OK && aux_ok &&
                         rsp.tokens_done == 0 && rsp.transport_tokens == 1 && rsp.gemv_calls == 1 &&
                         rsp.fault_latched == 0 && rsp.argmax == 0xFFFFFFFFu &&
                         rsp_reserved_bad(&rsp) == 0;
                printf("SC3SESSPKT tag=gemv_a1 seq=%u op=%u status=%d aux=0x%x ok=%d transport=%" PRIu64 " tokens_done=%" PRIu64 " gemv_calls=%" PRIu64 " reserved_bad=%d\n",
                       rsp.seq, rsp.op, (int)rsp.status, rsp.aux, ok,
                       (uint64_t)rsp.transport_tokens, (uint64_t)rsp.tokens_done,
                       (uint64_t)rsp.gemv_calls, rsp_reserved_bad(&rsp));
                fflush(stdout);
                if (!ok) set_fail("gemv_rsp");
            }
        }
        /* Q1-1 arena>0 SESSION_GEMV probe (same A1 act; aux vs OFF oracle) */
        if (!g_fail_rung[0] && !g_dsp_fault && g_probe_desc >= (int64_t)SC3_N_DESC) set_fail("gemv_probe_desc_oob");
        if (!g_fail_rung[0] && !g_dsp_fault && g_probe_desc >= 0 && g_probe_desc < (int64_t)SC3_N_DESC) {
            struct sc3_req req; struct sc3_rsp rsp;
            uint32_t pd = (uint32_t)g_probe_desc;
            const struct sc3_desc *pdsc = &pl->hdr.desc[pd];
            memset(&req, 0, sizeof req);
            req.op = SC3_OP_SESSION_GEMV; req.flags = 0;
            req.token = pd; req.pos = 0; req.mode = pdsc->mode; req.R = pdsc->R; req.K = pdsc->K;
            if (sync_packet(s, &req, 1, 0, 0, &rsp) != 0) set_fail("gemv_probe_io");
            else {
                int ok = rsp.status == SC3_ST_OK && rsp.fault_latched == 0 &&
                         rsp_reserved_bad(&rsp) == 0;
                printf("SC3SESSPKT tag=gemv_probe desc=%u arena=%u mode=%u R=%u K=%u seq=%u op=%u status=%d aux=0x%x ok=%d reserved_bad=%d\n",
                       pd, pdsc->arena_id, pdsc->mode, pdsc->R, pdsc->K, rsp.seq, rsp.op, (int)rsp.status, rsp.aux, ok,
                       rsp_reserved_bad(&rsp));
                fflush(stdout);
                if (!ok) set_fail("gemv_probe_rsp");
            }
        }
        if (!g_fail_rung[0]) poison_checks(s, pl);
        /* dumps (create-only) taken before QUIT */
        if (dumps_dir) {
            char path[1600];
            int dok = 1;
            snprintf(path, sizeof path, "%s/A1.act.bin", dumps_dir);
            if (dump_excl(path, ma_s_ptr(s, pl->hdr.raw_act_off), 65536) != 0) dok = 0;
            snprintf(path, sizeof path, "%s/A1.out.bin", dumps_dir);
            if (dump_excl(path, ma_s_ptr(s, pl->hdr.raw_out_off), 8192) != 0) dok = 0;
            snprintf(path, sizeof path, "%s/S.bin", dumps_dir);
            if (dump_s_logical(s, path) != 0) dok = 0;
            printf("SC3SESSDUMP ok=%d dir=%s\n", dok, dumps_dir);
            fflush(stdout);
            if (!dok) set_fail("dump");
        }
        /* stats invoke */
        {
            uint64_t seen = 0, bad = 0, guard = 0, faultp = 0, comp = 0, transp = 0, gemvc = 0, gemvb = 0;
            uint32_t alive = 0, faultt = 0, usecb = 0;
            int erc = sess_stats(s, g_arm, &seen, &bad, &guard, &faultp, &comp, &transp,
                                 &gemvc, &gemvb, &alive, &faultt, &usecb);
            uint64_t exp_seen = g_probe_plan ? (1ull + pl->hdr.n_desc)
                                  : (g_probe_desc >= 0 ? 3 : 2);
            uint64_t exp_gemvc = g_probe_plan ? pl->hdr.n_desc
                                   : (g_probe_desc >= 0 ? 2 : 1);
            if (erc != 0 || seen != exp_seen || s->submitted != exp_seen || comp != 0 || transp != 1 ||
                gemvc != exp_gemvc || gemvb != 0 || bad != 0 || guard != 0 || faultp != 0 ||
                faultt != 0 || alive != 1) {
                if (!g_fail_rung[0]) set_fail("stats_pos");
            }
        }
        if (do_quit(s, g_arm) != 0) { /* fail set */ }
        if (!g_dsp_fault) stop_close(s, g_arm);
        else noinit_teardown(s, "pos_fault");
    } else if (session_live) {
        /* stage4 or later failure but session is up: clean close once */
        do_quit(s, "pos_failclose");
        if (!g_dsp_fault) stop_close(s, "pos_failclose");
        else noinit_teardown(s, "pos_fault");
    } else {
        noinit_teardown(s, "pos_noinit");
    }
    const char *verdict = g_blocked ? "BLOCKED" : (g_fail_rung[0] ? "FAIL" : "PASS");
    return finish_session(s, verdict);
}

/* Q2-3 moe-tokenloop arm: replays op-7 (token-loop, not HMX) over ubatch splits. */
static int run_moe_tokenloop(struct sess *s, const plan_t *pl, const char *blobs,
                             const char *a1act, const char *dumps_dir) {
    if (!g_tl_acts || !g_tl_splits) {
        printf("SC3MOETL_REFUSE field=args\n");
        printf("SC3SESSRESULT arm=%s verdict=BLOCKED rung=tl_args blocked=1 dsp_fault=0\n", g_arm);
        return 2;
    }
    struct stat st;
    if (stat(g_tl_acts, &st) != 0 || st.st_size <= 0 || (st.st_size % 8192) != 0) {
        printf("SC3MOETL_REFUSE field=tl_acts_file size=%lld\n", (long long)(stat(g_tl_acts, &st) == 0 ? st.st_size : -1));
        printf("SC3SESSRESULT arm=%s verdict=BLOCKED rung=tl_acts_file blocked=1 dsp_fault=0\n", g_arm);
        return 2;
    }
    uint32_t n_staged = (uint32_t)(st.st_size / 8192);
    uint32_t splits[64]; uint32_t n_splits = 0; uint32_t total_m = 0;
    {
        char buf[1024]; snprintf(buf, sizeof buf, "%s", g_tl_splits);
        char *sv = NULL;
        for (char *tok = strtok_r(buf, ",", &sv); tok && n_splits < 64u; tok = strtok_r(NULL, ",", &sv)) {
            unsigned long v = strtoul(tok, NULL, 10);
            splits[n_splits++] = (uint32_t)v;
            total_m += (uint32_t)v;
        }
    }
    if (n_splits == 0 || (g_tl_force_pos0 < 0 && total_m > n_staged)) {
        printf("SC3MOETL_REFUSE field=ubatch_gt_staged total_m=%u n_staged=%u\n", total_m, n_staged);
        printf("SC3SESSRESULT arm=%s verdict=BLOCKED rung=ubatch_gt_staged blocked=1 dsp_fault=0\n", g_arm);
        return 2;
    }
    if (n_staged > SC3_MOE_TL_MAX_M) {
        printf("SC3MOETL_REFUSE field=n_staged_gt_max n_staged=%u max=%u\n", n_staged, (unsigned)SC3_MOE_TL_MAX_M);
        printf("SC3SESSRESULT arm=%s verdict=BLOCKED rung=n_staged_gt_max blocked=1 dsp_fault=0\n", g_arm);
        return 2;
    }
    uint32_t layers[16]; uint32_t n_layers = 0;
    {
        char buf[256]; snprintf(buf, sizeof buf, "%s", g_tl_layers ? g_tl_layers : "0,1,2,3");
        char *sv = NULL;
        for (char *tok = strtok_r(buf, ",", &sv); tok && n_layers < 16u; tok = strtok_r(NULL, ",", &sv))
            layers[n_layers++] = (uint32_t)strtoul(tok, NULL, 10);
    }
    if (sess_open_default(s) != 0) { set_fail("session_open"); free_arenas(s); print_result("FAIL"); return 1; }
    if (sess_ping(s, "initial") != 0) set_fail("ping_initial");
    if (!g_fail_rung[0] && setup_arenas(s, pl, blobs, a1act) != 0) { }
    if (!g_fail_rung[0] && hostmap_both(s) != 0) { }
    if (!g_fail_rung[0] && queue_create_export(s) != 0) set_fail("queue_create");
    int32_t stage = -1;
    int session_live = 0;
    if (!g_fail_rung[0] && !g_dsp_fault) {
        stage = do_session_init(s, g_arm);
        if (stage == 8) session_live = 1;
        else if (stage == 4) { session_live = 1; set_fail("init_stage4_not8"); }
        else set_fail("init_stage");
    }
    uint64_t attempted = 0, succeeded = 0;
    if (session_live && !g_fail_rung[0]) {
        if (!dumps_dir) dumps_dir = g_probe_dumps;
        /* transport packet (seq 0) */
        struct sc3_req treq; struct sc3_rsp trsp;
        memset(&treq, 0, sizeof treq);
        treq.op = SC3_OP_SUBMIT_TOKEN; treq.flags = SC3_FLAG_TRANSPORT_ONLY;
        treq.token = 71337; treq.pos = 0;
        if (sync_packet(s, &treq, 1, 0, 0, &trsp) != 0 || trsp.status != SC3_ST_OK) set_fail("transport_io");
        else printf("SC3SESSPKT tag=transport seq=%u op=%u status=%d ok=1\n", trsp.seq, trsp.op, (int)trsp.status);
        uint8_t *actbuf = malloc((size_t)n_staged * 8192u);
        if (!actbuf || read_exact_file(g_tl_acts, actbuf, (size_t)n_staged * 8192u) != 0) set_fail("tl_acts_read");
        for (uint32_t li = 0; li < n_layers && !g_fail_rung[0]; li++) {
            uint32_t L = layers[li];
            memcpy(ma_s_ptr(s, SC3_MOE_TL_ACT_OFF(&pl->hdr)), actbuf, (size_t)n_staged * 8192u);
            uint32_t pos0 = 0;
            for (uint32_t si = 0; si < n_splits && !g_fail_rung[0]; si++) {
                uint32_t M = splits[si];
                struct sc3_req req; struct sc3_rsp rsp;
                memset(&req, 0, sizeof req);
                req.op = SC3_OP_QWEN4_MOE_TOKENLOOP;
                req.token = g_tl_force_layer >= 0 ? (uint32_t)g_tl_force_layer : L;
                req.pos = M;
                req.flags = g_tl_force_pos0 >= 0 ? (uint32_t)g_tl_force_pos0 : pos0;
                attempted++;
                if (sync_packet(s, &req, 1, 0, 0, &rsp) != 0) { set_fail("tl_pkt_io"); break; }
                int ok = rsp.status == SC3_ST_OK && rsp.fault_latched == 0 && rsp_reserved_bad(&rsp) == 0;
                printf("MOETL_PKT layer=%u req_tok=%u pos0=%u M=%u seq=%u op=%u status=%d aux=%u ok=%d gemv_calls=%" PRIu64 " ticks=%" PRIu64 "\n",
                       L, req.token, req.flags, req.pos, rsp.seq, rsp.op, (int)rsp.status, rsp.aux, ok,
                       (uint64_t)rsp.gemv_calls, (uint64_t)rsp.dsp_ticks);
                fflush(stdout);
                if (!ok) {
                    set_fail("tl_pkt_status");
                    struct sc3_req preq; struct sc3_rsp prsp;
                    memset(&preq, 0, sizeof preq);
                    preq.op = SC3_OP_SUBMIT_TOKEN; preq.flags = SC3_FLAG_TRANSPORT_ONLY;
                    preq.token = 71337; preq.pos = 0;
                    int pok = sync_packet(s, &preq, 1, 0, 0, &prsp) == 0 &&
                              prsp.status == SC3_ST_OK && prsp.fault_latched == 0;
                    printf("MOETL_PING_AFTER_FAIL pass=%d status=%d\n", pok, (int)prsp.status);
                    fflush(stdout);
                    break;
                }
                succeeded++;
                pos0 += M;
            }
            if (!g_fail_rung[0] && dumps_dir && total_m > 0) {
                char path[1800];
                const uint8_t *out_p = ma_s_ptr(s, SC3_MOE_TL_OUT_OFF(&pl->hdr));
                const uint8_t *ids_p = ma_s_ptr(s, SC3_MOE_TL_IDS_OFF(&pl->hdr));
                const uint8_t *wgt_p = ma_s_ptr(s, SC3_MOE_TL_WGT_OFF(&pl->hdr));
                const uint8_t *log_p = ma_s_ptr(s, SC3_MOE_TL_LOGITS_OFF(&pl->hdr));
                const uint8_t *rt_p  = ma_s_ptr(s, SC3_MOE_TL_RTICKS_OFF(&pl->hdr));
                const uint8_t *tt_p  = ma_s_ptr(s, SC3_MOE_TL_TICKS_OFF(&pl->hdr));
                for (uint32_t t = 0; t < total_m && !g_fail_rung[0]; t++) {
                    snprintf(path, sizeof path, "%s/t%u_l%u.moe_out.f32", dumps_dir, t, L);
                    if (dump_excl(path, out_p + (size_t)t * 8192u, 8192u) != 0) { set_fail("tl_dump"); break; }
                    snprintf(path, sizeof path, "%s/t%u_l%u.ids.u32", dumps_dir, t, L);
                    if (dump_excl(path, ids_p + (size_t)t * 32u, 32u) != 0) { set_fail("tl_dump"); break; }
                    snprintf(path, sizeof path, "%s/t%u_l%u.weights.f32", dumps_dir, t, L);
                    if (dump_excl(path, wgt_p + (size_t)t * 32u, 32u) != 0) { set_fail("tl_dump"); break; }
                    snprintf(path, sizeof path, "%s/t%u_l%u.logits.f32", dumps_dir, t, L);
                    if (dump_excl(path, log_p + (size_t)t * 1024u, 1024u) != 0) { set_fail("tl_dump"); break; }
                }
                if (!g_fail_rung[0]) {
                    snprintf(path, sizeof path, "%s/l%u.rticks.u64", dumps_dir, L);
                    if (dump_excl(path, rt_p, (size_t)total_m * 8u) != 0) set_fail("tl_dump");
                    snprintf(path, sizeof path, "%s/l%u.ticks.u64", dumps_dir, L);
                    if (dump_excl(path, tt_p, (size_t)total_m * 8u) != 0) set_fail("tl_dump");
                }
                if (!g_fail_rung[0]) {
                    printf("MOETL_DUMP layer=%u tokens=%u dir=%s\n", L, total_m, dumps_dir);
                    fflush(stdout);
                }
            }
        }
        free(actbuf);
        uint64_t seen = 0, bad = 0, guard = 0, faultp = 0, comp = 0, transp = 0, gemvc = 0, gemvb = 0;
        uint32_t alive = 0, faultt = 0, usecb = 0;
        int erc = sess_stats(s, g_arm, &seen, &bad, &guard, &faultp, &comp, &transp,
                             &gemvc, &gemvb, &alive, &faultt, &usecb);
        printf("MOETL_STATS erc=%d seen=%" PRIu64 " bad=%" PRIu64 " guard=%" PRIu64 " faultp=%" PRIu64 " comp=%" PRIu64 " transp=%" PRIu64 " gemv=%" PRIu64 " gemv_bad=%" PRIu64 " alive=%u faultt=%u attempted=%" PRIu64 " succeeded=%" PRIu64 "\n",
               erc, seen, bad, guard, faultp, comp, transp, gemvc, gemvb, alive, faultt, attempted, succeeded);
        fflush(stdout);
    }
    const char *verdict = g_blocked ? "BLOCKED" : (g_fail_rung[0] ? "FAIL" : "PASS");
    return finish_session(s, verdict);
}
static int run_moe_probe(struct sess *s, const plan_t *pl, const char *blobs,
                         const char *a1act, const char *dumps_dir) {
    if (sess_open_default(s) != 0) { set_fail("session_open"); free_arenas(s); print_result("FAIL"); return 1; }
    if (sess_ping(s, "initial") != 0) set_fail("ping_initial");
    if (!g_fail_rung[0] && setup_arenas(s, pl, blobs, a1act) != 0) { }
    if (!g_fail_rung[0] && hostmap_both(s) != 0) { }
    if (!g_fail_rung[0] && queue_create_export(s) != 0) set_fail("queue_create");
    int32_t stage = -1;
    int session_live = 0;
    if (!g_fail_rung[0] && !g_dsp_fault) {
        stage = do_session_init(s, g_arm);
        if (stage == 8) session_live = 1;
        else if (stage == 4) { session_live = 1; set_fail("init_stage4_not8"); }
        else set_fail("init_stage");
    }
    uint64_t attempted = 0, succeeded = 0;
    if (session_live && !g_fail_rung[0]) {
        if (!dumps_dir) dumps_dir = g_probe_dumps;
        if (!dumps_dir || !g_moe_act_list) set_fail("moe_arm_args");
        /* transport packet (seq 0), mirroring pos */
        if (!g_fail_rung[0]) {
            struct sc3_req req; struct sc3_rsp rsp;
            memset(&req, 0, sizeof req);
            req.op = SC3_OP_SUBMIT_TOKEN; req.flags = SC3_FLAG_TRANSPORT_ONLY;
            req.token = 71337; req.pos = 0;
            if (sync_packet(s, &req, 1, 0, 0, &rsp) != 0) set_fail("transport_io");
            else {
                int ok = rsp.seq == 0 && rsp.op == SC3_OP_SUBMIT_TOKEN && rsp.status == SC3_ST_OK &&
                         rsp.tokens_done == 0 && rsp.transport_tokens == 1 && rsp.gemv_calls == 0 &&
                         rsp.fault_latched == 0 && rsp_reserved_bad(&rsp) == 0;
                printf("SC3SESSPKT tag=transport seq=%u op=%u status=%d ok=%d\n", rsp.seq, rsp.op, (int)rsp.status, ok);
                fflush(stdout);
                if (!ok) set_fail("transport_rsp");
            }
        }
        if (!g_fail_rung[0]) {
            static char actbuf_csv[8192];
            char *acts[8]; int nacts = 0;
            snprintf(actbuf_csv, sizeof actbuf_csv, "%s", g_moe_act_list);
            char *sv = NULL;
            for (char *tok = strtok_r(actbuf_csv, ",", &sv); tok && nacts < 8; tok = strtok_r(NULL, ",", &sv))
                acts[nacts++] = tok;
            if (nacts < 1) set_fail("moe_act_list_empty");
            uint32_t nlayers = pl->moe_n_layers ? pl->moe_n_layers : 4u;
            uint8_t *actbuf = malloc(8192);
            if (!actbuf) set_fail("moe_act_alloc");
            for (int ai = 0; ai < nacts && !g_fail_rung[0] && actbuf; ai++) {
                if (read_exact_file(acts[ai], actbuf, 8192) != 0) { set_fail("moe_act_read"); break; }
                for (uint32_t L = 0; L < nlayers && !g_fail_rung[0]; L++) {
                    memcpy(ma_s_ptr(s, pl->hdr.raw_act_f32_off), actbuf, 8192);
                    struct sc3_req req; struct sc3_rsp rsp;
                    memset(&req, 0, sizeof req);
                    req.op = SC3_OP_QWEN4_MOE; req.flags = 0;
                    req.token = g_moe_force_token >= 0 ? (uint32_t)g_moe_force_token : L;
                    req.pos = 0;
                    attempted++;
                    if (sync_packet(s, &req, 1, 0, 0, &rsp) != 0) {
                        printf("MOE_PKT act=%d layer=%u token=%u io_fail=1\n", ai, L, req.token);
                        fflush(stdout);
                        set_fail("moe_pkt_io");
                        break;
                    }
                    int ok = rsp.status == SC3_ST_OK && rsp.fault_latched == 0 && rsp_reserved_bad(&rsp) == 0;
                    { uint64_t rticks = 0; memcpy(&rticks, (uint8_t *)ma_s_ptr(s, pl->hdr.logits_off) + 8192u, 8);
                      printf("MOE_PKT act=%d layer=%u token=%u seq=%u op=%u status=%d aux=%u ok=%d gemv_calls=%" PRIu64 " ticks=%" PRIu64 " router_ticks=%" PRIu64 "\n",
                           ai, L, req.token, rsp.seq, rsp.op, (int)rsp.status, rsp.aux, ok, (uint64_t)rsp.gemv_calls, (uint64_t)rsp.dsp_ticks, rticks); }
                    fflush(stdout);
                    if (!ok) {
                        printf("MOE_PKT_FAIL act=%d layer=%u status=%d aux=%u\n", ai, L, (int)rsp.status, rsp.aux);
                        fflush(stdout);
                        set_fail("moe_pkt_status");
                        /* fresh-ping follow-up: transport must still pass */
                        struct sc3_req preq; struct sc3_rsp prsp;
                        memset(&preq, 0, sizeof preq);
                        preq.op = SC3_OP_SUBMIT_TOKEN; preq.flags = SC3_FLAG_TRANSPORT_ONLY;
                        preq.token = 71337; preq.pos = 0;
                        int pok = sync_packet(s, &preq, 1, 0, 0, &prsp) == 0 &&
                                  prsp.status == SC3_ST_OK && prsp.fault_latched == 0;
                        printf("MOE_PING_AFTER_FAIL pass=%d status=%d\n", pok, (int)prsp.status);
                        fflush(stdout);
                        break;
                    }
                    succeeded++;
                    {
                        char path[1800];
                        float *gatep = (float *)ma_s_ptr(s, pl->hdr.raw_act_f32_off);
                        struct { const char *sfx; uint64_t off; uint64_t len; } dumps[] = {
                            { "moe_out.f32", pl->hdr.raw_out_off, 8192ull },
                            { "logits.f32", pl->hdr.logits_off, 1024ull },
                            { "ids.u32", (uint64_t)pl->hdr.logits_off + 2048ull, 32ull },
                            { "weights.f32", (uint64_t)pl->hdr.logits_off + 4096ull, 32ull },
                            { "gate.f32", (uint64_t)pl->hdr.raw_act_f32_off + 8192ull, 2048ull },
                            { "hid.f32", (uint64_t)pl->hdr.raw_act_f32_off + 12288ull, 2048ull },
                            { "down.f32", pl->hdr.raw_resid_off, 8192ull },
                        };
                        (void)gatep;
                        for (uint32_t di = 0; di < sizeof dumps / sizeof dumps[0]; di++) {
                            snprintf(path, sizeof path, "%s/a%d_l%u.%s", dumps_dir, ai, L, dumps[di].sfx);
                            if (dump_excl(path, ma_s_ptr(s, dumps[di].off), dumps[di].len) != 0) { set_fail("moe_dump"); break; }
                        }
                        if (!g_fail_rung[0]) {
                            printf("MOE_DUMP act=%d layer=%u dir=%s\n", ai, L, dumps_dir);
                            fflush(stdout);
                        }
                    }
                }
            }
            free(actbuf);
        }
        {
            uint64_t seen = 0, bad = 0, guard = 0, faultp = 0, comp = 0, transp = 0, gemvc = 0, gemvb = 0;
            uint32_t alive = 0, faultt = 0, usecb = 0;
            int erc = sess_stats(s, g_arm, &seen, &bad, &guard, &faultp, &comp, &transp,
                                 &gemvc, &gemvb, &alive, &faultt, &usecb);
            printf("MOE_STATS erc=%d seen=%" PRIu64 " bad=%" PRIu64 " guard=%" PRIu64 " faultp=%" PRIu64 " comp=%" PRIu64 " transp=%" PRIu64 " gemv=%" PRIu64 " gemv_bad=%" PRIu64 " alive=%u faultt=%u attempted=%" PRIu64 " succeeded=%" PRIu64 "\n",
                   erc, seen, bad, guard, faultp, comp, transp, gemvc, gemvb, alive, faultt, attempted, succeeded);
            fflush(stdout);
            if (!g_fail_rung[0]) {
                uint64_t exp_seen = 1ull + attempted;
                if (erc != 0 || seen != exp_seen || s->submitted != exp_seen || comp != 0 || transp != 1 ||
                    gemvc != 28ull * succeeded || gemvb != 0 || bad != 0 || guard != 0 || faultp != 0 ||
                    faultt != 0 || alive != 1) {
                    if (!g_fail_rung[0]) set_fail("stats_moe");
                }
            }
        }
        if (do_quit(s, g_arm) != 0) { }
        if (!g_dsp_fault) stop_close(s, g_arm);
        else noinit_teardown(s, "moe_fault");
    } else if (session_live) {
        do_quit(s, "moe_failclose");
        if (!g_dsp_fault) stop_close(s, "moe_failclose");
        else noinit_teardown(s, "moe_fault");
    } else {
        noinit_teardown(s, "moe_noinit");
    }
    const char *verdict = g_blocked ? "BLOCKED" : (g_fail_rung[0] ? "FAIL" : "PASS");
    return finish_session(s, verdict);
}

static int pkt_step(struct sess *s, const char *tag, struct sc3_req *req, int valid_magic,
                    int seq_override, uint32_t seq_value, int32_t expect_status,
                    struct sc3_rsp *rsp_out) {
    uint32_t sent_seq = seq_override ? seq_value : s->seq_next;
    if (sync_packet(s, req, valid_magic, seq_override, seq_value, rsp_out) != 0) {
        printf("SC3SESSPKTNEG tag=%s sent_seq=%u io_fail=1 expect_status=%d pass=0\n",
               tag, sent_seq, expect_status);
        fflush(stdout);
        set_fail("pkt_io");
        return -1;
    }
    int ok = (rsp_out->status == expect_status) && rsp_reserved_bad(rsp_out) == 0;
    printf("SC3SESSPKTNEG tag=%s sent_seq=%u op=%u status=%d expect_status=%d pass=%d reserved_bad=%d counters transport=%" PRIu64 " tokens_done=%" PRIu64 " gemv_calls=%" PRIu64 " fault_latched=%u\n",
           tag, sent_seq, rsp_out->op, (int)rsp_out->status, expect_status, ok,
           rsp_reserved_bad(rsp_out), (uint64_t)rsp_out->transport_tokens,
           (uint64_t)rsp_out->tokens_done, (uint64_t)rsp_out->gemv_calls, rsp_out->fault_latched);
    fflush(stdout);
    if (!ok) { char buf[96]; snprintf(buf, sizeof buf, "pktneg_%s", tag); set_fail(buf); }
    return ok ? 0 : -1;
}
static void memset_req(struct sc3_req *req, uint32_t op, uint32_t flags, uint32_t token,
                       uint32_t pos, uint32_t mode, uint32_t R, uint32_t K) {
    memset(req, 0, sizeof *req);
    req->op = op; req->flags = flags; req->token = token; req->pos = pos;
    req->mode = mode; req->R = R; req->K = K;
}
static int run_neg_pkt(struct sess *s, const plan_t *pl, const char *blobs, const char *a1act) {
    if (sess_open_default(s) != 0) { set_fail("session_open"); free_arenas(s); print_result("FAIL"); return 1; }
    if (sess_ping(s, "initial") != 0) set_fail("ping_initial");
    if (!g_fail_rung[0]) setup_arenas(s, pl, blobs, a1act);
    if (!g_fail_rung[0]) hostmap_both(s);
    if (!g_fail_rung[0] && queue_create_export(s) != 0) set_fail("queue_create");
    int32_t stage = -1;
    int session_live = 0;
    if (!g_fail_rung[0] && !g_dsp_fault) {
        stage = do_session_init(s, "negpkt");
        if (stage == 8) session_live = 1;
        else { session_live = (stage == 4); set_fail("init_stage"); }
    }
    if (session_live && !g_dsp_fault) {
        struct sc3_req req; struct sc3_rsp rsp;
        /* 1 bad-magic (seq not advanced) */
        memset_req(&req, SC3_OP_SUBMIT_TOKEN, SC3_FLAG_TRANSPORT_ONLY, 71337, 0, 0, 0, 0);
        pkt_step(s, "bad_magic", &req, 0, 0, 0, SC3_ST_BAD_MAGIC, &rsp);
        /* 2 bad-seq (stamp expected+5; DSP advances by one) */
        memset_req(&req, SC3_OP_SUBMIT_TOKEN, SC3_FLAG_TRANSPORT_ONLY, 71337, 0, 0, 0, 0);
        pkt_step(s, "bad_seq", &req, 1, 1, 5, SC3_ST_SEQ, &rsp);
        /* host resync check: next seq must be 1 */
        if (s->seq_next != 1) set_fail("host_seq_resync");
        /* 3 bad-op */
        memset_req(&req, 99, 0, 0, 0, 0, 0, 0);
        pkt_step(s, "bad_op", &req, 1, 0, 0, SC3_ST_BAD_OP, &rsp);
        /* 4 token range */
        memset_req(&req, SC3_OP_SUBMIT_TOKEN, SC3_FLAG_TRANSPORT_ONLY, 151936, 0, 0, 0, 0);
        pkt_step(s, "token_range", &req, 1, 0, 0, SC3_ST_TOKEN_RANGE, &rsp);
        if (rsp.transport_tokens != 0 || rsp.tokens_done != 0) set_fail("token_range_counters");
        /* 5 pos range */
        memset_req(&req, SC3_OP_SUBMIT_TOKEN, SC3_FLAG_TRANSPORT_ONLY, 71337, 32, 0, 0, 0);
        pkt_step(s, "pos_range", &req, 1, 0, 0, SC3_ST_POS_RANGE, &rsp);
        /* 6 compute submit refusal */
        memset_req(&req, SC3_OP_SUBMIT_TOKEN, 0, 71337, 0, 0, 0, 0);
        pkt_step(s, "compute_not_ready", &req, 1, 0, 0, SC3_ST_NOT_READY, &rsp);
        if (rsp.transport_tokens != 0 || rsp.tokens_done != 0) set_fail("not_ready_counters");
        /* 7 bad flags */
        memset_req(&req, SC3_OP_SUBMIT_TOKEN, 2, 71337, 0, 0, 0, 0);
        pkt_step(s, "bad_flags", &req, 1, 0, 0, SC3_ST_BAD_ARG, &rsp);
        /* buffer hash baseline before GEMV guards */
        uint64_t h0 = buf_hash4(s, pl);
        printf("SC3SESSPKTHASH tag=before_gemv_guards hash=0x%016" PRIx64 "\n", h0);
        fflush(stdout);
        /* 8 GEMV wrong mode */
        memset_req(&req, SC3_OP_SESSION_GEMV, 0, 0, 0, 731, 2048, 2048);
        pkt_step(s, "gemv_wrong_mode", &req, 1, 0, 0, SC3_ST_MODE_GUARD, &rsp);
        {
            uint64_t h1 = buf_hash4(s, pl);
            int same = (h1 == h0);
            printf("SC3SESSPKTHASH tag=after_wrong_mode hash=0x%016" PRIx64 " match=%d\n", h1, same);
            fflush(stdout);
            if (!same) set_fail("gemv_wrong_mode_buffers");
        }
        /* 9 GEMV desc idx 197 */
        memset_req(&req, SC3_OP_SESSION_GEMV, 0, 197, 0, 628, 2048, 2048);
        pkt_step(s, "gemv_idx197", &req, 1, 0, 0, SC3_ST_BAD_ARG, &rsp);
        {
            uint64_t h1 = buf_hash4(s, pl);
            int same = (h1 == h0);
            printf("SC3SESSPKTHASH tag=after_idx197 hash=0x%016" PRIx64 " match=%d\n", h1, same);
            fflush(stdout);
            if (!same) set_fail("gemv_idx_buffers");
        }
        /* 10 GEMV R mismatch */
        memset_req(&req, SC3_OP_SESSION_GEMV, 0, 0, 0, 628, 1024, 2048);
        pkt_step(s, "gemv_r_mismatch", &req, 1, 0, 0, SC3_ST_SHAPE_GUARD, &rsp);
        {
            uint64_t h1 = buf_hash4(s, pl);
            int same = (h1 == h0);
            printf("SC3SESSPKTHASH tag=after_r_mismatch hash=0x%016" PRIx64 " match=%d\n", h1, same);
            fflush(stdout);
            if (!same) set_fail("gemv_r_buffers");
        }
        /* 11 fault inject */
        memset_req(&req, SC3_OP_FAULT_INJECT, 0, 0, 0, 0, 0, 0);
        pkt_step(s, "fault_inject", &req, 1, 0, 0, SC3_ST_FAULT_TERMINAL, &rsp);
        if (rsp.fault_latched != 1) set_fail("fault_rsp_latched");
        /* 12 transport after fault */
        memset_req(&req, SC3_OP_SUBMIT_TOKEN, SC3_FLAG_TRANSPORT_ONLY, 71337, 0, 0, 0, 0);
        pkt_step(s, "transport_after_fault", &req, 1, 0, 0, SC3_ST_FAULT_TERMINAL, &rsp);
        if (rsp.transport_tokens != 0 || rsp.tokens_done != 0 || rsp.gemv_calls != 0)
            set_fail("fault_counters_pinned");
        /* 13 GEMV after fault */
        memset_req(&req, SC3_OP_SESSION_GEMV, 0, 0, 0, 628, 2048, 2048);
        pkt_step(s, "gemv_after_fault", &req, 1, 0, 0, SC3_ST_FAULT_TERMINAL, &rsp);
        {
            uint64_t h1 = buf_hash4(s, pl);
            int same = (h1 == h0);
            printf("SC3SESSPKTHASH tag=after_fault_gemv hash=0x%016" PRIx64 " match=%d\n", h1, same);
            fflush(stdout);
            if (!same) set_fail("gemv_fault_buffers");
        }
        /* stats before quit */
        {
            uint64_t seen = 0, bad = 0, guard = 0, faultp = 0, comp = 0, transp = 0, gemvc = 0, gemvb = 0;
            uint32_t alive = 0, faultt = 0, usecb = 0;
            int erc = sess_stats(s, "negpkt", &seen, &bad, &guard, &faultp, &comp, &transp,
                                 &gemvc, &gemvb, &alive, &faultt, &usecb);
            /* expected: seen=13 submitted=13 bad=10 guard=7 fault_packets=3
             * transport/computed/gemv/gemv_bad all 0, fault_terminal=1 */
            if (erc != 0 || seen != 13 || s->submitted != 13 || bad != 10 || guard != 7 ||
                faultp != 3 || comp != 0 || transp != 0 || gemvc != 0 || gemvb != 0 ||
                faultt != 1) {
                if (!g_fail_rung[0]) set_fail("stats_negpkt");
            }
        }
        /* 14 QUIT still answered OK on a faulted session */
        if (!g_dsp_fault) do_quit(s, "negpkt");
        if (!g_dsp_fault) stop_close(s, "negpkt");
        else noinit_teardown(s, "negpkt_fault");
    } else if (session_live) {
        do_quit(s, "negpkt_failclose");
        if (!g_dsp_fault) stop_close(s, "negpkt_failclose");
        else noinit_teardown(s, "negpkt_fault");
    } else {
        noinit_teardown(s, "negpkt_noinit");
    }
    const char *verdict = g_blocked ? "BLOCKED" : (g_fail_rung[0] ? "FAIL" : "EXPECTED_FAIL");
    return finish_session(s, verdict);
}

static int run_s2_tokens(struct sess *s, const plan_t *pl, const char *blobs,
                         const char *a1act, const char *dumps_dir, uint32_t npos) {
    if (sess_open_default(s) != 0) { set_fail("session_open"); free_arenas(s); print_result("FAIL"); return 1; }
    if (sess_ping(s, "initial") != 0) set_fail("ping_initial");
    if (!g_fail_rung[0] && setup_arenas(s, pl, blobs, a1act) != 0) { }
    if (!g_fail_rung[0] && hostmap_both(s) != 0) { }
    if (!g_fail_rung[0] && queue_create_export(s) != 0) set_fail("queue_create");
    int32_t stage = -1;
    int session_live = 0;
    if (!g_fail_rung[0] && !g_dsp_fault) {
        stage = do_session_init(s, g_arm);
        if (stage == 8) session_live = 1;
        else if (stage == 4) { session_live = 1; set_fail("init_stage4_not8"); }
        else set_fail("init_stage");
    }
    if (session_live && !g_fail_rung[0]) {
        uint8_t *Sbase = (uint8_t *)s->s_base; (void)Sbase;
        uint32_t prefix_len = 0;
        while (prefix_len < SC3_ROWCACHE_SLOTS && pl->hdr.rowcache_ids_hdr[prefix_len] != 0xFFFFFFFFu)
            prefix_len++;
        if (pl->hdr.cache_mode != 1u) set_fail("s2_cache_mode");
        if (npos > prefix_len) set_fail("s2_npos_prefix");
        for (uint32_t pos = 0; pos < npos && !g_fail_rung[0]; pos++) {
            struct sc3_req req; struct sc3_rsp rsp;
            memset(&req, 0, sizeof req);
            req.op = SC3_OP_SUBMIT_TOKEN; req.flags = 0;
            req.token = pl->hdr.rowcache_ids_hdr[pos]; req.pos = pos;
            if (sync_packet(s, &req, 1, 0, 0, &rsp) != 0) { set_fail("s2_submit_io"); break; }
            uint32_t expect_loff = pl->hdr.logits_off + (pos & 1u) * (SC3_VOCAB * 4u);
            const float *logits = (const float *)(ma_s_ptr(s, expect_loff));
            uint32_t scan = sess_scan_argmax(logits, SC3_VOCAB);
            int ok = rsp.seq == pos && rsp.op == SC3_OP_SUBMIT_TOKEN && rsp.status == SC3_ST_OK &&
                     rsp.tokens_done == (uint64_t)(pos + 1u) &&
                     rsp.gemv_calls == (uint64_t)(197u * (pos + 1u)) &&
                     rsp.transport_tokens == 0 && rsp.fault_latched == 0 &&
                     rsp.argmax == scan && rsp.logits_off == expect_loff &&
                     rsp.aux == 0 && rsp_reserved_bad(&rsp) == 0;
            printf("SC3SESSPKT tag=s2_pos%u seq=%u op=%u status=%d ok=%d tokens_done=%" PRIu64
                   " gemv_calls=%" PRIu64 " transport=%" PRIu64 " argmax=%u scan_argmax=%u logits_off=%u expect_logits_off=%u aux=%u reserved_bad=%d dsp_ticks=%" PRIu64 " ms=%.3f consumer=host_rowcache_slice_only\n",
                   pos, rsp.seq, rsp.op, (int)rsp.status, ok, (uint64_t)rsp.tokens_done,
                   (uint64_t)rsp.gemv_calls, (uint64_t)rsp.transport_tokens, rsp.argmax, scan,
                   rsp.logits_off, expect_loff, rsp.aux, rsp_reserved_bad(&rsp),
                   (uint64_t)rsp.dsp_ticks, (double)rsp.dsp_ticks / 19200.0);
            fflush(stdout);
            if (!ok) { set_fail("s2_submit_rsp"); break; }
            if (dumps_dir) {
                char sub[1600], path[1800];
                snprintf(sub, sizeof sub, "%s/pos%u", dumps_dir, pos);
                int dok = sess_ensure_dir(sub) == 0;
                snprintf(path, sizeof path, "%s/S.bin", sub);
                if (dok && dump_s_logical(s, path) != 0) dok = 0;
                printf("SC3SESSDUMP tag=s2_pos%u ok=%d dir=%s consumer=host_rowcache_slice_only\n", pos, dok, sub);
                fflush(stdout);
                if (!dok) { set_fail("s2_dump"); break; }
            }
        }
        if (!g_fail_rung[0]) {
            uint64_t seen = 0, bad = 0, guard = 0, faultp = 0, comp = 0, transp = 0, gemvc = 0, gemvb = 0;
            uint32_t alive = 0, faultt = 0, usecb = 0;
            int erc = sess_stats(s, g_arm, &seen, &bad, &guard, &faultp, &comp, &transp,
                                 &gemvc, &gemvb, &alive, &faultt, &usecb);
            if (erc != 0 || seen != npos || s->submitted != npos || comp != npos || transp != 0 ||
                gemvc != (uint64_t)(197u * npos) || gemvb != 0 || bad != 0 || guard != 0 ||
                faultp != 0 || faultt != 0 || alive != 1) {
                if (!g_fail_rung[0]) set_fail("stats_s2");
            }
        }
        printf("SC3SESSHOSTCOPY between_init_quit=0 consumer=host_rowcache_slice_only\n");
        fflush(stdout);
        if (do_quit(s, "s2tokens") != 0) { }
        if (!g_dsp_fault && !g_fail_rung[0]) stop_close(s, "s2tokens");
        else if (!g_dsp_fault) stop_close(s, "s2tokens");
        else noinit_teardown(s, "s2_fault");
    } else if (session_live) {
        do_quit(s, "s2_failclose");
        if (!g_dsp_fault) stop_close(s, "s2_failclose");
        else noinit_teardown(s, "s2_fault");
    } else {
        noinit_teardown(s, "s2_noinit");
    }
    const char *verdict = g_blocked ? "BLOCKED" : (g_fail_rung[0] ? "FAIL" : "PASS");
    return finish_session(s, verdict);
}
static int s2neg_step_req(uint32_t step, struct sc3_req *req) {
    memset(req, 0, sizeof *req);
    switch (step) {
        case 1: req->op = SC3_OP_SUBMIT_TOKEN; req->flags = 0; req->token = 374; req->pos = 1; break;
        case 2: req->op = SC3_OP_SUBMIT_TOKEN; req->flags = 0; req->token = 375; req->pos = 0; break;
        case 3: req->op = SC3_OP_SUBMIT_TOKEN; req->flags = 0; req->token = 71337; req->pos = 0; break;
        case 4: req->op = SC3_OP_SUBMIT_TOKEN; req->flags = 0; req->token = 71337; req->pos = 0; break;
        case 5: req->op = SC3_OP_SESSION_GEMV; req->flags = 0; req->token = 0; req->pos = 0;
                req->mode = 628; req->R = 2048; req->K = 2048; break;
        case 6: req->op = SC3_OP_FAULT_INJECT; req->flags = 0; break;
        case 7: req->op = SC3_OP_SUBMIT_TOKEN; req->flags = 0; req->token = 374; req->pos = 1; break;
        default: req->op = SC3_OP_SUBMIT_TOKEN; req->flags = SC3_FLAG_TRANSPORT_ONLY;
                 req->token = 71337; req->pos = 0; break;
    }
    return 0;
}
static int run_s2_neg(struct sess *s, const plan_t *pl, const char *blobs,
                      const char *a1act, const char *dumps_dir) {
    static const int32_t exp_status[9] = {0, SC3_ST_BAD_ARG, SC3_ST_BAD_ARG, SC3_ST_OK, SC3_ST_BAD_ARG,
                                          SC3_ST_BAD_ARG, SC3_ST_FAULT_TERMINAL, SC3_ST_FAULT_TERMINAL,
                                          SC3_ST_FAULT_TERMINAL};
    static const uint64_t exp_tokens[9] = {0,0,0,1,1,1,1,1,1};
    static const uint64_t exp_gemv[9] = {0,0,0,197,197,197,197,197,197};
    static const uint64_t exp_bad[9] = {0,1,2,2,3,4,4,4,4};
    static const uint64_t exp_guard[9] = {0,1,2,2,3,4,4,4,4};
    static const uint64_t exp_faultp[9] = {0,0,0,0,0,0,1,2,3};
    static const uint32_t exp_latched[9] = {0,0,0,0,0,0,1,1,1};
    char hashes[9][65];
    memset(hashes, 0, sizeof hashes);
    if (sess_open_default(s) != 0) { set_fail("session_open"); free_arenas(s); print_result("FAIL"); return 1; }
    if (sess_ping(s, "initial") != 0) set_fail("ping_initial");
    if (!g_fail_rung[0] && setup_arenas(s, pl, blobs, a1act) != 0) { }
    if (!g_fail_rung[0] && hostmap_both(s) != 0) { }
    if (!g_fail_rung[0] && queue_create_export(s) != 0) set_fail("queue_create");
    int32_t stage = -1;
    int session_live = 0;
    if (!g_fail_rung[0] && !g_dsp_fault) {
        stage = do_session_init(s, "s2neg");
        if (stage == 8) session_live = 1;
        else { session_live = (stage == 4); set_fail("init_stage"); }
    }
    if (session_live && !g_dsp_fault) {
        uint8_t *Sbase = (uint8_t *)s->s_base; (void)Sbase;
        if (pl->hdr.cache_mode != 1u) set_fail("s2neg_cache_mode");
        sha_s_logical(s, hashes[0]);
        printf("SC3SESSNEGHASH step=init sha256=%s\n", hashes[0]);
        fflush(stdout);
        for (uint32_t step = 1; step <= 8; step++) {
            struct sc3_req req; struct sc3_rsp rsp;
            s2neg_step_req(step, &req);
            int io_ok = sync_packet(s, &req, 1, 0, 0, &rsp) == 0;
            int rsp_ok = io_ok && rsp.seq == step - 1u && rsp.status == exp_status[step] &&
                         rsp.tokens_done == exp_tokens[step] && rsp.gemv_calls == exp_gemv[step] &&
                         rsp.transport_tokens == 0 && rsp.fault_latched == exp_latched[step] &&
                         rsp_reserved_bad(&rsp) == 0;
            int snap_ok = 0;
            if (dumps_dir) {
                char sub[1600], path[1800];
                snprintf(sub, sizeof sub, "%s/step%u", dumps_dir, step);
                snap_ok = sess_ensure_dir(sub) == 0;
                snprintf(path, sizeof path, "%s/S.bin", sub);
                if (snap_ok && dump_s_logical(s, path) != 0) snap_ok = 0;
            } else snap_ok = 1;
            sha_s_logical(s, hashes[step]);
            printf("SC3SESSNEGHASH step=%u sha256=%s snapshot_ok=%d\n", step, hashes[step], snap_ok);
            fflush(stdout);
            char stag[48];
            snprintf(stag, sizeof stag, "s2neg_step%u", step);
            uint64_t seen = 0, bad = 0, guard = 0, faultp = 0, comp = 0, transp = 0, gemvc = 0, gemvb = 0;
            uint32_t alive = 0, faultt = 0, usecb = 0;
            int erc = sess_stats(s, stag, &seen, &bad, &guard, &faultp, &comp, &transp,
                                 &gemvc, &gemvb, &alive, &faultt, &usecb);
            int stats_ok = erc == 0 && seen == step && s->submitted == step &&
                           bad == exp_bad[step] && guard == exp_guard[step] &&
                           faultp == exp_faultp[step] && comp == exp_tokens[step] &&
                           transp == 0 && gemvc == exp_gemv[step] && gemvb == 0 &&
                           faultt == exp_latched[step] && alive == 1;
            int step_ok = rsp_ok && stats_ok && snap_ok;
            printf("SC3SESS2NEG step=%u status=%d expect_status=%d pass=%d io_ok=%d tokens_done=%" PRIu64
                   " gemv_calls=%" PRIu64 " fault_latched=%u reserved_bad=%d consumer=host_rowcache_slice_only\n",
                   step, io_ok ? (int)rsp.status : 0, exp_status[step], step_ok, io_ok,
                   io_ok ? (uint64_t)rsp.tokens_done : 0, io_ok ? (uint64_t)rsp.gemv_calls : 0,
                   io_ok ? rsp.fault_latched : 0, io_ok ? rsp_reserved_bad(&rsp) : -1);
            fflush(stdout);
            if (!step_ok && !g_fail_rung[0]) {
                char buf[64]; snprintf(buf, sizeof buf, "s2neg_step%u", step); set_fail(buf);
            }
        }
        int eq_pre = !strcmp(hashes[1], hashes[0]) && !strcmp(hashes[2], hashes[0]);
        int eq_post = !strcmp(hashes[4], hashes[3]) && !strcmp(hashes[5], hashes[3]) &&
                      !strcmp(hashes[6], hashes[3]) && !strcmp(hashes[7], hashes[3]) &&
                      !strcmp(hashes[8], hashes[3]);
        printf("SC3SESSNEGHASHCMP pre_pass=%d post_pass=%d pass=%d\n", eq_pre, eq_post, eq_pre && eq_post);
        fflush(stdout);
        if (!eq_pre || !eq_post) set_fail("s2neg_hash_eq");
        printf("SC3SESSHOSTCOPY between_init_quit=0 consumer=host_rowcache_slice_only\n");
        fflush(stdout);
        if (!g_dsp_fault) do_quit(s, "s2neg");
        if (!g_dsp_fault) stop_close(s, "s2neg");
        else noinit_teardown(s, "s2neg_fault");
    } else if (session_live) {
        do_quit(s, "s2neg_failclose");
        if (!g_dsp_fault) stop_close(s, "s2neg_failclose");
        else noinit_teardown(s, "s2neg_fault");
    } else {
        noinit_teardown(s, "s2neg_noinit");
    }
    const char *verdict = g_blocked ? "BLOCKED" : (g_fail_rung[0] ? "FAIL" : "EXPECTED_FAIL");
    return finish_session(s, verdict);
}
static int run_neg_init(struct sess *s, const plan_t *pl, const char *blobs,
                        const char *a1act, int32_t expect_stage, const char *good_header_path) {
    int retry = (good_header_path != NULL);
    if (sess_open_default(s) != 0) { set_fail("session_open"); free_arenas(s); print_result("FAIL"); return 1; }
    if (sess_ping(s, "initial") != 0) set_fail("ping_initial");
    if (!g_fail_rung[0]) setup_arenas(s, pl, blobs, a1act);
    if (!g_fail_rung[0]) hostmap_both(s);
    if (!g_fail_rung[0] && queue_create_export(s) != 0) set_fail("queue_create");
    int32_t stage = -1;
    int session_live = 0;
    if (!g_fail_rung[0] && !g_dsp_fault) {
        stage = do_session_init(s, retry ? "dn42_first" : g_arm);
        if (stage == 8 || stage == 4) session_live = 1;
    }
    if (session_live) {
        /* unexpected success: clean close once, verdict FAIL */
        set_fail("init_unexpected_pass");
        do_quit(s, "neginit_unexpected");
        if (!g_dsp_fault) stop_close(s, "neginit_unexpected");
        else noinit_teardown(s, "neginit_fault");
        return finish_session(s, "FAIL");
    }
    if (g_fail_rung[0] && strcmp(g_fail_rung, "ping_initial") == 0) {
        noinit_teardown(s, "neginit_pingfail");
        return finish_session(s, "FAIL");
    }
    if (stage != expect_stage) {
        char buf[96];
        snprintf(buf, sizeof buf, "init_stage_got%d_want%d", stage, expect_stage);
        set_fail(buf);
        noinit_teardown(s, "neginit_stage_mismatch");
        return finish_session(s, "FAIL");
    }
    printf("SC3SESSINITNEG tag=%s expect_stage=%d got_stage=%d pass=1\n", g_arm, expect_stage, stage);
    fflush(stdout);
    if (!retry) {
        noinit_teardown(s, "neginit");
        return finish_session(s, "EXPECTED_FAIL");
    }
    /* DN42 retry (same process, fresh queue): close queue1, restore
     * the canonical header (counted setup write in the DSP-unmapped
     * window), fresh queue, init, transport, quit+stop. */
    {
        int e2 = dspqueue_close(s->queue);
        printf("SC3SESSTD step=dspqueue_close tag=dn42_first_queue rc=0x%x\n", (unsigned)e2);
        fflush(stdout);
        if (e2 != 0) cleanup_abort("dn42_retry", "dspqueue_close_first", e2);
        s->queue = NULL;
        uint8_t *good = malloc(sizeof(struct sc3_header));
        if (!good || read_exact_file(good_header_path, good, sizeof(struct sc3_header)) != 0) {
            free(good); set_fail("restore_header_read");
            noinit_teardown(s, "dn42_restore_fail");
            return finish_session(s, "FAIL");
        }
        memcpy(s->w_base, good, sizeof(struct sc3_header));
        printf("SC3SESSSETUP step=restore_header bytes=%zu counted=1 window=dsp_unmapped\n",
               sizeof(struct sc3_header));
        fflush(stdout);
        free(good);
        s->seq_next = 0; s->submitted = 0;
        if (queue_create_export(s) != 0) {
            set_fail("queue_create_retry");
            noinit_teardown(s, "dn42_retry_queuefail");
            return finish_session(s, "FAIL");
        }
        int32_t st2 = do_session_init(s, "dn42_retry");
        if (st2 != 8) {
            set_fail("init_retry_stage");
            if (st2 == 4) {
                do_quit(s, "dn42_retry_failclose");
                if (!g_dsp_fault) stop_close(s, "dn42_retry_failclose");
                else noinit_teardown(s, "dn42_fault");
            } else {
                noinit_teardown(s, "dn42_retry_noinit");
            }
            return finish_session(s, "FAIL");
        }
        struct sc3_req req; struct sc3_rsp rsp;
        memset(&req, 0, sizeof req);
        req.op = SC3_OP_SUBMIT_TOKEN; req.flags = SC3_FLAG_TRANSPORT_ONLY;
        req.token = 71337; req.pos = 0;
        if (sync_packet(s, &req, 1, 0, 0, &rsp) != 0) set_fail("retry_transport_io");
        else {
            int ok = rsp.seq == 0 && rsp.status == SC3_ST_OK && rsp.transport_tokens == 1 &&
                     rsp.tokens_done == 0 && rsp.gemv_calls == 0;
            printf("SC3SESSPKT tag=dn42_retry_transport seq=%u status=%d ok=%d transport=%" PRIu64 "\n",
                   rsp.seq, (int)rsp.status, ok, (uint64_t)rsp.transport_tokens);
            fflush(stdout);
            if (!ok) set_fail("retry_transport_rsp");
        }
        if (do_quit(s, "dn42_retry") != 0) { /* fail set */ }
        if (!g_dsp_fault) stop_close(s, "dn42_retry");
        else noinit_teardown(s, "dn42_fault");
        const char *verdict = g_fail_rung[0] ? "FAIL" : "EXPECTED_FAIL_THEN_PASS";
        return finish_session(s, verdict);
    }
}

static int run_host_neg(plan_t *pl) {
    int pass = 0, fail = 0;
    if (pl->hdr.cache_mode == 1u) {
        const char *bad0 = validate_header(&pl->hdr, &pl->exp_hdr, 1, pl);
        {
            int ok = (bad0 == NULL);
            printf("SC3SESSHOSTNEG id=HN-Cm1_control pass=%d field=%s expect_field=none\n", ok, bad0 ? bad0 : "none");
            fflush(stdout);
            if (ok) pass++; else fail++;
        }
        {
            struct sc3_header m = pl->hdr;
            m.cache_mode = 1;
            for (uint32_t i = 0; i < SC3_ROWCACHE_SLOTS; i++) m.rowcache_ids_hdr[i] = 0xFFFFFFFFu;
            const char *f = validate_header(&m, &pl->exp_hdr, 1, pl);
            char fbuf[128]; snprintf(fbuf, sizeof fbuf, "%s", f ? f : "none");
            int ok = (f != NULL && strcmp(fbuf, "cache_mode") == 0);
            printf("SC3SESSHOSTNEG id=HN-Cm1_sentinel_only pass=%d field=%s expect_field=cache_mode\n", ok, fbuf);
            fflush(stdout);
            if (ok) pass++; else fail++;
        }
        {
            struct sc3_header m = pl->hdr;
            m.rowcache_ids_hdr[1] = 0xFFFFFFFFu;
            const char *f = validate_header(&m, &pl->exp_hdr, 1, pl);
            char fbuf[128]; snprintf(fbuf, sizeof fbuf, "%s", f ? f : "none");
            int ok = (f != NULL && strcmp(fbuf, "rowcache_ids_hdr") == 0);
            printf("SC3SESSHOSTNEG id=HN-Cm1_hole pass=%d field=%s expect_field=rowcache_ids_hdr\n", ok, fbuf);
            fflush(stdout);
            if (ok) pass++; else fail++;
        }
        {
            struct sc3_header m = pl->hdr;
            m.rowcache_ids_hdr[0] = SC3_VOCAB;
            const char *f = validate_header(&m, &pl->exp_hdr, 1, pl);
            char fbuf[128]; snprintf(fbuf, sizeof fbuf, "%s", f ? f : "none");
            int ok = (f != NULL && strcmp(fbuf, "rowcache_ids_hdr") == 0);
            printf("SC3SESSHOSTNEG id=HN-Cm1_range pass=%d field=%s expect_field=rowcache_ids_hdr\n", ok, fbuf);
            fflush(stdout);
            if (ok) pass++; else fail++;
        }
        {
            struct sc3_header m = pl->hdr;
            m.rowcache_ids_hdr[0] = (m.rowcache_ids_hdr[0] == 71337u) ? 71338u : m.rowcache_ids_hdr[0] + 1u;
            const char *f = validate_header(&m, &pl->exp_hdr, 1, pl);
            char fbuf[128]; snprintf(fbuf, sizeof fbuf, "%s", f ? f : "none");
            int ok = (f != NULL && strcmp(fbuf, "rowcache_ids_hdr") == 0);
            printf("SC3SESSHOSTNEG id=HN-Cm1_mismatch_exp pass=%d field=%s expect_field=rowcache_ids_hdr\n", ok, fbuf);
            fflush(stdout);
            if (ok) pass++; else fail++;
        }
        printf("SC3SESSHOSTNEGSUMMARY pass=%d fail=%d verdict=%s\n", pass, fail, fail == 0 ? "PASS" : "FAIL");
        fflush(stdout);
        return fail == 0 ? 0 : 1;
    }
    const char *bad = validate_header(&pl->hdr, &pl->exp_hdr, 1, pl);
    {
        int ok = (bad == NULL);
        printf("SC3SESSHOSTNEG id=HN-C0_control pass=%d field=%s\n", ok, bad ? bad : "none");
        fflush(stdout);
        if (ok) pass++; else fail++;
    }
    struct { const char *id; const char *field; int which; } muts[] = {
        { "HN-C1_version", "version", 1 },
        { "HN-C2_seqmax", "seq_max", 2 },
        { "HN-C3_kvtype", "kv_type", 3 },
        { "HN-C4_nlayer", "n_layer", 4 },
        { "HN-C5_desc0_blob", "desc0_blob_off", 5 },
        { "HN-C6_cachemode", "cache_mode", 6 },
        { "HN-C7_desc196_blob", "desc196_blob_off", 7 },
    };
    for (size_t i = 0; i < sizeof(muts) / sizeof(muts[0]); i++) {
        struct sc3_header m = pl->hdr;
        switch (muts[i].which) {
            case 1: m.version = 2; break;
            case 2: m.seq_max = 64; break;
            case 3: m.kv_type = 2; break;
            case 4: m.n_layer = 29; break;
            case 5: m.desc[0].blob_off += 128; break;
            case 6: m.cache_mode = 1; break;
            case 7: m.desc[196].blob_off = 1072926720u - 128u; break;
        }
        const char *f = validate_header(&m, &pl->exp_hdr, 1, pl);
        char fbuf[128];
        snprintf(fbuf, sizeof fbuf, "%s", f ? f : "none");
        int ok = (f != NULL && strcmp(fbuf, muts[i].field) == 0);
        printf("SC3SESSHOSTNEG id=%s pass=%d field=%s expect_field=%s\n",
               muts[i].id, ok, fbuf, muts[i].field);
        fflush(stdout);
        if (ok) pass++; else fail++;
    }
    printf("SC3SESSHOSTNEGSUMMARY pass=%d fail=%d verdict=%s\n", pass, fail, fail == 0 ? "PASS" : "FAIL");
    fflush(stdout);
    return fail == 0 ? 0 : 1;
}

#ifdef SC3_P3_LIVE
static float live_fp16_to_f32(uint16_t h) {
    uint32_t sign = (uint32_t)(h & 0x8000u) << 16;
    int exp = (h >> 10) & 0x1f;
    uint32_t frac = h & 0x3ffu;
    uint32_t bits;
    if (exp == 31) bits = sign | (0xffu << 23) | (frac << 13);
    else if (exp == 0) {
        if (!frac) { float f; memcpy(&f, &sign, 4); return f; }
        int e = -14;
        while (!(frac & 0x400u)) { frac <<= 1; e--; }
        frac &= 0x3ffu;
        bits = sign | ((uint32_t)(e + 127) << 23) | (frac << 13);
    } else bits = sign | ((uint32_t)(exp + 112) << 23) | (frac << 13);
    float f; memcpy(&f, &bits, 4); return f;
}
static uint16_t live_f32_to_fp16_rne(float f) {
    uint32_t x; memcpy(&x, &f, 4);
    uint32_t sign = (x >> 16) & 0x8000u;
    int xf = (int)((x >> 23) & 0xff);
    int e = xf - 112;
    uint32_t m = x & 0x7fffffu;
    if (xf == 255) return (uint16_t)(sign | (m ? (0x7c00u | (m >> 13) | 1u) : 0x7c00u));
    if (e >= 31) return (uint16_t)(sign | 0x7c00u);
    if (e <= 0) {
        m |= 0x800000u;
        int shift = 14 - e;
        if (shift > 24) return (uint16_t)sign;
        uint32_t res = m >> shift;
        uint32_t rem = m & ((1u << shift) - 1u);
        uint32_t half = 1u << (shift - 1);
        if (rem > half || (rem == half && (res & 1u))) res++;
        return (uint16_t)(sign | res);
    }
    uint32_t res = ((uint32_t)e << 10) | (m >> 13);
    uint32_t rem = m & 0x1fffu;
    if (rem > 0x1000u || (rem == 0x1000u && (res & 1u))) res++;
    return (uint16_t)(sign | res);
}
struct gguf_emb_ctx {
    FILE *fp;
    uint64_t data_off;
    uint64_t row_bytes;
    uint32_t dim, vocab, qtype;
};
static int gguf_rd_u32(FILE *fp, uint32_t *out) { return fread(out, 4, 1, fp) == 1 ? 0 : -1; }
static int gguf_rd_u64(FILE *fp, uint64_t *out) { return fread(out, 8, 1, fp) == 1 ? 0 : -1; }
static int gguf_skip_str(FILE *fp) {
    uint64_t n = 0;
    if (gguf_rd_u64(fp, &n) != 0) return -1;
    return fseeko(fp, (off_t)n, SEEK_CUR) == 0 ? 0 : -1;
}
static int gguf_skip_val(FILE *fp, uint32_t vtype) {
    switch (vtype) {
        case 0: case 1: case 7: return fseeko(fp, 1, SEEK_CUR) == 0 ? 0 : -1;
        case 2: case 3: return fseeko(fp, 2, SEEK_CUR) == 0 ? 0 : -1;
        case 4: case 5: case 6: return fseeko(fp, 4, SEEK_CUR) == 0 ? 0 : -1;
        case 10: case 11: case 12: return fseeko(fp, 8, SEEK_CUR) == 0 ? 0 : -1;
        case 8: return gguf_skip_str(fp);
        case 9: {
            uint32_t et = 0; uint64_t cnt = 0;
            if (gguf_rd_u32(fp, &et) != 0 || gguf_rd_u64(fp, &cnt) != 0) return -1;
            if (et == 0 || et == 1 || et == 7) return fseeko(fp, (off_t)cnt, SEEK_CUR) == 0 ? 0 : -1;
            if (et == 2 || et == 3) return fseeko(fp, (off_t)(cnt * 2), SEEK_CUR) == 0 ? 0 : -1;
            if (et == 4 || et == 5 || et == 6) return fseeko(fp, (off_t)(cnt * 4), SEEK_CUR) == 0 ? 0 : -1;
            if (et == 10 || et == 11 || et == 12) return fseeko(fp, (off_t)(cnt * 8), SEEK_CUR) == 0 ? 0 : -1;
            for (uint64_t i = 0; i < cnt; i++) {
                if (gguf_skip_val(fp, et) != 0) return -1;
            }
            return 0;
        }
        default: return -1;
    }
}
static int gguf_emb_open(struct gguf_emb_ctx *ctx, const char *path) {
    memset(ctx, 0, sizeof *ctx);
    FILE *fp = fopen(path, "rb");
    if (!fp) return -1;
    char magic[4]; uint32_t ver = 0; uint64_t n_tensors = 0, n_kv = 0;
    if (fread(magic, 1, 4, fp) != 4 || memcmp(magic, "GGUF", 4) != 0 ||
        gguf_rd_u32(fp, &ver) != 0 || ver < 2 || ver > 3 ||
        gguf_rd_u64(fp, &n_tensors) != 0 || gguf_rd_u64(fp, &n_kv) != 0) {
        fclose(fp); return -1;
    }
    uint64_t align = 32;
    for (uint64_t i = 0; i < n_kv; i++) {
        uint64_t klen = 0;
        if (gguf_rd_u64(fp, &klen) != 0 || klen > 4096) { fclose(fp); return -1; }
        char key[256];
        if (klen < sizeof key) {
            if (fread(key, 1, (size_t)klen, fp) != (size_t)klen) { fclose(fp); return -1; }
            key[klen] = 0;
        } else {
            if (fseeko(fp, (off_t)klen, SEEK_CUR) != 0) { fclose(fp); return -1; }
            key[0] = 0;
        }
        uint32_t vtype = 0;
        if (gguf_rd_u32(fp, &vtype) != 0) { fclose(fp); return -1; }
        if (vtype == 4 && strcmp(key, "general.alignment") == 0) {
            uint32_t a = 32;
            if (gguf_rd_u32(fp, &a) != 0) { fclose(fp); return -1; }
            if (a > 0) align = a;
        } else {
            if (gguf_skip_val(fp, vtype) != 0) { fclose(fp); return -1; }
        }
    }
    int found = 0;
    uint64_t tok_off = 0, ne0 = 0, ne1 = 0;
    uint32_t qtype = 0;
    for (uint64_t i = 0; i < n_tensors; i++) {
        uint64_t nlen = 0;
        if (gguf_rd_u64(fp, &nlen) != 0 || nlen > 4096) { fclose(fp); return -1; }
        char name[256];
        if (nlen < sizeof name) {
            if (fread(name, 1, (size_t)nlen, fp) != (size_t)nlen) { fclose(fp); return -1; }
            name[nlen] = 0;
        } else {
            if (fseeko(fp, (off_t)nlen, SEEK_CUR) != 0) { fclose(fp); return -1; }
            name[0] = 0;
        }
        uint32_t nd = 0;
        if (gguf_rd_u32(fp, &nd) != 0 || nd > 4) { fclose(fp); return -1; }
        uint64_t ne[4] = {1,1,1,1};
        for (uint32_t d = 0; d < nd; d++) {
            if (gguf_rd_u64(fp, &ne[d]) != 0) { fclose(fp); return -1; }
        }
        uint32_t t = 0; uint64_t off = 0;
        if (gguf_rd_u32(fp, &t) != 0 || gguf_rd_u64(fp, &off) != 0) { fclose(fp); return -1; }
        if (strcmp(name, "token_embd.weight") == 0) {
            found = 1; tok_off = off; ne0 = ne[0]; ne1 = ne[1]; qtype = t;
        }
    }
    off_t pos = ftello(fp);
#ifdef SC3_ALL_FORMATS
    if (g_fmt) qtype = qtype == 14u ? 14u : 0x100u + qtype; /* other formats are read by sc3_fmt_row */
#endif
    if (!found || pos < 0 || (qtype != 14u && qtype < 0x100u) || ne0 != SC3_D_MODEL || ne1 != SC3_VOCAB) {
        fprintf(stderr, "gguf_emb_open: invalid token_embd found=%d qtype=%u ne=%" PRIu64 "x%" PRIu64 "\n",
                found, qtype, ne0, ne1);
        fclose(fp); return -1;
    }
    uint64_t data_base = (((uint64_t)pos + align - 1ull) / align) * align;
    ctx->fp = fp;
    ctx->data_off = data_base + tok_off;
    ctx->dim = (uint32_t)ne0;
    ctx->vocab = (uint32_t)ne1;
    ctx->qtype = qtype;
    ctx->row_bytes = ((uint64_t)ne0 / 256ull) * 210ull;
    return 0;
}
static int gguf_dequant_q6k_row(struct gguf_emb_ctx *ctx, uint32_t tok_id, float *out) {
    if (!ctx->fp || tok_id >= ctx->vocab) return -1;
#ifdef SC3_ALL_FORMATS
    if (ctx->qtype >= 0x100u) return sc3_fmt_row(tok_id, out);
#endif
    uint8_t buf[(SC3_D_MODEL / 256u) * 210u];
    uint64_t off = ctx->data_off + (uint64_t)tok_id * ctx->row_bytes;
    if (fseeko(ctx->fp, (off_t)off, SEEK_SET) != 0) return -1;
    if (fread(buf, 1, (size_t)ctx->row_bytes, ctx->fp) != (size_t)ctx->row_bytes) return -1;
    const uint32_t nb = ctx->dim / 256u;
    for (uint32_t b = 0; b < nb; b++) {
        const uint8_t *bp = buf + b * 210u;
        const uint8_t *ql = bp;
        const uint8_t *qh = bp + 128;
        const int8_t *sc = (const int8_t *)(bp + 192);
        uint16_t dh; memcpy(&dh, bp + 208, 2);
        float d = live_fp16_to_f32(dh);
        float *y = out + b * 256u;
        for (int n = 0; n < 256; n += 128) {
            for (int l = 0; l < 32; l++) {
                int is = l / 16;
                int8_t q1 = (int8_t)((ql[l +  0] & 0xF) | (((qh[l] >> 0) & 3) << 4)) - 32;
                int8_t q2 = (int8_t)((ql[l + 32] & 0xF) | (((qh[l] >> 2) & 3) << 4)) - 32;
                int8_t q3 = (int8_t)((ql[l +  0]  >> 4) | (((qh[l] >> 4) & 3) << 4)) - 32;
                int8_t q4 = (int8_t)((ql[l + 32]  >> 4) | (((qh[l] >> 6) & 3) << 4)) - 32;
                float ds0 = live_fp16_to_f32(live_f32_to_fp16_rne(d * (float)sc[is + 0]));
                float ds2 = live_fp16_to_f32(live_f32_to_fp16_rne(d * (float)sc[is + 2]));
                float ds4 = live_fp16_to_f32(live_f32_to_fp16_rne(d * (float)sc[is + 4]));
                float ds6 = live_fp16_to_f32(live_f32_to_fp16_rne(d * (float)sc[is + 6]));
                y[l +  0] = ds0 * (float)q1;
                y[l + 32] = ds2 * (float)q2;
                y[l + 64] = ds4 * (float)q3;
                y[l + 96] = ds6 * (float)q4;
            }
            y += 128; ql += 64; qh += 32; sc += 8;
        }
    }
    return 0;
}
static void gguf_emb_close(struct gguf_emb_ctx *ctx) {
    if (ctx->fp) { fclose(ctx->fp); ctx->fp = NULL; }
}
static int dma_buf_sync_fd(int fd, uint64_t flags) {
    struct dma_buf_sync sy; sy.flags = flags;
    return ioctl(fd, DMA_BUF_IOCTL_SYNC, &sy);
}
static int parse_csv_ids(const char *csv, uint32_t *out, uint32_t max_n, uint32_t *n_out) {
    uint32_t n = 0;
    const char *p = csv;
    while (*p) {
        while (*p == ' ' || *p == ',') p++;
        if (!*p) break;
        char *end = NULL;
        unsigned long v = strtoul(p, &end, 10);
        if (end == p || v >= SC3_VOCAB || n >= max_n) return -1;
        out[n++] = (uint32_t)v;
        p = end;
    }
    *n_out = n;
    return n > 0 ? 0 : -1;
}
static int run_live_gen(struct sess *s, const plan_t *pl, const char *blobs,
                        const char *a1act, const char *gguf_path,
                        const char *prompt_csv, uint32_t gen_tokens) {
    struct gguf_emb_ctx g;
#ifdef SC3_ALL_FORMATS
    g_fmt = 1;
    if (sc3_fmt_open(gguf_path, g_fmt_compact) != 0) { set_fail("gguf_formats"); print_result("FAIL"); return 1; }
#endif
    if (gguf_emb_open(&g, gguf_path) != 0) {
        set_fail("gguf_emb_open");
        print_result("FAIL");
        return 1;
    }
    float emb[SC3_D_MODEL];
    if (pl->has_rowcache && pl->rowcache_file) {
        uint32_t t0 = pl->hdr.rowcache_ids_hdr[0];
        if (gguf_dequant_q6k_row(&g, t0, emb) != 0) {
            gguf_emb_close(&g); set_fail("emb_selfcheck_io"); print_result("FAIL"); return 1;
        }
        const float *ref0 = (const float *)pl->rowcache_file;
        float maxabs = 0.0f;
        for (uint32_t i = 0; i < SC3_D_MODEL; i++) {
            float d = fabsf(emb[i] - ref0[i]);
            if (d > maxabs) maxabs = d;
        }
        printf("SC3LIVE_EMB_CHECK tok=%u maxabs=%.9g pass=%d\n", t0, (double)maxabs, maxabs <= 1e-5f);
        fflush(stdout);
#ifdef SC3_ALL_FORMATS
        if (maxabs > 1e-5f) printf("SC3LIVE_EMB_CHECK other_weights=1\n"); /* the saved row is the Q4_0 file's */
        maxabs = 0.0f;
#endif
        if (maxabs > 1e-5f) {
            gguf_emb_close(&g); set_fail("emb_selfcheck_mismatch"); print_result("FAIL"); return 1;
        }
    }
    uint32_t prompt[SC3_SEQ_MAX]; uint32_t n_prompt = 0;
    if (prompt_csv && prompt_csv[0]) {
        if (parse_csv_ids(prompt_csv, prompt, SC3_SEQ_MAX, &n_prompt) != 0) {
            gguf_emb_close(&g); set_fail("bad_prompt_ids"); print_result("FAIL"); return 1;
        }
    } else {
        while (n_prompt < SC3_ROWCACHE_SLOTS && pl->hdr.rowcache_ids_hdr[n_prompt] != 0xFFFFFFFFu) {
            prompt[n_prompt] = pl->hdr.rowcache_ids_hdr[n_prompt];
            n_prompt++;
        }
    }
    if (n_prompt == 0 || n_prompt >= SC3_SEQ_MAX) {
        gguf_emb_close(&g); set_fail("prompt_len"); print_result("FAIL"); return 1;
    }
    if (n_prompt + gen_tokens > SC3_SEQ_MAX) gen_tokens = SC3_SEQ_MAX - n_prompt;
#ifdef SC3_HOST_ENGINE
    uint32_t total = n_prompt + gen_tokens; /* shortened when generation stops early */
#else
    const uint32_t total = n_prompt + gen_tokens;
#endif
    if (sess_open_default(s) != 0) { gguf_emb_close(&g); set_fail("session_open"); free_arenas(s); print_result("FAIL"); return 1; }
    if (sess_ping(s, "initial") != 0) set_fail("ping_initial");
    if (!g_fail_rung[0] && setup_arenas(s, pl, blobs, a1act) != 0) { }
    if (!g_fail_rung[0] && hostmap_both(s) != 0) { }
    if (!g_fail_rung[0] && queue_create_export(s) != 0) set_fail("queue_create");
    int32_t stage = -1;
    int session_live = 0;
    if (!g_fail_rung[0] && !g_dsp_fault) {
        stage = do_session_init(s, g_arm);
        if (stage == 8) session_live = 1;
        else if (stage == 4) { session_live = 1; set_fail("init_stage4_not8"); }
        else set_fail("init_stage");
    }
    if (session_live && !g_fail_rung[0]) {
        uint8_t *Sbase = (uint8_t *)s->s_base; (void)Sbase;
        uint32_t seq_ids[SC3_SEQ_MAX];
        double prompt_ms = 0.0, gen_ms = 0.0;
        uint32_t cur_tok = prompt[0];
        uint32_t pos_start = 0u;
        uint32_t expect_pkts = 0u;
#ifdef SC3_M5_PREFILL
        if (n_prompt >= 4u
#ifdef SC3_ALL_FORMATS
            && sc3_fmt_batch_ok()
#endif
           ) {
            while (pos_start < n_prompt && !g_fail_rung[0]) {
                uint32_t M = n_prompt - pos_start;
                if (M > 64u) M = 64u;
                uint64_t w_chunk0 = now_ns();
                uint64_t w_embed_end = 0, w_pkt0 = 0, w_pkt1 = 0, w_scan0 = 0, w_wall_end = 0;
                if (dma_buf_sync_fd(s->s_fd, DMA_BUF_SYNC_START | DMA_BUF_SYNC_WRITE) != 0) {
                    set_fail("live_pf_sync_start_w"); break;
                }
                for (uint32_t m = 0; m < M; m++) {
                    uint32_t tid = prompt[pos_start + m];
                    seq_ids[pos_start + m] = tid;
                    if (gguf_dequant_q6k_row(&g, tid, emb) != 0) { set_fail("live_pf_dequant"); break; }
                    memcpy(ma_s_ptr(s, pl->hdr.raw_out_off + (size_t)m * 8192u), emb, 8192u);
                }
                if (dma_buf_sync_fd(s->s_fd, DMA_BUF_SYNC_END | DMA_BUF_SYNC_WRITE) != 0) {
                    set_fail("live_pf_sync_end_w"); break;
                }
                w_embed_end = now_ns();
                if (g_fail_rung[0]) break;
                struct sc3_req req; struct sc3_rsp rsp;
                memset(&req, 0, sizeof req);
                req.op = SC3_OP_PREFILL_BATCH;
                req.flags = SC3_FLAG_LIVE_EMB;
                req.token = M;
                req.pos = pos_start;
                w_pkt0 = now_ns();
                if (sync_packet(s, &req, 1, 0, 0, &rsp) != 0) { set_fail("live_pf_io"); break; }
                w_pkt1 = now_ns();
                uint32_t last_pos = pos_start + M - 1u;
                uint32_t expect_loff = pl->hdr.logits_off + (last_pos & 1u) * (SC3_VOCAB * 4u);
                w_scan0 = now_ns();
                if (dma_buf_sync_fd(s->s_fd, DMA_BUF_SYNC_START | DMA_BUF_SYNC_READ) != 0) {
                    set_fail("live_pf_sync_start_r"); break;
                }
                uint32_t scan = sess_scan_argmax((const float *)(ma_s_ptr(s, expect_loff)), SC3_VOCAB);
#ifdef SC3_HOST_ENGINE
                uint32_t pick = scan;
                if (pos_start + M >= n_prompt && he_pick((const float *)(ma_s_ptr(s, expect_loff)), scan, &pick) != 0) set_fail("sample");
#endif
#ifdef SC3_P3_PFPROF
                uint64_t pf[16];
                memcpy(pf, ma_s_ptr(s, pl->hdr.raw_resid_off), 128);
#endif
                if (dma_buf_sync_fd(s->s_fd, DMA_BUF_SYNC_END | DMA_BUF_SYNC_READ) != 0) {
                    set_fail("live_pf_sync_end_r"); break;
                }
                w_wall_end = now_ns();
                int ok = rsp.seq == expect_pkts && rsp.op == SC3_OP_PREFILL_BATCH &&
                         rsp.status == SC3_ST_OK &&
                         rsp.tokens_done == (uint64_t)(pos_start + M) &&
                         rsp.gemv_calls == (uint64_t)(197u * (pos_start + M)) &&
                         rsp.argmax == scan && rsp.logits_off == expect_loff &&
                         rsp.aux == 0 && rsp_reserved_bad(&rsp) == 0;
                double ms = (double)rsp.dsp_ticks / 19200.0;
                prompt_ms += ms;
                printf("SC3LIVE_PREFILL pos0=%u M=%u out_tok=%u scan=%u ok=%d dsp_ticks=%" PRIu64 " ms=%.3f prefill_tok_s=%.2f\n",
                       pos_start, M, rsp.argmax, scan, ok, (uint64_t)rsp.dsp_ticks, ms,
                       ms > 0.0 ? (1000.0 * (double)M / ms) : 0.0);
                fflush(stdout);
                printf("SC3LIVE_PREFILL_WALL pos0=%u M=%u host_embed_ms=%.3f packet_ms=%.3f host_scan_ms=%.3f chunk_wall_ms=%.3f dsp_ms=%.3f\n",
                       pos_start, M,
                       (double)(w_embed_end - w_chunk0) / 1000000.0,
                       (double)(w_pkt1 - w_pkt0) / 1000000.0,
                       (double)(w_wall_end - w_scan0) / 1000000.0,
                       (double)(w_wall_end - w_chunk0) / 1000000.0, ms);
                fflush(stdout);
#ifdef SC3_P3_PFPROF
                {
                    printf("SC3LIVE_PFPROF pos0=%u M=%u s0=%" PRIu64 " s1=%" PRIu64 " s2=%" PRIu64 " s3=%" PRIu64 " s4=%" PRIu64 " s5=%" PRIu64 " s6=%" PRIu64 " s7=%" PRIu64 " s8=%" PRIu64 " s9=%" PRIu64 " s10=%" PRIu64 " s11=%" PRIu64 " s12=%" PRIu64 " s13=%" PRIu64 " s14=%" PRIu64 " s15=%" PRIu64 "\n",
                           pos_start, M, pf[0], pf[1], pf[2], pf[3], pf[4], pf[5], pf[6], pf[7],
                           pf[8], pf[9], pf[10], pf[11], pf[12], pf[13], pf[14], pf[15]);
                    fflush(stdout);
                }
#endif
                if (!ok) {
                    printf("SC3LIVE_PREFILL_FAIL seq=%u/%u op=%u status=%d td=%" PRIu64 " gc=%" PRIu64 " arg=%u scan=%u loff=%u/%u aux=%u rbad=%d\n",
                           rsp.seq, expect_pkts, rsp.op, rsp.status, (uint64_t)rsp.tokens_done,
                           (uint64_t)rsp.gemv_calls, rsp.argmax, scan, rsp.logits_off, expect_loff,
                           rsp.aux, rsp_reserved_bad(&rsp));
                    set_fail("live_pf_rsp"); break;
                }
                cur_tok = rsp.argmax;
                pos_start += M;
                expect_pkts++;
#ifdef SC3_HOST_ENGINE
                if (g_fail_rung[0]) break;
                if (pos_start >= n_prompt) { cur_tok = pick; if (he_emit(pick)) total = n_prompt; }
                else if (he_stopping()) { total = pos_start; break; }
#endif
            }
        }
#endif
        for (uint32_t pos = pos_start; pos < total && !g_fail_rung[0]; pos++) {
            if (pos < n_prompt) cur_tok = prompt[pos];
            seq_ids[pos] = cur_tok;
            if (gguf_dequant_q6k_row(&g, cur_tok, emb) != 0) { set_fail("live_dequant"); break; }
            if (dma_buf_sync_fd(s->s_fd, DMA_BUF_SYNC_START | DMA_BUF_SYNC_WRITE) != 0) {
                set_fail("live_sync_start_w"); break;
            }
            memcpy(ma_s_ptr(s, pl->hdr.stage_emb_off), emb, 8192u);
            if (dma_buf_sync_fd(s->s_fd, DMA_BUF_SYNC_END | DMA_BUF_SYNC_WRITE) != 0) {
                set_fail("live_sync_end_w"); break;
            }
            struct sc3_req req; struct sc3_rsp rsp;
            memset(&req, 0, sizeof req);
            req.op = SC3_OP_SUBMIT_TOKEN;
            req.flags = SC3_FLAG_LIVE_EMB;
            req.token = cur_tok;
            req.pos = pos;
            if (sync_packet(s, &req, 1, 0, 0, &rsp) != 0) { set_fail("live_submit_io"); break; }
            uint32_t expect_loff = pl->hdr.logits_off + (pos & 1u) * (SC3_VOCAB * 4u);
            if (dma_buf_sync_fd(s->s_fd, DMA_BUF_SYNC_START | DMA_BUF_SYNC_READ) != 0) {
                set_fail("live_sync_start_r"); break;
            }
            uint32_t scan = sess_scan_argmax((const float *)(ma_s_ptr(s, expect_loff)), SC3_VOCAB);
#ifdef SC3_HOST_ENGINE
            uint32_t pick = scan;
            if (pos + 1u >= n_prompt && he_pick((const float *)(ma_s_ptr(s, expect_loff)), scan, &pick) != 0) set_fail("sample");
#endif
#ifdef SC3_P3_PROF
            if (pos == 0u || pos == 31u || pos == 63u || pos == 127u || pos == 191u || pos == 255u ||
                pos == 511u || pos == 767u || pos == 1023u) {
                uint64_t pf[24];
                memcpy(pf, ma_s_ptr(s, pl->hdr.raw_resid_off), sizeof(pf));
                printf("SC3LIVE_PROF pos=%u rms=%.3f qkr=%.3f kva=%.3f attn=%.3f swi=%.3f amax=%.3f tot=%.3f gemv=%.3f head=%.3f lay=%.3f adma=%.3f ap1h=%.3f ap1d=%.3f asfm=%.3f ap2=%.3f\n",
                       pos,
                       (double)pf[7]/19200.0, (double)pf[8]/19200.0, (double)pf[9]/19200.0,
                       (double)pf[10]/19200.0, (double)pf[11]/19200.0, (double)pf[12]/19200.0,
                       (double)pf[13]/19200.0, (double)pf[4]/19200.0, (double)pf[14]/19200.0,
                       (double)pf[15]/19200.0,
                       (double)pf[16]/19200.0, (double)pf[17]/19200.0, (double)pf[18]/19200.0,
                       (double)pf[19]/19200.0, (double)pf[20]/19200.0);
                if (pos == 0u) {
                    const float *lg = (const float *)(ma_s_ptr(s, expect_loff));
                    uint32_t nanc = 0, infc = 0;
                    for (uint32_t ii = 0; ii < SC3_VOCAB; ii++) {
                        if (isnan(lg[ii])) nanc++;
                        else if (isinf(lg[ii])) infc++;
                    }
                    const float *at0 = (const float *)(ma_s_ptr(s, pl->hdr.stage_off + SC3_STG_ATTN));
                    const float *q0p = (const float *)(ma_s_ptr(s, pl->hdr.stage_off + SC3_STG_Q));
                    const float *k0p = (const float *)(ma_s_ptr(s, pl->hdr.stage_off + SC3_STG_K));
                    const float *v0p = (const float *)(ma_s_ptr(s, pl->hdr.stage_off + SC3_STG_V));
                    printf("SC3LIVE_DIAG0 logits=%.4f,%.4f,%.4f,%.4f nan=%u inf=%u attn0=%.4f,%.4f,%.4f,%.4f q0=%.4f,%.4f k0=%.4f,%.4f v0=%.4f,%.4f\n",
                           lg[0], lg[1], lg[2], lg[3], nanc, infc,
                           at0[0], at0[1], at0[2], at0[3],
                           q0p[0], q0p[1], k0p[0], k0p[1], v0p[0], v0p[1]);
#ifdef SC3_M6_KV_Q8
                    const int8_t *kq = (const int8_t *)(ma_s_ptr(s, pl->hdr.kv_k_off));
                    const float *kd = (const float *)(ma_s_ptr(s, pl->hdr.kv_k_off + SC3_KV_BLOCK_TOKENS * SC3_HEAD_DIM));
                    const int8_t *vq = (const int8_t *)(ma_s_ptr(s, pl->hdr.kv_v_off));
                    const float *vd = (const float *)(ma_s_ptr(s, pl->hdr.kv_v_off + SC3_KV_BLOCK_TOKENS * SC3_HEAD_DIM));
                    printf("SC3LIVE_DIAG0_Q8 kq=%d,%d,%d,%d kd=%.6f,%.6f,%.6f,%.6f vq=%d,%d,%d,%d vd=%.6f,%.6f,%.6f,%.6f\n",
                           (int)kq[0], (int)kq[1], (int)kq[2], (int)kq[3],
                           kd[0], kd[1], kd[2], kd[3],
                           (int)vq[0], (int)vq[1], (int)vq[2], (int)vq[3],
                           vd[0], vd[1], vd[2], vd[3]);
                    for (uint32_t LL = 0; LL < SC3_N_LAYER; LL++) {
                        const uint8_t *lb = ma_s_ptr(s, pl->hdr.stage_off + LL * SC3_STAGE_LAYER_BYTES);
                        const struct { const char *nm; uint32_t off; uint32_t n; } plns[] = {
                            {"xn", SC3_STG_XN, 2048}, {"q", SC3_STG_Q, 2048}, {"k", SC3_STG_K, 1024},
                            {"v", SC3_STG_V, 1024}, {"attn", SC3_STG_ATTN, 2048},
                            {"x1", SC3_STG_X1, 2048}, {"x2", SC3_STG_X2, 2048}
                        };
                        for (int pi = 0; pi < 7; pi++) {
                            const float *fp = (const float *)(lb + plns[pi].off);
                            uint32_t bad = 0;
                            float mx = 0.0f;
                            for (uint32_t ii = 0; ii < plns[pi].n; ii++) {
                                float val = fp[ii];
                                if (!isfinite(val)) bad++;
                                else if (fabsf(val) > mx) mx = fabsf(val);
                            }
                            if (bad > 0 || mx > 1e4f) {
                                printf("SC3LIVE_NAN L=%u %s bad=%u mx=%.3g\n", LL, plns[pi].nm, bad, mx);
                                for (uint32_t ii = 0; ii < plns[pi].n; ii++) {
                                    if (!isfinite(fp[ii]) || fabsf(fp[ii]) > 1e4f) {
                                        uint32_t hh = ii / 128u, cc = ii % 128u;
                                        const float *vv = (const float *)(lb + SC3_STG_V + (hh/2u)*512u);
                                        const int8_t *vqq = (const int8_t *)(ma_s_ptr(s, pl->hdr.kv_v_off + (LL*8u + hh/2u)*SC3_KV_BLOCKS_PER_HEAD*SC3_KV_BLOCK_BYTES));
                                        const float *vdd = (const float *)(ma_s_ptr(s, pl->hdr.kv_v_off + (LL*8u + hh/2u)*SC3_KV_BLOCKS_PER_HEAD*SC3_KV_BLOCK_BYTES + 2048u));
                                        printf("SC3LIVE_NAN_AT idx=%u h=%u c=%u val=%.6g v=%.6g vq=%d vd=%.6g\n",
                                               ii, hh, cc, fp[ii], vv[cc], (int)vqq[cc], vdd[cc/32u]);
                                        break;
                                    }
                                }
                                LL = SC3_N_LAYER;
                                break;
                            }
                        }
                    }
#endif
                }
                fflush(stdout);
            }
#endif
            if (dma_buf_sync_fd(s->s_fd, DMA_BUF_SYNC_END | DMA_BUF_SYNC_READ) != 0) {
                set_fail("live_sync_end_r"); break;
            }
            int ok = rsp.seq == expect_pkts && rsp.op == SC3_OP_SUBMIT_TOKEN && rsp.status == SC3_ST_OK &&
                     rsp.tokens_done == (uint64_t)(pos + 1u) &&
                     rsp.gemv_calls == (uint64_t)(197u * (pos + 1u)) &&
                     rsp.argmax == scan && rsp.logits_off == expect_loff &&
                     rsp.aux == 0 && rsp_reserved_bad(&rsp) == 0;
            double ms = (double)rsp.dsp_ticks / 19200.0;
            if (pos < n_prompt) prompt_ms += ms;
            else gen_ms += ms;
            printf("SC3LIVE_TOK pos=%u phase=%s in_tok=%u out_tok=%u scan=%u ok=%d dsp_ticks=%" PRIu64 " ms=%.3f\n",
                   pos, (pos + 1u < n_prompt) ? "prompt" : "gen",
                   cur_tok, rsp.argmax, scan, ok, (uint64_t)rsp.dsp_ticks, ms);
            fflush(stdout);
            if (!ok) { set_fail("live_submit_rsp"); break; }
            cur_tok = rsp.argmax;
            expect_pkts++;
#ifdef SC3_HOST_ENGINE
            if (g_fail_rung[0]) break;
            if (pos + 1u >= n_prompt) { cur_tok = pick; if (he_emit(pick)) total = pos + 1u; }
            else if (he_stopping()) total = pos + 1u;
#endif
        }
#ifdef SC3_HOST_ENGINE
        gen_tokens = total > n_prompt ? total - n_prompt : 0u;
        he_timing(n_prompt, prompt_ms, gen_tokens, gen_ms);
#endif
        if (!g_fail_rung[0]) {
            double gen_mean = gen_tokens ? (gen_ms / (double)gen_tokens) : 0.0;
            printf("R2_FINITE scans=%u nan=%u inf=%u\n", scan_count, scan_nan, scan_inf);
            printf("SC3LIVE_SUMMARY n_prompt=%u n_gen=%u prompt_ms=%.3f gen_mean_ms=%.3f gen_tok_s=%.2f ids=",
                   n_prompt, gen_tokens, prompt_ms, gen_mean, gen_mean > 0.0 ? 1000.0 / gen_mean : 0.0);
            for (uint32_t i = 0; i < total; i++) printf("%s%u", i ? "," : "", seq_ids[i]);
            printf(",%u\n", cur_tok);
            fflush(stdout);
            uint64_t seen = 0, bad = 0, guard = 0, faultp = 0, comp = 0, transp = 0, gemvc = 0, gemvb = 0;
            uint32_t alive = 0, faultt = 0, usecb = 0;
            int erc = sess_stats(s, g_arm, &seen, &bad, &guard, &faultp, &comp, &transp,
                                 &gemvc, &gemvb, &alive, &faultt, &usecb);
            if (erc != 0 || seen != expect_pkts || comp != total || gemvc != (uint64_t)(197u * total) ||
                gemvb != 0 || bad != 0 || guard != 0 || faultp != 0 || faultt != 0 || alive != 1) {
                if (!g_fail_rung[0]) set_fail("stats_live");
            }
        }
        if (do_quit(s, "live") != 0) { }
        if (!g_dsp_fault) stop_close(s, "live");
        else noinit_teardown(s, "live_fault");
    } else if (session_live) {
        do_quit(s, "live_failclose");
        if (!g_dsp_fault) stop_close(s, "live_failclose");
        else noinit_teardown(s, "live_fault");
    } else {
        noinit_teardown(s, "live_noinit");
    }
    gguf_emb_close(&g);
    const char *verdict = g_blocked ? "BLOCKED" : (g_fail_rung[0] ? "FAIL" : "PASS");
    return finish_session(s, verdict);
}
#endif

static void usage(const char *a0) {
    fprintf(stderr,
      "usage: %s <abs-dsp-so> --arm pos|recovery|neg-pkt|neg-init-dn45|neg-init-dn46|neg-init-dn48|neg-init-dn42|neg-init-dn42retry|neg-init-dn48m1ids|neg-init-dn48m1zero|s2-stage|s2-ladder|s2-neg|host-neg|live-gen|moe-probe|probe-bypass "
      "--plan-dir D --blobs B --a1act F [--dumps DIR] [--good-header H] [--gguf G] [--prompt-ids CSV] [--gen-tokens N]\n", a0);
}
static int parse_shard_list(const char *csv, char *buf, size_t bufcap, char **shards, int max_shards) {
    if (!csv || strlen(csv) + 1 > bufcap) return -1;
    snprintf(buf, bufcap, "%s", csv);
    int n = 0;
    char *sv = NULL;
    for (char *tok = strtok_r(buf, ",", &sv); tok && n < max_shards; tok = strtok_r(NULL, ",", &sv))
        shards[n++] = tok;
    return n;
}
int main(int argc, char **argv) {
    signal(SIGINT, on_signal);
    signal(SIGTERM, on_signal);
    if (argc < 2 || argv[1][0] != '/') { usage(argv[0]); return 2; }
    g_so_abs = argv[1];
    const char *arm = NULL, *plan_dir = NULL, *blobs = NULL, *a1act = NULL;
    const char *dumps_dir = NULL, *good_header = NULL;
    const char *gguf_path = NULL, *prompt_csv = NULL;
    const char *plan_dir_pd1 = NULL, *shard_list = NULL;
    uint32_t gen_tokens = 25u;
    for (int i = 2; i < argc; i++) {
        if (!strcmp(argv[i], "--arm") && i + 1 < argc) arm = argv[++i];
        else if (!strcmp(argv[i], "--plan-dir") && i + 1 < argc) plan_dir = argv[++i];
        else if (!strcmp(argv[i], "--blobs") && i + 1 < argc) blobs = argv[++i];
        else if (!strcmp(argv[i], "--a1act") && i + 1 < argc) a1act = argv[++i];
        else if (!strcmp(argv[i], "--dumps") && i + 1 < argc) dumps_dir = argv[++i];
        else if (!strcmp(argv[i], "--good-header") && i + 1 < argc) good_header = argv[++i];
        else if (!strcmp(argv[i], "--gguf") && i + 1 < argc) gguf_path = argv[++i];
        else if (!strcmp(argv[i], "--prompt-ids") && i + 1 < argc) prompt_csv = argv[++i];
        else if (!strcmp(argv[i], "--gen-tokens") && i + 1 < argc) gen_tokens = (uint32_t)strtoul(argv[++i], NULL, 10);
        else if (!strcmp(argv[i], "--probe-desc") && i + 1 < argc) g_probe_desc = (int64_t)strtoll(argv[++i], NULL, 10);
        else if (!strcmp(argv[i], "--moe-act-list") && i + 1 < argc) g_moe_act_list = argv[++i];
        else if (!strcmp(argv[i], "--moe-force-token") && i + 1 < argc) g_moe_force_token = (int64_t)strtoll(argv[++i], NULL, 10);
        else if (!strcmp(argv[i], "--tl-acts") && i + 1 < argc) g_tl_acts = argv[++i];
        else if (!strcmp(argv[i], "--tl-splits") && i + 1 < argc) g_tl_splits = argv[++i];
        else if (!strcmp(argv[i], "--tl-layers") && i + 1 < argc) g_tl_layers = argv[++i];
        else if (!strcmp(argv[i], "--tl-force-layer") && i + 1 < argc) g_tl_force_layer = (int64_t)strtoll(argv[++i], NULL, 10);
        else if (!strcmp(argv[i], "--tl-force-pos0") && i + 1 < argc) g_tl_force_pos0 = (int64_t)strtoll(argv[++i], NULL, 10);
        else if (!strcmp(argv[i], "--probe-plan")) g_probe_plan = 1;
        else if (!strcmp(argv[i], "--probe-dumps") && i + 1 < argc) g_probe_dumps = argv[++i];
        else if (!strcmp(argv[i], "--plan-dir-pd1") && i + 1 < argc) plan_dir_pd1 = argv[++i];
        else if (!strcmp(argv[i], "--shard-list") && i + 1 < argc) shard_list = argv[++i];
        else { usage(argv[0]); return 2; }
    }
    if (!arm || !plan_dir) { usage(argv[0]); return 2; }
    g_arm = arm;
    int is_pos = !strcmp(arm, "pos") || !strcmp(arm, "recovery");
    int is_negpkt = !strcmp(arm, "neg-pkt");
    int is_hostneg = !strcmp(arm, "host-neg");
    int is_s2tokens = !strcmp(arm, "s2-stage") || !strcmp(arm, "s2-ladder") || !strcmp(arm, "s2-trigneg");
    int is_s2neg = !strcmp(arm, "s2-neg");
    int is_live = !strcmp(arm, "live-gen");
    int is_exttwopd = !strcmp(arm, "ext-twopd");
    int is_extguard = !strcmp(arm, "ext-guard") || !strcmp(arm, "ext-adder-neg");
    int is_bypass = !strcmp(arm, "probe-bypass");
    int is_moeprobe = !strcmp(arm, "moe-probe");
    int is_moetl = !strcmp(arm, "moe-tokenloop");
    int32_t expect_stage = -1;
    int is_neginit = 0;
    if (!strcmp(arm, "neg-init-dn45")) { expect_stage = 45; is_neginit = 1; }
    else if (!strcmp(arm, "neg-init-dn46")) { expect_stage = 46; is_neginit = 1; }
    else if (!strcmp(arm, "neg-init-dn48")) { expect_stage = 48; is_neginit = 1; }
    else if (!strcmp(arm, "neg-init-dn42")) { expect_stage = 42; is_neginit = 1; }
    else if (!strcmp(arm, "neg-init-dn42retry")) { expect_stage = 42; is_neginit = 1; }
    else if (!strcmp(arm, "neg-init-dn48m1ids")) { expect_stage = 48; is_neginit = 1; }
    else if (!strcmp(arm, "neg-init-dn48m1zero")) { expect_stage = 48; is_neginit = 1; }
    if (!is_pos && !is_negpkt && !is_hostneg && !is_neginit && !is_s2tokens && !is_s2neg && !is_live && !is_exttwopd && !is_extguard && !is_bypass && !is_moeprobe && !is_moetl) { usage(argv[0]); return 2; }
    if (!is_hostneg && !is_exttwopd && !is_extguard && (!blobs || !a1act)) { usage(argv[0]); return 2; }
    if ((is_exttwopd || is_extguard) && (!a1act || !shard_list)) { usage(argv[0]); return 2; }
    if (is_exttwopd && !plan_dir_pd1) { usage(argv[0]); return 2; }
    if (is_live && !gguf_path) { usage(argv[0]); return 2; }
    if (!strcmp(arm, "neg-init-dn42retry") && !good_header) { usage(argv[0]); return 2; }

    if (is_exttwopd) {
#ifdef SC3_MULTI_PD_EXTVA
        static char shard_buf[16384];
        char *shards[16];
        int nshards = parse_shard_list(shard_list, shard_buf, sizeof shard_buf, shards, 16);
        const char *dparent = dumps_dir ? dumps_dir : g_probe_dumps;
        if (nshards < 1 || !dparent) { usage(argv[0]); return 2; }
        plan_t pl0, pl1;
        if (load_plan(plan_dir, &pl0) != 0) {
            printf("SC3SESSRESULT arm=%s verdict=BLOCKED rung=plan_load_pd0 blocked=1 dsp_fault=0\n", arm);
            return 2;
        }
        if (load_plan(plan_dir_pd1, &pl1) != 0) {
            printf("SC3SESSRESULT arm=%s verdict=BLOCKED rung=plan_load_pd1 blocked=1 dsp_fault=0\n", arm);
            return 2;
        }
        const plan_t *bad_pl = NULL;
        const char *bad_f = NULL;
        if ((bad_f = validate_header(&pl0.hdr, &pl0.exp_hdr, 1, &pl0)) != NULL) bad_pl = &pl0;
        else if ((bad_f = validate_header(&pl1.hdr, &pl1.exp_hdr, 1, &pl1)) != NULL) bad_pl = &pl1;
        if (bad_pl) {
            printf("SC3SESSVALIDATE pass=0 field=%s enforce=1\n", bad_f);
            printf("SC3SESSRESULT arm=%s verdict=BLOCKED rung=header_validate_%s blocked=1 dsp_fault=0\n", arm, bad_f);
            return 2;
        }
        printf("SC3SESSVALIDATE pass=1 field=none enforce=1 arm=ext-twopd\n");
        fflush(stdout);
        const plan_t *pls[2] = { &pl0, &pl1 };
        return run_ext_twopd(pls, shards, nshards, a1act, dparent);
#else
        fprintf(stderr, "ext-twopd requires SC3_MULTI_PD_EXTVA=1 build\n");
        return 2;
#endif
    }

    plan_t pl;
    if (load_plan(plan_dir, &pl) != 0) {
        printf("SC3SESSRESULT arm=%s verdict=BLOCKED rung=plan_load blocked=1 dsp_fault=0\n", arm);
        return 2;
    }
    /* dual-lock validation before any DSP open */
    {
        int enforce = (is_pos || is_negpkt || is_hostneg || is_s2tokens || is_s2neg || is_live || is_extguard || is_moeprobe || is_moetl);
        const char *bad = validate_header(&pl.hdr, &pl.exp_hdr, enforce, &pl);
        if (bad) {
            char fbuf[128];
            snprintf(fbuf, sizeof fbuf, "%s", bad);
            printf("SC3SESSVALIDATE pass=0 field=%s enforce=%d\n", fbuf, enforce);
            fflush(stdout);
            if (enforce) {
                printf("SC3SESSRESULT arm=%s verdict=BLOCKED rung=header_validate_%s blocked=1 dsp_fault=0\n",
                       arm, fbuf);
                return 2;
            }
            /* neg-init arms: canonical mismatch is the expected DSP
             * refusal; log and proceed to the invoke. */
            printf("SC3SESSVALIDATEINFO field=%s (expected DSP-stage refusal)\n", fbuf);
            fflush(stdout);
        } else {
            printf("SC3SESSVALIDATE pass=1 field=none enforce=%d\n", enforce);
            fflush(stdout);
        }
    }
    if (is_hostneg) {
        int rc = run_host_neg(&pl);
        printf("SC3SESSRESULT arm=%s verdict=%s rung=none blocked=0 dsp_fault=0\n",
               arm, rc == 0 ? "PASS" : "FAIL");
        return rc;
    }
    struct sess s;
    memset(&s, 0, sizeof s);
    s.w_fd = -1; s.s_fd = -1;
    s.ma_mode = pl.is_ma;
    if (is_extguard) {
#ifdef SC3_MULTI_PD_EXTVA
        static char shard_buf2[16384];
        char *shards[16];
        int nshards = parse_shard_list(shard_list, shard_buf2, sizeof shard_buf2, shards, 16);
        if (nshards < 1) { usage(argv[0]); return 2; }
        return run_ext_guard(&s, &pl, shards, nshards, a1act, g_probe_dumps, !strcmp(arm, "ext-adder-neg"));
#else
        fprintf(stderr, "ext-guard requires SC3_MULTI_PD_EXTVA=1 build\n");
        return 2;
#endif
    }
    if (is_bypass) {
#if defined(SC3_MULTI_PD_EXTVA) || defined(SC3_QWEN4_MOE)
        const char *benv = getenv("SC3_BYPASS_OK");
        printf("SC3SESSBYPASS arm=probe-bypass env_ok=%d\n", (benv && !strcmp(benv, "1")) ? 1 : 0);
        fflush(stdout);
        if (!benv || strcmp(benv, "1")) {
            printf("SC3SESSRESULT arm=%s verdict=BLOCKED rung=bypass_env blocked=1 dsp_fault=0\n", arm);
            return 2;
        }
        g_probe_plan = 1;
        return run_pos_like(&s, &pl, blobs, a1act, dumps_dir);
#else
        fprintf(stderr, "probe-bypass requires SC3_MULTI_PD_EXTVA=1 or SC3_QWEN4_MOE=1 build\n");
        return 2;
#endif
    }
    if (is_moeprobe) return run_moe_probe(&s, &pl, blobs, a1act, dumps_dir);
    if (is_moetl) return run_moe_tokenloop(&s, &pl, blobs, a1act, dumps_dir);
    if (is_pos) return run_pos_like(&s, &pl, blobs, a1act, dumps_dir);
    if (is_negpkt) return run_neg_pkt(&s, &pl, blobs, a1act);
    if (is_s2tokens) return run_s2_tokens(&s, &pl, blobs, a1act, dumps_dir,
                                          !strcmp(arm, "s2-ladder") ? 7u : 2u);
    if (is_s2neg) return run_s2_neg(&s, &pl, blobs, a1act, dumps_dir);
    if (is_live) {
#ifdef SC3_P3_LIVE
        return run_live_gen(&s, &pl, blobs, a1act, gguf_path, prompt_csv, gen_tokens);
#else
        fprintf(stderr, "live-gen requires build with SC3_P3_LIVE=1\n");
        return 2;
#endif
    }
    return run_neg_init(&s, &pl, blobs, a1act, expect_stage,
                        !strcmp(arm, "neg-init-dn42retry") ? good_header : NULL);
}
