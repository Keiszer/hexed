/* he_state.h: the state after a prompt (or any token) in a file, and back into another process. Part of quasar_gen.c.
 *
 * What a conversation leaves behind lies in the state areas, which the host has mapped: for an attention layer the cached keys and
 * values and the indexer's keys, pools, positions and last list; for a GDN layer its last inputs and its state; for the engram step
 * its history. Everything the DSP remembers beside that (kept rows, marks) is rebuilt when a token does not follow the last one.
 * One thing it postpones: up to seven updates of the GDN states after single tokens. STATE_SYNC writes them out and says so
 * (SC3_SYNC_SETTLED); an engine that does not say so may only save right after a prompt batch, which leaves none.
 *
 * The file: a page with struct hs_head, the token ids, then one part a layer and one for the engram step, each at a whole page. It
 * depends on neither the context length nor the number of DSP sessions. It fits only the same model, table and engine; the sums
 * find damaged files. It holds the conversation in readable form, so only its owner may read it. */
#include <sys/statvfs.h>
#define HS_MAGIC "HXSTATE1"
#define HS_LAYOUT 2u /* to be raised with any change of the parts below */
#define HS_PAGE 4096ull
#define HS_LAYERS 64
enum { HS_NONE, HS_ATTENTION, HS_GDN, HS_ENGRAM };
struct hs_part { uint32_t kind, spare; uint64_t at, bytes, sum; };
struct hs_head { char magic[8]; uint32_t layout, tokens, layers, kinds; /* kinds: of the keys and values (sc3_kv_rows.h) */ uint64_t model, table, engine, size, ids_sum; struct hs_part part[HS_LAYERS + 1]; uint64_t sum; }; /* the last part: engram */
_Static_assert(sizeof(struct hs_head) <= HS_PAGE, "one page");
#define HS_UP(x) (((uint64_t)(x) + HS_PAGE - 1u) / HS_PAGE * HS_PAGE)

static struct hs_shared { struct hs_head h; char path[PATH_MAX]; uint32_t cmd, single, slot, mark; _Atomic uint32_t done, bad, turn; } *hs; /* seen by all sessions */
enum { HS_SAVE = 1, HS_LOAD, HS_MARK, HS_BACK, HS_EMPTY, HS_FRESH, HS_NO_ROOM = 6, HS_LOOK }; /* cmd; HS_NO_ROOM: an error */
#define HS_SLOTS 2
#define HS_MARKS 3
static uint32_t n_go;

/* for finding damage, not against forgery */
static uint64_t hs_sum(const void *p, size_t n, uint64_t h) {
    const uint8_t *b = p; uint64_t v[4] = { h ^ 0x9E3779B97F4A7C15ull, h + 0xC2B2AE3D27D4EB4Full, ~h, h ^ n }, x[4]; const uint64_t K = 0xD6E8FEB86659FD93ull;
    for (; n >= 32; n -= 32, b += 32) { memcpy(x, b, 32); for (int i = 0; i < 4; i++) { v[i] = (v[i] ^ x[i]) * K; v[i] ^= v[i] >> 32; } }
    memset(x, 0, sizeof x); if (n) memcpy(x, b, n);
    for (int i = 0; i < 4; i++) { v[i] = (v[i] ^ x[i]) * K; v[i] ^= v[i] >> 29; h = (h ^ v[i]) * K; h ^= h >> 32; }
    return h;
}
/* a large file by its size and its first and last MiB; whole: all of it */
static int hs_file_key(const char *path, int whole, uint64_t *key) {
    const size_t M = 1u << 20; uint8_t *b = malloc(M); const int fd = open(path, O_RDONLY | O_CLOEXEC); struct stat s; int bad = !b || fd < 0 || fstat(fd, &s) != 0; uint64_t h = bad ? 0 : (uint64_t)s.st_size;
    for (off_t at = 0; !bad && at < s.st_size; at += (off_t)M) {
        if (!whole && at == (off_t)M && s.st_size > 2 * (off_t)M) at = s.st_size - (off_t)M;
        const ssize_t n = pread(fd, b, M, at); if (n <= 0) bad = 1; else h = hs_sum(b, (size_t)n, h);
    }
    if (fd >= 0) close(fd);
    free(b); *key = h; return bad;
}
static uint64_t hs_bytes(uint32_t kind, uint64_t t) {
    if (kind == HS_ATTENTION) return 2u * (sc3_kv_plane(SC3_KV_K(g_kinds), (uint32_t)(t + 15u) & ~15u) + sc3_kv_plane(SC3_KV_V(g_kinds), (uint32_t)(t + 15u) & ~15u)) + sizeof(struct sc3_qsa_state) + t * 256u + (t / 4u + 31u) / 32u * 12416u + t * 8u + SC3_QSA_MAX_SEL * 4u;
    return kind == HS_GDN ? 98304u + 2097152u : kind == HS_ENGRAM ? SC3_PLE_STATE_BYTES : 0u;
}
/* the pieces of layer l of this session (-1: engram), in the order of the file */
struct hs_seg { uint8_t *p; uint64_t n; };
static int hs_segs(int l, uint64_t t, struct hs_seg *s) {
    int n = 0;
    if (l < 0) { const struct sc3_ple *e = (const void *)((const uint8_t *)H + H->ple_off); s[n++] = (struct hs_seg){ ar[e->state_arena] + e->state_off, SC3_PLE_STATE_BYTES }; return n; }
    int a = 0, d = 0; for (int i = 0; i < l; i++) { if (is_fa(i)) a++; else d++; }
    uint8_t *b = st_at(l);
    if (is_fa(l)) {
        const struct sc3_fa_layer *f = (const struct sc3_fa_layer *)((const uint8_t *)H + H->fa_tab_off) + a; for (int k = 0; k < 4; k++) { const uint32_t kind = k > 1 ? SC3_KV_V(f->kv_type) : SC3_KV_K(f->kv_type); const uint64_t row = sc3_kv_plane(kind, (uint32_t)(t + 15u) & ~15u), plane = sc3_kv_plane(kind, f->kv_seq_max);
            s[n++] = (struct hs_seg){ b + (k > 1 ? f->v_cache_off : f->k_cache_off) + (uint64_t)(k & 1) * plane, row }; }
        const uint64_t blocks = (t / 4u + 31u) / 32u, z[6] = { sizeof(struct sc3_qsa_state), t * 256u, blocks * 8192u, t * 8u, 0, SC3_QSA_MAX_SEL * 4u }; /* the scores (4) are only working space */
        for (int k = 0; k < 6; k++) if (z[k]) s[n++] = (struct hs_seg){ b + idx_at[l][k], z[k] };
        if (blocks) s[n++] = (struct hs_seg){ b + idx_at[l][2] + (uint64_t)(f->kv_seq_max / 4u + 31u) / 32u * 8192u, blocks * 4224u }; /* the pools' 8-bit keys (SC3_QSA8_OF): behind the room for all pools of the context, not behind the used ones */
    } else {
        const struct sc3_gdn_layer *g = (const struct sc3_gdn_layer *)((const uint8_t *)H + H->gdn_tab_off) + d;
        s[n++] = (struct hs_seg){ b + g->ring_off, 98304u }; s[n++] = (struct hs_seg){ b + g->state_off, 2097152u };
    }
    return n;
}
#ifdef HS_FAULTS /* test builds (cli/quasar/test/state-check.sh): HS_FAULT=10 * kind + piece leaves that piece out when loading; 98, 99: the last tokens before the loaded place unknown to the read-ahead, to the main thread */
static int hs_fault(void) { const char *e = getenv("HS_FAULT"); return e ? atoi(e) : 0; }
#else
static int hs_fault(void) { return 0; }
#endif
static int hs_part_io(int fd, int save, int l, uint64_t tokens, struct hs_part *p) { /* 0, 1 file error, 2 wrong sum */
    struct hs_seg s[12]; const int n = hs_segs(l, tokens, s); uint64_t at = p->at, h = p->kind, all = 0;
    const int f = save ? 0 : hs_fault() - 10 * (int)p->kind; if (f >= 0 && f < n && hs_fault()) { for (int i = 0; i < n; i++) { if (i != f && pread(fd, s[i].p, s[i].n, (off_t)at) != (ssize_t)s[i].n) return 1; at += s[i].n; } return 0; }
    for (int i = 0; i < n; i++) for (uint64_t k = 0; k < s[i].n;) {
        const size_t w = s[i].n - k > (8u << 20) ? (8u << 20) : (size_t)(s[i].n - k);
        for (size_t d = 0; d < w;) { const ssize_t r = save ? pwrite(fd, s[i].p + k + d, w - d, (off_t)(at + d)) : pread(fd, s[i].p + k + d, w - d, (off_t)(at + d)); if (r < 0 && errno == EINTR) continue; if (r <= 0) return 1; d += (size_t)r; }
        h = hs_sum(s[i].p + k, w, h); k += w; at += w; all += w;
    }
    if (all != p->bytes) return 1;
    if (save) p->sum = h;
    return !save && p->sum != h ? 2 : 0;
}
/* one session after the other: two may never have a request open at the same time. The turn goes on after an error, too */
static int hs_sync(uint32_t turn, uint32_t *aux) {
    if (await(&hs->turn, turn)) return 5;
    hg_request("first request: write the state out"); g_woken = 0; struct sc3_rsp r; memset(&r, 0, sizeof r); const int bad = packet(SC3_OP_QWEN4_STATE_SYNC, SC3_SYNC_AT, hs->h.tokens, 0, &r) != SC3_ST_OK; *aux = r.aux; say(&hs->turn, turn + 1u); return bad;
}
/* this session's layers; the plan and the path are in shared memory */
static int hs_mine(int save) {
    int bad; const uint32_t t = hs->h.tokens; uint32_t aux;
    bad = hs_sync((uint32_t)g_me, &aux); /* also before writing: the DSP's cache then holds nothing of these areas */
    if (!bad && save && hs->single && aux != SC3_SYNC_SETTLED) bad = 3;
    const int fd = bad ? -1 : open(hs->path, (save ? O_WRONLY : O_RDONLY) | O_CLOEXEC); if (fd < 0 && !bad) bad = 1;
    for (int l = 0; l < NL && !bad; l++) {
        bad = hs_part_io(fd, save, l, t, &hs->h.part[first_blk + l]);
        if (!bad && is_fa(l)) { const struct sc3_qsa_state *q = (const void *)(st_at(l) + idx_at[l][0]); if (q->valid != t || q->pools != t / 4u) { printf("layer %d holds %u rows and %u pools, not %u and %u\n", first_blk + l, q->valid, q->pools, t, t / 4u); bad = 4; } }
    }
    if (!bad && PL >= 0) bad = hs_part_io(fd, save, -1, t, &hs->h.part[HS_LAYERS]);
    if (!save) { const int e = hs_sync((uint32_t)(NS + g_me), &aux); if (!bad) bad = e; } /* nothing fetched ahead meanwhile may stay in the DSP's cache: transfers read memory */
    if (fd < 0) return bad;
    if (save && !bad && fsync(fd)) bad = 1;
    (void)posix_fadvise(fd, 0, 0, POSIX_FADV_DONTNEED); return close(fd) && save ? 1 : bad;
}
/* tests: the sum of every piece of the state at t tokens, and how many of its floats are not finite in the GDN states. Rows lie in groups of four, so only whole groups are looked at: what follows may differ */
static void hs_tell(const char *f, uint32_t t) {
    struct hs_seg s[12]; for (int l = PL >= 0 ? -1 : 0; l < NL; l++) { FILE *o = fopen(f, "a"); if (!o) return; const int n = hs_segs(l, l >= 0 && is_fa(l) ? t & ~3u : t, s); fprintf(o, "STATE %u layer %d %s", t, l < 0 ? -1 : first_blk + l, l < 0 ? "engram" : is_fa(l) ? "attention" : "gdn");
        for (int i = 0; i < n; i++) { uint32_t bad = 0; if (l >= 0 && !is_fa(l)) for (uint64_t z = 0; z + 4u <= s[i].n; z += 4u) { uint32_t u; memcpy(&u, s[i].p + z, 4); bad += (u & 0x7F800000u) == 0x7F800000u; } fprintf(o, " %llu:%08x", (unsigned long long)s[i].n, (unsigned)hs_sum(s[i].p, s[i].n, 0)); if (bad) fprintf(o, "(%u-not-finite)", bad); }
        fputc('\n', o); fclose(o); } /* a line at a time: every session writes into this file */
}
/* What cannot be cut back to fewer tokens (GDN states, engram history) and what says how many rows count (the indexer's head and last list): a copy
 * of it in memory, 66 MB for the whole model. HS_MARK takes one, HS_BACK returns to it, HS_EMPTY to the state of a new session, HS_FRESH checks that
 * this is what a new session holds. Rows after the place stay where they are and are written over; the indexer's rows are looked at up to its count. */
static int hs_step(uint32_t cmd) {
    static uint8_t *copy[HS_SLOTS][HS_MARKS]; struct hs_seg s[12]; uint32_t aux; uint64_t all = 0, at = 0; int bad = 0; const uint32_t t = hs->h.tokens;
    const int first = PL >= 0 ? -1 : 0; for (int l = first; l < NL; l++) { const int n = hs_segs(l, 0, s); for (int i = 0; i < n; i++) all += s[i].n; }
    uint8_t **const k = &copy[hs->slot][hs->mark]; if (cmd == HS_MARK && !*k && !(*k = malloc(all))) bad = HS_NO_ROOM;
    const int e = hs_sync((uint32_t)g_me, &aux); if (e) bad = e; else if (!bad && cmd == HS_MARK && aux != SC3_SYNC_SETTLED) bad = 3;
    if (cmd == HS_LOOK) { if (!bad) hs_tell(getenv("HX_STATE_SUMS"), t); return bad; } /* tests */
    if (cmd == HS_BACK && !*k) bad = 1;
    for (int l = first; l < NL && !bad; l++) {
        if (cmd == HS_MARK && l >= 0 && is_fa(l)) { const struct sc3_qsa_state *q = (const void *)(st_at(l) + idx_at[l][0]); if (q->valid != t) { printf("layer %d holds %u rows, not %u\n", first_blk + l, q->valid, t); bad = 4; break; } }
        const int n = hs_segs(l, 0, s); for (int i = 0; i < n; at += s[i++].n) {
            if (cmd == HS_MARK) memcpy(*k + at, s[i].p, s[i].n); else if (cmd == HS_BACK) { if (!hs_fault() || hs_fault() != 100 + 10 * (l < 0 ? HS_ENGRAM : is_fa(l) ? HS_ATTENTION : HS_GDN) + i) memcpy(s[i].p, *k + at, s[i].n); } else if (cmd == HS_EMPTY) memset(s[i].p, 0, s[i].n);
            else for (uint64_t z = 0; z < s[i].n; z++) if (s[i].p[z]) { printf("layer %d is not empty\n", first_blk + l); bad = 4; break; } }
    }
    if (cmd == HS_BACK || cmd == HS_EMPTY) { const int f = hs_sync((uint32_t)(NS + g_me), &aux); if (!bad) bad = f; } /* as after loading */
    if (cmd == HS_BACK && !bad && getenv("HX_STATE_SUMS")) hs_tell(getenv("HX_STATE_SUMS"), t); /* tests */
    return bad;
}
/* in the other sessions */
static void hs_child(void) { const int e = hs->cmd > HS_LOAD ? hs_step(hs->cmd) : hs_mine(hs->cmd == HS_SAVE); if (e) { printf("state: error %d\n", e); atomic_store(&hs->bad, (uint32_t)e); } atomic_fetch_add(&hs->done, 1u); syscall(SYS_futex, &hs->done, FUTEX_WAKE, INT_MAX, NULL, NULL, 0); }
/* every session at the same time */
static int hs_run(uint32_t cmd) {
    atomic_store(&hs->done, 0); atomic_store(&hs->bad, 0); atomic_store(&hs->turn, 0); hs->cmd = cmd; ++n_go; for (int k = 1; k < NS; k++) say(&sh->go[k], n_go);
    int bad = cmd > HS_LOAD ? hs_step(cmd) : hs_mine(cmd == HS_SAVE); if (await(&hs->done, (uint32_t)NS - 1u)) bad = 5; const int other = (int)atomic_load(&hs->bad); hs->cmd = 0; return bad ? bad : other;
}
static int hs_all(int save) { return hs_run(save ? HS_SAVE : HS_LOAD); }
static const char *hs_why(int e) { return e == HS_NO_ROOM ? "not enough memory" : e == 2 ? "it is damaged" : e == 3 ? "this engine cannot write out postponed updates; save right after a prompt batch" : e == 4 ? "a layer holds another number of tokens" : e == 5 ? "another session stopped" : strerror(errno ? errno : EIO); }

static uint64_t hs_model, hs_table, hs_engine; static uint32_t hs_kind[HS_LAYERS + 1]; static int hs_n_layer;
static int hs_open(void) { hs = mmap(NULL, sizeof *hs, PROT_READ | PROT_WRITE, MAP_SHARED | MAP_ANONYMOUS, -1, 0); if (hs == MAP_FAILED) { hs = NULL; return 1; } return 0; } /* before the other sessions are started */
static int hs_keys(const struct sc3_gset *model, int table, const char *lib, int compact) { /* before anything touches the DSP */
    uint64_t e = 0, k; char p[40]; int n = 0; hs_model = 0;
    for (int i = 0; i < model->n; i++) { if (model->n > 1 && model->part[i].table_only) continue; /* the table has its own key */
        snprintf(p, sizeof p, "/proc/self/fd/%d", model->part[i].fd); if (hs_file_key(p, 0, &k)) return 1; hs_model = n++ ? hs_sum(&k, sizeof k, hs_model) : k; }
    snprintf(p, sizeof p, "/proc/self/fd/%d", table); if (hs_file_key(p, 0, &hs_table) || hs_file_key(lib, 1, &e)) return 1;
    hs_engine = hs_sum(&compact, sizeof compact, e); return 0;
}
/* looks at the file and the prompt only. The number of tokens it brings, or 0 with the reason said */
static uint32_t hs_check(const char *path, const uint32_t *ids, uint32_t n_ids) {
    static struct hs_head h; struct stat s; const int fd = open(path, O_RDONLY | O_CLOEXEC); if (fd < 0 || fstat(fd, &s)) { refuse("--load-state: cannot open %s", path); if (fd >= 0) close(fd); return 0; }
    const char *why = NULL; uint32_t *t = NULL;
    if (pread(fd, &h, sizeof h, 0) != (ssize_t)sizeof h || memcmp(h.magic, HS_MAGIC, 8)) why = "it is not a saved state";
    else if (h.sum != hs_sum(&h, offsetof(struct hs_head, sum), 0) || h.size != (uint64_t)s.st_size) why = "it is damaged or incomplete";
    else if (h.layout != HS_LAYOUT) why = "it was written by another version";
    else if (h.kinds != g_kinds) why = "its keys and values are stored in another format (--cache-type-k, --cache-type-v)";
    else if (h.model != hs_model || h.layers != (uint32_t)hs_n_layer) why = "it belongs to another model";
    else if (h.table != hs_table) why = "it belongs to another engram table";
    else if (h.engine != hs_engine && !getenv("QUASAR_STATE_ANY_ENGINE")) why = "it was written by another engine build"; /* the variable: tests of engines that read prompts alike */
    else if (!h.tokens || h.tokens >= n_ids) why = "the prompt must be longer than the saved text";
    for (int i = 0; !why && i <= HS_LAYERS; i++) if (h.part[i].kind != hs_kind[i] || h.part[i].bytes != hs_bytes(hs_kind[i], h.tokens) || (h.part[i].bytes && (h.part[i].at % HS_PAGE || h.part[i].at + h.part[i].bytes > h.size))) why = "it is damaged";
    if (!why) { t = malloc((size_t)h.tokens * 4u); if (!t || pread(fd, t, (size_t)h.tokens * 4u, HS_PAGE) != (ssize_t)((size_t)h.tokens * 4u) || h.ids_sum != hs_sum(t, (size_t)h.tokens * 4u, 0)) why = "it is damaged"; else if (memcmp(t, ids, (size_t)h.tokens * 4u)) why = "the prompt does not begin with the saved text"; }
    free(t); close(fd); if (why) { refuse("--load-state: %s: %s", path, why); return 0; }
    hs->h = h; snprintf(hs->path, sizeof hs->path, "%s", path); return h.tokens;
}
static int hs_load(void) { const double t0 = us(); const int e = hs_all(0); if (e) return refuse("--load-state: %s: %s", hs->path, hs_why(e)); fprintf(stderr, "[state loaded: %u tokens, %.2f GB in %.2f s]\n", hs->h.tokens, (double)hs->h.size / 1e9, (us() - t0) / 1e6); return 0; }
static void hs_layout(struct hs_head *h, uint32_t tokens) { /* where the parts lie in the file */
    h->tokens = tokens; uint64_t at = HS_PAGE + HS_UP((uint64_t)tokens * 4u); for (int i = 0; i <= HS_LAYERS; i++) { struct hs_part *p = h->part + i; p->kind = hs_kind[i]; p->bytes = hs_bytes(p->kind, tokens); if (p->bytes) { p->at = at; at += HS_UP(p->bytes); } }
    h->size = at;
}
/* written beside its place and renamed at the end, so that a file of that name is always whole. single: tokens came one by one since the last batch */
static int hs_save(const char *path, const uint32_t *ids, uint32_t tokens, int single) {
    const double t0 = us(); struct hs_head *h = &hs->h; memset(h, 0, sizeof *h); memcpy(h->magic, HS_MAGIC, 8); h->layout = HS_LAYOUT; h->kinds = g_kinds; h->tokens = tokens; h->layers = (uint32_t)hs_n_layer; h->model = hs_model; h->table = hs_table; h->engine = hs_engine; h->ids_sum = hs_sum(ids, (size_t)tokens * 4u, 0);
    hs_layout(h, tokens); hs->single = (uint32_t)single; errno = 0;
    if (!access(path, F_OK)) return refuse("--save-state: %s exists", path);
    if (snprintf(hs->path, sizeof hs->path, "%s.part", path) >= (int)sizeof hs->path) return refuse("--save-state: path too long");
    const int fd = open(hs->path, O_RDWR | O_CREAT | O_EXCL | O_CLOEXEC, 0600); if (fd < 0) return refuse("--save-state: cannot create %s: %s", hs->path, strerror(errno));
    struct statvfs v; const char *why = NULL; int e = 0;
    if (fstatvfs(fd, &v) || (uint64_t)v.f_bavail * v.f_frsize < h->size + (1ull << 30)) why = "less than 1 GB would stay free on the disk";
    else if (ftruncate(fd, (off_t)h->size) || (e = hs_all(1)) != 0) why = hs_why(e);
    else { h->sum = hs_sum(h, offsetof(struct hs_head, sum), 0); if (pwrite(fd, ids, (size_t)tokens * 4u, HS_PAGE) != (ssize_t)((size_t)tokens * 4u) || pwrite(fd, h, sizeof *h, 0) != (ssize_t)sizeof *h || fsync(fd)) why = strerror(errno); }
    close(fd); if (!why && rename(hs->path, path)) why = strerror(errno);
    if (why) { char w[200]; snprintf(w, sizeof w, "%s", why); unlink(hs->path); return refuse("--save-state: %s: %s", path, w); }
    fprintf(stderr, "[state saved: %u tokens, %.2f GB in %.2f s]\n", tokens, (double)h->size / 1e9, (us() - t0) / 1e6); return 0;
}
