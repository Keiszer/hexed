/* steps_repack.h: writes a repacked model file (../gguf_repacked.h). Part of steps_gen.c: which kernel, padding and halves an expert has comes from the plan the loader makes for the model anyway,
 * so the file holds the very bytes the loader would make of it. Everything but the experts is copied as it is. Nothing touches the NPU.
 *
 * steps_gen ENGINE.so MODEL.gguf --repack OUT.gguf        hexed-engine --model MODEL.gguf --repack OUT.gguf (hexed brew MODEL.gguf --repack)
 *
 * Written as OUT.gguf.part, which gets its name when it is whole and has been read again. Pages are dropped from memory as soon as they are on the disk. */
#include "../gguf_repacked.h"
#include <sys/statvfs.h>
#include <sys/syscall.h>
#ifndef RENAME_NOREPLACE
#define RENAME_NOREPLACE 1
#endif
#define RP_FREE 5000000000ull /* bytes of the disk that stay free */
struct rp_tensor { const sc3_tensor_t *t; struct sc3_ql_src src; uint32_t n /* slices, 0: copied */; uint64_t step /* from slice to slice */, at /* in the data */, bytes; };
static struct { char part[PATH_MAX + 8]; int fd, there; uint64_t data; } rpk = { .fd = -1 };
static volatile sig_atomic_t rp_stop; static void rp_signal(int s) { (void)s; rp_stop = 1; }
#define RP_NO(...) do { if (rpk.there) unlink(rpk.part); DIE(__VA_ARGS__); } while (0)
static void rp_stopped(void) { if (rpk.there) unlink(rpk.part); fputs("hexed: stopped; nothing was kept\n", stderr); exit(130); } /* as hexed brew ends */
/* bytes of a setting from its type on; 0: damaged */
static uint64_t rp_value(const uint8_t *p, const uint8_t *end) {
    static const uint8_t z[13] = { 1, 1, 2, 2, 4, 4, 4, 1, 0, 0, 8, 8, 8 }; const uint64_t room = (uint64_t)(end - p); uint32_t t, e; uint64_t n, l, at = 16;
    if (room < 4u) return 0; memcpy(&t, p, 4); if (t > 12u) return 0; if (t != 8u && t != 9u) return room < 4u + z[t] ? 0 : 4u + z[t];
    if (t == 8u) { if (room < 12u) return 0; memcpy(&n, p + 4, 8); return n > room - 12u ? 0 : 12u + n; }
    if (room < 16u) return 0; memcpy(&e, p + 4, 4); memcpy(&n, p + 8, 8);
    if (e != 8u) return e > 12u || !z[e] || n > (room - 16u) / z[e] ? 0 : 16u + n * z[e];
    for (; n; n--) { if (room - at < 8u) return 0; memcpy(&l, p + at, 8); at += 8u; if (l > room - at) return 0; at += l; }
    return at;
}
static int rp_write(const uint8_t *p, uint64_t n, uint64_t at) { for (uint64_t d = 0; d < n;) { const uint64_t k = n - d < 4194304u ? n - d : 4194304u; const ssize_t r = rp_stop ? -1 : pwrite(rpk.fd, p + d, k, (off_t)(at + d)); if (r < 0 && errno == EINTR && !rp_stop) continue; if (r <= 0) return -1; d += (uint64_t)r; } return 0; }
struct rp_run { const struct rp_tensor *x; _Atomic uint32_t next; _Atomic int bad; }; /* bad: 1 a scale, 2 the disk or memory */
static void *rp_slices(void *u) {
    struct rp_run *r = u; const struct rp_tensor *x = r->x; uint8_t *b = calloc(1, x->step); if (!b) { atomic_store(&r->bad, 2); return NULL; } /* behind the slice it stays zero */
    for (uint32_t i; !atomic_load(&r->bad) && (i = atomic_fetch_add(&r->next, 1)) < x->n;) if (sc3_ql_slice(&x->src, gs.map + x->t->file_offset + i * x->src.raw, b)) atomic_store(&r->bad, 1); else if (rp_write(b, x->step, rpk.data + x->at + i * x->step)) atomic_store(&r->bad, 2);
    free(b); return NULL;
}
static void rp_put(FILE *f, const void *p, size_t n) { (void)fwrite(p, 1, n, f); }
static void rp_u32(FILE *f, uint32_t v) { rp_put(f, &v, 4); }
static void rp_u64(FILE *f, uint64_t v) { rp_put(f, &v, 8); }
static void rp_str(FILE *f, const char *s) { const uint64_t n = strlen(s); rp_u64(f, n); rp_put(f, s, n); }
static void rp_number(FILE *f, const char *key, uint32_t v) { rp_str(f, key); rp_u32(f, 4u); rp_u32(f, v); }
/* the head: settings of the original without those about parts and alignment, ours, the list of tensors */
static char *rp_head(const struct rp_tensor *x, uint32_t packed, size_t *len) {
    const uint64_t page = GGUF_REPACKED_PAGE; const uint8_t *const from = gs.map + gs.part[0].base, *const end = from + gs.g.header_end, *p = from + 24; char *b = NULL; FILE *f = open_memstream(&b, len); if (!f) RP_NO("out of memory"); uint64_t kept = 4u;
    rp_put(f, "GGUF", 4); rp_u32(f, 3u); rp_u64(f, gs.g.n_tensors); rp_u64(f, 0); /* how many settings: below */
    for (uint64_t i = 0; i < gs.g.n_kv; i++) { uint64_t n, v; if (end - p < 8) RP_NO("the settings of the model file are damaged"); memcpy(&n, p, 8); if (n > (uint64_t)(end - p) - 8u || !(v = rp_value(p + 8 + n, end))) RP_NO("the settings of the model file are damaged");
        const char *k = (const char *)p + 8; const int own = (n > 6u && !strncmp(k, "split.", 6)) || (n == 17u && !strncmp(k, "general.alignment", 17)); if (!own) { rp_put(f, p, 8u + n + v); kept++; } p += 8u + n + v; }
    rp_number(f, "general.alignment", GGUF_REPACKED_PAGE); rp_number(f, GGUF_REPACKED_KEY "version", GGUF_REPACKED_VERSION); rp_number(f, GGUF_REPACKED_KEY "chip", (uint32_t)g_dsp);
    rp_str(f, GGUF_REPACKED_KEY "strides"); rp_u32(f, 9u); rp_u32(f, 10u); rp_u64(f, packed); for (uint64_t i = 0; i < gs.g.n_tensors; i++) if (x[i].n) rp_u64(f, x[i].bytes / x[i].t->dims[2]);
    for (uint64_t i = 0; i < gs.g.n_tensors; i++) { const sc3_tensor_t *t = x[i].t; rp_str(f, t->name); rp_u32(f, t->ndims); for (uint32_t d = 0; d < t->ndims; d++) rp_u64(f, t->dims[d]); rp_u32(f, x[i].n ? GGUF_REPACKED | (uint32_t)x[i].src.mode << 6 | t->type_id : t->type_id); rp_u64(f, x[i].at); }
    const long at = ftell(f); for (uint64_t k = at < 0 ? 0 : (uint64_t)at; k % page; k++) fputc(0, f); if (fclose(f) || !b) RP_NO("out of memory"); memcpy(b + 16, &kept, 8); return b;
}
static void repack(const char *out) {
    const double t0 = us(); const uint64_t page = GGUF_REPACKED_PAGE; struct stat st; struct statvfs v; char e[600], dir[PATH_MAX]; const size_t l = strlen(out);
    if (gs.g.repacked_version) DIE("this file is repacked already"); if (l < 6u || l >= PATH_MAX || strcasecmp(out + l - 5, ".gguf")) DIE("--repack: the new file's name has to end with .gguf"); if (!lstat(out, &st)) DIE("%s is there already; it was not changed", out);
    struct rp_tensor *x = calloc(gs.g.n_tensors + 1u, sizeof *x); if (!x) DIE("out of memory"); uint32_t packed = 0; uint64_t total = 0, was = 0, now = 0;
    for (uint64_t i = 0; i < gs.g.n_tensors; i++) { const sc3_tensor_t *t = x[i].t = gs.g.tensors + i; x[i].bytes = t->nbytes; x[i].at = total;
        if (is_exps(t->name) && t->ndims == 3u && t->dims[2] > 1u && t->type_id < 64u && !sc3_ql_src(t->name, &x[i].src, e, sizeof e)) { const struct sc3_ql_src *s = &x[i].src; if (s->mode < 500 || s->mode == 510 || s->mode > 1023 || s->n % t->dims[2]) DIE("%s: it cannot be repacked", t->name);
            x[i].n = s->n; x[i].step = (s->bytes + page - 1u) & ~(page - 1u); x[i].bytes = s->n * x[i].step; packed++; was += t->nbytes; now += x[i].bytes; }
        total = (total + x[i].bytes + page - 1u) & ~(page - 1u); }
    if (!packed) DIE("this model has no experts, so there is nothing to repack"); if (packed > GGUF_REPACKED_MOST) DIE("too many matrices of experts to repack");
    const char *b = strrchr(out, '/'); snprintf(dir, sizeof dir, "%.*s", b ? (int)(b - out) + 1 : 1, b ? out : "."); if (statvfs(dir, &v)) DIE("%s: %s", dir, strerror(errno));
    const uint64_t room = (uint64_t)v.f_bavail * v.f_frsize; if (room < total + RP_FREE + 100000000u) DIE("not enough room on the disk: %.1f GB needed, 5 GB of it to stay free; %.1f GB are free", (double)(total + RP_FREE) / 1e9, (double)room / 1e9);
    snprintf(rpk.part, sizeof rpk.part, "%s.part", out); if (!lstat(rpk.part, &st)) { if (!S_ISREG(st.st_mode)) DIE("%s is in the way", rpk.part); unlink(rpk.part); } /* left by an earlier run */
    signal(SIGINT, rp_signal); signal(SIGTERM, rp_signal); rpk.fd = open(rpk.part, O_RDWR | O_CREAT | O_EXCL | O_CLOEXEC | O_NOFOLLOW, 0644); if (rpk.fd < 0) DIE("%s: %s", rpk.part, strerror(errno)); rpk.there = 1;
    size_t hn = 0; char *head = rp_head(x, packed, &hn); rpk.data = hn; if (rp_write((const uint8_t *)head, hn, 0) || ftruncate(rpk.fd, (off_t)(hn + total))) { if (rp_stop) rp_stopped(); RP_NO("%s: %s", rpk.part, strerror(errno)); } free(head);
    cpu_set_t set; int nt = sched_getaffinity(0, sizeof set, &set) ? 4 : CPU_COUNT(&set); if (nt > 8) nt = 8; const int tty = isatty(2); double said = t0;
    printf("%u matrices of experts, %.2f GB -> %.2f GB, for NPU v%d; the new file takes %.2f GB\n", packed, (double)was / 1e9, (double)now / 1e9, g_dsp, (double)(hn + total) / 1e9);
    for (uint64_t i = 0; i < gs.g.n_tensors; i++) { const sc3_tensor_t *t = x[i].t; const uint64_t lo = t->file_offset & ~(page - 1u), n = t->file_offset + t->nbytes - lo; madvise(gs.map + lo, n, MADV_WILLNEED); int bad = 0;
        if (!x[i].n) bad = rp_write(gs.map + t->file_offset, t->nbytes, rpk.data + x[i].at) ? 2 : 0;
        else { struct rp_run r = { .x = x + i }; pthread_t th[8]; int k = 0; while (k < nt - 1 && !pthread_create(th + k, NULL, rp_slices, &r)) k++; rp_slices(&r); while (k) pthread_join(th[--k], NULL); bad = atomic_load(&r.bad); }
        if (rp_stop) rp_stopped(); if (bad == 1) RP_NO("%s: a weight scale the kernel cannot hold (Inf, NaN or out of range)", t->name); if (bad || fdatasync(rpk.fd)) RP_NO("%s: %s", rpk.part, strerror(errno));
        posix_fadvise(rpk.fd, (off_t)(rpk.data + x[i].at), (off_t)x[i].bytes, POSIX_FADV_DONTNEED); madvise(gs.map + lo, n, MADV_DONTNEED); uint64_t at; const int fd = sc3_gset_where(&gs, lo, &at); posix_fadvise(fd, (off_t)at, (off_t)n, POSIX_FADV_DONTNEED);
        if (us() - said > (tty ? 2e5 : 2e7)) { said = us(); fprintf(stderr, tty ? "\r%llu of %llu tensors, %.0f s \x1b[K" : "%llu of %llu tensors, %.0f s\n", (unsigned long long)i + 1u, (unsigned long long)gs.g.n_tensors, (said - t0) / 1e6); } }
    if (tty) fputs("\r\x1b[K", stderr); if (fsync(rpk.fd)) RP_NO("%s: %s", rpk.part, strerror(errno));
    static struct model_info mo; static struct sc3_gset o; if (mi_read(rpk.part, &mo, e, sizeof e) || sc3_gset_open(&o, rpk.part, 0, e, sizeof e)) RP_NO("the result cannot be read: %s", e); int same = o.g.n_tensors == gs.g.n_tensors; for (uint64_t i = 0; same && i < o.g.n_tensors; i++) { const sc3_tensor_t *a = o.g.tensors + i, *c = x[i].t; same = !strcmp(a->name, c->name) && a->type_id == c->type_id && a->nbytes == x[i].bytes && a->file_offset == rpk.data + x[i].at && a->repacked == (x[i].n ? (uint32_t)x[i].src.mode : 0u); } sc3_gset_close(&o); if (!same) RP_NO("the result does not hold what it should");
    if (syscall(SYS_renameat2, AT_FDCWD, rpk.part, AT_FDCWD, out, RENAME_NOREPLACE)) DIE("%s: %s; the result is in %s", out, strerror(errno), rpk.part); close(rpk.fd); free(x);
    printf("wrote %s in %.0f s\n", out, (us() - t0) / 1e6);
}
