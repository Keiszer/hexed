/* The DSP, the RPC library and the engine's kernels, faked. FAKE_BUG: start | wrong | order. FAKE_CASE: the case file, to know what must arrive and what to answer. */
#include "fake.h"
#include "sc3_quasar_kern.h"
#include "rpcmem.h"
#include "remote.h"
#include "kb_iface.h"
#include <unistd.h>
#include <stdatomic.h>
#include "HAP_power.h"
uint8_t *fk_base; uint64_t fk_size; uint8_t fk_vtcm[8388608] __attribute__((aligned(128))); int fk_held; static int mapped, open_; static _Atomic uint32_t starts, ends, stages;
static uint64_t hd[16]; static uint8_t *cs; static const double *ref; static const uint8_t *blob;
static int bug(const char *s) { const char *b = getenv("FAKE_BUG"); return b && !strcmp(b, s); }
static void die(const char *s) { printf("FAKE %s\n", s); fflush(stdout); _exit(9); }
int HAP_power_set(void *c, HAP_power_request_t *r) { (void)c; (void)r; return 0; }
void rpcmem_init(void) {} void rpcmem_deinit(void) { if (fk_held || mapped || open_) die("something was left open"); }
void *rpcmem_alloc2(int h, uint32_t f, size_t n) { (void)h; (void)f; fk_size = n; return fk_base = aligned_alloc(4096, n); } void rpcmem_free(void *p) { free(p); } int rpcmem_to_fd(void *p) { return p == fk_base ? 42 : -1; }
int remote_session_control(uint32_t r, void *d, uint32_t n) { (void)r; (void)d; (void)n; return 0; }
int fastrpc_mmap(int d, int fd, void *a, int o, size_t n, enum fastrpc_map_flags f) { (void)d; (void)o; if (f != FASTRPC_MAP_FD_DELAYED) return -1; if (fd != 42 || a != fk_base || n != fk_size || !open_) die("bad mapping"); mapped = 1; return 0; }
int fastrpc_munmap(int d, int fd, void *a, size_t n) { (void)d; (void)fd; (void)a; (void)n; mapped = 0; return 0; }
void *HAP_mmap2(void *a, size_t n, int p, int f, int fd, long o) { (void)a; (void)p; (void)f; (void)o; return mapped && fd == 42 && n == fk_size ? fk_base : (void *)-1; } int HAP_munmap2(void *a, size_t n) { (void)a; (void)n; return 0; }
AEEResult impl_open(const char *u, remote_handle64 *h); AEEResult impl_close(remote_handle64 h);
AEEResult kb_iface_open(const char *u, remote_handle64 *h) { /* the loader drops file:/// and needs a full path and the library's own entry point */
    char p[4096]; if (strncmp(u, "file:///", 8)) return 0x80000406; snprintf(p, sizeof p, "%s", u + 8); char *q = strchr(p, '?'); if (!q || strcmp(q, "?kb_iface_skel_handle_invoke&_modver=1.0&_dom=cdsp")) return 0x80000406; *q = 0; if (p[0] != '/' || access(p, R_OK)) return 0x80000406;
    FILE *f = fopen(getenv("FAKE_CASE"), "rb"); fseek(f, 0, SEEK_END); const long n = ftell(f); rewind(f); cs = aligned_alloc(4096, (n + 4095) & ~4095l); if (fread(cs, 1, n, f) != (size_t)n) die("short case"); fclose(f); memcpy(hd, cs, 128); ref = (const double *)(cs + 128 + hd[2] * 4); blob = cs + ((128 + hd[2] * 4 + hd[1] * 16 + 127) & ~127ull); open_ = 1; return impl_open(u, h); }
AEEResult kb_iface_close(remote_handle64 h) { open_ = 0; return impl_close(h); }
uint32_t sc3_qk_tile_bytes(uint32_t m) { return m == 740 ? 456u : m == 752 ? 720u : m == 753 ? 1088u : m == 756 ? 840u : m == 748 || m == 649 ? 536u : m == 750 || m == 761 ? 408u : m == 751 || m == 762 ? 472u : m == 741 ? 336u : m == 742 || m == 747 ? 280u : m == 743 ? 312u : m == 744 || m == 745 ? 424u : m == 746 ? 408u : m == 757 || m == 758 ? 376u : m == 765 ? 280u : m == 766 ? 296u : m == 767 ? 328u : m == 769 ? 360u : m == 768 ? 264u : 0u; }
struct sc3_qk_map sc3_qk_map_of(uint32_t m, uint32_t K) { (void)m; (void)K; struct sc3_qk_map r = { 0, 0, 0x700000u }; return r; }
#ifdef SC3_TWO_TOK /* results: the case's exact ones for its own input, half of them plus 0.25 for kbench2's second input */
static int which(const float *x) { const float *a = (const float *)(cs + 128); if (!memcmp(x, a, hd[2] * 4)) return 0; for (uint64_t i = 0; i < hd[2]; i++) if (x[i] != a[(i * 7u + 5u) % hd[2]] * (0.3f + 0.01f * (float)(i % 50)) - 0.02f) die("wrong inputs"); return 1; }
static void job_ok(const struct sc3_qk_job *j, uint32_t t) { if (j->vtcm != fk_vtcm || j->mode != hd[0] || j->R != hd[1] || j->K != hd[2] || t > 7 || j->top || j->mul || j->add || (t == 0 && !j->reuse && memcmp((const void *)(uintptr_t)j->w, blob, hd[3]))) die("wrong job or weights"); }
static int xk[2]; static void give(const struct sc3_qk_job *j, float *o, int k, uint32_t t, int off) { const uint32_t S = (j->R + 31u) / 32u; for (uint32_t i = S * t / 8u * 32u; i < S * (t + 1u) / 8u * 32u; i++) { o[i] = i < j->R ? (k ? (float)ref[i] * 0.5f + 0.25f : (float)ref[i]) : -1; if (off && i == S * 5u / 8u * 32u) ((uint32_t *)o)[i] ^= 1; } }
int sc3_qk_start(const struct sc3_qk_job *j, dma_ring *r, uint32_t t) { (void)r; job_ok(j, t); if (!j->reuse && t == 0) xk[0] = which(j->x); return bug("start") && t == 3 ? -41 : 0; }
int sc3_qk_finish(const struct sc3_qk_job *j, dma_ring *r, uint32_t t) { (void)r; give(j, j->out, xk[0], t, 0); usleep(800); return 0; }
int sc3_qk_two_ok(uint32_t m) { return m == 740 || m == 752 || m == 753 || m == 756 || m == 761 || m == 762 || (m >= 765 && m <= 769); }
struct sc3_qk_map sc3_qk_map2_of(uint32_t m, uint32_t K) { return sc3_qk_map_of(m, K); }
int sc3_qk_start2(const struct sc3_qk_job2 *q, dma_ring *r, uint32_t t) { (void)r; job_ok(&q->j, t); if (!q->j.reuse && t == 0) { xk[0] = which(q->j.x); xk[1] = which(q->x2); if (xk[0] || !xk[1]) die("inputs swapped"); } return bug("start2") && t == 3 ? -41 : 0; }
int sc3_qk_finish2(const struct sc3_qk_job2 *q, dma_ring *r, uint32_t t) { (void)r; give(&q->j, q->j.out, 0, t, 0); give(&q->j, q->out2, 1, t, bug("two") && t == 5); usleep(1000); return 0; }
#else
int sc3_qk_start(const struct sc3_qk_job *j, dma_ring *r, uint32_t t) { (void)r; const uint32_t s = atomic_fetch_add(&starts, 1); if (!j->reuse) { atomic_fetch_add(&stages, 1); if (memcmp(j->x, cs + 128, j->K * 4u)) die("wrong inputs"); }
    if (j->vtcm != fk_vtcm || j->mode != hd[0] || j->R != hd[1] || j->K != hd[2] || t > 7 || j->top || j->mul || j->add || (t == 0 && s < 8 && memcmp((const void *)(uintptr_t)j->w, blob, hd[3]))) die("wrong job or weights"); return bug("start") && t == 3 && s > 20 ? -41 : 0; }
int sc3_qk_finish(const struct sc3_qk_job *j, dma_ring *r, uint32_t t) { (void)r; if (!j->reuse && atomic_load(&stages) % 8u) die("a share multiplied before every share had staged its input"); atomic_fetch_add(&ends, 1);
    const uint32_t S = (j->R + 31u) / 32u; for (uint32_t i = S * t / 8u * 32u; i < S * (t + 1u) / 8u * 32u; i++) j->out[i] = i < j->R ? (float)ref[i] : -1; if (bug("wrong") && t == 5) j->out[S * 5u / 8u * 32u] += (float)(1e-5 * ref[j->R + S * 5u / 8u * 32u]); usleep(j->mode < 748 ? 3000 : j->mode > 756 && j->mode < 759 ? 4500 : j->mode == 748 ? 4090 : j->mode == 750 ? 4650 : j->mode == 761 ? 3500 : j->mode == 649 ? 4080 : j->mode == 751 ? 5630 : 3900); /* made-up times */ return 0; }

#endif
