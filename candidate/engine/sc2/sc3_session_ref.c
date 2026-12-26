/* sc3_session_ref.c - SC3 S1 host-only verifier (no transport or
 * runtime-memory symbols; plain host gcc tool, S0 ref precedent).
 *
 * Verifies the positive/recovery probe dumps against the frozen S0
 * A1 witness files: staged bytes and output bit-equal, secondary
 * grouped-ref tolerance form, and the full S-region poison/guard
 * census read from the S dump taken after the
 * SESSION_GEMV response. Prints SC3SESSREF lines; exit 0 iff every
 * check passes, 1 on a check failure, 2 on IO/usage errors.
 */
#define _DEFAULT_SOURCE 1
#define _POSIX_C_SOURCE 200809L
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <stdint.h>
#include <inttypes.h>
#include <math.h>
#include <errno.h>
#include <unistd.h>
#include <fcntl.h>
#include "sc3_session_layout.h"

static int g_pass = 0, g_fail = 0;
static void emit(const char *name, int pass, const char *detail) {
    printf("SC3SESSREF check=%s pass=%d %s\n", name, pass, detail);
    fflush(stdout);
    if (pass) g_pass++; else g_fail++;
}

static uint8_t *read_all(const char *path, uint64_t want_len, const char *what) {
    int fd = open(path, O_RDONLY);
    if (fd < 0) { printf("SC3SESSREF_IO_FAIL what=%s path=%s errno=%d\n", what, path, errno); return NULL; }
    uint8_t *buf = malloc((size_t)want_len);
    if (!buf) { close(fd); printf("SC3SESSREF_IO_FAIL what=%s path=%s errno=%d\n", what, path, ENOMEM); return NULL; }
    uint64_t got = 0;
    while (got < want_len) {
        ssize_t r = pread(fd, buf + got, (size_t)(want_len - got), (off_t)got);
        if (r < 0) { if (errno == EINTR) continue; break; }
        if (r == 0) break;
        got += (uint64_t)r;
    }
    close(fd);
    if (got != want_len) {
        printf("SC3SESSREF_IO_FAIL what=%s path=%s got=%" PRIu64 " want=%" PRIu64 "\n",
               what, path, got, want_len);
        free(buf);
        return NULL;
    }
    return buf;
}

static uint64_t count_not_byte(const uint8_t *p, uint64_t len, uint8_t want, uint64_t *first_bad) {
    uint64_t bad = 0;
    for (uint64_t i = 0; i < len; i++) {
        if (p[i] != want) { if (bad == 0) *first_bad = i; bad++; }
    }
    return bad;
}
static uint64_t count_not_zero(const uint8_t *p, uint64_t len, uint64_t *first_bad) {
    return count_not_byte(p, len, 0, first_bad);
}

/* ---- shared double-math helpers for S2 / J3-conformance modes ---- */
static int g_j3_pass = 0, g_j3_fail = 0;
static float ref_f32_of_bits(uint32_t u) { float f; memcpy(&f, &u, 4); return f; }
static int read_at_exact(int fd, uint64_t off, void *dst, uint64_t len) {
    uint64_t got = 0;
    while (got < len) {
        ssize_t r = pread(fd, (uint8_t *)dst + got, (size_t)(len - got), (off_t)(off + got));
        if (r < 0) { if (errno == EINTR) continue; return -1; }
        if (r == 0) return -1;
        got += (uint64_t)r;
    }
    return 0;
}
static void ref_norm_d(const float *x, const float *gamma, double eps, uint32_t n, double *out) {
    double ss = 0;
    for (uint32_t i = 0; i < n; i++) { double v = (double)x[i]; ss += v * v; }
    double inv = 1.0 / sqrt(ss / (double)n + eps);
    for (uint32_t i = 0; i < n; i++) out[i] = ((double)x[i] * inv) * (double)gamma[i];
}
static void ref_norm128_plane_d(const float *xplane, const float *gamma128, double eps,
                                uint32_t nheads, double *out) {
    for (uint32_t h = 0; h < nheads; h++)
        ref_norm_d(xplane + h * 128u, gamma128, eps, 128, out + h * 128u);
}
static void ref_rope_d(const double *in, int pos, double theta, uint32_t nheads, double *out) {
    memcpy(out, in, (size_t)nheads * 128u * sizeof(double));
    for (uint32_t h = 0; h < nheads; h++) {
        double tmp[128];
        memcpy(tmp, in + h * 128u, sizeof tmp);
        for (int i = 0; i < 64; i++) {
            double freq = pow(theta, (-2.0 * (double)i) / 128.0);
            double ang = (double)pos * freq;
            double c = cos(ang), s = sin(ang);
            double a = tmp[i], b = tmp[i + 64];
            out[h * 128u + (uint32_t)i] = a * c - b * s;
            out[h * 128u + 64u + (uint32_t)i] = a * s + b * c;
        }
    }
}
typedef struct {
    double maxabs, tol, margin, cosv, na, nb, maxref;
    int pass, zero_norm;
} ref_numres;
static void ref_compute_num(const float *actual, const double *expected, size_t n,
                            double tol_frac, double cos_min, ref_numres *r) {
    double dot = 0, na2 = 0, nb2 = 0, maxabs = 0, maxref = 0;
    for (size_t i = 0; i < n; i++) {
        double a = (double)actual[i], b = expected[i];
        double d = fabs(a - b);
        if (!isfinite(d)) maxabs = d;
        else if (d > maxabs) maxabs = d;
        double rf = fabs(b);
        if (rf > maxref) maxref = rf;
        dot += a * b; na2 += a * a; nb2 += b * b;
    }
    r->na = sqrt(na2); r->nb = sqrt(nb2);
    r->zero_norm = (r->na == 0.0 || r->nb == 0.0);
    r->cosv = r->zero_norm ? 0.0 : dot / (r->na * r->nb);
    r->maxabs = maxabs; r->maxref = maxref;
    r->tol = tol_frac * maxref;
    r->margin = (maxabs == 0.0) ? INFINITY : r->tol / maxabs;
    r->pass = (!r->zero_norm && maxabs <= r->tol && r->cosv >= cos_min) ? 1 : 0;
}
static void ref_emit_num(const char *name, const ref_numres *r, int pass, const char *extra) {
    char det[1024];
    if (extra && extra[0])
        snprintf(det, sizeof det, "maxabs=%.17g tol=%.17g margin=%.6g cos=%.17g na=%.17g nb=%.17g maxref=%.17g zero_norm=%d %s%s",
                 r->maxabs, r->tol, r->margin, r->cosv, r->na, r->nb, r->maxref, r->zero_norm,
                 extra, (r->margin < 1.5) ? " MARGINAL" : "");
    else
        snprintf(det, sizeof det, "maxabs=%.17g tol=%.17g margin=%.6g cos=%.17g na=%.17g nb=%.17g maxref=%.17g zero_norm=%d%s",
                 r->maxabs, r->tol, r->margin, r->cosv, r->na, r->nb, r->maxref, r->zero_norm,
                 (r->margin < 1.5) ? " MARGINAL" : "");
    emit(name, pass, det);
}
typedef struct {
    double maxabs, tol, margin, maxref, sep, cosv, na, nb;
    int zero_norm, finite;
} ref_deltares;
static void ref_delta_core(const float *actual, const double *expected, size_t n,
                           double tol_frac, ref_deltares *r) {
    double dot = 0.0, na2 = 0.0, nb2 = 0.0, maxabs = 0.0, maxref = 0.0;
    int finite = 1;
    for (size_t i = 0; i < n; i++) {
        double a = (double)actual[i], b = expected[i];
        if (!isfinite(a) || !isfinite(b)) finite = 0;
        double d = fabs(a - b);
        if (!isfinite(d)) finite = 0;
        else if (d > maxabs) maxabs = d;
        double rf = fabs(b);
        if (rf > maxref) maxref = rf;
        dot += a * b; na2 += a * a; nb2 += b * b;
    }
    r->na = sqrt(na2); r->nb = sqrt(nb2);
    r->zero_norm = (r->na == 0.0 || r->nb == 0.0 || maxref == 0.0) ? 1 : 0;
    r->cosv = (r->na == 0.0 || r->nb == 0.0) ? 0.0 : dot / (r->na * r->nb);
    r->maxabs = maxabs; r->maxref = maxref;
    r->tol = tol_frac * maxref;
    r->margin = (maxabs == 0.0) ? INFINITY : r->tol / maxabs;
    r->sep = (r->tol > 0.0) ? (maxabs / r->tol) : ((maxabs > 0.0) ? INFINITY : 0.0);
    r->finite = finite;
}
static int ref_delta_pass(const ref_deltares *r) {
    return (r->finite && !r->zero_norm && r->maxref > 0.0 &&
            r->maxabs > r->tol && r->sep >= 10.0) ? 1 : 0;
}
static void ref_emit_delta_res(const char *name, const ref_deltares *r, const char *extra) {
    int pass = ref_delta_pass(r);
    printf("SC3SESSREF check=%s pass=%d maxabs=%.17g tol=%.17g margin=%.6g maxref=%.17g sep=%.6g cos=%.17g na=%.17g nb=%.17g zero_norm=%d finite=%d %s\n",
           name, pass, r->maxabs, r->tol, r->margin, r->maxref, r->sep,
           r->cosv, r->na, r->nb, r->zero_norm, r->finite, extra ? extra : "");
    fflush(stdout);
    if (pass) g_pass++; else g_fail++;
}
static void ref_emit_delta(const char *name, const float *actual, const double *expected, size_t n,
                           double tol_frac, const char *extra) {
    ref_deltares r;
    ref_delta_core(actual, expected, n, tol_frac, &r);
    ref_emit_delta_res(name, &r, extra);
}
/* Analytic designated pair i*=6 = argmax_i |10000^(-i/64) -
 * 1000000^(-i/64)| for NEOX freq(theta,i)=theta^(-2i/128) at pos=1
 * (delta 0.147855 rad, chord coefficient 2*sin(delta/2)=0.147720,
 * ideal pair-local floor 104.45x > 10). Derived from the two theta
 * values only; pooled over all heads at lane 6 and lane 70
 * (head-major h*128+lane), per adjust-theta section 3.1. */
static void ref_emit_delta_sens(const char *name, const float *actual, const double *expected,
                                uint32_t nheads, double tol_frac, const char *extra) {
    static const uint32_t lanes[2] = {6u, 70u};
    float a[64];
    double b[64];
    size_t n = 0;
    for (uint32_t h = 0; h < nheads; h++) {
        for (int li = 0; li < 2; li++) {
            size_t idx = (size_t)h * 128u + (size_t)lanes[li];
            a[n] = actual[idx];
            b[n] = expected[idx];
            n++;
        }
    }
    ref_deltares r;
    ref_delta_core(a, b, n, tol_frac, &r);
    ref_emit_delta_res(name, &r, extra);
}
/* Reported-only global K line: pass_field is the original A8 formula
 * (obs>tol && sep>=10) printed verbatim; not counted. */
static void ref_emit_delta_reported(const char *id, const float *actual, const double *expected,
                                    size_t n, double tol_frac, const char *extra) {
    ref_deltares r;
    ref_delta_core(actual, expected, n, tol_frac, &r);
    int pass_field = (r.maxabs > r.tol && r.sep >= 10.0) ? 1 : 0;
    printf("SC3SESSREFMUTREPORT id=%s reported_only=1 pass_field=%d maxabs=%.17g tol=%.17g margin=%.6g maxref=%.17g sep=%.6g cos=%.17g na=%.17g nb=%.17g zero_norm=%d finite=%d %s\n",
           id, pass_field, r.maxabs, r.tol, r.margin, r.maxref, r.sep,
           r.cosv, r.na, r.nb, r.zero_norm, r.finite, extra ? extra : "");
    fflush(stdout);
}
static uint16_t ref_f32_to_bf16_rne(float f) {
    uint32_t u; memcpy(&u, &f, 4);
    uint32_t lsb = (u >> 16) & 1u;
    u += 0x7FFFu + lsb;
    return (uint16_t)(u >> 16);
}
static float ref_bf16_to_f32(uint16_t b) {
    uint32_t u = (uint32_t)b << 16; float f; memcpy(&f, &u, 4); return f;
}
static uint32_t ref_scan_argmax_f(const float *p, uint32_t n) {
    uint32_t best = 0; float bv = p[0];
    for (uint32_t i = 1; i < n; i++) if (p[i] > bv) { bv = p[i]; best = i; }
    return best;
}
static void ref_j3_emit(const char *id, int pass, const char *detail) {
    printf("SC3SESSJ3CONF id=%s pass=%d %s\n", id, pass, detail);
    fflush(stdout);
    if (pass) g_j3_pass++; else g_j3_fail++;
}
static int run_j3_conformance(const char *dir) {
    static const int TPOS[6] = {0,1,2,3,16,127};
    static const int PPOS[5] = {0,1,3,16,127};
    static const char *VN[3] = {"va","vt","vz"};
    double eps_d = (double)ref_f32_of_bits(SC3_EPS_BITS);
    char path[1600];
    float *gamma_q = malloc(512), *gamma_k = malloc(512);
    float *qraw = malloc(3u * 2048u * 4u);
    float *kraw = malloc(3u * 6144u * 4u);
    float *vraw_va = malloc(6144u * 4u);
    if (!gamma_q || !gamma_k || !qraw || !kraw || !vraw_va) return 2;
    snprintf(path, sizeof path, "%s/gamma_q.f32", dir);
    { uint8_t *b = read_all(path, 512, "j3_gamma_q"); if (!b) return 2; memcpy(gamma_q, b, 512); free(b); }
    snprintf(path, sizeof path, "%s/gamma_k.f32", dir);
    { uint8_t *b = read_all(path, 512, "j3_gamma_k"); if (!b) return 2; memcpy(gamma_k, b, 512); free(b); }
    for (int v = 0; v < 3; v++) {
        snprintf(path, sizeof path, "%s/%s_qraw.f32", dir, VN[v]);
        uint8_t *b = read_all(path, 2048u * 4u, "j3_qraw"); if (!b) return 2;
        memcpy(qraw + (size_t)v * 2048u, b, 2048u * 4u); free(b);
        snprintf(path, sizeof path, "%s/%s_kraw.f32", dir, VN[v]);
        b = read_all(path, 6144u * 4u, "j3_kraw"); if (!b) return 2;
        memcpy(kraw + (size_t)v * 6144u, b, 6144u * 4u); free(b);
    }
    snprintf(path, sizeof path, "%s/va_vraw.f32", dir);
    { uint8_t *b = read_all(path, 6144u * 4u, "j3_vraw"); if (!b) return 2; memcpy(vraw_va, b, 6144u * 4u); free(b); }
    double *qnorm = malloc(2048u * 8u), *qpost = malloc(2048u * 8u);
    double *knorm = malloc(1024u * 8u), *kpost = malloc(1024u * 8u);
    double *saved_qpost_p3 = malloc(2048u * 8u), *saved_qpost_p127 = malloc(2048u * 8u);
    if (!qnorm || !qpost || !knorm || !kpost || !saved_qpost_p3 || !saved_qpost_p127) return 2;
    char det[512], id[128];
    for (int v = 0; v < 3; v++) {
        for (int pi = 0; pi < 5; pi++) {
            int p = PPOS[pi];
            int ti = -1;
            for (int t = 0; t < 6; t++) if (TPOS[t] == p) ti = t;
            if (ti < 0) return 2;
            ref_norm128_plane_d(qraw + (size_t)v * 2048u, gamma_q, eps_d, 16, qnorm);
            ref_rope_d(qnorm, p, 1000000.0, 16, qpost);
            ref_norm128_plane_d(kraw + (size_t)v * 6144u + (size_t)ti * 1024u, gamma_k, eps_d, 8, knorm);
            ref_rope_d(knorm, p, 1000000.0, 8, kpost);
            if (v == 0 && p == 3) memcpy(saved_qpost_p3, qpost, 2048u * 8u);
            if (v == 0 && p == 127) memcpy(saved_qpost_p127, qpost, 2048u * 8u);
            struct { const double *calc; const char *suf; uint32_t n; const double *calc_norm; } stages[4] = {
                {qnorm, "qnorm", 2048, NULL}, {qpost, "qpost", 2048, qnorm},
                {knorm, "knorm", 1024, NULL}, {kpost, "kpost", 1024, knorm},
            };
            double *frozen_post_d = NULL;
            for (int s = 0; s < 4; s++) {
                snprintf(path, sizeof path, "%s/%s_p%d_%s_d.f64", dir, VN[v], p, stages[s].suf);
                uint8_t *b = read_all(path, (uint64_t)stages[s].n * 8u, "j3_frozen");
                if (!b) return 2;
                double maxabs = 0, maxref = 0;
                const double *fr = (const double *)b;
                for (uint32_t i = 0; i < stages[s].n; i++) {
                    double d = fabs(stages[s].calc[i] - fr[i]);
                    if (d > maxabs) maxabs = d;
                    double rf = fabs(fr[i]);
                    if (rf > maxref) maxref = rf;
                }
                double tol = 1e-9 * (maxref > 1.0 ? maxref : 1.0);
                int pass = (maxabs <= tol) ? 1 : 0;
                int pos0mem = -1;
                if (p == 0 && stages[s].calc_norm) {
                    int cmem = memcmp(stages[s].calc, stages[s].calc_norm, (size_t)stages[s].n * 8u) == 0;
                    int fmem = 0;
                    {
                        const char *nsuf = (s == 1) ? "qnorm" : "knorm";
                        snprintf(path, sizeof path, "%s/%s_p%d_%s_d.f64", dir, VN[v], p, nsuf);
                        uint8_t *nb = read_all(path, (uint64_t)stages[s].n * 8u, "j3_frozen_norm");
                        if (!nb) return 2;
                        fmem = memcmp(fr, nb, (size_t)stages[s].n * 8u) == 0;
                        free(nb);
                    }
                    pos0mem = (cmem && fmem) ? 1 : 0;
                    if (!pos0mem) pass = 0;
                }
                (void)frozen_post_d;
                snprintf(id, sizeof id, "%s_p%d_%s", VN[v], p, stages[s].suf);
                snprintf(det, sizeof det, "maxabs=%.17g tol=%.17g maxref=%.17g n=%u pos0_memcmp=%d",
                         maxabs, tol, maxref, stages[s].n, pos0mem);
                ref_j3_emit(id, pass, det);
                free(b);
            }
        }
    }
    {
        struct { int qp; int tlist[4]; int nt; const char *name; } groups[2] = {
            {3, {0,1,2,3}, 4, "g1"}, {127, {0,16,127,0}, 3, "g2"}};
        double scale_d = 1.0 / sqrt(128.0);
        for (int gi = 0; gi < 2; gi++) {
            int nt = groups[gi].nt;
            int qp = groups[gi].qp;
            const double *qpost_saved = (qp == 3) ? saved_qpost_p3 : saved_qpost_p127;
            double *kp = malloc((size_t)nt * 1024u * 8u);
            double *scores = malloc(16u * 4u * 8u);
            double *outv = malloc(2048u * 8u);
            if (!kp || !scores || !outv) return 2;
            for (int t = 0; t < nt; t++) {
                int tpos = groups[gi].tlist[t];
                int ti = -1;
                for (int tt = 0; tt < 6; tt++) if (TPOS[tt] == tpos) ti = tt;
                double nd[1024];
                ref_norm128_plane_d(kraw + (size_t)ti * 1024u, gamma_k, eps_d, 8, nd);
                ref_rope_d(nd, tpos, 1000000.0, 8, kp + (size_t)t * 1024u);
            }
            for (int h = 0; h < 16; h++) {
                int kv = h / 2;
                double sc[4];
                for (int t = 0; t < nt; t++) {
                    double dot = 0;
                    for (int i = 0; i < 128; i++) dot += qpost_saved[h * 128 + i] * kp[(size_t)t * 1024u + kv * 128 + i];
                    sc[t] = dot * scale_d;
                    scores[h * 4 + t] = sc[t];
                }
                double m = sc[0];
                for (int t = 1; t < nt; t++) if (sc[t] > m) m = sc[t];
                double w[4], den = 0;
                for (int t = 0; t < nt; t++) { w[t] = exp(sc[t] - m); den += w[t]; }
                for (int t = 0; t < nt; t++) w[t] = w[t] / den;
                for (int i = 0; i < 128; i++) {
                    double o = 0;
                    for (int t = 0; t < nt; t++) {
                        int ti = -1;
                        for (int tt = 0; tt < 6; tt++) if (TPOS[tt] == groups[gi].tlist[t]) ti = tt;
                        o += w[t] * (double)vraw_va[(size_t)ti * 1024u + kv * 128 + i];
                    }
                    outv[h * 128 + i] = o;
                }
            }
            {
                double packed[64];
                for (int h = 0; h < 16; h++) for (int t = 0; t < nt; t++) packed[h * nt + t] = scores[h * 4 + t];
                snprintf(path, sizeof path, "%s/%s_scores_d.f64", dir, groups[gi].name);
                uint8_t *b = read_all(path, (uint64_t)(16 * nt) * 8u, "j3_g_scores");
                if (!b) return 2;
                double maxabs = 0, maxref = 0;
                const double *fr = (const double *)b;
                for (int i = 0; i < 16 * nt; i++) {
                    double d = fabs(packed[i] - fr[i]); if (d > maxabs) maxabs = d;
                    double rf = fabs(fr[i]); if (rf > maxref) maxref = rf;
                }
                double tol = 1e-9 * (maxref > 1.0 ? maxref : 1.0);
                snprintf(id, sizeof id, "%s_scores", groups[gi].name);
                snprintf(det, sizeof det, "maxabs=%.17g tol=%.17g maxref=%.17g n=%d", maxabs, tol, maxref, 16 * nt);
                ref_j3_emit(id, (maxabs <= tol) ? 1 : 0, det);
                free(b);
            }
            {
                snprintf(path, sizeof path, "%s/%s_out_d.f64", dir, groups[gi].name);
                uint8_t *b = read_all(path, 2048u * 8u, "j3_g_out");
                if (!b) return 2;
                double maxabs = 0, maxref = 0;
                const double *fr = (const double *)b;
                for (int i = 0; i < 2048; i++) {
                    double d = fabs(outv[i] - fr[i]); if (d > maxabs) maxabs = d;
                    double rf = fabs(fr[i]); if (rf > maxref) maxref = rf;
                }
                double tol = 1e-9 * (maxref > 1.0 ? maxref : 1.0);
                snprintf(id, sizeof id, "%s_out", groups[gi].name);
                snprintf(det, sizeof det, "maxabs=%.17g tol=%.17g maxref=%.17g n=2048", maxabs, tol, maxref);
                ref_j3_emit(id, (maxabs <= tol) ? 1 : 0, det);
                free(b);
            }
            free(kp); free(scores); free(outv);
        }
    }
    printf("SC3SESSJ3CONFSUMMARY stages=%d pass=%d fail=%d verdict=%s\n",
           g_j3_pass + g_j3_fail, g_j3_pass, g_j3_fail, g_j3_fail == 0 ? "PASS" : "FAIL");
    fflush(stdout);
    return g_j3_fail == 0 ? 0 : 1;
}
typedef struct { int row; long long token; double margin; long long byte_off; } s2_w12row;
static int s2_parse_ll(const char *line_start, const char *line_end, const char *key, long long *out) {
    const char *p = NULL;
    size_t klen = strlen(key);
    for (const char *q = line_start; q + klen <= line_end; q++) {
        if (!strncmp(q, key, klen)) { p = q + klen; break; }
    }
    if (!p) return -1;
    while (p < line_end && (*p == ' ' || *p == ':' || *p == '\t')) p++;
    char *end = NULL;
    long long v = strtoll(p, &end, 10);
    if (end == p) return -1;
    *out = v;
    return 0;
}
static int s2_parse_dbl(const char *line_start, const char *line_end, const char *key, double *out) {
    const char *p = NULL;
    size_t klen = strlen(key);
    for (const char *q = line_start; q + klen <= line_end; q++) {
        if (!strncmp(q, key, klen)) { p = q + klen; break; }
    }
    if (!p) return -1;
    while (p < line_end && (*p == ' ' || *p == ':' || *p == '\t')) p++;
    char *end = NULL;
    double v = strtod(p, &end);
    if (end == p) return -1;
    *out = v;
    return 0;
}
static double ref_silu_d(double g) {
    if (g >= 0) { double e = exp(-g); return g / (1.0 + e); }
    double e = exp(g);
    return g * e / (1.0 + e);
}
static int run_s2(int argc, char **argv) {
    const char *header_path = NULL, *trig_path = NULL, *kvtable_path = NULL;
    const char *blobs_path = NULL, *manifest_path = NULL, *rowcache_path = NULL;
    const char *snap_dir = NULL, *w12_index = NULL, *w12_bin = NULL;
    long expect_positions = -1;
    double expect_theta = 1000000.0;
    int sens_arm = 0; /* 1 = hostmut, 2 = devtrig */
    for (int i = 1; i < argc; i++) {
        if (!strcmp(argv[i], "--s2")) continue;
        else if (!strcmp(argv[i], "--header") && i + 1 < argc) header_path = argv[++i];
        else if (!strcmp(argv[i], "--trig") && i + 1 < argc) trig_path = argv[++i];
        else if (!strcmp(argv[i], "--kv-table") && i + 1 < argc) kvtable_path = argv[++i];
        else if (!strcmp(argv[i], "--blobs") && i + 1 < argc) blobs_path = argv[++i];
        else if (!strcmp(argv[i], "--manifest") && i + 1 < argc) manifest_path = argv[++i];
        else if (!strcmp(argv[i], "--rowcache-bin") && i + 1 < argc) rowcache_path = argv[++i];
        else if (!strcmp(argv[i], "--snapshots-dir") && i + 1 < argc) snap_dir = argv[++i];
        else if (!strcmp(argv[i], "--expect-positions") && i + 1 < argc) expect_positions = atol(argv[++i]);
        else if (!strcmp(argv[i], "--w12-index") && i + 1 < argc) w12_index = argv[++i];
        else if (!strcmp(argv[i], "--w12-bin") && i + 1 < argc) w12_bin = argv[++i];
        else if (!strcmp(argv[i], "--expect-theta") && i + 1 < argc) expect_theta = atof(argv[++i]);
        else if (!strcmp(argv[i], "--sens-arm") && i + 1 < argc) {
            const char *v = argv[++i];
            if (!strcmp(v, "hostmut")) sens_arm = 1;
            else if (!strcmp(v, "devtrig")) sens_arm = 2;
            else sens_arm = -1;
        }
        else { fprintf(stderr, "usage: ref --s2 --header H --trig T --kv-table K --blobs B --manifest M --rowcache-bin R --snapshots-dir D --expect-positions N --sens-arm {hostmut|devtrig} [--w12-index I --w12-bin W] [--expect-theta TH]\n"); return 2; }
    }
    if (!header_path || !trig_path || !blobs_path || !rowcache_path || !snap_dir || expect_positions < 1 || expect_positions > 32) {
        fprintf(stderr, "usage: ref --s2 requires header/trig/blobs/rowcache/snapshots/expect-positions\n");
        return 2;
    }
    if (sens_arm != 1 && sens_arm != 2) {
        fprintf(stderr, "usage: ref --s2 requires --sens-arm hostmut|devtrig\n");
        return 2;
    }
    (void)kvtable_path;
    struct sc3_header hdr;
    memset(&hdr, 0, sizeof hdr);
    {
        uint8_t *hb = read_all(header_path, sizeof hdr, "header");
        if (!hb) return 2;
        memcpy(&hdr, hb, sizeof hdr); free(hb);
    }
    if (hdr.magic != SC3_MAGIC_ARENA || hdr.version != SC3_VERSION || hdr.cache_mode != 1u || hdr.s_size != SC3_S_TOTAL_BYTES) {
        emit("header_parse_mode1", 0, "bad magic/version/cache_mode/s_size");
        printf("SC3SESSREFSUMMARY checks=%d pass=%d fail=%d verdict=FAIL\n", g_pass + g_fail, g_pass, g_fail);
        return 1;
    }
    uint8_t *trig_plan = read_all(trig_path, 16384, "trig");
    if (!trig_plan) return 2;
    uint8_t *rowcache = read_all(rowcache_path, 262144, "rowcache");
    if (!rowcache) return 2;
    int blobs_fd = open(blobs_path, O_RDONLY);
    if (blobs_fd < 0) { printf("SC3SESSREF_IO_FAIL what=blobs errno=%d\n", errno); return 2; }
    float *attn_gamma = malloc(8192), *q_gamma = malloc(512), *k_gamma = malloc(512);
    if (!attn_gamma || !q_gamma || !k_gamma) return 2;
    if (read_at_exact(blobs_fd, (uint64_t)(hdr.attn_norm_off[0] - 131072u), attn_gamma, 8192) != 0 ||
        read_at_exact(blobs_fd, (uint64_t)(hdr.q_norm_off[0] - 131072u), q_gamma, 512) != 0 ||
        read_at_exact(blobs_fd, (uint64_t)(hdr.k_norm_off[0] - 131072u), k_gamma, 512) != 0) {
        printf("SC3SESSREF_IO_FAIL what=gamma_read\n"); return 2;
    }
    {
        uint64_t bad = 0;
        for (int i = 0; i < 2048; i++) if (!isfinite(attn_gamma[i])) bad++;
        for (int i = 0; i < 128; i++) { if (!isfinite(q_gamma[i]) || !isfinite(k_gamma[i])) bad++; }
        char det[256];
        snprintf(det, sizeof det, "nonfinite=%" PRIu64 " attn_off=%u q_off=%u k_off=%u", bad, hdr.attn_norm_off[0], hdr.q_norm_off[0], hdr.k_norm_off[0]);
        emit("gamma_blk0_finite", bad == 0, det);
    }
    if (manifest_path) {
        FILE *mf = fopen(manifest_path, "rb");
        if (!mf) { printf("SC3SESSREF_IO_FAIL what=manifest\n"); return 2; }
        fseek(mf, 0, SEEK_END); long mlen = ftell(mf); fseek(mf, 0, SEEK_SET);
        char *mbuf = malloc((size_t)mlen + 1);
        if (!mbuf || fread(mbuf, 1, (size_t)mlen, mf) != (size_t)mlen) { fclose(mf); return 2; }
        fclose(mf); mbuf[mlen] = 0;
        const char *tp = strstr(mbuf, "\"token_embd.weight\"");
        long long pack_off = -1;
        int ok = 0;
        if (tp) {
            const char *pp = strstr(tp, "\"pack_offset\":");
            if (pp && pp < tp + 1200) { char *end = NULL; pack_off = strtoll(pp + strlen("\"pack_offset\":"), &end, 10); ok = (end && pack_off == 0); }
        }
        char det[256];
        snprintf(det, sizeof det, "token_embd_pack_offset=%lld want=0", pack_off);
        emit("manifest_token_embd_pack0", ok, det);
        free(mbuf);
    }
    s2_w12row w12rows[4];
    int have_w12 = 0;
    int w12_fd = -1;
    if (w12_index && w12_bin) {
        FILE *f = fopen(w12_index, "rb");
        if (!f) { printf("SC3SESSREF_IO_FAIL what=w12_index\n"); return 2; }
        fseek(f, 0, SEEK_END); long ilen = ftell(f); fseek(f, 0, SEEK_SET);
        char *ibuf = malloc((size_t)ilen + 1);
        if (!ibuf || fread(ibuf, 1, (size_t)ilen, f) != (size_t)ilen) { fclose(f); return 2; }
        fclose(f); ibuf[ilen] = 0;
        int found = 0;
        for (int ri = 0; ri < 4; ri++) {
            int wantrow = 412 + ri;
            char pat[64];
            snprintf(pat, sizeof pat, "\"row_index\": %d", wantrow);
            const char *lp = strstr(ibuf, pat);
            if (!lp) break;
            const char *le = strchr(lp, '\n');
            if (!le) le = ibuf + ilen;
            long long tok = -1, boff = -1; double marg = 0;
            if (s2_parse_ll(lp, le, "\"token_id\":", &tok) != 0) break;
            if (s2_parse_dbl(lp, le, "\"margin_top1\":", &marg) != 0) break;
            if (s2_parse_ll(lp, le, "\"byte_offset\":", &boff) != 0) break;
            w12rows[ri].row = wantrow; w12rows[ri].token = tok; w12rows[ri].margin = marg; w12rows[ri].byte_off = boff;
            found++;
        }
        free(ibuf);
        w12_fd = open(w12_bin, O_RDONLY);
        if (w12_fd < 0) { printf("SC3SESSREF_IO_FAIL what=w12_bin\n"); return 2; }
        have_w12 = (found == 4);
        char det[256];
        snprintf(det, sizeof det, "rows_found=%d want=4", found);
        emit("w12_index_rows412_415", have_w12, det);
        if (!have_w12) {
            printf("SC3SESSREFSUMMARY checks=%d pass=%d fail=%d verdict=FAIL\n", g_pass + g_fail, g_pass, g_fail);
            return 1;
        }
    }
    uint8_t **snaps = calloc((size_t)expect_positions, sizeof(uint8_t *));
    if (!snaps) return 2;
    for (long p = 0; p < expect_positions; p++) {
        char path[1800];
        snprintf(path, sizeof path, "%s/pos%ld/S.bin", snap_dir, p);
        snaps[p] = read_all(path, hdr.s_size, "snapshot");
        if (!snaps[p]) return 2;
    }
    double eps_d = (double)ref_f32_of_bits(hdr.eps_bits);
    double *exp2048 = malloc(2048u * 8u), *exp1024 = malloc(1024u * 8u);
    double *exp6144 = malloc(6144u * 8u);
    double *norm2048 = malloc(2048u * 8u), *norm1024 = malloc(1024u * 8u);
    double *rope2048 = malloc(2048u * 8u), *rope1024 = malloc(1024u * 8u);
    double *attn_exp = malloc(2048u * 8u);
    float *w12row = malloc((size_t)SC3_VOCAB * 4u);
    double *logit_exp = malloc((size_t)SC3_VOCAB * 8u);
    if (!exp2048 || !exp1024 || !exp6144 || !norm2048 || !norm1024 || !rope2048 || !rope1024 || !attn_exp || !w12row || !logit_exp) return 2;
    int flip_p5 = 0;
    char det[1024], nm[160];
    for (long p = 0; p < expect_positions; p++) {
        uint8_t *S = snaps[p];
        const float *stage0 = (const float *)(S + hdr.stage_off);
        /* gather bit-exact */
        snprintf(nm, sizeof nm, "gather_stage_emb_bit_equal_p%ld", p);
        snprintf(det, sizeof det, "memcmp=%d bytes=8192", memcmp(S + hdr.stage_emb_off, rowcache + (size_t)p * 8192u, 8192) == 0);
        emit(nm, memcmp(S + hdr.stage_emb_off, rowcache + (size_t)p * 8192u, 8192) == 0, det);
        snprintf(nm, sizeof nm, "gather_x_bit_equal_p%ld", p);
        snprintf(det, sizeof det, "memcmp=%d bytes=8192", memcmp(S + hdr.x_off, rowcache + (size_t)p * 8192u, 8192) == 0);
        emit(nm, memcmp(S + hdr.x_off, rowcache + (size_t)p * 8192u, 8192) == 0, det);
        snprintf(nm, sizeof nm, "rowcache_region_bit_equal_p%ld", p);
        snprintf(det, sizeof det, "memcmp=%d bytes=262144", memcmp(S + hdr.rowcache_off, rowcache, 262144) == 0);
        emit(nm, memcmp(S + hdr.rowcache_off, rowcache, 262144) == 0, det);
        snprintf(nm, sizeof nm, "rowcache_ids_bit_equal_p%ld", p);
        {
            uint64_t fb2 = 0;
            uint64_t tail_bad = count_not_byte(S + hdr.rowcache_ids_off + 128, 384, 0xFF, &fb2);
            int ids_ok = memcmp(S + hdr.rowcache_ids_off, hdr.rowcache_ids_hdr, 128) == 0 && tail_bad == 0;
            snprintf(det, sizeof det, "memcmp128=%d tail384_not_ff=%" PRIu64 " bytes=512alloc", memcmp(S + hdr.rowcache_ids_off, hdr.rowcache_ids_hdr, 128) == 0, tail_bad);
            emit(nm, ids_ok, det);
        }
        /* invariants */
        snprintf(nm, sizeof nm, "trig_bit_equal_p%ld", p);
        snprintf(det, sizeof det, "memcmp=%d bytes=16384", memcmp(S + hdr.trig_off, trig_plan, 16384) == 0);
        emit(nm, memcmp(S + hdr.trig_off, trig_plan, 16384) == 0, det);
        {
            uint64_t fb = 0;
            uint64_t nz1 = count_not_zero(S + hdr.zero_off, 8192, &fb);
            uint64_t nz2 = count_not_zero(S + hdr.raw_act_f32_off, 24576, &fb);
            snprintf(nm, sizeof nm, "zero_regions_zero_p%ld", p);
            snprintf(det, sizeof det, "zero_off_nonzero=%" PRIu64 " zero6144_nonzero=%" PRIu64, nz1, nz2);
            emit(nm, nz1 == 0 && nz2 == 0, det);
        }
        {
            uint64_t fb = 0;
            uint64_t bad1 = count_not_byte(S + hdr.raw_out_off, SC3_S_RAW_OUT_BYTES, 0xAB, &fb);
            snprintf(nm, sizeof nm, "raw_out_poison_p%ld", p);
            snprintf(det, sizeof det, "bad=%" PRIu64 " bytes=%u", bad1, SC3_S_RAW_OUT_BYTES);
            emit(nm, bad1 == 0, det);
            uint64_t bad2 = count_not_byte(S + hdr.raw_resid_off, 8192, 0xAB, &fb);
            snprintf(nm, sizeof nm, "raw_resid_poison_p%ld", p);
            snprintf(det, sizeof det, "bad=%" PRIu64 " bytes=8192", bad2);
            emit(nm, bad2 == 0, det);
        }
        {
            const struct sc3_kv_block *tab = (const struct sc3_kv_block *)(S + hdr.kv_table_off);
            uint64_t badf = 0, badb = 0;
            for (uint32_t i = 0; i < SC3_KV_NBLOCKS; i++) {
                uint32_t eL = i / (SC3_N_KV_HEAD * SC3_KV_BLOCKS_PER_HEAD);
                uint32_t ekv = (i / SC3_KV_BLOCKS_PER_HEAD) % SC3_N_KV_HEAD;
                uint32_t epos = (i % SC3_KV_BLOCKS_PER_HEAD) * SC3_KV_BLOCK_TOKENS;
                if (tab[i].layer != eL || tab[i].kv_head != ekv || tab[i].pos_lo != epos ||
                    tab[i].type_k != SC3_KV_BF16 || tab[i].type_v != SC3_KV_BF16 ||
                    tab[i].k_plane_off != hdr.kv_k_off + i * SC3_KV_BLOCK_BYTES ||
                    tab[i].v_plane_off != hdr.kv_v_off + i * SC3_KV_BLOCK_BYTES) badf++;
                uint32_t expect_bm = (epos == 0) ? (uint32_t)((1u << (p + 1)) - 1u) : 0u;
                if (tab[i].bitmap != expect_bm) badb++;
            }
            snprintf(nm, sizeof nm, "kv_table_fields_p%ld", p);
            snprintf(det, sizeof det, "bad_fields=%" PRIu64 " blocks=448", badf);
            emit(nm, badf == 0, det);
            snprintf(nm, sizeof nm, "kv_bitmaps_p%ld", p);
            uint32_t expect_b0 = (uint32_t)((1u << (p + 1)) - 1u);
            snprintf(det, sizeof det, "bad_bitmaps=%" PRIu64 " expect_block0=0x%x block1=0", badb, expect_b0);
            emit(nm, badb == 0, det);
        }
        {
            uint64_t fb = 0, bad = 0;
            for (uint32_t L = 0; L < SC3_N_LAYER; L++) {
                for (uint32_t kv = 0; kv < SC3_N_KV_HEAD; kv++) {
                    uint32_t idx0 = (L * SC3_N_KV_HEAD + kv) * SC3_KV_BLOCKS_PER_HEAD;
                    uint32_t idx1 = idx0 + 1;
                    const struct sc3_kv_block *tab = (const struct sc3_kv_block *)(S + hdr.kv_table_off);
                    for (uint32_t t = (uint32_t)p + 1u; t < 16; t++) {
                        bad += count_not_byte(S + tab[idx0].k_plane_off + t * 256u, 256, 0xAB, &fb);
                        bad += count_not_byte(S + tab[idx0].v_plane_off + t * 256u, 256, 0xAB, &fb);
                    }
                    bad += count_not_byte(S + tab[idx1].k_plane_off, SC3_KV_BLOCK_BYTES, 0xAB, &fb);
                    bad += count_not_byte(S + tab[idx1].v_plane_off, SC3_KV_BLOCK_BYTES, 0xAB, &fb);
                }
            }
            snprintf(nm, sizeof nm, "kv_unused_poison_p%ld", p);
            snprintf(det, sizeof det, "bad=%" PRIu64, bad);
            emit(nm, bad == 0, det);
        }
        {
            uint64_t mism = 0;
            for (long t = 0; t <= p; t++) {
                uint8_t *St = snaps[t];
                const float *kt_all = (const float *)(St + hdr.stage_off + SC3_STG_K);
                const float *vt_all = (const float *)(St + hdr.stage_off + SC3_STG_V);
                for (uint32_t L = 0; L < SC3_N_LAYER; L++) {
                    const float *kL = kt_all + (size_t)L * SC3_STAGE_LAYER_BYTES / 4u;
                    const float *vL = vt_all + (size_t)L * SC3_STAGE_LAYER_BYTES / 4u;
                    for (uint32_t kv = 0; kv < SC3_N_KV_HEAD; kv++) {
                        uint32_t idx = (L * SC3_N_KV_HEAD + kv) * SC3_KV_BLOCKS_PER_HEAD;
                        uint32_t koff = hdr.kv_k_off + idx * SC3_KV_BLOCK_BYTES + (uint32_t)t * 256u;
                        uint32_t voff = hdr.kv_v_off + idx * SC3_KV_BLOCK_BYTES + (uint32_t)t * 256u;
                        for (int i = 0; i < 128; i++) {
                            uint16_t ek = ref_f32_to_bf16_rne(kL[kv * 128u + i]);
                            uint16_t avk; memcpy(&avk, S + koff + (size_t)i * 2u, 2);
                            if (avk != ek) mism++;
                            uint16_t ev = ref_f32_to_bf16_rne(vL[kv * 128u + i]);
                            uint16_t avv; memcpy(&avv, S + voff + (size_t)i * 2u, 2);
                            if (avv != ev) mism++;
                        }
                    }
                }
            }
            snprintf(nm, sizeof nm, "append_encoding_p%ld", p);
            snprintf(det, sizeof det, "mismatches=%" PRIu64 " snapshot_t_rule=1", mism);
            emit(nm, mism == 0, det);
        }
        if (p < 2) {
            const float *xn_a = stage0 + SC3_STG_XN / 4u;
            const float *x1_a = stage0 + SC3_STG_X1 / 4u;
            const float *x2_a = stage0 + SC3_STG_X2 / 4u;
            const float *q_a = stage0 + SC3_STG_Q / 4u;
            const float *k_a = stage0 + SC3_STG_K / 4u;
            const float *v_a = stage0 + SC3_STG_V / 4u;
            const float *attn_a = stage0 + SC3_STG_ATTN / 4u;
            const float *gate_a = stage0 + SC3_STG_GATE / 4u;
            const float *up_a = stage0 + SC3_STG_UP / 4u;
            const float *swi_a = stage0 + SC3_STG_SWI / 4u;
            const float *qpre_a = stage0 + SC3_STG_QPRE / 4u;
            const float *qn_a = stage0 + SC3_STG_QN / 4u;
            const float *kpre_a = stage0 + SC3_STG_KPRE / 4u;
            const float *kn_a = stage0 + SC3_STG_KN / 4u;
            {
                struct { const float *pl; uint32_t n; const char *nm2; } planes[7] = {
                    {qpre_a, 2048, "qpre"}, {kpre_a, 1024, "kpre"}, {v_a, 1024, "v"},
                    {gate_a, 6144, "gate"}, {up_a, 6144, "up"}, {x1_a, 2048, "x1"}, {x2_a, 2048, "x2"}};
                uint64_t nonfin = 0;
                double amaxv[7];
                for (int i = 0; i < 7; i++) {
                    double am = 0;
                    for (uint32_t j = 0; j < planes[i].n; j++) {
                        if (!isfinite(planes[i].pl[j])) nonfin++;
                        double av = fabs((double)planes[i].pl[j]);
                        if (av > am) am = av;
                    }
                    amaxv[i] = am;
                }
                snprintf(nm, sizeof nm, "blk0_reported_planes_p%ld", p);
                snprintf(det, sizeof det, "nonfinite=%" PRIu64 " qpre_amax=%.9g kpre_amax=%.9g v_amax=%.9g gate_amax=%.9g up_amax=%.9g x1_amax=%.9g x2_amax=%.9g reported_only=1",
                         nonfin, amaxv[0], amaxv[1], amaxv[2], amaxv[3], amaxv[4], amaxv[5], amaxv[6]);
                emit(nm, nonfin == 0, det);
            }
            ref_numres nr;
            ref_norm_d((const float *)(S + hdr.x_off), attn_gamma, eps_d, 2048, exp2048);
            ref_compute_num(xn_a, exp2048, 2048, 1e-3, 0.9999, &nr);
            snprintf(nm, sizeof nm, "blk0_xn_p%ld", p);
            ref_emit_num(nm, &nr, nr.pass, "");
            ref_norm128_plane_d(qpre_a, q_gamma, eps_d, 16, norm2048);
            memcpy(exp2048, norm2048, 2048u * 8u);
            ref_compute_num(qn_a, exp2048, 2048, 1e-3, 0.9999, &nr);
            snprintf(nm, sizeof nm, "blk0_qn_p%ld", p);
            ref_emit_num(nm, &nr, nr.pass, "");
            ref_norm128_plane_d(kpre_a, k_gamma, eps_d, 8, norm1024);
            memcpy(exp1024, norm1024, 1024u * 8u);
            ref_compute_num(kn_a, exp1024, 1024, 1e-3, 0.9999, &nr);
            snprintf(nm, sizeof nm, "blk0_kn_p%ld", p);
            ref_emit_num(nm, &nr, nr.pass, "");
            ref_rope_d(norm2048, (int)p, expect_theta, 16, rope2048);
            memcpy(exp2048, rope2048, 2048u * 8u);
            {
                double *chain = malloc(2048u * 8u);
                double *qin_d = malloc(2048u * 8u);
                for (int i = 0; i < 2048; i++) qin_d[i] = (double)qn_a[i];
                ref_rope_d(qin_d, (int)p, expect_theta, 16, chain);
                ref_numres cr, qr;
                ref_compute_num(q_a, chain, 2048, 1e-3, 0.9999, &cr);
                ref_compute_num(q_a, exp2048, 2048, 1e-3, 0.9999, &qr);
                char ex[256];
                snprintf(ex, sizeof ex, "chained_maxabs=%.6g chained_cos=%.9g", cr.maxabs, cr.cosv);
                snprintf(nm, sizeof nm, "blk0_q_p%ld", p);
                ref_emit_num(nm, &qr, qr.pass, ex);
                free(chain); free(qin_d);
            }
            ref_rope_d(norm1024, (int)p, expect_theta, 8, rope1024);
            memcpy(exp1024, rope1024, 1024u * 8u);
            {
                double *chain = malloc(1024u * 8u);
                double *kin_d = malloc(1024u * 8u);
                for (int i = 0; i < 1024; i++) kin_d[i] = (double)kn_a[i];
                ref_rope_d(kin_d, (int)p, expect_theta, 8, chain);
                ref_numres cr, kr;
                ref_compute_num(k_a, chain, 1024, 1e-3, 0.9999, &cr);
                ref_compute_num(k_a, exp1024, 1024, 1e-3, 0.9999, &kr);
                char ex[256];
                snprintf(ex, sizeof ex, "chained_maxabs=%.6g chained_cos=%.9g", cr.maxabs, cr.cosv);
                snprintf(nm, sizeof nm, "blk0_k_p%ld", p);
                ref_emit_num(nm, &kr, kr.pass, ex);
                free(chain); free(kin_d);
            }
            {
                double diag_diff = 0;
                double scale_d = 1.0 / sqrt(128.0);
                for (int h = 0; h < 16; h++) {
                    int kv = h / 2;
                    double scores[32];
                    double scores_f32[32];
                    for (long t = 0; t <= p; t++) {
                        double dot = 0, dotf = 0;
                        uint32_t idx = (0u * SC3_N_KV_HEAD + (uint32_t)kv) * SC3_KV_BLOCKS_PER_HEAD;
                        const uint8_t *krow = S + hdr.kv_k_off + idx * SC3_KV_BLOCK_BYTES + (size_t)t * 256u;
                        for (int i = 0; i < 128; i++) {
                            uint16_t kb; memcpy(&kb, krow + (size_t)i * 2u, 2);
                            double kd = (double)ref_bf16_to_f32(kb);
                            dot += (double)q_a[h * 128 + i] * kd;
                        }
                        scores[t] = dot * scale_d;
                        const float *kf = (const float *)(snaps[t] + hdr.stage_off + SC3_STG_K) + kv * 128;
                        for (int i = 0; i < 128; i++) dotf += (double)q_a[h * 128 + i] * (double)kf[i];
                        scores_f32[t] = dotf * scale_d;
                    }
                    double m = scores[0];
                    for (long t = 1; t <= p; t++) if (scores[t] > m) m = scores[t];
                    double w[32], den = 0;
                    for (long t = 0; t <= p; t++) { w[t] = exp(scores[t] - m); den += w[t]; }
                    for (long t = 0; t <= p; t++) w[t] = w[t] / den;
                    double mf = scores_f32[0];
                    for (long t = 1; t <= p; t++) if (scores_f32[t] > mf) mf = scores_f32[t];
                    double wf[32], denf = 0;
                    for (long t = 0; t <= p; t++) { wf[t] = exp(scores_f32[t] - mf); denf += wf[t]; }
                    for (long t = 0; t <= p; t++) wf[t] = wf[t] / denf;
                    for (int i = 0; i < 128; i++) {
                        double o = 0, of = 0;
                        for (long t = 0; t <= p; t++) {
                            uint32_t idx = (0u * SC3_N_KV_HEAD + (uint32_t)kv) * SC3_KV_BLOCKS_PER_HEAD;
                            const uint8_t *vrow = S + hdr.kv_v_off + idx * SC3_KV_BLOCK_BYTES + (size_t)t * 256u;
                            uint16_t vb; memcpy(&vb, vrow + (size_t)i * 2u, 2);
                            o += w[t] * (double)ref_bf16_to_f32(vb);
                            const float *vf = (const float *)(snaps[t] + hdr.stage_off + SC3_STG_V) + kv * 128;
                            of += wf[t] * (double)vf[i];
                        }
                        attn_exp[h * 128 + i] = o;
                        double dd = fabs(o - of);
                        if (dd > diag_diff) diag_diff = dd;
                    }
                }
                ref_numres ar;
                ref_compute_num(attn_a, attn_exp, 2048, 1e-3, 0.9999, &ar);
                char ex[256];
                snprintf(ex, sizeof ex, "diag_f32kv_vs_bf16_maxabs=%.6g reported_only=1 same_snapshot_kv=1", diag_diff);
                snprintf(nm, sizeof nm, "blk0_attn_p%ld", p);
                ref_emit_num(nm, &ar, ar.pass, ex);
            }
            for (int i = 0; i < 6144; i++) exp6144[i] = ref_silu_d((double)gate_a[i]) * (double)up_a[i];
            ref_compute_num(swi_a, exp6144, 6144, 1e-3, 0.9999, &nr);
            snprintf(nm, sizeof nm, "blk0_swi_p%ld", p);
            ref_emit_num(nm, &nr, nr.pass, "");
            {
                static const int qheads[4] = {0,1,2,15};
                static const int kheads[2] = {0,7};
                static const int lanes[6] = {0,1,63,64,65,127};
                double *qn_exp = malloc(2048u * 8u), *kn_exp = malloc(1024u * 8u);
                double *q_exp = malloc(2048u * 8u), *k_exp = malloc(1024u * 8u);
                ref_norm128_plane_d(qpre_a, q_gamma, eps_d, 16, qn_exp);
                ref_norm128_plane_d(kpre_a, k_gamma, eps_d, 8, kn_exp);
                ref_rope_d(qn_exp, (int)p, expect_theta, 16, q_exp);
                ref_rope_d(kn_exp, (int)p, expect_theta, 8, k_exp);
                for (int hi = 0; hi < 4; hi++) for (int li = 0; li < 6; li++) {
                    int h = qheads[hi], l = lanes[li];
                    printf("SC3SESSREFNAMED check=blk0_qn_p%ld head=q%d lane=%d actual=%.9g expected_d=%.17g\n", p, h, l, (double)qn_a[h * 128 + l], qn_exp[h * 128 + l]);
                    printf("SC3SESSREFNAMED check=blk0_q_p%ld head=q%d lane=%d actual=%.9g expected_d=%.17g\n", p, h, l, (double)q_a[h * 128 + l], q_exp[h * 128 + l]);
                }
                for (int hi = 0; hi < 2; hi++) for (int li = 0; li < 6; li++) {
                    int h = kheads[hi], l = lanes[li];
                    printf("SC3SESSREFNAMED check=blk0_kn_p%ld head=k%d lane=%d actual=%.9g expected_d=%.17g\n", p, h, l, (double)kn_a[h * 128 + l], kn_exp[h * 128 + l]);
                    printf("SC3SESSREFNAMED check=blk0_k_p%ld head=k%d lane=%d actual=%.9g expected_d=%.17g\n", p, h, l, (double)k_a[h * 128 + l], k_exp[h * 128 + l]);
                }
                fflush(stdout);
                if (p == 0) {
                    double *qn_m = malloc(2048u * 8u), *kn_m = malloc(1024u * 8u);
                    double *q_m1e6 = malloc(2048u * 8u), *q_m1e4 = malloc(2048u * 8u);
                    double *k_m1e6 = malloc(1024u * 8u), *k_m1e4 = malloc(1024u * 8u);
                    ref_rope_d(qn_exp, 0, 1000000.0, 16, q_m1e6);
                    ref_rope_d(qn_exp, 0, 10000.0, 16, q_m1e4);
                    ref_rope_d(kn_exp, 0, 1000000.0, 8, k_m1e6);
                    ref_rope_d(kn_exp, 0, 10000.0, 8, k_m1e4);
                    int eqq = memcmp(q_m1e6, q_m1e4, 2048u * 8u) == 0;
                    int eqk = memcmp(k_m1e6, k_m1e4, 1024u * 8u) == 0;
                    emit("mut_theta1e4_p0_control_q", eqq, "host_theta1e4_vs_theta1e6_pos0_memcmp=1");
                    emit("mut_theta1e4_p0_control_k", eqk, "host_theta1e4_vs_theta1e6_pos0_memcmp=1");
                    ref_norm128_plane_d(qpre_a, k_gamma, eps_d, 16, qn_m);
                    ref_norm128_plane_d(kpre_a, q_gamma, eps_d, 8, kn_m);
                    {
                        ref_numres rr;
                        ref_compute_num(qn_a, qn_m, 2048, 1e-3, 0.9999, &rr);
                        double sep = rr.tol > 0 ? rr.maxabs / rr.tol : 0;
                        printf("SC3SESSREFMUTREPORT id=mut_gamma_swap_p0_qn_reported sep=%.6g maxabs=%.6g reported_only=1\n", sep, rr.maxabs);
                        ref_compute_num(kn_a, kn_m, 1024, 1e-3, 0.9999, &rr);
                        sep = rr.tol > 0 ? rr.maxabs / rr.tol : 0;
                        printf("SC3SESSREFMUTREPORT id=mut_gamma_swap_p0_kn_reported sep=%.6g maxabs=%.6g reported_only=1\n", sep, rr.maxabs);
                        fflush(stdout);
                    }
                    free(qn_m); free(kn_m); free(q_m1e6); free(q_m1e4); free(k_m1e6); free(k_m1e4);
                }
                if (p == 1) {
                    if (sens_arm == 1) {
                        double *q_m = malloc(2048u * 8u), *k_m = malloc(1024u * 8u);
                        ref_rope_d(qn_exp, 1, 10000.0, 16, q_m);
                        ref_rope_d(kn_exp, 1, 10000.0, 8, k_m);
                        ref_emit_delta("mut_theta1e4_p1_q", q_a, q_m, 2048, 1e-3, "mutant_theta1e4");
                        ref_emit_delta_reported("mut_theta1e4_p1_k", k_a, k_m, 1024, 1e-3, "mutant_theta1e4");
                        ref_emit_delta_sens("sens_theta_i6_hostmut_p1_q", q_a, q_m, 16, 1e-3, "sens_pair_i6_hostmut_lanes6_70");
                        ref_emit_delta_sens("sens_theta_i6_hostmut_p1_k", k_a, k_m, 8, 1e-3, "sens_pair_i6_hostmut_lanes6_70");
                        free(q_m); free(k_m);
                    } else {
                        ref_emit_delta_sens("sens_theta_i6_devtrig_p1_q", q_a, q_exp, 16, 1e-3, "sens_pair_i6_devtrig_lanes6_70");
                        ref_emit_delta_sens("sens_theta_i6_devtrig_p1_k", k_a, k_exp, 8, 1e-3, "sens_pair_i6_devtrig_lanes6_70");
                    }
                    {
                        double *qn_m = malloc(2048u * 8u), *kn_m = malloc(1024u * 8u);
                        ref_norm128_plane_d(qpre_a, k_gamma, eps_d, 16, qn_m);
                        ref_norm128_plane_d(kpre_a, q_gamma, eps_d, 8, kn_m);
                        ref_emit_delta("mut_gamma_swap_p1_qn", qn_a, qn_m, 2048, 1e-3, "mutant_gamma_swap");
                        ref_emit_delta("mut_gamma_swap_p1_kn", kn_a, kn_m, 1024, 1e-3, "mutant_gamma_swap");
                        free(qn_m); free(kn_m);
                    }
                }
                free(qn_exp); free(kn_exp); free(q_exp); free(k_exp);
            }
        }
        if (have_w12 && p >= 3 && p <= 6) {
            int ri = (int)p - 3;
            if (read_at_exact(w12_fd, (uint64_t)w12rows[ri].byte_off, w12row, (size_t)SC3_VOCAB * 4u) != 0) {
                printf("SC3SESSREF_IO_FAIL what=w12_row_read pos=%ld\n", p);
                return 2;
            }
            for (uint32_t i = 0; i < SC3_VOCAB; i++) logit_exp[i] = (double)w12row[i];
            const float *act_log = (const float *)(S + hdr.logits_off + (size_t)(p & 1) * (SC3_VOCAB * 4u));
            ref_numres lr;
            ref_compute_num(act_log, logit_exp, SC3_VOCAB, 5e-3, 0.9999, &lr);
            uint32_t arg_a = ref_scan_argmax_f(act_log, SC3_VOCAB);
            uint32_t arg_r = ref_scan_argmax_f(w12row, SC3_VOCAB);
            float top1 = act_log[arg_a], top2 = -INFINITY;
            for (uint32_t i = 0; i < SC3_VOCAB; i++) if (i != arg_a && act_log[i] > top2) top2 = act_log[i];
            double dsp_margin = (double)top1 - (double)top2;
            int flip = (arg_a != (uint32_t)w12rows[ri].token) ? 1 : 0;
            int numeric_pass = lr.pass;
            int check_pass;
            int arg_incons = 0;
            if (p == 5) {
                check_pass = numeric_pass;
                if (flip && numeric_pass) flip_p5 = 1;
            } else {
                check_pass = (numeric_pass && !flip && arg_r == (uint32_t)w12rows[ri].token) ? 1 : 0;
                if (numeric_pass && flip) arg_incons = 1;
            }
            char ex[512];
            snprintf(ex, sizeof ex, "argmax=%u expected_argmax=%lld ref_argmax=%u flip=%d argmax_inconsistent=%d dsp_top1=%.9g dsp_top2=%.9g dsp_margin=%.9g w12_margin=%.17g w12_token=%lld",
                     arg_a, w12rows[ri].token, arg_r, flip, arg_incons, (double)top1, (double)top2, dsp_margin, w12rows[ri].margin, w12rows[ri].token);
            snprintf(nm, sizeof nm, "logits_p%ld", p);
            ref_emit_num(nm, &lr, check_pass, ex);
        } else if (have_w12 && p < 3) {
            const float *act_log = (const float *)(S + hdr.logits_off + (size_t)(p & 1) * (SC3_VOCAB * 4u));
            uint32_t arg_a = ref_scan_argmax_f(act_log, SC3_VOCAB);
            uint32_t nxt = (p + 1 < SC3_SEQ_MAX) ? hdr.rowcache_ids_hdr[p + 1] : 0xFFFFFFFFu;
            printf("SC3SESSREFLOGITREPORT pos=%ld argmax=%u next_teacher_token=%u match_reported=%d reported_only=1\n",
                   p, arg_a, nxt, arg_a == nxt ? 1 : 0);
            fflush(stdout);
        }
    }
    {
        const char *verd = (g_fail > 0) ? "FAIL" : (flip_p5 ? "PASS-WITH-MARGINAL-FLIPS" : "PASS");
        printf("SC3SESSREFSUMMARY checks=%d pass=%d fail=%d verdict=%s flip_p5=%d\n",
               g_pass + g_fail, g_pass, g_fail, verd, flip_p5);
        fflush(stdout);
        return g_fail == 0 ? 0 : 1;
    }
}
int main(int argc, char **argv) {
    for (int i = 1; i < argc; i++) {
        if (!strcmp(argv[i], "--j3-conformance")) {
            if (i + 1 >= argc) return 2;
            return run_j3_conformance(argv[i + 1]);
        }
        if (!strcmp(argv[i], "--s2")) return run_s2(argc, argv);
    }
    const char *header_path = NULL, *s_dump = NULL, *act_dump = NULL, *out_dump = NULL;
    const char *refs_dir = NULL, *s0_dumps = NULL, *trig_path = NULL, *kvtable_path = NULL;
    for (int i = 1; i < argc; i++) {
        if (!strcmp(argv[i], "--header") && i + 1 < argc) header_path = argv[++i];
        else if (!strcmp(argv[i], "--s-dump") && i + 1 < argc) s_dump = argv[++i];
        else if (!strcmp(argv[i], "--act-dump") && i + 1 < argc) act_dump = argv[++i];
        else if (!strcmp(argv[i], "--out-dump") && i + 1 < argc) out_dump = argv[++i];
        else if (!strcmp(argv[i], "--refs") && i + 1 < argc) refs_dir = argv[++i];
        else if (!strcmp(argv[i], "--s0-dumps") && i + 1 < argc) s0_dumps = argv[++i];
        else if (!strcmp(argv[i], "--trig") && i + 1 < argc) trig_path = argv[++i];
        else if (!strcmp(argv[i], "--kv-table") && i + 1 < argc) kvtable_path = argv[++i];
        else { fprintf(stderr, "usage: %s --header H --s-dump S --act-dump A --out-dump O --refs DIR --s0-dumps DIR --trig T --kv-table K\n", argv[0]); return 2; }
    }
    if (!header_path || !s_dump || !act_dump || !out_dump || !refs_dir || !s0_dumps || !trig_path || !kvtable_path) {
        fprintf(stderr, "usage: %s --header H --s-dump S --act-dump A --out-dump O --refs DIR --s0-dumps DIR --trig T --kv-table K\n", argv[0]);
        return 2;
    }
    struct sc3_header hdr;
    memset(&hdr, 0, sizeof hdr);
    {
        uint8_t *hb = read_all(header_path, sizeof hdr, "header");
        if (!hb) return 2;
        memcpy(&hdr, hb, sizeof hdr);
        free(hb);
    }
    if (hdr.magic != SC3_MAGIC_ARENA || hdr.version != SC3_VERSION || hdr.s_size == 0) {
        printf("SC3SESSREF check=header_parse pass=0 magic=0x%08x version=%u s_size=%u\n",
               hdr.magic, hdr.version, hdr.s_size);
        printf("SC3SESSREFSUMMARY checks=1 pass=0 fail=1 verdict=FAIL\n");
        return 1;
    }
    uint8_t *S = read_all(s_dump, hdr.s_size, "s_dump");
    if (!S) return 2;
    uint8_t *act_dump_b = read_all(act_dump, 65536, "act_dump");
    if (!act_dump_b) return 2;
    uint8_t *out_dump_b = read_all(out_dump, 8192, "out_dump");
    if (!out_dump_b) return 2;
    char path[1600];
    snprintf(path, sizeof path, "%s/A1.staged.bin", refs_dir);
    uint8_t *staged_want = read_all(path, 65536, "A1_staged");
    if (!staged_want) return 2;
    snprintf(path, sizeof path, "%s/A1.actf32.bin", refs_dir);
    uint8_t *actf32_want = read_all(path, 8192, "A1_actf32");
    if (!actf32_want) return 2;
    snprintf(path, sizeof path, "%s/A1.refg.bin", refs_dir);
    uint8_t *refg = read_all(path, 16384, "A1_refg"); /* grouped ref is f64[2048] */
    if (!refg) return 2;
    snprintf(path, sizeof path, "%s/A1.out.bin", s0_dumps);
    uint8_t *out_want = read_all(path, 8192, "A1_out");
    if (!out_want) return 2;
    uint8_t *trig_want = read_all(trig_path, 16384, "trig");
    if (!trig_want) return 2;
    uint8_t *kvtab_want = read_all(kvtable_path, SC3_S_KV_TABLE_BYTES, "kv_table");
    if (!kvtab_want) return 2;

    char det[512];
    uint64_t fb = 0, bad = 0;

    /* staged bit-equal (dump file and S region carry the same bytes) */
    {
        uint64_t mis_file = 0, mis_s = 0, first = 0;
        for (uint64_t i = 0; i < 65536; i++) {
            if (act_dump_b[i] != staged_want[i]) { if (!mis_file) first = i; mis_file++; }
            if (S[hdr.raw_act_off + i] != staged_want[i]) mis_s++;
        }
        (void)first;
        snprintf(det, sizeof det, "bytes=65536 mismatches_file=%" PRIu64 " mismatches_s=%" PRIu64,
                 mis_file, mis_s);
        emit("staged_bit_equal", mis_file == 0 && mis_s == 0, det);
    }
    /* output bit-equal to frozen S0 A1 out */
    {
        uint64_t mis = 0;
        for (uint64_t i = 0; i < 8192; i++)
            if (out_dump_b[i] != out_want[i]) mis++;
        uint64_t mis_s = 0;
        for (uint64_t i = 0; i < 8192; i++)
            if (S[hdr.raw_out_off + i] != out_want[i]) mis_s++;
        snprintf(det, sizeof det, "bytes=8192 mismatches_file=%" PRIu64 " mismatches_s=%" PRIu64,
                 mis, mis_s);
        emit("out_bit_equal", mis == 0 && mis_s == 0, det);
    }
    /* secondary S0-form tolerance vs grouped ref + nonfinite */
    {
        double maxabs = 0, maxref = 0;
        uint64_t nonfin = 0;
        for (int i = 0; i < 2048; i++) {
            float o; double r;
            memcpy(&o, out_dump_b + (size_t)i * 4, 4);
            memcpy(&r, refg + (size_t)i * 8, 8);
            if (!isfinite(o)) nonfin++;
            double d = fabs((double)o - r);
            if (d > maxabs) maxabs = d;
            if (fabs(r) > maxref) maxref = fabs(r);
        }
        double tol = 1e-3 * maxref;
        snprintf(det, sizeof det, "maxabs=%.9g tol=%.9g margin=%.3g nonfinite=%" PRIu64,
                 maxabs, tol, tol > 0 ? tol / (maxabs > 0 ? maxabs : 1e-300) : 0.0, nonfin);
        emit("out_refg_tol", maxabs <= tol && nonfin == 0, det);
        emit("out_nonfinite_zero", nonfin == 0, "nonfinite counted on check above");
        if (g_fail) { /* keep census running; summary carries the fail */ }
    }
    /* act input preserved; tail poison */
    snprintf(det, sizeof det, "first8192_memcmp=%d", memcmp(S + hdr.raw_act_f32_off, actf32_want, 8192) == 0);
    emit("actf32_preserved", memcmp(S + hdr.raw_act_f32_off, actf32_want, 8192) == 0, det);
    fb = 0; bad = count_not_byte(S + hdr.raw_act_f32_off + 8192, 24576 - 8192, 0xAB, &fb);
    snprintf(det, sizeof det, "bad=%" PRIu64 " first_bad=%" PRIu64, bad, fb);
    emit("raw_act_f32_tail_poison", bad == 0, det);
    fb = 0; bad = count_not_byte(S + hdr.raw_act_off + 65536 + 8, SC3_S_RAW_ACT_BYTES - 65536 - 8, 0xAB, &fb);
    snprintf(det, sizeof det, "bad=%" PRIu64 " first_bad=%" PRIu64 " stats_tail_excluded=8", bad, fb);
    emit("raw_act_tail_poison", bad == 0, det);
    /* raw_out tail + guard poison */
    fb = 0; bad = count_not_byte(S + hdr.raw_out_off + 8192, SC3_S_RAW_OUT_BYTES - 8192, 0xAB, &fb);
    snprintf(det, sizeof det, "bad=%" PRIu64 " first_bad=%" PRIu64 " region_bytes=%u", bad, fb, SC3_S_RAW_OUT_BYTES);
    emit("raw_out_tail_poison", bad == 0, det);
    /* raw_resid untouched poison */
    fb = 0; bad = count_not_byte(S + hdr.raw_resid_off, 8192, 0xAB, &fb);
    snprintf(det, sizeof det, "bad=%" PRIu64 " first_bad=%" PRIu64, bad, fb);
    emit("raw_resid_poison", bad == 0, det);
    /* stage planes (incl debug planes) poison */
    fb = 0; bad = count_not_byte(S + hdr.stage_off, SC3_S_STAGE_BYTES, 0xAB, &fb);
    snprintf(det, sizeof det, "bad=%" PRIu64 " first_bad=%" PRIu64 " bytes=%u", bad, fb, SC3_S_STAGE_BYTES);
    emit("stage_planes_poison", bad == 0, det);
    /* singulars poison */
    {
        uint64_t b2 = 0, f2 = 0;
        b2 += count_not_byte(S + hdr.x_off, 8192, 0xAB, &f2);
        b2 += count_not_byte(S + hdr.stage_emb_off, 8192, 0xAB, &f2);
        b2 += count_not_byte(S + hdr.xfin_off, 8192, 0xAB, &f2);
        snprintf(det, sizeof det, "bad=%" PRIu64, b2);
        emit("singulars_poison", b2 == 0, det);
    }
    /* logits poison */
    fb = 0; bad = count_not_byte(S + hdr.logits_off, SC3_S_LOGITS_BYTES, 0xAB, &fb);
    snprintf(det, sizeof det, "bad=%" PRIu64 " first_bad=%" PRIu64, bad, fb);
    emit("logits_poison", bad == 0, det);
    /* KV planes poison (corrected total) */
    {
        uint64_t b2 = 0, f2 = 0;
        b2 += count_not_byte(S + hdr.kv_k_off, SC3_KV_PLANE_BYTES, 0xAB, &f2);
        b2 += count_not_byte(S + hdr.kv_v_off, SC3_KV_PLANE_BYTES, 0xAB, &f2);
        snprintf(det, sizeof det, "bad=%" PRIu64 " kv_total_bytes=%u", b2, SC3_KV_TOTAL_BYTES);
        emit("kv_planes_poison", b2 == 0, det);
    }
    /* KV table bit-equal to plan image (covers bitmaps/types/offsets) */
    snprintf(det, sizeof det, "memcmp=%d bytes=%u", memcmp(S + hdr.kv_table_off, kvtab_want, SC3_S_KV_TABLE_BYTES) == 0,
             SC3_S_KV_TABLE_BYTES);
    emit("kv_table_bit_equal", memcmp(S + hdr.kv_table_off, kvtab_want, SC3_S_KV_TABLE_BYTES) == 0, det);
    /* explicit bitmap census */
    {
        uint64_t nz = 0;
        const struct sc3_kv_block *tab = (const struct sc3_kv_block *)(S + hdr.kv_table_off);
        for (uint32_t i = 0; i < hdr.kv_blocks; i++)
            if (tab[i].bitmap != 0) nz++;
        snprintf(det, sizeof det, "nonzero_bitmaps=%" PRIu64 " blocks=%u", nz, hdr.kv_blocks);
        emit("kv_bitmaps_zero", nz == 0, det);
    }
    /* trig unchanged */
    snprintf(det, sizeof det, "memcmp=%d bytes=16384", memcmp(S + hdr.trig_off, trig_want, 16384) == 0);
    emit("trig_bit_equal", memcmp(S + hdr.trig_off, trig_want, 16384) == 0, det);
    /* zero region still zero */
    fb = 0; bad = count_not_zero(S + hdr.zero_off, 8192, &fb);
    snprintf(det, sizeof det, "nonzero=%" PRIu64 " first_bad=%" PRIu64, bad, fb);
    emit("zero_region_zero", bad == 0, det);
    /* rowcache zero + sentinel ids */
    {
        uint64_t f2 = 0;
        uint64_t nz = count_not_zero(S + hdr.rowcache_off, 262144, &f2);
        uint64_t idbad = count_not_byte(S + hdr.rowcache_ids_off, 512, 0xFF, &f2);
        snprintf(det, sizeof det, "rowcache_nonzero=%" PRIu64 " ids_not_ff=%" PRIu64, nz, idbad);
        emit("rowcache_zero_sentinel", nz == 0 && idbad == 0, det);
    }

    printf("SC3SESSREFSUMMARY checks=%d pass=%d fail=%d verdict=%s\n",
           g_pass + g_fail, g_pass, g_fail, g_fail == 0 ? "PASS" : "FAIL");
    fflush(stdout);
    return g_fail == 0 ? 0 : 1;
}
