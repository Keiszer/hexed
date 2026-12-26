/* Reads a GGUF's settings and tensor list and decides which parts of the engine it needs. See model_info.h. */
#define _GNU_SOURCE 1
#define _FILE_OFFSET_BITS 64
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <stdarg.h>
#include "model_info.h"
struct rd { FILE *f; uint64_t size; int bad; };
static void get(struct rd *r, void *p, size_t n) { if (r->bad || fread(p, 1, n, r->f) != n) { r->bad = 1; memset(p, 0, n); } }
static uint32_t u32(struct rd *r) { uint32_t v; get(r, &v, 4); return v; }
static uint64_t u64(struct rd *r) { uint64_t v; get(r, &v, 8); return v; }
static void skip(struct rd *r, uint64_t n) { const off_t at = ftello(r->f); if (r->bad || at < 0 || n > r->size - (uint64_t)at || fseeko(r->f, (off_t)n, SEEK_CUR)) r->bad = 1; }
/* a string, cut to what fits; a name that was cut can never equal one looked for, as those are shorter */
static void str(struct rd *r, char *s, size_t cap) { const uint64_t n = u64(r), k = n < cap - 1 ? n : cap - 1; s[0] = 0; if (r->bad) return; get(r, s, k); s[r->bad ? 0 : k] = 0; if (n > k) skip(r, n - k); }
static const uint8_t width[13] = {1, 1, 2, 2, 4, 4, 4, 1, 0, 0, 8, 8, 8};
/* one value: numbers go to *d, strings to s; arrays: *d = first number, *n = length */
static void value(struct rd *r, uint32_t t, double *d, char *s, size_t cap, uint64_t *n) {
    *d = 0; *n = 1; if (cap) s[0] = 0;
    if (t == 8) { str(r, s, cap); return; }
    if (t == 9) { const uint32_t e = u32(r); const uint64_t k = u64(r); *n = k; char x[8]; uint64_t z;
        if (r->bad || e > 12 || e == 9 || k > r->size) { r->bad = 1; return; }
        if (e == 8) { for (uint64_t i = 0; i < k && !r->bad; i++) str(r, x, sizeof x); return; }
        if (k) { value(r, e, d, x, sizeof x, &z); skip(r, (k - 1) * width[e]); *n = k; } return; }
    if (t > 12) { r->bad = 1; return; }
    uint8_t b[8]; get(r, b, width[t]);
#define AS(T) { T v; memcpy(&v, b, sizeof v); *d = (double)v; }
    switch (t) { case 0: case 7: AS(uint8_t) break; case 1: AS(int8_t) break; case 2: AS(uint16_t) break; case 3: AS(int16_t) break; case 4: AS(uint32_t) break; case 5: AS(int32_t) break; case 6: AS(float) break; case 10: AS(uint64_t) break; case 11: AS(int64_t) break; default: AS(double) }
}
/* which part of a layer a tensor belongs to; 0: unknown */
static int part_of(const char *n) {
    static const struct { const char *pre; int part; } T[] = { /* first match wins */
        {"attn_qkv_gate.", MI_GDN}, {"ssm_", MI_GDN}, {"indexer.", MI_INDEXER}, {"attn_q_norm.", MI_QKNORM}, {"attn_k_norm.", MI_QKNORM},
        {"attn_q.", MI_ATTN}, {"attn_k.", MI_ATTN}, {"attn_v.", MI_ATTN}, {"attn_output.", MI_ATTN}, {"attn_norm.", MI_MIXER}, {"ffn_norm.", MI_MIXER},
        {"ffn_gate_exps.", MI_MOE}, {"ffn_up_exps.", MI_MOE}, {"ffn_down_exps.", MI_MOE}, {"ffn_gate_inp.", MI_MOE}, {"ffn_gate_inp_shexp.", MI_MOE}, {"ffn_gate_shexp.", MI_MOE}, {"ffn_up_shexp.", MI_MOE}, {"ffn_down_shexp.", MI_MOE},
        {"ffn_gate.", MI_FFN}, {"ffn_up.", MI_FFN}, {"ffn_down.", MI_FFN}, {"hc_attn_", MI_HC}, {"hc_ffn_", MI_HC}, {"ple_", MI_ENGRAM} };
    for (size_t i = 0; i < sizeof T / sizeof *T; i++) if (!strncmp(n, T[i].pre, strlen(T[i].pre))) return T[i].part;
    return 0;
}
static void add(char *w, size_t cap, const char *f, ...) { size_t n = strlen(w); if (n && n + 3 < cap) { strcpy(w + n, "; "); n += 2; } va_list a; va_start(a, f); vsnprintf(w + n, cap - n, f, a); va_end(a); }
static void want(struct model_info *m, const char *what, uint64_t have, uint64_t need) { if (have != need) add(m->why, sizeof m->why, "%s %llu, the engine has only %llu", what, (unsigned long long)have, (unsigned long long)need); }
static void decide(struct model_info *m) {
    int all = ~0, any = 0, mixed = 1; for (uint32_t i = 0; i < m->layers; i++) { all &= m->part[i]; any |= m->part[i]; mixed &= !(m->part[i] & MI_GDN) != !(m->part[i] & MI_ATTN); }
    if (!m->layers) { add(m->why, sizeof m->why, "it has no decoder layers"); return; }
    int none = 0; uint32_t first = 0; for (uint32_t i = 0; i < m->layers; i++) if (!m->part[i] && !none++) first = i;
    if (none) { if (none == (int)m->layers) add(m->why, sizeof m->why, "it holds settings but no layer weights"); else add(m->why, sizeof m->why, "%d of its %u layers have no weights here, the first is layer %u%s", none, m->layers, first, m->tensors < m->tensors_all ? " (parts of the model are missing)" : ""); return; }
    if (m->odd) add(m->why, sizeof m->why, "%d layers hold tensors the engine does not know, such as %s", m->odd, m->odd_name);
    const int q3 = MI_ATTN | MI_FFN | MI_QKNORM | MI_MIXER, q4 = MI_MOE | MI_HC;
    if (all == q3 && any == q3) { /* plain attention and dense feed-forward */
        want(m, "layers:", m->layers, 28); want(m, "width:", m->dim, 2048); want(m, "attention heads:", m->heads, 16); want(m, "key/value heads:", m->kv_heads, 8); want(m, "head size:", m->key_len, 128);
        want(m, "feed-forward width:", m->ffn, 6144); want(m, "vocabulary:", m->vocab, 151936); if (m->eps_bits != 0x358637bdu) add(m->why, sizeof m->why, "another normalization epsilon"); if (m->theta != 1e6) add(m->why, sizeof m->why, "rope base %g, the engine has only 1e+06", m->theta);
        if (m->tensors < m->tensors_all) add(m->why, sizeof m->why, "a part of the model is missing: %s", m->gone[0] ? m->gone : "the names of its files do not show which"); if (strcmp(m->arch, "qwen3")) add(m->why, sizeof m->why, "architecture %s: the tensors match Qwen3, but its rules may differ", m->arch);
        if (!m->why[0]) m->run = MI_QWEN3;
    } else if ((all & q4) == q4 && mixed && !(any & (MI_FFN | MI_MIXER)) && (any & (MI_GDN | MI_ATTN)) == (MI_GDN | MI_ATTN)) { /* GDN and attention layers, experts, hyper-connections */
        want(m, "layers:", m->layers, 40); want(m, "width:", m->dim, 2048); want(m, "attention heads:", m->heads, 16); want(m, "key/value heads:", m->kv_heads, 2); want(m, "head size:", m->key_len, 256); want(m, "experts:", m->experts, 256); want(m, "experts per token:", m->experts_used, 8);
        want(m, "expert width:", m->moe_ffn, 512); want(m, "shared expert width:", m->shexp_ffn, 512); want(m, "residual streams:", m->hc, 4); want(m, "vocabulary:", m->vocab, 248320); if (m->theta != 1e7) add(m->why, sizeof m->why, "rope base %g, the engine has only 1e+07", m->theta);
        if (m->tensors + 1 < m->tensors_all) add(m->why, sizeof m->why, "a part of the model is missing: %s (only the engram table may lie elsewhere)", m->gone[0] ? m->gone : "the names of its files do not show which");
        if (strcmp(m->arch, "qwen4exp")) add(m->why, sizeof m->why, "architecture %s: the tensors match Qwen4, but its rules may differ", m->arch);
        if (!m->why[0]) m->run = MI_QWEN4;
    } else {
        char have[160] = ""; static const struct { int p; const char *n; } N[] = {{MI_ATTN, "attention"}, {MI_GDN, "GDN"}, {MI_MOE, "experts"}, {MI_FFN, "dense feed-forward"}, {MI_HC, "hyper-connections"}, {MI_ENGRAM, "engram"}};
        for (size_t i = 0; i < sizeof N / sizeof *N; i++) if (any & N[i].p) snprintf(have + strlen(have), sizeof have - strlen(have), "%s%s", have[0] ? " + " : "", N[i].n);
        add(m->why, sizeof m->why, "no layer sequence for %s with %s%s", m->arch[0] ? m->arch : "an unnamed architecture", have[0] ? have : "no known parts", (any & MI_ATTN) && !(any & MI_QKNORM) ? ", without query/key normalization" : "");
    }
}
static int read_one(const char *gguf, struct model_info *m, char *err, size_t cap) {
    memset(m, 0, sizeof *m); struct rd r = { fopen(gguf, "rb"), 0, 0 }; if (!r.f) { snprintf(err, cap, "cannot open %s", gguf); return -1; }
    if (fseeko(r.f, 0, SEEK_END) || (r.size = (uint64_t)ftello(r.f)) < 24 || fseeko(r.f, 0, SEEK_SET)) r.bad = 1;
    char k[128], s[96], why[64] = ""; double d; uint64_t n; if (u32(&r) != 0x46554747u) snprintf(why, sizeof why, "it is not a GGUF file"); const uint32_t ver = u32(&r); if (!why[0] && (ver < 2 || ver > 3)) snprintf(why, sizeof why, "GGUF version %u is not supported", ver);
    const uint64_t nt = u64(&r), nk = u64(&r); if (!why[0] && (nt > 1000000 || nk > 1000000)) snprintf(why, sizeof why, "its header is damaged");
    uint32_t blocks = 0; m->tensors = (uint32_t)nt;
    if (!why[0]) for (uint64_t i = 0; i < nk && !r.bad; i++) { str(&r, k, sizeof k); const uint32_t t = u32(&r); value(&r, t, &d, s, sizeof s, &n); const size_t al = strlen(m->arch);
        if (!strcmp(k, "general.architecture")) snprintf(m->arch, sizeof m->arch, "%.31s", s); else if (!strcmp(k, "general.name")) snprintf(m->name, sizeof m->name, "%s", s);
        else if (!strcmp(k, "split.count")) m->split = (uint32_t)d; else if (!strcmp(k, "split.tensors.count")) m->tensors_all = (uint32_t)d;
        else if (al && !strncmp(k, m->arch, al) && k[al] == '.') { const char *q = k + al + 1; const struct { const char *n; uint32_t *v; } K[] = {{"block_count", &blocks}, {"embedding_length", &m->dim}, {"context_length", &m->ctx}, {"feed_forward_length", &m->ffn}, {"attention.head_count", &m->heads}, {"attention.head_count_kv", &m->kv_heads}, {"attention.key_length", &m->key_len}, {"expert_count", &m->experts}, {"expert_used_count", &m->experts_used}, {"expert_feed_forward_length", &m->moe_ffn}, {"expert_shared_feed_forward_length", &m->shexp_ffn}, {"nextn_predict_layers", &m->extra}, {"hyper_connection.count", &m->hc}};
            for (size_t j = 0; j < sizeof K / sizeof *K; j++) if (!strcmp(q, K[j].n)) *K[j].v = d >= 0 && d < 4294967296.0 ? (uint32_t)d : 0;
            if (!strcmp(q, "rope.freq_base")) m->theta = d; if (!strcmp(q, "attention.layer_norm_rms_epsilon")) { const float f = (float)d; memcpy(&m->eps_bits, &f, 4); } } }
    if (!why[0] && !r.bad && (blocks > 256 || m->extra > blocks)) snprintf(why, sizeof why, "%u layers", blocks);
    m->layers = blocks - m->extra; uint8_t bad[256] = {0};
    if (!why[0]) for (uint64_t i = 0; i < nt && !r.bad; i++) { str(&r, k, sizeof k); const uint32_t nd = u32(&r); uint64_t dim[4] = {1, 1, 1, 1}; if (nd > 4) { r.bad = 1; break; } for (uint32_t j = 0; j < nd; j++) dim[j] = u64(&r); const uint32_t ty = u32(&r); (void)u64(&r);
        if (!strcmp(k, "per_layer_token_embd.weight") && nd == 2 && dim[0] < 65536 && dim[1] < 1ull << 40) m->table = dim[0] * dim[1] / 32u * (ty == 20 ? 18u : ty == 30 || ty == 1 ? 64u : 0u);
        unsigned L; int at = 0; if (sscanf(k, "blk.%u.%n", &L, &at) == 1 && at) { if (!blocks && m->split > 1 && L < 256) { m->part[L] |= (uint16_t)part_of(k + at); continue; } if (L >= blocks) { snprintf(why, sizeof why, "a tensor of layer %u, but it says %u layers", L, blocks); break; } if (L >= m->layers) continue; const int p = part_of(k + at); m->part[L] |= (uint16_t)p; if (!p && !bad[L]) { bad[L] = 1; if (!m->odd++) snprintf(m->odd_name, sizeof m->odd_name, "%.*s", (int)sizeof m->odd_name - 1, k); } }
        else if (!strcmp(k, "token_embd.weight")) m->vocab = (uint32_t)dim[1]; }
    m->weights = r.size; fclose(r.f); if (!why[0] && r.bad) snprintf(why, sizeof why, "it is cut short or damaged"); if (why[0]) { snprintf(err, cap, "%s: %s", gguf, why); return -1; }
    if (!m->tensors_all) m->tensors_all = m->tensors; if (!m->split) m->split = 1; return 0;
}
/* Reads the file, and with "-00001-of-00007" in its name the other parts lying next to it. A missing part shows as missing tensors. */
int mi_read(const char *gguf, struct model_info *m, char *err, size_t cap) {
    if (read_one(gguf, m, err, cap)) return -1;
    char gone[128] = ""; uint64_t table = m->table; m->here = m->tensors; const size_t n = strlen(gguf); unsigned a, of; int at = 0; const char *t = n > 20 ? gguf + n - 20 : "";
    if (m->split > 1 && m->split < 1000 && sscanf(t, "-%5u-of-%5u.gguf%n", &a, &of, &at) == 2 && at == 20 && of == m->split && n < 4000) {
        for (unsigned k = 1; k <= of; k++) { char q[4096]; struct model_info o; if (k == a) continue; snprintf(q, sizeof q, "%.*s-%05u-of-%05u.gguf", (int)(n - 20), gguf, k, of);
            FILE *f = fopen(q, "rb"); if (!f) { if (!gone[0]) { const char *b = strrchr(q, '/'); snprintf(gone, sizeof gone, "%.120s", b ? b + 1 : q); } continue; } fclose(f); if (read_one(q, &o, err, cap)) return -1;
            if (o.split != m->split || o.tensors_all != m->tensors_all) { snprintf(err, cap, "%s: it belongs to another model", q); return -1; }
            table += o.table; m->tensors += o.tensors; m->weights += o.weights; if (!m->arch[0]) { const uint32_t he = m->here, tn = m->tensors, sp = m->split, ta = m->tensors_all, vo = m->vocab; const uint64_t w = m->weights; uint16_t pt[256]; memcpy(pt, m->part, sizeof pt); const int od = m->odd; char on[96]; memcpy(on, m->odd_name, 96); *m = o; m->here = he; m->tensors = tn; m->split = sp; m->tensors_all = ta; m->weights = w; if (vo) m->vocab = vo; for (int i = 0; i < 256; i++) m->part[i] |= pt[i]; m->odd += od; if (od) memcpy(m->odd_name, on, 96); }
            else { if (o.vocab) m->vocab = o.vocab; for (int i = 0; i < 256; i++) m->part[i] |= o.part[i]; if (o.odd && !m->odd) memcpy(m->odd_name, o.odd_name, sizeof o.odd_name); m->odd += o.odd; } } }
    m->table = table; memcpy(m->gone, gone, sizeof gone); decide(m); return 0;
}
void mi_print(const struct model_info *m, void *file) {
    FILE *f = file; int n[9] = {0}; for (uint32_t i = 0; i < m->layers; i++) for (int b = 0; b < 9; b++) n[b] += m->part[i] >> b & 1;
    fprintf(f, "model      %s (%s), %.1f GB%s\n", m->name[0] ? m->name : "unnamed", m->arch[0] ? m->arch : "no architecture", (double)m->weights / 1e9, m->tensors < m->tensors_all ? ", some parts not here" : "");
    fprintf(f, "shape      %u layers, width %u, vocabulary %u\n", m->layers, m->dim, m->vocab); if (m->extra) fprintf(f, "not used   %u draft layer%s\n", m->extra, m->extra > 1 ? "s" : "");
    if (n[1]) fprintf(f, "attention  %d layers, %u heads, %u for keys and values%s\n", n[1], m->heads, m->kv_heads, n[6] ? "; sparse in long contexts" : ""); if (n[0]) fprintf(f, "GDN        %d layers\n", n[0]);
    if (n[3]) fprintf(f, "dense      %d layers, width %u\n", n[3], m->ffn); if (n[2]) fprintf(f, "experts    %d layers, %u experts, %u per token\n", n[2], m->experts, m->experts_used);
    if (n[4]) fprintf(f, "hyper-connections  %d layers, %u streams\n", n[4], m->hc); if (n[5]) { fprintf(f, "engram     %d layer%s, ", n[5], n[5] > 1 ? "s" : ""); if (m->table) fprintf(f, "with its table (%.1f of the %.1f GB)\n", (double)m->table / 1e9, (double)m->weights / 1e9); else fputs("needs its table file\n", f); }
    if (m->run) fprintf(f, "runs with  the %s layer sequence%s\n", m->run == MI_QWEN3 ? "Qwen3" : "Qwen4", m->run == MI_QWEN3 ? ", 8-bit cache corrected for Qwen3-1.7B" : ", plain 8-bit cache, extended memory"); else fprintf(f, "cannot run: %s\n", m->why);
}
#ifdef MI_MAIN
int main(int c, char **v) { int bad = 0; for (int i = 1; i < c; i++) { struct model_info m; char e[300]; if (mi_read(v[i], &m, e, sizeof e)) { printf("%s\n\n", e); bad = 2; continue; } mi_print(&m, stdout); puts(""); if (!m.run && !bad) bad = 3; } return bad; }
#endif
