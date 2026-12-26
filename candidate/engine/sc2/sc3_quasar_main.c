/* Loader for mixed-format Qwen4 GGUFs (Quasar): picks a kernel layout per tensor and repacks it for the DSP. Host only.
 *   sc3_quasar plan  SHARD...                       layout of every tensor, session sizes
 *   sc3_quasar pack  OUTDIR FIRST LAST SHARD...     blocks FIRST..LAST -> weights.bin + manifest.tsv
 *   sc3_quasar check TYPE SHARD...                  pack real tensors of one format, read back, compare with ggml's decoder
 *   sc3_quasar jobs  SHARD...                       weight multiplies of one token, in order, for quasar_bench (not published)
 *   Fast kernels are the default. A leading --compact swaps every one that has a smaller, slower version (docs/kernel-pairs.tsv) for the whole model.
 *   sc3_quasar blob  FILE.gguf MODE DUMP            first tensor must pack to exactly the bytes in DUMP
 *   A leading --with TYPE:MODE uses kernel MODE (740 and up) for ggml type TYPE: for testing layouts that still await a DSP run and are in no pair.
 *   An F32 matrix whose weights all fit BF16 exactly is stored as BF16: half the size, same results.
 * All shards must be given, in order, except for check/blob (and pack, which then warns). */
#define _GNU_SOURCE 1
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <stdint.h>
#include <math.h>
#include <errno.h>
#include <fcntl.h>
#include <unistd.h>
#include <sys/mman.h>
#include <sys/stat.h>
#include <sys/statvfs.h>
#define GGML_COMMON_IMPL_C 1
#include "ggml-quants.h"
#include "ggml-impl.h"
#include "sc3_fmt_pack.h"
static int open_shards(int n, char **f, shard *s, int strict) {
    char e[400]; uint64_t tot = 0;
    for (int i = 0; i < n; i++) { if (sc3_parse_gguf_q1b(f[i], &s[i].g, e, sizeof e)) { fprintf(stderr, "REFUSE %s: %s\n", f[i], e); return -1; }
        int fd = open(f[i], O_RDONLY); s[i].map = mmap(0, s[i].g.file_size, PROT_READ, MAP_PRIVATE, fd, 0); close(fd); if (s[i].map == MAP_FAILED) { perror(f[i]); return -1; }
        if (s[i].g.has_split && s[i].g.split_no != i) { fprintf(stderr, "REFUSE %s: this is part %lld, expected part %d\n", f[i], (long long)s[i].g.split_no, i); return -1; }
        tot += s[i].g.n_tensors; }
    if (s[0].g.has_split && (s[0].g.split_count != n || s[0].g.split_tensors_count != (int64_t)tot)) { fprintf(stderr, "%s: %d of %lld parts, %llu of %lld tensors\n", strict ? "REFUSE" : "warning", n, (long long)s[0].g.split_count, (unsigned long long)tot, (long long)s[0].g.split_tensors_count); if (strict) return -1; }
    for (int i = 0; i < n; i++) find_f16b(&s[i].g, s[i].map);
    return 0;
}
static const char *lname(int m, char *b) { if (m == L_RAW) return "raw"; if (m == L_HOST) return "host"; if (m == L_HC) return "hc"; sprintf(b, "%d", m); return b; }
int main(int ac, char **av) {
    if (ac > 1 && !strcmp(av[1], "--compact")) { g_compact = 1; av++; ac--; }
    if (ac > 2 && !strcmp(av[1], "--with")) { if (sscanf(av[2], "%u:%d", &g_wtype, &g_with) != 2 || (g_with < 740 && g_with != 649) || (g_with == 649 && g_wtype != 21) || (g_with > 758 && (g_with < 761 || g_with > 764)) || (g_with == 753 && g_wtype != 8)) { fprintf(stderr, "REFUSE --with %s\n", av[2]); return 2; } av += 2; ac -= 2; }
    if (ac > 1 && !strncmp(av[1], "--", 2)) { fprintf(stderr, "REFUSE unknown option %s\n", av[1]); return 2; }
    if (ac < 3) { fprintf(stderr, "usage: see the top of sc3_quasar_main.c\n"); return 2; }
    for (int i = 0; i < 256; i++) invx[iq3xxs_label[i]] = i;
    for (int i = 0; i < 512; i++) invs[iq3s_label[i]] = i;
    static shard S[16]; char lb[16];
    if (!strcmp(av[1], "blob")) { if (open_shards(1, av+2, S, 0)) return 2; sc3_tensor_t *t = S[0].g.tensors; place p = place_of(t); int m = atoi(av[3]); if (p.layout != m) { printf("blob %d: loader picks %d\n", m, p.layout); return 1; }
        uint8_t *b = aligned_alloc(4096, (p.bytes+4095)&~4095ull), *d = malloc(p.bytes); FILE *f = fopen(av[4], "rb"); if (!f || fread(d, 1, p.bytes, f) != p.bytes) return 2; fclose(f); if (pack_slice(&p, S[0].map + t->file_offset, b)) return 2;
        uint64_t x = 0, first = 0; for (uint64_t i = 0; i < p.bytes; i++) if (b[i] != d[i] && !x++) first = i; printf("blob %d %s: %llu bytes, %llu differ%s\n", m, tname(t->type_id), (unsigned long long)p.bytes, (unsigned long long)x, x ? "" : " - identical"); if (x) printf("  first at %llu\n", (unsigned long long)first); return x != 0; }
    if (!strcmp(av[1], "check")) { uint32_t ty = (uint32_t)atoi(av[2]); int n = ac-3; if (open_shards(n, av+3, S, 0)) return 2; double worst = 0; uint64_t vals = 0; int cnt = 0, lay = -9;
        int seen_hc = 0, seen_512 = 0, seen_o = 0; /* two tensors per distinct role */
        for (int s = 0; s < n; s++) for (uint64_t i = 0; i < S[s].g.n_tensors; i++) { const sc3_tensor_t *t = S[s].g.tensors + i; place p = place_of(t); if (t->type_id != ty || p.layout < 100) continue; int *q = p.layout == L_HC ? &seen_hc : p.n > 1 ? &seen_512 : &seen_o; if (*q >= 3) continue; ++*q;
            uint8_t *b = aligned_alloc(4096, (p.bytes+4095)&~4095ull); float *y = malloc(p.K*4);
            for (int e = 0; e < (p.n > 1 ? 3 : 1); e++) { const uint8_t *src = S[s].map + t->file_offset + (e == 0 ? 0 : e == 1 ? p.n/2 : p.n-1)*p.native; if (bad_scale(ty, src, p.native) || pack_slice(&p, src, b)) { printf("REFUSE %s: bad scale\n", t->name); return 1; }
                for (uint64_t r = 0; r < p.R; r++) { ggml_row(ty, src + r*(p.native/p.R), y, (int64_t)p.K); float mx = 0; for (uint64_t c = 0; c < p.K; c++) mx = fmaxf(mx, fabsf(y[c])); for (uint64_t c = 0; c < p.K; c++) { double d = fabs((double)read_back(&p, b, r, c) - y[c]) / (mx > 0 ? mx : 1); if (!(d <= worst)) worst = d; } vals += p.K; } }
            free(b); free(y); cnt++; lay = p.layout; }
        double lim = lay == 670 ? 6e-4 : 1e-6; printf("check %-8s layout %-4s %d tensors, %llu weights, worst error %.1e of the row's largest weight %s\n", tname(ty), lname(lay, lb), cnt, (unsigned long long)vals, worst, !cnt ? "NONE FOUND" : worst <= lim ? "PASS" : "FAIL"); return !cnt || !(worst <= lim); }
    if (!strcmp(av[1], "plan")) { int n = ac-2; if (open_shards(n, av+2, S, 1)) return 2; static uint64_t by[1000][4]; uint64_t ses[2] = {0,0}, host = 0, skip = 0, lay[64] = {0}; int cn[2] = {0,0}, bad = 0, fmt[64][2] = {{0}}; static uint64_t fb[64][2];
        for (int s = 0; s < n; s++) for (uint64_t i = 0; i < S[s].g.n_tensors; i++) { const sc3_tensor_t *t = S[s].g.tensors + i; place p = place_of(t); int b = block_no(t->name);
            if (p.layout == L_BAD) { printf("NO LAYOUT %s %s\n", t->name, tname(t->type_id)); bad++; continue; }
            by[p.layout][0]++; by[p.layout][1] += t->nbytes; by[p.layout][2] += p.bytes*p.n; fmt[t->type_id][0]++; fb[t->type_id][0] += t->nbytes; fb[t->type_id][1] += p.layout == L_HOST ? 0 : p.bytes*p.n;
            if (p.layout == L_HOST) { host += t->nbytes; continue; } if (b == 40) { skip += p.bytes*p.n; continue; } /* draft (nextn) block: not used for plain decoding */
            int k = b < 0 || b >= 20; ses[k] += p.bytes*p.n; cn[k] += p.layout != L_RAW; if (b >= 0 && b < 64) lay[b] += p.bytes*p.n; }
        printf("kernels: %s\n", g_compact ? "compact (opt-in)" : "fast (default)");
        printf("%-8s %7s %10s %10s\n", "layout", "tensors", "file MB", "DSP MB"); for (int m = 0; m < 1000; m++) if (by[m][0]) printf("%-8s %7llu %10.1f %10.1f\n", lname(m, lb), (unsigned long long)by[m][0], (double)by[m][1]/1e6, (double)by[m][2]/1e6);
        for (int k = 0; k < 2; k++) printf("session %d: %.2f GB of %.2f GB (%s), %d matrices\n", k+1, (double)ses[k]/1e9, SESSION_CAP/1e9, ses[k] <= SESSION_CAP ? "fits" : "TOO BIG", cn[k]);
        printf("F32 matrices stored as BF16 without loss: %d of %d\n", g_nf16b, g_nf32);
        printf("stays on the host: %.2f GB; draft block left out: %.2f GB\n", (double)host/1e9, (double)skip/1e9); printf(bad ? "PLAN FAIL: %d tensors without a layout\n" : "PLAN PASS\n", bad); return bad != 0 || ses[0] > SESSION_CAP || ses[1] > SESSION_CAP; }
    if (!strcmp(av[1], "jobs")) { int n = ac-2; if (open_shards(n, av+2, S, 1)) return 2; const char *v = g_compact ? "compact" : "fast";
        static const char *ord[] = {"hc_attn_down_inject","hc_attn_up","attn_qkv_gate","ssm_beta_alpha","ssm_out","attn_q","attn_k","attn_v","indexer.k_proj","indexer.q_proj","attn_output","hc_ffn_down_inject","hc_ffn_up","ffn_gate_inp","ffn_gate_exps","ffn_up_exps","ffn_gate_shexp","ffn_up_shexp","ffn_down_exps","ffn_down_shexp"}; char nm[80]; int left = 0;
        for (int b = 0; b < 40; b++) for (size_t o = 0; o < sizeof ord/sizeof *ord; o++) { snprintf(nm, sizeof nm, "blk.%d.%s.weight", b, ord[o]); for (int s = 0; s < n; s++) for (uint64_t i = 0; i < S[s].g.n_tensors; i++) { const sc3_tensor_t *t = S[s].g.tensors+i; if (strcmp(t->name, nm)) continue; place p = place_of(t);
            /* Q8_0 is timed with the strip kernel 753 and 256 of the 260 mix rows; the 8 chosen experts stream back to back */
            int m = p.layout == 510 || p.layout == L_HC ? 753 : p.layout == L_RAW ? 701 : p.layout; uint64_t R = p.R == 260 ? 256 : p.n > 1 ? 8*p.R : p.R; printf("%d %s blk.%d.%s %d %llu %llu\n", b/10, v, b, ord[o], m, (unsigned long long)R, (unsigned long long)p.K); left++; } }
        for (int s = 0; s < n; s++) for (uint64_t i = 0; i < S[s].g.n_tensors; i++) { const sc3_tensor_t *t = S[s].g.tensors+i; if (strncmp(t->name, "output", 6) || t->ndims < 2) continue; place p = place_of(t); if (p.R == 248320) for (int k = 0; k < 10; k++) printf("out %s output.%d %d 24832 2048\n", v, k, p.layout); else printf("out %s %s 753 %llu %llu\n", v, t->name, (unsigned long long)p.R, (unsigned long long)p.K); }
        return !left; }
    if (!strcmp(av[1], "pack") && ac > 5) { int lo = atoi(av[3]), hi = atoi(av[4]), n = ac-5; if (open_shards(n, av+5, S, 0)) return 2; 
        for (int s = 0; s < n; s++) for (uint64_t i = 0; i < S[s].g.n_tensors; i++) { const sc3_tensor_t *t = S[s].g.tensors + i; const size_t l = strlen(t->name); if ((l > 6 && !strcmp(t->name+l-6, ".scale")) || ((t->type_id == 40 || t->type_id == 43) && t->ndims > 1)) { fprintf(stderr, "REFUSE %s: NVFP4 and F8_E4M3 weight scales are not supported for Qwen4 yet\n", t->name); return 2; } }
        if (mkdir(av[2], 0755)) { fprintf(stderr, "REFUSE %s: %s\n", av[2], strerror(errno)); return 2; }
        uint64_t need = 0; for (int s = 0; s < n; s++) for (uint64_t i = 0; i < S[s].g.n_tensors; i++) { place p = place_of(S[s].g.tensors+i); int b = block_no(S[s].g.tensors[i].name); if (b < lo || b > hi || p.layout == L_HOST) continue; if (p.layout == L_BAD) { fprintf(stderr, "REFUSE no layout for %s\n", S[s].g.tensors[i].name); return 2; } if (!engine_has(p.layout)) { fprintf(stderr, "REFUSE %s: the engine has no kernel %d (%s)\n", S[s].g.tensors[i].name, p.layout, tname(S[s].g.tensors[i].type_id)); return 2; } need += p.bytes*p.n + 128; }
        struct statvfs v; statvfs(av[2], &v); if ((uint64_t)v.f_bavail*v.f_frsize < need + (10ull<<30)) { fprintf(stderr, "REFUSE: needs %.1f GB plus 10 GiB free\n", (double)need/1e9); return 2; }
        char f[4096]; snprintf(f, sizeof f, "%s/weights.bin.part", av[2]); int fd = open(f, O_CREAT|O_EXCL|O_RDWR, 0644); char f2[4096]; snprintf(f2, sizeof f2, "%s/manifest.tsv", av[2]); FILE *mf = fopen(f2, "wx"); if (fd < 0 || !mf) return 2; fprintf(mf, "name\tformat\tlayout\tK\tR\tslices\toffset\tslice_bytes\n"); uint64_t off = 0; int fail = 0;
        for (int s = 0; s < n; s++) for (uint64_t i = 0; i < S[s].g.n_tensors && !fail; i++) { const sc3_tensor_t *t = S[s].g.tensors + i; place p = place_of(t); int b = block_no(t->name); if (b < lo || b > hi || p.layout == L_HOST) continue;
            #pragma omp parallel for num_threads(4) schedule(dynamic,4)
            for (uint64_t e = 0; e < p.n; e++) { const uint8_t *src = S[s].map + t->file_offset + e*p.native; uint8_t *o = aligned_alloc(4096, (p.bytes+4095)&~4095ull); int bad = !o || bad_scale(t->type_id, src, p.native) || pack_slice(&p, src, o); for (uint64_t w = 0; !bad && w < p.bytes;) { ssize_t k = pwrite(fd, o+w, p.bytes-w, (off_t)(off+e*p.bytes+w)); if (k <= 0) bad = 1; else w += (uint64_t)k; } free(o); if (bad) {
                #pragma omp critical
                fail = 1; } }
            if (fail) { fprintf(stderr, "REFUSE %s: bad scale or write error\n", t->name); break; }
            fprintf(mf, "%s\t%s\t%s\t%llu\t%llu\t%llu\t%llu\t%llu\n", t->name, tname(t->type_id), lname(p.layout, lb), (unsigned long long)p.K, (unsigned long long)p.R, (unsigned long long)p.n, (unsigned long long)off, (unsigned long long)p.bytes); off = (off + p.n*p.bytes + 127) & ~127ull; }
        if (fail || fflush(mf) || fclose(mf) || fsync(fd) || close(fd)) return 1; snprintf(f2, sizeof f2, "%s/weights.bin", av[2]); if (rename(f, f2)) return 1; printf("packed blocks %d-%d with %s kernels: %.2f GB\n", lo, hi, g_compact ? "compact" : "fast", (double)off/1e9); return 0; }
    fprintf(stderr, "usage: see the top of sc3_quasar_main.c\n"); return 2;
}
