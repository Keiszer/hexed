/* Two full-size sessions that take turns: the first half of the layers in this process, the second half and the output layer in a child.
 *   1. both sessions are set up and stay loaded; each runs all of sc3_quasar_dev_main while the other waits
 *   2. 12 tokens through the first half, then the same 12 through the second half and the output layer (scores against the reference)
 *   3. the same tokens again, changing session after every token: outputs and saved state byte for byte
 *   4. timing of whole tokens
 * usage: <so> <out dir> <pack 1> <ref 1> <embedding file> <pack 2> <ref 2> <head pack> <head ref>. The second half prints to <out dir>/second.log */
#define QUASAR_MAIN quasar_main
#include "sc3_quasar_dev_main.c"
#include <sys/mman.h>
#include <sys/wait.h>
#include <sched.h>
#include <signal.h>
#include <stdatomic.h>
enum { PTM = 12, NTOKM = 64 };
static int PT = PTM, NTOK = NTOKM; /* QUASAR_PT, QUASAR_NT: fewer tokens, CPU stand-in only */
static struct shared { atomic_int step; float solo[PTM][8192], res[8192]; double a_dsp, a_take, a_give; } *sh;
static int second; static pid_t other; static const char *sh_head_ref;
/* wait until the other process has reached a step; it must be alive */
static void upto(int n, int spin) {
    const double t0 = us(); double seen = t0;
    while (atomic_load(&sh->step) < n) {
        if (spin) sched_yield(); else nanosleep(&(struct timespec){ 0, 500000 }, NULL);
        const double t = us(); if (t - seen < 1e5) continue; seen = t;
        if ((second ? getppid() != other : waitpid(other, NULL, WNOHANG) != 0) || t - t0 > 600e6) { printf("QUASAR_FAIL the other session stopped before step %d\nQUASAR_OVERALL=FAIL\n", n); fflush(stdout); if (!second) kill(other, SIGTERM); _exit(1); }
    }
}
static void ready(void) { if (!second) { atomic_store(&sh->step, 1); upto(2, 0); } else { atomic_store(&sh->step, 2); upto(3, 0); } }
static int chain1(uint32_t t, float *res, struct sc3_rsp *r) { emb_in(t); return packet(SC3_OP_QWEN4_CHAIN, 0, t, (uint32_t)NL | (second ? SC3_CHAIN_HEAD : 0u), r); }
static void last(const uint8_t *zero) {
    struct sc3_rsp r; uint8_t *b = S.b[3]; float *res = (float *)(b + SC3_HC_RES_OFF(H)), *lg = second ? (float *)(b + SC3_HEAD_LOGITS_OFF(H)) : NULL; const size_t lb = (size_t)VOC * 4u;
    uint8_t *end = malloc(S.sz[2]); float *keep = malloc((size_t)PTM * (second ? lb : 32768u)); uint32_t top[PTM]; int bad = 0;
    atomic_store(&sh->step, second ? 4 : 3); upto(4, 0); if (second) upto(5, 0);
    if (getenv("QUASAR_NT")) NTOK = atoi(getenv("QUASAR_NT"));
    if (getenv("QUASAR_PT")) PT = atoi(getenv("QUASAR_PT"));
    if (NTOK < 1 || NTOK > NTOKM || PT < 1 || PT > PTM || (uint32_t)PT > ref_t) { QFAIL("token counts"); return; }
    /* 2 */
    sync_state(); memcpy(S.b[2], zero, S.sz[2]);
    const int hf = second ? open(sh_head_ref, O_RDONLY) : -1; float *hr = malloc(8192 + lb); double wy = 0; int tops = 0;
    for (uint32_t t = 0; t < (uint32_t)PT; t++) { memcpy(res, second ? sh->solo[t] : rec(t, 0, 0), 32768); if (chain1(t, res, &r)) QFAIL("half %d token %u status %d aux %u layer %u", second + 1, t, r.status, r.aux, r.argmax);
        if (!second) { memcpy(sh->solo[t], res, 32768); const double e = rerr(res, rec(t, NL - 1, 1) + 8192 + 2048 + 4 + 2048, 8192); if (!(e <= wy)) wy = e; continue; }
        memcpy(keep + (size_t)t * VOC, lg, lb); top[t] = r.argmax; fwrite(lg, 1, lb, fout); rd(hf, hr, 8192 + lb, 16 + (off_t)(t * (8192 + lb))); const double e = rerr(lg, hr + 2048, (int)VOC); if (!(e <= wy)) wy = e; printf("WHOLE token %u scores %.1e residual %.1e top %u reference %u\n", t, e, rerr(res, rec(t, NL - 1, 1) + 8192 + 2048 + 4 + 2048, 8192), r.argmax, first_top(hr + 2048)); tops += r.argmax == first_top(hr + 2048); }
    if (!second) { fwrite(sh->solo, 1, sizeof sh->solo, fout); printf("WHOLE after %d layers, worst of %d tokens: residual %.1e\n", NL, PT, wy); }
    else { close(hf); printf("WHOLE after all layers, worst of %d tokens: scores %.1e, top token matches %d/%d\n", PT, wy, tops, PT); }
    /* Not an accuracy limit: moving the exact reference's own input by 1e-7 moves its scores by 1e-2 to 1e-1 (rounding steps and
     * near-tied experts, sim-test/nudge.py). Accuracy is checked per stage; this catches only a wrong layer or a lost hand-over. */
    if (!(wy < 0.5) || (second && 2 * tops < PT)) QFAIL("whole-model error %.2e, top tokens %d/%d", wy, tops, PT);
    sync_state(); memcpy(end, S.b[2], S.sz[2]); memcpy(S.b[2], zero, S.sz[2]);
    if (!second) { atomic_store(&sh->step, 5); upto(6, 0); } else { atomic_store(&sh->step, 6); }
    /* 3 and 4: steps 7, 9, 11... the second half may run; 8, 10, 12... the first */
    static double d[2][NTOKM], h[NTOKM], take[2][NTOKM], give[2][NTOKM];
    for (uint32_t t = 0; t < (uint32_t)PT + NTOK; t++) {
        const int i = (int)t - PT;
        if (!second) { const double t0 = us(); if (t < (uint32_t)PT) memcpy(res, rec(t, 0, 0), 32768); else input(res, 500u + t);
            if (chain1(t, res, &r)) QFAIL("turns: half 1 token %u status %d aux %u", t, r.status, r.aux);
            if (t < (uint32_t)PT && memcmp(res, sh->solo[t], 32768)) bad++;
            memcpy(sh->res, res, 32768); sh->a_dsp = last_dsp; sh->a_take = (double)r.reserved[1] / 19.2; sh->a_give = (double)r.reserved[2] / 19.2;
            atomic_store(&sh->step, 7 + 2 * (int)t); upto(8 + 2 * (int)t, 1); if (i >= 0) h[i] = us() - t0;
            if (t == (uint32_t)PT - 1u) { sync_state(); if (memcmp(end, S.b[2], S.sz[2])) QFAIL("half 1: saved state differs when taking turns"); }
        } else { upto(7 + 2 * (int)t, 1); memcpy(res, sh->res, 32768);
            if (chain1(t, res, &r)) QFAIL("turns: half 2 token %u status %d aux %u", t, r.status, r.aux);
            if (t < (uint32_t)PT && (memcmp(keep + (size_t)t * VOC, lg, lb) || top[t] != r.argmax)) bad++;
            if (i >= 0) { d[0][i] = sh->a_dsp; d[1][i] = last_dsp; take[0][i] = sh->a_take; give[0][i] = sh->a_give; take[1][i] = (double)r.reserved[1] / 19.2; give[1][i] = (double)r.reserved[2] / 19.2; }
            if (t == (uint32_t)PT - 1u) { sync_state(); if (memcmp(end, S.b[2], S.sz[2])) QFAIL("half 2: saved state differs when taking turns"); }
            atomic_store(&sh->step, 8 + 2 * (int)t); } }
    if (bad) QFAIL("half %d: %d of %d outputs differ when taking turns", second + 1, bad, PT);
    printf("TURNS half %d x %d tokens, taking turns vs not: outputs differ %d\n", second + 1, PT, bad);
#define MED(v) (qsort(v, NTOK, 8, cmpd), (v)[NTOK / 2])
    if (!second) printf("TIMING whole token n=%d host_med=%.1f host_min=%.1f us\n", NTOK, MED(h), h[0]);
    else { static double tot[NTOKM]; for (int i = 0; i < NTOK; i++) tot[i] = d[0][i] + d[1][i]; printf("TIMING whole token n=%d dsp_med=%.1f dsp_min=%.1f us\n", NTOK, MED(tot), tot[0]);
        for (int k = 0; k < 2; k++) printf("TIMING half %d in turns dsp_med=%.1f dsp_min=%.1f | on-chip memory: get med=%.1f max=%.1f, give back med=%.1f max=%.1f us\n", k + 1, MED(d[k]), d[k][0], MED(take[k]), take[k][NTOK-1], MED(give[k]), give[k][NTOK-1]); }
    free(end); free(keep); free(hr);
}
int main(int argc, char **argv) {
    if (argc != 10) { fprintf(stderr, "usage: %s <so> <out dir> <pack 1> <ref 1> <embedding file> <pack 2> <ref 2> <head pack> <head ref>\n", argv[0]); return 2; }
    setenv("EXT", "1", 1); static char o1[1100], o2[1100], lg[1100]; snprintf(o1, sizeof o1, "%s/first", argv[2]); snprintf(o2, sizeof o2, "%s/second", argv[2]); snprintf(lg, sizeof lg, "%s/second.log", argv[2]);
    if (mkdir(o1, 0755) || mkdir(o2, 0755)) { fprintf(stderr, "output folders exist\n"); return 2; }
    uint64_t need = 3ull << 30, avail = 0; const char *w[3] = { argv[3], argv[6], argv[8] }; for (int i = 0; i < 3; i++) { char p[1100]; struct stat sb; snprintf(p, sizeof p, "%s/weights.bin", w[i]); if (stat(p, &sb)) return 2; need += (uint64_t)sb.st_size; }
    FILE *m = fopen("/proc/meminfo", "r"); char ln[128]; while (m && fgets(ln, sizeof ln, m)) if (!strncmp(ln, "MemAvailable:", 13)) avail = strtoull(ln + 13, NULL, 10) << 10; if (m) fclose(m);
    printf("MEMORY needed with 3 GiB spare %.1f GB, available %.1f GB\n", (double)need / 1e9, (double)avail / 1e9); if (avail < need) { printf("QUASAR_OVERALL=FAIL not enough memory\n"); return 1; } fflush(stdout);
    sh = mmap(NULL, sizeof *sh, PROT_READ | PROT_WRITE, MAP_SHARED | MAP_ANONYMOUS, -1, 0); if (sh == MAP_FAILED) return 2;
    hook_ready = ready; hook_last = last; const pid_t me = getpid(), k = fork(); if (k < 0) return 2; second = k == 0; other = second ? me : k; /* before anything touches the DSP */
    if (second) { if (!freopen(lg, "w", stdout)) _exit(2); upto(1, 0); sh_head_ref = argv[9]; char *a[] = { argv[0], argv[1], argv[6], argv[7], o2, argv[8], argv[9], NULL }; const int rc = quasar_main(7, a); fflush(stdout); _exit(rc); }
    char *a[] = { argv[0], argv[1], argv[3], argv[4], o1, argv[5], NULL }; int rc = quasar_main(6, a), st = 0; fflush(stdout);
    if (rc) kill(other, SIGTERM); /* it may be waiting for a session that never started */
    if (waitpid(other, &st, 0) != other || !WIFEXITED(st) || WEXITSTATUS(st)) rc = 1;
    printf("PAIR_OVERALL=%s\n", rc ? "FAIL" : "PASS"); return rc;
}
