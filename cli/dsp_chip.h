#ifndef DSP_CHIP_H
#define DSP_CHIP_H
/* Which NPU is this, and which library fits it? Asked before anything is loaded. The library lies beside the program as libsc3session-vNN.so, NN the Hexagon version it is built for.
 * If the driver does not answer, nothing is refused here: v81 is taken, as before there was this question.
 * HEXED_TEST_DSP="73:4:8" (version:vector units:MB of fast memory) stands in for the answer, for tests. Include after remote.h. */
#include <errno.h>
#include <limits.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/wait.h>
#include <unistd.h>
#include "npu_links.h"
#pragma weak remote_handle_control
struct dsp_chip { int version; unsigned units, fast_mb; int asked, full; }; /* asked: the driver answered; full: not asked, because no safe connection was free */
#define DSP_CHIP_FULL "every safe connection to the NPU is taken by other programs. The next one has no memory protection, and using it can stop the whole device, so it is not used. What helps: closing another hexed, or on Armada: sudo systemctl stop vela-npu (the FSR 4 upscaler)"
static inline const char *dsp_chip_name(int v) {
    return v == 81 ? "Snapdragon X2" : v == 79 ? "Snapdragon 8 Elite" : v == 75 ? "Snapdragon 8 Gen 3" : v == 73 ? "Snapdragon X, first generation, or 8 Gen 2" : "a chip this program does not know";
}
static inline struct dsp_chip dsp_chip_ask(void) {
    struct dsp_chip c = { 81, 8, 8, 0, 0 }; const char *t = getenv("HEXED_TEST_DSP"); if (t && sscanf(t, "%d:%u:%u", &c.version, &c.units, &c.fast_mb) == 3) { c.asked = 1; return c; }
    /* asking takes a connection too. An Odin 3 Portal went down when it was asked while all eight safe ones were taken (2026-12-27: four of a run, three of FSR 4, one of cdsprpcd) */
    { int safe; const char *root = getenv("HEXED_TEST_LINKS_ROOT"), *proc = getenv("HEXED_TEST_LINKS_PROC"); if (nl_unsafe(root ? root : NL_ROOT, &safe) && nl_taken(proc ? proc : "/proc") >= safe) { c.full = 1; return c; } }
    if (!remote_handle_control) return c;
    uint32_t v[4]; static const uint32_t what[4] = { ARCH_VER, HVX_SUPPORT_128B, VTCM_PAGE, VTCM_COUNT };
    for (int i = 0; i < 4; i++) { struct remote_dsp_capability q = { CDSP_DOMAIN_ID, what[i], 0 }; if (remote_handle_control(DSPRPC_GET_DSP_INFO, &q, sizeof q)) return c; v[i] = q.capability; }
    const uint32_t a = v[0] & 0xffu; if (!a) return c; /* 0x8081: v81, written in decimal digits */
    c.version = (int)((a >> 4) * 10u + (a & 15u)); c.units = v[1]; c.fast_mb = (unsigned)(((uint64_t)v[2] * v[3]) >> 20); c.asked = 1; return c;
}
/* The version in a library's name; 81 if there is none. */
static inline int dsp_library_version(const char *so) { const char *b = strrchr(so, '/'); int v = 0, n = 0; b = strstr(b ? b + 1 : so, "-v"); return b && sscanf(b, "-v%d.so%n", &v, &n) == 1 && n && !b[n] ? v : 81; }
/* path: the library given on the command line, or NULL: then the one beside the program is written to out. big: a Qwen4 model; its steps are laid out for eight threads.
 * 0, or -1 with a sentence for the user. *version: the one the library is built for; kernels are chosen by it. */
static inline int dsp_library(const char *named, int big, char out[PATH_MAX], int *version, char *err, size_t cap) {
    const struct dsp_chip c = dsp_chip_ask(); char at[PATH_MAX], who[160]; snprintf(who, sizeof who, "the NPU of this machine is a Hexagon v%d (%s)", c.version, dsp_chip_name(c.version));
    if (c.full) { snprintf(err, cap, "%s", DSP_CHIP_FULL); return -1; }
    if (named) { if (snprintf(out, PATH_MAX, "%s", named) >= PATH_MAX) { snprintf(err, cap, "path too long"); return -1; } *version = dsp_library_version(named); } /* another version than the chip's: the user's own choice, for tests */
    else {
        const ssize_t k = readlink("/proc/self/exe", at, sizeof at - 40); if (k <= 0) { snprintf(err, cap, "cannot find the folder of this program"); return -1; }
        at[k] = 0; char *base = strrchr(at, '/') + 1; char have[80] = ""; static const int known[] = { 81, 79, 73 }; int fits = 0;
        for (size_t i = 0; i < sizeof known / sizeof *known; i++) { snprintf(base, 40, "libsc3session-v%d.so", known[i]); if (access(at, R_OK)) continue; if (known[i] == c.version) fits = 1; snprintf(have + strlen(have), sizeof have - strlen(have), "%sv%d", have[0] ? ", " : "", known[i]); }
        if (!fits) { snprintf(err, cap, "%s; this build has %s%s", who, have[0] ? "libraries only for " : "no library for any", have[0] ? have : ""); return -1; }
        snprintf(base, 40, "libsc3session-v%d.so", c.version); snprintf(out, PATH_MAX, "%s", at); *version = c.version;
    }
    if (*version > c.version) { snprintf(err, cap, "%s; it cannot run a library for v%d", who, *version); return -1; }
    if (big && *version < 79) { snprintf(err, cap, "%s; Qwen4 models need v79 or newer with six vector units. Smaller models such as Qwen3-1.7B may run", who); return -1; }
    const unsigned need = *version < 79 ? 4u : *version < 81 ? 6u : 8u; /* v79: dsp/sc3_twin.h */
    if (c.units < need || c.fast_mb < 8u) { snprintf(err, cap, "%s with %u vector units and %u MB of fast memory; this library needs %u and 8 MB", who, c.units, c.fast_mb, need); return -1; }
    return 0;
}
/* The program and the library must agree on the work areas, and those differ between chips. So a package holds a program of its own for every further chip: vNN/hexed-engine with vNN/libsc3session-vNN.so
 * beside this one. Call it first thing: goes over to that program if the NPU is such a one, also if its library lies beside this program: there it is left over from a package before v0.1.0-pre.3 and does not fit. A child asks the driver, because asking can keep a connection to the NPU open. */
static inline void dsp_engine_other(int argc, char **argv) {
    static const int known[] = { 79, 73 }; char at[PATH_MAX]; const ssize_t k = readlink("/proc/self/exe", at, sizeof at - 60); int some = 0, v = 0; if (k <= 0) return;
    at[k] = 0; char *base = strrchr(at, '/') + 1; for (int i = 1; i < argc; i++) if (!strncmp(argv[i], "--engine", 8)) return; /* the user's own choice of a library */
    for (size_t i = 0; i < sizeof known / sizeof *known; i++) { snprintf(base, 40, "v%d/hexed-engine", known[i]); if (!access(at, X_OK)) some = 1; }
    if (!some) return;
    const pid_t p = fork(); if (p < 0) return;
    if (!p) { const struct dsp_chip c = dsp_chip_ask(); _exit(c.full ? 255 : c.asked && c.version > 0 && c.version < 255 ? c.version : 0); }
    int st = 0; while (waitpid(p, &st, 0) < 0) if (errno != EINTR) return;
    if (!WIFEXITED(st) || !(v = WEXITSTATUS(st))) return;
    if (v == 255) { fprintf(stderr, "hexed: %s\n", DSP_CHIP_FULL); exit(1); } /* which program fits is not known, so none goes on */
    snprintf(base, 40, "v%d/hexed-engine", v); if (!access(at, X_OK)) execv(at, argv);
}
/* The same for what only plans or writes a file (--check, --repack): kernels and room depend on the NPU, too, but nothing here needs a connection to it. So the machine's device tree is asked.
 * write: a file for this NPU is made, so an unnamed one is asked for its version after all; a mere question is then answered by this program's own rules, as before 2026-12-30. */
static inline int dsp_chip_named(void) { /* 0: not known */
    static const struct { const char *soc; int version; } known[] = { { "qcom,glymur", 81 }, { "qcom,sm8750", 79 }, { "qcom,sm8650", 75 }, { "qcom,sm8550", 73 }, { "qcom,x1e80100", 73 }, { "qcom,x1p42100", 73 } };
    struct dsp_chip c = { 0 }; const char *t = getenv("HEXED_TEST_DSP"); if (t && sscanf(t, "%d:%u:%u", &c.version, &c.units, &c.fast_mb) == 3) return c.version;
    t = getenv("HEXED_TEST_TREE"); FILE *f = fopen(t ? t : "/proc/device-tree/compatible", "r"); if (!f) return 0;
    char b[1024]; const size_t n = fread(b, 1, sizeof b - 1, f); fclose(f); b[n] = 0; /* names, a zero behind each */
    for (size_t at = 0; at < n; at += strlen(b + at) + 1) for (size_t i = 0; i < sizeof known / sizeof *known; i++) if (!strcmp(b + at, known[i].soc)) return known[i].version;
    return 0;
}
static inline void dsp_engine_named(int argc, char **argv, int write) {
    const int v = dsp_chip_named(); char at[PATH_MAX]; if (!v) { if (write) dsp_engine_other(argc, argv); return; }
    for (int i = 1; i < argc; i++) if (!strncmp(argv[i], "--engine", 8)) return;
    const ssize_t k = readlink("/proc/self/exe", at, sizeof at - 60); if (k <= 0) return;
    at[k] = 0; snprintf(strrchr(at, '/') + 1, 40, "v%d/hexed-engine", v); if (!access(at, X_OK)) execv(at, argv);
}
/* What --npu prints: enough to see on a new machine whether the NPU answers and what it has. 0 if a Qwen4 model may run. */
static inline int dsp_chip_print(void) {
    const struct dsp_chip c = dsp_chip_ask(); char so[PATH_MAX], err[400]; int v = 0; const int rc = dsp_library(NULL, 1, so, &v, err, sizeof err);
    if (c.full) { printf("NPU: not asked: %s\n", DSP_CHIP_FULL); return 1; }
    if (c.asked) printf("NPU: Hexagon v%d (%s), %u vector units, %u MB of fast memory\n", c.version, dsp_chip_name(c.version), c.units, c.fast_mb);
    else printf("NPU: the driver did not answer (is there a /dev/fastrpc-cdsp, and may you open it?); a Hexagon v81 is assumed\n");
    if (rc) printf("Qwen4 models: no: %s\n", err); else printf("Qwen4 models: may run, with %s\n", so);
    return rc || !c.asked;
}
#endif
