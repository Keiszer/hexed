/* hexrun - one command for every model this engine can run. It reads the GGUF, decides which parts of the engine the model needs,
 * and starts the program with that layer sequence. Both programs use the same DSP library, next to this file. */
#define _GNU_SOURCE 1
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <unistd.h>
#include <limits.h>
#include "model_info.h"
#include "../candidate/engine/sc2/sc3_power.h"
static int refuse(const char *f, const char *a) { fputs("hexrun: ", stderr); fprintf(stderr, f, a); fputc('\n', stderr); return 2; }
static int help(void) {
    puts("hexrun - run a GGUF on the Hexagon DSP\n\n"
         "  hexrun --model M --describe               show what the model needs and whether this engine has it\n"
         "  hexrun --model M (--prompt TEXT | --prompt-file F | --prompt-ids 1,2,3) [options]\n"
         "  hexrun --model M --help                   all options for that model\n\n"
         "The model's settings and tensors decide the rest: layer sequence, kernels, attention cache, extended memory and number of DSP sessions.\n"
         "Quasar also needs --table F, its engram table.\n\n"
         "For every model: --power-mode P or the environment variable " SC3_POWER_ENV " sets the DSP's clock and voltage:\n  " SC3_POWER_HELP "\n\nExit codes: 0 done, 1 engine failure, 2 refused, 3 this engine lacks a part the model needs, 4 unclean DSP shutdown, 130 interrupted.");
    return fflush(stdout) ? 1 : 0;
}
int main(int c, char **v) {
    const char *model = NULL; int describe = 0, want_help = 0, dry = 0, at = 0;
    for (int i = 1; i < c; i++) {
        if (!strcmp(v[i], "--model") || !strcmp(v[i], "--gguf")) { if (model) return refuse("%s is given twice", v[i]); if (i + 1 >= c) return refuse("%s takes a file", v[i]); at = i; model = v[++i]; }
        else if (!strcmp(v[i], "--describe")) describe = 1; else if (!strcmp(v[i], "--help")) want_help = 1; else if (!strcmp(v[i], "--show-command")) dry = 1;
        /* the value of any other option is not ours to read: "--prompt --help" is a prompt */
        else if (!strncmp(v[i], "--", 2)) { static const char *const flag[] = {"--chat", "--compact", "--ignore-eos", "--no-think", "--quiet", "--show-ids", "--show-prompt", "--show-special", "--tokenize", "--profile"}; int f = 0; for (size_t k = 0; k < sizeof flag / sizeof *flag; k++) f |= !strcmp(v[i], flag[k]); if (!f) i++; }
    }
    if (!model) return want_help ? help() : refuse("%s is required (see --help)", "--model");
    static struct model_info m; char err[4400]; if (mi_read(model, &m, err, sizeof err)) return refuse("--model: %s", err);
    if (describe) { mi_print(&m, stdout); return fflush(stdout) ? 1 : m.run ? 0 : 3; }
    if (!m.run) { mi_print(&m, stderr); return 3; }
    char self[PATH_MAX], prog[PATH_MAX + 32], plan[PATH_MAX + 32], act[PATH_MAX + 64]; const ssize_t k = readlink("/proc/self/exe", self, sizeof self - 1); if (k <= 0) return refuse("cannot find %s", "its own folder"); self[k] = 0; *strrchr(self, '/') = 0;
    const int q3 = m.run == MI_QWEN3; snprintf(prog, sizeof prog, "%s/%s", self, q3 ? "host_engine-q8" : "quasar_gen");
    char **a = calloc((size_t)c + 8, sizeof *a); if (!a) return refuse("%s", "out of memory"); int n = 0; a[n++] = prog;
    for (int i = 1; i < c; i++) { if (i == at) { a[n++] = q3 ? "--gguf" : "--model"; continue; } if (i != at + 1 && !strcmp(v[i], "--show-command")) continue; a[n++] = v[i]; }
    if (q3 && !want_help) { snprintf(plan, sizeof plan, "%s/setup-qwen3-1.7b", self); snprintf(act, sizeof act, "%s/A1.actf32.bin", plan); a[n++] = "--plan-dir"; a[n++] = plan; a[n++] = "--a1act"; a[n++] = act; }
    if (dry) { for (int i = 0; i < n; i++) puts(a[i]); return fflush(stdout) ? 1 : 0; }
    execv(prog, a); return refuse("cannot start %s", prog);
}
