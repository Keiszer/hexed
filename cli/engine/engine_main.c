/* engine_main.c: the start of hexed-engine, hexed's one engine program for every model. It reads the head of the model file and hands over to the driver that can run its layers:
 *   ../quasar/quasar_gen.c   layers with GDN, experts, hyper-connections and an engram table, written out step by step, with drafting and several conversations. mi_read() knows them by their tensors (MI_QWEN4), not by a name
 *   ../steps/steps_gen.c     every other model: its layers as a list of steps, or the reason why they cannot be one
 * Each driver has a main() of its own, renamed in its object (../quasar/build-quasar.sh); all its other names stay inside. One of them runs in a process, never both. hexed draws the same line (../hexed/engine_ask.cpp). */
#include <stdio.h>
#include <string.h>
#include "../model_info.h"
int quasar_main(int argc, char **argv);
int steps_main(int argc, char **argv);
int main(int argc, char **argv) {
    static struct model_info m; char err[4400]; const char *model = NULL; int check = 0;
    if (argc > 1 && argv[1][0] != '-') return steps_main(argc, argv); /* started by the general loader itself, for one part of a model: these arguments are its own */
    for (int i = 1; i < argc; i++) if (!strcmp(argv[i], "--check")) check = 1; else if (!strcmp(argv[i], "--model") && i + 1 < argc) model = argv[++i];
    if (!model) return quasar_main(argc, argv); /* --npu, --help, or started by hand */
    if (mi_read(model, &m, err, sizeof err) || m.run != MI_QWEN4) return steps_main(argc, argv); /* also a file that cannot be read: the loader says why */
    if (check) { puts("runs"); return 0; }
    return quasar_main(argc, argv);
}
