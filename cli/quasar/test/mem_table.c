/* mem_table.c: what a Qwen4 model's weights take in the file and in memory, by kind of tensor and format, from the loader's own list (sc3_quasar_load.h). For docs/memory.md.
 * mem_table MODEL COMPACT(0|1) DSP(81|79); build and run: mem_table.sh */
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include "sc3_quasar_load.h"
#include "sc3_gguf_set.h"
#include "he_plan.h"
static struct kind { char k[80]; uint32_t type; int mode, n; uint64_t file, mem, wgt; } T[400]; static int n_t;
static int more(const void *a, const void *b) { const struct kind *x = a, *y = b; const int64_t d = (int64_t)(y->mem - y->file) - (int64_t)(x->mem - x->file); return d > 0 ? 1 : d < 0 ? -1 : strcmp(x->k, y->k); }
int main(int argc, char **argv) {
    static struct sc3_ql_ent q[1024]; static struct sc3_gset gs; char e[600]; if (argc < 4) return 2;
    sc3_ql_dsp(atoi(argv[3])); if (sc3_ql_open(argv[1], atoi(argv[2]), e, sizeof e) || sc3_gset_open(&gs, argv[1], 0, e, sizeof e)) { fprintf(stderr, "%s\n", e); return 1; }
    uint64_t f = 0, m = 0, host = 0, one = 0;
    for (int b = -1; b < HP_LAYERS; b++) {
        const int n = sc3_ql_list(b, b, q, 1024, e, sizeof e); if (n < 0) { fprintf(stderr, "%s\n", e); return 1; }
        for (int i = 0; i < n; i++) { const sc3_tensor_t *t = NULL; for (uint64_t j = 0; j < gs.g.n_tensors; j++) if (!strcmp(gs.g.tensors[j].name, q[i].name)) t = gs.g.tensors + j;
            const char *k = q[i].name; if (b >= 0) k = strchr(k + 4, '.') + 1; int r = 0; while (r < n_t && (strcmp(T[r].k, k) || T[r].type != t->type_id || T[r].mode != q[i].mode)) r++;
            if (r == n_t) { n_t++; strcpy(T[r].k, k); T[r].type = t->type_id; T[r].mode = q[i].mode; } T[r].n++; T[r].file += t->nbytes; T[r].mem += q[i].n * q[i].bytes; T[r].wgt += t->elems; f += t->nbytes; m += q[i].n * q[i].bytes; if (q[i].n == 1) one += q[i].bytes; } }
    for (uint64_t j = 0; j < gs.g.n_tensors; j++) if (strstr(gs.g.tensors[j].name, "token_embd")) host += gs.g.tensors[j].nbytes;
    qsort(T, (size_t)n_t, sizeof *T, more); printf("kind\ttype\tkernel\ttensors\tfile MB\tmemory MB\tmore MB\tbytes per 256 weights in memory\n");
    for (int r = 0; r < n_t; r++) printf("%s\t%u\t%d\t%d\t%.2f\t%.2f\t%.2f\t%.1f\n", T[r].k, T[r].type, T[r].mode, T[r].n, (double)T[r].file / 1e6, (double)T[r].mem / 1e6, ((double)T[r].mem - (double)T[r].file) / 1e6, 256.0 * (double)T[r].mem / (double)T[r].wgt);
    printf("SUM file %.3f GB, memory %.3f GB (all but the experts %.3f), rows on the SSD %.3f GB\n", (double)f / 1e9, (double)m / 1e9, (double)one / 1e9, (double)host / 1e9); return 0;
}
