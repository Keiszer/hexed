/* npu_links_test.c: nl_unsafe on made-up device folders. gcc -Icli cli/test/npu_links_test.c -o t && ./t FOLDER (new, empty) */
#include "npu_links.h"
#include <sys/stat.h>
static char root[300]; static int bad, done;
static void dev(const char *bus, int id, int bound, int safe) { char p[600], q[700]; snprintf(p, sizeof p, "%s/%s:fastrpc:compute-cb@%d", root, bus, id); mkdir(p, 0700); snprintf(q, sizeof q, "%s/driver", p); unlink(q); if (bound && symlink("x", q)) bad++; snprintf(q, sizeof q, "%s/iommu_group", p); unlink(q); if (safe && symlink("x", q)) bad++; }
static void is(const char *what, const char *want, int n) { int b; const char *g = nl_unsafe(root, &b); done++; if ((want ? !g || !strstr(g, want) : g != NULL) || (want && b != n)) { bad++; printf("FAIL %s: %s\n", what, g ? g : "nothing"); } }
int main(int c, char **v) {
    if (c < 2) return 2;
    const char *A = "6800000.remoteproc:glink-edge", *C = "32300000.remoteproc:glink-edge"; snprintf(root, sizeof root, "%s/none", v[1]); is("no such folder", NULL, 0); snprintf(root, sizeof root, "%s", v[1]); is("no NPU", NULL, 0);
    for (int i = 3; i < 9; i++) dev(A, i, 1, 1);
    for (int i = 1; i < 9; i++) dev(C, i, 1, 1);
    is("all protected", NULL, 0); dev(C, 12, 1, 0); dev(C, 13, 1, 1); dev(C, 14, 1, 0); is("as on the Odin", "@12", 8); /* sm8750.dtsi, Linux 7.2 */
    dev(C, 12, 0, 0); is("without a driver: never given out", NULL, 0); dev(C, 12, 1, 1); is("only 14", "@14", 10); dev(C, 14, 1, 1); is("mended", NULL, 0);
    for (int i = 1; i < 9; i++) dev(C, i, 1, 0);
    dev(C, 12, 1, 0); dev(C, 13, 1, 0); dev(C, 14, 1, 0); is("none protected on one NPU", NULL, 0); dev(A, 5, 1, 0); is("on the other NPU", "6800000", 2); { char p[600]; const struct { int pid; const char *comm, *link; } w[] = { { 11, "cdsprpcd", NULL }, { 12, "fsr4npud", NULL }, { 13, "other", "/dev/fastrpc-cdsp" }, { 14, "adsp", "/dev/fastrpc-adsp" }, { 15, "shell", NULL } };
        snprintf(p, sizeof p, "%s/proc", v[1]); mkdir(p, 0700); for (int i = 0; i < 5; i++) { snprintf(p, sizeof p, "%s/proc/%d", v[1], w[i].pid); mkdir(p, 0700); snprintf(p, sizeof p, "%s/proc/%d/comm", v[1], w[i].pid); FILE *f = fopen(p, "w"); if (f) { fprintf(f, "%s\n", w[i].comm); fclose(f); }
            if (w[i].link) { snprintf(p, sizeof p, "%s/proc/%d/fd", v[1], w[i].pid); mkdir(p, 0700); snprintf(p, sizeof p, "%s/proc/%d/fd/7", v[1], w[i].pid); if (symlink(w[i].link, p)) bad++; } }
        snprintf(p, sizeof p, "%s/proc", v[1]); done++; if (nl_taken(p) != 5) { bad++; printf("FAIL taken: %d\n", nl_taken(p)); } }
    printf("npu links: %d of %d checks pass\n", done - bad, done); return bad != 0;
}
