/* S-C2 margin probe (host-only, R1 evidence): fp32-oracle top-1/top-2
 * logit margins on the fixed teacher-forced sequence, so the 702
 * pos15 argmax exception (harness rc=1) is evidenced in committed
 * logs, not prose. Build: NL=2 (synth2). Usage: sc2_margin_probe synth2.gguf */
#define _POSIX_C_SOURCE 200809L
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include "cpu_ref.h"
static const int SEQ_TOKENS[] = { 11, 257, 3, 1024, 42, 1999, 7, 512, 100, 800, 1500, 63, 2048, 17, 1234, 890 };
int main(int argc, char **argv) {
    if (argc < 2) { fprintf(stderr, "usage: %s <synth2.gguf>\n", argv[0]); return 2; }
    gguf_model_t gm; char err[256] = {0};
    if (gguf_load(argv[1], &gm)) { fprintf(stderr, "load fail\n"); return 1; }
    sliceb_weights_t W; if (sliceb_weights_from_gguf(&gm, &W, err, sizeof err)) { fprintf(stderr, "bind %s\n", err); return 1; }
    cpu_ref_model_t ref; if (cpu_ref_init(&ref, &W, 0)) return 1;
    for (int pos = 0; pos < 16; pos++) {
        cpu_ref_step(&ref, SEQ_TOKENS[pos], pos);
        int idx[3] = {-1,-1,-1}; float vals[3] = {-1e30f,-1e30f,-1e30f};
        for (int i = 0; i < 2112; i++) {
            float v = ref.logits[i];
            if (v > vals[0]) { vals[2]=vals[1]; idx[2]=idx[1]; vals[1]=vals[0]; idx[1]=idx[0]; vals[0]=v; idx[0]=i; }
            else if (v > vals[1]) { vals[2]=vals[1]; idx[2]=idx[1]; vals[1]=v; idx[1]=i; }
            else if (v > vals[2]) { vals[2]=v; idx[2]=i; }
        }
        printf("pos=%d top1=%d %.9g top2=%d %.9g margin=%.9g top3=%d %.9g\n", pos, idx[0], vals[0], idx[1], vals[1], vals[0]-vals[1], idx[2], vals[2]);
    }
    printf("MARGIN_RESULT probe=fp32-oracle NL2 (pos15 line above evidences the 702 rc=1 near-tie exception)\n");
    cpu_ref_free(&ref);
    return 0;
}
