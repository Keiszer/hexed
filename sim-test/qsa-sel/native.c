/* native.c LAYER N: the engine's plain C indexer (sc3_qwen4_indexer.c), position after position, on the inputs llama.cpp gave that layer
 * (x-LAYER.bin, weights w-LAYER.bin, rope.bin). eng-LAYER.bin: per position the count of chosen rows, then the rows; sc-LAYER.bin: from 2051 on, the pool scores. */
#include <stdio.h>
#include <stdlib.h>
#include "sc3_qwen4_indexer.h"
#define CAP 4096u
static uint16_t wq[512 * 2048], wk[128 * 2048], raw[CAP * 128], pools[CAP / 4 * 128]; static float qn[128], kn[128], rope[CAP * 64], x[2048], q[512], sc[CAP / 4]; static uint32_t meta[CAP * 2], sel[2112]; static struct sc3_qsa_state st;
int main(int ac, char **av) {
    if (ac != 3) return 2;
    const int l = atoi(av[1]); const uint32_t count = atoi(av[2]); char p[64]; if (count > CAP) return 2;
    snprintf(p, sizeof p, "w-%d.bin", l); FILE *f = fopen(p, "rb"); if (!f || fread(wq, 2, 512 * 2048, f) != 512 * 2048 || fread(wk, 2, 128 * 2048, f) != 128 * 2048 || fread(qn, 4, 128, f) != 128 || fread(kn, 4, 128, f) != 128) return 3; fclose(f);
    f = fopen("rope.bin", "rb"); if (!f || fread(rope, 256, count, f) != count) return 3; fclose(f);
    snprintf(p, sizeof p, "x-%d.bin", l); FILE *fx = fopen(p, "rb"); snprintf(p, sizeof p, "eng-%d.bin", l); FILE *fo = fopen(p, "wb"); snprintf(p, sizeof p, "sc-%d.bin", l); FILE *fs = fopen(p, "wb"); if (!fx || !fo || !fs) return 3;
    st.magic = SC3_QSA_STATE_MAGIC; st.version = 1;
    for (uint32_t pos = 0; pos < count; pos++) {
        if (fread(x, 4, 2048, fx) != 2048) return 3;
        if (getenv("DUMP_AT") && pos == (uint32_t)atoi(getenv("DUMP_AT"))) { snprintf(p, sizeof p, "state-%d.bin", l); FILE *d = fopen(p, "wb"); if (!d) return 3; fwrite(&st, sizeof st, 1, d); fwrite(raw, 256, pos, d); fwrite(pools, 256, pos / 4, d); fwrite(meta, 8, pos, d); fwrite(sel, 4, st.sel_count, d); fclose(d); } /* the state before this position, for the simulator */
        const int rc = sc3_qsa_decode_step(wq, wk, qn, kn, x, rope, pos, 1e-6f, CAP, 0, &st, raw, pools, meta, sc, sel, q);
        if (rc) { printf("step %d at %u\n", rc, pos); return 4; }
        fwrite(&st.sel_count, 4, 1, fo); fwrite(sel, 4, st.sel_count, fo);
        if (pos >= 2051u) { fwrite(&st.pools, 4, 1, fs); fwrite(sc, 4, st.pools, fs); } /* every pool's score */
    }
    if (getenv("KEYS")) { snprintf(p, sizeof p, "st-raw-%d.bin", l); f = fopen(p, "wb"); if (!f || fwrite(raw, 256, count, f) != count || fclose(f)) return 3; snprintf(p, sizeof p, "st-pool-%d.bin", l); f = fopen(p, "wb"); if (!f || fwrite(pools, 256, count / 4, f) != count / 4 || fclose(f)) return 3; } /* all keys and pooled keys */
    return (fclose(fo) | fclose(fs)) != 0;
}
