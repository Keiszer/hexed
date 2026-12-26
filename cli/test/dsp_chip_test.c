/* dsp_chip_test KIND [LIBRARY]: prints what dsp_library() decides (big or small model); dsp_chip_test.sh runs it in made-up folders with made-up answers of the NPU */
#include <stdint.h>
#include <remote.h>
#include "../dsp_chip.h"
int main(int c, char **v) { char out[PATH_MAX], err[400] = ""; int ver = 0; if (c < 2) { const struct dsp_chip k = dsp_chip_ask(); printf("v%d, %u units, %u MB, %s\n", k.version, k.units, k.fast_mb, k.asked ? "asked" : "not asked"); return 0; }
    if (dsp_library(c > 2 ? v[2] : NULL, !strcmp(v[1], "big"), out, &ver, err, sizeof err)) { printf("REFUSED %s\n", err); return 1; } const char *b = strrchr(out, '/'); printf("%s for v%d\n", b ? b + 1 : out, ver); return 0; }
