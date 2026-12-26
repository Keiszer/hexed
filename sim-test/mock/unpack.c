/* One matrix row out of a packed blob, through the loader's read-back code (written from the layout text). */
#define main loader_main
#include "sc3_quasar_main.c"
#undef main
void q_unpack_init(void) { for (int i = 0; i < 256; i++) invx[iq3xxs_label[i]] = i; for (int i = 0; i < 512; i++) invs[iq3s_label[i]] = i; }
void q_unpack_row(uint32_t mode, uint64_t R, uint64_t K, const uint8_t *blob, uint64_t r, float *out) { place p; memset(&p, 0, sizeof p); p.layout = (int)mode; p.R = R; p.K = K; for (uint64_t c = 0; c < K; c++) out[c] = read_back(&p, blob, r, c); }
