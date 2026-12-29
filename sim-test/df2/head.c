/* The target's output matrix as the engine stores it. usage: head FILE.gguf OUT. run.sh makes ref_body.c from moeq_ref.c with its main renamed */
#include "ref_body.c"
int main(int ac, char **av) {
    if (ac != 3) return 2; g_with = 753; g_wtype = 8; if (open_shards(1, av + 1, F, 0)) return 2; const sc3_tensor_t *t = NULL; for (uint64_t i = 0; i < F[0].g.n_tensors; i++) if (!strcmp(F[0].g.tensors[i].name, "output.weight") || (!t && !strcmp(F[0].g.tensors[i].name, "token_embd.weight"))) t = F[0].g.tensors + i; if (!t) return 3; /* tied: the embedding */
    place p = place_of(t); uint8_t *b = malloc(p.bytes); if (pack_slice(&p, F[0].map + t->file_offset, b)) return 3; FILE *f = fopen(av[2], "wb"); if (!f || fwrite(b, 1, p.bytes, f) != p.bytes || fclose(f)) return 4; printf("%u\n", (unsigned)p.layout); return 0; }
