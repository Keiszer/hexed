// tok_dump MODEL CORPUS : length-prefixed texts -> ids (markers parsed, then as text), then every token's piece and end flag. -DREF uses libllama.
#include <cstdio>
#include <cstdlib>
#include <cstdint>
#include <string>
#include <vector>
#ifdef REF
#include "llama.h"
static const llama_vocab * V;
static int enc(const char * t, size_t n, int sp, uint32_t * o, int c) { return llama_tokenize(V, t, (int) n, (llama_token *) o, c, true, sp); }
static int piece(uint32_t i, int sp, char * o, int c) { return llama_token_to_piece(V, (llama_token) i, o, c, 0, sp); }
static int eog(uint32_t i) { return llama_vocab_is_eog(V, (llama_token) i); }
static int size() { return llama_vocab_n_tokens(V); }
static void open_(const char * m) { llama_log_set([](ggml_log_level, const char *, void *) {}, nullptr); llama_backend_init(); auto p = llama_model_default_params(); p.vocab_only = true; auto * x = llama_model_load_from_file(m, p); if (!x) exit(2); V = llama_model_get_vocab(x); }
#else
#include "he_vocab.h"
static he_vocab * V;
static int enc(const char * t, size_t n, int sp, uint32_t * o, int c) { return he_vocab_encode(V, t, n, sp, o, c); }
static int piece(uint32_t i, int sp, char * o, int c) { return he_vocab_piece(V, i, sp, o, c); }
static int eog(uint32_t i) { return he_vocab_is_eog(V, i); }
static int size() { return he_vocab_size(V); }
static void open_(const char * m) { char e[300]; V = he_vocab_open(m, e, sizeof e); if (!V) { fprintf(stderr, "%s\n", e); exit(2); } }
#endif
int main(int, char ** a) {
    open_(a[1]); FILE * f = fopen(a[2], "rb"); if (!f) return 2; uint32_t n; long cases = 0;
    while (fread(&n, 4, 1, f) == 1) { std::string s(n, 0); if (n && fread(&s[0], 1, n, f) != n) return 2; cases++;
        for (int sp = 1; sp >= 0; sp--) { std::vector<uint32_t> o(n + 8); int k; try { k = enc(s.data(), n, sp, o.data(), (int) o.size()); } catch (...) { k = -99999; } printf("%d:", k); for (int i = 0; i < k; i++) printf(" %u", o[i]); puts(""); } }
    for (int i = 0; i < size(); i++) for (int sp = 0; sp < 2; sp++) { char b[512]; int k = piece(i, sp, b, 512); printf("%d %d %d ", i, eog(i), k); for (int j = 0; j < k; j++) printf("%02x", (unsigned char) b[j]); puts(""); }
    fprintf(stderr, "%ld texts, %d tokens\n", cases, size()); return 0;
}
