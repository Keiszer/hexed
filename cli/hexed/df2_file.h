// The file of a DFlash2 drafter (.df2), for drafters of any size. The weights lie as the NPU's matrix unit reads them; sc3_dflash2_file.h describes that.
// The header (cli/quasar/df2_head.h) says everything a reader has to know. Behind it the table of matrices, the table of sections, then
//   section 0: hidden_norm; of a layer: input norm, second norm, base kernels of both convolutions [before, after][this token, the one before it], norms of query and key; last: norm.
//   Behind them each matrix's banks (256 bytes a strip of 32 outputs) and scales (128 bytes a strip). Those of the short output matrix lie in its blocks.
//   matrices, in blocks of 64 KB: fc; a layer's convolution, q, k, v, o, second convolution, up, gate, down; the selector's projection; P and A of the short output matrix.
// With 4 bits a weight (Shape::four) all matrices but the small ones have half as many bytes, and A comes in groups of 16 blocks: sc3_dflash2_file.h.
// A matrix is stored with a multiple of 64 outputs and 32 inputs; what is more than its real size (rows, cols) is zero.
#pragma once
#include "../quasar/df2_head.h"
#include <cstring>
#include <string>
#include <vector>

namespace df2 {

constexpr uint32_t MAX_TAPS = DF2_MAX_TAPS;
typedef df2_mat Mat2; typedef df2_sec Sec2; typedef df2_head Head2;
enum { FC, FIRST_OF_LAYER };                     // number of a matrix: FC, FIRST_OF_LAYER + layer * PER + (SC3_DF2_AP ...), then sel(), p(), a()
constexpr uint32_t PER = SC3_DF2_PER;

struct Shape {                                   // what a drafter is
    uint32_t layers = 0, width = 0, heads = 0, kv_heads = 0, head = 0, ff = 0, window = 0; // window: most earlier tokens and own places together; 0: all
    uint32_t block = 0, conv_group = 0, sel_rank = 0, top_k = 0, causal = 0, mask = 0, vocab = 0;
    uint32_t rank = 512;                         // numbers between P and A
    float theta = 0, eps = 0, embd_scale = 1, logit_scale = 1;
    std::vector<uint32_t> taps;                  // outputs of these layers of the main model, counted from 0
    bool four = false;                           // 4 bits a weight; otherwise 8
    bool mixed = false;                          // of several streams, the next layer's own mix of them instead of their mean
    uint32_t sel() const { return FIRST_OF_LAYER + layers * PER; }
    uint32_t p() const { return sel() + 1; }
    uint32_t a() const { return sel() + 2; }
    // Small matrices keep 8 bits: the selector's, P, and in every layer keys, values and the convolutions' kernels. They are few bytes, and with them in 4 bits a drafter loses about twice as much:
    // -3.9 % tokens a step instead of -1.7 (Swift's drafter, 783 places of six texts, always 7 drafted, 2026-12-28)
    bool small(uint32_t m) const { if (m >= sel()) return m != a(); if (m < FIRST_OF_LAYER) return false; const uint32_t k = (m - FIRST_OF_LAYER) % PER; return k == SC3_DF2_AP || k == SC3_DF2_MP || k == SC3_DF2_K || k == SC3_DF2_V; }
    uint32_t four_of(uint32_t m) const { return four && !small(m); } // 1: matrix m has 4 bits
    uint32_t group() const { return four_of(a()) ? SC3_DF2_GROUP / 2 : SC3_DF2_GROUP; } // blocks a group of A, the first with banks and scales
    uint32_t matrices() const { return sel() + 3; }
    uint32_t sections() const { return layers + 2; }
    uint32_t section_of(uint32_t m) const { return m == FC ? 0 : m >= sel() ? layers + 1 : 1 + (m - FIRST_OF_LAYER) / PER; }
    uint32_t floats_of_layer() const { return 10 * width + 2 * head; }
};
struct Plan { uint32_t nblk = 0; uint64_t stream = 0, bytes = 0; std::vector<Mat2> m; std::vector<Sec2> sec; std::string header; };

// Where everything lies. Empty text in "why": it fits.
inline Plan plan(const Shape & s, std::string & why) {
    Plan p; const auto up = [](uint64_t v, uint64_t to) { return (v + to - 1) / to * to; }; const uint32_t d = s.width, per_strip = 256 + 128;
    if (s.rank != 512 && s.rank != 1024) { why = "the short output matrix takes 512 or 1024 numbers"; return p; }
    if (s.taps.empty() || s.taps.size() > MAX_TAPS) { why = "a drafter reads from 1 to 32 layers of the main model"; return p; }
    const uint32_t n = s.matrices(); p.m.resize(n); p.sec.resize(s.sections());
    if (s.four && n > 64) { why = "the format has room for 64 matrices of 4 bits; this drafter has " + std::to_string(n); return p; }
    const uint64_t head = up(sizeof(Head2) + n * sizeof(Mat2) + s.sections() * sizeof(Sec2), 4096);
    std::vector<uint64_t> use(s.sections()); for (uint32_t i = 0; i < s.sections(); i++) use[i] = up(4ull * (i && i <= s.layers ? s.floats_of_layer() : d), 128);
    uint64_t blk = 0;
    for (uint32_t i = 0; i < n; i++) {
        Mat2 & m = p.m[i]; m = {}; const uint32_t q = s.heads * s.head, kv = s.kv_heads * s.head, c = d / s.conv_group * 4;
        if (i == FC) { m.rows = d; m.cols = d * (uint32_t) s.taps.size(); } else if (i == s.sel()) { m.rows = s.sel_rank; m.cols = d; } else if (i == s.p()) { m.rows = s.rank; m.cols = d; } else if (i == s.a()) { m.rows = s.vocab; m.cols = s.rank; }
        else switch ((i - FIRST_OF_LAYER) % PER) {
            case SC3_DF2_AP: case SC3_DF2_MP: m.rows = c; m.cols = d; break;
            case SC3_DF2_Q: m.rows = q; m.cols = d; break;
            case SC3_DF2_K: case SC3_DF2_V: m.rows = kv; m.cols = d; break;
            case SC3_DF2_O: m.rows = d; m.cols = q; break;
            case SC3_DF2_DOWN: m.rows = d; m.cols = s.ff; break;
            default: m.rows = s.ff; m.cols = d; }
        m.R = (uint32_t) up(m.rows, 64); m.K = (uint32_t) up(m.cols, 32); m.blk = (uint32_t) blk; const uint64_t w = up((uint64_t) m.R * m.K >> s.four_of(i), SC3_DF2_BLK) / SC3_DF2_BLK; uint64_t & u = use[s.section_of(i)];
        if (i == s.a()) m.nblk = (uint32_t) (w + (w + s.group() - 2) / (s.group() - 1)); // a block of banks and scales in front of every 31, or 15
        else { m.nblk = (uint32_t) w; m.bank = (uint32_t) u; m.scale = (uint32_t) u + m.R / 32 * 256; u += (uint64_t) m.R / 32 * per_strip; }
        blk += m.nblk; if (blk > 0xFFFFFFFFull || u > 0xFFFFFFFFull) { why = "the drafter is too large for this format"; return p; }
    }
    uint64_t at = head; for (uint32_t i = 0; i < s.sections(); i++) { p.sec[i] = { at, (uint32_t) use[i], 0 }; at = up(at + use[i], 4096); }
    p.nblk = (uint32_t) blk; p.stream = up(at, SC3_DF2_BLK); p.bytes = p.stream + blk * SC3_DF2_BLK; p.header.assign(head, '\0');
    Head2 h = {}; h.magic = SC3_DF2_MAGIC; h.version = s.four ? DF2_VERSION_FOUR : DF2_VERSION; for (uint32_t i = 0; i < n && i < 64; i++) h.four[i / 32] |= s.four_of(i) << i % 32; h.header = (uint32_t) head; h.n_mat = n; h.n_sec = s.sections(); h.mat_at = sizeof h; h.sec_at = h.mat_at + n * (uint32_t) sizeof(Mat2); h.nblk = p.nblk; h.bytes = p.bytes; h.stream = p.stream;
    h.layers = s.layers; h.width = d; h.heads = s.heads; h.kv_heads = s.kv_heads; h.head = s.head; h.ff = s.ff; h.window = s.window; h.block = s.block; h.conv_group = s.conv_group; h.sel_rank = s.sel_rank; h.top_k = s.top_k; h.causal = s.causal; h.mask = s.mask; h.vocab = s.vocab; h.rank = s.rank;
    h.n_taps = (uint32_t) s.taps.size(); h.mixed = s.mixed; h.theta = s.theta; h.eps = s.eps; h.embd_scale = s.embd_scale; h.logit_scale = s.logit_scale; for (size_t i = 0; i < s.taps.size(); i++) h.taps[i] = s.taps[i];
    memcpy(&p.header[0], &h, sizeof h); memcpy(&p.header[h.mat_at], p.m.data(), n * sizeof(Mat2)); memcpy(&p.header[h.sec_at], p.sec.data(), s.sections() * sizeof(Sec2)); return p;
}

} // namespace df2
