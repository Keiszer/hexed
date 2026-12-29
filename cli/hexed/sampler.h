// Picks the next token from a row of scores. The order of the steps and their meaning are llama.cpp's:
// penalties, top-k, top-p, min-p, temperature. Repeatable with the same seed.
#pragma once
#include <cstdint>
#include <deque>
#include <unordered_map>
#include <vector>

namespace hexed {

struct Sampling {
    double temp = 1, top_p = 1, min_p = 0, repeat_penalty = 1, presence_penalty = 0;
    int top_k = 0, repeat_last_n = 64; // 0: all tokens; 0: no penalties
    uint64_t seed = 0;
};

class Sampler {
  public:
    struct Candidate { uint32_t id; float score; double p; };

    explicit Sampler(const Sampling & s);
    // Tells the sampler about a token of the prompt or the answer, for the penalties.
    void accept(uint32_t id);
    // The chosen token, or -1 if the row holds something that is not a finite number. The row is changed and put back.
    int64_t pick(float * row, uint32_t n, const float * highest = nullptr); // highest: of every 64 scores, NaN if one of them is unusable (he_row.h); saves looking at all of them
    // For drafting: x was drawn from nq tokens with the probabilities q. Returns x if it may stay, else another token, or -1 as pick; over all draws the result is distributed as pick's.
    int64_t judge(float * row, uint32_t n, const uint32_t * ids, const float * q, uint32_t nq, uint32_t x, const float * highest = nullptr);
    // A whole draft of k tokens at once (block.h): rows[i] are the scores behind the first i of them, d[i] was drawn from offers[i]. kept: how many stay. Returns the token after them, or -1 as pick; with all kept it comes from rows[k].
    // -2: not possible with these settings (greedy, or too many tokens to choose from), nothing has changed; then judge them one by one. As judge, it does not accept any token.
    struct Offer { uint32_t id; float p; };
    int64_t judge_all(float * const * rows, uint32_t n, const float * const * highest, const Offer * const * offers, const uint32_t * sizes, const uint32_t * d, uint32_t k, uint32_t & kept);
    double expected[2] = { 0, 0 }; // of all drafts judged at once: tokens kept that way, and if judged one by one; by calculation, so without the luck of the draw
    // The tokens the last pick chose from, most likely first, with the probabilities used.
    const std::vector<Candidate> & candidates() const { return list; }

  private:
    Sampling s;
    uint64_t state[4];
    std::deque<uint32_t> last;
    std::unordered_map<uint32_t, int> times;
    std::vector<Candidate> list;
    std::vector<float> tops; // the highest of every 64 scores, if they are not given or change by the penalties
    double chance();
};

} // namespace hexed
