# Drafting: faster writing with a second model

A small second model, the **drafter**, guesses the next few tokens. The main model checks all of them in one go and keeps
those it agrees with. Checking five tokens at once takes less than twice as long as writing one, so good guesses save time.

**The text does not get worse.** Every guess is kept or replaced by a rule (speculative sampling) that gives each token
exactly the chance the main model gives it. All sampling settings of a request still count.

Drafting is **off** unless a drafter is set. It works for one model so far: Quasar, on the Snapdragon X2 Elite.

## Models

| | Model card | Licence |
|---|---|---|
| Main model | [QUASAR-QAT/Swift-Qwen4-35B-A3B-GGUF](https://huggingface.co/QUASAR-QAT/Swift-Qwen4-35B-A3B-GGUF), the file `Swift-Qwen4-35B-A3B-QUASAR-IQ3_S` | see the card |
| **Drafter, tested** | [quant-mind/Swift-Qwen4-35B-A3B-Dflash2-Agent](https://huggingface.co/quant-mind/Swift-Qwen4-35B-A3B-Dflash2-Agent), trained for agent work with tools | Apache 2.0 |
| The drafter it comes from | [RadixArk/Qwen4-35B-A3B-Dflash2](https://huggingface.co/RadixArk/Qwen4-35B-A3B-Dflash2) for [Qwen/Qwen4-35B-A3B](https://huggingface.co/Qwen/Qwen4-35B-A3B) | Apache 2.0 |

Both drafters have the same structure. Compared on the processor on six short texts at temperature 0, they were equally good:
2.84 tokens a step each, with four guesses. Only the first one has run on the NPU.

## Setup

hexed needs two files with the same name in one folder. Neither is a GGUF:

| File | Size | Contents |
|---|---|---|
| `NAME.df2` | 402 MB | the drafter in 8 bits, laid out as the NPU's matrix unit reads it, with a smaller output matrix |
| `NAME.books` | 254 MB | two tables with which the processor chooses among the guesses |

Then start hexed with it:

```bash
hexed here --model-draft ~/models/swift.df2
```

or put it into the config file, for this model only:

```json
"models": {
  "Swift-Qwen4-35B-A3B-QUASAR-IQ3_S-00001-of-00002.gguf": {
    "args": { "model-draft": "~/models/swift.df2", "draft-max": 5 }
  }
}
```

The engine library has to be built with `SC3_PP_SMALL=1 SC3_DFLASH2=1`. If the engine says "built without drafting", it was not.

### Making the two files

1. `python3 cli/quasar/df2_books.py model.safetensors swift.books` makes the tables.
2. `df2_short` makes the smaller output matrix from the main model and from recordings of the drafter's last values.
3. `df2_pack model.safetensors SHORT swift.df2` puts the weights together; `df2_pack --check` compares every weight with the source.

**Step 2 cannot be repeated from this repository alone yet:** the recordings come from a development tool that is not part of it.
The first lines of `cli/quasar/df2_short.cpp` and `df2_pack.c` say how both are compiled and called.

## Settings

| Setting | Default | Meaning |
|---|---|---|
| `--model-draft FILE`, `-md` | none | the drafter's `.df2` file; drafting is off without it |
| `--draft-max N` | 5 | most tokens guessed at a time, 0 to 7; 0 turns drafting off |

**Recommended: leave `draft-max` at 5.** hexed decides at every step how far to guess, by how sure the drafter is: the first guess
needs a chance of at least 45 % to be kept, all further ones together at least 20 %. If the first is too unlikely, it writes a single token.

- **Memory:** about 460 MB more, and the 254 MB of tables, which Linux can drop when memory is short.
- **Without drafting** hexed goes on by itself, with a note in its log, if the model needs more than two DSP sessions, prompt batches are
  smaller than 128 tokens or memory is short.
- **Output** stays even: the tokens of a step go out one by one, spread over the time the next step takes.

## Benchmarks

Snapdragon X2 Elite laptop, 2026-12-26, Quasar IQ3_S, temperature 1.0, top-p 0.95, top-k 20, DSP at its full clock of 2,112 MHz.

**By kind of text** (300 tokens each, short prompts, one run each; test program):

| Text | Tokens per second | Tokens per step | Guesses kept |
|---|---|---|---|
| Math | 69.7 | 3.90 | 77 % |
| Bug fix | 61.7 | 3.16 | 74 % |
| Code | 53.3 | 2.68 | 59 % |
| Table | 48.4 | 2.33 | 59 % |
| Explanation | 44.9 | 2.14 | 50 % |
| Story | 41.8 | 1.89 | 50 % |
| **Mean** | **53.3** | | |

Single tokens, chosen the same way, came at 40.4 and 40.9 per second (two of the texts). So drafting brought **about 31 %** on average,
from 3 % for a story to 71 % for math. Since then the first guess has to be likelier, which should help stories and tables by a few percent.

**With a long context** (8,192 tokens before, 400 written, three runs each in turns): **43.9** tokens per second with drafting, 37.6 without (+17 %).

**A whole hexed** (context 131,072, answers of 100 to 300 tokens over HTTP, one run each): story 51.1, code 67.7, a second question 44.1,
code at temperature 0 59.3 tokens per second.

**Where a step's time goes** (code, 49.8 ms): drafter 3.8 ms, checking 44.3 ms, choosing tokens 1.8 ms.

### Accuracy

| Check | Result |
|---|---|
| Rule for keeping guesses, 300,000 to 1,000,000 draws in each of 40 cases | the main model's probabilities, within 2.5 standard deviations |
| Scores of a checked draft against single tokens, 340 places of a text | mean KLD 0.010 to 0.013; reading in batches has 0.008, the engine's own noise is about 0.018 |
| Going back in a conversation or changing between two after drafts | scores byte for byte as after reading anew |
| The same seed twice, answers of 3,000 tokens | the same text |

### Limits

- Few texts, mostly one run each. Single figures can move by several percent.
- Other languages, agent work with tools and contexts above about 10,000 tokens have not been measured with drafting.
- Unpredictable text gains little: at temperature 1.0 only 56 % of the first guesses in a story are kept, 90 % in math.
