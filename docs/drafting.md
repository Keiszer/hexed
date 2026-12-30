# Drafting: faster writing with a second model

A small second model, the **drafter**, guesses the next few tokens. The main model checks all of them in one go and keeps
those it agrees with. Checking five tokens at once takes less than twice as long as writing one, so good guesses save time.

**The text does not get worse.** Every guess is kept or replaced by a rule (speculative sampling) that gives each token
exactly the chance the main model gives it. All sampling settings of a request still count.

Drafting is **off** unless a drafter is set. It works for one model so far: Quasar, on the Snapdragon X2 Elite and, new in `v0.1.0-pre.4` and
little tested, on the [8 Elite](#snapdragon-8-elite) and the [first-generation Snapdragon X](#snapdragon-x-first-generation).

## Models

| | Model card | Licence |
|---|---|---|
| Main model | [QUASAR-QAT/Swift-Qwen4-35B-A3B-GGUF](https://huggingface.co/QUASAR-QAT/Swift-Qwen4-35B-A3B-GGUF), the file `Swift-Qwen4-35B-A3B-QUASAR-IQ3_S` | Apache 2.0 |
| **Drafter, tested** | [quant-mind/Swift-Qwen4-35B-A3B-Dflash2-Agent](https://huggingface.co/quant-mind/Swift-Qwen4-35B-A3B-Dflash2-Agent), trained for agent work with tools | Apache 2.0 |
| The drafter it comes from | [RadixArk/Qwen4-35B-A3B-Dflash2](https://huggingface.co/RadixArk/Qwen4-35B-A3B-Dflash2) for [Qwen/Qwen4-35B-A3B](https://huggingface.co/Qwen/Qwen4-35B-A3B) | Apache 2.0 |

Both drafters have the same structure. Compared on the processor on six short texts at temperature 0, they were equally good:
2.84 tokens a step each, with four guesses. Only the first one has run on the NPU.

## Without a second model: `--draft-text`

Text that comes again, such as a file that is printed with a small change, can be guessed from the conversation itself. hexed looks for the longest passage that ends as the text does now and
guesses that it goes on in the same way. That needs no files and hardly any memory, and the same rule decides what stays.

- With a drafter it is always on: where the text repeats itself, the guesses come from there, otherwise from the drafter.
- Without a drafter `--draft-text` turns it on. It is off by default.
- It learns during an answer how reliable such guesses are, so a text without repetitions costs next to nothing.

First measurement, one run each: a file of 75 lines printed again with a class renamed took 108.9 tokens per second with both, 93.4 with the drafter alone.

Without a drafter, on the X2 Elite with the processor limited to 2.8 GHz (one pass each):

| Text | With `--draft-text`, tokens/s | Without drafting, tokens/s |
|---|---|---|
| A file of 81 lines printed again, a class renamed | 89.4 | 40.7 |
| Code, 700 tokens | 41.6 | 40.7 |
| Story, 700 tokens | 40.8 | 40.8 |
| Maths, 700 tokens | 43.9 | 40.6 |

## Setup

hexed needs two files with the same name in one folder. Neither is a GGUF:

| File | Size | Contents |
|---|---|---|
| `NAME.df2` | 402 MB | the drafter in 8 bits, laid out as the NPU's matrix unit reads it, with a smaller output matrix |
| `NAME.books` | 254 MB | two tables with which the processor chooses among the guesses |

hexed drafts only if its config file (`hexed config path`) names the drafter, for the model it belongs to. It never looks for one by itself:

```json
"models": {
  "Swift-Qwen4-35B-A3B-QUASAR-IQ3_S-00001-of-00002.gguf": {
    "args": { "model-draft": "~/models/swift.df2", "draft-max": 5 }
  }
}
```

`"model-draft": ""` means no drafting. For a single start, `--model-draft FILE` or `--draft-max 0` say otherwise; that is not remembered.

The libraries in the release packages can draft, for both chips. If you build your own and the engine says "built without drafting", see the switches in [building.md](building.md#build).

### Making the two files

```bash
hexed brew model.safetensors --for Swift-Qwen4-35B-A3B-QUASAR-IQ3_S-00001-of-00002.gguf --table ENGRAM.gguf
```

makes both beside the drafter. It takes the original weights (`.safetensors`; of a drafter in several files, its folder). The drafter's `config.json` has to lie beside them: it defines the
drafter, and nothing about any drafter is built into `brew`. `hexed summon --hf NAME --target safetensors` fetches both. `--table` is only needed if the engram table does not lie in the model's folder.

What it does: it runs the main model with llama.cpp on the processor over a few sample texts, runs the drafter on the inner values it finds, and works out from that how the output layer
is best squeezed through 512 numbers. That matrix only finds candidates; the engine scores them exactly. At the end every weight is read back and compared.

Some main models carry several streams from layer to layer (Qwen4 does). What a drafter reads from such a model can be their mean or the layer's own mix of them. If the drafter's
`config.json` names it (`aux_hidden_state`: `hc_mean` or `hc_mix`), that counts. Otherwise `brew` tries both on the sample texts and takes the one with which the drafter better guesses what the main model would
write. It prints both shares. It warns if the drafter hardly ever guesses right: then it probably belongs to another main model.

**A smaller drafter:** `--quant Q4` stores most of the drafter with 4 bits a weight instead of 8 and writes `NAME-Q4.df2` and `NAME-Q4.books`. It works on the original weights as above, or on a finished
8-bit file, which takes no main model and no other option:

```bash
hexed brew model.df2 --quant Q4
```

`model.books` has to lie beside it and is copied. Small matrices (keys, values, the convolutions' kernels, the selector) keep 8 bits, because they are few bytes and matter most. For Swift's drafter the file has 213 MB
instead of 402. On the Snapdragon 8 Elite a draft takes 4.5 ms instead of 7.5, and about 1.7 % fewer of the drafted tokens are kept: about 3 % more tokens a second (calculated). With little memory there is a second gain:
the 190 MB saved can go to a faster form of some of the main model's weights. hexed does that by itself, but only beyond the memory that stays free. On a device with 16 GB and a context of 32,768 tokens some or all of them fit with the usual reserve of 1 GB, depending on the prompt and on other programs, and all of them with
`--ram-headroom 0.3`: then about 10 % more tokens a second than with 8 bits and the usual reserve of 1 GB, and 5 % with 8 bits and 0.3. On the Snapdragon X2 the gain is not measured yet; it is expected to be much smaller.
An older hexed cannot read a file with 4 bits.

**Other main models:** all sizes come from the drafter, so any DFlash2 drafter can be converted whose main model llama.cpp can run and give inner values for. The `.df2` file says everything about itself in its
header (`cli/quasar/df2_head.h`), and the engine decides by it whether it can draft with the file. Its program for the NPU is still built for one size (width 2,048, 5 layers, main model Qwen4 35B); it says so
before it loads anything else. Drafters of other kinds (DFlash 1, DSpark, EAGLE, MTP heads) are refused by `brew`.

## Settings

| Setting | Default | Meaning |
|---|---|---|
| `--model-draft FILE`, `-md` | none | the drafter's `.df2` file; drafting is off without it |
| `--draft-text` | off | guess from the conversation itself, without a drafter |
| `--draft-max N` | 5 | most tokens guessed at a time, 0 to 7; 0 turns drafting off. Passages from the conversation itself: up to 7 |

**Recommended: leave `draft-max` at 5.** hexed decides at every step how far to guess, by how sure the drafter is: the first guess
needs a chance of at least 40 % to be kept, all further ones together at least 25 % (30 and 22 % on the 8 Elite). If the first is too unlikely, it writes a single token.

- **Memory:** about 460 MB more, and the 254 MB of tables, which Linux can drop when memory is short.
- **Without drafting** hexed goes on by itself, with a note in its log, if the model needs more than two DSP sessions, prompt batches are
  smaller than 128 tokens or memory is short.
- **Output** stays even: the tokens of a step go out one by one, spread over the time the next step takes.

## Snapdragon 8 Elite

Set it up as above; a 4-bit drafter is recommended (less memory, faster drafts). hexed splits the model over more NPU sessions there and drafts all the same.
One figure so far, from a test build of pre.4's engine (IQ2_XXS, one coding prompt, one start): 44.7 tokens per second; without a drafter it writes 24.4.

## Snapdragon X, first generation

Only with an engine built from the source (`SC3_DSP=v73 SC3_QWEN4_QUASAR=1`). Set it up as above; the 4-bit drafter is as good there and drafts faster (5 instead of 8 ms).
On a Lenovo Yoga Slim 7x (X1E80100, IQ3_S, temperature 0, 2026-12-30), tokens per second:

| Text | Without a drafter | With the 4-bit drafter |
|---|---|---|
| Code, 200 tokens | 17.9 | 32.2 |
| Explanation, 200 tokens | 17.8 | 23.6 |
| Story, 200 tokens | 18.0 | 19.1 |
| Maths, 200 tokens | 17.8 | 32.0 |
| After a prompt of 3,947 tokens, 3,000 tokens | 17.0 (384 tokens) | 26.1 |

A check of n tokens takes about 63 + 11.6 n ms there, a single token 59, so the limits of the X2 Elite fit (other limits, tried on the four texts, were within 4 % of them).

## Benchmarks

From before `v0.1.0-pre.3`; drafting got slightly faster since (see the changelog). Snapdragon X2 Elite laptop, 2026-12-26, Quasar IQ3_S, temperature 1.0, top-p 0.95, top-k 20, DSP at its full clock of 2,112 MHz.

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
