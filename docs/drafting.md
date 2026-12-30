# Drafting: faster writing with a second model

A small second model, the **drafter**, guesses the next few tokens. The main model checks all of them in one go and keeps
those it agrees with. Checking five tokens at once takes less than twice as long as writing one, so good guesses save time.

**The text does not get worse.** Every guess is kept or replaced by a rule (speculative sampling) that gives each token
exactly the chance the main model gives it. All sampling settings of a request still count.

Drafting with a second model is **off** unless a drafter is set. It works for one model so far: Quasar, on the Snapdragon X2 Elite and, little tested,
on the [8 Elite](#snapdragon-8-elite). Guessing from the text itself (`--draft-text`) also works for other models, see below.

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
- **Other models:** it works with all of them, also with those that have states besides keys and values (LFM, Qwen3.8, NemoChonk): what a wrong guess would change waits until it is known what stays, which takes 49 MB with Qwen3.8-27B, 63 MB with NemoChonk and 1.5 MB with LFM3-1.7B. At the start hexed times checks of 1 to 8 tokens and guesses only as many as pay.
  Measured on the X2 Elite with Gemma 4 26B: 44.9 -> 70.6 tokens/s for printing a file again with one name changed; three other questions as fast as without, and the same texts. On the NPU, taking back wrong guesses is right with LFM3-1.7B, Qwen3.8-27B and NemoChonk, too. Whether it pays depends on what a check of 5 tokens costs: 1.7 single tokens with Qwen3.8-27B, 2.3 with LFM3-1.7B, but 4.3 with NemoChonk, whose tokens each need other experts. NemoChonk wrote as fast with guesses as without (18.1 to 18.3 against 18.0 to 18.5 tokens/s), and its texts part from those without guesses, because it rounds differently when it reads several tokens at once: leave it off there.

First measurement, one run each: a file of 75 lines printed again with a class renamed took 108.9 tokens per second with both, 93.4 with the drafter alone.

Without a drafter, on the X2 Elite with the processor limited to 2.8 GHz (one pass each):

| Text | With `--draft-text`, tokens/s | Without drafting, tokens/s |
|---|---|---|
| A file of 81 lines printed again, a class renamed | 89.4 | 40.7 |
| Code, 700 tokens | 41.6 | 40.7 |
| Story, 700 tokens | 40.8 | 40.8 |
| Maths, 700 tokens | 43.9 | 40.6 |

## With the model's own draft layer: `--draft-mtp`

Some model files hold a draft layer (MTP, multi-token prediction) behind their last layer, made by the model's own makers to guess the next tokens: Qwen3.8-27B does. hexed loads it and guesses with it. It needs no second file.

- **On by default** for files that have such a layer; `--no-draft-mtp` or `--draft-max 0` turns it off. If hexed does not know that kind of layer, a note says so and the model runs as before.
- **Memory:** the layer itself and its keys and values, about 0.4 GB with Qwen3.8-27B at 32,768 tokens.
- **Guesses:** up to `--draft-max`. hexed times a check and a guess at the start and learns during an answer how often the first, second ... guess stays, and guesses only as many as pay. Where the conversation repeats itself, the guesses come from there (`--draft-text` is part of it).
- **Speed on the X2 Elite,** Qwen3.8-27B, one load, answers of 160 tokens: code 7.5 -> 8.3 tokens/s, a story 7.6 -> 8.5, an explanation 7.6 -> 8.7. Each guess goes through the whole output matrix (7.6 of its 11.8 ms).
- **Texts:** a guess stays only if the model picks the same token itself. With Qwen3.8 the texts still part from those without guesses after some 100 to 200 characters, because the NPU rounds differently for one token than for several; neither text is the more accurate one.
- **Reading:** the layer has to see every token of the prompt, too: 3.1 % more time, measured with 9,223 tokens.
- **How good the guesses are,** measured with llama.cpp on the processor, Qwen3.8-27B in IQ4_XS, three texts: 1.68, 2.05, 2.24 and 2.38 tokens a step with 1 to 4 guesses.
- **Not yet:** Quasar's own draft layer, which works on four streams; draft heads in files of their own; several draft layers in a row.

## Setup

hexed needs two files with the same name in one folder. Neither is a GGUF:

| File | Size | Contents |
|---|---|---|
| `NAME.df2` | 402 MB | the drafter in 8 bits, laid out as the NPU's matrix unit reads it, with a smaller output matrix |
| `NAME.books` | 254 MB | two tables with which the processor chooses among the guesses |

**Beside the model** hexed finds them by itself: if a drafter that fits lies in the folder of the model, Quasar drafts with it, unless `draft-max` is 0. hexed says so at the start (`drafting with swift.df2, found beside the model`).
With several that fit it takes the one named like the model (`NAME.df2` for `NAME-00001-of-00002.gguf`), otherwise none, and lists them. The file only says how many tokens its main model knows, so do not put drafters of other Quasar models there: the answers would stay right, but fewer guesses would be.
**Models and drafters fetched with `hexed summon`** are also matched across folders. `summon` notes for which model a drafter is and what a model was made from; if there is no drafter beside the model, hexed takes one made for a related model, wherever it lies among the fetched ones: first one for this very model, then for the model it was made from, then for another finetune of that, such as the drafter of finetune Y for finetune X. The answers stay right; how many guesses are accepted depends on how much alike the two models are.
Of two equally close ones it takes neither and lists them.
If only the original weights were fetched, hexed shows the `brew` command that is still missing, also if it meanwhile drafts with that of a more distant relative.

If there is too little memory for a drafter found this way, the model starts without it.

**Anywhere else** name it once:

```bash
hexed here -m Swift-Qwen4-35B-A3B-QUASAR-IQ3_S-00001-of-00002.gguf --model-draft swift.df2
```

That is saved in the model's own file, `configs/models/swift-qwen4-35b-a3b-quasar-iq3_s.json` ([config.md](config.md#a-file-for-every-model)), where you can also write it by hand:

```json
"args": { "model-draft": "~/models/swift.df2", "draft-max": 5 }
```

`"model-draft": ""` or `"draft-max": 0` there means no drafting, whatever lies beside the model. `--draft-max 0` is saved, too, like every option.

The libraries in the release packages can draft, for both chips. If you build your own and the engine says "built without drafting", see the switches in [building.md](building.md#build).

### Making the two files

```bash
hexed brew model.safetensors --for Swift-Qwen4-35B-A3B-QUASAR-IQ3_S-00001-of-00002.gguf --table ENGRAM.gguf
```

makes both beside the drafter, or in the folder of the model if `summon` fetched the drafter: there hexed finds them. It takes the original weights (`.safetensors`; of a drafter in several files, its folder). The drafter's `config.json` has to lie beside them: it defines the
drafter, and nothing about any drafter is built into `brew`. `hexed summon --hf NAME --target safetensors` fetches both. It puts the drafter into the folder of its main model, whatever the two are called, and shows the `brew` command. `--table` is only needed if the engram table does not lie in the model's folder.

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
| `--draft-mtp` | on | guess with the draft layer in the model's own file, and from the conversation |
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
