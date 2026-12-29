# Speed and accuracy

Measured in December 2026 on one device per chip. They are not a promise for another machine. The settings: [tuning.md](tuning.md).

## v0.1.0-pre.4 on the 8 Elite

Odin 3 Portal, IQ2_XXS, context 32,768, 4-bit cache; a test build of the engine in pre.4, 2026-12-28, not the release package.

| Test | Tokens per second |
|---|---|
| Reading 9,348 tokens | about 1,270 |
| Writing after that, no drafter | 24.4 |
| Writing one coding prompt with a 4-bit drafter (one start) | 44.7 |

On the X2 Elite pre.4 has not been measured under the conditions below; the figures there are from earlier versions.

## v0.1.0-pre.4 against pre.3 on the X2 Elite

The published packages, one start each, 2026-12-28: IQ3_S, 8-bit cache, context 32,768, batches of 4,096, with the drafter, processor limited to 4.03 GHz
(not the 2.8 GHz of the older tables).

| Test | pre.3 | pre.4 |
|---|---|---|
| Reading 9,909 tokens (tokens per second) | 2,159 | 2,234 |
| Ten answers of 400 tokens, total time | 65.8 s | 64.9 s |

Writing with the drafter, tokens per second, average of two rounds:

| Question | pre.3 | pre.4 |
|---|---|---|
| Story | 54.2 | 54.9 |
| Code | 77.4 | 68.4 |
| Facts | 56.2 | 60.1 |
| List | 74.2 | 79.3 |
| Long prompt | 90.7 | 91.9 |

The two versions write different texts, which changes how many drafted tokens are kept: do not read these rows as one version drafting faster than the other.

## v0.1.0-pre.3 on the X2 Elite

Quasar IQ3_S, processor limited to 2.8 GHz, engram table read from the SSD.

Reading, batches of 4,096, 4-bit cache, context 98,304, no drafting (median of 2 to 3 passes):

| Prompt | Time | Tokens per second | Before this change |
|---|---|---|---|
| 16,507 tokens | 7.91 s | 2,086 | 10.1 s |
| 87,118 tokens | 44.8 s | 1,943 | 55.2 s |

"Before" is a development version of the same night, not `v0.1.0-pre.2`.

With drafting and a context of 200,000 (**one pass each**):

| Prompt | Reading | Reading, tokens/s | Writing, tokens/s |
|---|---|---|---|
| 6,375 tokens | 3.29 s | 1,938 | 52.3 |
| 85,321 tokens | 44.6 s | 1,914 | 50.6 |

Five short answers of 25 to 160 tokens in two chats wrote 41.5 to 71.2 tokens per second (one pass).

## v0.1.0-pre.3 on the 8 Elite

Odin 3 Portal, IQ2_XXS, four NPU sessions, context 4,096, `--compact`, batches of 1,536, **one pass each**.

| Test | Tokens per second | With `QUASAR_PREFILL=0` |
|---|---|---|
| Writing | 22.0 (20.7 to 21.0 after 3,900 tokens) | 21.9 (1,000 tokens in one go) |
| Reading 1,497 / 1,498 tokens | | 882 / 945 |
| Reading 3,877 / 3,882 tokens | 1,050 / 1,047 | 855 / 921 |

Ready after 12 to 13 s. The run with the default settings came last, so a warmer cache may be part of its gain. Measured
with our own build of the same version (hexed 206f171d); the release package is a new build of it and has not run on that device.

# An earlier build (2026-12-25)

## How they were measured

| | |
|---|---|
| Machine | Snapdragon X2 Elite laptop (18 CPU cores), 32 GB memory, Linux 7.4 release candidate |
| DSP clock | 2,112 MHz; runs checked that it held |
| Model | Quasar IQ3_S, 16.6 GB, with a BF16 engram table; 8-bit cache |
| Drafting | none; with a drafter: [drafting.md](drafting.md) |
| Build | the default build for Quasar; the tables for reading are from a slightly earlier one |
| Time | measured on the DSP; the whole program adds about 0.2 ms per token |

## Reading the prompt

Tokens per second. Prompts are read in batches; the batch size is the number of tokens taken at once.

| Batch size | 16,000 tokens | 87,095 tokens |
|---|---|---|
| 2,048 | 1,869 | 1,688 |
| 4,096 | 2,116 | 1,850 |
| 8,192 | 2,267 | 1,980 |

16,000: median of three passes. 87,095: one pass each; three more passes at 4,096 gave 1,862 to 1,872. Engine
Eight different texts of about 4,500 tokens were read at 1,845 to 2,081
(batches of 2,048) and 2,006 to 2,301 (4,096).

## Writing, one token at a time

| Context before the first new token | ms per token | tokens per second |
|---|---|---|
| 1,920 | 23.79 | 42.0 |
| 8,192 | 24.65 | 40.6 |
| 86,845 | 25.27 | 39.6 |

Means of 6 to 10 passes each. The same engine varies by about 1 % between passes.

**A real chat is a little slower.** hexed wrote new text with temperature at 40 to 41 tokens per second at short context, on battery, with
nothing else running. While a browser, a file indexer and compilers were busy beside it, chats ran at about 37: the other programs
probably compete for memory and processor. These tables repeat the same text without temperature; a chat needs new entries of the
engram table from the SSD for every token.

## Accuracy against llama.cpp

Eight texts of 4,496 tokens: a story, C code, Python, JSON, Chinese, Japanese, Spanish and German. The last 400
positions of each are compared. **KLD** says how far the engine's token probabilities are from llama.cpp's on the CPU
(0 is identical). The yardstick is llama.cpp against itself using its other set of CPU kernels.

| Text | Engine, batches of 2,048 | Engine, batches of 4,096 | llama.cpp against itself |
|---|---|---|---|
| story | 0.0201 | 0.0237 | 0.0198 |
| C | 0.0039 | 0.0032 | 0.0026 |
| Python | 0.0061 | 0.0074 | 0.0049 |
| JSON | 0.0000 | 0.0000 | 0.0000 |
| Chinese | 0.0233 | 0.0222 | 0.0187 |
| Japanese | 0.0263 | 0.0263 | 0.0258 |
| Spanish | 0.0392 | 0.0354 | 0.0325 |
| German | 0.0134 | 0.0164 | 0.0121 |
| **All** | **0.0165** | **0.0168** | **0.0146** |

The engine's likeliest token is the same as llama.cpp's at 94.6% (2,048) and 94.7% (4,096) of positions. On one 16,000-token
text the distance was 0.030 to 0.036, depending on batch size. The engine is a little further from llama.cpp than
llama.cpp is from itself, most on Spanish.

## Qwen3 1.7B

From a test on 2026-12-22 with an earlier engine: Q4_0 weights, 8-bit cache with key
correction, 1,024 tokens.

| | Result |
|---|---|
| Time per token, sustained | 11.9 ms (84 tokens per second) |
| Mean KLD from an exact reference, eight texts | 0.0047 |
| Likeliest token same as the reference | 998 of 1,024 (llama.cpp: 997) |
| Per-layer cache similarity | below its 0.9999 target in all layers; accepted as a known limit |

## Compared with llama.cpp's speed

Left out on purpose: we have no measurement of both on this laptop with the same model file, context and conditions.

## Noise

One short pass varies by about 1.2%. Runs of the same engine differed by up to about 0.5 ms per token. Compare medians
of several passes, run in turns, and check the DSP clock.

## Repeating the measurements

1. Build as in [building.md](building.md), adding the options above to the engine build.
2. Run `out/quasar_gen --model MODEL.gguf --table TABLE.gguf --context N --prompt-file TEXT --gen-tokens 256`. The last
   line gives prompt and generation speed. The batch size is set with `QUASAR_BATCH` (needs a batch build).
3. Repeat at least three times with the same text and take the median.

The texts, the llama.cpp reference outputs and the run scripts are not published, so the accuracy table cannot yet be
reproduced from this repository.
