# Speed and accuracy

All figures are from one laptop, in December 2026. They are not a promise for another machine.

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
`f845094d`, run `2026-12-25-a1-flat2-dev`. Eight different texts of about 4,500 tokens were read at 1,845 to 2,081
(batches of 2,048) and 2,006 to 2,301 (4,096).

## Writing, one token at a time

| Context before the first new token | ms per token | tokens per second |
|---|---|---|
| 1,920 | 23.79 | 42.0 |
| 8,192 | 24.65 | 40.6 |
| 86,845 | 25.27 | 39.6 |

Means of 6 to 10 passes each, runs `2026-12-25-a1-five-short` and `-five-long`. The same engine varies by about 1 % between passes.

**A real chat is a little slower.** hexed wrote new text with temperature at 40 to 41 tokens per second at short context, on battery, with
nothing else running. While a browser, a file indexer and compilers were busy beside it, chats ran at about 37: the other programs
probably compete for memory and processor. These tables repeat the same text without temperature; a chat needs new entries of the
engram table from the SSD for every token.

## How the speed developed

One token at a time after 8,192 tokens of context, all on 2026-12-25:

| ms per token | Run |
|---|---|
| 31.0 | start, in `2026-12-25-a1-farows-dev` |
| 28.8 | `2026-12-25-a1-farows-dev` |
| 27.5 | `2026-12-25-a1-wait-dev` (a fix in how the DSP waits for memory) |
| 25.5 | `2026-12-25-a1-wait-dev` (next change) |
| 24.4 | `2026-12-25-a1-newdma-dev` |
| 24.65 | `2026-12-25-a1-five-short`, after a repair of loops that could crash the NPU, which cost a little |

Reading a 2,048-token prompt went from 35 tokens per second one token at a time to 955 in batches of 1,920 on
2026-12-23, and to the figures above with many later changes.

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

The engine's likeliest token is the same as llama.cpp's at 94.6% (2,048) and 94.7% (4,096) of positions. Engine
columns: `2026-12-25-a1-flat2-dev`; llama.cpp column: `2026-12-25-a1-acc-texts-dev`, same texts. On one 16,000-token
text the distance was 0.030 to 0.036, depending on batch size. The engine is a little further from llama.cpp than
llama.cpp is from itself, most on Spanish.

## Qwen3 1.7B

From a test on 2026-12-22 with an earlier engine (`2026-12-22-a1-battery-r4`): Q4_0 weights, 8-bit cache with key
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
