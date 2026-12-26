# Models

The aim is to run a wide variety of GGUF models. Today the engine has **two layer sequences**, so two kinds of model run.
A file of another layout is refused with the reason, wherever it comes from.

## What runs today

| | Quasar (a fine-tuned Qwen4 35B-A3B) | Qwen3 1.7B |
|---|---|---|
| Architecture in the file | `qwen4exp` | `qwen3` |
| Layers | 40: GDN and sparse attention mixed, experts (256, 8 used), hyper-connections, engram table | 28: attention and dense feed-forward |
| Width, vocabulary | 2,048, 248,320 | 2,048, 151,936 |
| Tested file | IQ3_S, 16.6 GB ([where to get it](#where-to-get-quasar)), plus a BF16 engram table of 41 GB | Q4_0 |
| Weight formats in that file | Q8_0, Q3_K, IQ3_S, Q6_K, Q5_K, IQ3_XXS, IQ4_XS, Q4_K, IQ4_NL, BF16, F16, F32 | Q4_0, Q4_1, Q6_K, F32 |
| Files | one, or split into parts; the engram table may be in any of them or in a file of its own | one, or split into parts |
| Context | 32,768 by default; up to 87,095 tokens tested; the model itself allows 1,048,576 | 1,024, prompt and answer together |
| Free memory | about 19 GB at 16,384 tokens, 22 GB at 96,000 | not measured |
| Speed and accuracy | [benchmarks.md](benchmarks.md) | [benchmarks.md](benchmarks.md#qwen3-17b) |
| State of testing | most of the development and testing | an earlier engine version passed speed and accuracy tests; little use since |
| In `hexed` | yes | not connected yet; needs setup data that is not published |

Other fine-tunes and quantisations with exactly the same layout may run. They have not been tested.

## Sampling values

These decide how varied answers are. hexed takes them from the model file, unless a request or a setting says otherwise. The test
program `quasar_gen` ignores them and picks the likeliest token without `--temp`.

| | In the GGUF | `generation_config.json` | Maker's page, with reasoning | without reasoning |
|---|---|---|---|---|
| Quasar | temp 1.0, top-p 0.95, top-k 20 | not beside the tested file; [Qwen4 35B-A3B](https://huggingface.co/Qwen/Qwen4-35B-A3B) has the same three | 1.0 / 0.95 / 20 | 0.7 / 0.80 / 20, presence penalty 1.5 |
| Qwen3 1.7B | none | 0.6 / 0.95 / 20 ([page](https://huggingface.co/Qwen/Qwen3-1.7B)) | 0.6 / 0.95 / 20 | 0.7 / 0.8 / 20 |

"Maker" means the maker of the base model (Qwen). Values are temperature / top-p / top-k, read in December 2026.

## What the engine checks

A model runs only if layer count, width, head counts and sizes, vocabulary, rope base and normalisation epsilon match
one of the two sequences, and every tensor is one the engine knows. To see it:

```sh
hexed describe MODEL.gguf
```

It prints architecture, shape and layers, and whether the engine can run it. It only reads the file. It
does not promise good output: that needs a comparison with a reference.

## Weight formats

There are kernels for F32, F16, BF16, Q1_0, Q2_0, Q4_0, Q4_1, Q5_0, Q5_1, Q8_0, Q2_K, Q3_K, Q4_K, Q5_K, Q6_K, IQ1_S,
IQ1_M, IQ2_XXS, IQ2_XS, IQ2_S, IQ3_XXS, IQ3_S, IQ4_NL, IQ4_XS, MXFP4, NVFP4 and F8_E4M3. The list and measured kernel
times are in [kernel-pairs.tsv](kernel-pairs.tsv).

**A kernel is not the same as a tested model.** What has been compared as a whole model against llama.cpp or an exact
reference is the mix of formats in the two tested files above. Accuracy for files made mostly of other formats is **not
established**: an earlier test of many formats on Qwen3 missed some of its limits, and it has not been repeated since
the changes made to fix the cause.

Limits:

- NVFP4 and F8_E4M3 need their `.scale` tensors, which are not supported for Qwen4 models.
- Expert weights in BF16 or F32 are refused.
- A model split into several files (`NAME-00001-of-00003.gguf`) loads whichever part you name. All parts have to lie in one folder under their
  original names; a missing, damaged or foreign part is refused and named. Tested with split copies of the two models on the processor, not yet
  with a complete split model on the NPU.
- Reading prompts in batches needs tensor widths that are multiples of 256; otherwise prompts go one token at a time.

## The attention cache

The cache of past tokens is 8 bit (Q8). Quasar uses plain Q8. Qwen3 uses Q8 with a correction for its keys that was
fitted to Qwen3 1.7B only. For Quasar the cache takes about 15 KB per token of context. Smaller cache formats are not
available.

## The engram table

A GGUF with one tensor, `per_layer_token_embd.weight`, and the settings that say how rows are picked. It stays on the
disk; only the rows a token needs are read. The program reads it as **BF16** or **IQ4_NL**, without a separate scale
tensor, and checks that its settings match the model's. Q8_0 and Q5_1 tables are not read yet. It is only tested with a
standalone BF16 table.

## Where to get Quasar

Sizes and licences as shown on the pages in December 2026; check them yourself.

| Page | What it has | Licence shown |
|---|---|---|
| [QUASAR-QAT/Swift-Qwen4-35B-A3B-GGUF](https://huggingface.co/QUASAR-QAT/Swift-Qwen4-35B-A3B-GGUF) | **the tested model:** `Swift-Qwen4-35B-A3B-QUASAR-IQ3_S-00001-of-00002.gguf` (16.6 GB). Part 2 (11.5 GB) holds the engram table in IQ4_NL; a BF16 table (41 GB) is in the folder `ngram` | Apache 2.0 |
| [QUASAR-QAT/Qwen4-35B-A3B-GGUF](https://huggingface.co/QUASAR-QAT/Qwen4-35B-A3B-GGUF) | the same for the base model, not tested | Apache 2.0 |

The model works with an engram table in any quantisation, so parts can be combined freely. The engine reads BF16 and
IQ4_NL tables. Our tests used part 1 with a BF16 table; reading an IQ4_NL table such as part 2 has not been tried yet.
A table in the model's own files is found by itself, and so is one that fits in the same folder; otherwise give it with `--table`. The program
checks that it belongs to the model.

## What comes next

No dates. In rough order:

- Qwen3 up to its own context length (40,960 tokens for 1.7B).
- Qwen3 8B.
- More architectures, and more formats tested for accuracy.
- `hexed summon` and `hexed brew`, to download and to quantize models: [getting-models.md](getting-models.md).

## Asking for a model

Open an issue with the address of the GGUF, its licence and the full output of `hexrun --describe`. Say what you want to
use it for and how much memory your machine has.
