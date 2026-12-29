# Models

The aim is to run a wide variety of GGUF models. Today the engine behind `hexed` has **two layer sequences**, so two kinds of model run.
`hexed` as released refuses a file of another layout and says why. A build from source with the general loader
([development.md](development.md#models-of-the-universal-loader-in-hexed)) starts other families, too; on the NPU this was tried with one model, LFM3-1.7B.

## What runs today

| | Quasar (a fine-tuned Qwen4 35B-A3B) | Qwen3 1.7B |
|---|---|---|
| Architecture in the file | `qwen4exp` | `qwen3` |
| Layers | 40: GDN and sparse attention mixed, experts (256, 8 used), hyper-connections, engram table | 28: attention and dense feed-forward |
| Width, vocabulary | 2,048, 248,320 | 2,048, 151,936 |
| Tested files | IQ3_S, 16.6 GB (X2 Elite); IQ2_XXS, 11.9 GB (8 Elite); with an engram table ([where to get them](getting-models.md#where-to-get-quasar)) | Q4_0 |
| Weight formats in that file | Q8_0, Q3_K, IQ3_S, Q6_K, Q5_K, IQ3_XXS, IQ4_XS, Q4_K, IQ4_NL, BF16, F16, F32 | Q4_0, Q4_1, Q6_K, F32 |
| Files | one, or split into parts; the engram table may be in any of them or in a file of its own | one, or split into parts |
| Context | 32,768 by default; up to 94,924 tokens read in a test; the model itself allows 1,048,576 | 1,024, prompt and answer together |
| Drafter | DFlash2, with 8 or 4 bits ([drafting.md](drafting.md)) | none |
| Free memory | see [tuning.md](tuning.md#memory) | not measured |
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
reference is the mix of formats in the tested files above. Accuracy for files made mostly of other formats is **not
established**: an earlier test of many formats on Qwen3 missed some of its limits, and it has not been repeated since
the changes made to fix the cause.

Limits:

- NVFP4 and F8_E4M3 need their `.scale` tensors, which are not supported for Qwen4 models.
- Expert weights in BF16 or F32 are refused.
- A model split into several files (`NAME-00001-of-00003.gguf`) loads whichever part you name. All parts have to lie in one folder under their
  original names; a missing, damaged or foreign part is refused and named. A two-part Quasar (model and engram table) has run on the NPU of the 8 Elite;
  a model whose layers are split over files has only been tested on the processor.
- Reading prompts in batches needs tensor widths that are multiples of 256; otherwise prompts go one token at a time.

## The attention cache

The cache of past tokens is 8 bit (Q8). Quasar can also keep it in 5 or 4 bits (`--cache-type-k`, `--cache-type-v`): less memory, probably a
little less accurate ([tuning.md](tuning.md#smaller-cache)). Qwen3 uses Q8 with a correction for its keys that was fitted to Qwen3 1.7B only.

## The engram table

See [getting-models.md](getting-models.md#the-engram-table).

## What comes next

No dates. In rough order:

- More architectures in `hexed` itself.
- More formats tested for accuracy.

## Asking for a model

Open an issue with the address of the GGUF, its licence and the full output of `hexed describe`. Say what you want to
use it for and how much memory your machine has.
