# Settings behind the measured speeds, and memory

The figures are in [benchmarks.md](benchmarks.md). Every setting here also works in the config file ([config.md](config.md)).

## X2 Elite

**The figures on this page are from `v0.1.0-pre.3`;** they have not been measured again with pre.4.

**Defaults:** context 32,768, prompt batches of 4,096, 8-bit cache, `burst` power mode, no drafting. The faster prompt reading of this
release (`QUASAR_PREFILL`) is on by itself on both chips; nothing to set.

**The reading speeds** (1,943 and 2,086 tokens per second) used batches of 4,096, a 4-bit cache, a context of 98,304 and no drafting:

```sh
hexed here -m MODEL.gguf --ctx-size 98304 --cache-type-k q4_0 --cache-type-v q4_0
```

**The figures with drafting** used a long context, larger batches and a drafter ([getting-models.md](getting-models.md#the-drafter)):

```sh
hexed here -m MODEL.gguf --ctx-size 200000 --ubatch-size 6144 --cache-type-k q4_0 --cache-type-v q4_0 \
  --model-draft FILE.df2 --draft-max 7
```

with the server's `conversations` at 2 and the power mode `burst`, both defaults. [drafting.md](drafting.md) recommends `--draft-max 5`;
7 is what was measured here.

The laptop's processor was limited to 2.8 GHz. Other programs busy beside hexed make chats slower.

## 8 Elite

```sh
hexed everywhere --host 127.0.0.1 --compact --ctx-size 4096 --ubatch-size 1536 --ram-headroom 0.5 \
  -m ...-IQ2_XXS-00001-of-00002.gguf --table ...-IQ2_XXS-00002-of-00002.gguf
```

The measurements set the batch with the test variable `QUASAR_BATCH=1536` and also used `-t 4`; `--ubatch-size` sets the same size (a size you set
is used or refused, never made smaller), but that option has not been run on the device. Batches of 2,048 did not fit there: only four
NPU connections were free.

## Memory

- Quasar IQ3_S needs about 20 GB **free** at 32,768 tokens and about 21 GB at 131,072; drafting adds about 460 MB.
- Memory grows with the context: about 15 KB per token with the 8-bit cache, about 11 KB with `q5_0`.
- When memory is short, hexed does not start and says how much it needs and how much there is. `--ram-headroom` keeps some free for other programs.
- On the 8 Elite only 459 MB stayed available for a moment while loading. Close other programs first.

## Smaller cache

`--cache-type-k` and `--cache-type-v` take `q8_0` (default), `q5_0` or `q4_0`. With both set:

| | `q5_0` | `q4_0` |
|---|---|---|
| Memory of the cache | about 30 % less | about 38 % less |
| Reading a prompt | 3 to 4 % slower (about 10 % at 87,000 tokens) | the same |
| Writing | the same | the same |
| Accuracy | probably a little lower (nll about +0.008 over four texts) | the same as `q5_0` |

## Output layer in two stages

The output layer weighs every token of the vocabulary, although sampling only looks at the best ones. With a small
matrix made for your model file, hexed scores only the tokens that can matter:

```sh
hexed brew MODEL.gguf --two-stage
```

This writes `MODEL.ts` beside the model (45 seconds for LFM3-1.7B, about 2.5 minutes for Gemma 4 26B, on two cores).
Give it with `--two-stage MODEL.ts`, or `two-stage` under the model's name in the config file. It works for models
whose width is a multiple of 256, up to 4,096, and is used at temperature 0 or with `top-k` from 1 to 128, where a
repetition or presence penalty's window counts towards the 128. In other cases, and when a choice is not certain, the
whole layer is calculated. That check is a matter of probability, not a proof: a token can in principle be missed.

Measured on the X2 Elite, without drafting, medians of six answers, the same texts both ways:

| Model | Whole output layer | Two stages |
|---|---|---|
| Gemma 4 26B Q4_0 | 36.4 tokens/s | 46.7 tokens/s |
| Quasar IQ3_S | 43.0 tokens/s | 45.6 tokens/s |
| LFM3-1.7B Q4_K_M | 93.4 tokens/s | 97.7 tokens/s |

Not measured on the 8 Elite.

## Experts read from the SSD

A model with experts that does not fit in memory can keep part of them on the SSD (`expert-ram`, [config.md](config.md);
not for Quasar). `auto`, the default, keeps all in memory if it can, after asking other programs for idle
memory for at most 20 seconds. It is much slower: LFM2.5-24B with 5.85 of 12.07 GB of experts in memory wrote 13 to 16
tokens a second on short questions and about 9 after a prompt of 8,800 tokens, against 54.7 and 44.6 with all of them in
memory. `hexed brew MODEL.gguf --repack` writes a copy of the model that reads experts faster; the speeds here are with
such a copy.

Those figures are from the X2 Elite. On the 8 Elite (AYN Odin 3, single runs), LFM2.5-24B IQ3_M with 7.9 of 12.1 GB of
experts in memory read 7,819 tokens at 557 tokens a second and wrote 9 to 11. `--repack` has not been checked there.

## Heat and battery

The NPU stays at full clock while hexed runs. `--ssd-awake` needs the SSD helper, which is not in the release packages ([security.md](security.md#the-ssd-helper)). End it when you do not use it; `--power-mode balanced` is slower and saves power, how much is not measured.
