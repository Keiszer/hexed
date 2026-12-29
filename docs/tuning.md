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

`--two-stage FILE` (config: `two-stage`) takes a small matrix made for exactly one model file and scores only the tokens that can matter: about 1 ms less a token. It is used
at temperature 0 or with `top-k` from 1 to 20, with no repetition or presence penalty, and is off without a file. **No such file is shipped**, and the scripts that make one are not published yet.

## Heat and battery

The NPU stays at full clock while hexed runs. `--ssd-awake` needs the SSD helper, which is not in the release packages ([security.md](security.md#the-ssd-helper)). End it when you do not use it; `--power-mode balanced` is slower and saves power, how much is not measured.
