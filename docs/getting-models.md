# Getting and making models

| Command | What it does |
|---|---|
| `hexed download` or `summon` | saves a model from Hugging Face unchanged |
| `hexed quantize` or `brew` | makes a smaller GGUF from a GGUF, or a drafter's files from its original weights |

Which models run: [models.md](models.md). The models are not ours: **read the licence of each** before you download, use or convert it.

## Where to get Quasar

Sizes and licences as the pages showed them on 2026-12-27; check them yourself.

| Page | What it has | Licence shown |
|---|---|---|
| [QUASAR-QAT/Swift-Qwen4-35B-A3B-GGUF](https://huggingface.co/QUASAR-QAT/Swift-Qwen4-35B-A3B-GGUF) | **The tested model.** `...-QUASAR-IQ3_S-00001-of-00002.gguf` (16.6 GB) for the X2 Elite, `...-QUASAR-IQ2_XXS-00001-of-00002.gguf` (11.9 GB) for the 8 Elite. Part 2 of both (11.5 GB) is the engram table in IQ4_NL. Folder `ngram`: the same table in BF16 (41 GB), IQ4_NL and Q8_0 | Apache 2.0 |
| [QUASAR-QAT/Qwen4-35B-A3B-GGUF](https://huggingface.co/QUASAR-QAT/Qwen4-35B-A3B-GGUF) | the same set for the base model, not tested | Apache 2.0 |

```sh
hexed download --hf QUASAR-QAT/Swift-Qwen4-35B-A3B-GGUF --target IQ3_S    # both parts, 28 GB
```

`--target IQ2_XXS` fetches the pair for the 8 Elite. Files fetched with a browser work too: compare size and checksum with the page.

## The engram table

Quasar looks up rows in a large table. It stays on the SSD; only the rows a token needs are read. It can be in the model file, in the
second part of a two-part model, or in a file of its own. hexed looks into the model file and its folder; if it lies elsewhere, name it with `--table`.
It checks that the table belongs to the model.

| Table | Size | State |
|---|---|---|
| part 2 of the pair above (IQ4_NL) | 11.5 GB | downloaded with the model and found by itself. Used on the Odin 3 Portal; **no speeds measured with it on the X2** |
| a BF16 table | 41 GB | the X2 speeds were measured with one that was converted on the development laptop from the weights of [another fine-tune](https://huggingface.co/nokeepai/Qwen4-35B-A3B-Unbound-GGUF) |
| `ngram/Swift-Qwen4-35B-A3B-ngram-BF16.gguf_file` on the Swift page | 41 GB | same format and settings by its header; not tried. Its name does not end in `.gguf`, so give it with `--table`, and it counts only if part 2 is not beside the model |

The table files on the Unbound page lack the settings hexed needs, and hexed refuses them under their own names.
The engine reads BF16 and IQ4_NL tables. Q8_0 and Q5_1 tables are not read.

## The drafter

Optional (on the 8 Elite new and little tested): a second model that guesses ahead ([drafting.md](drafting.md)). The tested one is
[quant-mind/Swift-Qwen4-35B-A3B-Dflash2-Agent](https://huggingface.co/quant-mind/Swift-Qwen4-35B-A3B-Dflash2-Agent) (0.8 GB, Apache 2.0 as shown there).
`hexed brew` turns its weights into the two files hexed reads:

```sh
M=~/.local/share/hexed/models
hexed download --hf quant-mind/Swift-Qwen4-35B-A3B-Dflash2-Agent --target safetensors
hexed brew $M/quant-mind/Swift-Qwen4-35B-A3B-Dflash2-Agent/model.safetensors \
  --for $M/QUASAR-QAT/Swift-Qwen4-35B-A3B-GGUF/Swift-Qwen4-35B-A3B-QUASAR-IQ3_S-00001-of-00002.gguf
```

`--quant Q4` makes the files about half as large (`model-Q4.df2`), which matters most on the 8 Elite ([drafting.md](drafting.md#setup)).

This makes `model.df2` and `model.books` (`--out NAME` for another name). It runs the main model on the processor and takes a few minutes.
The downloaded files have not been run through this whole chain in one go.

## Download

```sh
hexed download --hf UPLOADER/MODEL                              # list what there is
hexed download --hf UPLOADER/MODEL --target IQ3_S --dry-run     # show files and sizes
hexed download --hf UPLOADER/MODEL --target IQ3_S               # save it, all parts
```

| Option | Default | Meaning |
|---|---|---|
| `--target WHAT` | none: only a list | a type such as `Q4_K_M`, `safetensors`, or a full file name |
| `--out FOLDER` | `~/.local/share/hexed/models/UPLOADER/MODEL` | where to |
| `--revision NAME` | `main` | branch, tag or commit |
| `--hf-token -` | the variable `HF_TOKEN` | for private models and those with terms to accept; `-` asks for the token unseen |

- Every file is checked against the repository's checksum. After an interruption the same command goes on.
- Nothing that is there is overwritten, and nothing that was fetched is run.
- Do not type a token into the command itself: it would stay in your shell's history.
- Terms of gated models have to be accepted on the model's page; hexed does not do that.

## Quantize

```sh
hexed quantize MODEL-BF16.gguf --quant Q4_K_M
hexed quantize MODEL-BF16.gguf --quant IQ3_S --imatrix imatrix.gguf
hexed quantize MODEL-BF16.gguf --size 15G --dry-run
```

`hexed help quantize` lists all options. The result is the same as from llama.cpp's `llama-quantize`.

- Quantizing reads GGUF files only. Safetensors (except a drafter's, above), and quantizing straight from a repository, come later.
- Very small types need an importance matrix (`--imatrix`); the others work without, usually with some loss.
- A model that is quantized already is refused, unless you add `--allow-requantize`; that costs quality.
- It can make models that the engine cannot run yet. Models trained for a quantization, such as Quasar, can be better than what
  this makes from the original.

