# Getting and making models

| Command | What it does |
|---|---|
| `hexed download` or `summon` | saves a model from Hugging Face unchanged |
| `hexed quantize` or `brew` | makes a smaller GGUF from a GGUF |

Which models run: [models.md](models.md). Mind the licence of each model, for what you make from it, too.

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

- Reads GGUF files only. Safetensors, and quantizing straight from a repository, come later.
- Very small types need an importance matrix (`--imatrix`); the others work without, usually with some loss.
- A model that is quantized already is refused, unless you add `--allow-requantize`; that costs quality.
- It can make models that the engine cannot run yet. Models trained for a quantization, such as Quasar, can be better than what
  this makes from the original.

## Later: quantizing with processor and NPU (`--convert-devices hybrid`)

**Not built.** This is the plan, starting with Q4_K and then IQ3_S.

Quantizing is mostly a search: for every small block of weights, many scales are tried and the best is kept. IQ types
also search tables of allowed patterns. The NPU's vector units can do this search. Its matrix unit, which makes running a
model fast, is of little use for it. How much faster `hybrid` will be is open; it has not been measured.

| Step | Processor | NPU |
|---|---|---|
| Read headers, choose the format of every tensor | yes | |
| Read weights, unpack them, put them into shared memory | yes | |
| Search scales and codes | yes | yes |
| Put the results in order, write the file | yes | |

1. A tensor is cut into groups of rows. A group never spans two experts, because each expert has its own part of the
   importance matrix.
2. The groups go into one queue. Each device takes the next group when it is free, so the faster one does more.
3. The processor writes the results in their original order.

- **Formats without an NPU version** are done by the processor alone, and `brew` says so.
- **The same input has to give the same file.** The NPU can round differently from the processor, and then the file would
  depend on which device was faster. So either the NPU version gives exactly the processor's bytes, or the split is fixed
  beforehand and noted in the file.
- **There is no NPU-only mode,** because reading, preparing and writing always need the processor.
- **The NPU must be free:** `hybrid` does not start while a `hexed` server runs.
- **It has to earn its place:** errors no larger than the processor's, and faster than `cpu`. Otherwise it stays marked as
  experimental.
- Creating importance matrices is a separate job and not covered by this flag.
