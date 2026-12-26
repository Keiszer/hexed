# Building the engine and trying it

For developers. The `hexed` command does not exist yet; until then the engine is started by two internal programs, which
will not be installed for users later:

| Program | Use |
|---|---|
| `quasar_gen` | runs Quasar: a prompt in, text out |
| `hexrun` | says what a GGUF holds and whether the engine can run it |

## What you need

- Hexagon SDK 6.7.0.0 with Hexagon Tools 21.0.04, from Qualcomm, under Qualcomm's terms. It is not included. See [sdk.md](sdk.md).
- On an ARM64 host: FEX (the SDK tools are x86-64) and its root file system mounted at `$XDG_RUNTIME_DIR/llama-x86root`.
- llama.cpp build b12977: ggml headers and `libggml-cpu`, `libggml-base`.
- `libcdsprpc` from fastrpc 1.0.10 (the build checks its hash).
- gcc, g++, CMake, Python 3, bash.

## Build

Machine paths come from the environment or from `local.env`:

```sh
cp local.env.example local.env    # then fill in HEXAGON_SDK_ROOT, CDSPRPC_DIR, LLAMA_BUILD, GGML_SRC
# 1. DSP library for Quasar, with prompt batches (see the note below)
KEEP_MNT=1 SC3_QWEN4_QUASAR=1 SC3_TWO_TOK=1 SC3_PP_BATCH=1 \
  SC3_SESSION_BUILD_DIR="$PWD/candidate/engine/sc2/build-sc3-session-quasar" \
  bash candidate/engine/sc2/build_sc3_session.sh
# 2. host program
TWO_TOK=1 PP_BATCH=1 bash cli/quasar/build-quasar.sh out candidate/engine/sc2/build-sc3-session-quasar
```

For the speeds in [benchmarks.md](benchmarks.md), add these to step 1; they are not the default yet:

```sh
SC3_QWEN4_QSA_BLOCKS=1 SC3_QWEN4_QSA_Q8=1 SC3_QWEN4_FA_ROWS=1 SC3_QWEN4_MOE_LEAN=1 SC3_QWEN4_GDN_LAZY=1 \
  SC3_QWEN4_MOE_STREAM=1 SC3_QWEN4_AHEAD=1 SC3_PP_INT=1
```

The commands above have not been run from a fresh clone yet.

## Run

Building does not need the DSP; running does.

```sh
out/quasar_gen --help
out/quasar_gen --model MODEL.gguf --tokenize --prompt "Hello"   # does not use the DSP, needs no table
out/quasar_gen --model MODEL.gguf --table TABLE.gguf --chat --prompt "What is a DSP?"
```

`--table` is the engram table of models that have one, a second GGUF. It stays on the disk; only the rows a token needs
are read. The weights and the context live in ordinary memory; the development laptop has about 30 GB.

Looking at a GGUF needs neither the SDK nor a DSP:

```sh
gcc -O2 -Wall -Wno-misleading-indentation -o hexrun cli/hexrun.c cli/model_info.c
./hexrun --model MODEL.gguf --describe
```

Running a model through `hexrun` needs the folder that `cli/build-universal.sh` makes, and that needs Qwen3 setup data
that is not published.

## Good to know

- Weights packed for one set of kernels do not work with another.
- Results are not bit for bit the same between some build switches; see [development.md](development.md).

## Known gaps

- The build has only been run on the development laptop.
- Qwen3 needs setup data, and several simulator and kernel tests need reference builds or packed weights (`HEXED_REFS`,
  `QUASAR_DATA`) that are not published. `test/kern_pairs.py` checks against sources that are not in this repository.
