# Building hexed

Only for those who want to make hexed from this source. If you have a finished hexed folder, go to [setup.md](setup.md).

Build it **on the Snapdragon X laptop itself**, under ARM64 Linux: that is the only way that has been tried. The scripts do not work
on an x86-64 PC yet.

## What you need

- Hexagon SDK 6.7.0.0 with Hexagon Tools 21.0.04, from Qualcomm, under Qualcomm's terms. It is not included. See [sdk.md](sdk.md).
- On an ARM64 host: FEX (the SDK tools are x86-64) and its root file system mounted at `$XDG_RUNTIME_DIR/llama-x86root`.
- llama.cpp b12977 three times: its source, an installed build with shared libraries (`include/`, `lib/`), and a static build folder
  (`-DBUILD_SHARED_LIBS=OFF`), which `hexed quantize` is made from.
- `libcdsprpc` from fastrpc 1.0.10 (the build checks its hash).
- gcc, g++, CMake, Python 3, bash.

## Build

Machine paths come from the environment or from `local.env`:

```sh
cp local.env.example local.env    # then fill in HEXAGON_SDK_ROOT, CDSPRPC_DIR, FASTRPC_LICENSE,
                                  # LLAMA_BUILD, LLAMA_SRC, LLAMA_STATIC, GGML_SRC

# 1. the NPU library for all models, about a minute
KEEP_MNT=1 SC3_UNIVERSAL=1 SC3_SESSION_BUILD_DIR="$PWD/candidate/engine/sc2/build-sc3-session-hexed" \
  bash candidate/engine/sc2/build_sc3_session.sh

# 2. the programs and everything they need, in one folder
WORK="$PWD/out/work" bash cli/hexed/dist.sh "$PWD/out/hexed" candidate/engine/sc2/build-sc3-session-hexed
```

`out/hexed` can then be used as described in [setup.md](setup.md#4-start). Building does not need the NPU.

Both commands were run from a fresh clone on the development laptop, with the outside parts already there; installing those from scratch
has not been tried. **Do not pass the folder on**: it holds paths of your machine, and what
Qualcomm's terms say about built files is not clear to us ([sdk.md](sdk.md)).

## For work on the engine

`HEXED=1 bash cli/quasar/build-quasar.sh OUT BUILD` also makes `quasar_gen`, a test program that answers one prompt and ends:

```sh
OUT/quasar_gen --help
OUT/quasar_gen --model MODEL.gguf --tokenize --prompt "Hello"   # does not use the NPU, needs no table
OUT/quasar_gen --model MODEL.gguf --table TABLE.gguf --chat --prompt "What is a DSP?"
```

Before a change to NPU code is used, read "Loops the DSP does not always end correctly" in [development.md](development.md).

## Good to know

- Weights packed for one set of kernels do not work with another.
- Results are not bit for bit the same between some build switches; see [development.md](development.md).

## Known gaps

- The build has only been run on the development laptop.
- Qwen3 needs setup data, and several simulator and kernel tests need reference builds or packed weights (`HEXED_REFS`,
  `QUASAR_DATA`) that are not published. `test/kern_pairs.py` checks against sources that are not in this repository.
