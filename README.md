# hexed

An inference engine for the Hexagon v81 DSP of the Snapdragon X2 Elite, on Linux. It loads GGUF models and runs
their matrix work on the DSP with its own HVX and HMX kernels; the host program drives it over FastRPC.

**Status: experimental research code, developed and tested on one laptop.** There is no server, no chat interface
and no `hexed` command yet. Today's programs are `hexrun` and `quasar_gen`, which take a prompt and print text.
Building needs Qualcomm's SDK and has only been done on that laptop.

Not affiliated with or endorsed by Qualcomm. Snapdragon and Hexagon are trademarks of their owners.

## Supported

| | |
|---|---|
| Hardware | Snapdragon X2 Elite (Hexagon v81). Other DSP versions are not supported or tested. |
| Operating system | Linux with FastRPC (`libcdsprpc`) |
| Models | Qwen4 35B-A3B "Quasar" layout in IQ3_S (main target); Qwen3-1.7B |
| Other shapes | Refused. The engine has only these two layer sequences. |

Models are not included. Check the licence of each model you download.

## State

Works today:
- Text in, text out for Quasar (`quasar_gen`), with chat templates, sampling by temperature and top-p, and a seed.
- Packing weights from the GGUF into DSP memory at load time.
- Contexts chosen at start (16,384 tokens by default, about 15 KB per token).

Not yet:
- Planned: `hexed here` (local server plus a terminal harness), `hexed everywhere` (server on the network),
  a config file, an OpenAI-style API, tool calls.
- Planned: an engine that stays loaded between requests.
- Prompt batches exist but are off by default and used only for tests.
- Qwen3 holds 1,024 tokens (prompt and answer) and needs setup files that are not in the repository.
- Output past 2,048 tokens has had only limited checking against a reference.

## Build

You need:
- Hexagon SDK 6.7.0.0 with Hexagon Tools 21.0.04, from Qualcomm, under Qualcomm's terms. It is not included.
- On an ARM64 host: FEX (the SDK tools are x86-64) and its root file system mounted at `$XDG_RUNTIME_DIR/llama-x86root`.
- llama.cpp build b12977: ggml headers and `libggml-cpu`, `libggml-base`.
- `libcdsprpc` from fastrpc 1.0.10 (the build checks its hash).
- gcc, g++, CMake, Python 3, bash.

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

Note: at this snapshot `quasar_gen` does not compile without `PP_BATCH` (`g_batch` is declared only with it), so
both steps turn batches on. The pair of commands above has not been run from a fresh clone.

## First run

Building does not need the DSP; running does.

```sh
out/quasar_gen --help
out/quasar_gen --model MODEL.gguf --tokenize --prompt "Hello"   # does not use the DSP, needs no table
out/quasar_gen --model MODEL.gguf --table TABLE.gguf --chat --prompt "What is a DSP?"
```

`--table` is the model's engram table (11.5 GB in IQ4_NL), a second GGUF. The weights and the context live in
ordinary memory; the development laptop has about 30 GB of RAM.

`hexrun` says what a GGUF needs and whether this engine can run it; it builds without the SDK:

```sh
gcc -O2 -Wall -Wno-misleading-indentation -o hexrun cli/hexrun.c cli/model_info.c
./hexrun --model MODEL.gguf --describe
```

Running a model through `hexrun` needs the folder `cli/build-universal.sh` makes, which needs Qwen3 setup data that
is not published.

## Measured speed

One laptop, Quasar IQ3_S. All figures come from `docs/development.md`; the run name is given. They are not
promises: they depend on the build switches, the context and the machine's clocks.

| What | Figure | Conditions | Run |
|---|---|---|---|
| Generation, default build | 26.00 ms per token (about 38 tokens/s) | 284-token text | 2026-12-23-a1-hc-decode-r4-dev |
| Generation, optional switches | 24.4 ms per token (about 41 tokens/s) | after 8,192 tokens; `FA_ROWS`, `MOE_LEAN`, `GDN_LAZY`, `MOE_STREAM`, `AHEAD` (off by default) | 2026-12-25-a1-newdma-dev |
| Same | 25.4 ms per token | after 86,845 tokens | 2026-12-25-a1-newdma-dev |
| Prompt reading, batches (off by default) | 1,527 tokens/s | 8,320-token text, batches of 4,096 | 2026-12-25-a1-ppnoclear-r2-dev, -r3-dev |
| Same | 1,140 tokens/s | 87,095 tokens, batches of 4,096 | 2026-12-25-a1-hmx-clear-dev |
| Loading | 8 to 10 s | packing from the GGUF | 2026-12-23-a1-quasar-iq3s-load-dev |

## Limits

One DSP, so one model and one run at a time. Weights packed for one kernel set do not work with another.
Results are not bit for bit the same between some build switches; see `docs/development.md`.

## Documentation

- `docs/development.md`: design rules, build switches, measurements, tests.
- `CONTRIBUTING.md`: how to change things.

## Known gaps

- The build has only been run on the development laptop.
- Qwen3 needs setup data, and several simulator and kernel tests need reference builds or packed weights (`HEXED_REFS`,
  `QUASAR_DATA`) that are not published. `test/kern_pairs.py` checks against sources that are not in this repository.

## Licence

MIT, see `LICENSE`. Third-party code keeps its own notices; see `THIRD_PARTY_NOTICES.md`.
