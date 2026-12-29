# Internal flags, environment variables, build switches

For developers. What hexed itself can be set to: [config.md](config.md).

## Flags of the internal programs only

For trying and testing the engine. `hexed` does not have them; its own settings are in [config.md](config.md).

| Flag | What it does |
|---|---|
| `--prompt TEXT`, `--prompt-file F`, `--prompt-ids 1,2,3`, `--messages F` (Quasar) | the input, exactly one of these. F may be `-` for standard input |
| `--chat`, `--system TEXT`, `--no-think` (Qwen3) | use the chat format, set a system message |
| `--show-prompt` (Quasar), `--tokenize`, `--show-ids`, `--show-special`, `--quiet` | what is printed. `--tokenize` does not use the DSP |
| `--ignore-eos` | go on after the end of the text |
| `--engine SO` | DSP library (default: next to the program) |
| `--pack DIR` (Quasar) | weights packed beforehand; not with `--compact`, `--sessions` or `--load-threads` |
| `--scores F`, `--profile F` (Quasar) | write scores or timings, for tests |
| `--plan` (`quasar_gen`; not in the released package) | how the model would be split over NPU sessions, and the memory it needs |
| `--describe` (`hexrun`) | what a GGUF holds and whether it can run |
| `--show-command` (`hexrun`) | print the command it would start |
| `--plan-dir`, `--a1act` (Qwen3) | Qwen3 setup data; `hexrun` adds them |

## Environment variables

### For users

| Variable | What it does |
|---|---|
| `HF_TOKEN` | token for `hexed download` |
| `XDG_CONFIG_HOME`, `XDG_DATA_HOME`, `XDG_STATE_HOME`, `XDG_RUNTIME_DIR` | where hexed keeps the API key, models, logs and its lock |
| `HOST_ENGINE_POWER_MODE` | power level of the internal programs, same names as `--power-mode`; the flag wins |
| `HOST_ENGINE_SHARED_MEMORY`, `HEXED_API_KEY` | see [config.md](config.md) |
| `HEXED_CONFIG` | a config file in another place |

FastRPC has its own variables. Our test runs set `ADSP_LIBRARY_PATH` to the folder of the DSP library and
`LD_LIBRARY_PATH` to the folder of `libcdsprpc`.

### For tests only

**These can change results or timing. Leave them unset.**

| Variable | What it does |
|---|---|
| `QUASAR_BATCH` | reads prompts in batches of exactly this many tokens (0: one at a time) ; 0 reads one token at a time |
| `QUASAR_PREFILL` | parts of the faster prompt reading; 113519 on the X2 Elite, 110703 on the 8 Elite and 111 on older NPUs by default ([development.md](development.md)) |
| `QUASAR_PAIRS` | reads prompts two tokens at a time (1 or 2) |
| `QUASAR_GEN_HOP=old` | earlier way of passing a token between DSP sessions |
| `QUASAR_MOE_ANY`, `QUASAR_INT_OFF` | force the general expert block; turn off whole-number steps (profiled builds) |
| `QUASAR_SCORES_FROM`, `QUASAR_TIMES`, `QUASAR_PROFILE_FROM`, `QUASAR_DUMP_KV` | what the score, timing and cache outputs hold |
| `QUASAR_PICKS`, `QUASAR_PICKS_FROM` | record the rows the indexer chose |
| `QUASAR_GEN_TEST_PACKS` | stand-in weight packs |
| `QUASAR_NT`, `QUASAR_PT` | settings of the DSP test programs |

The older DSP test programs read further variables (`SC2_*`, `SC3_*`, among others); they do not belong to running a
model.

### For building

Set them in the environment or in `local.env` (copy of `local.env.example`).

| Variable | What it is |
|---|---|
| `HEXAGON_SDK_ROOT` | Hexagon SDK 6.7.0.0 |
| `CDSPRPC_DIR` | folder with `libcdsprpc.so` (fastrpc 1.0.10) |
| `LLAMA_BUILD`, `LLAMA_SRC`, `GGML_SRC`, `LLAMA_STATIC` | llama.cpp b12977: the installed build (`include/`, `lib/`), the source, its `ggml/` folder, and a static build folder |
| `FASTRPC_LICENSE` | licence file of fastrpc, copied into the finished folder |
| `HEXED_ENV` | another file in place of `local.env` |
| `FEX_MNT` | FEX root file system (default `$XDG_RUNTIME_DIR/llama-x86root`) |
| `HEXED_DSP_LOCK` | lock file that keeps builds and runs from overlapping (default `~/hexdsp.lock`) |
| `HEXED_LLAMA_ROOT`, `HEXED_MODELS`, `HEXED_REFS`, `QUASAR_DATA` | tests: models and reference data (not published) |
| `HEXED_IFACE`, `HEXED_SETUP_DATA`, `HEXED_QWEN3_RUNS`, `HEXED_KERNEL_TREES`, `HEXED_REF_HEADERS`, `HEXED_REF_TREE`, `HEXED_REF_TREE_688`, `HEXED_LOADER`, `HEXED_MOCK_BUILD`, `HEXED_MOCK_DATA`, `HEXED_PACK_B36` | outputs of earlier builds that some tests and builds reuse; see `local.env.example` |

Used by the build commands themselves: `KEEP_MNT=1` (required by the DSP library build), `SC3_SESSION_BUILD_DIR` (where
it goes), and for the host program `TWO_TOK=1`, `PP_BATCH=1`, `PP_PROF=1`, `PROF=1`.

## Build switches

These act **when the DSP library is built** (`candidate/engine/sc2/build_sc3_session.sh`), not when a model is started.
Set them to 1, or to 0 to leave one out. All other switches: [development.md](development.md).

Which model, and which defaults:

| You give | You get |
|---|---|
| `SC3_QWEN4_QUASAR=1` | Quasar with its default switches |
| `SC3_UNIVERSAL=1` | one library for Quasar, every model that is a list of steps, and Qwen3-1.7B |
| nothing, or only `SC3_x=0` | Qwen3-1.7B with its default switches |
| other switches without the two above | exactly what you give |
| `SC3_DEFAULTS=0` | exactly what you give, for Quasar too |

What each build switches on by itself:

| Switch | What it does | Quasar and shared library | Qwen3 alone | Needs |
|---|---|---|---|---|
| `SC3_ALL_FORMATS` | any supported weight format | on | on |  |
| `SC3_QWEN4_FA_OPT` | faster attention | on | - |  |
| `SC3_QWEN4_HC_OPT`, `SC3_QWEN4_HC_EARLY` | faster hyper-connections | on | - |  |
| `SC3_QWEN4_GDN_OPT2` | faster GDN step | on | - |  |
| `SC3_QWEN4_MOE_OPT` | faster expert block | on | - |  |
| `SC3_QWEN4_QSA_OPT` | faster indexer | on | - |  |
| `SC3_QWEN4_QSA_ATTN` | sparse attention; contexts above 2,048 tokens need it | on | - |  |
| `SC3_QWEN4_GDN_EARLY`, `SC3_QWEN4_GDN_LATE_Z`, `SC3_QWEN4_FA_EARLY` | weights loaded ahead | on | - |  |
| `SC3_TWO_TOK` | two tokens a pass; needed for batches | on | - |  |
| `SC3_PP_BATCH` | prompts in batches | on | - | `SC3_TWO_TOK` |
| `SC3_QWEN4_QSA_BLOCKS` | indexer and attention for whole batches | on | - | `SC3_QWEN4_QSA_OPT` |
| `SC3_QWEN4_QSA_Q8` | 8-bit keys for choosing rows | on | - | `SC3_QWEN4_QSA_BLOCKS` |
| `SC3_PP_INT` | whole-number matrix products in batches; results differ slightly | on | - | `SC3_PP_BATCH` |
| `SC3_QWEN4_FA_ROWS` | attention rows shared among threads | on | - | `SC3_QWEN4_FA_EARLY` |
| `SC3_QWEN4_MOE_LEAN`, `SC3_QWEN4_MOE_STREAM` | leaner expert block | on | - | stream needs lean |
| `SC3_QWEN4_GDN_LAZY` | state stored later in the GDN step | on | - | `SC3_QWEN4_GDN_LATE_Z` |
| `SC3_QWEN4_AHEAD` | each block loads the next one's first weights | on | - | `SC3_QWEN4_MOE_STREAM`, `SC3_QWEN4_GDN_LAZY`, `SC3_QWEN4_HC_EARLY` |
| `SC3_QWEN4_FA_TILES` | attention rows multiplied on the matrix unit | on | - | `SC3_QWEN4_FA_ROWS`, `SC3_QWEN4_AHEAD`, `SC3_QWEN4_QSA_Q8` |
| `SC3_MOE_ANY` | expert layers of other sizes | off | - | `SC3_QWEN4_QUASAR` |
| `SC3_M6_KV_Q8` | 8-bit key and value cache (corrected for Qwen3-1.7B) | own cache code | on |  |
| `SC3_LIVE_SEQ1024` | context of 1,024 tokens for Qwen3 | (set, not the Quasar limit) | on |  |
| `SC3_LIVE_SEQ32768` | 32,768 instead; not tested as a normal build | - | off | not with `SEQ1024` |

`SC3_QUASAR_FAST=0` leaves out the newer group (from `SC3_TWO_TOK` to `SC3_QWEN4_FA_TILES`, without the rows above it).

## How the speed developed (X2 Elite)

Writing one token at a time after 8,192 tokens of context went from 31.0 to 24.65 ms in the development of 2026-12-25, mostly by changes in
how the DSP waits for memory and moves data. Reading a 2,048-token prompt went from 35 tokens per second, one token at a time, to 955 in
batches of 1,920 on 2026-12-23, and to the figures in [benchmarks.md](benchmarks.md) with many later changes.

## Plan: quantizing with processor and NPU (`--convert-devices hybrid`)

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
