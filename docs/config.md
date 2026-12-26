# Settings: config file, flags, environment variables, build switches

**The `hexed` command and its config file do not exist yet.** This page describes what is planned and marks, for every
setting, whether it works today. Today the engine is started by the internal programs `quasar_gen` (Quasar) and
`hexrun`; see [building.md](building.md).

In the tables, state is:
- **today**: the internal programs have it. Where the name differs, today's name is given.
- **planned**: not built.

For flags that work today, range and default are what the code does now. A planned default is marked "planned".

## The config file (planned)

- Place: `~/.config/hexed/config.json` (`$XDG_CONFIG_HOME/hexed/config.json`). Another file: `--config FILE` or
  `HEXED_CONFIG`.
- Format: JSON with comments. `args` holds flags by their long name without dashes. `env` holds environment variables.
- Which value wins, first to last: a flag; a variable in your shell; `env` in the file; the file's entry for this model
  (`models`); the section of the command (`here`, `everywhere`); `args`; what was found out about the model; the built-in
  default.
- Setting the same thing in both `env` and `args` of one file is an error. So is an unknown key.
- Relative paths in the file count from the file's folder.

```jsonc
{
  "version": 1,
  "args": {
    // "model": "/path/to/model.gguf",
    // "table": "/path/to/engram-table.gguf",   // only if it is not found by itself
    "ctx-size": 32768,
    "predict": 8192,
    "ubatch-size": 4096,
    // "temp": 1.0, "top-p": 0.95, "top-k": 20,   // only to override the model's own values
    "reasoning-effort": "high",
    "compact": false,
    "sessions": 0,        // 0: as few as fit
    "threads": 0,         // 0: all
    "ssd-awake": 10
  },
  "env": { "HOST_ENGINE_POWER_MODE": "burst" },
  "here":       { "args": { "port": 0 } },          // 0: any free port
  "everywhere": { "args": { "host": "0.0.0.0", "port": 8642, "api-key-file": "api-key" } },
  "server": { "queue": 8, "max-request-mb": 8 },
  "harness": {                                      // Pi-Bolt, used by "here"
    "args": [],
    "env": { "PI_OFFLINE": "1" },
    "panel-key": "alt+s",
    "compaction": { "reserveTokens": 8192, "keepRecentTokens": 8000 }
  },
  "models": {
    // "my-model.gguf": { "args": { "ctx-size": 65536 } }
  }
}
```

`hexed simmer` (or `tune`) writes a file of the same format, which `here` and `everywhere` take with `--config`:

```jsonc
{
  "version": 1,
  "args": { "model": "/path/to/model.gguf", "ctx-size": 65536, "ubatch-size": 4096, "compact": false },
  "env":  { "HOST_ENGINE_POWER_MODE": "burst" },
  "simmer": { "date": "...", "engine": "...", "read_tok_s": 0, "write_tok_s": 0, "memory_gb": 0 }  // a record, not a setting
}
```

`hexed config list` (or `hexed grimoire list`, planned) is to print the lists below with each setting's default, current
value and where it comes from; `--json` for scripts. Program and documentation are to come from one table in the code.

## Flags

A flag given twice is an error.

### Model

| Flag | Config key | Value | Default | What it does | State |
|---|---|---|---|---|---|
| `-m`, `--model` | `model` | GGUF file | none, required | the model | today (`--model`, or `--gguf`) |
| `--table` | `table` | GGUF file | today: required by `quasar_gen`; planned: found by itself | engram table, for models that have one | today |
| `-a`, `--alias` | `alias` | text | planned: file name without `.gguf` | model name in the server | planned |

### Context and cache

| Flag | Config key | Value | Default | What it does | State |
|---|---|---|---|---|---|
| `-c`, `--ctx-size` | `ctx-size` | 16 to 1,048,576, and at most the model's limit; rounded up to 16 | 16,384; 2,048 in a build without sparse attention. Planned: 32,768 | tokens for prompt and answer together; about 15 KB each | today (`--context`, Quasar). Qwen3 is fixed when building |
| `--cache-type-k` | `cache-type-k` | `q8_0` | `q8_0` | format of cached keys | planned as a flag; `q8_0` is what the engine does |
| `--cache-type-v` | `cache-type-v` | `q8_0` | `q8_0` | format of cached values | planned as a flag; other formats are planned later |

### Speed and memory

| Flag | Config key | Value | Default | What it does | State |
|---|---|---|---|---|---|
| `-ub`, `--ubatch-size` (`-b`, `--batch-size`) | `ubatch-size` | 0, or an even number 4 to 8,192 | today off; planned 4,096 | reads a prompt in batches | today only in a build with batches, through the test variable `QUASAR_BATCH` |
| `-t`, `--threads` | `threads` | 1 to 64 | all available | processor threads that pack the weights while loading (not generation threads) | today (`--load-threads`) |
| `--compact` | `compact` | on or off | off | smallest kernels: less memory, slower | today |
| `--sessions` | `sessions` | 2 to 10; in the file 0 means automatic | as few as fit | DSP sessions the layers are spread over | today |
| `--power-mode` | (use `env`) | `burst`, `high_performance`, `sustained_high_performance`, `balanced`, `low_balanced`, `high_power_saver`, `power_saver`, `low_power_saver` (`default` = `burst`) | `burst` | clock and voltage of the DSP | today |
| `--ssd-awake` | `ssd-awake` | 0 to 86,400 seconds, `always`, `off` | 10 | keeps the SSD out of sleep during and after a request; needs the helper in `cli/ssd-awake` | today |

### Sampling

| Flag | Config key | Value | Default | What it does | State |
|---|---|---|---|---|---|
| `-n`, `--predict` (`--n-predict`) | `predict` | today 1 to 1,048,576 (Qwen3: to 1,024) | 256; planned 8,192 | most tokens in one answer | today (`--gen-tokens`) |
| `--temp` | `temp` | 0, or 0.01 to 100 | today 0 (always the likeliest token); planned: the model's own | randomness | today |
| `--top-p` | `top-p` | above 0 to 1 | today 1; planned: the model's own | sample only from the likeliest tokens holding this share; today refused unless `--temp` is above 0 | today |
| `--top-k` | `top-k` | 0 (off) or more | planned: the model's own, else 20 | sample only from this many of the likeliest tokens | planned |
| `--min-p` | `min-p` | 0 (off) to 1 | planned: the model's own, else 0 | drop tokens less likely than this share of the likeliest one | planned |
| `--presence-penalty` | `presence-penalty` | -2 to 2 | planned: the maker's value, else 0 | makes words that already occurred less likely | planned |
| `--repeat-penalty`, `--repeat-last-n` | same names | numbers | planned: the model's own, else off | makes repetitions less likely, looking back this many tokens | planned |
| `-s`, `--seed` | `seed` | whole number | random, printed | repeatable sampling | today (`--seed`) |

**Where the sampling values are to come from (planned),** first one found, for each value by itself: the request; a flag;
the config file; the GGUF (`general.sampling.*`, the same keys that llama.cpp reads); a `generation_config.json` beside
it; what the maker recommends for this kind of model; and at last temperature 1.0, top-p 0.95, top-k 20. Quasar's GGUF,
for example, holds temperature 1.0, top-p 0.95, top-k 20. Today the internal programs ignore these keys.

### Chat and reasoning

| Flag | Config key | Value | Default | What it does | State |
|---|---|---|---|---|---|
| `--chat-template-file` | `chat-template-file` | Jinja file | the model's own | prompt format | today (`--chat-template`, Quasar) |
| `--chat-template-kwargs` | `chat-template-kwargs` | JSON object | none | extra template variables | today (`--template-vars`, Quasar) |
| `--reasoning-effort` | `reasoning-effort` | Quasar's template: `xhigh`, `high`, `low`, `off` | the template's (`high`) | how much to reason first | today (`--effort`, Quasar, with `--chat`). Qwen3 has `--no-think` |

### Server

| Flag | Config key | Value | Default | What it does | State |
|---|---|---|---|---|---|
| `--host` | `host` | address | `127.0.0.1` for `here` (fixed), `0.0.0.0` for `everywhere` | where to listen | planned |
| `--port` | `port` | 1 to 65,535 | any free one for `here`, 8642 for `everywhere` | port | planned |
| `--api-key` | (none) | text | none | key; other users of the machine can see it in the process list | planned |
| `--api-key-file` | `api-key-file` | file | `~/.config/hexed/api-key`, made on first start | key for `everywhere` | planned |
| `--no-auth` | not allowed in the file | on | off | no key; anyone who can reach the port can use it | planned |
| (config only) | `server.queue` | number | 8 | requests waiting behind the running one | planned |
| (config only) | `server.max-request-mb` | number | 8 | largest request | planned |

### Pi-Bolt (`here`)

| Flag | Config key | Value | Default | What it does | State |
|---|---|---|---|---|---|
| `-- ARGS...` | `harness.args` | Pi-Bolt options | none | passed to Pi-Bolt. `--agent-dir`, `--provider`, `--model`, `--api-key` are refused | planned |
| (config only) | `harness.env` | variables | `PI_OFFLINE=1` | environment of Pi-Bolt only | planned |
| (config only) | `harness.panel-key` | key | `alt+s` | shows and hides the statistics panel (also `/stats`) | planned |
| (config only) | `harness.compaction` | two token counts | 8,192 reserved, 8,000 kept | when Pi-Bolt shortens the conversation | planned |

### Monitor

| Flag | Config key | Value | Default | What it does | State |
|---|---|---|---|---|---|
| `--no-monitor` | `no-monitor` | on or off | off | `everywhere` prints log lines instead of the monitor | planned |
| `--url` | (none) | address | the running server | `haunt` / `monitor`: which server to watch | planned |

### Simmer (`tune`)

| Flag | Value | Default | What it does | State |
|---|---|---|---|---|
| `MODEL.gguf` or `-m`, `--table`, `-c`, `--cache-type-k`, `--cache-type-v` | as above | as above | fixed by you; simmer never changes them | planned |
| `--mode` | `fast`, `efficient` | `fast` | aim: fastest answers, or least energy | planned |
| `--prompt-tokens`, `--answer-tokens` | numbers | 8,000 and 500 | size of the request it measures with | planned |
| `--reserve` | size | 1.5G | memory left for other programs | planned |
| `--max-power-mode` | a power level | `burst` | upper limit | planned |
| `--results` | `checked`, `exact` | `checked` | only tested settings, or only settings with identical results | planned |
| `--time` | duration | 15m | stop then and take the best so far | planned |
| `-o`, `--output` | file | `MODEL.hexed.json` | config file to write | planned |
| `--force` | on | off | replace that file | planned |
| `--dry-run` | on | off | only list what would be tried | planned |

### Logging and general

| Flag | Config key | Value | Default | What it does | State |
|---|---|---|---|---|---|
| `--config` | (none) | file | see above | config file | planned |
| `--log-file` | `log-file` | file | planned: `~/.local/state/hexed/hexed.log` | engine and server log | today (`--log`; further DSP sessions write FILE.2, FILE.3, ...) |
| `-h`, `--help` | | | | help | today |

llama.cpp flags that have no meaning here (`--jinja`, `--metrics`, `-ngl`, `-fa`) are to be accepted with a note; `-np`
only with 1; `-md` is kept for drafting later. Planned.

### Flags of the internal programs only

For trying and testing the engine. `hexed` is not planned to have them.

| Flag | What it does |
|---|---|
| `--prompt TEXT`, `--prompt-file F`, `--prompt-ids 1,2,3`, `--messages F` (Quasar) | the input, exactly one of these. F may be `-` for standard input |
| `--chat`, `--system TEXT`, `--no-think` (Qwen3) | use the chat format, set a system message |
| `--show-prompt` (Quasar), `--tokenize`, `--show-ids`, `--show-special`, `--quiet` | what is printed. `--tokenize` does not use the DSP |
| `--ignore-eos` | go on after the end of the text |
| `--engine SO` | DSP library (default: next to the program) |
| `--pack DIR` (Quasar) | weights packed beforehand; not with `--compact`, `--sessions` or `--load-threads` |
| `--scores F`, `--profile F` (Quasar) | write scores or timings, for tests |
| `--describe` (`hexrun`) | what a GGUF holds and whether it can run |
| `--show-command` (`hexrun`) | print the command it would start |
| `--plan-dir`, `--blobs`, `--a1act` (Qwen3) | Qwen3 setup data; `hexrun` adds them |

## Environment variables

### For users

| Variable | What it does | State |
|---|---|---|
| `HOST_ENGINE_POWER_MODE` | power level, same names as `--power-mode`; the flag wins | today |
| `HOST_ENGINE_VERBOSE` | if set, the tokenizer prints all its messages | today |
| `HEXED_API_KEY` | API key; wins over the key file | planned |
| `HEXED_CONFIG` | config file to use | planned |
| `XDG_CONFIG_HOME`, `XDG_DATA_HOME`, `XDG_STATE_HOME`, `XDG_RUNTIME_DIR` | where `hexed` keeps config, data, logs and its lock | planned |

FastRPC has its own variables. Our test runs set `ADSP_LIBRARY_PATH` to the folder of the DSP library and
`LD_LIBRARY_PATH` to the folder of `libcdsprpc`.

### For tests only

**These can change results or timing. Leave them unset.**

| Variable | What it does |
|---|---|
| `QUASAR_BATCH` | reads prompts in batches of up to this many tokens (today the only way to use batches) |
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
| `LLAMA_BUILD`, `GGML_SRC` | llama.cpp b12977: the build (`include/`, `lib/`) and the source's `ggml/` folder |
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
| `SC3_UNIVERSAL=1` | one library for Quasar and Qwen3-1.7B |
| nothing, or only `SC3_x=0` | Qwen3-1.7B with its default switches |
| other switches without the two above | exactly what you give |
| `SC3_DEFAULTS=0` | exactly what you give, for Quasar too |

The column "planned default" lists the switches of the build preset `q8ppahdint` (`sim-test/b.sh`), the fastest tested
combination, which is **planned** to become what a Quasar build does by itself. Today you have to set them.

| Switch | What it does | Quasar today | Planned default | Qwen3 today | Needs |
|---|---|---|---|---|---|
| `SC3_ALL_FORMATS` | any supported weight format | on | on | on | |
| `SC3_QWEN4_FA_OPT` | faster attention | on | on | - | |
| `SC3_QWEN4_HC_OPT`, `SC3_QWEN4_HC_EARLY` | faster hyper-connections | on | on | - | |
| `SC3_QWEN4_GDN_OPT2` | faster GDN step | on | on | - | |
| `SC3_QWEN4_MOE_OPT` | faster expert block | on | on | - | |
| `SC3_QWEN4_QSA_OPT` | faster indexer | on | on | - | |
| `SC3_QWEN4_QSA_ATTN` | sparse attention; contexts above 2,048 tokens need it | on | on | - | |
| `SC3_QWEN4_GDN_EARLY`, `SC3_QWEN4_GDN_LATE_Z`, `SC3_QWEN4_FA_EARLY` | weights loaded ahead | on | on | - | |
| `SC3_TWO_TOK` | two tokens a pass; needed for batches | off | on | - | |
| `SC3_PP_BATCH` | prompts in batches | off | on | - | `SC3_TWO_TOK` |
| `SC3_QWEN4_QSA_BLOCKS` | indexer and attention for whole batches | off | on | - | `SC3_QWEN4_QSA_OPT` |
| `SC3_QWEN4_QSA_Q8` | 8-bit keys for choosing rows | off | on | - | `SC3_QWEN4_QSA_BLOCKS` |
| `SC3_PP_INT` | whole-number matrix products in batches; results differ slightly | off | on | - | `SC3_PP_BATCH` |
| `SC3_QWEN4_FA_ROWS` | attention rows shared among threads | off | on | - | `SC3_QWEN4_FA_EARLY` |
| `SC3_QWEN4_MOE_LEAN`, `SC3_QWEN4_MOE_STREAM` | leaner expert block | off | on | - | stream needs lean |
| `SC3_QWEN4_GDN_LAZY` | state stored later in the GDN step | off | on | - | `SC3_QWEN4_GDN_LATE_Z` |
| `SC3_QWEN4_AHEAD` | each block loads the next one's first weights | off | on | - | `SC3_QWEN4_MOE_STREAM`, `SC3_QWEN4_GDN_LAZY`, `SC3_QWEN4_HC_EARLY` |
| `SC3_MOE_ANY` | expert layers of other sizes | off | off | - | `SC3_QWEN4_QUASAR` |
| `SC3_M6_KV_Q8` | 8-bit key and value cache (corrected for Qwen3-1.7B) | own cache code | own cache code | on | |
| `SC3_LIVE_SEQ1024` | context of 1,024 tokens for Qwen3 | (set, not the Quasar limit) | | on | |
| `SC3_LIVE_SEQ32768` | 32,768 instead; not tested as a normal build | - | - | off | not with `SEQ1024` |

Batches need the host program built to match: `TWO_TOK=1 PP_BATCH=1 bash cli/quasar/build-quasar.sh ...`.
