# Settings of hexed

Made by cli/hexed/test/config_page.py from the program; change the table in cli/hexed/settings.cpp instead.

## Commands

```
  here                    a server for this machine only, with Pi-Bolt or Pi as the program to talk to
  everywhere              a server that other machines can reach, protected by a key
  tune         simmer     finds the best settings for this machine and writes a config file
  describe     scry       shows what a model file holds and whether it can run
  download     summon     fetches a model from Hugging Face
  quantize     brew       makes a smaller GGUF from a model, or a drafter's files from its original weights
  monitor      haunt      watches the running server; leaving it does not stop the server
  status       omen       one line about the running server
  stop         banish     ends the running server
  config       grimoire   shows the settings in force, or writes the config file
  extensions   familiars  chooses which extensions of your own Pi "hexed here" loads
  help                    this overview, or all about one command
  version                 the version of this program
```

## Order

The first one that sets a value wins: flag, variable of your shell, the model's own file, `env` in the config file, `models` entry there, section of the command, `args`, what fits the model, built-in value.
`hexed config show` tells where every value comes from.

## A file for every model

`configs/config.json` holds what counts for the machine and the server. Each model has a file of its own beside it, in `configs/models`; hexed makes it once the model has been loaded for the first time. (If hexed is not deployed as a folder: `~/.config/hexed/config.json` and `~/.config/hexed/models`.)

| Model | File |
|---|---|
| `gemma-4-26B_q4_0-it.gguf` | `gemma4-26b-a4b-q4_0.json` |
| `LFM3-1.7B-Q4_K_M.gguf` | `lfm3-1.7b-q4_k_m.json` |

```json
{
  "version": 1,
  "args": { "model": "/path/to/models/LFM3-1.7B-Q4_K_M.gguf", "ctx-size": 65536, "temp": 0.5 },
  "everywhere": { "args": { "port": 8080 } }
}
```

- **A new model** starts with what fits it: hexed's defaults and the model's own sampling values. In `config.json` the settings of the groups *Loading*, *Drafting* and *Answers* below, `ubatch-size`, `two-stage` and `alias` only count for the model that is named there; they are copied into its file when that is made. Everything else in it (power, network, log, `ram-headroom`, `threads`, `shared-memory`) counts for all models.
- **Which one is loaded:** `--config lfm3-1.7b-q4_k_m` (with or without `.json`), or `-m FILE` for the one that belongs to that model. With neither, the one loaded last, by `here` or `everywhere`.
- **An entry under `models` in `config.json`** still counts. It is copied into the model's file when that is made, and can be deleted then.
- **Options are saved:** what you give `hexed here` or `hexed everywhere` goes into the model's file when the model is ready, and counts from then on. Only these values change; your remarks (`// ...`) stay. `host` and `port` are kept apart for each command. To take a value back, change the file or give the option again.
- **Never saved:** `--api-key`, `--no-auth`, `--no-sandbox`, `--sandbox-access` and `--network-access`.
- **Several for one model:** `--config quick -m FILE -c 8192` makes `quick.json`. You can rename the files; hexed finds them by the model they name.
- **Without all this:** `--fresh` uses `config.json` and the options given now, and saves nothing.
- **A file elsewhere:** `--config` with a path (`/path/to/x.json`, `./x.json`) loads that file alone, in place of `config.json` and the model's file. hexed uses it again at the next start and never changes it.

## Loading the model: what it takes in memory

Read once, when the model is loaded. A change needs a new start.

| Flag | In the config file | Default | Values | Meaning |
|---|---|---|---|---|
| `-m, --model` | `model` |  |  | GGUF file to load |
| `--table` | `table` |  |  | engram table, only for models with engram layers and only if it is not found by itself |
| `-c, --ctx-size` | `ctx-size` | `32768` | 16 to 1048576 | tokens of context, prompt and answer together, rounded up to a multiple of 16; about 15 KB of memory each, 11 KB with q5_0 for keys and values |
| `-ctk, --cache-type-k` | `cache-type-k` | `"q8_0"` | f16, q8_0, q5_0, q4_0 | format of the cached keys, from exact to small; f16 is not rounded and only there for reference, to compare the others with; Quasar does not have it. The ones below q8_0 save more memory in long contexts; how much accuracy they cost depends on the model |
| `-ctv, --cache-type-v` | `cache-type-v` | `"q8_0"` | f16, q8_0, q5_0, q4_0 | format of the cached values; as for the keys |
| `--cache-rotation` | `cache-rotation` | `"on"` | on, off | with cached keys in q8_0, q5_0 or q4_0: rotates them before they are rounded, so that a few large numbers cost less accuracy. Not for f16, which is not rounded, and not for Quasar |
| `--compact` | `compact` | `false` |  | smaller kernels: less memory, slower |
| `--sessions` | `sessions` | `0` | 0 to 10 | DSP sessions, 0 or 2 to 10; 0: as few as fit. More sessions are slower |
| `--shared-memory` | `shared-memory` | `"on"` | on, off | one work area for all DSP sessions, which never work at the same time: about 560 MB less with two sessions; off: one for each, as before; also the variable `HOST_ENGINE_SHARED_MEMORY` |
| `--ram-headroom` | `ram-headroom` |  | 0 to 64 | GB of memory that stay free beside the model; idle memory of other programs goes to zram and swap for it. Given: at least that much, or no start; otherwise 1, or what the others can give up |
| `--expert-ram` | `expert-ram` | `"auto"` | 0.1 to 1024 | for models with experts: how much of them lies in memory; the others are read from the SSD when an answer needs them, which makes it slower. auto: all, or as many as fit once other programs have given up idle memory; free: as many as fit without that; or a number of GB, to keep memory for other programs. Not for Quasar yet |
| `-t, --threads` | `threads` | `0` | 0 to 64 | threads that pack the weights while loading; 0: all |

**Models other than Quasar** ignore `model-draft`, `draft-text`, `two-stage`, `compact`, `table`, `load-power-mode`,
`threads` and `ssd-awake`, and take at most 8192 for `ubatch-size`.

**Which cache format.** The cache grows with the context, not with the text: `ctx-size` tokens are set aside at the start. `q8_0` is the default of every model. `f16` is not rounded: it is there for reference, to see what another format costs a model, and Quasar does not have it. Against `f16`, `q8_0` takes 53 % of the memory, `q5_0` 34 % and `q4_0` 28 %; reading and writing are a little slower with all three.

- `q8_0`: close to `f16` in every model tried here, as close as llama.cpp's own `q8_0`. The models with experts from LFM2.5 differ most: they choose another word now and then, but rate a given text the same.
- `q5_0`: fine for Quasar, LFM, Llama 3.2 and Gemma 4; Qwen3 loses a little.
- `q4_0`: fine for Quasar, usable for LFM and Llama 3.2; Gemma 4 loses a little, Qwen3 clearly.
- Qwen2.5-0.5B is not usable with either of the last two.

These come from short comparisons with `f16` on a few texts, so try your own texts before you rely on a small format.

## Speed, power and the SSD

How the machine works while hexed runs.

| Flag | In the config file | Default | Values | Meaning |
|---|---|---|---|---|
| `-b, -ub, --ubatch-size` | `ubatch-size` | `4096` | 0 to 16384 | prompt tokens read together, an even number from 4; 0 reads one at a time. A size you set is used or refused, with what would fit; without one hexed takes the largest that fits and says so |
| `--two-stage` | `two-stage` |  |  | small matrix of the output layer (.ts), made for exactly one model file: scores only the tokens that can matter, about 1 ms less for every token written. hexed brew --two-stage makes it. Not set: the one that lies beside the model, if there is one; "": none. Used when top-k, plus the window of a repetition penalty, is 128 or less, or when only min-p cuts |
| `--power-mode` | `power-mode` | `"burst"` | burst, high_performance, sustained_high_performance, balanced, low_balanced, high_power_saver, power_saver, low_power_saver | clock and voltage of the DSP; also the variable `HOST_ENGINE_POWER_MODE` |
| `--load-power-mode` | `load-power-mode` |  | burst, high_performance, sustained_high_performance, balanced, low_balanced, high_power_saver, power_saver, low_power_saver | the same while the model loads, for example low_power_saver against heat; otherwise power-mode counts there, too |
| `--ssd-awake` | `ssd-awake` | `10` | 0 to 86400 | seconds the SSD stays awake after an answer, or always, or off; needs the helper |

## Drafting

Faster writing by guessing ahead: [drafting.md](drafting.md).

| Flag | In the config file | Default | Values | Meaning |
|---|---|---|---|---|
| `-md, --model-draft` | `model-draft` |  |  | drafter's file (.df2, with its .books beside it): a small second model guesses tokens, the model checks them; faster for most texts, the same probabilities. Not set: the one that lies beside the model, if there is one; "": none |
| `--draft-text` | `draft-text` | `false` |  | guess from the conversation itself: text that comes again is written faster; needs no second model, and is always on with one |
| `--draft-mtp` | `draft-mtp` | `true` |  | guess with the draft layer (MTP) that some model files hold, such as Qwen3.8-27B: faster writing, reading about 3 % slower, more memory by that layer's size; needs no second file, and guesses from the conversation, too. Without effect if the file has none, and with Quasar |
| `--draft-max` | `draft-max` | `5` | 0 to 7 | most tokens guessed at a time; 0: no drafting |

Drafting works with Quasar only.

## Answers

What the model writes. A request to the server may give its own values.

| Flag | In the config file | Default | Values | Meaning |
|---|---|---|---|---|
| `-n, --predict` | `predict` |  | 1 to 1048576 | most tokens of one answer; a request may ask for fewer. Default: half the context |
| `--temp` | `temp` |  | 0 to 100 | temperature; 0 always takes the most likely token; otherwise the model's own value |
| `--top-p` | `top-p` |  | 0 to 1 | sample from the most likely tokens that together reach this share; otherwise the model's own value |
| `--top-k` | `top-k` |  | 0 to 1000000 | sample from this many tokens at most, 0 for all; otherwise the model's own value |
| `--min-p` | `min-p` |  | 0 to 1 | leave out tokens less likely than this share of the most likely one; otherwise the model's own value |
| `--repeat-penalty` | `repeat-penalty` |  | 0.01 to 100 | above 1: make repeated tokens less likely; otherwise the model's own value |
| `--repeat-last-n` | `repeat-last-n` |  | 0 to 1048576 | how many of the last tokens count as repeated |
| `--presence-penalty` | `presence-penalty` |  | -2 to 2 | above 0: make tokens that already occurred less likely |
| `-s, --seed` | `seed` |  | 0 to 9007199254740991 | makes sampling repeatable; otherwise random |
| `--reasoning-effort` | `reasoning-effort` |  | xhigh, high, low, off | how much the model reasons before it answers; otherwise its template decides |
| `--chat-template-file` | `chat-template-file` |  |  | Jinja chat template instead of the model's own |
| `--chat-template-kwargs` | `chat-template-kwargs` |  |  | extra variables for the template, a JSON object |

## Server and network

How programs reach the model, and what is written down.

| Flag | In the config file | Default | Values | Meaning |
|---|---|---|---|---|
| `--host` | `host` |  |  | address to listen on: 0.0.0.0 for everywhere; here takes only 127.0.0.1 |
| `--port` | `port` |  | 0 to 65535 | port to listen on: 8642 for everywhere; 0 takes any free one, as here does |
| `-a, --alias` | `alias` |  |  | model name in the API; otherwise the file name without .gguf |
| `--api-key` | not allowed |  |  | key that clients must send; others can see it in the process list, so prefer the key file (only everywhere); also the variable `HEXED_API_KEY` |
| `--api-key-file` | `api-key-file` |  |  | file with the key; made on the first start (only everywhere) |
| `--no-auth` | not allowed |  |  | no key: everyone who can reach this machine can use the model (only everywhere) |
| `--no-monitor` | `no-monitor` |  |  | log lines instead of the monitor (only everywhere) |
| `--log-file` | `log-file` |  |  | log of the engine and the server; new lines are added at the end |

## Only `hexed here`: Pi, its window and its sandbox

What the coding agent sees and can reach: [here.md](here.md).

| Flag | In the config file | Default | Values | Meaning |
|---|---|---|---|---|
| `--tui` | `tui` | `"last"` | last, pi-bolt, pi | the program in the terminal: Pi-Bolt or plain Pi; last: with both installed the one you started last (only here) |
| `--network-access` | not allowed | `"listed"` | listed, open, off | websites for Pi in its sandbox: those listed in the config file, every public one, or none; wins over harness.network-access there (only here) |
| `--sandbox-access` | not allowed |  |  | what of yours the sandbox may use, separated by commas: shell (shell settings), git (name and settings), ssh (your keys through the SSH agent), github (your login, as a token the model could read), or all; adds to harness.access in the config file (only here) |
| `--no-sandbox` | not allowed |  |  | Pi sees all your files and the whole network (only here) |
| `--no-sidebar` | `no-sidebar` |  |  | Pi alone, without the tabs Monitor and Terminal beside it (only here) |

## This start only

Without the model's own file: see above.

| Flag | In the config file | Default | Values | Meaning |
|---|---|---|---|---|
| `--fresh` | not allowed |  |  | leaves out the model's own settings and what was loaded last: only the config file and the options given now, and nothing is saved |

## Limits of the server

Section `server` of the config file.

| Name | Default | Meaning |
|---|---|---|
| `queue` | 8 | requests that may wait while one is answered |
| `max-request-mb` | 8 | largest request |
| `connections` | 32 | open connections |
| `request-seconds` | 30 | time a client has to send its whole request |
| `stall-seconds` | 60 | time a client may stop reading its answer before the answer is cancelled |
| `conversations` | 2 | conversations kept in memory. The one you leave is only kept if 1 GB stays free beside it; the start says so if there is too little memory for that |
| `conversation-timeout` | 300 | seconds after which the conversation used less recently is forgotten; 0: never |
| `turn-minutes` | 5 | how long one conversation may go on while others wait; an answer is never cut off |
