# Changelog

Earlier history is not published.

## v0.1.0-pre.6

The 8 Elite programs of this version have not been run on an 8 Elite as built.

- Each model has a settings file of its own (`configs/models`), with the options you last gave it; `--config NAME` picks
  one. A new model starts with hexed's defaults: model settings in `config.json` only count for the model named there.
- Drafters and two-stage files that lie beside the model are found by themselves; `hexed summon` keeps all sizes of a
  model and its drafters in one folder.
- A model's own draft layer is used by default where the file has one (`--draft-mtp`; X2 Elite, not Quasar), and
  `--draft-text` works for more models than Quasar. Both help where the answer is predictable, and the wording can
  differ from an answer without them.
- Models with experts that do not fit in memory can read some from the SSD (`--expert-ram`; not Quasar), and
  `hexed brew MODEL.gguf --repack` writes a copy that reads them faster, for the chip of the machine.
- NemoChonk runs through `hexed` (X2 Elite). How fast depends on `--expert-ram`.
- The short output layer (`--two-stage`) works with all models whose width fits, with `top-k` up to 128 or `min-p`
  alone, and `hexed brew MODEL.gguf --two-stage` makes its file.
- Qwen3.8-27B reads and writes faster; some of its steps now use 8-bit weights (`HEXED_BYTES=no` switches that off).
- Each engine process gets a processor core of its own. This repairs a loss of about 1 % with drafting on the 8 Elite.
- With `hexed here --no-sandbox`, Pi's temporary files go to the disk when memory is short.

## v0.1.0-pre.5.1

- Repaired: after a change of the power profile, the threads that keep the chosen cores awake could lose their own
  cores.
- `HEXED_CORES` also takes a list of cores, such as `3,4,5` or `6-9`.

## v0.1.0-pre.5

- While it answers, the engine picks up to four processor cores of one kind and keeps them out of deep sleep
  (`HEXED_CORES=off` turns it off). Measured on the X2 Elite; on the 8 Elite no difference without drafting and about 1 % slower with it (`HEXED_CORES=4-7` avoids that).
- Quasar's weights lie in joined memory when possible (X2 Elite).
- Prompts are read a little faster (both chips), and draft checks are a little shorter (X2 Elite).
- Draft checks read their table rows while the NPU computes (X2 Elite).
- Drafting on the 8 Elite is faster, and long prompts are read about 11 % faster there.
- `hexed here` uses a copy of tmux from hexed's own folder if there is one, and says so when there is none.
- `hexed` runs other model families through the universal loader, too: one library and one engine for each chip.
- `--cache-type-k` and `--cache-type-v` take `q8_0`, `q5_0` and `q4_0` for every model, and `q8_0` is the default of
  all of them; `f16` is for reference. New setting `cache-rotation`.
- Repaired: on the 8 Elite, Qwen3 1.7B with an `f16` cache did not start at 32,768 tokens.
- A model's start token is put before a prompt once.

## v0.1.0-pre.4

- New setting `two-stage`, off unless you give it a matrix file made for your model file: about 1 ms less a token. No such file is shipped.
- Smaller drafters: `hexed brew ... --quant Q4` stores most drafter weights with 4 bits, about half the file size. Older hexed cannot read them.
- `hexed-room`, installed by the one-line command, frees services and apps at launch and brings them back afterwards.
- On the 8 Elite, the model starts, reads prompts and writes faster, and drafting now runs there (little tested).
- Long prompts are read a little faster on the X2 Elite.
- About 0.1 GB less memory on the X2 Elite with the default prompt batches of 4,096, same speed and results.
- Short chat turns begin a little sooner: about 50 new tokens took 238 ms to the first token instead of 262 (median of 308 turns, X2 Elite, 4-bit cache, clock up to 5 GHz).
- Repaired: with a 4-bit or 5-bit cache, a short prompt after a longer conversation could stop the engine.
- Removed: the settings `save-conversations` and `save-over-seconds`, which did nothing.
- `hexed extensions` (or `familiars`): a list to choose which extensions of your own Pi `hexed here` loads; also in the menu after Ctrl+D.
- In `hexed here`, Ctrl+D opens a menu (new session, earlier session, close the server); the model stays loaded.
- The sidebar shows from 80 columns on; below that Alt+S shows the figures above Pi's input.
- Pi in `hexed here` loads the extensions of your own Pi, read-only in the sandbox and without its keys or chats; `"extensions": false` switches that off.
- `hexed here` works with plain Pi as well as Pi-Bolt; `--tui` chooses, otherwise the one started last.
- A batch size you set (`--ubatch-size`) is used or refused, never made smaller.
- `-n` (predict) defaults to half the context length.
- `--model-draft ""` on the command line turns the drafter off.
- The settings page is grouped by topic.
- Drafting is slightly faster (about 0.4 ms a check), single tokens too (about 0.24 ms). With drafting, one pass, X2 Elite limited to 2.8 GHz, same texts: code 62.9 tokens/s (58.6 before), story 52.1 (51.1), maths 86.8 (84.8).

## v0.1.0-pre.3

- Reading long prompts is faster: on the X2 Elite 87,118 tokens in 44.8 s instead of 55.2 s of the development version before.
- The 8 Elite writes about 22 tokens per second (19 before) and has a program of its own in `v79/`. Unpacking over an older version works.
- Cache of past tokens in 5 or 4 bits: `--cache-type-k`, `--cache-type-v`. Off by default.
- `--draft-text` guesses from the conversation itself; `brew` makes a drafter's `.df2` and `.books` files.
- One work area shared by the NPU sessions: about 560 MB less memory with two.
- The monitor shows averages; the log holds the speeds of each request.
- Repaired: drafting with prompt batches of 4,096 could give wrong scores; reading the engram table ahead worked only for the first prompt after a start.
- New pages: settings behind the measured speeds, known limits.

## v0.1.0-pre.2

- Drafting with a second model (DFlash2) for Quasar on the X2 Elite, off by default: `--model-draft`, `--draft-max`.
- The 8 Elite with 6 vector units is no longer refused. NPU connections without memory protection are found and not used: on the Odin 3 Portal one of them stopped the whole device.
- `--load-power-mode`, `--ram-headroom`.

## v0.1.0-pre.1

- Engine for the Hexagon v81 (and v79 with 8 vector units): HVX and HMX kernels for GGUF weight formats; Quasar (Qwen4 35B, IQ3_S) and Qwen3-1.7B.
- The `hexed` command: `here`, `everywhere`, `describe`, `download`, `quantize`, `monitor`, `status`, `stop`, `config`. `tune` is not finished.
- A server with the OpenAI API and tool calls; Pi-Bolt in a sandbox, with a monitor beside it.
- Prompts are read in batches, 4,096 tokens by default; conversations can be kept and gone back to.
- Models split into several files load, with the engram table in any of them or in a file of its own.
