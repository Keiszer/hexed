# Changelog

Earlier history is not published.

## Unreleased

- Quasar on the first-generation Snapdragon X (Hexagon v73), experimental: on a Lenovo Yoga Slim 7x with IQ3_S about 17 tokens per second, 27 with a drafter, and prompts at about 660 tokens per second. Only with an engine built from the source (`SC3_DSP=v73 SC3_QWEN4_QUASAR=1`). Its NPU gives the engine 7 sessions, 8 under `hexed-room`, which stops `cdsprpcd` until hexed closes: contexts up to 131,072 tokens with prompt batches of 4,096.
- On v73 the fast IQ3 and IQ2 kernels (761, 762, 765 to 769) and integer prompt batches work, too: their hand-scheduled loops are built with packets split for v73's one vector shift a
  packet, and v73's matrix unit, which keeps one bank of zero points instead of four, gets each bank right before it is used. With that, drafting works there.
- On v73, IQ2_XXS models read prompts about 65 % faster and write about 16 % faster with a drafter; IQ3_XXS models read prompts about 17 % faster.
- On v73, IQ3_S models write about 7 % faster, with and without a drafter: the compiler no longer spills the inputs of the Q3_K kernel to the stack.

## v0.1.0-pre.5.1

- Repaired: after a change of the power profile, the threads that keep the chosen cores awake could lose their own
  cores.
- `HEXED_CORES` also takes a list of cores, such as `3,4,5` or `6-9`.

## v0.1.0-pre.5

- While it answers, the engine picks up to four processor cores of one kind and keeps them out of deep sleep
  (`HEXED_CORES=off` turns it off). Measured on the X2 Elite only.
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
