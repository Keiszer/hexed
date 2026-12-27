# Changelog

Earlier history is not published.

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
