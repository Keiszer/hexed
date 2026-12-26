# Changelog

## Unreleased
Earlier history is not published.

- Engine for the Hexagon v81 DSP: HVX and HMX kernels for GGUF weight formats; Quasar (Qwen4 35B, IQ3_S) and Qwen3-1.7B.
- The `hexed` command: `here`, `everywhere`, `describe`, `download`, `quantize`, `monitor`, `status`, `stop`, `config`. `tune` is not finished.
- A server with the OpenAI API and tool calls; Pi-Bolt in a sandbox, with a monitor beside it.
- Prompts are read in batches, 4,096 tokens by default; conversations can be kept and gone back to.
- Drafting with a second model (DFlash2) for Quasar on the X2 Elite, off by default: `--model-draft`, `--draft-max`. See [docs/drafting.md](docs/drafting.md).
- Models split into several files load, with the engram table in any of them or in a file of its own.
- A version of the engine for the Hexagon v79 with 6 or 8 vector units (6 since `v0.1.0-pre.2`). An earlier test build answered with Quasar IQ2_XXS on an AYN Odin 3 Portal. `hexed-engine --npu` asks the NPU what it is.
- NPU connections without memory protection are found and not used: on the Odin 3 Portal one of them stopped the whole device.
- `hexed download` no longer needs OpenSSL.
- The first tokens are no longer slow when a model is spread over many NPU sessions.
- The fast options for single tokens are on by default for Quasar.
- Repaired: some loops could crash the NPU, depending on where they lay in memory.
