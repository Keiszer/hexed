# hexed

Runs large language models on the Hexagon DSP of the Snapdragon X2 Elite, on Linux. It loads GGUF files and does the
matrix work on the DSP with its own HVX and HMX kernels.

> **Status: experimental, and the `hexed` command does not exist yet.** This repository holds the engine it will be
> built on, developed and tested on one laptop. The commands below are the plan. To try the engine as it is, see
> [docs/building.md](docs/building.md).

Not affiliated with or endorsed by Qualcomm. Snapdragon and Hexagon are trademarks of their owners.

## The command (planned)

| Command | What it will do |
|---|---|
| `hexed here` | Starts a server on this machine only and opens a chat and coding agent (Pi-Bolt) in the terminal. Closing it stops the server. Needs Pi-Bolt installed. |
| `hexed everywhere` | Starts the server for other machines on the network, with an API key. |
| `hexed simmer` or `tune` | Tries settings on this machine for a given model, context size and cache format, and writes the best ones as a config file. |
| `hexed scry` or `describe` | Says what a GGUF holds, how much memory it needs and whether the engine can run it. |
| `hexed haunt` or `monitor` | Watches the running server. |
| `hexed omen` or `status` | One line about the running server. |
| `hexed banish` or `stop` | Ends the running server. |
| `hexed grimoire` or `config` | Shows the settings and where each comes from, or creates the config file. |

Where there are two names, both do exactly the same.

```sh
hexed simmer MODEL.gguf -c 65536 -o my-model.json     # find good settings once
hexed here --config my-model.json                     # chat with it
hexed everywhere --config my-model.json --port 9000   # or serve it
```

- The server is to speak the OpenAI API, including tool calls.
- Settings come from a config file, which holds the path to the model, too. Every setting is also a flag, named as in
  llama.cpp, and flags win.
- `simmer` aims for the fastest answers, or with `--mode efficient` for the least energy.
- Models with an engram table find it by themselves: in the GGUF itself, in another part of it, or next to it.

## Supported

| | |
|---|---|
| Hardware | Snapdragon X2 Elite (Hexagon v81). Other DSP versions are not supported or tested. |
| Operating system | Linux with FastRPC (`libcdsprpc`) |
| Models | Quasar, a fine-tuned Qwen4 35B-A3B, in IQ3_S. The engine also has Qwen3-1.7B, but it cannot be run from this repository yet. |
| Other models | Refused, with the reason. The aim is a wide variety: see [docs/models.md](docs/models.md). |

Models are not included. Check the licence of each model you download.

## The engine today

Works:
- Text in, text out for Quasar, with the model's chat template, temperature, top-p and a seed.
- Weights go from the GGUF straight into DSP memory while loading (8 to 10 s).
- Contexts chosen at start (16,384 tokens by default, about 15 KB per token), tested up to 87,000 tokens.

Missing:
- Everything under "The command": server, config file, tool calls, an engine that stays loaded between requests.
- The fastest options, prompt batches among them, exist but are off by default.
- Qwen3 holds 1,024 tokens, prompt and answer together.

## Measured speed

One laptop, Quasar IQ3_S, with the fastest tested build options, which are not the default yet. Not promises: speed
depends on the options, the context and the clocks. More in [docs/benchmarks.md](docs/benchmarks.md).

| What | Tokens per second | Conditions |
|---|---|---|
| Answering | about 41 | after 8,192 tokens |
| Answering | about 39 | after 86,845 tokens |
| Reading a prompt | 2,116 | 16,000 tokens, batches of 4,096 |
| Reading a prompt | 1,850 | 87,095 tokens, batches of 4,096 |

One DSP means one model and one request at a time.

## Documentation

- [docs/setup.md](docs/setup.md): from a new laptop to the first answer.
- [docs/models.md](docs/models.md): what runs, weight formats, where to get models.
- [docs/benchmarks.md](docs/benchmarks.md): speed and accuracy, and how they were measured.
- [docs/building.md](docs/building.md): what you need, how to build the engine and try it.
- [docs/sdk.md](docs/sdk.md): getting and installing Qualcomm's Hexagon SDK, which the build needs.
- [docs/config.md](docs/config.md): config file, all flags, environment variables and build switches.
- [docs/development.md](docs/development.md): design rules, build switches, measurements, tests.
- [docs/security.md](docs/security.md): using hexed safely. Reporting a problem: [SECURITY.md](SECURITY.md).
- [CONTRIBUTING.md](CONTRIBUTING.md): how to change things.

## Licence

MIT, see `LICENSE`. Third-party code keeps its own notices; see `THIRD_PARTY_NOTICES.md`.
