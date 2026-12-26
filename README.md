# hexed

Runs large language models on the NPU of **Snapdragon X laptops with Linux**: a chat and coding agent in the terminal, or a
server with the OpenAI API. It loads GGUF files and does the matrix work on the NPU (Hexagon DSP) with its own kernels.

> **Status: experimental.** Developed and tested on one laptop, a Snapdragon X2 Elite with 32 GB. Ready-made
> [pre-releases](https://github.com/Keiszer/hexed/releases/) exist; what to install first: [docs/setup.md](docs/setup.md#2-install).

Not affiliated with or endorsed by Qualcomm. Snapdragon and Hexagon are trademarks of their owners.

## Does it run on my laptop?

| Laptop | NPU | State |
|---|---|---|
| Snapdragon X2 Elite | Hexagon v81 | **works**, the only one tested |
| Snapdragon X2 Elite Extreme, X2 Plus | not checked | not tested; needs a Hexagon v81 |
| Snapdragon 8 Elite, with Linux | Hexagon v79 | **very experimental**: Quasar IQ2_XXS answered on one device, an AYN Odin 3 Portal, at about 19 tokens per second. [State and steps](docs/odin-3-portal-armada.md) |
| Snapdragon X Elite, X Plus, X (first generation) | Hexagon v73 | **does not run**: the kernels are written for v81 |

Also needed: Linux with FastRPC, about 20 GB of free memory for the Quasar model, 28 GB on an SSD. Windows is not supported.
[docs/setup.md](docs/setup.md) shows how to check all of this.

## Run

```sh
# 1. the model, 28 GB with its engram table; read its licence on huggingface.co first
hexed download --hf QUASAR-QAT/Swift-Qwen4-35B-A3B-GGUF --target IQ3_S
MODEL=~/.local/share/hexed/models/QUASAR-QAT/Swift-Qwen4-35B-A3B-GGUF/Swift-Qwen4-35B-A3B-QUASAR-IQ3_S-00001-of-00002.gguf

# 2. a chat and coding agent in the folder of a project; Ctrl+D ends it and the server
cd ~/projects/my-project
hexed here -m "$MODEL"

# or a server for other machines, protected by a key
hexed everywhere -m "$MODEL" --port 9000
```

`hexed here` needs Pi-Bolt, and it is best with `bubblewrap` and `tmux`. Put the model into the config file, and `hexed here` is
enough. The whole way, with every check: **[docs/setup.md](docs/setup.md)**.

| Command | What it does |
|---|---|
| `hexed here` | Starts a server on this machine only and opens a chat and coding agent (Pi-Bolt) in the terminal. Closing it stops the server. Needs Pi-Bolt installed. |
| `hexed everywhere` | Starts the server for other machines on the network, with an API key. |
| `hexed simmer` or `tune` | Tries settings on this machine for a given model, context size and cache format, and writes the best ones as a config file. |
| `hexed scry` or `describe` | Says what a GGUF holds, how much memory it needs and whether the engine can run it. |
| `hexed summon` or `download` | Saves a model from Hugging Face. |
| `hexed brew` or `quantize` | Makes a smaller GGUF from a GGUF or safetensors model, tensor by tensor. |
| `hexed haunt` or `monitor` | Watches the running server. |
| `hexed omen` or `status` | One line about the running server. |
| `hexed banish` or `stop` | Ends the running server. |
| `hexed grimoire` or `config` | Shows the settings and where each comes from, or creates the config file. |

Where there are two names, both do the same. `tune` is not finished yet. `hexed help COMMAND` lists the options; most are named
as in llama.cpp. Every setting can also stand in a config file, and hexed remembers
what it was last started with: [docs/config.md](docs/config.md).

## Build

Only needed to make hexed from this source; running it needs none of this. In short:

1. Get Qualcomm's Hexagon SDK 6.7.0.0: [docs/sdk.md](docs/sdk.md).
2. Build the NPU library, then the programs: [docs/building.md](docs/building.md).

Tested only on the laptop itself (ARM64 Linux). Building on an ordinary PC does not work yet.

## Models

| Model | State |
|---|---|
| Quasar (Swift Qwen4 35B-A3B), IQ3_S | works |
| Qwen3-1.7B, Q4_0 | the engine runs it; not connected to `hexed` yet |
| Others | refused, with the reason. The aim is a wide variety: [docs/models.md](docs/models.md) |

Models are not included. Check the licence of each model you download.

## Measured speed

Snapdragon X2 Elite, Quasar IQ3_S, default settings, NPU at full clock. This is the engine alone: **a real chat writes at 40 to 41
tokens per second at short context, about 37 with other programs busy beside it**, and a warm laptop is slower. More in
[docs/benchmarks.md](docs/benchmarks.md).

| Context | Writing, tokens/s | Reading, tokens/s |
|---|---|---|
| 2,000 tokens | 42.0 | 2,050 |
| 8,000 tokens | 40.6 | 2,230 |
| 87,000 tokens | 39.6 | about 1,900 |

The NPU handles one request at a time; further ones wait.

## Documentation

- [docs/setup.md](docs/setup.md): **run it**: check the laptop, get a model, start, and what to do when it fails.
- [docs/models.md](docs/models.md): what runs, weight formats, where to get models.
- [docs/getting-models.md](docs/getting-models.md): downloading with `download` (`summon`) and quantizing with `quantize` (`brew`).
- [docs/benchmarks.md](docs/benchmarks.md): speed and accuracy, and how they were measured.
- [docs/building.md](docs/building.md): **build it** from this source.
- [docs/sdk.md](docs/sdk.md): getting and installing Qualcomm's Hexagon SDK, which the build needs.
- [docs/config.md](docs/config.md): every setting of hexed, as a flag and in the config file.
- [docs/drafting.md](docs/drafting.md): **faster writing** with a second model that guesses ahead: setup, settings, measurements.
- [docs/here.md](docs/here.md): the window of `hexed here`, the sandbox and what it can reach.
- [docs/internals.md](docs/internals.md): flags of the test programs, environment variables, build switches.
- [docs/development.md](docs/development.md): design rules, build switches, measurements, tests.
- [docs/security.md](docs/security.md): using hexed safely. Reporting a problem: [SECURITY.md](SECURITY.md).
- [CONTRIBUTING.md](CONTRIBUTING.md): how to change things.

## Licence

MIT, see `LICENSE`. Third-party code keeps its own notices; see `THIRD_PARTY_NOTICES.md`.
