# hexed

Runs large language models on the NPU of **Snapdragon devices with Linux**: a chat and coding agent in the terminal, or a
server with the OpenAI API. It loads GGUF files and does the matrix work on the NPU (Hexagon DSP) with its own kernels.

> **Status: experimental.** Developed and tested on one laptop, a Snapdragon X2 Elite with 32 GB. Ready-made
> [pre-releases](https://github.com/Keiszer/hexed/releases/) exist; what to install first: [docs/setup.md](docs/setup.md#2-install).

Not affiliated with or endorsed by Qualcomm. Snapdragon and Hexagon are trademarks of their owners.

## Does it run on my laptop?

| Laptop | NPU | State |
|---|---|---|
| Snapdragon X2 Elite | Hexagon v81 | **works**, tested on one laptop |
| Snapdragon X2 Elite Extreme, X2 Plus | not checked | not tested; needs a Hexagon v81 |
| Snapdragon 8 Elite, with Linux | Hexagon v79 | **very experimental**: Quasar IQ2_XXS on one device, an AYN Odin 3 Portal, writes about 24 tokens per second. [What differs](docs/snapdragon-8-elite.md) |
| Snapdragon X Elite, X Plus, X (first generation) | Hexagon v73 | **experimental**: Quasar IQ3_S on one laptop, a Lenovo Yoga Slim 7x (X1E80100), writes about 16 tokens per second, 24 with a [drafter](docs/drafting.md). Packages hold no engine for it yet: build one ([development.md](docs/development.md#other-npus-v79-snapdragon-8-elite-and-v73-snapdragon-x-first-generation)) |
| Snapdragon 8 Gen 2, 8 Gen 3 | older | **not supported** |

Also needed: Linux with FastRPC, about 20 GB of free memory for the Quasar model, 28 GB on an SSD. Windows is not supported.
[docs/setup.md](docs/setup.md) shows how to check all of this. Before you rely on it, read the [known limits](docs/limits.md).

## Install

For ARM64 Linux; installs or updates `~/hexed` ([the script](install.sh)). Packages and checks first: [docs/setup.md](docs/setup.md#2-install).

```sh
curl -fsSL https://raw.githubusercontent.com/Keiszer/hexed/main/install.sh | sh
```

## Run

After the first `~/hexed/hexed here`, which only puts `hexed` on your PATH:

```sh
# 1. the model, 28 GB with its engram table; read its licence on huggingface.co first
# (other sources, the drafter and the tables: docs/getting-models.md)
hexed download --hf QUASAR-QAT/Swift-Qwen4-35B-A3B-GGUF --target IQ3_S
MODEL=~/.local/share/hexed/models/QUASAR-QAT/Swift-Qwen4-35B-A3B-GGUF/Swift-Qwen4-35B-A3B-QUASAR-IQ3_S-00001-of-00002.gguf

# 2. a chat and coding agent in the folder of a project; Ctrl+D asks what next, including closing the server
cd ~/projects/my-project
hexed here -m "$MODEL"

# or a server for other machines, protected by a key
hexed everywhere -m "$MODEL" --port 9000
```

`hexed here` needs Pi or Pi-Bolt, and it is best with `bubblewrap` and `tmux`. Put the model into the config file, and `hexed here` is
enough. The whole way, with every check: **[docs/setup.md](docs/setup.md)**.

| Command | What it does |
|---|---|
| `hexed here` | Starts a server on this machine only and opens a chat and coding agent (Pi or Pi-Bolt) in the terminal. Ctrl+D in it offers a new or earlier session, or closes the server. |
| `hexed everywhere` | Starts the server for other machines on the network, with an API key. |
| `hexed simmer` or `tune` | Not finished: it is meant to try settings on this machine and write the best ones as a config file. |
| `hexed scry` or `describe` | Says what a GGUF holds, how much memory it needs and whether the engine can run it. |
| `hexed summon` or `download` | Saves a model from Hugging Face. |
| `hexed brew` or `quantize` | Makes a smaller GGUF from a GGUF, or a drafter's files from its original weights. |
| `hexed haunt` or `monitor` | Watches the running server. |
| `hexed omen` or `status` | One line about the running server. |
| `hexed banish` or `stop` | Ends the running server. |
| `hexed familiars` or `extensions` | Chooses which extensions of your own Pi `hexed here` loads. |
| `hexed grimoire` or `config` | Shows the settings and where each comes from, or creates the config file. |

Where there are two names, both do the same. `~/hexed/hexed-room here ...` first [makes room in memory](docs/setup.md#making-room-at-launch). `hexed help COMMAND` lists the options; most are named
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

Measured with `v0.1.0-pre.3`; not measured again with pre.4. One Snapdragon X2 Elite laptop, processor limited to 2.8 GHz, Quasar IQ3_S, engram table read from the SSD:

| Test | Time | Tokens per second |
|---|---|---|
| Reading 16,507 tokens (batches of 4,096, 4-bit cache) | 7.91 s | 2,086 |
| Reading 87,118 tokens (same) | 44.8 s | 1,943 |
| Writing with drafting, after 85,321 tokens (one pass) | | 50.6 |

On a Snapdragon 8 Elite (Odin 3 Portal, IQ2_XXS, the engine of pre.4 in a test build): writing 24.4 tokens per second, reading about 1,270 after a 9,348-token prompt
(context 32,768, 4-bit cache).
All figures, settings and how they were measured: [docs/benchmarks.md](docs/benchmarks.md) and [docs/tuning.md](docs/tuning.md).

The NPU handles one request at a time; further ones wait.

## Documentation

**Using it**

- [docs/setup.md](docs/setup.md): check the machine, install, start, and what to do when it fails.
- [docs/getting-models.md](docs/getting-models.md): where to get the model, the engram table and the drafter; download and quantize.
- [docs/models.md](docs/models.md): which models and weight formats run.
- [docs/tuning.md](docs/tuning.md): the settings behind the measured speeds, and memory.
- [docs/config.md](docs/config.md): every setting of hexed.
- [docs/drafting.md](docs/drafting.md): faster writing with a second model that guesses ahead.
- [docs/here.md](docs/here.md): the window of `hexed here` and its sandbox.
- [docs/benchmarks.md](docs/benchmarks.md): speed and accuracy.
- [docs/limits.md](docs/limits.md): known problems, what is untested, what does not work.
- [docs/security.md](docs/security.md): using hexed safely. Reporting a problem: [SECURITY.md](SECURITY.md).

**Particular devices**

- [docs/snapdragon-8-elite.md](docs/snapdragon-8-elite.md): what differs on an 8 Elite.
- [docs/odin-3-portal-armada.md](docs/odin-3-portal-armada.md): the AYN Odin 3 Portal, step by step.
- [docs/immutable-fedora.md](docs/immutable-fedora.md): Silverblue, Kinoite, Bazzite.

**Working on it**

- [docs/building.md](docs/building.md) and [docs/sdk.md](docs/sdk.md): build from this source.
- [docs/internals.md](docs/internals.md): test programs, environment variables, build switches.
- [docs/development.md](docs/development.md): design rules, measurements, tests.
- [CONTRIBUTING.md](CONTRIBUTING.md): how to change things.

## Licence

MIT, see `LICENSE`. Third-party code keeps its own notices; see `THIRD_PARTY_NOTICES.md`.
