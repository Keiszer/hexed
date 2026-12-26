# Setup: from a new laptop to the first answer

hexed is experimental. The `hexed` command and an installer do not exist yet. What works today is building the engine
yourself ([building.md](building.md)) and running its program. That has only been done on the development laptop, so
expect rough edges and please report them.

## 1. What you need

| | Needed |
|---|---|
| Laptop | Snapdragon X2 Elite (Hexagon v81 DSP). Other chips are not supported |
| System | Linux with the FastRPC kernel driver. Developed on one prerelease distribution with a 7.4 release-candidate kernel; nothing else has been tried |
| DSP firmware | the compute DSP's firmware and the FastRPC "shell" files for it |
| Library | `libcdsprpc` from fastrpc 1.0.10 |
| Memory | about 19 GB **free** for Quasar at 16,384 tokens of context, about 22 GB at 96,000. The development laptop has 32 GB |
| Disk | about 28 GB for Quasar IQ3_S with its engram table (58 GB with the larger BF16 table), on an SSD |
| To build | Qualcomm's Hexagon SDK and tools: see [sdk.md](sdk.md) and [building.md](building.md) |

## 2. Check the machine

**Chip.** The output should contain `glymur`:

```sh
tr '\0' '\n' < /proc/device-tree/compatible
```

**DSP running.** One line should name `cdsp` with state `running`:

```sh
for d in /sys/class/remoteproc/*; do echo "$(cat $d/name) $(cat $d/state) $(cat $d/firmware)"; done
```

If it says `offline` or is missing, the firmware was not found or not started at boot. It comes from your
distribution's firmware packages or from the laptop's maker.

**Device and access rights.**

```sh
ls -l /dev/fastrpc-cdsp /dev/dma_heap/system
id -nG
```

On the development laptop `/dev/fastrpc-cdsp` belongs to group `fastrpc`, and a udev rule of the fastrpc package also
gives that group access to `/dev/dma_heap/system`. If you are not in the group:

```sh
sudo usermod -aG fastrpc "$USER"     # then log out and in again
```

**FastRPC shell for unsigned programs.** The engine is loaded as an unsigned module and needs this file:

```sh
find /usr/share/hexagon-dsp /usr/share/qcom -name 'fastrpc_shell_unsigned_3' 2>/dev/null
```

Distributions ship such files in a package usually called `hexagon-dsp-binaries`, which has to match the firmware
version. We have not tested that package on this chip.

**Library.**

```sh
ldconfig -p | grep cdsprpc
```

The build currently accepts only one exact `libcdsprpc.so` of fastrpc 1.0.10 (it compares a checksum). Another build of
1.0.10, or an older version that your distribution installs, is refused. This is a known problem for new users.

**Memory and disk.**

```sh
free -h     # look at "available"
df -h .
```

## 3. Get a model

Take a GGUF from Hugging Face, ModelScope or anywhere else. Whether it runs depends on its layout and weight formats:
see [models.md](models.md). The models are not ours. **Read the licence on the model's page** before you download or use
it.

Search the site for the model name plus `GGUF` and pick a file that fits your memory. Download it with a browser, or:

```sh
# Hugging Face ("pip install -U huggingface_hub" gives the hf command)
hf download ORG/REPO FILE.gguf --local-dir models

# ModelScope ("pip install modelscope")
modelscope download --model ORG/REPO FILE.gguf --local_dir models
```

For Quasar in IQ3_S, the model our tests use (28 GB in two parts, the second holds the engram table):

```sh
hf download QUASAR-QAT/Swift-Qwen4-35B-A3B-GGUF --include "*QUASAR-IQ3_S-*" --local-dir models
```

Check the current options with `--help`. Then check that the file is complete: compare its size with the page, and its
checksum with the one the page lists (`sha256sum models/FILE.gguf`). Hugging Face also has
`hf cache verify ORG/REPO --local-dir models`, which may mention files you chose not to download.

**Engram table.** Some models, Quasar among them, look up rows in a large table. It can be in the model file, in the
second part of a two-part model, or a file of its own. Today the program wants it named with `--table`. See
[models.md](models.md#the-engram-table) for formats and public sources.

## 4. Build

Follow [building.md](building.md) and [sdk.md](sdk.md).

## 5. First run

Look at the file first. This needs neither the SDK nor the DSP:

```sh
gcc -O2 -Wall -Wno-misleading-indentation -o hexrun cli/hexrun.c cli/model_info.c
./hexrun --model MODEL.gguf --describe
```

A check of the tokenizer, still without the DSP:

```sh
out/quasar_gen --model MODEL.gguf --tokenize --prompt "Hello"
```

The first answer:

```sh
out/quasar_gen --model MODEL.gguf --table TABLE.gguf --chat --prompt "What is a DSP?"
```

Loading Quasar takes about 8 to 10 seconds once the file is in the system's file cache, longer the first time. A line in
brackets after the answer gives load time, token counts and speed. `out/quasar_gen --help` lists the options;
[config.md](config.md) explains them.

## 6. When it fails

| Message | Meaning and what to do |
|---|---|
| `error: ... is not set ... (see local.env.example)` | fill in that line in `local.env` |
| `build: libcdsprpc is not the pinned 1.0.10` | see "Library" above |
| `build_sc3_session: KEEP_MNT=1 required` | run the build command as written in building.md |
| `--model is required`, `--table is required` | name the file |
| `--model: ...`, `--table: ...` | the file cannot be used; the rest of the line says why |
| `engram table has an unsupported shape or format` | the table is not BF16 or IQ4_NL |
| `engram table does not belong to this model` | wrong table for this model |
| `engram settings missing` | the file lacks the table settings the program reads |
| `--engine: cannot find ...` | `libsc3session-v81.so` should lie next to the program; the build copies it there |
| `not enough free memory: X GB needed, Y GB available` | close programs or use a smaller `--context` |
| `--context: more than N tokens need an engine built with sparse attention` | rebuild, or use a smaller `--context` |
| `the prompt is too long: ...` | shorten the prompt or raise `--context` |
| `--chat: this model has no chat template` | give one with `--chat-template FILE` |
| `no effective domain` | no compute DSP was found: see section 2 |
| `quasar_gen: the first DSP session did not start` | check device access, the shell file and `dmesg` |
| `quasar_gen: the engine failed` | the DSP reported an error. Report it with the output and `dmesg` |

`hexrun` prints `cannot run: ...` and exits with 3 when the engine cannot run a model; the line gives the reason.

## How this will look with hexed

Planned, not built. There is no date and no installer command yet.

- `hexed scry` says what a model holds and whether it runs.
- `hexed simmer` writes a settings file for your machine and model.
- `hexed here` starts a server for this machine and a chat in the terminal.
- `hexed everywhere` opens the server to your network. Read [security.md](security.md) first.
