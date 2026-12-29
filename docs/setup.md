# Running hexed on a Snapdragon X laptop

From the laptop to the first answer. hexed is experimental and has only run on the development laptop, so expect rough edges and
please report them.

## Making room at launch

The one-line install command adds this script; the archive alone does not have it. `~/hexed/hexed-room here ...` works like `hexed`, but first makes room. It stops the services named in `configs/room-services`
(one per line; without that file, `vela-npu.service`, and `sudo` asks for your password). Then it asks about each of your apps
that holds 300 MB or more, and closes the ones you answer `y` for. Unsaved work in a closed app is lost. Once no server runs, it
starts the services and apps again. On a first-generation Snapdragon X it also stops `cdsprpcd`, the cDSP's RPC daemon, which holds one of the NPU's 8 processes: the engine then gets an 8th session, for twice the context with prompt batches of 4,096. If the script itself is killed, or the machine restarts, closed apps are not reopened.

## 1. What you need

| | Needed |
|---|---|
| Device | Snapdragon X2 Elite (Hexagon v81). A Snapdragon 8 Elite with Linux is [very experimental](snapdragon-8-elite.md). First-generation Snapdragon X (Hexagon v73) runs an engine built from the source, experimental ([development.md](development.md#other-npus-v79-snapdragon-8-elite-and-v73-snapdragon-x-first-generation)). 8 Gen 2 or 3 do not run it |
| System | Linux with the FastRPC kernel driver. Developed on one prerelease distribution with a 7.4 release-candidate kernel; nothing else has been tried |
| DSP firmware | the compute DSP's firmware and the FastRPC "shell" files for it |
| Memory | about 20 GB **free** for Quasar IQ3_S at the default context of 32,768; more for longer ones ([tuning.md](tuning.md#memory)). The development laptop has 32 GB |
| Disk | about 28 GB for Quasar IQ3_S with its engram table, on an SSD |
| For `hexed here` | plain Pi (needs Node.js) or Pi-Bolt ([which one is started](here.md#which-pi-is-started)); `bubblewrap` for its sandbox, `tmux` for the sidebar |
| hexed itself | a [pre-release](https://github.com/Keiszer/hexed/releases/) for ARM64 Linux with glibc 2.38 or newer, or [built by yourself](building.md) |

You do **not** need the Hexagon SDK to run hexed, only to build it.

## 2. Install

This release has had few testers; read the [known limits](limits.md) and save your work first.

On an immutable Fedora (Silverblue, Kinoite, Bazzite) follow [this guide](immutable-fedora.md) instead: a container, no `rpm-ostree`.

**Packages.** Fedora 39 or later:

```sh
sudo dnf install libyaml libbsd libgomp libstdc++ acl curl bubblewrap tmux
```

Debian 13, Ubuntu 24.04 or later:

```sh
sudo apt install libyaml-0-2 libbsd0 libgomp1 libstdc++6 acl curl bubblewrap tmux
```

| Package | Needed for |
|---|---|
| libyaml, libbsd | the library that talks to the NPU; hexed brings that library itself |
| libgomp, libstdc++ | hexed's own programs |
| acl | `setfacl`, to give yourself access to the NPU (section 3) |
| bubblewrap, tmux | only `hexed here`: its sandbox and its sidebar |

The NPU's driver and firmware are not among them: they come with the kernel and from the maker of the device, see section 3.
The package names were checked on Fedora only.

**hexed, in one line.** It takes the newest pre-release, checks it, unpacks it to `~/hexed` (your `configs` stay) and asks the NPU what it is.
It stops if hexed is running, and needs no root. To read the script first, end the line with `| less` instead of `| sh`:

```sh
curl -fsSL https://raw.githubusercontent.com/Keiszer/hexed/main/install.sh | sh
```

**Or step by step,** with a version of your choice:

```sh
curl -fLO https://github.com/Keiszer/hexed/releases/download/v0.1.0-pre.5.1/hexed-v0.1.0-pre.5.1-linux-arm64.tar.gz
curl -fLO https://github.com/Keiszer/hexed/releases/download/v0.1.0-pre.5.1/hexed-v0.1.0-pre.5.1-linux-arm64.tar.gz.sha256
sha256sum -c hexed-v0.1.0-pre.5.1-linux-arm64.tar.gz.sha256
tar -xzf hexed-v0.1.0-pre.5.1-linux-arm64.tar.gz -C ~
```

**Updating:** unpacking over an earlier version works, and your settings in `configs` stay. An old `~/hexed/libsc3session-v79.so` is no longer used and may be deleted.

You then have `~/hexed`; keep the folder where it is. It holds one version for Hexagon v81 (the X2) and one for v79, takes the one that fits, and says so if none does:

```sh
~/hexed/hexed-engine --npu
```

**Pi**, only for `hexed here`, either of these:
- plain Pi: `npm install -g @earendil-works/pi-coding-agent` (needs Node.js);
- Pi-Bolt: its release for linux-arm64, unpacked to `~/.pi-bolt/pi-bolt-linux-arm64`.

## 3. Check the machine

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

Without such a group, for yourself and until the next restart:

```sh
sudo setfacl -m "u:$USER:rw" /dev/fastrpc-cdsp /dev/dma_heap/system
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

A ready hexed folder brings its own copy of version 1.0.10.

**Memory and disk.**

```sh
free -h     # look at "available"
df -h .
```

## 4. Get a model

```sh
hexed download --hf QUASAR-QAT/Swift-Qwen4-35B-A3B-GGUF --target IQ3_S     # Quasar, the model our tests use: 28 GB
```

The models are not ours: **read the licence on the model's page** first. Other sources, the engram table and the drafter:
[getting-models.md](getting-models.md). What runs: [models.md](models.md).

## 5. Start

In the hexed folder. The very first start only puts `hexed` on your PATH and writes `configs/config.json` in the hexed folder:

```sh
./hexed here
```

Look at the model first, if you like; this does not use the NPU:

```sh
hexed describe MODEL.gguf
```

`MODEL.gguf` stands for the path of your model; of a model in several parts, name any of them.

**Chat and coding agent**, in the folder of a project. Not in your home folder, and not in a folder that contains hexed itself:

```sh
cd ~/projects/my-project
hexed here -m MODEL.gguf
```

Loading takes about 15 seconds, longer the first time. Ctrl+D in Pi asks what next: a new session, an earlier one, or close the server. The agent runs commands without asking you,
inside a sandbox: look at its changes before you use them. The window, the sandbox and its limits: [here.md](here.md).

**Server** for other machines, with the OpenAI API and a key. Read [security.md](security.md) first; the connection is not encrypted:

```sh
hexed everywhere -m MODEL.gguf --port 9000
```

`hexed status` shows what is running, `hexed stop` ends it.

**Settings.** hexed remembers what `here` and `everywhere` were last started with, so the next time `hexed here` is enough; `--fresh`
leaves that out. Keys and everything that loosens the protection are never remembered. `hexed config init -m MODEL.gguf` writes model
and table into the config file; `hexed config` shows what is in force and where it comes from. All settings: [config.md](config.md).
For longer conversations set `"ctx-size"` there, 131072 for example; Pi takes it over by itself. Settings for long contexts and speed: [tuning.md](tuning.md).
The API key lies in `~/.config/hexed/api-key`.

**On battery**, end hexed when you do not use it: the NPU stays at full clock while it runs. `--power-mode balanced` is slower and
saves power; how much is not measured yet. More: [limits.md](limits.md).

### Optional: show the NPU's watts

The monitor can show how much power the NPU draws. **hexed works the same without it**; only this figure is missing. It needs your
password once, because Linux lets only root read energy counters: exact power readings can tell something about what other programs do.

In the hexed folder, first look at what it would install, then install it:

```sh
sh extras/npu-power.sh show
sudo sh extras/npu-power.sh install
```

It opens one file for reading, the energy counter of the NPU, and only for the group `fastrpc` or your own. It survives restarts;
`sudo sh extras/npu-power.sh remove` undoes it. The counter comes from the kernel driver `qcom-spel`. Where that is missing, the
script says so and changes nothing. We have only seen it on the development laptop, with a 7.4 release-candidate kernel.

While the counter is locked, the monitor shows a hint. A click on the hint hides it for good.

## 6. When it fails

| What you see | Meaning and what to do |
|---|---|
| `not enough free memory: X GB needed, Y GB available, ...` | close programs or use a smaller `--ctx-size`; the message says what else helps |
| `this model needs an engram table, and there is none in its folder` | wrong or missing table: see [getting-models.md](getting-models.md#the-engram-table) |
| `The engine stopped while answering. It is being started again.` | the NPU reported an error. Ask again, and please report it with the two outputs below |
| `the engine has failed three times within five minutes` | hexed gives up. Look at the log for the reason, then start it again; if that does not help, restart the laptop |

The log stands at the bottom of the monitor; **Alt+L** or a click makes it larger. For every stop of the engine it notes the position, the checksum of the engine
library and what the NPU itself reported. It holds no text of your chats, so it can go into a report as it is:

```sh
tail -n 50 ~/.local/state/hexed/hexed.log
```

If the lines of the NPU are missing there, the system log has them:

```sh
journalctl --since today --no-pager | grep -E "crashed in thread|Fault PC|Bad VA"
```
