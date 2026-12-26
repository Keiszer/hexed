# hexed on a Snapdragon 8 Elite with Linux

**Not tried yet on such a device.** The version for its NPU, a Hexagon v79, ran on the NPU of a Snapdragon X2 laptop, which accepts it: right
answers, and as close to llama.cpp as the version for the X2. On the real chip expect surprises, and please report them. It is for Linux; there is
no Android version.

## 1. What the device needs

| | Needed |
|---|---|
| Linux | a 64-bit ARM distribution with glibc 2.38 or newer (Fedora 39, Ubuntu 24.04, Debian 13 or later), not Android |
| NPU driver | the kernel's FastRPC driver **for the compute DSP**: `/dev/fastrpc-cdsp` must exist. We do not know whether today's kernels for the 8 Elite have it |
| NPU | 8 vector units and 8 MB of fast memory. hexed asks and refuses otherwise |
| Free memory | IQ3_S about 21 GB. IQ2_XXS about 16 GB (estimated from the file sizes, not measured). With less, hexed reads prompts in smaller batches, which saves up to about 2 GB; below that it refuses |
| Disk | the model and its engram table: 28 GB for IQ3_S, 23.4 GB for IQ2_XXS |

It takes about 2 GB more than on an X2: there the weights can lie beyond 4 GB, here each of the 6 to 10 NPU sessions has to stay below.

## 2. Packages

On an immutable Fedora these, the access rights and the NPU's files are handled differently: [immutable-fedora.md](immutable-fedora.md).

Fedora:

```sh
sudo dnf install libyaml libbsd libgomp libstdc++ acl curl bubblewrap tmux
```

Debian and Ubuntu:

```sh
sudo apt install libyaml-0-2 libbsd0 libgomp1 libstdc++6 acl curl bubblewrap tmux
```

`bubblewrap` and `tmux` are only for `hexed here`, which also needs Pi-Bolt for linux-arm64 in `~/.pi-bolt/pi-bolt-linux-arm64`.

## 3. The NPU

**Is there a driver?**

```sh
ls -l /dev/fastrpc-* /dev/dma_heap/system
for d in /sys/class/remoteproc/*; do echo "$(cat $d/name) $(cat $d/state) $(cat $d/firmware)"; done
```

There must be a `/dev/fastrpc-cdsp`, and `cdsp` must be `running`. If only `/dev/fastrpc-adsp` is there, the kernel offers the audio DSP
alone and hexed cannot run: the kernel's device tree has to be extended first.

**May you use it?** Either the `fastrpc` package of your distribution has set up a group of that name:

```sh
sudo usermod -aG fastrpc "$USER"     # then log out and in again
```

or, until the next restart and for yourself only:

```sh
sudo setfacl -m "u:$USER:rw" /dev/fastrpc-cdsp /dev/dma_heap/system
```

**The NPU's own files.** `fastrpc_shell_unsigned_3` and the libraries beside it have to match the firmware that runs on the NPU. They come from the maker of
the device: in Android they lie in `/vendor/dsp/cdsp`, on the partition `dsp`; some distributions have them as `hexagon-dsp-binaries`. The driver
finds them through a small file that names your device:

```sh
tr -d '\0' < /sys/firmware/devicetree/base/model; echo     # the name to put below
find / -name fastrpc_shell_unsigned_3 2>/dev/null          # is it there already?
```

If no file in `/usr/share/hexagon-dsp/conf.d` names your device, copy the whole `cdsp` folder to `/usr/share/hexagon-dsp/my-device/dsp/cdsp` and write
`/usr/share/hexagon-dsp/conf.d/my-device.yaml`:

```yaml
machines:
  THE NAME FROM ABOVE:
    DSP_LIBRARY_PATH: my-device/dsp
```

## 4. hexed

The [pre-release](https://github.com/Keiszer/hexed/releases/) holds the version for this chip:

```sh
curl -fLO https://github.com/Keiszer/hexed/releases/download/v0.1.0-pre.1/hexed-v0.1.0-pre.1-linux-arm64.tar.gz
tar -xzf hexed-v0.1.0-pre.1-linux-arm64.tar.gz -C ~
cd ~/hexed
sha256sum -c --quiet SHA256SUMS && echo complete
./hexed-engine --npu
```

The last line should say `Hexagon v79 (Snapdragon 8 Elite), 8 vector units, 8 MB of fast memory` and `Qwen4 models: may run`. Anything else tells
what is missing, and nothing below will work before that is solved.

## 5. Start

The model's engram table belongs to it: keep both parts of a two-part model in one folder. The first start only sets hexed up.

```sh
./hexed everywhere                                     # sets up PATH and configs/config.json, then stops
hexed describe Swift-Qwen4-35B-A3B-QUASAR-IQ2_XXS-00001-of-00002.gguf
hexed everywhere --host 127.0.0.1 --ctx-size 8192 -m Swift-Qwen4-35B-A3B-QUASAR-IQ2_XXS-00001-of-00002.gguf
```

With 8,192 tokens of context first; go up once it works. IQ2_XXS itself has passed only the simulator, format by format; the whole model has only run as IQ3_S.
All the rest is as on a laptop: [setup.md](setup.md#5-start).

## 6. When it fails

Please send these three; they hold no text of your chats:

```sh
./hexed-engine --npu
tail -n 50 ~/.local/state/hexed/hexed.log
journalctl --since today --no-pager | grep -iE 'fastrpc|cdsp' | tail -n 60
```

| In the log | Meaning |
|---|---|
| `the first DSP session did not start` | mostly the files of section 3: missing, or from another firmware |
| `needs 8 and 8 MB` | the chip has fewer vector units than this version is laid out for |
| `not enough free memory` | close programs, use a smaller `--ctx-size` or a smaller model |
