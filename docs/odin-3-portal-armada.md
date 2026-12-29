# hexed on the AYN Odin 3 Portal with Armada

> **Very experimental, tried on one device.** Quasar IQ2_XXS answers here. The engine of the version below was tested in December 2026 in a test build; the release package
> itself has **not run on an Odin** (its NPU library matches the tested one, addresses aside). Save your work first: a fault in this area can stop the whole device ([known limits](limits.md)).
>
> **Do not load a model with `v0.1.0-pre.1`.** It does not know about the unprotected NPU connections of this device ([why](snapdragon-8-elite.md#why-only-some-connections-are-used)) and stops it.

What was not tried is marked.

| | Found on the device |
|---|---|
| NPU | Hexagon v79 (SM8750), 6 vector units, 8 MB of fast memory |
| Kernel driver | there: `/dev/fastrpc-cdsp` |
| NPU firmware | running: `qcom/sm8750/ayn/odin3/cdsp.mbn` |
| The NPU's own files | on Android's partitions `dsp_a` and `dsp_b`, folder `cdsp` |
| Memory | 14 GiB usable |

Nothing is added to the system image, and `rpm-ostree` is not needed: the packages go into a [Distrobox](https://distrobox.it) container. Steps 1 to 3 are done on
Armada itself in a terminal, steps 4 and 5 in the container.

## 1. Look at the NPU

```sh
ls -l /dev/fastrpc-cdsp /dev/dma_heap/system
for d in /sys/class/remoteproc/*; do echo "$(cat $d/name) $(cat $d/state) $(cat $d/firmware)"; done
```

`/dev/fastrpc-cdsp` has to be there, and the line with `cdsp` has to say `running`.

## 2. Copy the NPU's files from the Android partition

Mounted read-only, so that nothing changes for Android. A hint about `fstab` and `systemctl daemon-reload` can be ignored.

```sh
sudo mkdir -p /var/mnt/dsp_a /var/mnt/dsp_b
sudo mount -o ro /dev/disk/by-partlabel/dsp_a /var/mnt/dsp_a
sudo mount -o ro /dev/disk/by-partlabel/dsp_b /var/mnt/dsp_b
sudo diff -r /var/mnt/dsp_a/cdsp /var/mnt/dsp_b/cdsp && echo "both the same"
```

Android keeps two copies and uses one of them; Armada does not show which. On the device we saw, the NPU's start files had the same size and date in both, so we took
`dsp_a`. (The comparison with `diff` was added later and not run there.) If yours differ, start with `dsp_a` and try `dsp_b` if the NPU refuses the files.

```sh
mkdir -p ~/hexagon-dsp
sudo cp -r /var/mnt/dsp_a/cdsp ~/hexagon-dsp/
sudo chown -R "$USER:" ~/hexagon-dsp
sudo umount /var/mnt/dsp_a /var/mnt/dsp_b
ls -l ~/hexagon-dsp/cdsp/fastrpc_shell_unsigned_3
```

On the device we saw, the files from `dsp_a` fit the firmware that Armada loads: a whole model ran with them.

## 3. Give yourself access

The devices belong to the group `render`. Groups do not count inside the container, so access is given to your user by name:

```sh
sudo setfacl -m "u:$USER:rw" /dev/fastrpc-cdsp /dev/dma_heap/system
```

This is lost with every restart. A rule can do it at each start (not tried through a restart yet):

```sh
sudo tee /etc/udev/rules.d/60-hexed.rules > /dev/null <<RULES
ACTION=="add", SUBSYSTEM=="misc", KERNEL=="fastrpc-cdsp", RUN+="/usr/bin/setfacl -m u:$USER:rw \$env{DEVNAME}"
ACTION=="add", SUBSYSTEM=="dma_heap", KERNEL=="system", RUN+="/usr/bin/setfacl -m u:$USER:rw \$env{DEVNAME}"
RULES
```

## 4. The container

```sh
distrobox create --name hexed --image registry.fedoraproject.org/fedora:latest
distrobox enter hexed
```

Your prompt now names `hexed` instead of `armada`. In the container, install the packages and link the NPU's files to a place where the driver looks:

```sh
sudo dnf install -y libyaml libbsd libgomp libstdc++ curl tar gzip bubblewrap tmux
sudo ln -s ~/hexagon-dsp /usr/lib/dsp
```

## 5. hexed, and the question to the NPU

Still in the container:

```sh
cd ~
curl -fLO https://github.com/Keiszer/hexed/releases/download/v0.1.0-pre.5.1/hexed-v0.1.0-pre.5.1-linux-arm64.tar.gz
tar -xzf hexed-v0.1.0-pre.5.1-linux-arm64.tar.gz
~/hexed/hexed-engine --npu
```

The answer names a Hexagon v79 with 6 vector units and 8 MB of fast memory, and counts the connections that are safe and those that other programs hold. This loads no model.
If it says `the driver did not answer`, repeat step 3.

## 6. The model

Take **IQ2_XXS** from [QUASAR-QAT/Swift-Qwen4-35B-A3B-GGUF](https://huggingface.co/QUASAR-QAT/Swift-Qwen4-35B-A3B-GGUF): part 1 (11.9 GB) holds the model, part 2 (11.5 GB) its engram
table. Read its licence on that page. IQ3_S and everything larger does not fit into the memory.

Close games and large programs first. Then, in the container:

```sh
D=~/Downloads/Swift-Qwen4-35B-A3B-QUASAR-IQ2_XXS
~/hexed/hexed everywhere --host 127.0.0.1 --compact --ctx-size 4096 --ubatch-size 1536 --ram-headroom 0.5 \
  -m $D-00001-of-00002.gguf --table $D-00002-of-00002.gguf
```

- `--compact` takes the smallest kernels; without it the weights need several GB more, which this device does not have.
- The test build of pre.4's engine also ran with a context of 32,768 and the 4-bit cache (`--ctx-size 32768 --cache-type-k q4_0 --cache-type-v q4_0`).
- hexed moves idle memory of other programs to zram and swap if it needs room, and does not start if that is not enough.
- `hexed here` with the same options opens the chat and coding agent and has been used on the device, with an earlier build. It needs Pi or Pi-Bolt in the container.

## What to expect

About 24 tokens per second writing and about 1,270 reading a prompt of 9,348 tokens; loading 12 to 13 seconds (test builds, pre.3 and pre.4). All figures:
[benchmarks.md](benchmarks.md#v010-pre4-on-the-8-elite). Why only some NPU connections are used: [snapdragon-8-elite.md](snapdragon-8-elite.md#why-only-some-connections-are-used).
