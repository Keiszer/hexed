# hexed on the AYN Odin 3 Portal with Armada

> **It does not answer yet.** With the steps below, hexed reaches the NPU of the Odin 3 Portal from a container on Armada. There the pre-release `v0.1.0-pre.1` stops:
> the NPU has **6 vector units**, and the Qwen4 models need 8 with today's engine. A version for six is not built yet, and no setting gets around it.

Steps 1 to 5 were run on an Odin 3 Portal in December 2026, up to and including the question to the NPU. What was not tried is marked.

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

Whether these files fit the firmware that Armada loads shows only when a model is loaded, so it is not known yet.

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
curl -fLO https://github.com/Keiszer/hexed/releases/download/v0.1.0-pre.1/hexed-v0.1.0-pre.1-linux-arm64.tar.gz
tar -xzf hexed-v0.1.0-pre.1-linux-arm64.tar.gz
~/hexed/hexed-engine --npu
```

This is the answer today:

```
NPU: Hexagon v79 (Snapdragon 8 Elite), 6 vector units, 8 MB of fast memory
Qwen4 models: no: the NPU of this machine is a Hexagon v79 (Snapdragon 8 Elite) with 6 vector units and 8 MB of fast memory; this library needs 8 and 8 MB
```

If you see it, steps 1 to 5 are done right: driver, access and container work, and only the engine is missing. If it says `the driver did not answer`, repeat step 3.

## Which model could fit

Memory is the next limit. The weights cannot go to swap while hexed runs. Estimated from the sizes of the files, **not measured on the device**, with a small context, prompts read one
token at a time and a safety margin included:

| Swift Qwen4 35B A3B QUASAR | Free memory needed, about | On 14 GiB |
|---|---|---|
| IQ2_XXS | 13.5 GB (12.6 GiB) | very tight: hardly anything else may run |
| IQ1_S | 11.4 GB (10.6 GiB) | possible with games and desktop programs closed; lower quality |

See the column `available`:

```sh
free -h
```

With other programs open we saw 3.2 GiB, far too little for either. IQ3_S and everything larger does not fit.
