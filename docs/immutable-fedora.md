# hexed on immutable Fedora (Silverblue, Kinoite, Bazzite ...)

There `/usr` is read-only: no packages with `dnf`, and no files for the NPU driver in the places it looks. Nothing has to be added to the system
image and `rpm-ostree` is not needed: hexed runs in a [Distrobox](https://distrobox.it) container, which has its own writable `/usr` and shares your home folder, the
kernel and `/dev`. The NPU is used directly, so we saw no loss of speed.

**What was tried:** `hexed here` with the real model in a rootless Podman container with the settings Distrobox uses, on the Snapdragon X2 development laptop.
In Distrobox on Armada they work with an AYN Odin 3 Portal, which has [its own guide](odin-3-portal-armada.md). **Not tried:** a chat in Distrobox on an
immutable system.

## 1. On the host: access to the NPU

```sh
ls -l /dev/fastrpc-cdsp /dev/dma_heap/system
```

If the first one is missing, stop here: the kernel does not offer the NPU, and no container can change that.

Groups such as `fastrpc` do not count inside the container, so give access to your user by name:

```sh
sudo setfacl -m "u:$USER:rw" /dev/fastrpc-cdsp /dev/dma_heap/system
```

That lasts until the next restart. To have it done at every start (`/etc` is writable; the rule passes `udevadm verify`, but has not been tried through a restart):

```sh
sudo tee /etc/udev/rules.d/60-hexed.rules > /dev/null <<RULES
ACTION=="add", SUBSYSTEM=="misc", KERNEL=="fastrpc-cdsp", RUN+="/usr/bin/setfacl -m u:$USER:rw \$env{DEVNAME}"
ACTION=="add", SUBSYSTEM=="dma_heap", KERNEL=="system", RUN+="/usr/bin/setfacl -m u:$USER:rw \$env{DEVNAME}"
RULES
```

## 2. On the host: the NPU's own files, in your home folder

They come from the maker of the device and have to match the firmware that runs on the NPU; in Android they lie in `/vendor/dsp/cdsp`. Put all of them into
`~/hexagon-dsp/cdsp`, so that this file exists:

```sh
ls ~/hexagon-dsp/cdsp/fastrpc_shell_unsigned_3
```

## 3. The container

```sh
distrobox create --name hexed --image registry.fedoraproject.org/fedora:latest
distrobox enter hexed
```

Everything from here on **inside the container**. The packages:

```sh
sudo dnf install libyaml libbsd libgomp libstdc++ curl tar gzip bubblewrap tmux
```

The driver looks for the NPU's files in `/usr/lib/dsp`, among other places. A link is enough, and no configuration file is needed:

```sh
sudo ln -s ~/hexagon-dsp /usr/lib/dsp
```

## 4. hexed

```sh
curl -fLO https://github.com/Keiszer/hexed/releases/download/v0.1.0-pre.5.1/hexed-v0.1.0-pre.5.1-linux-arm64.tar.gz
tar -xzf hexed-v0.1.0-pre.5.1-linux-arm64.tar.gz -C ~
~/hexed/hexed-engine --npu
```

It should name your NPU and say `Qwen4 models: may run`. `the driver did not answer` means that step 1 is missing or was lost with a restart.

```sh
~/hexed/hexed everywhere                                  # the first start only sets hexed up, then stops
cd ~/projects/my-project && ~/hexed/hexed here -m MODEL.gguf
```

`hexed here` also needs plain Pi or Pi-Bolt in the container ([here.md](here.md#needed)). The rest is as everywhere: [setup.md](setup.md#4-get-a-model). Problems that are known: [limits.md](limits.md).

## 5. Day to day

- Start hexed from the container, not from the host, which lacks the packages: `distrobox enter hexed`, then `hexed here`.
- A server started with `hexed everywhere` can be reached from the host under the same address; the network is shared.
- hexed, its settings and the models lie in your home folder and stay when the container is deleted. The packages and the link from step 3 have to be made again.
- In the log, `the first DSP session did not start` mostly means the link or the files from step 2: missing, or from another firmware.
