# hexed on a Snapdragon 8 Elite with Linux

**Very experimental.** One device has answered so far, an AYN Odin 3 Portal, with an earlier test build of hexed and the smaller Quasar file (IQ2_XXS). The package `v0.1.0-pre.2`
holds the same changes, but has not run on such a device yet.

> **Do not load a Qwen4 model with `v0.1.0-pre.1` there.** On that device a session on an NPU connection without memory protection stopped the whole device, four times out of four.
> From `v0.1.0-pre.2` on, hexed looks for such connections and does not use them.

- **AYN Odin 3 Portal with Armada:** [step by step](odin-3-portal-armada.md), with measurements.
- **Another device:** only Linux is supported, not Android. The kernel has to offer `/dev/fastrpc-cdsp`, and the NPU's own files come from the partition `dsp` of the device. The way through a
  container on an immutable system is described [here](immutable-fedora.md). Then ask the NPU, which loads no model:

```sh
~/hexed/hexed-engine --npu
```

It names the version, the vector units (6 or 8 are supported), and the connections that are safe. Please tell us what yours reports.

## What is different from an X2 Elite

- **More sessions.** Without extended memory each NPU session has to stay below 4 GB, so a model is spread over several: four for IQ2_XXS with `--compact`. Each needs a safe connection.
- **Less memory.** The weights cannot go to swap. IQ3_S and larger do not fit into 16 GB.
- **No drafting** ([drafting.md](drafting.md)): it works on the X2 Elite only so far.
