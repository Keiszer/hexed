# hexed on a Snapdragon 8 Elite with Linux

**Very experimental.** One device has answered so far, an AYN Odin 3 Portal, with the smaller Quasar file (IQ2_XXS), writing about 24 tokens per second
([figures](benchmarks.md#v010-pre4-on-the-8-elite)). Measured with a test build of the engine in `v0.1.0-pre.4`; the release package itself has not run on that device (its NPU library
matches the tested one, addresses aside).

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
- **Drafting is new** ([drafting.md](drafting.md#snapdragon-8-elite)): it runs since pre.4, with little testing. Use a 4-bit drafter.
- **Answers and heat:** see the [known limits](limits.md).

## Why only some connections are used

A model is spread over several NPU sessions, and each takes a connection that the kernel offers. In the device tree of kernel 7.2.6 (`sm8750.dtsi`), the entries of connections 12 and 14
overlap with others, so the kernel gives them no memory protection (no IOMMU group). When a session got connection 12, the device stopped within seconds, without a message; 14 was not tried. Armada's own NPU
services held four of the safe ones. hexed counts what is left and uses larger, fewer sessions. If there are not enough, it does not start.
