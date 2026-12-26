# hexed on a Snapdragon 8 Elite with Linux

**Qwen4 models do not run on it yet.** Its NPU is a Hexagon v79. The engine has a version for v79, but that needs 8 vector units, and the first device we could ask, an AYN Odin 3
Portal, has 6. hexed says so and stops. The version itself ran on the NPU of a Snapdragon X2 laptop, as close to llama.cpp as the one for the X2.

- **AYN Odin 3 Portal with Armada:** [step by step](odin-3-portal-armada.md), as far as it goes today.
- **Another device:** only Linux is supported, not Android. The kernel has to offer `/dev/fastrpc-cdsp`, and the NPU's own files come from the partition `dsp` of the device. The way through a
  container on an immutable system is described [here](immutable-fedora.md); then ask the NPU:

```sh
~/hexed/hexed-engine --npu
```

If yours reports something other than 6 vector units, please tell us.

Without extended memory each NPU session has to stay below 4 GB, so a model is spread over 6 to 10 sessions and needs about 2 GB more than on an X2.
