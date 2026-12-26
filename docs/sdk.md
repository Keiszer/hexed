# The Hexagon SDK

Building the DSP library needs Qualcomm's Hexagon SDK **6.7.0.0** with Hexagon Tools **21.0.04** (both in one folder
tree). It is not part of this repository, and you get it from Qualcomm under Qualcomm's terms. Read the licence files
that come with the download before you use it. We cannot tell you what they allow.

**What we tried:** building on one ARM64 laptop (Snapdragon X2 Elite), with a trimmed copy of SDK 6.7.0.0 that
has no documentation and no licence files. We did **not** try the official download, its installer, or any x86-64
machine. Such steps are marked "not tried".

## Get it

- Page: <https://softwarecenter.qualcomm.com/catalog/item/Hexagon_SDK> ("Community Edition").
  Choose Linux, X86, Debian, version 6.7.0.0.
- Account: a Qualcomm engineer [wrote](https://github.com/qualcomm/fastrpc/issues/193#issuecomment-4152321740) that the
  Community Edition needs no login. The page also has a Login button. Not tried.
- The website has its own terms of use, linked at the foot of the page.

### The way llama.cpp does it

llama.cpp uses the same SDK and tools versions for its Hexagon backend. Its
[Snapdragon guide](https://github.com/ggml-org/llama.cpp/tree/master/docs/backend/snapdragon) names two sources:

- **Qualcomm's own download**, the page above. Use this one if you want the complete SDK with its licence files.
- **Smaller packages and Docker images** from the [snapdragon-toolchain](https://github.com/snapdragon-toolchain) project. Our
  own copy looks like one of these: it works for the build, but it has no licence files. Qualcomm's terms still apply to it.

The guide's build steps are for llama.cpp. For [Linux](https://github.com/ggml-org/llama.cpp/blob/master/docs/backend/snapdragon/linux.md)
they run inside an x86-64 Docker image that already holds the SDK, and nothing is installed on the machine itself. hexed's build
scripts do not support that image yet. For hexed only the SDK folder matters: set `HEXAGON_SDK_ROOT` to it and follow the steps below.

## Install on Linux x86-64 (not tried)

Unpack the archive, then run once inside the SDK folder:

```sh
source setup_sdk_env.source     # sets the variables and builds qaic; needs make and python
```

**The build scripts of this repository do not work on x86-64 as they are.** The DSP build asks for a mounted FEX root
file system, and the host programs are linked against ARM64 libraries.

## Install on Linux ARM64

The SDK's tools are x86-64 programs. We run them with [FEX](https://fex-emu.com) (distribution package `fex-emu`, version
2604).

1. Install FEX with its handler for x86-64 programs (`/proc/sys/fs/binfmt_misc/FEX-x86_64` exists afterwards).
2. Give FEX an x86-64 root file system (`FEXRootFSFetcher` downloads one; FEX's `Config.json` names the one to use).
3. The DSP build also insists on a root file system **mounted** at `$XDG_RUNTIME_DIR/llama-x86root`. We mount an image
   there with `erofsfuse`: `erofsfuse IMAGE "$XDG_RUNTIME_DIR/llama-x86root"` (not tried from a fresh system). The
   build does not mount it for you.
4. Unpack the SDK. Set `HEXAGON_SDK_ROOT` to its folder, in the environment or in `local.env`.

## What the build expects

Under `$HEXAGON_SDK_ROOT`:

| Path | What |
|---|---|
| `tools/HEXAGON_Tools/21.0.04/Tools/` | compiler, linker, DSP runtime libraries |
| `build/cmake/` | CMake helper files |
| `incs/`, `incs/stddef/` | SDK headers |
| `rtos/qurt/computev81/` | headers of the DSP's operating system |
| `ipc/fastrpc/qaic/bin/qaic` | interface compiler (`setup_sdk_env.source` builds it if it is not there; not tried) |

The other things the build needs (llama.cpp, `libcdsprpc`) are listed in [building.md](building.md).

## Check

On ARM64 (leave out `FEX` on x86-64):

```sh
FEX "$HEXAGON_SDK_ROOT/tools/HEXAGON_Tools/21.0.04/Tools/bin/hexagon-clang" --version
# expected first line: QuIC LLVM Hexagon Clang version 21.0.04
FEX "$HEXAGON_SDK_ROOT/ipc/fastrpc/qaic/bin/qaic"
# expected: No input files given.
mountpoint "$XDG_RUNTIME_DIR/llama-x86root"
```

This shows that the tools start. It does not build anything.

## Common errors

| Message | Meaning |
|---|---|
| `error: HEXAGON_SDK_ROOT is not set` | set it, or fill in `local.env` |
| `KEEP_MNT=1 required` | put `KEEP_MNT=1` before the DSP build command |
| `required pre-existing FEX rootfs mount missing` | step 3 above |
| `XDG_RUNTIME_DIR required` or `must not be under host tmp` | run in a normal login session |
| `REFUSING pre-existing build dir` | choose a new `SC3_SESSION_BUILD_DIR`; the build never overwrites |
| `pinned libcdsprpc missing`, `not the pinned 1.0.10` | `CDSPRPC_DIR` must hold `libcdsprpc.so` of fastrpc 1.0.10 |

If `qemu-x86_64` is also registered for x86-64 programs, some tools may start under QEMU. The build starts each compiler
step under FEX itself for this reason (`candidate/engine/sc2/fex-tool.sh`).
