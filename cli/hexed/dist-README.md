# hexed

Runs language models on the NPU of a Snapdragon X2 laptop with Linux. The folder `v79`, if there is one, holds the engine for the Snapdragon 8 Elite and is used there by itself; `./hexed-engine --npu` says whether the NPU here answers and fits.

```
./hexed here         in the folder of a project: the model and Pi, a coding assistant, in a sandbox
./hexed everywhere   a server for other machines, protected by a key
./hexed summon       fetches a model from Hugging Face
./hexed brew         makes a smaller GGUF from a GGUF, or the files of a drafter (docs/drafting.md)
```

The first start only puts `hexed` on your PATH and writes `configs/config.json` in this folder. Set `"model"` there, or give one with `-m FILE`.
What `here` and `everywhere` were last started with is remembered in `configs/last-start.json`; `--fresh` leaves it out.
`configs` stays when this folder is made anew.
Keep this folder where it is: the link on your PATH points into it.

- `hexed help` lists all commands and options, `hexed status` shows what is running, `hexed stop` ends it.
- `docs/here.md`: the window, the sandbox, access to websites and to your own logins. `docs/config.md`: every setting. `docs/drafting.md`: faster writing with a second model.

## Models

| Model | State |
|---|---|
| Qwen4 35B "Quasar", IQ3_S | works with `here` and `everywhere`; about 20 GB of free memory |
| Every other GGUF whose parts the universal loader knows, for example Gemma 4, LFM2.5, LFM3, Muse-Glimmer, Qwen2.5, Qwen3, Qwen3.8 | new: needs the folder `steps`; `./hexed describe FILE` says whether a file runs, and if not, why. Without drafting; one conversation at a time. An architecture whose rules the loader does not know, such as Llama, is refused until `cli/steps/accept.py` of the source has found them |

Quasar also needs its engram table. If it is not in the model's folder, name it with `--table FILE` or with `"table"` in the config file.

## Good to know

- Loading takes about 15 seconds. The NPU stays at full clock as long as hexed runs, even when it is idle: on battery, end it with `hexed stop`.
- Under `here`, Pi runs the model's commands without asking you. Look at what it changed before you run or commit it.
- `everywhere` speaks plain HTTP: use it in a network you trust, or behind a VPN.

`VERSION` says from which source this was made; `sha256sum -c SHA256SUMS` checks the files.
