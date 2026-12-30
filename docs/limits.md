# Known limits and problems

hexed is experimental. **Save your work before you use it.**

## Crashes

- The development laptop has restarted without warning several times since 2026-12-26. The cause is unknown. NPU programs were running in
  some of these cases, not in all; in one, an NPU program was just starting.
- On a Snapdragon 8 Elite (Odin 3 Portal) a fault in this area can stop the whole device. **Never load a model there with `v0.1.0-pre.1`.**

- **On the Odin 3 Portal, never start a second hexed beside a running one** (`hexed-engine --npu` counts, too): it can stop the whole device.

- On the Odin 3 Portal a `--power-mode` below `burst` does not hold while writing: the NPU goes to its full clock. It holds while reading prompts.

## What does not run

- Snapdragon X, first generation (Hexagon v73), Snapdragon 8 Gen 2 and 8 Gen 3, Windows, Android.
- Other X2 chips than the one tested are untested.
- On the X2, drafting with a drafter needs exactly two NPU sessions; with a model split over more, hexed writes without it. On the 8 Elite
  drafting is new and has had little testing.
- Models other than Quasar run one conversation at a time, draft only with their own draft layer or the text
  (X2 Elite), and few have been run through `hexed` on an NPU. Follow-up questions with a draft layer have not been run
  on an NPU. `hexed describe FILE` says whether a file runs ([models.md](models.md)).
- The NPU takes one request at a time.

## Features with a catch

- `two-stage` needs a small matrix made for your model file (`hexed brew MODEL.gguf --two-stage`); not measured on the 8 Elite ([tuning.md](tuning.md#output-layer-in-two-stages)).
- `ssd-awake` needs a helper that is not in the release packages ([security.md](security.md#the-ssd-helper)).
- `hexed simmer` (`tune`) is not finished.
- An older hexed cannot read a 4-bit drafter.

## Memory and heat

- The model's weights cannot go to swap ([tuning.md](tuning.md#memory)).
- On the Odin the hottest sensor reached 102 to 103 °C around loading, about 70 to 78 °C while writing. Which sensor that is, is not known.

## Answers

- On the 8 Elite with IQ2_XXS, asked about item 171 in a list of 180 (3,877 tokens), the model gave the number of item 179. The cause is
  open; a similar question in 1,500 tokens was answered right.
- The 4-bit and 5-bit caches probably cost a little accuracy ([tuning.md](tuning.md#smaller-cache)).

## The figures

- Several are from a single pass, on one device each ([benchmarks.md](benchmarks.md)).

## Not tested

Long sessions, sleep while hexed runs, games beside it, long contexts on the 8 Elite, drafting above about 10,000 tokens of context in
accuracy tests, other Linux distributions than the two used.

## `hexed here`

- An extension of your own Pi that needs a program outside the sandbox can fail there; `hexed here -- -p "..."` then ends with an error. Switch it off with `hexed extensions`.
