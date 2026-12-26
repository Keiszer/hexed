# Contributing

This is experimental code for one kind of hardware. Open an issue before large changes.

## What you can check without the SDK or a DSP
The host checks in `.github/workflows/host-tests.yml`. Run the same commands locally with gcc and Python 3.
`sim-test/chain-two/run.sh` and `cli/quasar/test/wait_test.c` run without the SDK too, but fail today.

## What needs more
- Simulator tests in `sim-test/`: Hexagon SDK.
- Speed figures: a recorded run on the DSP. Simulator counts are not timings.

## Kernel changes
A new or changed kernel is not finished until the rules at the top of `docs/development.md` are met
(row in `docs/kernel-pairs.tsv`, a measured DSP time, `python3 test/kern_pairs.py --write`, tests).
Never edit `sc3_kern_pairs.h` by hand.

## Rules for every pull request
- Say what was measured, how, and on which machine. Say what was not tested.
- Do not add SDK files, generated stubs (`*_iface*`), libraries, binaries, models, weight dumps or logs.
- Do not add absolute paths from your machine; add a variable to `local.env.example` and call `need` (`hexed-env.sh`).
- Code from elsewhere: name the source and licence in the file and in `THIRD_PARTY_NOTICES.md`.
- You agree that your contribution is under the project's licence.
