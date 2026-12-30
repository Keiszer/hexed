# Development rules

Run names such as `2026-12-25-a1-...` and commit ids refer to test logs and history that are not published.

## Every kernel change must re-pick the fast and `--compact` kernels

The model loader has two kernel sets: fast (the default) and memory-efficient (`--compact`, opt-in for the whole model).
Both are chosen per weight format from [kernel-pairs.tsv](kernel-pairs.tsv), the only place the choice is made.

**A kernel optimization, a new kernel, a changed layout or a new weight format is not done until:**

1. It has a row in `docs/kernel-pairs.tsv`: stored bytes per 256 weights, measured time and status. Record kernels that lose too,
   and say why. A slower kernel that is smaller is a `--compact` candidate, not a failure.
2. Its time comes from a recorded DSP run (12096x8192, 8 threads, median). Simulator estimates do not count.
3. `python3 test/kern_pairs.py --write` has re-picked both sides and regenerated `sc3_kern_pairs.h`. Never edit that file by hand.
4. If a side changed, the loader can pack and read back the new kernel, and `test/run.sh` passes. It tests every kernel in the pairs.
5. The report for the change says which pairs moved, or that none did.

How a pair is picked, among kernels a loader can prepare in advance:

- **Fast:** the least time. Kernels within 3 % count as equal, and the smaller one wins.
- **Compact:** the fewest bytes, if that saves at least 5 % over the fast kernel. Otherwise both sides use the fast kernel.
- **Never picked:** kernels that mix the input into the weights (`fold`), and rounded-scale kernels where an exact one exists (`approx`).

A kernel that is built and simulator-checked but has no recorded DSP time gets the status `new`. The loader never picks it, `kern_pairs.py`
lists it as waiting, and `sc3_quasar --with TYPE:MODE` can still pack and check it. After the run, set its time, change `new` to `use`, and re-pick.

F32 matrices are a storage choice, not a kernel pair: the loader stores one as BF16 (kernel 701) when every weight fits BF16 exactly,
which halves it and gives the same output bytes. Otherwise it stays F32 (702).

`python3 test/kern_pairs.py` fails when a kernel source has a kernel the table lacks, when a stored size or the newest measured time
(kbench4's table, or else a recorded log) differs from the table, or when the generated header is stale. Times whose log has been
deleted are only listed. Run it before calling kernel work finished.

## Build defaults

`build_sc3_session.sh` builds the fully optimized engine unless told otherwise:

- `SC3_QWEN4_QUASAR=1` alone: Quasar with every optimization, engram, extended memory and all formats. Add `SC3_x=0` to leave one out.
  Since 2026-12-25 that includes prompt batches with whole-number products (`SC3_TWO_TOK`, `SC3_PP_BATCH`, `SC3_PP_INT`, `SC3_QWEN4_QSA_BLOCKS`, `SC3_QWEN4_QSA_Q8`) and the newer options for single tokens (`SC3_QWEN4_FA_ROWS`, `SC3_QWEN4_MOE_LEAN`, `SC3_QWEN4_GDN_LAZY`, `SC3_QWEN4_MOE_STREAM`, `SC3_QWEN4_AHEAD`, `SC3_QWEN4_FA_TILES`): the recipe `q8ppahdint` of `sim-test/b.sh`. An option left out also leaves out what needs it. `SC3_QUASAR_FAST=0` builds without this group, as before.
- No switches, or only `SC3_x=0`: Qwen3-1.7B with every optimization that applies to it, all formats and the corrected 8-bit cache. `SC3_M6_KV_Q8=0` keeps the cache in BF16.
- Any other switch without `SC3_QWEN4_QUASAR=1`: exactly the switches given.
- `SC3_UNIVERSAL=1`: with the group above, too, and with `SC3_STEPS`: models as a list of steps (`sc3_steps.h`), which is every model but Quasar. `SC3_STEPS=0` leaves it out; programs must then be built against that library again, because the header differs. Qwen3-1.7B gives the same 992 tokens from the shared library as from its own, at the same speed (`2026-12-25-a1-q3uni-dev`).
- `SC3_DEFAULTS=0`: exactly the switches given, for Quasar too. Use it in comparisons with older builds, or with one part left out of a partial list.

GDN, MoE, hyper-connections, chained layers and the lean cache work on Qwen4's blocks, so they do nothing for Qwen3. A new optimization that becomes a default belongs in the list at the top of the script.

### One library for every model

`SC3_UNIVERSAL=1` builds one library for Quasar, for every model that is a list of steps and for Qwen3-1.7B's older program; each session's header picks the model. What only suits a list of steps (Q4_0 and Q4_K in 8 bits, more than 4,096 inputs in 8 bits: `sc3_qk_more`) is off in Quasar's sessions, whose results are to stay the same to the last bit. `sim-test/qk/choice.sh` checks that choice. `cli/build-universal.sh OUT ENGINE_BUILD` puts it in one folder with `hexrun`, which reads a GGUF's settings and tensors (`cli/model_info.c`), never its file name, and starts the right program:

    hexrun --model M --describe      what the model needs, and what is missing if it cannot run
    hexrun --model M --prompt TEXT   run it (Quasar also needs --table)

**Requests of 2 to 8 tokens in a list of steps** (guesses that are checked). The step for many tokens lets all threads share every piece of a matrix; with a few tokens they mostly wait for each other, so that a check of 2 cost 2.7 to 2.9 single tokens. Now:

- Every matrix goes by `sc3_pp_mat_few.h`, Quasar's way: each thread loads and unpacks strips of its own (`sc3_pxf_reset_any` in `sc3_steps_mat_rows`). It takes bytes and half precision, 1,024 to 8,192 inputs, strips of any length. With five shares (`SC3_PP_FIVE`, v79) it is refused and the old way stays: its last of eight threads multiplies, and with five no thread has that number.
- Experts go token by token, as those of a single token do (`sc3_steps_each`): expert by expert, each matrix was a hand-off of its own.
- Results: the same bytes in half precision and in every format in bytes but Q5_K (752), where a check moves one weight in 37,000 by one rounding step (b4739ae7, no loss of accuracy found). Experts are rounded as in single tokens.
- NPU, 2026-12-29 (`a script not published`): with Qwen3.8-27B a request of 2 to 8 tokens costs 1.66 to 1.73 single tokens instead of 2.75 to 2.89, with the same scores. Gemma 4 26B with `--draft-text` writes a file again at 70.6 tokens/s instead of 52.3, 44.9 without guesses.
- Bit 15 of a request's K (`half=0x8000` in `steps_gen --runs`) takes both old ways.
- **8 bits for GDN and attention, by model** (`struct ms_rules` `.bytes` in `cli/model_steps.c`): several tokens at once take dense layers and experts with 8-bit weights, every other kind of step in half precision (`SC3_STEPS_HALF`). A model whose scores were looked at can have GDN and attention with 8 bits, too; the loader turns the bits of these kinds round in every request's K, the engine is the same. On for `qwen35`, measured with Qwen3.8-27B IQ4_XS (NPU 2026-12-30): a check of 2 tokens 188 -> 157 ms, 8,192 tokens read at 285 -> 319 tokens/s, KLD against half precision everywhere 0.0012 -> 0.0052 after 16,128 tokens, nll +0.001 +- 0.010, same first choice 96.5 %; three answers with guesses of the draft layer and the short output layer 9.5 -> 12.7 tokens/s together with the long strips below. `HEXED_BYTES=no|gdn|attention|gdn+attention` overrides it for any model, and `half=0x480` turns both round in tests. Before another model gets it: `a script not published` with `LONG=1` for its file. Test: `sim-test/steps/bytes.sh`.
- **Long strips with a gap** (`load_chunk`, `sc3_ppx_reset`): a strip of more than 64 KiB whose bytes are no multiple of 128 is a transfer of its own, two a chunk. Until 2026-12-30 such a strip came one a chunk, and bytes need pairs, so the matrix went in half precision, in batches and in checks: with Qwen3.8-27B `ffn_down` in IQ4_XS and Q6_K (4,352 inputs a part, 43 of 64 layers, 2.06 GB), 124 instead of 53 cycles a tile to unpack. Bit 19 (`half=0x80000`) keeps the old choice. Test: `sim-test/ppmat/run.sh` with `KCUT=4352`, faults `far` and `far-one`.
- Tests: `sim-test/ppmat/run.sh` (CASES with few and few-half, KCUT for strips of uneven length), `HALF` in `sim-test/ppfew/ctl.sh`, `each-*` in `sim-test/steps/driver.sh`; NPU: `a script not published`.

**Wrong guesses are taken back with every kind of state** (`SC3_STEPS_CHECK`, `sc3_steps.h`). Keys and values need nothing, a later row is written over them. The states of GDN and DeltaProduct and the history of convolutions cannot be counted back, so a check leaves them alone:

- **A check** is a batch of up to 8 tokens with bit 31 set in its mode. What it would change waits in the layer's own place behind its state (`undo_off`): a record of 128 bytes, the history and the inputs of the convolution, and for GDN and DeltaProduct the updates as lists, the kind Quasar's engine has for its drafts (`struct sc3_gdn_lazy`).
- **The next request** tells by its position how many of the tokens stay, from none to all. It has at most 8 tokens, too, and the kept updates go into the state on its way through the state step. A position outside the last check is refused with -57.
- **DeltaProduct** makes 3 updates a token and a list holds 8, so a check goes in parts of 2 tokens. Each part finds the lists of the parts before it (`n_past`), and the state in memory stays (`hold`). In its lists keys and changes have changed places, because every head has a key of its own.
- **Whoever puts other states in place** (another conversation, a mark) sets `n` in the records to 0: `copy_states` in `steps_gen.c`.
- **Loader:** `--undo 1` makes the places; `hexed-engine` does so with `--draft-text`. A library that cannot do it lacks `SC3_STEPS_UNDO_MARK`, and guesses are left out with a note. That is so on v79, whose library is built without `SC3_STEPS_MULTI`. Tests on a model: `guess=TOKENS:RIGHT` in `steps_gen --runs` reads a text in checks with made-up tokens in them.
- **On the NPU** (2026-12-30, `a script not published`): 48 tokens in checks of 5 and 8 with wrong guesses among them against single tokens, mean KLD: LFM3-1.7B 0.0083 (requests of 8 without guesses 0.0083), Qwen3.8-27B 0.0012 and 0.0010 (0.0011), NemoChonk 0.0110 and 0.0099 (0.0102).
- **New fields of `sc3_ppg`** need a value in `prepare()` of `sc3_pp_gdn_layer.c`, too: QUASAR's state step shares its memory with the matrix before it, and nothing clears it (`sim-test/ppgdn/ctl.sh`, fault `left-lists`).
- **Memory** (from `--plan`): 49 MB for Qwen3.8-27B, 63 MB for NemoChonk, 1.5 MB for LFM3-1.7B, only with `--draft-text`.

### A model's own draft layer (`--draft-mtp`, 2026-12-30)

- **Plan:** `ms_add_draft` (`cli/model_steps.c`) puts the draft layer's steps behind the model's own: two joining steps, then a layer like any other. `ms_list.draft` says how many; `main_n()` in the loader is the number without them. It lies in the last part, before the output layer's record.
- **Joining:** `SC3_STEP_JOIN` multiplies one half of a row by a square matrix. The file has one matrix for both halves, but one matrix may have at most 9,216 inputs, so the loader cuts it by inputs, as it does with wide dense layers. The host makes the row: `enorm * rms(embedding)` and `hnorm * rms(h)`, where h is the model's row behind its output norm. It sets the residual to 0, so the two products add up there and no special path is needed.
- **Its own norm:** the output layer applies the model's output norm. If the draft layer has another one, the host multiplies its row by the quotient of the two first; only a common factor remains, which changes no order.
- **What it sees** (`cli/steps/steps_draft.h`): every token that stays, with the model's own values before it. Prompts right behind each batch; tokens of an answer from a list before the next guess. Going back in a conversation loses the values before the first new token: zeros stand there, and only that guess gets worse.
- **Library:** `SC3_STEPS_JOIN_MARK` tells the loader that it knows the step. Without it, or on v79, `--draft-mtp` is left out with a note.
- **Tests without the NPU:** `sim-test/steps/driver.sh` (faults `join-*`), `area.sh`, and `cli/steps/test/serve-check.sh` with `DRAFT_LAYER=` a model cut down by `cut_model.py`: 60 conversations with the same answers, no token missed, no wrong values (faults 10 to 12). On the NPU: `a script not published`, results in `a script not published`.
- **Learnt rates fade** in steps without guesses (`hx_layer_fade`): such steps teach nothing, and a few wrong guesses would otherwise end the guessing for the rest of the answer.
- **Tests:** `u-*` in `sim-test/steps/driver.sh` (control, 28 faults), `sim-test/ppgdn/any.sh`, `sim-test/gdp/gdp.sh` (with KEEP) and `sim-test/ppgdn/undo.sh` (the real steps in the simulator), `sim-test/steps/elem.sh` (rows of a convolution), faults 8 and 9 in `cli/steps/test/serve-check.sh` (conversations).

A model runs only if its layers, sizes, rope base and epsilon are ones the engine has; otherwise `hexrun` names what is missing and exits with 3. New layer sequences are added in `decide()` there. Extended memory and splitting into DSP sessions follow from the layer sequence. The switch is off by default. DSP run 2026-12-23-a1-universal-r2-dev (dev PASS): same results as the separate libraries for Qwen3-1.7B Q4_0 and Quasar IQ3_S, 0.6% more time per token for each; `--compact` not run on the DSP. Qwen3's program refuses replies whose spare words are not zero, so the library clears them for its sessions. Tests: `cli/test/hexrun-test.sh`, `UNIVERSAL=1 ALLFMT=1 cli/build.sh OUT mock` with `cli/test/run.py`.

## Other NPUs: v79 (Snapdragon 8 Elite) and v73 (Snapdragon X, first generation)

The v79 library ran on a Snapdragon 8 Elite (2026-12-26 and 27) and on the NPU of a Snapdragon X2, which accepts libraries of older versions; v73 is unfinished. Program and library must come from the same build settings, because the work areas differ: `dist.sh` puts a program of its own for every further library into `vNN/`, and `hexed-engine` goes over to it (`cli/dsp_chip.h`): at a start it asks the NPU which one it is; for `--check` and `--repack`, which need no NPU, it goes by the name of the chip in `/proc/device-tree/compatible`. `SC3_DSP=v79` or `v73` of `build_sc3_session.sh` picks the DSP version; the library is then called `libsc3session-v79.so`. Without it the v81 library is built, byte for byte as before the switch existed.

| | v81 (Snapdragon X2) | v79 | v73 |
|---|---|---|---|
| Models | Qwen4, Qwen3-1.7B | Qwen4, Qwen3-1.7B | Qwen3-1.7B, unfinished |
| Threads that compute | 8 | as many as there are vector units, at least 5: 6 on the 8 Elite of an AYN Odin 3 Portal | 4 (`SC3_HVX4`) |
| Memory of one session | experts beyond 4 GB (extended memory) | everything below 4 GB, so Qwen4 35B IQ3_S takes 7 or 8 sessions instead of 2 (`--plan`) | below 4 GB |
| Floating point in HVX | IEEE | IEEE; one conversion is missing | qf32 and qf16 |
| Kernels for IQ3_XXS and IQ3_S | 761, 762 | 761, 762 | 750, 751: the loops of the others need two shifts a packet |

- **Six vector units.** The steps cut their work into eight fixed shares (64 rows of an expert, 256 hidden values, two heads). With `SC3_TWINS` (always with v79) the eight shares stay, but two of them can live on one thread and
  change over wherever one waits for a thread or a transfer (`dsp/sc3_twin.h`, `sc3_twin.inc`). A new loop that waits for another thread needs `SC3_YIELD()`, or it hangs for ever when both shares sit on one thread. Same tokens as
  with eight threads; on an X2 (IQ3_S, 60 tokens, 2 sessions) 27.9 tokens/s with six and 38.8 with eight. `QUASAR_THREADS=6` tries it with a v81 library built with `SC3_TWINS=1`.
- **Prompt batches in five shares** (`SC3_PP_FIVE`, on by default for v79; `SC3_PP_FIVE=0` leaves it out). Batches have seven vector shares and one for the matrix unit; on six threads two threads have two shares each, and the others wait for them.
  With five, every thread has one. The ways for up to 8 tokens (checks of drafts, `SC3_PP_SMALL`) are cut for seven and keep them, so with both switches the number is a variable, `sc3_pp_vec_now`: `SC3_PP_VEC_SET` before a request's first step, while no
  other thread is at work. Sizes take `SC3_PP_VEC_MOST` (room for every share) or `SC3_PP_VEC_LEAST` (the largest part a share can get). A new kind of batch step needs its number in `sc3_tok_share` or `SC3_STEPS_FIVE`: a step that is not listed there gets the
  worker's number, and the wrong thread drives the matrix unit. On a Snapdragon 8 Elite (2026-12-29, three starts each in turns, 26,342 tokens in batches of 4,096): 1,309 tokens/s with seven, 1,457 with five.
- **Memory.** Weights cannot go to swap, other programs can. If less is available than the model needs and 1 GB beside it (`--ram-headroom`), `he_room.h` has idle memory of other programs moved to zram and swap, first through the user's
  control groups (`memory.reclaim`), else with a helper that takes DMA memory piece by piece and gives it back. The helper uses up nearly all free memory for a moment, so below v81
  it runs only if the least that a start needs is missing, not for the usual reserve of 1 GB; that may then be smaller. The need of `he_plan.h` was compared on an X2 (IQ3_S, 7 sessions): 17.3 GB calculated without what is kept to spare, 16.8 to 17.5 used.
- **Starts below v81** (`QUASAR_PACK_CORES`, 2026-12-27; measured on 2026-12-27. Full clocks: the hottest sensor 94 and 96 C instead of 103, no longer than a moment above 95 instead of 5.5 s, loading about 1.5 s longer; 0.7 GB of room in 2.0 s with four threads, 0.6 GB in 3.0 s with one (`QUASAR_ROOM_ASKERS`, 1 to 8). Held to 2.2 GHz: 55 instead of 64 to 66 C, 0.6 GB in about 12 s with one thread, four not measured. Available memory never below 980 MB). Every start on an AYN Odin 3 Portal took the hottest sensor to 102 to 103 C while the weights were packed, and available memory to between 0 and 459 MB
  before that. Two causes. Inside a container the user's control groups lie under `/run/host/sys/fs/cgroup`, which `he_room.h` did not look at, so it was always the helper that pressed memory out; now they are asked first there, too, and the
  line `[... GB more, asked for, gently: ...]` says which way it was. And the fastest cores packed, too: with the processor in power saver the same loading stayed at 45 C. So the threads that pack leave out the cores with 90 % or more of the
  highest `cpu_capacity`, if at least two others are left (`QUASAR_PACK_CORES=all`: as before; `slow`: on v81 too, where nothing changes by default). Tests: `cli/quasar/test/room_test.c`, `cores_test.c`.
- **Tests with the package's build** need its `lib` folder: without it the program takes the system's `libcdsprpc`, and with Fedora's 1.0.9 the first request of a model below 4 GB hangs (2026-12-26).
- `dsp/sc3_chip_old.h` holds replacements for missing instructions; the build puts it in front of every source for v73 and v79. A function that the NPU does not have shows only when the library is loaded there: run `sim-test/chip/loads.sh LIBRARY V81-LIBRARY` after every build for another version.
- `cli/dsp_chip.h` asks the driver for the NPU's version, vector units and fast memory before anything is loaded and takes the library of that version beside the program. `hexed-engine --npu` prints the answer. `HEXED_TEST_DSP="79:8:8"` stands in for it in tests. If the driver does not answer, v81 is taken.
- `QUASAR_GEN_TEST_NEAR=1` runs a v81 library without extended memory. Same scores to the byte as with it, for the same number of sessions.
- Measured on an X2 with Qwen4 35B IQ3_S, 1,205 prompt tokens and 60 generated: v81 in 2 sessions 35.6 tokens/s, v81 in 8 sessions below 4 GB 35.1, the v79 library in 8 sessions 35.1. An 8 Elite will differ.
- Distance to llama.cpp (mean KL divergence, positions 4,096 to 4,495; Chinese with v79 only 285 of them): story v81 0.0223, v79 0.0214, llama.cpp's own rounding noise 0.0198; Python 0.0074, 0.0059, 0.0049; Chinese 0.0231, 0.0230, 0.0187.
- Memory below v81 (`cli/quasar/he_plan.h`, bit 16 of `QUASAR_PARTS`, on by default; v81 is not affected): sessions are cut by bytes instead of by number of layers; all sessions use one work area, made before their processes part, so a prompt batch needs its room once and its residual is not copied between sessions; the memory needed is added up part by part instead of allowing 1.5 GB for everything that was not counted; at most 128 MB of the file are packed at a time. If memory is short, batches shrink to 512 tokens, then the smallest kernels are taken (not with `--save-state` or `--load-state`), then batches are dropped. On an Odin 3 Portal (v79) models ran in four sessions with `--compact` this way (IQ2_XXS, context 4,096, 2026-12-27); the ways out when memory is short were tried without an NPU only. `quasar_gen --plan` shows the parts. Tests without an NPU: `cli/quasar/test/split-check.sh`; `cli/quasar/test/fake_quant.py` imitates the header of a file with another quantization for `--plan`.
- The file's size does not tell what a low-bit model needs: per 256 weights IQ2_XXS takes 66 bytes in the file and 102 packed for the fast kernel, 70 for the smallest; IQ1_S 50 and 70. So an IQ1_S file needs about as much memory as an IQ2_XXS file with the smallest kernels.
- The processor counts, too: `cli/build-llama.sh` builds the llama.cpp parts without SVE, which the 8 Elite lacks, and `PORTABLE=1 cli/hexed/dist.sh` refuses a package with such instructions.
- Tests: `cli/test/dsp_chip_test.sh` (choice of library), `sim-test/chip/ops.sh v79` (every replaced instruction against the real one), `DSP=v79 sim-test/qk/run.sh` (weight formats), `sim-test/chip/stack.sh LIBRARY` (stack of 16 KB).

## Any GGUF, any format (`SC3_ALL_FORMATS`, on by default)

- One rule: `docs/kernel-pairs.tsv` -> `sc3_kern_pairs.h` picks the fastest kernel for each tensor's format; `--compact` picks the smaller one where a format has it. `sc3_fmt_pack.h` holds the choice and the packers for both model families; `test/engine_kernels.py` checks that the engine runs every pick.
- Qwen3-1.7B: `sc3_fmt_host.c` packs straight from the GGUF at start, so `blobs.bin` is not used. Quasar: `quasar_gen` packs while loading (below); `sc3_quasar pack` and `--pack` still use files on disk.
- The engine still runs only the Qwen3-1.7B and Qwen4 graphs. Files of another shape, and Qwen3 files over 2 GiB once packed, are refused.
- Split models (`NAME-00001-of-00003.gguf`, any number of parts, whichever part is named) load as one: `sc3_gguf_set.h` checks that the parts belong together (`split.no`, `split.count`, `split.tensors.count`), that none is missing or cut short and that no tensor comes twice, and names the file otherwise. The engram table may lie in any part, in the model's only file, or in a file of its own; its settings come from its own file or from its split set (`sc3_ple_host.h`). Tests: `sim-test/load/split_set_test.py`, `sim-test/ple/split_test.py`; `make_split.py` cuts a real model.
- NVFP4 and F8_E4M3 need their `.scale` tensors, one factor per matrix or row, applied to the result. Not supported for Qwen4 yet: `pack` refuses.
- The batched prompt path takes every format: `sc3_fmt_tiles.inc` decodes each stored layout to fp16 matrix tiles, so a new layout needs a decoder there too. It needs widths that are multiples of 256; otherwise prompts run one token at a time. Check with `sim-test/qk/run_tiles.sh`.
- Inputs are rounded to 8 bits with one scale per 32 numbers for Q4_0, Q4_1, Q5_0, Q5_1, Q8_0, IQ4_NL, MXFP4 and NVFP4 (`act_s32`), as ggml does, and for Q3_K, Q4_K, Q5_K, Q6_K, IQ3_XXS, IQ3_S and IQ4_XS, where ggml uses one per 256. Q2_K and the IQ1 and IQ2 formats use one per 256. A fast and a `--compact` kernel of one format must round the same way. A kernel that sums a whole 256 block before scaling cannot use the finer scales. `sim-test/qk/qk_ref.c` holds the same list.
- MoE experts in BF16 or F32 are refused by the engine.

## Quasar attention (`SC3_QWEN4_FA_OPT`, on for Quasar builds)

`build_sc3_session.sh` turns on the faster attention (`sc3_qwen4_fa_opt.c`) when `SC3_QWEN4_QUASAR=1` and `SC3_QWEN4_FA=1`. `SC3_QWEN4_FA_OPT=0` builds the old one, for comparisons. Qwen3 has its own attention and is not affected.

DSP time per token with about 990 tokens of context: 64.7 ms old, 31.6 ms new. The cache bytes are the same; the sums run in another order, so scores differ slightly (mean KLD against the exact reference 0.0367, old 0.0350). Evidence: `2026-12-23-a1-quasar-fa-dev`. Simulator check: `sim-test/fa/run.sh`.

Quasar scores from runs before 2026-12-23 were made with the old attention, so compare them byte for byte only with a build made with `SC3_QWEN4_FA_OPT=0`.

## Quasar hyper-connections (`SC3_QWEN4_HC_OPT`, on for Quasar builds)

`build_sc3_session.sh` turns on the integer version (`sc3_qwen4_hc_opt.c`) when `SC3_QWEN4_QUASAR=1` and `SC3_QWEN4_HC=1`. `SC3_QWEN4_HC_OPT=0` builds the float one, for comparisons. The packed weights are the same for both.

On the DSP the step takes 4.3 ms per token instead of 5.8, and a token of the 284-token text 30.3 ms instead of 31.8. Scores differ slightly (mean KLD against the exact reference 0.0312, float 0.0367; one text cannot rank them). Evidence: `2026-12-23-a1-quasar-hc-dev`. Simulator check: `sim-test/hc/run-opt.sh`, with data from `hc_ref`.

For a byte-for-byte comparison with a recorded Quasar run, build with the switches that run used: the 284-token text run in `2026-12-23-a1-quasar-fa-dev` (`new.bin`) needs `SC3_QWEN4_HC_OPT=0`; runs before 2026-12-23 also need `SC3_QWEN4_FA_OPT=0`.

## Hyper-connection mix in one hand-off (`SC3_QWEN4_HC_EARLY`, on for Quasar builds)

`build_sc3_session.sh` turns it on when `SC3_QWEN4_QUASAR=1` and `SC3_QWEN4_HC_OPT=1`; `SC3_QWEN4_HC_EARLY=0` leaves it out. Code: `sc3_hc_early.inc`, job kind 46. Each mix hands work to the threads once instead of twice, with two meeting points. The up matrix is queued behind the down matrix, every thread finishes the down step for itself, and the four gated streams are added up by all threads. The combine after a block is done by the next mix, except after the last layer of a request and before the engram step, which reads the residual itself. Output and residual are byte-identical. It changes only the one-token path and uses 4.8 MB of VTCM; with less, the mix takes the ordinary path.

Both multiplies have loops of their own (`sc3_qwen4_hc_early.inc`), gamma comes in by DMA ahead of the matrices, the residual and the block output are prefetched, and the values handed from part to part stay in VTCM. Measured on the DSP (IQ3_S, 284 tokens, scores byte-identical, `2026-12-23-a1-hc-decode-r4-dev`): mixes and combines 4.50 to 3.86 ms per token, a whole token 26.67 to 26.00 ms. Counting builds put the cycles of each part of the mix in fields 1 to 5 of the combine's row.

A thread waiting at a meeting point leaves as soon as any thread reports an error. Without that, one that saw the error a meeting point earlier never arrives, and the rest wait 20 seconds. `sim-test/hc-early/host.sh` tests this and the order of the combines; `sim-test/hc-early/run.sh [BUILD]` compares the results in the simulator.

## Quasar GDN step (`SC3_QWEN4_GDN_OPT2`, on for Quasar builds)

`build_sc3_session.sh` turns it on when `SC3_QWEN4_QUASAR=1` and `SC3_QWEN4_GDN_OPT=1`. The 2 MB state of a layer starts loading before the gate and the convolution instead of after them, the small weights are prefetched, and the BF16 beta/alpha product uses vectors. `SC3_QWEN4_GDN_OPT2=0` builds the step before it. Scores are byte-identical either way.

On the DSP the step takes 9.5 ms per token instead of 9.8; a whole token of the 284-token text 30.1 ms instead of 30.3. Evidence: `2026-12-23-a1-quasar-gdn-dev`.

When a token is refused (error -55 or -56), the queued loads must be drained before the next transfer; `sim-test/gdn-engine/run.sh` checks this with the engine's own control code. `sim-test/run-gdn.sh` compares the kernels bit for bit (set `X=-DSC3_QWEN4_GDN_OPT2=1` for a build that has it on).

## Early loads in the GDN step and the attention (`SC3_QWEN4_GDN_EARLY`, `SC3_QWEN4_GDN_LATE_Z`, `SC3_QWEN4_FA_EARLY`, on for Quasar builds)

`build_sc3_session.sh` turns them on when `SC3_QWEN4_QUASAR=1`, `SC3_QWEN4_GDN_OPT2=1`, `SC3_ALL_FORMATS=1` and `SC3_MULTI_ARENA=1` (the attention also needs `SC3_QWEN4_FA_OPT=1`). `SC3_QWEN4_GDN_EARLY=0` leaves out all three; the other two can be set to 0 alone. Output and saved state are byte-identical either way. They change only the one-token path.

- `GDN_EARLY`: three phases instead of five hand-offs; the state and the output matrix are queued during the phase before they are needed.
- `GDN_LATE_Z`: the last 4,096 rows of the input matrix, which only the gated norm needs, load during the convolution and the state update.
- `FA_EARLY` (`sc3_fa_early.inc`): the attention in one hand-off with four meeting points; every matrix is queued behind the one before it.
- All three use the whole 8 MiB of VTCM. With less, or with a format they do not handle, the layer takes the ordinary path.
- After an error the queues are emptied before the next step (job kinds 43 and 45).

Measured on the DSP (IQ3_S, 284 tokens, scores byte-identical): `GDN_EARLY` 27.81 to 27.14 ms per token (`2026-12-23-a1-gdn-early-dev`); the other two together 26.87 to 26.24 ms (`2026-12-23-a1-gdn-attn-r2-dev`; attention 2.80 to 2.40, GDN 8.71 to 8.50). Simulator checks: `LATE=1 sim-test/gdn-early/run.sh`, `sim-test/fa-early/run.sh`, and with `SPARSE=1` the attention over selected rows (`AHEAD=1 ROWS=1 KEEP=1 SPARSE=1`: as shipped, with transfers finishing out of order; faults g to l).

## Faster single tokens (`SC3_QWEN4_FA_ROWS`, `SC3_QWEN4_MOE_LEAN`, `SC3_QWEN4_GDN_LAZY`, on by default for Quasar)

They change only the one-token path; prompt batches and pairs keep their code. `sim-test/b.sh q8ppdec TAG` builds all three, `q8ppdecqp` the same with counters for the parts of the experts and the attention.

- `FA_ROWS` (needs `FA_EARLY`; `sc3_qwen4_fa_rows.c`): the threads share out the cached rows instead of the queries. Each thread serves all eight queries of a key and value head, so a row is unpacked once and not four times; the partial sums are merged after a meeting point. Scores and sums are whole numbers with a scale a block of 32 rows (error up to 2.5e-4 of a query's result, limit in the test 1.5e-3).
- `MOE_LEAN` (needs `MOE_OPT`): the eight experts and their weights come from the logits in one go with vectors (`sc3_moeo_pick`), without the softmax step before it; the BF16 products, SwiGLU and the shared expert's gate use vectors too.
- `GDN_LAZY` (needs `GDN_LATE_Z`): a layer's state stays unchanged in memory for up to eight tokens. The updates wait in a list (195 KB a layer, ordinary memory), and each token's output is put together from the stored state and the list. Every eighth token folds the list into the state; the layers do that at different tokens.
- With `GDN_LAZY`, whoever reads or changes a layer's state in memory must call `sc3_gdn_lazy_settle` first. The ordinary path, pairs and prompt batches do. A host program that looks at the state area itself sees it without the list.
- Scores are not byte-identical to a build without them: same formulas, other rounding.

Measured on the DSP (IQ3_S, `2026-12-25-a1-farows-dev`): 31.0 to 28.8 ms per token after 8,192 tokens, 29.3 to 27.5 after 1,920. Attention's rows give 1.4 ms, the experts 0.6, GDN about 0.2. Prompt batches are not slower. Accuracy (`2026-12-25-a1-decacc-dev`, 8,538 tokens of six texts): +0.0007 +- 0.0018 nats against the build without them, and no further from llama.cpp.

### Attention rows on the matrix unit (`SC3_QWEN4_FA_TILES`, on by default for Quasar)

- A layer keeps the 512 selected groups of rows as tiles of halves in ordinary memory; HMX multiplies them with the eight queries and with the weights, the vector threads only turn scores into weights. New groups are arranged once, when they are selected. Everything kept is dropped by any request that is not the next single token (`sc3_ahead_forget`).
- With it, the next mix's weights are loaded earlier, during the experts (`sc3_ahead.inc`).
- DSP, both together against the engine before (2026-12-25-a1-five-short, -five-long): 24.43 -> 23.79 ms a token after 1,920 tokens (corrected for passes slow as a whole: -0.49), 24.97 -> 24.65 after 8,192 (-0.29), 25.63 -> 25.27 after 86,845 (-0.32); reading as fast.
- The rounding differs from the vector way. Against llama.cpp, eight texts, 3,192 tokens (2026-12-25-a1-decacc3-dev): next tokens cost +0.0006 +- 0.0027 nats, KLD +0.0005 +- 0.0005.
- Not run: the 30,000 generated tokens this file asks for before a merge ("Loops the DSP does not always end correctly"). The longest passes had 250 tokens.
- Tests: `sim-test/fa-tiles`, `sim-test/fa-early` with `TILES=1`.

### Less waiting for memory (`SC3_QWEN4_MOE_STREAM`, `SC3_QWEN4_AHEAD`, on by default for Quasar)

A token reads about 2.6 GB of weights and rows; at the 127 GB/s that transfers reach, that alone takes 20.5 ms. These two switches keep transfers going where they used to stand still. `sim-test/b.sh q8ppahd TAG` builds them on top of the three above, `q8ppahdqp` with counters.

- `MOE_STREAM` (needs `MOE_LEAN`): a thread gets its whole share of an expert matrix in one transfer, with more of them queued.
- `AHEAD` (needs `MOE_STREAM`, `GDN_LAZY`, `HC_EARLY`; `sc3_ahead.inc`): every block queues the first weights of the next one: the mixes for GDN, GDN and the attention for the mix, the mix for the experts' router, the indexer for the query matrix. `sc3_ahead_next` hands them over; if not all eight threads have queued theirs, they are thrown away. After an error the rings are emptied (kind 43). The memory map is at the top of `sc3_ahead.inc`.
- During the experts the calculation is the slower side, so memory stands still in between. Whenever a thread's own transfers have run dry it queues one of eight more chunks of the next mix (`sc3_ahead_more`, `o->more`), always behind one of its own shares; what is left follows with the first weights. The mix is told how many each thread has already seen arrive (`there`). On the DSP (2026-12-25-a1-more-dev): 0.2 to 0.5 ms less a token, scores byte-equal.
- With `FA_ROWS`, `AHEAD` also brings the attention's cached rows by transfer (`sc3_fae_load`): through the cache eight threads together get about 14 GB/s. Only rows below `fa_mem` come that way: every 32nd token writes the last 32 rows back to memory. After any other request, or a token that does not follow the last one, the whole cache is written back first.
- Selected rows (past 2,051 tokens) lie scattered, and short transfers take as long as long ones. So each layer keeps its 512 selected groups of four rows side by side in ordinary memory (`sc3_fak_plan`, 2.4 MB a layer): most stay selected from token to token (about 400 of 512 near 8,000 tokens, 300 near 75,000). New groups come by transfer from the cache's memory, two in a descriptor, into a part of the slot of their own (transfers have no order), and further transfers behind the output matrix's strips copy them to their places (`SC3_FAK_DMA`, bits 1 and 2, both by default). Only the newest rows, not in memory yet, go through the CPU cache. By transfer instead of through the cache: 25.1 to 24.4 ms a token after 8,192 tokens, 26.6 to 25.4 after 86,845, no change after 1,920; about half of it in the blocks after the attention (their code is the same; the cause was not looked into), same bytes (2026-12-25-a1-newdma-dev, 2026-12-25-a1-newdocs-dev). The groups' order changes, so the last bits of the sums depend on which tokens came before. Without that memory the rows come from the list as before.
- The indexer finds a list of whole groups faster (`qsa_plain`) and loads its key blocks ahead.
- Above 4,096 pools (`SC3_QSA_SHARE`, about 16,000 tokens) all threads share the search for the 512 best pools, which one thread did alone. The limit moves less than an octave from token to token, so every thread counts its scores against 16 marks around the last limit (`qsa_job.mark`), then against 16 between the two marks the limit is between (`sc3_qsa_blk_look`), then lists its own pools and scores those near the limit exactly; `sc3_qsa_blk_list` joins the lists. If the limit is not between the marks, one thread searches as before. The choice is the same either way. With fewer pools the two hand-offs cost more than they save (+20 us a token with 2,048). `mark` is set only above the threshold, and what needs it stands in functions of its own (`ASIDE`, `sc3_qsa_search`): as part of the common functions it cost shorter texts 24 us a token. On the DSP (2026-12-25-a1-fixed-dev, against f845094d): after 86,845 tokens the indexer takes 1.22 instead of 1.47 ms and a token 0.2 to 0.3 ms less, 25.7 to 25.5 ms; after 8,192 no change within the variation between passes; same bytes in both recipes. Test: `sim-test/qsa8/share.sh` on real queries in a row, compiled with a threshold of 512 pools so that small cases take the same way; six planted faults.

On the DSP (2026-12-25-a1-wait-dev, IQ3_S, one token at a time, against 78e15517): 27.5 to 25.5 ms a token after 8,192 tokens, 26.3 to 24.1 after 1,920. By step after 8,192: indexer 1.42 to 0.84 ms, attention 4.38 to 3.59, mixes 3.69 to 3.35, GDN 7.92 to 7.78, experts 6.41 to 6.31. Prompt batches as fast as before. Accuracy on 8,538 tokens of six texts (2026-12-25-a1-decacc2-dev): -0.0029 +- 0.0018 nats against the build without these two switches and with rows in floating point, distance to llama.cpp -0.0005 +- 0.0005.

Tests: `AHEAD=1` with `sim-test/hc-early/run.sh` (faults 11 to 13), `LATE=1 LAZY=1 sim-test/gdn-early/run.sh` (fault b), `SPARSE=1 ROWS=1 sim-test/fa-early/run.sh` (faults a, c, d, e; with `KEEP=1` also g, h, i); `THEN=1 EIGHT=1 sim-test/qsab/step.sh`; `LEAN=1 STREAM=1 AHEAD=1 sim-test/moeo/run.sh` (its parts 2 and 3 queue pieces of the next block in between; `KINDS=extra sim-test/moeo/faults.sh` must fail).

Tests of the first three: `sim-test/fa-rows/run.sh` (`FAULT=scale`, `merge`, `order`, `share`, `list`, `weight`, `pad`, `finite` must fail), `sim-test/gdn-lazy/run.sh OUT` (plants its own faults), `LATE=1 LAZY=1 sim-test/gdn-early/run.sh`, `LEAN=1 sim-test/moeo/run.sh`; `sim-test/moeo/time.sh OUT` times the experts' parts. `QUASAR_PROFILE_FROM=N` lets `quasar_gen --profile` start at token N.

## Quasar indexer (`SC3_QWEN4_QSA_OPT`, on for Quasar builds)

`build_sc3_session.sh` turns it on when `SC3_QWEN4_QUASAR=1` and `SC3_QWEN4_QSA_HVX=1`. The two BF16 matrices come in by DMA instead of through the cache, and the 16-bit conversions use vectors. Up to 512 pools (2,051 tokens) every row is selected whatever the scores are, so a chained layer then projects and stores only the key. `SC3_QWEN4_QSA_OPT=0` builds the one before, for comparisons.

Measured on the DSP (`2026-12-23-a1-quasar-idx-dev`, IQ3_S, 284 tokens): 1.14 to 0.17 ms for ten layers, 29.93 to 28.56 ms per token. All scores and the saved keys, pools, positions and selection are byte-identical.

- In a chained layer up to 2,051 tokens the pool scores and the normalized queries are not written. Nothing reads them today. Test programs that compare whole saved states must blank the scores first (`no_scores` in `sc3_quasar_dev_main.c`).
- Generated text does not check the indexer, because attention does not use the selection yet. `sim-test/idx/run.sh` compares it bit for bit with the earlier code; `sc3_quasar_dev_main.c` built with `sim-test/idx/build-layers.sh` compares the saved state past 2,051 tokens.

## Quasar sparse attention (`SC3_QWEN4_QSA_ATTN`, on for Quasar builds)

Attention reads only the rows the indexer selects, as the model does. Up to 2,051 tokens that is every row. Without it, longer texts are not faithful to the model.

- The rows come from the layer's saved selection (`sc3_qwen4_qsa_attn.h`). Past 2,051 tokens a layer whose indexer did not run for that position is refused (-65) before anything is appended.
- The decode reads the selected rows through the cache, with one prefetch request per run of neighbouring rows.
- `sim-test/qsa-attn/run.sh` compares it bit for bit with the dense decode on a cache that holds only the selected rows. `FAULT=values`, `block`, `dense` and `rule` must fail.
- Passed on the DSP 2026-12-23: every head of one layer matched a CPU recomputation over the selected rows at tokens 2048 to 2055, and short-text scores and speed did not change. Not compared with the reference model past 2,051 tokens. The text program still stops at 1,024 tokens.

## Quasar MoE block (`SC3_QWEN4_MOE_OPT`, on for Quasar builds)

`build_sc3_session.sh` turns it on when `SC3_QWEN4_QUASAR=1`. The router, the shared expert, the eight experts, SwiGLU and the down matrices run as one phase (`sc3_qwen4_moe_opt.c`): each thread keeps its transfer queue filled across the steps, the softmax is split over the threads, and the best eight experts are found in one pass. `SC3_QWEN4_MOE_OPT=0` builds the five phases before it (`sc3_qwen4_moe_pool.c`). Scores are byte-identical either way.

On the DSP (`2026-12-23-a1-quasar-moe-dev`): 8.0 to 7.0 ms per token in the block, 29.9 to 29.2 and 30.2 to 29.0 ms per token on the 284-token text, 27.7 to 26.9 ms on a 992-token prompt.

It uses about 7.2 MB of VTCM, so nothing may keep data there across the block; with less VTCM or another expert count the five phases run instead. The threads meet at the end of each step and all return the same error; the thread that finds one still arrives, and every queue is drained. `sim-test/moeo/host.sh` tests this and the expert choice on the CPU, `sim-test/moeo/run.sh` compares real layers bit for bit with the five phases, and `sim-test/moeo/faults.sh` shows that it notices small changes. In profiles the whole block is one line.

## Script-scheduled IQ3 kernels (761 and 762)

These are both the fast and the `--compact` kernel for IQ3_XXS (761, 102 bytes per 256 weights) and IQ3_S (762, 118): on the DSP 344 and 376 us for a 12096x8192 matrix, against 433 and 429 us for the earlier fast kernels (748, 649) and 491 and 639 us for the earlier compact ones (750, 751). Evidence: `2026-12-23-a1-iq3sched-r3-dev`. There is no build switch. The earlier kernels stay in the engine; `sc3_quasar --with 18:748` (or `18:750`, `21:649`, `21:751`) packs weights for them. Packed weights are not interchangeable between kernels, but each pack names its kernels, so older packs still load.

`sc3_iq3_loops.inc` and `sc3_iq3_pack.h` are generated by `sim-test/iq3/gen.py`; do not edit them. `kbench/` times the engine's own kernels on the DSP one matrix at a time, in short windows with their own clock reading, so an engine-only kernel can get a time for the table; `kbench/fake/` runs the same program on a fake DSP.

## Script-scheduled IQ2 kernels (765 to 768)

Small kernels with little arithmetic: 765 (IQ2_XXS, 70 bytes per 256 weights), 768 (IQ2_XXS, 66, the file's size), 766 (IQ2_XS, 74) and 767 (IQ2_S, 82). Their results have the same bits as those of 747, 763 and 764. All are `new` in the pairs table: no NPU time yet, so the loader never picks them on v81. 769 (IQ2_S, 90 bytes) keeps the results of 767 with 17 instead of 40 table look-ups a tile; on v79 the experts that find room beside the smallest kernels take it (`QUASAR_FAST_S`); `QUASAR_S_90=0` gives them 745 as before. On the 8 Elite (2026-12-27) all 40 of these tensors fit instead of 28 or 29, for 0.34 instead of 0.70 GB: 38.2 -> 37.4 ms a token (four pairs, the same texts); after 9,371 tokens 40.7 -> 40.0 ms and reading 1,294 -> 1,340 tokens/s (two pairs, 32 tensors instead of 14). Prompt batches, four texts of 6,400 tokens: KL divergence 0.0108 from the scores with 745, which differ by 0.0113 from one start to the next; mean loss 1.0330 and 1.0346. `kbench/IQ2.md` says how to time them beside the others in one session. Models with experts read from the SSD (`--expert-ram`) give all experts the smallest kernel, except IQ2_S on v81, which keeps 769: a token of NemoChonk took 1.3 ms less calculating and 0.7 ms more waiting (2026-12-30). `QUASAR_FAST_S=0` turns that off.

- `sc3_iq2_loops.inc`, `sc3_iq2_loops2.inc` (two inputs), `sc3_iq2_bytes.inc` (signed bytes for prompt batches) and `sc3_iq2_pack.h` are generated by `sim-test/iq2/gen.py`; do not edit them. How it works, the steps and the layouts compared: `sim-test/iq2/README.txt`.
- The gain comes from the labels: stored signs are XORed with a mask that follows from the label, so seven logic steps on whole vectors give the table indices of all 8 weights of a group, where 747 masks and shifts each weight by itself.
- 766 and 768 store 7 of 8 signs, as the file does; the eighth is the parity of the others. The free bit holds the ninth label bit (766) or a bit of the scale (768).
- Before v79 the loader takes 747, 763 and 764 instead: the loops need two shifts a packet.
- `and`, `or`, `vror` or a store on a qf32 register loses bits that the register holds beyond the 32 (v79, v81). Turn it to sf first if the result has to match a kernel written with sf helpers.
- Tests: `sim-test/iq2/run.sh` (bit for bit, `DSP=v79`, `TWO=1`, `FAULTS=1`), `sim-test/iq2/host_main.c` (packer and read-back), and `sim-test/qk/{run,run2,run_tiles,run_bytes}.sh` with `CASES`.

## Quasar: packing on load and hops between sessions

`quasar_gen --model GGUF` without `--pack` packs each matrix from the GGUF straight into DSP memory (`sc3_quasar_load.c`), with the same packers as `sc3_quasar pack`. No extra files on disk. `--compact` picks the smaller kernels, `--load-threads N` limits the threads (default: every available core). `sim-test/load/ql_cmp.c` compares it byte for byte with files from `sc3_quasar pack`; run it after changing a packer.

`--sessions N` (2 to 8, default as few as fit) splits the layers over DSP sessions that take turns. Each passes the token straight to the next. A waiting process sleeps for most of the shortest of its last eight waits, then watches (`he_wait.h`, `cli/quasar/test/wait_test.c`); do not base the sleep on one wait, since the first can include another session still loading. Engram rows of the prompt are read ahead; rows of a generated token cannot be. `QUASAR_GEN_HOP=old` gives the earlier way for comparison.

On the DSP (IQ3_S, `2026-12-23-a1-quasar-iq3s-load-dev` and `2026-12-23-a1-quasar-hops-dev`): loading 8 to 10 s; scores equal in 2, 4 and 8 sessions and with the old and new hop; 992-token prompt 29.1 to 27.4 ms per token; each extra hop costs about 0.4 ms per token (about 0.55 from 4 to 8 sessions), of which about 0.05 ms is queuing and passing the token on.

`--ssd-awake SECONDS|always|off` (default 10) asks a helper to keep the SSD out of its sleep states during requests and that long after. Without the helper it does nothing. Install with `sudo bash cli/ssd-awake/install.sh`, remove with `... install.sh remove`. Install it while the SSD's normal power saving is on, because the helper restores what it found. Tested on fake system files only (`cli/ssd-awake/test.sh`), not on a real SSD.

## Key and value cache

`--cache-type-k TYPE` and `--cache-type-v TYPE` choose how the attention's cached keys and values are stored, each for itself. `q8_0` is the default of every model; `q5_0` and `q4_0` are smaller. The universal loader also has `f16`, which is not rounded and only there for reference: comparisons with a reference engine's scores, or with older results of this one, need `--cache-type-k f16 --cache-type-v f16`.

Qwen4 models: per token and attention layer the rows take 1,152 bytes with both in `q8_0`, 704 in `q5_0` and 576 in `q4_0`; the row search beside them stays at 362. The gain is memory, not speed. Rounding is ggml's (one scale for 32 numbers); the layout of a group of four rows and the functions that store and unpack it are in `candidate/engine/sc2/sc3_kv_rows.h` and `sc3_session_dsp/sc3_kv_rows.c`. A saved state holds the types it was written with and is refused with others. All attention paths read all types; the ordinary one, taken when the key or value matrix is not in the usual format, unpacks every row for every token and is slower with `q5_0` and `q4_0`. Tests: `sim-test/kvrows/run.sh`, and `KIND="K V"` (0, 1, 2 for 8, 5, 4 bits) with `sim-test/ppfa/run.sh` and `sim-test/fa-early/run.sh`.

Universal loader: keys and values lie as the matrix unit's tiles, 32 positions and 32 numbers of a head. In half precision a tile takes 2,048 bytes, in `q8_0` 1,088, in `q5_0` 704, in `q4_0` 576. Each position has a scale for every 32 numbers, so a row is rounded once, whether a batch or a single token stores it. Packed tiles are loaded into the ends of their places in VTCM and unpacked there; the arithmetic is the same for all formats. Layers that read the keys and values of another layer (Gemma 4 E2B) need its format, which the engine checks. Before keys are rounded, they and the queries go through a Walsh-Hadamard matrix (`spread()` in `sc3_pp_att.c`), as in llama.cpp: products of the two stay the same, and a few large numbers no longer take the codes from the other 31 under their scale. That happens once a token and head, not once a cached position. `--cache-rotation off` leaves it out (`plain_keys` in the layer's table); keys in `f16` are never rotated. Code: `sc3_session_dsp/sc3_kv_tiles.h`, `sc3_pp_att.c`; tests: `sim-test/steps/att.sh` (cases with `+` and a digit each for keys and values, `p` for keys not rotated), `sim-test/steps/area.sh`.

## Power level

`hexrun --power-mode LEVEL` (or the environment variable `HOST_ENGINE_POWER_MODE`; the option wins) sets how much clock and voltage the engine asks the DSP for, for every model alike. The levels are llama.cpp's `GGML_HEXAGON_POWER_MODE`: `burst` (default, everything at its highest and fixed), `high_performance`, `sustained_high_performance`, `balanced`, `low_balanced`, `high_power_saver`, `power_saver`, `low_power_saver`. Below `burst` the DSP may move its clock itself between the two corners of the level. One table for all: `sc3_power.h` (names) and `sc3_power_vote` (requests); the host passes the number in `sc3_header.power_mode`, 0 is `burst`.

`--load-power-mode LEVEL` (Qwen4 models) is the level until every part of the model is loaded: it goes into the header, and `SC3_OP_POWER` then moves each session to `--power-mode`. Without the option there is one level for both and no such request.

## Input rounding

Every K and IQ kernel the engine picks rounds its inputs to 8 bits with one scale per 32 numbers (`act_s32` in `sc3_quasar_kern.c`).
A fast and a `--compact` kernel of one format must round alike, so that both give identical results. A new kernel must be added to
`act_s32`, `sim-test/qk/qk_ref.c` and `ref/quasar_ref.c` together. Evidence: 2026-12-23-a1-kround2-dev.

## MoE layers of any size (`SC3_MOE_ANY=1`, off by default)

Needs `SC3_QWEN4_QUASAR` and `SC3_QWEN4_MOE_POOL`. A layer whose table entry has `layout_tag` 2 takes its sizes from its matrices; `layout_tag` 1 keeps the faster block written for Quasar's sizes. `quasar_gen` picks 2 when the GGUF's sizes are not Quasar's, or for every layer with `QUASAR_MOE_ANY=1` (testing).

- Limits: 1-512 experts, 1-32 used, widths in multiples of 256 up to 4096, all loader formats and F16 but no row-scaled ones. The shared expert and its gate vector are optional.
- Routing is a softmax over all experts, renormalized over the used ones. Models that route differently need more than this block, and every new model still needs its own layer sequence.
- A refused layer reports `arena_rc` 6400 + 16 * layer + reason; the reasons are listed at `sc3_moe_any_check`.
- Tests: `sim-test/moea/run.sh` (simulator, made-up layers), `sim-test/moeq/run.sh` with `ANY=1` (real Quasar layers, same bits as the fixed block), `moe_sizes` from `cli/build-moe-sizes.sh` (DSP, layers from `sim-test/moea/layers.sh`).

## Several tokens per pass (`SC3_TWO_TOK=1`, on by default for Quasar)

Needs `SC3_ALL_FORMATS`, `SC3_QWEN4_GDN_OPT2` and `SC3_QWEN4_MOE_OPT`. Groundwork for drafting (MTP) and faster prompt reading; every block of a layer, the output layer and the engram step can do it, and one request runs whole layers for two tokens. `quasar_gen` uses it only for tests so far: `QUASAR_PAIRS=1` (or 2, starting with the second token) reads the prompt in pairs, in a program built with `TWO_TOK=1 build-quasar.sh` from an engine build with the switch.

- Kernels: `sc3_two_tok.inc` and the scheduled loops in `sc3_iq3_loops2.inc` (made by `sim-test/iq3/gen2.py`, `sched2.py`, `emit2.py`) multiply one matrix with two inputs while reading it once: Q8_0, Q6_K, Q5_K, Q3_K, IQ3_XXS, IQ3_S, BF16. Other formats run once per token.
- GDN: `SC3_OP_QWEN4_GDN_TOKENLOOP` with `mode` = tokens per pass (2-4) and `R` = 1 to keep a copy of history and state after every token, so that a rejected draft goes on from an earlier copy. The layer table's `reserved` is the distance between state slots, `flags` bits 8-11 the number of spare slots.
- MoE: `SC3_OP_QWEN4_MOE_TOKENLOOP` with `mode` = 2 (`sc3_moe_two.{h,inc}`, `sc3_moe_tokens.inc`). Router, shared expert and every expert both tokens chose are loaded once; experts of one token run for it alone. Layers of other sizes (`SC3_MOE_ANY`), layers with a format too wide for the map (BF16, F16, F32) and a last odd token run one at a time.
- Hyper-connections: `SC3_OP_QWEN4_HC` with `mode` = 2 mixes two tokens of one site, the second in the buffers at `SC3_HC_TOK_OFF` (`sc3_qwen4_hc_two.inc`, `sc3_hc_mix_pair`; integer loops only). Down and up matrices are read once. No extra VTCM.
- Output layer: `SC3_OP_QWEN4_HEAD` with `mode` = 2 mixes two residuals and multiplies the score matrix once (`sc3_head_run_pair`); the second token's scores are at `SC3_HEAD_TOK_OFF`, its top token in `rsp.aux`. A format without a two-token kernel runs once per token. Prompt reading needs only the last token's scores and can use the one-token request.
- Attention and indexer: `SC3_OP_QWEN4_FA_DECODE` and `SC3_OP_QWEN4_QSA_DECODE` with `mode` = 2 take the tokens at `pos` and `pos` + 1 (`sc3_fa_tokens.{h,inc}`); index both first, then attend. The four attention matrices are read once; the indexer runs once per token, through the one-token functions. Both cache rows are stored before either token attends, and the first token stops at its own row. With `SC3_QWEN4_QSA_ATTN` the first token's row list is saved before the second one's replaces it; that has not been tested past 2,051 tokens.
- Engram step: `SC3_OP_QWEN4_PLE` with `mode` = 2 takes two consecutive tokens, the second with its table rows at `SC3_PLE_IN2_OFF` and its residual at `SC3_HC_TOK_OFF` (`sc3_ple_run_pair`, `sc3_ple2_share`). Both matrices are read once and the 4 streams of each token run on 8 threads. The history has 9 rows and the step reads those of 9, 6 and 3 tokens ago, so the second token never needs the row the first one writes. A pair overwrites the two oldest rows: whoever may reject the second token must save its row and the counter first.
- Whole layers: `SC3_OP_QWEN4_CHAIN` with `mode` = 2 (`sc3_chain_two.inc`) takes the tokens at `pos` and `pos` + 1, with the second residual at `SC3_HC_TOK_OFF` and its table rows at `SC3_PLE_IN2_OFF`; with `SC3_CHAIN_HEAD` its scores are at `SC3_HEAD_TOK_OFF` and its top token in `rsp.aux`. Every cache is updated in place, which suits reading a prompt; undoing a rejected draft needs state copies that this request does not make (`R` must be 0). It repeats the steps of `sc3_chain_run`, so change both together.
- The two-token kernels, GDN, MoE, hyper-connections and the engram step have their own main loops: a change to a one-token kernel's math or layout, or to those blocks, needs the same change here. The tests below compare both bit for bit, so run them after every such change.
- Results must equal one token at a time bit for bit.
- Tests: `sim-test/qk/run2.sh` (kernels), `sim-test/gdn-tokens/run.sh` (GDN with the engine's control code), `sim-test/moe2/run.sh` (whole MoE layers), `sim-test/hc-two/run.sh` (hyper-connection mix with the engine's control code), `sim-test/head-two/run.sh` (output layer likewise), `sim-test/fa-two/run.sh` (attention and indexer likewise), `sim-test/ple-two/run.sh` (engram step likewise), `sim-test/chain-two/run.sh` (the layer sequence with stand-in blocks that overwrite all their scratch memory, on the CPU, a few seconds), `cli/quasar/test/pairs-check.sh` (`quasar_gen` in pairs on the CPU stand-in, 8 real layers; build it with `TWO_TOK=1 mock-build.sh`), `sim-test/mock/run-tok.sh` (the DSP test programs `sc3_gdn_tok_main`, `sc3_moe_tok_main`, `sc3_hc_tok_main`, `sc3_head_tok_main`, `sc3_attn_tok_main`, `sc3_ple_tok_main` and `sc3_chain_tok_main` on the CPU stand-in), `kbench/kbench2.c` (kernel times on the DSP).
- Build a DSP test program only with `build_sc3_session.sh`: other settings than the library's make the engine refuse the session. `sim-test/mock/header-check.sh` checks the finished program without the DSP.
- Evidence: 2026-12-23-kern-2tok-dev, 2026-12-23-a1-gdn-2tok-r3-dev, 2026-12-23-a1-moe-2tok-dev, 2026-12-23-a1-hc-2tok-dev and -r2-dev, 2026-12-23-a1-head-2tok-dev, 2026-12-23-a1-attn-2tok-r2-dev, 2026-12-23-a1-ple-2tok-dev, also attention with keys and values read once, 2026-12-23-a1-chain-2tok-dev, 2026-12-23-a1-whole-2tok-dev: whole IQ3_S model, also with `SC3_QWEN4_GDN_EARLY`, `_GDN_LATE_Z` and `_FA_EARLY`; two tokens take 1.31x one.

## Loops the DSP does not always end correctly

Found on 2026-12-25 on a Snapdragon X2 Elite. A long, dense hardware loop (`loop0` ... `:endloop0`) can end wrongly although its code is right: the return behind it is not carried out and the next function runs, or execution goes on one 4 KB page too far. The result is a DSP crash or, rarely, slightly wrong values.

- `sc3_iq3_762` (IQ3_S strips, single tokens): 7 crashes in about 29,000 generated tokens when it spanned two pages and its last packet began on a 128-byte line. The same code elsewhere: none in 45,000. Repaired: none in 45,000 (five sessions, long and short context, 9,000 of them with the shared library), and the same text as before. It also crashed at 1,382 MHz, so it is not a matter of the clock.
- `add_squares` in `sc3_pp_hc.c` (prompt batches, repaired in 6f73b0e0): 7 of 11 passes failed with the last packet on a line, 1 of 9 with it elsewhere. Moving a loop makes the fault rarer, not impossible.
- Therefore `sim-test/iq3/place.py`, the last step after the loop generators: the loops of single and double tokens count in a register (0.5 to 1 % more cycles in the loop), and all assembly loops have a fixed place in a page. `place.py --check LIB.dis` checks a finished library.
- `build_sc3_session.sh` keeps such places out: every function begins on a 128-byte line (`SC3_ALIGN128`, on by default), so that an edit elsewhere cannot move a loop into one, and `sim-test/loops.py` reads
  the finished library. With a long loop in such a place no library comes out. `sim-test/loop-starts.py` shows where the function has to begin instead; `SC3_LOOP_SHIFT` moves its code by 32 bytes. The place is fixed
  when the library is built: it is loaded in whole pages, so nothing has to be watched while hexed runs. The rule covers the places seen so far; whether there are others is not known.
- The simulator cannot show this, and short runs hardly do. Before a merge that adds, changes or moves DSP code: generate at least 30,000 tokens in several sessions, for example `quasar_gen --load-state S ... --gen-tokens 9000 --ignore-eos`, with a long and a short context. Two passes must give the same text.
- When a DSP session dies, `quasar_gen` ends at once with an error (`lost()`). It must not call `exit()` then: the fastrpc library waits there for the dead session for ever.

## State files for tests (`--save-state`, `--load-state`)

Only `quasar_gen` has them, for stability and accuracy tests. hexed does not save conversations to the SSD.

`quasar_gen --save-state F` writes the state after the prompt, all but its last token, to F; `--load-state F` goes on from there in another process instead of reading that part again (`cli/quasar/he_state.h`). The scores that follow are byte-equal to those after reading.

- About 15 KB a token and 66 MB: caches, the indexer's keys, pools (with their 8-bit keys, which lie behind the room for all pools of the context), positions and last list, GDN inputs and states, engram history. One part a layer with a sum, so the file fits any context length and any number of DSP sessions.
- It fits only the same model, engram table and engine build, and a prompt that begins with the saved tokens; anything else, and a damaged file, is refused. It is written beside its place and renamed when complete, readable only by its owner, and holds the conversation in readable form.
- `SC3_OP_QWEN4_STATE_SYNC` empties the DSP's cache and, with `SC3_QWEN4_GDN_LAZY`, first folds the postponed updates into the GDN states and lets the layers' turns begin anew; the answer carries `SC3_SYNC_SETTLED`. An engine without that answer may only save right after a prompt batch. The sessions sync one after the other, as two may never have a request open at the same time; files are read and written by all at once.
- Tests: `QUASAR_STATE_SAVE_AT=N` saves at token N, `QUASAR_STATE_ANY_ENGINE=1` loads across engine builds (for engines that read prompts alike). `cli/quasar/test/state-check.sh` on the CPU stand-in leaves out one piece after the other; the stand-in picks no rows, so the indexer's pieces are checked on the DSP only.
- DSP runs 2026-12-25-a1-state-r2-dev and -state-r3-dev (IQ3_S, two sessions; dev PASS): saved after 8,192 and 86,844 tokens, after 5 single tokens and after 8,195 (three rows of an unfinished pool), every score that follows is byte-equal to a pass that read the text. Without the keys, positions, 8-bit keys or raw rows the scores change, so each of these pieces is really tested. 86,844 tokens: 1.38 GB, saved in 0.6 s, loaded in 0.6 s, instead of 43 s of reading; the speed afterwards is the same.

## Prompt batches (`SC3_PP_BATCH=1`, on by default for Quasar)

Needs `SC3_TWO_TOK` and the lean cache. The MoE block of Quasar's size, GDN layers, hyper-connection mixes, attention, the engram step, the indexer, and whole layers. Past position 2,048 the indexer and attention go two tokens at a time, or with `SC3_QWEN4_QSA_BLOCKS=1` (on by default) as a whole batch, up to 1,048,576 tokens: the indexer picks 512 groups of rows for every token, and attention loads the rows of up to 32 neighbours once. Passed on the DSP on 2026-12-24: 620 tokens/s over 16,000 tokens, about 32 one at a time. `SC3_OP_QWEN4_MOE_BATCH` and `SC3_OP_QWEN4_GDN_BATCH` with `token` = layer, `pos` = tokens (1 to 4,096) and `R` = the size the session's batch area was made for (`SC3_PP_BYTES`, after the end of the session's own area). `SC3_OP_QWEN4_CHAIN_BATCH` runs whole layers for an even number of tokens and needs `SC3_PP_CHAIN_BYTES` more. `quasar_gen` reads prompts in batches of up to 4,096 tokens if the engine was built with them (`build-quasar.sh` looks that up; `PP_BATCH=` leaves them out). The batch area takes about 84 KB per token and session, so a short prompt gets a smaller one, down to 512, and with too little memory the size is halved until it fits, with a line on stderr. `QUASAR_BATCH=n` takes exactly n (even, 4 to 16,384), 0 one token at a time. `--scores`, `--profile` and the test variables `QUASAR_PAIRS`, `QUASAR_PICKS` and `QUASAR_TIMES` look at single tokens and get batches only with `QUASAR_BATCH`.

- How it works (`sc3_pp_moe.{h,c}`, `sc3_pp_session.inc`): all tokens are routed at once and sorted by expert. For each expert the weights are unpacked to half-precision matrix tiles once per pass of up to 256 tokens and multiplied on HMX by thread 7, while seven HVX threads unpack, arrange inputs, do the step between the products and store. The order of all steps is one pollable list, so nothing waits for a whole phase. The larger shares of a chunk go round among the threads, and every thread sees from the transfer itself that a chunk has arrived, not only the thread that asked for it.
- Results are not bit for bit those of one token at a time: weights and inputs are not rounded to 8 bits. They are closer to the exact ones (0.06 % against 1.2 % on blocks 36 to 39). The same tokens give the same bytes in every batch size.
- HMX does not hand on infinities or NaN. Check inputs before it; its results cannot tell (`act_rows`).
- A request that uses the pool must wake it (`sc3_moe_pool_wake`), as the one-token requests do.
- `sc3_qk_tiles_f16` unpacks every layout of `SC3_ALL_FORMATS`. A changed or new layout needs its case there; test with `sim-test/qk/run_tiles.sh`.
- Tests: `sim-test/ppmoe/ctl.sh` (order of the steps with real threads, 1 to 4,096 tokens), `engine.sh` (the engine's own request and thread code), `shares.sh` (its vector parts one by one against plain C, a minute), `run.sh` (simulator, real weights; the HMX product is software there: half a minute for 2 to 4 tokens, very slow from 32 on), all with planted faults; `time.sh` (cycles of the parts, transfers left out); `sc3_pp_moe_main` on the DSP.
- DSP, IQ3_S blocks 36 to 39: 18.9 us per token and layer at 256 tokens, 9.4 at 1,024, 8.1 at 2,048, one at a time 143. Not run yet: 4,096 tokens, other layers. Only 76 to 128 experts were in use; more cost more unpacking.
- GDN layers (`sc3_pp_gdn_layer.{h,c}`): input matrix together with beta/alpha, convolution with norms, state, output matrix, each finished by all threads before the next. `sc3_pp_mat.{h,c}` multiplies any stored matrix with a batch; `sc3_pp_gdn.{h,c}` takes the state 32 tokens at a time as matrix products (same algebra, only the rounding differs). Its rows lie 24 KB apart in memory; asking for the next stage's with `l2fetch` gave GDN 380 -> 348 us per token over 30 layers, whole model 980 -> 1,021 tokens/s at a batch of 1,920, scores byte-equal (2026-12-24-a1-ppgdnpre-dev). Gates come from the table in `sc3_pp_gate.h`, the norms of 32 tokens (state) or of all heads of a token (convolution) are found at once, and any free thread takes the next head: 347 -> 321 us per token, 1,033 -> 1,061 tokens/s, mean KLD against one at a time 0.0033 as before (2026-12-24-a1-ppgdngate-dev). With `SC3_PP_PROF=1` `quasar_gen --log` writes `GDNPARTS` lines, read by `sim-test/ppgdn/parts.py`. The convolution, SiLU and norms are made from the results of the input matrix while they are in VTCM (a hook in `sc3_pp_mat.h`, for all stored formats but F16 and F32): 314 -> 282 us per token, 1,072 -> 1,109 tokens/s, scores byte-equal (2026-12-24-a1-ppgdninl-dev). An even split of the separate convolution step gained only 0.9% and was dropped (2026-12-24-a1-ppgdnconv-dev). In the state step the rows of k, q, v, z and of the output move by DMA between memory and five buffers per head in VTCM, asked for a chunk ahead; a head whose rows are not there yet is passed over. DMA goes past the cache, so one thread writes it back and empties it before the step (`sc3_ppl_flush`). 285 -> 229 us per token, 1,100 -> 1,172 tokens/s, scores byte-equal (2026-12-24-a1-ppgdndma-dev). The solve takes two tokens at a time, with all factors of a chunk computed first; beta and the decay (already as its exponential, now by the vector function) lie by head, 32 tokens side by side: 227 -> 210 us per token, 1,173 -> 1,200 tokens/s, not byte-equal to before, mean KLD against one at a time 0.0045 (2026-12-24-a1-ppgdnsolve-dev). Storing the results of the input matrix by DMA as well made that part slower (3,816 -> 4,276 us a thread and layer) and was dropped (2026-12-24-a1-ppgdnfast-dev, with the change as a patch). The convolution, SiLU and norms stay in qf32 between the steps, look up the table for two vectors at once and keep the last tokens in registers: 210 -> 201 us per token, 1,203 -> 1,218 tokens/s, storing the results 3,816 -> 2,978 us a thread and layer, not byte-equal to before, mean KLD against one at a time 0.0034 (2026-12-24-a1-ppgdnlean-dev). Solve and outputs of the state step do the same, with tokens t and t + 1 side by side as halves in one multiplication and one gate (`gate_two`) for two vectors: solve 1,466 -> 885, outputs 1,113 -> 788 us a thread and layer, GDN 204 -> 190 us per token, 1,209 -> 1,229 tokens/s, not byte-equal to before, mean KLD 0.0032 (2026-12-24-a1-ppgdnso-dev). `MUL`, `ADD` and `SUB` of `sc3_pp_hvx.h` make the compiler convert every value between qf32 and single precision; in inner loops use the qf32 intrinsics (`QMUL`, `QADD`, `QSUB`, `HMUL` there) and convert only for permutes and memory. The product of halves summed in pairs (`vdmpy` of hf) is not supported by the released compiler for v81, which replaces it by the longer way.
- DMA reads past the cache: what a thread writes to memory for a later DMA must be cleaned first (`sc3_ppl_tiles`). The simulator does not show it.
- The workers have 16 KB of stack. Large buffers go to VTCM; run `sim-test/stack.py DISASSEMBLY sc3_pp` on every new library. The simulator does not show it either. It follows the alignment of vector frames, and counts the mixes and attention below `sc3_tok_phase` only where they are started; a new starter of works 50 or 51 has to go into its table (`sim-test/stack_test.py` notices). Call what needs much stack after a large function has returned, as `sc3_pph_poll` does with `up_tiles`.
- GDN on the DSP, blocks 36 to 38: 13.4 us per token and layer at 256 tokens, 12.4 at 2,048, one at a time 266 to 337; median error 0.08 % against about 1 %. The goal was 4 to 5 us (7 to 8 after the simulator); the state step takes half of the time. To be improved later.
- After blocks 36 to 39 a batch in `sc3_pp_chain_main` is about 8.5 % from the exact result, one token at a time 9 %. That is mostly the test's own start: its first 4 tokens are read one at a time and rounded to 8 bits, and the GDN state carries that on. Rounding only those 4 in the exact calculation (`FIRST=4`) already moves the later tokens by 10 %, where the batch is 10.5 % off (tokens 4 to 69). These layers also magnify small changes: noise of 0.01 % in the inputs (`NOISE=1e-4`) moves the result by 2.7 %. So this test finds gross errors only; judge steps one by one, and the whole model by its scores.
- Attention (`sc3_pp_fa.{h,c}`, only inside whole layers, up to position 2,048; later the indexer selects rows and it goes in pairs): keys and values are read back from the 8-bit cache, so the cut into batches does not change the result. Scores and sums on HMX in units of 32 tokens of one head, softmax on HVX beside them. DSP, block 39: 8.7 us per token at 512 tokens, 170 in pairs. Tests: `sim-test/ppfa/{ctl,run}.sh`.
- Hyper-connection mixes (`sc3_pp_hc.{h,c}`, only inside whole layers): each matrix stays unpacked in VTCM for up to 2,048 tokens, and the block before is added to the residuals in the same pass. Up matrices in Q6_K are refused. With an input x the residuals come and go by DMA, 32 tokens a pass, each thread with one pair of tokens in work, one loading and one being stored; `sc3_pp_hc_run` therefore writes back and drops the whole data cache first. The gates come from a table (within 1e-4). Values stay in qf32 between the steps, and both tokens of a pair go through one multiplication as halves; the added block's weights are split into two halves each, so the residuals stay within 4e-8 of exact. DSP, whole model, 1,920 tokens: 1.3 us per token for a mix with that addition (1.7 before that; earlier 3.1 to 3.9 through the cache, 45 in pairs). With `SC3_PP_PROF`, `quasar_gen` prints a `MIXPARTS` line for `sim-test/pphc/parts.py`: arithmetic is 72% of a mix, waiting for residuals 5%. Tests: `sim-test/pphc/{ctl,run}.sh`; cycles of its parts: `sim-test/pphc/time.sh`.
- `sc3_pp_mat` has two options, set after its reset, which clears them: `dma` (inputs come by DMA, a few with every chunk of the pass before; they must be in memory and not in the cache) and `w2` (a second small matrix for the same inputs, multiplied at the end of every pass). GDN uses both: beta/alpha no longer loads all inputs again, 190 to 179 us per token in batches of 2,048, scores byte-equal (2026-12-24-a1-ppgdnonce-dev). Inputs by DMA save about half of what they seem to: weights then wait longer in the same queue.
- Long passes: `sc3_ppx_long`, called after the reset of `sc3_pp_mat`, joins the two activation buffers into one, so that a pass takes up to twice as many tokens (GDN: 1,024 in the input matrix, 512 in the output matrix) and the weights are loaded and unpacked half as often. The inputs of a pass then load only once the last chunk of the pass before is multiplied, while its results are stored; without the call (attention, indexer, engram) passes are as before. In every use the second weight chunk is now asked for together with the first. GDN 180.7 -> 175.7 us per token and 1,410 -> 1,427 tokens/s at batches of 2,048, 198.5 -> 196.0 at 512, 175.1 -> 172.7 at 4,096, scores byte-equal (2026-12-25-a1-ppgdnlong-dev). Less than the unpacking saved, because the threads then wait for the matrix unit, which works 88% of the time in the input matrix; it takes 5.7 to 6.9 cycles per product of two tiles depending on part and pass length, cause unknown. `ACT_B=0x40000` makes the passes of `sim-test/ppmat/run.sh` short, so that few tokens need several.
- Speed of the matrix unit (`hmx_mul` in `sc3_pp_hmx.h`, with a copy in `sc3_pp_moe.c`): 6.37 core cycles (at 2,112 MHz) per product of two half-precision tiles, 21.7 TFLOP/s, however few tiles a result has, and wherever activations, weights and results lie in VTCM (2026-12-25-a1-hxspeed-dev, -hxending-dev). `mxclracc.hf` belongs at the start of a call only: storing a result with `mxmem(..):after.hf = acc` clears the accumulator, and a clear before every result costs 36 cycles more (10.8 instead of 6.5 cycles a product at 8 tiles per result). Whole model on the same 8,320-token text: 1,505 -> 1,527 tokens/s in batches of 4,096, 1,370 -> 1,402 in batches of 2,048 (one pass), scores byte-equal (2026-12-25-a1-ppnoclear-r2-dev, -r3-dev); the vector threads are the limit in most steps. At 16,000 tokens 1,401 -> 1,440 and at 87,095 tokens 1,084 -> 1,140 tokens/s in batches of 4,096, there with a gain in attention (329.6 -> 298.2 us per token; 2026-12-25-a1-hmx-clear-dev). A call returns up to 2.4 us before the unit has finished; other threads that look at the result after the release store always find it complete, but timers around a call read too low when the unit rests afterwards. The unit's clock follows `HAP_power_set_HMX_v2` and is at its highest with the engine's request.
- Engram step and indexer (`sc3_pp_ie.{h,c,inc}`, only inside whole layers): short phases, each handed to all eight threads and finished before the next. The engram matrices go through `sc3_pp_mat`; gates of all tokens are known before a residual or the history changes. The indexer only makes its keys and pools, on HVX with the one-token sums: while every row is visible its scores cannot matter, and the state has the same bytes as after one token at a time. Tests: `sim-test/ppie/run.sh`, with planted faults.
- `quasar_gen` prints `USE` lines after a batch: per step the time, and how much of it HMX and the seven vector threads worked.
- Past position 2,048 (`SC3_QWEN4_QSA_BLOCKS=1`): with `SC3_QWEN4_QSA_Q8=1` (on by default) the indexer first ranks the pools with 8-bit keys (`sc3_qsa_q8.{h,c}`) and scores exactly only those that can still be picked; the picks are the same. Attention over lists loads its key and value rows by DMA (`gg_pop_timeout` waits for them) and keeps arranged pools in fast memory from block to block (up to 1,536; only new ones are loaded), so scores depend slightly on the batch size. Tests: `sim-test/qsab/step.sh`, `sim-test/ppie/pick.sh`, `sim-test/ppfa/run.sh` with `LISTS=8`, `sim-test/ppfa/ctl-lists.sh`, `sim-test/ppfa/plan.sh`. DSP, IQ3_S, 2026-12-24, 87,095 tokens in batches of 4,096 and 16,000 in batches of 1,920, tokens/s: 666 and 803; 770 and 954 with the leaner softmax and gate, GDN steps and mixes; 812 and 986 with new rows arranged as bytes and the leaner expert step.
- A DMA transfer of a row group costs about 0.5 us whatever its size, so `list_load` puts two runs of the same length into one `gg_push2d` with a stride (rising places, less than 16 MB apart): waiting for rows 55 -> 21 us per token at 87,095 tokens.
- Row choice of prompt batches (`sc3_pp_pick.inc`, with `SC3_QWEN4_QSA_Q8`): keys and queries of the batch and the scores of 32 tokens against all pooled keys are products on HMX; vector threads keep candidates and score those near the limit exactly. Half-precision scores are off by at most 0.016 on real inputs. Keys and queries can differ in the last bit from the one-token step, so near ties may be chosen differently. Tests: `sim-test/ppie/hpick.sh` (lists), `sim-test/ppie/hmat.sh` (keys and queries). A token with too many candidates sends the batch through the older way (`IDX_PW`, `IDX_PICK`).
- Tried on the DSP and dropped: loading the next block's rows during the softmax (0.3 % of attention with pairs, nothing without), `dmpoll` in the long loops for it. Tried on real row choices only: blocks of similar tokens, new pools placed by use (`sim-test/qsa-sel/place.py`).
- Traps: a qf32 sum over a loop started from zero is miscompiled with `-enable-xqf-gen` (add as IEEE floats); `Q6_Vuh_vcvt_Vhf` gives 32,768 for 31,744 to 32,767; a `dmpoll` check inside the softmax's tight loop costs 40 %. `sim-test/ppfa/time.sh` counts cycles with stalls, `expn.sh` tests the exponential alone.
- Timers of attention: the same `SC3_PP_PROF=1` build prints `ATTPARTS` lines; `sim-test/ppfa/parts.py LOG... [FROM]` adds them up by step, from position FROM on.
- Functions called by `sc3_pp_chain_run` are kept out of line: its frame lies under everything on the session's queue thread, whose stack we do not set. 13.2 KB below the request ran on the DSP; compare with `sim-test/stack.py`.
- Whole IQ3_S model, 2,048-token text, tokens/s: 955 in a batch of 1,920, 833 in batches of 1,024, 662 of 512; about 49 in pairs, 35 one at a time. Mean KLD against one at a time 0.0033, both with sparse attention on. us per token at 1,920: experts 365, GDN 381, mixes 135, attention 94, indexer and engram step 35 (344 in pairs). HMX works 39 % of the time, the vector threads 88 %: more speed needs less vector work, or more of it moved to HMX.
- With even shares and chunks seen on arrival (2026-12-24, same text, old and new in turns, timers on): expert step 17.5 -> 16.2 ms a layer at 1,920 tokens (338 us per token) and 9.3 -> 8.5 at 512; 977-980 -> 998-1,005 tokens/s and 673 -> 706; 1,015 without timers. Loading further ahead with more, smaller buffers was 2.6 % slower and is not in the code.
- Timers of the expert step: build with `SC3_PP_PROF=1` (host `PP_PROF=1`), then `sim-test/ppmoe/parts.py` on the engine log. At 1,920 tokens unpacking is 9.4 of the 14.3 ms.
- Expert step, besides unpacking (2026-12-24-a1-ppmoelean-dev): the eight best of 256 scores come from a sorting network, softmax and shared gate are calculated for four tokens at once, silu for two vectors at once, and results are added up in qf32 with the weights as halves: 340 to 319 us per token in batches of 2,048, 672 to 628 in 512. Mean error of the step in the simulator 7.1e-4 (6.7e-4 before).
- DMA costs time by descriptor, hardly by byte: about half a microsecond each on a thread's queue. The expert step adds up nine scattered rows a token; sorted within groups of eight tokens (`order_rows`), neighbours less than 16 MB apart share a descriptor with a stride (`load_group`), about 4 instead of 9 a token: waiting there 1,193 to 371 us a layer and thread, the step 319 to 296 us per token in batches of 2,048 (2026-12-24-a1-ppmoepairs-dev). Two inputs a descriptor brought nothing measurable.
- Hyper-connection mixes, data fetched in time (2026-12-24-a1-pphcfetch-dev, causes measured one by one in 2026-12-24-a1-pphcways-dev): 106 to 92.5 us per token in batches of 2,048, 131 to 118 in 512. After the cache flush every read that nobody asked for ahead is expensive: the two lines of scatter weights of a pair cost 1 us of 8.6. y comes by DMA into the lines of the pair's own activations that are written last, gamma is copied to VTCM, the factors of the normalization wait in lanes 4 to 7 of the scatter weights' rows.
- A source change that leaves the arithmetic alone can still change the last bit of a result: the compiler decides anew what it keeps in qf32. Do not expect byte-equal scores after touching a function with qf32 sums; `cond ? QF(a) : qf32 value` even gave NaN (choose first, then convert).
- `syncht` or `release(Rs):at` at the end of a step makes no measurable difference. Before a `gg_push2d` neither is needed, its `dmlink` helper releases; a `syncht` between storing vectors and queueing them costs up to half a microsecond.
- Waiting for DMA: code that looks at the done bits of its transfers must also run `gg_dmpoll()` in that loop (`gg_pop_timeout` does). The state step did not, and batches stopped with code 38 after 10 s: the first request of a session, and whenever the CPU had not just written the rows (2026-12-24-a1-ppgdnpack-dev). With one `dmpoll` per step of each vector thread none of 180 batches stopped, and speed and scores are unchanged (2026-12-24-a1-ppgdnpack-r2-dev). Probably transfers pause at pages outside the TLB; not proven. The tests `heads`, `run` (case nopoll) and `ppmoe/ctl.sh` (transfers paused) cover it. The same loop reads the timer only every 1,024th round: read in every round, eight waiting threads slow the transfers themselves, 114.5 instead of 127.4 GB/s. On the DSP (2026-12-25-a1-wait-dev, IQ3_S): a single token 28.8 to 27.5 ms after 8,192 tokens and 27.5 to 26.3 after 1,920; prompt batches 1.5 to 3 % faster; scores byte-equal.
- GDN tests: `sim-test/ppmat/{ctl,run}.sh`, `sim-test/ppgdn/{ctl,engine,heads,in,run}.sh`, all with planted faults (`in`: iTOKENS cases must give the bytes of the separate convolution; `heads`: which thread may take which head, with real threads); `sim-test/ppgdn/silu.sh` compares the SiLU of the convolution with exact values for every finite half; `sim-test/ppgdn/time.sh` counts the cycles of the state step's parts in the simulator, `time_in.sh` those of the input matrix's results (with output to files: through a pipe, FEX can look slower than qemu, as its server keeps the pipe open); `sc3_pp_gdn_main` and `sc3_pp_chain_main` on the DSP. After a change to a few files, `cmake --build BUILD_DIR/dsp` in an existing engine build recompiles only those (16 to 23 s instead of about 80, same bytes); use a clean build for DSP comparisons and commits.
- Evidence: 2026-12-23-a1-ppmoe-r3-dev; the first two attempts, `-dev` and `-r2-dev`, failed and are explained there, 2026-12-23-a1-ppgdn-r2-dev; `-ppgdn-dev` crashed on the stack; whole layers 2026-12-23-a1-ppchain-r2-dev, whole model 2026-12-23-a1-ppwhole-dev, 2026-12-23-a1-pphc-dev, 2026-12-23-a1-ppfa-dev, whole model 2026-12-23-a1-ppwhole-r2-dev, 2026-12-23-a1-ppie-dev, whole model 2026-12-23-a1-ppwhole-r3-dev, faster mixes: 2026-12-23-a1-pphc2-dev, whole model 2026-12-23-a1-ppwhole-r4-dev; leaner arithmetic in 2026-12-24-a1-pphclean-dev, expert inputs and results by DMA: 2026-12-23-a1-ppmoe2-dev, whole model 2026-12-23-a1-ppwhole-r5-dev, timers 2026-12-24-a1-ppparts-dev, even shares 2026-12-24-a1-ppeven-dev, loading further ahead 2026-12-24-a1-ppfar-dev.

### Parts of reading prompts faster (`QUASAR_PREFILL`; by default 1 + 2 + 4 + 8 + 32 + 64 + 256 + 512 + 2048 + 4096 + 8192 + 32768 + 65536 = `113519` on v81, `110703` = the first six + 4096 + 8192 + 32768 + 65536 on v79, `111` = the first six elsewhere)

An environment variable read by the host at the start: the sum of the parts to use, 0 for none. Without it the host takes 113519 on v81 (since 2026-12-29; 15215 before), 110703 on v79 (since 2026-12-29; 12399 before) and 111 on other chips. 256, 512 and 2048 have not been checked on v79, and none of these seven on the others. The last three ran on the NPU with the 4-bit cache only so far, at most two long passes of each setting. The v79 library, on an X2 with six threads, sessions below 4 GB, batches of 1,536 and a 4-bit cache (2026-12-27), read 16,507 tokens in 17.0 s with 0, 14.4 s with 107 and 14.3 s with 123. On an Odin 3 Portal (8 Elite, IQ2_XXS, one pass each, 107 last): 3,877 and 3,882 tokens at 855 and 921 tokens/s with 0, 1,050 and 1,047 with 107. 4 does nothing there: it needs exactly two sessions, extended memory and batches of at least 128. A library that refuses it (built without `SC3_PP_SMALL`) gets the end of a prompt in the usual way, then and from then on; only a refusal by the first session is caught. A library that refuses a batch of odd size (an older one, or one with little VTCM) is asked again with an even one, and only even ones from then on. A list such as `0,63` moves on by one entry with every prompt, so one start can compare settings in turns; `QUASAR_BATCH_TURNS=4096,4768` does the same with the largest batch (never above `--ubatch-size`, for which the memory is laid out). The engine gets each part as a flag of the request, nothing is fixed when the model is loaded.

| Value | Part | Results compared with 0 |
|---|---|---|
| 1 | the last layer makes only what later tokens need (keys, values, states), unless scores are asked for | same bytes |
| 2 | the host's waits for a batch end when the batch ends (futex), not at the next look | same bytes |
| 4 | the last 3 to 8 tokens of a prompt go as one request of the small-batch path; needs a library with `SC3_PP_SMALL` | rounded differently. 308 places of 14 conversations (v81, 2026-12-27, 879 against 875): short turns 262 -> 238 ms; mean KL divergence 0.068, and 0.072 for 875 itself when only the text is cut elsewhere (paired difference -0.004 +- 0.007); loss on the real next token -0.075 +- 0.036. Measured without a drafter |
| 8 | batches of odd size, where the attention does not work in pairs | rounded differently where the split changes |
| 16 | the matrix unit's thread takes ready softmax, gate and norm tasks while it would wait | same bytes |
| 32 | rows of a 5- or 4-bit cache are unpacked where they are used, not into a list first | 4 bits: same bytes; 5 bits: within the limits of the attention test |
| 64 | the helper that reads the table ahead asks the SSD for the rows of 32 tokens at a time | same bytes |
| 256 | together with 512, for prompts between 24,576 and 262,144 tokens (up to 122,880 until 2026-12-27; its notes grow with the text; read to token 261,811 on the NPU; its scores at nine places from 261,458 on are close to those of the older way: a KL divergence of 0.010 on average, 0.036 at most, the same first token everywhere; 623 instead of 879 uses the older way): every score becomes one of 15 levels around the token's 512th best, and the best 512 are counted out instead of collected and sorted | as 512; in the simulator 6 to 11 of the 512 groups differ, by at most 0.07 of a score. Until 2026-12-27 the highest level could hold more than 512 groups far into a text; the first of them were taken then, not the best (`sim-test/ppshare`). The limits have been wider since, and come from twice as many scores: attention behind this choice was 5 % slower than behind the older one beyond 122,880 tokens before, and is within 1 % now |
| 512 | rows are chosen by the matrix unit's scores alone; without it those near a token's 512th best are scored again exactly, from memory | 512 rows as before, but where scores near the limit are practically equal another may be taken |
| 2048 | with 256 and 512, for the same prompts: the scores behind the choice are products of whole numbers. The pooled keys come as the 8-bit blocks of the one-token step, which already lie as the matrix unit wants its weights; the queries are made ready once a batch. On the NPU (2026-12-28, 4-bit cache) with 4096 and 8192: 95,000 tokens 1.8 % less NPU time (two passes each), 260,000 tokens 1.9 % (one pass each); its own part is about 1.4 µs a token and session at 95,000 tokens | not the same rows where scores are nearly equal; how much 8-bit keys cost on real inputs was not counted (`KEY8=1 sim-test/ppshare/run.sh`). All three switches against 879: KLD 0.036 at 25 places behind 95,000 tokens, 0.020 behind 260,000; loss on the real text not measurably different |
| 4096 | the sums that no mix makes (at the end of each session, and before the engram step) load and store the residuals by DMA instead of through the cache. They took 1.5 µs a token each, three times a token. On the NPU (2026-12-28): 0.6 µs instead of 1.4 a sum, the first mix 0.9 µs less, 95,000 tokens 1.0 % less NPU time (one pass against two). On an Odin 3 Portal (8 Elite, IQ2_XXS, four sessions, 9,347 tokens, three passes each in turns): 1.16 µs instead of 1.76 a sum, the first mix 0.64 µs less, together 2.4 of 775 µs a token | none: the same arithmetic, so the same bytes: 28 of 28 places on the NPU |
| 8192 | the vector loops of the engram step stay in the DSP's own number format between loads and stores, and the totals of a token are taken together. On the NPU (2026-12-28): 1.8 to 2.0 µs a token less in the session that has the step; 0.4 % of the NPU time | the same formulas with other last digits; the limit of the test is 1e-4 of what the step adds (`FAST=1 sim-test/ppie/run.sh`, not run). With 4096 against 879: KLD 0.034 at 25 places, loss +0.03 with an error of 0.09. On an Odin 3 Portal (8 Elite, IQ2_XXS, 9,347 tokens, three passes each in turns): 3.75 µs a token less, 7,234 instead of 7,270 ms; at 300 places behind 9,048 tokens as far from 4096 alone as two equal starts are from each other (KLD 0.0122 and 0.0123, paired difference -0.0002 +- 0.0004), loss 1.989 and 1.993 |
| 32768 | with 32, where the values, or keys and values, have 4 bits: a code has 16 values and 32 numbers of a row share a factor, so attention looks the finished bytes up in tables instead of multiplying them one by one. Run on the NPU 2026-12-29 together with 65536, on by default on v81; 95,000 tokens, old and new in turns: attention 70.8 -> 67.1 us a token with a 4-bit cache, 71.1 -> 67.9 with keys in 8 and values in 4 bits. On an 8 Elite (v79, 4-bit cache, 32k context, 26,342 tokens, four starts each in turns, 2026-12-29) 32768 and 65536 together: 20.39 -> 20.21 s; 96 tokens as checks from one saved state: the same bytes. Values in 4 with keys in 5 bits: simulator only | same bytes (`sim-test/ppfa/table.sh`) |
| 65536 | attention's softmax takes two pairs of tokens at a time: the second pair's maximum is found while the first pair's weights are made. In the simulator 16.5 instead of 18.9 cycles a tile. Run on the NPU together with 32768, see there; on by default on v81 | same bytes (`sim-test/ppfa/run.sh` with `-DTWO=1`) |

512 on the NPU (2026-12-27, v81, IQ3_S, 4-bit cache, medians of 2 to 6 passes, 107 against 619 = 107 + 512):

| Prompt | Batches | 107 | 619 | Tokens/s |
|---|---|---|---|---|
| 87,118 tokens | 4,096 | 45.25 s | 44.40 s | 1,925 -> 1,962 |
| 87,118 tokens | 8,192 | 42.29 s | 41.37 s | 2,060 -> 2,106 |
| 16,507 tokens | 4,096 | 7.98 s | 7.86 s | 2,068 -> 2,101 |
| 16,507 tokens | 8,192 | 7.41 s | 7.32 s | 2,227 -> 2,255 |

Every pass of a setting gave the same scores. Scores at 72 places of 12 prompts of 4,000 to 16,000 tokens against 107: mean KL divergence at the ends of the prompts 0.066, and 0.059 for 107 itself when only the text is cut elsewhere (paired difference +0.007 +- 0.010); in the short turns after them 0.034 and 0.044 (-0.010 +- 0.007).

256 on the NPU (2026-12-27, v81, IQ3_S, 4-bit cache, batches of 4,096, medians in turns within one run; 875 = 107 + 512 + 256):

| Prompt | 619 | 875 | Tokens/s | Passes |
|---|---|---|---|---|
| 87,118 tokens | 42.72 s | 42.37 s | 2,039 -> 2,056 | 3 |
| 58,132 tokens | 27.93 s | 27.76 s | 2,081 -> 2,094 | 2 |

In another run, one pass each, against 107: 27,110 tokens 13.01 -> 12.68 s, 57,352 tokens 28.17 -> 27.57 s, and 2.0 to 2.6 % less time at the six lengths between. Scores there, against 107: mean KL divergence at the ends of the 8 prompts 0.035, and 0.055 for 107 itself when only the text is cut elsewhere (paired difference -0.020 +- 0.016); in 64 short turns behind them 0.068 and 0.090 (-0.022 +- 0.014). Test: `QUICK=1 LEVELS=1 sim-test/ppie/hpick.sh`; cycles (72,907 -> 37,967 for a pair of tokens near token 87,000).

Tried on the NPU and taken out again:

- attention's rows in slots at multiples of 16 KB: 43.775 s and 43.784 s for 87,118 tokens; only about 1 of attention's 71 us per token waits for them;
- the softmax's masks from one word a tile instead of a vector in VTCM: 26.5 -> 19.7 cycles a tile in the simulator, 18.9 -> 20.0 us per token on the NPU;
- new keys collected in VTCM instead of cached memory: no difference;
- windows of 608 instead of 320 tokens for ordering attention's tokens: 0.1 s of 44.4 s;
- the experts' results in 8 bits until their sum: the sum takes half the cycles, but converting while storing takes about as many, 44.22 s instead of 44.05 s.

The helper itself (`pre_main`) worked only for the first prompt after a start until 2026-12-27: its stop sign was never taken away, and from the second prompt on the main thread read every row while the NPU waited.
Replayed without the NPU, 6,000 tokens whose rows are not in memory, a pause of 1 s after each batch: 1,286 ms of waiting before, 230 ms repaired, 93 ms with 64. Test builds (`HS_FAULTS`) take 128 for the old way.
On the NPU (2026-12-27, v81, IQ3_S, 4-bit cache, 43 otherwise, medians; scores the same bytes): 87,118 tokens with the rows from the SSD 55.2 s before, 44.8 s repaired with 64 (waiting for rows 10.6 and 0.3 s); with the rows in memory 46.4 and 44.8 s;
16,507 tokens from the SSD 10.1 s before, 8.00 s repaired, 7.91 s with 64.

Tests in the simulator: `sim-test/ppfa` (`EXTRA="-DHELP=1"`, `"-DDIRECT=1"`, `"-DKVONLY=1"`; the order of the threads: `ctl*`), `sim-test/ppgdn`, `sim-test/pphc` and `sim-test/ppmoe` with odd numbers of tokens. The host's side: `serve_check.py` with `QUASAR_PREFILL=10`, and `cli/quasar/test/prefill-default.py` (the default, 0, 43 and a library that refuses odd batches give the same scores, and the table is read ahead for every prompt, see the lines `ROWS:` in the engine's log). 

Measured on the NPU (v81, IQ3_S, 4-bit cache, 2.8 GHz processor limit, 2026-12-27, two runs without a fault): 87,118 tokens in 46.5 to 51.6 s with 63 against 54.9 to 61.2 s with 0 (time on the NPU 44.1 to 44.4 against 50.3 s; the rest varies with reading the table from the SSD); 16,507 tokens 8.16 against 8.80 s; a turn of 62 tokens 250 against 313 ms. Alone at 16,507 tokens: 1 saves 2.9 %, 32 1.8 %, 16 nothing measurable, and what 63 saves there on the NPU is what 1 and 32 save. 2 ends a stall of 1.2 to 1.4 s, met at 87,118 tokens in every pass without it: the wait for a short last batch slept as long as the batches before it had taken.

Scores: 1, 2, 16 and 32 the same bytes. For 4, 8 and 63 the control is setting 0 with the same text only cut differently: mean KLD to setting 0 over 83 places 0.079 (control), 0.079 (8), 0.094 (63), over 73 turns 0.082 (control), 0.089 (4), all within the error of 0.02; the median of 4 and 63 is higher (geometric mean of the ratio 1.4, p about 0.03, the places of a conversation are not independent). Loss on the real continuation, difference from 0: control +0.00, 8 +0.01, 4 +0.11, 63 +0.06, each with a standard error of about 0.1: no harm shown, a small one not excluded for 4.

1 + 2 + 8 + 32 as a set (`43`), one run, no fault: 87,118 tokens four times each, always the same bytes, in 46.7 to 47.9 s with the 4-bit cache and 46.8 to 48.5 s with the 8-bit one; with 0 in the same run 55.1 s (8 bits; the 4-bit pass was disturbed, 54.9 s in the run before). 16,507 tokens: 8.89 to 8.22 s (4 bits), 8.54 to 8.17 s (8 bits).

## Context length (`quasar_gen --context N`)

The context is chosen at start-up, 16,384 tokens by default (the longest tested in full on the DSP) and up to the model's own limit (1,048,576). Each token takes about 15 KB over the whole model: 1,481 bytes per attention layer and 256 bytes per DSP session for the position table. More than 2,048 tokens need an engine built with `SC3_QWEN4_QSA_ATTN=1`; other builds refuse, because the model attends to at most 2,051 rows.

- The saved state sits in ordinary memory, in as many areas of up to 1.9 GB as it needs. A layer is never split; `st_at(layer)` finds its area. Extended areas (experts) follow the state areas.
- **Splitting costs time.** A model or setting that needs two or more DSP sessions pays for every session beyond the first: the layers at a border cannot load ahead for each other, and every token or batch is handed on between processes. Measured with 2, 3 and 4 sessions (`2026-12-25-a1-sessions-dev`, IQ3_S, 8,192 tokens): 25.13, 25.73 and 26.18 ms a generated token, so about 0.5 ms for each session more; prompt batches of 8,192 tokens 3,512, 3,618 and 3,743 ms, about 12 us a token and session (2 to 3 %). Measured only on the NPU of a Snapdragon X2 Elite; the X2 Elite Extreme or the X1 series may differ (this engine is built for Hexagon v81 and does not run on the X1 series). `quasar_gen --plan --model M --table T --context N` prints sessions, memory and the estimated cost for the batch sizes, without the DSP; every start prints the estimate for its own setting.
- `quasar_gen` counts the context in its memory check and uses more DSP sessions when one would need too much ordinary memory (`NEAR_MAX`; measured on 2026-12-24: a session with 2.98 GB of ordinary memory starts, 3.33 GB is refused with stage 44, arena_rc 1004). Ten sessions hold one attention layer each.
- The prompt's rows are read ahead through a ring of two batches (at least 4,096 tokens, about 12 KB each), so memory does not grow with the prompt. A ring of half a batch cost 1 s on 16,000 tokens at 8,192.
- Whole-number products (`SC3_PP_INT=1`, on by default for Quasar; `sc3_pp_int.h`, `sc3_pp_moe_int.inc`, `sc3_pp_fa_int.inc`, `sc3_fmt_bytes.inc`): inputs with 16 bits and one factor a token, weights with 8 bits and one scale an output, results with 16 bits, about twice as fast on HMX as half precision. Used by the experts, the mixes (weights in two digits), GDN's two matrices, attention's queries and output, and attention over lists, which multiplies the 8-bit cache rows as they are. No product can overflow; a matrix or layer that does not meet the bounds takes the old way by itself. Never look at a single text to judge it: half-precision and whole-number builds differ by a mean KLD of about 0.018, as much as two half-precision runs after a tiny nudge.
- Since d40ac91c prompt batches without `SC3_PP_INT` are not byte-equal to ae8c0ca9 any more: the mix's `pair_step` rounds one product to IEEE single precision in between (`LINE_SF`), because qf32 values kept in an array came back wrong from the stack in one build. With those two lines put back, the bytes are the same at 2,048 and 4,096.
- Which part of it moves the output: profiled builds (`SC3_PP_PROF`) take `QUASAR_INT_OFF=mask` (1 experts, 2 mixes, 4 GDN input matrix, 8 output matrices, 16 attention's queries). Measured on four texts: only the GDN input matrix is above the noise (0.027 against 0.015 to 0.020). The cause was the small second matrix for beta and alpha (3.4 % off as bytes, the input matrix 1.85 %), which steers how the state decays. It now has two digits, and the KLD on eight texts is 0.0006 +- 0.0006 above half precision. `SC3_PP_INT_GDN=0` goes back to half precision, 28 us per token slower. `sim-test/ppmat/wscan.sh` calculates the rounding error of a matrix in all blocks.
- Loops that wait for themselves: a vector instruction's result is there only some cycles later, and the hardware multiplies once a packet. A loop over single items in which every step needs the last one's result leaves its thread idle most of the time, and the compiler does not interleave items by itself. Four tiles, lines or rounds side by side (`_Pragma("unroll")` over small arrays, step by step) took the softmax from 60 to 37 cycles a tile and the mix's input step from 14,600 to 7,600 cycles a pair, same bytes. `MUL`, `ADD` and `SUB` of `sc3_pp_hvx.h` also convert to IEEE and back every time: `QMUL`, `QADD` in inner loops (GDN's state update: 49 to 21 packets).
- Attention over lists plans its blocks with sets of bits (`sc3_pp_fa_plan.inc`: scatter and gather in VTCM) up to 65,280 pools, else entry by entry; the plans are the same (`sim-test/ppfa/sets.sh`).
- Batches of up to 16,384 tokens (`--ubatch-size 16384`; `SC3_PP_MAX_M`): the experts' order takes 15 bits for a thread's token and rank and 17 for the place of a result, which is just enough (`sim-test/ppmoe/order.sh`). Hardly worth it: with a context of 98,304 tokens
  they take three sessions instead of two, and 87,118 tokens take 39.97 s against 40.74 s at 8,192 (2 %). Their accuracy was not compared with llama.cpp.
- Batches of up to 8,192 tokens: 211 KB of memory a token for both sessions. Everything that is sized for a batch must grow with it: the area of the tokens' factors did not at first and overwrote the shared expert's gate beyond 4,096 tokens (status -1016 aux 55).
- Tests on the CPU stand-in: `TEST_DEFS="ST_MAX=7000000ull"` or `"PRE_WIN=4u"` with `cli/quasar/build-quasar.sh`; the scores must equal the ordinary build's byte for byte.

## Short ways while developing (`sim-test/steps`)

- **Library:** `quick.sh OUT` builds `OUT/quick.so` from the files as they lie in the source folder and keeps its folder, so only what differs is compiled again: about 30 s after a small change (the linker always takes the whole library), against 70 to 80 s for everything. `CLEAN=1` builds everything anew. The bytes are those of a clean build at the same place.
- **Engine test:** `CHANGED=COMMIT driver.sh OUT` plants all faults, but builds only those near the change since that commit (`near.py`), and ends with `STEPS DRIVER PART PASS`.
- **Before a merge** the whole `driver.sh` (about 8 minutes on four cores) and a clean build, before an NPU run a clean build: a change can weaken the test at a place that `near.py` does not see.
- Do not edit `driver.sh` while it runs: bash reads the file as it goes.

## Simulator and compiler on this ARM laptop

Qualcomm's tools are x86-64 programs. Run them through FEX (`/usr/bin/FEX TOOL ...`), not through qemu, which the kernel picks by itself when a tool is called directly: the simulator is about 8 times as fast, with the same results. `X86=` (empty) in the test scripts goes back to qemu.

- `candidate/engine/sc2/fex-tool.sh TOOL ARGS...` keeps every step of a compiler call under FEX. The engine build uses it. By hand it is needed only with `-flto` and for links.
- The first FEX call may start FEXServer, which keeps an output pipe open: `FEX tool | grep` and `$(FEX tool)` can hang after the tool has ended. Send the output to a file.
- The simulator does not model waits for memory or slow single loads and stores in VTCM. Compare speeds on the DSP.

## NPU connections without memory protection

`npu_links.h` looks at the connections (`compute-cb`) the kernel hands out to NPU sessions, always the first free one. One without an IOMMU group stops the whole device as soon as a session gets it. So the engine counts the protected ones before it, takes off those that other programs hold (`nl_taken`; programs of other users are known by name only), and never uses more parts than are left; parts may then be larger (3.04 GB beside the work area instead of 2.85; 3.15 GB in all runs with the right tokens on v79). If that is not enough it does not start and says what helps. `hexed-engine --npu` shows the count. Known: `sm8750.dtsi` of Linux 7.2, connections 12 and 14, found on an AYN Odin 3 Portal: 1 to 4 belong to the FSR 4 upscaler (`vela-npu`), the model gets 5 to 8, the next would be 12. The driver lets nobody take a connection away (`suppress_bind_attrs`). Tests: `cli/test/npu_links_test.c`; `QUASAR_TEST_LINKS=N` (so many are left), `QUASAR_NEAR_MAX` (bytes a part), `QUASAR_UNSAFE_LINKS=1` (no check).

## Drafting with DFlash2 (off by default)

A small second model proposes a few tokens, the target checks them in one request, and only what passes is kept. Needs a library built with `SC3_PP_SMALL=1 SC3_DFLASH2=1` (on by default for v81 and v79); without them nothing of this is compiled, and without `QUASAR_DFLASH` it does nothing.

- **Parts.** `SC3_PP_SMALL`: batches of 2 to 8 tokens with kernels of their own (`sc3_pp_small.h` names the parts), drafts that can be taken back (`SC3_PP_DRAFT` in the mode of `SC3_OP_QWEN4_CHAIN_BATCH`), and the output layer for every token of a draft (`SC3_PP_SCORES`). `SC3_DFLASH2`: the drafter itself (`sc3_dflash2.*`, `SC3_OP_QWEN4_DRAFT` = 21), in the session with the output layer.
- **Taking back.** There is no request for it: the position of the next request tells how many tokens of the last draft stay.
- **Which tokens stay.** `cli/quasar/he_draft.h`: a token x drawn from the drafter's probabilities q stays with min(1, p(x) / q(x)); otherwise one is drawn from what p has more than q. The text keeps the target's probabilities. Whether to go on drafting is decided before a token is drawn, never from the token itself: anything else would change them.
- **Weights.** `df2_short` and `df2_pack` make the drafter's file from its `.safetensors`.
- **Use:** `--model-draft FILE.df2` (hexed: also in its config file) with the selector's two tables beside it as `FILE.books`, and `--draft-max N` (5; 0: off). In `quasar_gen` also `QUASAR_DFLASH=FILE.df2 QUASAR_DFLASH_BOOKS=FILE.safetensors`; `QUASAR_DFLASH_MOST` (5; 0 = single tokens chosen the same way), `_FIRST` (0.4), `_LIMIT` (0.25) and `_TEMP` (0.8, the drafter's temperature against the model's): how likely the first and the further tokens have to be, `_TOPK` (20), `_LOG`. `QUASAR_DRAFT_RULE` (0) decides how long a draft gets: 0 those two limits; 1 a guess has to bring more tokens than its time brings otherwise, by the measured times of checks of 1 to 8 tokens (X2 Elite), the speed of the answer so far and how many guesses stayed in it lately. `0,1` takes them in turns, an answer each. At temperature 0 drafts of the drafter keep the limits.
- **In hexed:** `Sampler::judge` keeps or replaces a drafted token, so every setting of a request counts. The drafter's own context belongs to the conversation in the engine: going back or changing over makes it anew from what this session has read (about 60 ms at most). `STATE_SYNC` with `SC3_SYNC_AT` tells how many tokens a state holds before it is saved. Tokens go out one by one, spread over a step (`hx_pace`). Without two DSP sessions, batches of 128 or enough memory it writes without drafting.
- **Not yet:** one session or more than two, other targets than Quasar, NPUs before v81 (the waiting loops of the small batches have no `SC3_YIELD`), making the `.df2` and `.books` files from a download.
- **Tests.** `sim-test/df2` (drafter; `judge.py`: the rule for keeping tokens), `sim-test/ppgdn/undo.sh`, `sim-test/ppfew`, `sim-test/moefew`.
- **Early wake-ups.** At most one until a request follows (`g_woken`): a second one reaches the DSP session as a request of 4 bytes and is refused with -1001.

## Less memory (`SC3_S_LEAN` and the shared work area: on by default; `QUASAR_ROWS_PACKED`: off)

Where the memory goes and what else could be saved. On an X2 all three together wrote 30,000 tokens with drafts, every answer twice the same (2026-12-26, prompt batches of 4,096). They change no byte of the results, only where data lies.

- **`SC3_S_LEAN=1`** (a build switch, for library and program; `build-quasar.sh` sees it in the library's build): the work area of a Quasar session leaves out the cache of Qwen3-1.7B, 64,118,784 bytes. The first 6 MiB of its keys stay,
  as Quasar's workspaces from `kv_k_off` on lie there. The header says it with bit 14 (`SC3_MA_FLAG_S_LEAN`), and `sc3_probe_s_fill_regs` then expects the smaller layout; an engine without the switch refuses such a session, and an engine
  with it still takes the old layout. `QUASAR_S_LEAN=0` in the environment gives the old layout, to compare. A new workspace from `kv_k_off` on belongs into `sim-test/slean/main.c`. Below v81 the limit for a session's other
  memory (`NEAR_MAX`) rises by the same 64 MB, so what a session maps in all stays as it was; four connections then leave room for prompt batches of 512 tokens with IQ2_XXS `--compact`, where there was none.
- **The shared work area** (on by default; `HOST_ENGINE_SHARED_MEMORY=off`, or `shared-memory` of `hexed`, turns it off; `QUASAR_SHARE=0` or `1` in tests wins): one work area for all sessions on v81 too, as below v81. Saves a batch, its residual and a work area: 563 MB with batches of 4,096. With a drafter it needs a library
  and a program built with **`SC3_DF2_OWN=1`**: what the drafter keeps between requests (`SC3_DF2_AREA`) then lies in the session's last weight area, which is ordinary memory, and the header says so with bit 15
  (`SC3_MA_FLAG_DF2_OWN`). Without the switch a drafter turns the sharing off. Tests: `sim-test/df2/own.sh OUT`, `DF2=1 OWN=1 sim-test/chain-two/run.sh`.
- **`QUASAR_BATCH_LEAN`** (environment, a sum; by default 7 = all on v81 with `SC3_S_LEAN`, 0 otherwise): a smaller area for prompt batches, the same bytes. 1 (`SC3_MA_FLAG_PP_LEAN`): what is never needed at the same time shares its place: a step's
  outputs replace its inputs (batches of up to 8 tokens keep a place of their own), normalized queries the queries, a GDN layer's outputs the gates, the shared expert's results the inputs. 2 (`SC3_MA_FLAG_PP_BF16`): engram rows of a BF16 table
  stay BF16 in the area and while they wait. 4: one batch is read ahead instead of two (at least 4,096 tokens). Together 12,288 bytes a token less in the area (86,352 before) and a quarter of the ring. The flags are in the header, so library and
  program must both know them. Measured on the NPU (2026-12-27, X2 Elite, IQ3_S, two sessions): scores equal in 48 of 48 requests (4-bit cache at 4,096 and 8,192, 8-bit cache at 8,192), no slower; ordinary memory 1.730 to 1.680 GB at 4,096,
  2.083 to 1.983 GB at 8,192, without the ring. Tests: `LEAN=1` with `sim-test/ppfa/run.sh`, `ppgdn/run.sh`, `ppmoe/run.sh`: the outputs must be the same files as without. Not tried on v79.
- **`QUASAR_ROWS_PACKED=1`** (environment): engram rows that are read ahead wait as they are in the table and become floats when they are used.
- Tests: `sim-test/slean/run.sh OUT` (regions, three planted faults); `cli/quasar/test/split-check.sh`; `cli/quasar/test/lean-check.sh` (scores byte for byte, on a small model from `noise_model.sh`) and `lean-mutants.sh` (planted faults that
  it has to notice); `serve_check.py` with `QUASAR_SHARE=1 QUASAR_ROWS_PACKED=1`, and `MODEL`, `PACKS`, `CACHE` for the small model.
- The v81 library without `SC3_S_LEAN` and `SC3_DF2_OWN` is the code from before them: against the build of 19:00 on 2026-12-26 only the source folder's name differs, and 55 addresses of log texts behind it. With both, the
  placement and loop checks of a small-drafter check pass. The v79 library has not been built with them.
- State of 2026-12-26, one build with everything on, CPU stand-in with three layers of random weights: prompt batches and single tokens byte-equal for each and for all three together; conversations (`serve_check.py`, parts
  main and faults) with sharing, lean area and packed rows; all planted faults noticed. **Not tested:** the part
  `ends` of `serve_check.py`; engram rows packed as the default.
- To measure on the NPU: all three are fixed when a model is loaded, so none can be compared within one load. Two loads do for everything: one with `QUASAR_S_LEAN=0` and nothing else, one with `QUASAR_SHARE=1
  QUASAR_ROWS_PACKED=1`, from the same library built with `SC3_S_LEAN=1 SC3_DF2_OWN=1`. The scores must be the same bytes. Only if they are not, a load for each. Then the time of a token, of a batch (`QUASAR_SHARE` saves two copies of
  134 MB a batch between the sessions) and of its rows (`BATCH ... ms for the rows`, where the packed rows could cost something), and `MemAvailable` while the model is loaded.

## A start that can be followed and slowed down (`cli/quasar/he_start.h`; everything off by default)

A precaution. On 2026-12-26 the X2 laptop stopped three times, twice 3 to 4 s after the start of a model. In those seconds the SSD reads 2 GB/s, all threads pack, 8 GB of memory are taken within a second, the program on the NPU is
created and its memory is mapped. **Which of these it was, if any, is not proven.** So every brake has a switch of its own; using several at once may hide the cause without naming it. Start with the trace alone.

| option (variable) | what it does | cost with IQ3_S in two sessions, calculated |
|---|---|---|
| `--start-trace F` (`QUASAR_START_TRACE`) | a line before every step, on the disk (`fdatasync`) before the step begins; both processes into one file. Refused in memory (tmpfs) | about 135 lines, 1 to 2 ms each: 0.2 s |
| `--start-pause S` (`QUASAR_START_PAUSE`) | S seconds in each session between the end of reading and packing and the first remote open or mapping | 2 S |
| `--start-rest S` (`QUASAR_START_REST`) | S seconds after a session has started, before the next one reads | S |
| `--load-rate MB` (`QUASAR_LOAD_RATE`) | at most so many MB of the file a second, in pieces of 1.5 MB or less, without read-ahead beside them | 15.8 GB / rate: 32 s at 500, 16 s at 1,000, about 8 s without a limit at 2 GB/s |
| `--touch-rate MB` (`QUASAR_TOUCH_RATE`) | new memory area by area, zeros in steps of 32 MB | 17.8 GB / rate: 9 s at 2,000, 18 s at 1,000 |
| `--load-threads N` (as before) | fewer threads that pack | 15.8 GB / (N x 0.13 to 0.17 GB/s): 23 to 30 s with 4 |

- With the pause and the rest, reading and packing never overlap with creating the program or mapping memory, in either session. One exception: `quasar_gen` (not `hexed-engine`) reads the prompt's rows from the engram table from the start on.
- `--touch-rate` cannot split an area: the system clears up to 537 MB at once when it is allocated, and the wait comes after that. Smaller areas would need more than the 32 there are.
- The trace's last line names the step that was about to begin. The steps: ask the driver, allocate area k, read the drafter, read and pack layer k, pause, create the program (remote open), map area k, create the queue, start the
  session (VTCM, clocks and threads), more areas, rest, started, first request.
- `hexed` passes its environment on to the engine, so the variables work there, too. The clocks of the NPU while loading: `--load-power-mode`.
- Tests: `sim-test/load/rate.sh OUT MODEL` (four planted faults), `lean-check.sh` with `VARIANTS=start`, whose trace `start_trace.py` checks, and the faults `start-*` of `lean-mutants.sh`. Not run with an NPU.

## Areas of weights and the work area on 2 MB (`QUASAR_ALIGN`, `QUASAR_ALIGN_WORK`, on)

The NPU's address translation takes 2 MB at once only where physical and device address both lie on 2 MB, else 4 KB at a time. The heap hands out pieces of 1 MB at most, so a single odd piece shifts everything asked for after it. Proven with another model (Muse-Glimmer-30B, 2026-12-28, within one load): shifted areas were read at 93 to 95 GB/s, the others at 114 to 121, and writing fell from 9.8 to 7.4 tokens/s. Small models lost nothing.

`sc3_heap_2mb.h`, used by `sc3_quasar_dev_main.c`:

- The areas every token reads (weights, experts, drafter, two stages) are asked for first, each on a new block of 2 MB; loose pieces of 1 MB are held meanwhile. Then those go back, and states and work area use them up, so the plan's memory does not grow.
- One process at a time (`flock` on `/dev/dma_heap/system`), since the kernel's counts in `/proc/buddyinfo` are the whole system's.
- When no block of 2 MB is left, or memory is short, the area is taken as it comes. Only speed depends on it, never a result.

| Setting | Effect |
|---|---|
| `QUASAR_ALIGN=1` | the default from v81 on: all weights, what every token reads before the experts |
| `QUASAR_ALIGN=2` | a test: every such area is shifted by 1 MB on purpose |
| `QUASAR_ALIGN=3` | the default before v81: only what every token reads (matrices, drafter, small matrix of the output layer); the experts take what is left |
| `QUASAR_ALIGN=4` | a test: as 3, shifted by 1 MB on purpose |
| `0` | as before: by number, all processes at once |
| `QUASAR_ALIGN_WORK=1`, `2`, `0` | the same for the work area both processes share: on 2 MB (the default), shifted for a test, or as it comes. Other models read prompts 0.7 to 2.3 % faster with it (one load each) |

Where large blocks are short, 1 used to give them all to the session that loads first; now it holds some for what every token reads in the next one. With 3 every session gets its share: the sessions load one after the other, so each holds large blocks for those still to come (`later_mats`) until it has loaded; while it still reads the model's file, the file cache would take them.

Measured on v79 (AYN Odin 3, 4 GB of 12.8 GB free in large blocks, 27 hours after its start; 2026-12-28, 592 single tokens, 32k context, three pairs of starts, same text): 38.38 to 38.47 ms a token on the NPU with 3, 38.97 to 39.63 with 0. After 9,348 tokens 39.1 against 40.3 (one pair); checks of drafted tokens 0.5 to 1.4 ms faster at each size. With 1 in one start each: 33.27 against 33.38 ms while reading a prompt one token at a time, since the session that came third lost what the first one gained.

The work area on v79 (the same Odin, IQ2_XXS, 9,348 tokens read, 200 written, three pairs of starts): reading 7.19 to 7.21 s with it on 2 MB, 7.28 to 7.33 s as it comes (1.5 % faster); writing the same (38.9 to 39.1 against 38.9 to 39.2 ms a token on the NPU).

QUASAR IQ3_S on the X2 (2026-12-28, one load each, the same bytes in all four; 27 of 32 areas in place):

| | As it comes | All aligned | Weights aligned, work area shifted | All shifted |
|---|---|---|---|---|
| Reading 24,576 tokens in batches of 4,096 | 2,227 tokens/s | 2,282 tokens/s | 2,236 tokens/s | 2,214 tokens/s |
| Check of 5 tokens, median | 44.75 ms | 44.56 ms | 44.53 ms | 45.14 ms |
| Single token, median | 24.60 ms | 24.66 ms | 24.56 ms | 24.90 ms |

So the gain is in reading (2.4 %, in each of the six batches), and most of it comes from the work area. Single tokens gain nothing against memory as it came that day, but are 0.3 ms faster than with everything shifted.

Each session's log says how many areas are in place: `ALIGN 1: 16 of 16 areas of weights begin on 2 MB, ...`. Test on this computer's real memory, without the NPU: `cli/quasar/test/align_test.c` (its head says how). NPU test (script not published), parts `o b s w` (off, the defaults, all shifted, work area alone shifted).

## Weights in joined memory (`QUASAR_JOIN`, on from v81 on)

After hours of use the free memory is scattered. The system heap then hands out 64 KB and 4 KB, no area begins on 2 MB, and `QUASAR_ALIGN` cannot help: on 2026-12-29 1 of 16 areas of a session was in place, where it had been 16 of 16 the evening before. Single tokens had become up to 0.9 ms slower in the same hours. Scattered memory costs time, as shown below, but not reliably for single tokens.

- `QUASAR_JOIN=MS`: the kernel joins free memory into pieces of 2 MB (`sc3_heap_join.h`, as in the universal loader), at most MS milliseconds a process. 12000 is the default from v81 on, 0 (not) before, where it has not been measured, and in the stand-in.
- Only what the NPU reads and never writes lies in them: weights, experts, drafter, small matrix of the output layer (`sc3_area_join.h`). States and tables come from the heap. The shared work area comes from the heap, too; the kernel is only asked for large blocks before.
- Two processes: one after the other. The first takes what every token reads, holds back as much for the second, then its experts.
- An area without pieces, or a system without `/dev/udmabuf`, goes the old way. Only speed depends on it.
- The log says `JOIN: 16 of 16 areas of weights in pieces of 2 MB; ...`.

Tests without the NPU: `cli/quasar/test/join-check.sh OUT` (this computer's real memory, scattered on purpose; places, bytes and return of the memory; three planted faults), `lean-check.sh` with `VARIANTS=join` (scores), fault `join-twice` of `lean-mutants.sh`. At QUASAR's size on scattered memory: 32 of 32 areas in 1 s, 0 of 32 without; with other programs at work 9.7 s and 237 MB swapped out.

NPU: `a script not published`, part `j`: off, on, on, off with one library, memory scattered anew before each load by `cli/quasar/test/scatter.c` (every 128 KB one page is kept, 0.8 GB in all). That is worse than real use, so the gain there is an upper limit.

Measured on the X2 (2026-12-29 03:17 to 03:20, library 49, 24,576 tokens read, 420 single tokens, 500 in checks of 5, no drafter, the same bytes in all four):

| | Off | On | On | Off |
|---|---|---|---|---|
| Areas of weights in large blocks | 2 of 32 | 12 of 32 | 32 of 32 | 1 of 32 |
| Single token, median | 25.31 ms | 24.73 ms | 24.42 ms | 25.46 ms |
| Check of 5 tokens, median | 44.73 ms | 45.36 ms | 43.78 ms | 44.60 ms |
| Batch of 4,096, median | 1,810 ms | 1,849 ms | 1,803 ms | 1,846 ms |

The same test again (03:34 to 03:37, all areas joined in both loads, in 0.6 to 1.9 s with 7 to 78 MB swapped out):

| | Off | On | On | Off |
|---|---|---|---|---|
| Areas of weights in large blocks | 1 of 32 | 32 of 32 | 32 of 32 | 5 of 32 |
| Single token, median | 24.68 ms | 24.92 ms | 24.48 ms | 24.88 ms |
| Check of 5 tokens, median | 44.19 ms | 43.81 ms | 43.71 ms | 44.38 ms |
| 25,076 tokens read | 15,469 ms | 15,073 ms | 15,098 ms | 15,227 ms |

(The first test read them in 15,267, 15,514, 15,117 and 15,423 ms.) All eight loads, four without and the three with all areas joined; the errors are those between loads, which the +- within a load (0.03 to 0.1 ms) does not show:

- Checks of 5 tokens: 44.48 -> 43.77 ms, -0.71 +- 0.12 ms (-1.6 %); no load with it is slower than any without.
- Reading: 1,634 -> 1,661 tokens/s (+1.7 %); the same holds.
- Single tokens: -0.48 +- 0.24 ms, NOT clear: the ranges overlap (24.68 to 25.46 against 24.42 to 24.92), and the second test alone shows nothing. The first test's "up to 1 ms" did not repeat. Loads without it differ by 0.8 ms although the memory was scattered alike, so something else decides about single tokens, too.
- The one load that was joined in part (12 of 32) had no gain in checks (45.36 ms) and reading. It had stopped early ("too much swapped out for what was joined", 256 and 364 MB); that happened in one of four loads.

The installed package 2efc1c83 in hexed, as the user runs it (03:31, one load: drafter, two stages, 200,000 tokens of context, cache in 4 bits; 8.3 GB free in large blocks): ten answers with the usual endings, no fault; 60 to 101 tokens/s, a prompt of 9,909 tokens at 2,417 tokens/s. Two hours before, on a scattered laptop, 56dbb9c7 needed 1.0 ms more a single token and 1.7 to 2.6 ms more a check: the new parts and the restart in between together, not to be told apart here. In hexed the lines `JOIN` and `ALIGN` of the sessions go to files that are gone at the end, so this run does not say how many areas were joined.

## Early requests to the second session (`QUASAR_EARLY`, on)

The model lies in two NPU sessions that take turns. Session 1 used to get its request only after session 0 had answered; now the program sends it while session 0 is still at work, and the engine starts it the moment the fast memory is free.

- **How:** session 0 leaves its residual in the work area both share and marks it with a tag of token count and position (`SC3_EARLY_PASS`). The early request (`SC3_EARLY_WAITS`) waits for the fast memory, then compares the tag. If it does not fit, the request came too early: `SC3_ST_NOT_READY`, nothing has changed, and the program asks again in the usual way. The bits lie in `K` of the request (`sc3_session_layout.h`).
- **When:** the program expects a step to take as long as the last ones of its size (`he_wait.h`). Single tokens are asked for 0.5 ms ahead, checks of drafts 2 ms. A check size that is not known yet is estimated from the others; a sleep that was too long lowers the estimate, it does not forget it.
- **Not used:** with more or fewer than two sessions, when the sessions do not share their work area, for prompt batches, and for the end of a prompt in one request.

| Variable | |
|---|---|
| `QUASAR_EARLY=0` | off; `0,1`: every second step, for comparisons |
| `QUASAR_EARLY_LOG=FILE` | medians by step size, how many went early, and why the others did not; else in the log |

Measured on the X2 Elite (2026-12-27, IQ3_S): 24.63 to 24.42 ms a token without a drafter, 1,800 tokens byte-equal. Tests without the NPU cover scores, requests that come too early and planted faults (scripts not published).

## Cores (`cli/quasar/he_cores.h`, `HEXED_CORES`, on)

While it answers, the engine works on a few processor cores, the fastest first and at least one for each of its processes, for every model. The NPU does the calculating; the processor hands a token from process to process, and each time a core has to wake up and see it.

- **Which ones:** up to four cores of the fastest kind that the user (`taskset`) and the power profile allow; those that share a cache first. If they are fewer than the engine's processes, the next slower kinds give the missing ones, so that every process has a core of its own; the first and the last process get the fastest. At least two in all. Cores of one kind are within 10 % of the best of them by the kernel's `cpu_capacity`, or by the highest clock where the capacities say nothing. On the X2 Elite, with two processes: 4 of 12 fast cores, in Power Saver the 2 that it leaves. On the 8 Elite QUASAR has four processes: the 2 fast cores and 2 of the other 6.
- **When:** asked again before every request, so a change of the power profile counts from the next answer on. Loading a model uses all cores. hexed's server itself is not bound.
- **Each process that runs a part of the model has cores of its own** among them (two of four, one of two). It watches for its answer, and two that watch on one core wait for each other's time slice. Helper threads of a request may use all chosen cores (`cores_helper()`): one that starts later would otherwise begin on the core of the thread that waits for it.
- **A list of cores** (`HEXED_CORES=3,4,5`, `6-9`, `3,6-7`; one particular core: `3-3`, because `3` alone means at most three) takes exactly these, even of two kinds. A core that does not exist, is switched off or is not allowed at the start (Power Saver, `taskset`) is an error before anything is loaded, with the cores that are allowed. When a listed core is taken away while hexed runs, the engine chooses by the rule above from the next answer on, says so in its log, and goes back to the list when all of them are allowed again. An engine that is started anew in the meantime counts as a start.
- **Kept awake:** a thread on each chosen core asks for a wake-up every 0.8 ms, so the core stays in light sleep (1 us to wake up instead of 500). Only while a request is at work; 0.3 % of the core, no rights needed. What it costs in battery power is not measured.
- **Settings:** `HEXED_CORES` is `auto`, `off`, how many cores at most (1 also takes a single prime core), or a list; in the settings file under `env`. `HEXED_CORES_AWAKE=0` lets them sleep. `HEXED_CORES=turns` is for tests: free, chosen, chosen and awake, one request each.

Measured from outside (threads moved by `a script not published`, one load, 2026-12-29, X2 Elite, QUASAR IQ3_S, 4 GHz limit, plugged in, two answers each, all texts equal). Tokens/s:

| Cores | Without drafting | With drafting | 9,342 tokens read |
|---|---|---|---|
| free (0-17) | 49.7 | 107.9 | 2,276 |
| 4 fast, awake | 49.7 | 107.5 | 2,365 |
| 2 fast, awake | 48.0 | 106.9 | |
| 1 fast, awake | 48.2 | 105.3 | 2,319 |
| 2 efficient, awake | 49.5 | 106.5 | 2,362 |
| Power Saver, free (0-7) | 49.4 | 106.8 | |
| Power Saver, 2 fast | 48.9 | 107.4 | |
| Power Saver, 2 fast, awake | 48.0 | 106.5 | |
| Power Saver, 1 fast, awake | 47.9 | 105.0 | |

The time on the NPU was the same everywhere (20.9 ms a single token). What one core loses, and what two lost here, is one gap: from the moment the second process has its answer until the first goes on, 25 us as a rule, 530 to 920 us where both watched on one core. Cores of their own for each process are the answer to that and came after this measurement. Two efficient cores beat a single fast one that both processes share.

Then the engine by itself (`HEXED_CORES=turns`, `TURNS=1 a script not published`, one load, 2026-12-29, four answers each, all texts equal, no fault). Tokens/s, and behind it the mean time outside the NPU a step in ms:

| Where | Drafting | Free, as before | Chosen | Chosen and awake (default) |
|---|---|---|---|---|
| Full speed | off | 48.8 (0.52) | 49.7 (0.20) | 49.6 (0.21) |
| Full speed | on | 107.6 (0.60) | 107.7 (0.46) | 107.9 (0.46) |
| Power Saver | off | 48.6 (0.67) | 49.2 (0.39) | 49.3 (0.31) |
| Power Saver | on | 106.7 (0.74) | 107.2 (0.64) | 107.5 (0.57) |
| Power Saver, three programs of 40 % beside it | off | 48.1 (0.89) | 48.9 (0.51) | 49.2 (0.41) |
| the same | on | 105.5 (0.95) | 106.5 (0.80) | 107.2 (0.65) |

9,343 tokens read, two passes each: full speed 3.94 and 4.03 s free, 4.17 and 3.94 chosen, 4.18 and 4.03 awake (together with the first load no difference); Power Saver 4.01 and 4.02 free, 4.19 and 4.19 chosen, 4.04 and 4.04 awake. Not measured: on battery.

On the Snapdragon 8 Elite (AYN Odin 3, 2 cores of 4.09 GHz: 6 and 7, 6 of 3.53 GHz: 0 to 5; QUASAR IQ2_XXS in four processes, drafting, 32,768 tokens of context, on battery, 2026-12-29). One load, three questions, every layout twice in mirrored order, always awake but for "free"; the texts are the same:

| Cores of processes 1, 2, 3, 4 | ms a step | Outside the NPU, mean | 95 % below | Battery |
|---|---|---|---|---|
| free | 55.82 | 1.35 | 2.88 | 14.2 W |
| 6, 7, 6, 7 (the rule until then: one kind, at least two cores) | 56.37 | 1.92 | 3.81 | 15.0 W |
| 0, 1, 2, 3 | 55.46 | 0.97 | 1.23 | 14.6 W |
| 6, 7, 0, 1 | 55.35 | 0.92 | 1.14 | 15.2 W |
| 0, 1, 6, 7 | 55.39 | 0.92 | 1.12 | 15.4 W |
| 6, 0, 1, 7 (the rule now, but for which slower core comes first) | 55.35 | 0.88 | 1.07 | 15.1 W |

So two kinds may be mixed, but no two processes should share a core: shared fast cores were slower than no choice at all, in all six pairs.

A second load compared the three mixed orders, each also with helper threads on the two fast cores only: all six within 0.07 ms (55.19 to 55.26). Fast cores for the first and the last process had less time outside the NPU than for the first two in both loads (0.88 against 0.92, 0.86 against 0.91 ms); keeping the helpers off the slower cores brought nothing.

The rule by itself there, with the fast cores for the first two processes (`HEXED_CORES=turns`, one load each, six answers a cell; ms a step, behind it the mean time outside the NPU). Without the threads that keep the cores awake it loses:

| Drafting | Free | Chosen | Chosen and awake (default) |
|---|---|---|---|
| on | 56.24 (1.31) | 57.26 (2.31) | 55.88 (0.94) |
| off | 39.56 (0.59) | 40.16 (1.19) | 39.40 (0.42) |

It takes about 1 W more than free (battery, 13.0 to 13.9 W before).

The column "awake" is not the whole of it: with `turns`, only the first awake request had the waking threads on one core each. The later ones left them on all chosen cores, because `hc_move()` binds every thread and they did not bind themselves again; so a chosen core may have slept deeply. Without `turns` this happened only after the allowed cores had changed while the engine ran (another power profile). Repaired on 2026-12-29 and measured again with v0.1.0-pre.5.1 (one load, on battery, four answers each, equal texts; after each of the 29 awake answers every chosen core had a waiting thread of its own). Tokens/s:

| Where | Drafter | Free | Chosen | Chosen and awake |
|---|---|---|---|---|
| Full speed | off | 48.4 | 48.7 | 48.9 |
| Power Saver | off | 48.4 | 48.8 | 49.0 |
| Power Saver, three busy programs | off | 47.0 | 48.3 | 48.8 |
| Full speed | on | 106.0 | 107.2 | 107.6 |
| Power Saver | on | 105.9 | 106.9 | 107.2 |
| Power Saver, three busy programs | on | 104.2 | 105.9 | 106.2 |

So most of the gain comes from choosing; keeping awake adds 0.3 to 1.0 %, in all six rows. Reading 9,343 tokens (two passes each): no difference at full speed; in Power Saver 2,302 free, 2,237 chosen, 2,249 awake.

Gemma 4 26B (general loader, two processes, q8_0, one load, performance profile, two answers each): 42.2 and 42.7 tokens/s free, 43.1 and 43.0 chosen, 43.2 and 42.4 awake, equal texts; 11,217 tokens read at 695, 712 and 708 tokens/s.

Test: `cli/quasar/test/cores_test.c` (18 made-up processors, a real request with a child process, lists of cores with one taken away and given back, 15 planted errors).

## Models of the universal loader in hexed

`hexed-engine` is one program for all models. `cli/engine/engine_main.c` reads the head of the model file and hands over to one of two drivers: `cli/quasar/quasar_gen.c` for layers with GDN, experts, hyper-connections and an engram table, `cli/steps/steps_gen.c` (the universal loader) for everything else. It goes by the tensors in the file, not by names. `cli/steps/steps_serve.h` gives the loader the same protocol as Quasar's driver (`cli/hexed/engine_protocol.h`), with one conversation at a time. hexed keeps no list of models: `hexed-engine --model FILE --check` makes the plan without the NPU and prints `runs` or `NO: reason` (`cli/hexed/engine_ask.cpp`).
How an answer is taken apart (reasoning, tool calls) follows from the markers in the vocabulary (`cli/hexed/answer.cpp`), not from the model's name.

- Build: `HEXED=1 cli/quasar/build-quasar.sh OUT ENGINE_BUILD`; both drivers go into one program, each with its `main` renamed and all its other names hidden. `cli/steps/build-steps.sh` makes `steps_gen` alone, for development. Package: `cli/hexed/dist.sh OUT ENGINE_BUILD...`, one library and one program for each NPU.
- Which driver a file gets, without an NPU: `cli/engine/test/pick.sh OUT MODEL...`.
- Tests without an NPU: a check (script not published) that conversations gone back in give the answers of a prompt read anew, and `cli/hexed/test/all.sh`.
- Known limit: the work of Gemma 4's chat template grows with the square of the messages; between 1,000 and 2,000 messages it goes over the limit for templates and the request is refused.
