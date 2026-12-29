# Timing the IQ2 kernels

A shorter run of the same kernels on an 8 Elite: `docs/kernel-pairs.tsv`. On the X2 the times are still to be measured. All files are synthetic: `ref` makes random valid blocks in the file's own format, so no model is read.

1. Build: `TWO=1 bash kbench/build.sh OUT` (needs `local.env`, see `local.env.example`).
2. Cases, 12096 x 8192 as in `docs/kernel-pairs.tsv`, about 25 to 40 MB each (on the CPU; the same seed gives the same matrix for all kernels of a format):
   `for m in 746 747 765 768 744 758 763 766 745 757 764 767 769; do OUT/ref OUT/$m.bin $m 12096 8192 7; done`
3. One start on the NPU for everything: all kernels in turns in one session, 16 cases (about 550 MB), 10 windows of 20 passes, 5 rounds, some 15 seconds of work by the old times:
   `cd OUT; ./kbench3 libkb-v81.so 20 10 5 746.bin 747.bin 765.bin 768.bin 744.bin 758.bin 763.bin 766.bin 745.bin 757.bin 764.bin 767.bin 2:765.bin 2:768.bin 2:766.bin 2:767.bin`
   `2:` means two inputs at once; compare with twice the time for one. Only IQ2_XXS: the first four cases.
4. Output: one `KB3` line a case with median, best and mean time, GB/s and, against the first case of the same matrix, `same bits` or `other bits`. Expected: 747, 765 and 768 have the same bits, 763 and 766, 764 and 767 too (the line compares with the first case of the matrix, so 746, 744 and 745: "same" or "other" must be the same word for both of a pair).

`kbench/fake` runs the host program against a stand-in, with one case only; several cases in one session have not run anywhere yet.

Afterwards: put the medians into the `us` column of `docs/kernel-pairs.tsv`, `new` to `use`, and run `python3 test/kern_pairs.py --write`. Before a merge the rules of `docs/development.md` for new loops hold (30,000 tokens in several sessions).
