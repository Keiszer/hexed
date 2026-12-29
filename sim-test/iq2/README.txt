Kernels 765 (IQ2_XXS, 70 bytes per 256 weights), 766 (IQ2_XS, 74) and 767 (IQ2_S, 82): the sizes of 747, 763 and 764 with new labels and scheduled loops.
1. tables.py, tables2.py: the labels, and a check of every grid entry with every sign pattern through the loops' own index arithmetic.
2. SPLIT=0 JOBS=2 python3 -I loops.py g765 131 142 60 (g766, g767; x2: two inputs), unpack.py b765 176 230 40 (bytes for prompt batches): schedules, *.pkl.
3. python3 -I gen.py: writes sc3_iq2_loops.inc, sc3_iq2_loops2.inc, sc3_iq2_bytes.inc and sc3_iq2_pack.h.
4. ../iq3/place.py --check LIB.dis on a finished library. The loops count in a register (no hardware loop) and stand at a fixed place in a page.
Tests: SIMDIR=... run.sh (against the plain kernels, bit for bit; DSP=v79; TWO=1; FAULTS=1 must FAIL), ../qk/run.sh, run_tiles.sh, run_bytes.sh.

Layouts compared for IQ2_XXS at 70 bytes, a tile of 32 x 32 weights (loads and stores: vectors; none of them stores in its loop but 747 spills):
                                             lookups  logic steps  pipes/4  packets  loads
  747, as compiled                              24     not counted      -       32.4    11.4 + spills
  study of 2026-12-23 (visible label bits,
    each index byte masked by itself)           16         16        ~16      21.8     11.4   compiled, not scheduled
  765: same visible bits, G = l ^ g, signs
    stored on top of G, u0 u1 v0 v1             16          7        13.6     17.4     11.4   scheduled
  tables of the input's partial sums (vlut16)   24+         -          -      > 24      -     dropped by estimate: 16 entries a lookup, 6 bits needed for two weights
16 is the least with a 256-entry label (8 lookups of 32 entries) and 8 vectors of weights; one lookup a packet.
A label with extra bits that flip masks (as IQ3_S has) was dropped by estimate: too few pairs of grid entries should differ by a fixed mask (not searched).

Rounding: a qf32 value holds bits in its register that and, or, ror and a store lose. The block scales therefore go to sf before the logic, and loops.py ROUND says where each plain kernel rounds.

Packets a tile, one input / two inputs together / to signed bytes: 765 17.4 / 23.0 / 25.8, 768 19.9 / 25.3 / 27.9, 766 29.1 / 35.6 / 34.1, 767 45.9 / 53.3 / 53.6.
Cycles a tile with stalls (TIMING=1, 32 x 2048, simulator, v81): 746 53.2, 747 87.2, 765 44.5, 768 50.4; 744 55.7, 763 124.9, 766 77.8; 745 56.1, 764 196.1, 767 109.1.

769 (IQ2_S, 90 bytes, 2026-12-27): the results of 767 bit for bit with 17 look-ups a tile instead of 40; labels in tables3.py (found with labels.c), loop g769. Packets a tile, one input / two inputs / to signed bytes: 22.1 / 30.0 / 27.5 (767: 45.9 / 53.3 / 53.6).
emu2.py 769 767: both kernels' generated loops packet by packet in numpy, the same bits, and the sums of ggml's own weights; one changed bit in every part of a strip shows. No stalls: cycles need the simulator or the NPU.
