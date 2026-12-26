How kernels 761 (IQ3_XXS) and 762 (IQ3_S) were made; the study is not part of this repository.
1. fold.c SEED SECONDS PAIRING: finds the IQ3_S label numbering (seed 7, pairing 1 = fold.7.log). s751.py turns it into tables and checks all 512 entries.
2. SPLIT=2 python3 sched.py g750 200 234 55 (g751: 212 246 55): schedules one block; the ones in use are g750.pkl and g751.pkl.
3. SPLIT=2 python3 emit.py g750 g750.s: assembly. bash asm.sh g750.s: every packet assembles.
4. python3 gen.py: writes candidate/engine/sc2/sc3_iq3_pack.h and sc3_session_dsp/sc3_iq3_loops.inc.
5. python3 place.py: LAST, after gen.py, gen2.py and genb.py: the loops of single and double tokens count in a register instead of a hardware loop, and every loop gets a fixed place in a page (why: see there).
   python3 place.py --check LIB.dis: are they there in a finished library? Every build has to pass. Test: sim-test/qk/run.sh, run2.sh, run_bytes.sh.
