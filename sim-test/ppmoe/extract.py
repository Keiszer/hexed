"""extract.py OUT: the control code of sc3_pp_moe.c (counters, sorting, task lists) without its HVX shares, for ctl.c."""
import re, sys
from pathlib import Path
s = (Path(__file__).resolve().parents[2]/'candidate/engine/sc2/sc3_session_dsp/sc3_pp_moe.c').read_text()
def cut(a, b): i = s.index(a); return s[i:s.index(b, i)]
out = cut('#define NCH', '#include "sc3_pp_gate.h"') + cut('#ifdef SC3_PP_INT\n#define INTS', '/* ---- matrix unit') + cut('static uint32_t sort_at[', 'static void decode_share(') + s[s.index('/* ---- the lists ---- */'):]
out = out.replace('asm volatile("syncht" ::: "memory");', '')
out = out.replace(' gate_table(o->vtcm + SC3_PPM_TAB);', '')
out = re.sub(r'V\(o->vtcm \+ SC3_PPM_SCL\) = .*?;\s*V\(o->vtcm \+ SC3_PPM_SCL \+ 128u\) = .*?;', '', out)
out, n = re.subn(r'INL (uint32_t get|void put|void add)\(struct sc3_ppm_ctr.*\n', '', out); assert n == 3 # ctl.c has its own
for a, b in (('= sort_count(o, tid);', '= count_seen(o, tid);'), ('sort_plan(o); put(', 'plan_seen(o); put('), ('sort_place(o, tid); add(', 'place_seen(o, tid); add(')): assert out.count(a) == 1, a; out = out.replace(a, b)
Path(sys.argv[1]).write_text(out)
