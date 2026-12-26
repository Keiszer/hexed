"""ctl.py OUT [fault]: the control code of sc3_dflash2.c (places, stream, matrix list, phases, polling) for ctl.c, without the numbers."""
import sys
# Not planted: phase HEADS without its wait for the keys, and an end with transfers left. Both waits are implied: a queue works in order, and blocks that later phases need lie behind those transfers.
s = open('candidate/engine/sc2/sc3_session_dsp/sc3_dflash2.c').read()
def cut(a, b, at=0): i = s.index(a, at); return s[i:s.index(b, i)]
places = cut('/* ---- places in fast memory', 'void sc3_df2_copy').replace('asm volatile("syncht" ::: "memory"); ', '')
soft = cut('static int p_soft(', '\n}\n') + '\n}\n'; rest = s[s.index('static int hmx_phase('):]
body = places + cut('/* ---- the stream ---- */', 'static int hmx_phase(') + rest
i = body.index('static uint32_t blk_of('); body = body[:i] + '#include "ctl_parts.h"\n' + body[i:]; j = body.index('/* what has arrived; then'); body = body[:j] + soft + '#include "ctl_phases.h"\n' + body[j:]
F = {'free': ('get(&o->freed) + SLOTS)', 'get(&o->freed) + SLOTS + 1u)'), 'here': ('== s + 1u; }', '!= 0u; }'), 'params': ('<= get(&o->secs) + 1u)', '<= get(&o->secs) + 2u)'),
     'stored': ('return !o->th[tid].store;', 'return 1;'), 'group': ('low / per * SC3_DF2_GROUP; if', '(low + 8u) / per * SC3_DF2_GROUP; if'), 'overlay': ('le(l + 2u, SC3_DF2_RUN)', 'le(l + 3u, SC3_DF2_RUN)'), 'unit': ('if (get(&o->prog[t]) <= s) return 0;', 'if (t != 3u && get(&o->prog[t]) <= s) return 0;'), 'vectors': ('if (get(&o->hmx) + (k == SC3_DF2P_SELECT) < s', 'if (get(&o->hmx) + 1u < s')}
if len(sys.argv) > 2: a, b = F[sys.argv[2]]; assert body.count(a) == 1, (sys.argv[2], body.count(a)); body = body.replace(a, b)
open(sys.argv[1], 'w').write(body)
