"""heads.py OUT.c [FAULT]: sc3_ppg_reset, hmx_step and sc3_ppg_poll of sc3_pp_gdn.c around stand-ins, for heads.c."""
import os, re, sys
P = os.path.join(os.path.dirname(os.path.abspath(__file__)), '../../candidate/engine/sc2/sc3_session_dsp/sc3_pp_gdn.c')
s = open(P).read(); s = s[s.index('#define BEGIN 3u'):]
F = {'no-lock': ('if (!atomic_compare_exchange_strong_explicit(&o->h[h].busy, &z, 1u, memory_order_acquire, memory_order_relaxed)) continue;', 'atomic_store(&o->h[h].busy, 1u); (void)z;'),
     'no-check': ('if (was || atomic_load_explicit(&o->h[h].want, memory_order_relaxed) != atomic_load_explicit(&o->h[h].done, memory_order_relaxed)) continue;', 'if (was) continue;'),
     'recheck': ('if (atomic_load_explicit(&o->h[h].want, memory_order_relaxed) != atomic_load_explicit(&o->h[h].done, memory_order_acquire) || !can(o, h)) {', 'if (!can(o, h)) {'),
     'early': ('case 1u: return landed(o, h, LV);', 'case 1u: return 1;'), 'half': ('landed(o, h, LK) && landed(o, h, LQ)', 'landed(o, h, LK)'), 'reuse': ('landed(o, h, LZ) && (!o->h[h].chunk || landed(o, h, LO))', 'landed(o, h, LZ)'),
     'stay': ('while ((rc = gg_pop_timeout(r, 2000000ull)) > 0) ;', 'rc = 0;'), 'ask-early': ('SC3_PPG_PART(o->pf, tid, SC3_PPG_D_SOLVE, solve(o, w, h, t0, n)); rc = move(o, r, h, LV, t0 + T);', 'rc = move(o, r, h, LV, t0 + T); solve(o, w, h, t0, n);'),
     'scale': ('if (h && !atomic_load_explicit(&o->ready, memory_order_acquire)) continue;', ''),
     'fin': ('fin = 2u;', 'fin = 0u;'), 'no-poll': ('    gg_dmpoll();\n', '')}
for f in sys.argv[2:]:
    a, b = F[f]; assert s.count(a) == 1, f; s = s.replace(a, b)
s = re.sub(r'asm volatile\("syncht" ::: "memory"\);', '', s); s = re.sub(r'RELEASE\([^;]*\);', '', s); s = re.sub(r'\*\(HVX_Vector \*\)\(o->vtcm \+ SC3_PPG_SCL( \+ 128u)?\) = [^;]*;', '', s)
# a pause between the first look and taking the head, in every variant, so that another thread can come between
p = 'if (h && !atomic_load_explicit(&o->ready' if 'scale' not in sys.argv[2:] else 'if (!atomic_compare_exchange_strong_explicit(&o->h[h].busy'
assert s.count(p) == 1; s = s.replace(p, 'wait_(); ' + p)
open(sys.argv[1], 'w').write(s)
