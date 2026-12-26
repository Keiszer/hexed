"""extract.py OUT [fault]: the engine's own GDN control code. Faults: 1 one store too few taken out before the late strips, 2 no emptying after a refusal, 3 the state overlaps the output strips, 4 the state loads of the next thread, 5 the output input staged where the state is.
With SC3_QWEN4_GDN_LATE_Z: 6 output strips in z slots still in use, 7 z from the wrong rows, 8 the state loads of the next thread, 9 the output input staged over z's. With SC3_QWEN4_AHEAD: b the strips after the early ones write over the first rows, c the next mix queued while other threads still use their states."""
import sys
f = open('candidate/engine/sc2/sc3_session_dsp/sc3session_impl.c').read(); o = ''
def block(a):
    i = f.index(a); n = 0; o = ''
    for l in f[i:].split('\n'):
        if l.startswith('#if'): n += 1
        if l.startswith('#endif'):
            if n == 0: return o.replace('#include "sc3_fa_early.inc"\n', '')
            n -= 1
        o += l + '\n'
def func(a): i = f.index(a); return f[i:f.index('\n}\n', i)+3]
o += block('/* The GDN step in three phases') + func('static int sc3_gdn_opt_share(struct sc3_ctx *c') + block('/* The checks of sess_gemv_qk_add for a matrix') + func('static int sc3_gdn_run_one_token(struct sc3_ctx *c, const struct sc3_gdn_layer *gl,')
F = {'0': None, '1': ('r, tid, 32u / c->nth);', 'r, tid, 32u / c->nth - 1u);'), '2': ('const int drc = sc3_gdn_early_phase(c, 43u);', 'const int drc = 0;'), '3': ('#define SC3_GDN_EARLY_STATE 0x600000u', '#define SC3_GDN_EARLY_STATE 0x580000u'),
     '4': ('(uint64_t)tid * (32u / c->nth) * 16384u)', '(uint64_t)(tid ^ 1u) * (32u / c->nth) * 16384u)'), '6': ('L->o.cap = L->o.na;', 'L->o.cap = L->o.n;'), '7': ('.w += 256ull *', '.w += 255ull *'), '8': ('((uint64_t)tid * n + i) * 16384u)', '((uint64_t)(tid ^ 1u) * n + i) * 16384u)'), '9': ('#define SC3_GDN_LATE_OUT 0x330000u', '#define SC3_GDN_LATE_OUT 0x310000u'),
     'b': ('L->i.out += k * 32u;', ''),
     'c': ('    const uint32_t nb = c->gdn_out_job.K / 256u;\n', '    if ((rc = sc3_ahead_queue(c, r, tid)) != 0) return rc;\n    const uint32_t nb = c->gdn_out_job.K / 256u;\n'),
     '5': ('{ 0xB4000u, 0x5B0000u }', '{ 0xB4000u, 0x5F0000u }')}[sys.argv[2] if len(sys.argv) > 2 else '0']
if F: assert o.count(F[0]) == 1, o.count(F[0]); o = o.replace(*F)
open(sys.argv[1], 'w').write(o)
if '/* First weights of a block, queued by' in f: i = f.index('/* First weights of a block, queued by'); open(sys.argv[1].rsplit('/', 1)[0] + '/ahead_struct.h', 'w').write(f[i:f.index('#endif\nstruct sc3_ctx {', i)])
