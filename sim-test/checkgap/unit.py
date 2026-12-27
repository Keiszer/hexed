"""unit.py OUT.inc [FAULT]: the engine's own code around the matrix unit in a check of a draft (taking and giving it back, the hand-over, the request, the experts' set-up), cut from the source for unit.c."""
import sys
P='candidate/engine/sc2/sc3_session_dsp/'; f=open(P+'sc3session_impl.c').read(); c=open(P+'sc3_pp_chain.inc').read(); p=open(P+'sc3_pp_session.inc').read()
def take(s,a,e='\n}\n'):
    i=s.index(a)
    while s[i:s.index('\n',i)].rstrip().endswith(';'): i=s.index(a,i+1)
    return s[i:s.index(e,i)+len(e)]
unit=f[f.index('/* The steps of batches take the matrix unit through these two.'):f.index('#include "sc3_pp_code.inc"')]
share=take(p,'static int sc3_pp_gdn_share('); share=share.replace('SC3_YIELD(); asm volatile("pause(#64)");','sched_yield();')
req=c[c.index('#ifdef SC3_PP_SMALL_SWITCH\n#define FEW_ASK_END()'):c.index('#undef SC3_PP_LAP')]
quick=p[p.index('#ifdef SC3_PP_SMALL\n#define SC3_QUICK'):p.index('#define SC3_PP_STALL')]
moe=take(p,'static int sc3_pp_moe_run('); src={'unit':unit,'share':share,'req':req,'moe':moe,'phase':take(f,'static int sc3_tok_phase(')}
F={'no-drain':('req','if (c->ahead_due && sc3_ahead_drain(c) && rc == 0) rc = -41;',''),'never-back':('req','    sc3_unit_end(c); /* also','    /* also'),'only-if-good':('req','    sc3_unit_end(c); /* also','    if (rc == 0) sc3_unit_end(c); /* also'),'every-step':('unit','c->unit_held = c->unit_keep;',';'),
 'given-early':('unit','if (!c->unit_held) SC3_UNIT_GIVE(c); }','SC3_UNIT_GIVE(c); }'),'held-after-refusal':('unit','if (rc == 0) c->unit_held','c->unit_held'),'for-all':('req','(draft ? req->K & SC3_PP_K_FEW : 0u)','(req->K & SC3_PP_K_FEW)'),
 'stays-asked':('req','(void)(sc3_few_off &= 0xFFFFu)','((void)0)'),'unknown-bits':('req',' || (req->K & ~(SC3_PP_K_FEW | 0xFFFFu))',''),'near-always':('moe','f->near = FEW_ASKED(SC3_FEW_NEAR) ? c->few_near : NULL;','f->near = c->few_near ? c->few_near : (uint8_t *)c;'),'code-always':('moe','if (FEW_ASKED(SC3_FEW_CODE)) sc3_moef_code','sc3_moef_code'),
 'moe-mode':('moe','        o->mode[s][k] = d->mode;\n','        if (!s) o->mode[s][k] = d->mode;\n'),'moe-wide':('moe','{ sc3_few_off &= ~SC3_FEW_QUICK; rc','{ rc')}
if len(sys.argv)>2: k,a,b=F[sys.argv[2]]; assert src[k].count(a)==1,(a,src[k].count(a)); src[k]=src[k].replace(a,b)
open(sys.argv[1],'w').write(src['unit']+'#define SC3_YIELD() ((void)0)\n'+src['phase']+quick+'#define SC3_PP_STALL 192000000ull\n'+src['share']+'#undef HAP_compute_res_hmx_lock\n#undef HAP_compute_res_hmx_unlock\n'+src['moe']+src['req'])
