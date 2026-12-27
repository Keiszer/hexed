"""waits.py ENGINE_DIR OUT [FAULT,...]: cuts the waits of the experts' steps out of the engine's source for moe_waits.c. FAULT: the wait that loses its SC3_YIELD."""
import sys
P,O=sys.argv[1:3]; F=(sys.argv[3:] or [''])[0]
S={k:open(P+'/'+f).read() for k,f in (('c','sc3_qwen4_moe_opt.c'),('two','sc3_moe_two.inc'),('few','sc3_moe_few.inc'))}; h=open(P+'/sc3_qwen4_moe_opt.h').read()
W={'two-second':('two','&o->second, memory_order_acquire) == 0u'),'two-routed':('two','while ((f = atomic_load_explicit(&o->sync.routed'),'few-routed':('few','while ((f = atomic_load_explicit(&o->sync.routed'),
   'few-chosen':('few','&o->chosen, memory_order_acquire) < o->M'),'meet':('c','while (atomic_load_explicit(&o->open[step]'),'one-routed':('c','while ((f = atomic_load_explicit(&o->routed, memory_order_acquire)) == 0)\n')}
for k in filter(None,F.split(',')):
    w,l=W[k]; s=S[w]; assert s.count(l)==1,(k,s.count(l)); i=s.index(l); j=s.index('SC3_YIELD(), ',i); assert j-i<300,k; S[w]=s[:j]+s[j+13:]
c,two,few=S['c'],S['two'],S['few']
def fn(s,sig):
    i=s.index(sig); return s[i:s.index('\n}\n',i)+3]
def cut(s,a,b): i=s.index(a); return s[i:s.index(b,i)]
i=h.index('enum { SC3_MOEO_STAGE'); open(O+'/moeo_struct.h','w').write(h[i:h.index('};\nint sc3_moeo_ok',i)+3])
i=c.index('#ifdef SC3_CALM_WAITS'); open(O+'/moeo_run.h','w').write(c[i:c.index('#endif\n',i)+7]+fn(c,'void sc3_moeo_reset(')+fn(c,'static int meet('))
open(O+'/moe_runs.h','w').write(fn(c,'int sc3_moeo_run(')+fn(two,'int sc3_moe2_run(')+fn(few,'int sc3_moef_choose(')+fn(few,'int sc3_moef_run('))
g=fn(c,'static int gate_up('); i=g.index('while ((f = atomic_load_explicit(&o->routed'); open(O+'/wait1.inc','w').write('const uint64_t t0 = qurt_timer_get_ticks(); ROUNDS\n'+g[i:g.index(';',g.index('return -38',i))+1]+'\n')
open(O+'/wait2.inc','w').write(cut(fn(two,'static int gate_up2('),'    if (f == 0) {\n','    if (f != 1u)')); open(O+'/waitf.inc','w').write(cut(fn(few,'static int gate_up_few('),'    if (f == 0u) {','    if (f != 1u)'))
