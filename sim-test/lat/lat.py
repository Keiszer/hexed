"""lat.py: writes lat.c, which times short loops of packets on hexagon-sim --timing: which distances between dependent vector instructions stall."""
T=[]
def t(name,*p): T.append((name,p))
nop='nop'
t('4 independent alu packets',*['v%d=vxor(v20,v21)'%i for i in range(4)])
t('8 alu packets',*['v%d=vxor(v20,v21)'%i for i in range(8)])
for g in (1,2,3,4):
    f=lambda a,b,name:t(name+' distance %d'%g,a,*(['v%d=vxor(v20,v21)'%(24+i) for i in range(g-1)]+[b]+['v%d=vxor(v20,v21)'%(24+i) for i in range(g-1,7)]))
    f('v1:0.h=vmpy(v20.b,v21.b)','v2.b=vasr(v1.h,v0.h,r5):rnd:sat','mpy pair -> narrow')
    f('v2.b=vasr(v1.h,v0.h,r5):rnd:sat','v4.w+=vrmpy(v2.b,v20.b)','narrow -> sum')
    f('v2.b=vlut32(v20.b,v21.b,r5):nomatch','v1:0.h=vmpy(v2.b,v21.b)','lookup -> mpy')
    f('v2=vmem(r8+#0)','v3.b=vlut32(v2.b,v21.b,r5):nomatch','load -> lookup')
    f('v2=vmem(r8+#0)','v3.ub=vlsr(v2.ub,r5)','load -> shift')
    f('v2=vmem(r8+#0)','v1:0.h=vmpy(v2.b,v21.b)','load -> mpy')
    f('v2.ub=vlsr(v20.ub,r5)','v3.b=vlut32(v2.b,v21.b,r5):nomatch','shift -> lookup')
    f('v2.ub=vlsr(v20.ub,r5)','v3=vand(v2,v21)','shift -> alu')
    f('v2.b=vlut32(v20.b,v21.b,r5):nomatch','v3=vand(v2,v21)','lookup -> alu')
    f('v2=vand(v20,v21)','v3.b=vlut32(v2.b,v21.b,r5):nomatch','alu -> lookup')
    f('v2=vand(v20,v21)','v3.ub=vlsr(v2.ub,r5)','alu -> shift')
    f('v4.w+=vrmpy(v20.b,v21.b)','v4.w+=vrmpy(v21.b,v20.b)','sum -> sum')
al=['v%d=vxor(v20,v21)'%(24+i) for i in range(7)]
t('narrow with store of the new value','v2.b=vasr(v1.h,v0.h,r5):rnd:sat; vmem(r9+#0)=v2.new',*al); t('narrow, store in the next packet','v2.b=vasr(v1.h,v0.h,r5):rnd:sat','vmem(r9+#0)=v2',*al[1:])
t('alu with store of the new value','v2=vxor(v20,v21); vmem(r9+#0)=v2.new',*al); t('8 stores in 8 packets',*['vmem(r9+#%d)=v20'%(i-4) for i in range(8)]); t('8 loads in 8 packets',*['v%d=vmem(r8+#%d)'%(24+i%8,i-4) for i in range(8)])
t('8 packets of load and store',*['v%d=vmem(r8+#%d); vmem(r9+#%d)=v20'%(24+i%8,i-4,i-4) for i in range(8)]); t('4 loads, then 4 stores',*(['v%d=vmem(r8+#%d)'%(24+i,i) for i in range(4)]+['vmem(r9+#%d)=v20'%i for i in range(4)]))
t('load and store in turns',*sum([['v%d=vmem(r8+#%d)'%(24+i,i),'vmem(r9+#%d)=v20'%i] for i in range(4)],[]))
t('two mpy and shift and lookup a packet, 8 times',*['v1:0.h=vmpy(v20.b,v21.b); v%d.ub=vlsr(v20.ub,r5); v%d.b=vlut32(v20.b,v21.b,r5):nomatch'%(4+i%4,24+i%4) for i in range(8)])
x=lambda i:'v%d=vxor(v20,v21)'%(24+i%7)
t('one sum among 8',*(['v4.w+=vrmpy(v20.b,v21.b)']+al)); t('one product without a sum',*(['v4.w=vrmpy(v20.b,v21.b)']+al)); t('product, then add to the sum two later',*(['v4.w=vrmpy(v20.b,v21.b)',x(0),'v5.w=vadd(v5.w,v4.w)']+al[2:]))
t('product, add in the next',*(['v4.w=vrmpy(v20.b,v21.b)','v5.w=vadd(v5.w,v4.w)']+al[1:]))
t('one lookup with or',*(['v4.b|=vlut32(v20.b,v21.b,#1)']+al)); t('lookup, then with or',*(['v4.b=vlut32(v20.b,v21.b,#0)','v4.b|=vlut32(v20.b,v21.b,#1)']+al[1:])); t('lookup, one between, then with or',*(['v4.b=vlut32(v20.b,v21.b,#0)',x(0),'v4.b|=vlut32(v20.b,v21.b,#1)']+al[2:]))
t('sum whose old value comes from an alu before',*(['v4=vand(v4,v20)','v4.w+=vrmpy(v20.b,v21.b)']+al[1:]))
t('vdelta',*(['v4=vdelta(v20,v21)']+al)); t('pointer add, then a store',*(['r9=add(r9,#0)','vmem(r9+#0)=v20']+al[1:])); t('pointer add, one between, store',*(['r9=add(r9,#0)',x(0),'vmem(r9+#0)=v20']+al[2:]))
t('load with ++m0 twice in a row','m0=r7; r7=#0',*(['v2=vmem(r8++m0)','v3=vmem(r8++m0)']+al[1:]))
t('load ++#1 twice','r8=add(r8,#-256)',*(['v2=vmem(r8++#1)','v3=vmem(r8++#1)']+al[1:]))
t('three operand narrowing alone',*(['v2.b=vasr(v1.h,v0.h,r5):rnd:sat']+al)); t('narrow and sum in one packet',*(['v2.b=vasr(v1.h,v0.h,r5):rnd:sat; v4.w+=vrmpy(v20.b,v21.b)']+al))
t('pair product and narrow in one packet',*(['v1:0.h=vmpy(v20.b,v21.b); v2.b=vasr(v1.h,v0.h,r5):rnd:sat']+al)); t('the same, eight times',*['v1:0.h=vmpy(v20.b,v21.b); v2.b=vasr(v7.h,v6.h,r5):rnd:sat']*8)
t('the same with store and lookup, 8 times',*['v1:0.h=vmpy(v20.b,v21.b); v2.b=vasr(v7.h,v6.h,r5):rnd:sat; vmem(r9+#0)=v2.new']*8)
for nm,op in (('narrow','v2.b=vasr(v7.h,v6.h,r5):rnd:sat'),('alu','v2=vxor(v20,v21)')):
    t('%s + new store, 8 packets, 8 places'%nm,*['%s; vmem(r9+#%d)=v2.new'%(op,i-4) for i in range(8)])
    t('%s + new store, every other packet'%nm,*sum([['%s; vmem(r9+#%d)=v2.new'%(op,i),x(i)] for i in range(4)],[]))
    t('%s + new store, every other packet, same place'%nm,*sum([['%s; vmem(r9+#0)=v2.new'%op,x(i)] for i in range(4)],[]))
    t('%s, stored a packet later, 8 packets'%nm,*['%s; vmem(r9+#%d)=v2'%(op,i-4) for i in range(8)])
t('8 plain stores, same place',*['vmem(r9+#0)=v20']*8)
o='''#include <stdio.h>
#include <stdint.h>
#include <hexagon_standalone.h>
#include <hexagon_sim_timer.h>
static uint8_t b0[8192] __attribute__((aligned(4096))), b1[8192] __attribute__((aligned(4096)));
#define T(name, body) { unsigned long long t[3]; for (int i = 0; i < 3; i++) { t[i] = hexagon_sim_read_pcycles(); asm volatile("r5=#2; r8=%0; r9=%1; loop0(1f,#200)\\n .p2align 5\\n1:\\n" body ::"r"(p), "r"(q): "r5","r7","m0","r8","r9","lc0","sa0","memory","v0","v1","v2","v3","v4","v5","v6","v7","v20","v21","v24","v25","v26","v27","v28","v29","v30","v31"); t[i] = hexagon_sim_read_pcycles() - t[i]; } printf("%6.2f  %s\\n", (double)t[2] / 200, name); }
int main(void) { SIM_ACQUIRE_HVX; SIM_SET_HVX_DOUBLE_MODE; for (int m = 0; m < 2; m++) { uint8_t *p = b0 + 4096, *q = b1 + 4096;
#ifdef VT
    if (m) { p = (uint8_t *)VT + 4096; q = p + 65536; }
#endif
    printf("== memory %s\\n", m ? "VTCM" : "L2");
'''
for n,p in T[-9:]: o+='    T("%s", "%s")\n'%(n,'\\n '.join('{ %s }%s'%(x,':endloop0' if i==len(p)-1 else '') for i,x in enumerate(p)))
open('lat.c','w').write(o+'} return 0; }\n')
