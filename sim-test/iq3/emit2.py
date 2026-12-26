#!/usr/bin/env python3
# emit2.py: emit.py for two tokens. After the constants in registers come: a vector whose first word is the distance to the second input, 1.0 (fp16), the two results, 0x1E and 28.
# emit2.py NAME OUT.S: assembly for a schedule found by sched.py. void NAME_loop(W, S, D, A, nblk, consts): consts = vectors in the printed order, then the result.
import sys,pickle,re
import sched2 as sched
name,out=sys.argv[1:3]; (II,_,T,col),used=pickle.load(open(name+'x2.pkl','rb')); g=getattr(sched,name)(); rep,a,_=sched.live(g,T,II)
C={u:'v%d'%(31-i) for i,u in enumerate(used)}; TMP='v%d'%(31-len(used))
R=dict(rW='r8',rS='r9',rD='r10',rA='r11',rX='r12',rB='r16',rY='r17',r8K='r13',r64='r14',rL0='r0',rL1='r1',rL2='r2',rL3='r3',r2N='r2',r3N='r3',r8N='r0',r4N='r4',r12N='r5',r16N='r6',r20N='r7',r24N='r15')
def reg(x):
    if x in C: return C[x]
    return col[rep[x]]
def text(n):
    s=n.txt
    if n.d: s=s.replace('{d}',reg(n.d))
    for i,x in enumerate(n.u): s=s.replace('{%d}'%i,reg(x))
    s=s.replace('{T}',TMP)
    if 'P0' in col: s=s.replace('P1:P0','v%d:%d'%(int(col['P0'][1:])+1,int(col['P0'][1:]))).replace('P0',col['P0']).replace('P1','v%d'%(int(col['P0'][1:])+1))
    for k,v in C.items(): s=re.sub(r'\b%s\b'%k,v,s)
    for k,v in R.items(): s=re.sub(r'\b%s\b'%k,v,s)
    return s
L=max(T)+1; ov=max(0,L-II); pk=lambda c,w:[text(n) for n in g.n if T[n.id]==c and w]
o=['/* made by emit.py: %s, %d packets per block of 8 tiles */'%(name,II),'\t.text','\t.globl %sx2_loop'%name,'\t.type %sx2_loop,@function'%name,'\t.p2align 5','%sx2_loop:'%name]
o+=['\t{ allocframe(#8) }','\t{ memd(r29+#0)=r17:16 }','\t{ r16=memw(r5+#%d) }'%(128*(len(used)-2)),'\t{ r16=add(r3,r16) }','\t{ r17=add(r16,##8192) }','\t{ r8=r0; r9=r1; r10=r2; r11=r3 }','\t{ r12=add(r3,##8192); r13=##8192 }','\t{ r28=r5; loop0(1f,r4) }','\t{ r14=#64; r15=#24; r0=#8; r1=#1 }','\t{ r2=#2; r3=#3; r4=#4; r5=#12 }','\t{ r6=#16; r7=#20; q3=vsetq(r14) }']
for i,u in enumerate(used): o.append('\t{ %s }'%('%s=vxor(%s,%s)'%(C[u],C[u],C[u]) if u in('ACC','ACD') else '%s=vmem(r28++#1)'%C[u]))
for c in range(ov):
    p=pk(c,1); 
    if p: o.append('\t{ %s }'%'; '.join(p))
o+=['\t.p2align 5','1:']; empty=0
for c in range(ov,ov+II):
    p=pk(c,1)+(pk(c-II,1) if c>=II else [])
    if not p: p=['nop']; empty+=1
    o.append('\t{ %s }'%'; '.join(p)+(':endloop0' if c==ov+II-1 else ''))
o+=['\t{ %s.sf=%s.qf32 }'%(C['ACC'],C['ACC']),'\t{ %s.sf=%s.qf32 }'%(C['ACD'],C['ACD']),'\t{ vmem(r28+#2)=%s }'%C['ACC'],'\t{ vmem(r28+#3)=%s }'%C['ACD'],'\t{ r17:16=memd(r29+#0) }','\t{ dealloc_return }','\t.size %sx2_loop,.-%sx2_loop'%(name,name)]
open(out,'w').write('\n'.join(o)+'\n'); print('consts:',[u for u in used if u not in('ACC','ACD')],'lead-in packets',ov,'empty',empty)
