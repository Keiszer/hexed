"""emit.py: assembly of a schedule found by sched.py. void NAME(W, S, D, A, nblk, consts): consts = the vectors in used()'s order, then 1.0 (fp16), then the result.
The blocks count in a register, no hardware loop (docs/development.md, "Loops the DSP does not always end correctly"), and the function has a fixed place in a page (../iq3/place.py checks it)."""
import pickle,re,os
import loops as M
S=M.S; H=M.H
def sched(name): b,u,sp=pickle.load(open(H+'/'+name+'.pkl','rb')); S.SPLIT=sp; assert len(b[2])==len(getattr(S,name)().n),name+': the graph has changed since its schedule'; return b,u
def used(name): return [u for u in sched(name)[1] if u not in('ACC','ACD')]
def loop(name,new):
    """two inputs: behind 1.0 and the two results comes a vector whose first word is the distance to the second input (behind the masks, if those are in memory)"""
    (II,_,T,col),_u=sched(name); g=getattr(S,name)(); two=name.endswith('x2'); A=['ACC','ACD'][:1+two]; K=used(name)
    us=K+A; rep,a,_=S.live(g,T,II); C={u:'v%d'%(31-i) for i,u in enumerate(us)}; TMP='v%d'%(31-len(us))
    R=dict(rW='r8',rS='r9',rD='r10',rA='r11',rX='r12',rB='r19',rY='r20',rE='r21',r64='r14',rL0='r0',rL1='r1',rL2='r2',rL3='r3',r4N='r4',r3N='r3',r7N='r5',r11N='r6',r15N='r7',r19N='r13',r23N='r15',r27N='r17',r8K='r18',r2N='r2',r1N='r1',rQ80='r22',rS4='r22',r6N='r23',rQ1='r22',rQ2='r23')
    reg=lambda x:C[x] if x in C else col[rep[x]]
    def text(n):
        s=n.txt
        if n.d: s=s.replace('{d}',reg(n.d))
        for i,x in enumerate(n.u): s=s.replace('{%d}'%i,reg(x))
        s=s.replace('{T}',TMP); p=int(col['P0'][1:]); s=s.replace('P1:P0','v%d:%d'%(p+1,p)).replace('P0','v%d'%p).replace('P1','v%d'%(p+1))
        for k,v in list(C.items())+list(R.items()): s=re.sub(r'\b%s\b'%k,v,s)
        assert not re.search(r'\br\d+N\b|\br[A-Z]',s),s
        return s
    L=max(T)+1; ov=max(0,L-II); pk=lambda c:[text(n) for n in g.n if T[n.id]==c]
    o=['{ allocframe(#32) }','{ memd(r29+#0)=r17:16; memd(r29+#8)=r19:18 }','{ memd(r29+#16)=r21:20; memd(r29+#24)=r23:22 }','{ r8=r0; r9=r1; r10=r2; r11=r3 }','{ r12=add(r3,##8192); r16=r4 }']
    if two: o+=['{ r19=memw(r5+#%d) }'%(128*(len(K)+(7 if getattr(g,'inmem',False) else 3))),'{ r19=add(r3,r19) }','{ r20=add(r19,##8192) }']
    o+=['{ r28=r5; r14=#64; r0=#0; r1=#1 }','{ r2=#2; r3=#3; r4=#4; r5=#7 }','{ r6=#11; r7=#15; r13=#19; r15=#23 }','{ r17=#27; r18=##8192; q3=vsetq(r14) }']
    if 'rQ80' in str([n.txt for n in g.n]): o+=['{ r22=##0x80808080 }']
    if 'rS4' in str([n.txt for n in g.n]): o+=['{ r22=##0x08040201 }','{ r23=#6 }']
    if 'rQ1' in str([n.txt for n in g.n]): o+=['{ r22=##0x01010101 }','{ r23=##0x02020202 }']
    o+=['{ %s=vmem(r28++#1) }'%C[u] for u in K]+['{ r28=add(r28,#-128) }']+['{ %s=vxor(%s,%s) }'%((C[u],)*3) for u in A]
    o+=['{ %s }'%'; '.join(pk(c)) for c in range(ov) if pk(c)]+['.p2align 5','1:']
    for c in range(ov,ov+II): o.append('{ %s }'%('; '.join(pk(c)+(pk(c-II) if c>=II else [])) or 'nop'))
    o+=['{ r16=add(r16,#-1); p0=cmp.gtu(r16,#1); if (p0.new) jump:t 1b }']+['{ vmem(r28+#%d)=%s }'%(2+i,C[u]) for i,u in enumerate(A)]+['{ r21:20=memd(r29+#16); r23:22=memd(r29+#24) }','{ r17:16=memd(r29+#0); r19:18=memd(r29+#8) }','{ dealloc_return }']
    return asm(new,o,II)
def asm(new,o,II): return '__asm__( /* %d packets a block */\n    ".text\\n"\n    ".type %s,@function\\n"\n    ".p2align 12\\n.space 32\\n"\n    "%s:\\n"\n'%(II,new,new)+''.join('    "%s\\n"\n'%l for l in o)+'    ".size %s,.-%s\\n"\n    ".previous\\n");\n'%(new,new)
