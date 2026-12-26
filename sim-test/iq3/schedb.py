#!/usr/bin/env python3
"""schedb.py NAME LO HI SECONDS: the loops that unpack weights to signed bytes (sc3_fmt_bytes.inc), for one block of 8 tiles; made from sched.py.
NAME: b750 (kernel 761), b751 (762), b740, b740t (740, inputs in order 1), b646, b646t, b753, b753t, b756, b756t (Q6_K), b752, b752t (Q5_K: also a number to add for every tile and output, in vector 3).
A product and its rounding are one node over three packets: P = vmpy(codes.b, factors.b); two packets later W = vasr(P):rnd:sat with its store. SUM += W, the output's sum,
follows two packets later or any time after, as a product and an add: a product that adds to a register waits a packet for it (sim-test/lat). P and SUM are fixed registers. The factors of a tile (four equal bytes an output): 740 works them out here from the block's stored scale numbers and one vector of factors as halves (rF), since loads and
stores in VTCM are what costs on the DSP; the others find them in vector 7 of the tile's place in the output (for 761 and 762 the registers do not suffice). Constants needed once or twice a block come from memory with the instruction.
SPLIT as in sched.py."""
import os,random,re,sys,time,pickle,multiprocessing as mp
import sched
from sched import G,N,fold
CONST={'TA','TB','MT','CC','K10','K08','C28','K05','K50','K0C','K30','K01','KFC','KC0','K0N'}
MEM=['CT0','CT1','CT2','CT3','KFF'] # in memory, behind the ones in registers: CTn: vdelta, byte n of a word to all four
MW='P1:P0.h=vmpy({0}.b,{1}.b)|{d}.b=vasr(P1.h,P0.h,rSH):rnd:sat; vmem(%s+#%d)={d}.new'
def mw(g,t,k,m,f): d=g.v(); n=g.add(MW%(('rO','rQ')[t&1],k),d,[m,f],cls='mw',pipes=2,mpy=2); q=g.op('{d}.w=vrmpy({0}.b,K01.b)',[d],'mpy',mpy=1); g.add('SUM.w=vadd(SUM.w,{0}.w)',None,[q]); return n.id
def tile_end(g,t,ids): n=g.add('%s=add(%s,r4K)'%((('rO','rQ')[t&1],)*2),None,[],cls='sc',pipes=0); g.st.append((t,ids,n.id))
def mem(g,txt,u,k,cls='alu',**kw): return g.op(txt.replace('{M}','{T}')+'; {T}.tmp=vmem(r28+#%s)'%k,u,cls,slots=2,ld=1,**kw) # {M}: the constant k
def spread(g,h,q): return mem(g,'{d}=vdelta({0},{M})',[h],'CT%d'%q,'lut')
def times(g,f,x): return g.op('{d}.h=vmpy({0}.h,{1}.h):<<1:rnd:sat',[f,x],'mpy',pipes=2,mpy=2)
def factors740(g,j,f): # stored numbers j: 4 signed bytes a word, for halves n = 4 j + i of tiles, byte order 0 2 1 3
    x=g.load('rS'); a=times(g,f,mem(g,'{d}=vand({0},{M})',[x],'KFF')); b=times(g,f,g.sh('{d}.h=vasl({0}.h,r8N)',x)); h=g.op('{d}.b=vshuffe({0}.b,{1}.b)',[a,b]); return [spread(g,h,q) for q in (0,2,1,3)]
def b740(turn=False):
    g=G(); g.t=0; g.st=[]
    for t in range(8):
        g.t=t; F=g.load('rF') if t==0 else F; H=factors740(g,t>>1,F) if t%2==0 else H; f=H[2*(t&1):2*(t&1)+2]; p,q,r=g.load('rW'),g.load('rW'),g.load('rW')
        D=g.alu('vor',g.alu('vor',g.sh('{d}.ub=vlsr({0}.ub,r6N)',p),g.alu('vand',g.sh('{d}.ub=vlsr({0}.ub,r4N)',q),'K0C')),g.alu('vand',g.sh('{d}.ub=vlsr({0}.ub,r2N)',r),'K30'))
        c=[p,q,r,D]+[g.sh('{d}.ub=vlsr({0}.ub,r3N)',x) for x in (p,q,r,D)]; finish(g,t,c,f,turn)
    return g
def b740t(): return b740(True)
def b646t(): return b646(True)
def b646(turn=False):
    g=G(); g.t=0; g.st=[]
    for t in range(8):
        g.t=t; f=g.op('{d}=vmem(rM++m0)',[],'ld',ld=1); w=[g.load('rW') for _ in range(4)]; c=[]
        for x in w: c+=[x,g.sh('{d}.ub=vlsr({0}.ub,r4N)',x)]
        finish(g,t,c,[f,f],turn)
    return g
def b756(turn=False): # 6-bit numbers in the upper bits of bytes, as they are stored; two groups lie in the lower bits of the six others
    g=G(); g.t=0; g.st=[]
    for t in range(8):
        g.t=t; F=g.load('rF') if t==0 else F; H=factors740(g,t>>1,F) if t%2==0 else H; w=[g.load('rW') for _ in range(6)]; c=[g.alu('vand',x,'KFC') for x in w]
        for h in (0,3): c.append(g.alu('vor',g.alu('vor',g.alu('vand',g.sh('{d}.h=vasl({0}.h,r2N)',w[h]),'K0C'),g.alu('vand',g.sh('{d}.h=vasl({0}.h,r4N)',w[h+1]),'K30')),g.alu('vand',g.sh('{d}.h=vasl({0}.h,r6N)',w[h+2]),'KC0')))
        if turn: c=turned(g,c)
        tile_end(g,t,[mw(g,t,k,c[k],H[2*(t&1)+(k>>2)]) for k in range(8)])
    return g
def b756t(): return b756(True)
def b752(turn=False): # nibbles and a plane of fifth bits: number - 16
    g=G(); g.t=0; g.st=[]
    for t in range(8):
        g.t=t; f=g.op('{d}=vmem(rM++m0)',[],'ld',ld=1); a=g.op('{d}=vmem(rN++m0)',[],'ld',ld=1); w=[g.load('rW') for _ in range(5)]; c=[]
        for k in range(8):
            p=2*(k&3)+(k>>2); x=g.sh('{d}.ub=vlsr({0}.ub,r4N)',w[p>>1]) if p&1 else g.alu('vand',w[p>>1],'K0N'); y=g.v()
            g.add('q0=vand({0},rB%d)|{d}|=vand(!q0,rNEG)'%p,y,[w[4]],acc=x,cls='qa',mpy=1); c.append(y)
        if turn: c=turned(g,c)
        ids=[]
        for k in range(8):
            d=g.v(); g.add('P1:P0.h=vmpy({0}.b,{1}.b)|{d}.b=vasr(P1.h,P0.h,rSH):rnd:sat',d,[c[k],f],cls='mw',pipes=2,mpy=2); e=g.v(); n=g.add('{d}.b=vadd({0}.b,{1}.b):sat; vmem(%s+#%d)={d}.new'%(('rO','rQ')[t&1],k),e,[d,a],cls='st',slots=2); ids.append(n.id)
            q=g.op('{d}.w=vrmpy({0}.b,K01.b)',[e],'mpy',mpy=1); g.add('SUM.w=vadd(SUM.w,{0}.w)',None,[q])
        tile_end(g,t,ids)
    return g
def b752t(): return b752(True)
def b753(turn=False): # bytes already, one factor a tile; the codes need no table
    g=G(); g.t=0; g.st=[]
    for t in range(8):
        g.t=t; f=g.op('{d}=vmem(rM++m0)',[],'ld',ld=1); w=[g.load('rW') for _ in range(8)]; c=[w[(k>>2)+2*(k&3)] for k in range(8)]
        if turn: c=turned(g,c)
        tile_end(g,t,[mw(g,t,k,c[k],f) for k in range(8)])
    return g
def b753t(): return b753(True)
def turned(g,c): # 4 x 4 bytes, each half
    o=[]
    for h in (0,4): a=c[h:h+4]; e=lambda op,x,y,s:g.op('{d}.%s=%s({1}.%s,{0}.%s)'%(s,op,s,s),[x,y]); u=[e('vshuffe',a[0],a[1],'b'),e('vshuffo',a[0],a[1],'b'),e('vshuffe',a[2],a[3],'b'),e('vshuffo',a[2],a[3],'b')]; o+=[e('vshuffe',u[0],u[2],'h'),e('vshuffe',u[1],u[3],'h'),e('vshuffo',u[0],u[2],'h'),e('vshuffo',u[1],u[3],'h')]
    return o
def finish(g,t,c,f,turn): # codes with anything in the bits above, through a table that ignores those
    if turn: c=turned(g,c)
    tile_end(g,t,[mw(g,t,k,g.op('{d}.b=vlut32({0}.b,MT.b,rL0):nomatch',[c[k]],'lut'),f[k>>2]) for k in range(8)])
def b750(): return graph(False)
def b751(): return graph(True)
def graph(S3):
    from s751 import SLOT
    SL=SLOT if S3 else [0,1,2,3]; g=G(); g.t=0; g.st=[]
    for t in range(8):
        g.t=t
        f=g.op('{d}=vmem(rM++m0)',[],'ld',ld=1)
        if S3 and t%2==0: h=g.load('rW')
        elif S3: h=g.sh('{d}.uw=vlsr({0}.uw,rL1)',h)
        l0,l1,s=g.load('rW'),g.load('rW'),g.load('rW'); W=[]
        for l in (l0,l1): a=g.lut256(l); l=fold(g,l,h,l is l1) if S3 else l; x=g.alu('vand',g.alu('vxor',a,l),'CC'); W+=[g.alu('vxor',l,x),g.alu('vxor',a,x)]
        SS=[s,g.sh('{d}.uw=vlsr({0}.uw,r2N)',s),g.sh('{d}.w=vasl({0}.w,r2N)',s),g.sh('{d}.uw=vrotr({0}.uw,{1}.uw)',s,'C28')]; ids=[]
        for j in (0,1):
            for q in (0,1):
                w,sg=W[2*j+q],SS[2*j+q]
                lo=g.alu('vxor',w,g.alu('vand',sg,'K10')); hi=g.sh('{d}.ub=vlsr({0}.ub,r3N)',g.alu('vxor',w,g.alu('vand',sg,'K08')))
                for k,y,r in ((SL[q],lo,q),(SL[2+q],hi,2+q)):
                    m=g.op('{d}.b=vlut32({0}.b,MT.b,rL%d):nomatch'%r,[y],'lut')
                    ids.append(mw(g,t,4*j+k,m,f))
        tile_end(g,t,ids)
    return g
def edges(g):
    df={n.d:n for n in g.n if n.d}; P=[[] for _ in g.n]
    for n in g.n:
        for x in n.u:
            if x in df: P[n.id].append((df[x].id,(3 if n.cls in('alu','st') else 4) if df[x].cls in('mw','qa') else 1 if df[x].cls=='ld' or n.cls=='alu' and df[x].cls=='alu' else 1 if n.cls=='alu' else 2))
        if n.acc: P[n.id].append((df[n.acc].id,1 if n.cls!='qa' else 0))
    last={}
    for n in g.n:
        for p in ('rW','rM','rN','rS','rF'):
            if p+'++' in n.txt:
                if p in last: P[n.id].append((last[p],1))
                last[p]=n.id
    for t,ids,a in g.st:
        for i in ids:
            z=2 if g.n[i].cls=='mw' else 0; P[a].append((i,z)) # the add may share the packet of the last store, which reads the old pointer
            if t>1: P[i].append((g.st[t-2][2],1-z))
    return P
def length(g,T): return max(T[n.id]+(3 if n.cls in('mw','qa') else 1) for n in g.n)
def order_ok(g,T,II):
    if max(0,length(g,T)-II)>min(T[n.id]+2*(n.cls=='mw') for n in g.n if '=vmem' not in n.txt and 'vmem(r' in n.txt and '.new' in n.txt): return False # nothing is written ahead of the last block
    for p in ('rW','rM','rN','rS','rF'):
        t=[T[n.id] for n in g.n if p+'++' in n.txt]
        if t and min(t)+II<=max(t): return False
    return all(min(T[i]+2*(g.n[i].cls=='mw') for i in g.st[t][1])+II>T[g.st[t+6][2]] for t in (0,1))
def try_ii(g,P,II,rng,slack,noise):
    n=len(g.n); S=[[] for _ in g.n]; deg=[len(p) for p in P]
    for i,p in enumerate(P):
        for a,l in p: S[a].append((i,l))
    h=[0]*n; topo=[]; d=deg[:]; q=[i for i in range(n) if not d[i]]
    while q:
        i=q.pop(); topo.append(i)
        for j,_ in S[i]:
            d[j]-=1
            if not d[j]: q.append(j)
    for i in reversed(topo): h[i]=max([h[j]+l for j,l in S[i]]+[2 if g.n[i].cls in('mw','qa') else 0])
    step=II/8.; est=[max(0,int(g.n[i].rel*step-slack)) for i in range(n)]; dl=[g.n[i].rel*step+64-h[i]+rng.uniform(0,noise) for i in range(n)]
    R=[[0]*10 for _ in range(II)] # slots, pipes, perm, shift class, stores, mpy, loads, pair busy, sums, q0 busy
    T=[-1]*n; ready=[i for i in range(n) if deg[i]==0]; c=0; left=n
    while left:
        if c>2*II-4: return None
        r=R[c%II]; r1=R[(c+1)%II]; r2=R[(c+2)%II]
        for i in sorted((i for i in ready if est[i]<=c),key=lambda i:dl[i]):
            m=g.n[i]; perm=m.cls in('lut','luto'); sh=m.cls=='sh'; lo=m.cls=='luto'
            if r[0]+m.slots>4 or r[1]+m.pipes>4 or r[2]+perm>1 or r[3]+sh+perm+lo>2 or r[5]+m.mpy>2 or r[6]+m.ld>1: continue
            su='SUM' in m.txt
            if su and r[8] or m.cls=='st' and r[4]: continue
            if m.cls=='qa':
                if r[9] or r1[9] or r2[0]+1>4 or r2[1]+1>4 or r2[5]+1>2: continue
                r[9]=r1[9]=1; r2[0]+=1; r2[1]+=1; r2[5]+=1
            if m.cls=='mw':
                W=1+('vmem' in m.txt)
                if r[7] or r1[7] or r2[0]+W>4 or r2[1]+1>4 or r2[3]+1>2 or W>1 and r2[4]: continue
                r[7]=r1[7]=1; r2[0]+=W; r2[1]+=1; r2[3]+=1; r2[4]+=W>1
            r[0]+=m.slots; r[1]+=m.pipes; r[2]+=perm; r[3]+=sh+perm+lo; r[5]+=m.mpy; r[6]+=m.ld; r[8]+=su; r[4]+=m.cls=='st'
            T[i]=c; ready.remove(i); left-=1
            for j,l in S[i]:
                est[j]=max(est[j],c+l); deg[j]-=1
                if deg[j]==0: ready.append(j)
        c+=1
    return T
def live(g,T,II): # a value: from the packet that writes it to its last reader; results of mw and qa come two packets after the node starts, qa changes its register then
    df={n.d:n for n in g.n if n.d}; rep={}; a={}
    for n in g.n:
        if n.d: rep[n.d]=rep[n.acc] if n.acc else n.d
    for n in g.n:
        w=T[n.id]+2*(n.cls in('mw','qa'))
        if n.d and not n.acc: a[n.d]=[w,w]
    for n in g.n:
        w=T[n.id]+2*(n.cls in('mw','qa'))
        for x in n.u:
            if x in rep: a[rep[x]][1]=max(a[rep[x]][1],T[n.id])
        if n.acc: a[rep[n.acc]][1]=max(a[rep[n.acc]][1],w)
    use=[0]*II
    for k,(s,e) in a.items():
        if e-s>=II: return rep,a,99
        for c in range(s,e): use[c%II]+=1
    return rep,a,max(use)
def used_of(g): return sorted(set(re.findall(r'\b(%s)\b'%'|'.join(CONST),' '.join(n.txt for n in g.n)))|(CONST&{x for n in g.n for x in n.u}))
def work(q):
    seed,(lo,hi),secs,name=q; g=globals()[name](); P=edges(g); rng=random.Random(seed); t0=time.time(); best=None; near=99; used=used_of(g); regs=['v%d'%i for i in range(4,32-len(used))]; top=hi # v0, v1: the pair, v2: SUM, v3: constants from memory
    while time.time()-t0<secs and top>=lo:
        II=rng.randint(lo,top); T=try_ii(g,P,II,rng,rng.choice((2,6,10,16,24)),rng.choice((0,2,5,10,20)))
        if not T or not order_ok(g,T,II): continue
        cost=II+max(0,length(g,T)-II)/8.
        if best and cost>=best[4]: continue
        rep,a,mx=live(g,T,II); near=min(near,mx)
        if mx<=len(regs):
            for _ in range(6):
                col=sched.color(a,II,regs,rng)
                if col: best=(II,mx,T,col,cost); top=min(top,int(cost)); break
    return best,near,len(regs),used
def emit(name,sym,b,used):
    g=globals()[name](); II,_,T,col=b; M=MEM if any('r28+#' in n.txt for n in g.n) else []; rep,a,_=live(g,T,II); C={u:'v%d'%(31-i) for i,u in enumerate(used)}
    R=dict({'rB%d'%k:'r%d'%(16+k) for k in range(8)},rNEG='r7',rW='r8',rO='r9',rQ='r10',rM='r11',rN='r14',rS='r6',rF='r7',r8N='r0',r6N='r13',r4K='r12',rSH='r5',rL0='r0',rL1='r1',rL2='r2',rL3='r3',r2N='r2',r3N='r3',r4N='r4',P0='v0',P1='v1',SUM='v2'); at={}
    reg=lambda x:C[x] if x in C else col[rep[x]]
    for n in g.n:
        s=n.txt
        if n.d: s=s.replace('{d}',reg(n.d))
        for i,x in enumerate(n.u): s=s.replace('{%d}'%i,reg(x))
        s=s.replace('P1:P0','v1:0').replace('{T}','v3')
        for k,m in enumerate(M): s=s.replace('r28+#%s)'%m,'r28+#%d)'%k)
        for k,v in list(C.items())+list(R.items()): s=re.sub(r'\b%s\b'%k,v,s)
        for i,part in enumerate(re.split(r'\|(?!=)',s) if n.cls in('mw','qa') else [s]): at.setdefault(T[n.id]+2*i,[]).append(part)
    ov=max(0,max(at)+1-II); o=['.text','.type %s,@function'%sym,'.p2align 5','%s:'%sym,'{ r8=r0; r9=r1; r10=add(r1,#2048); r11=add(r1,#896) }','{ r12=##4096; r6=#2048 }','{ r28=r3; m0=r6; r5=r4 }','{ r6=memw(r3+#%d); r7=memw(r3+#%d); loop0(1f,r2) }'%(128*(len(used)+len(M)+1),128*(len(used)+len(M)+1)+4),'{ r0=#8; r1=#1; r13=#6 }','{ r2=#2; r3=#3; r4=#4 }','{ v2=vxor(v2,v2) }']
    if 'b752' in name: o=o[:4]+['{ r14=add(r1,#384); allocframe(#32) }','{ memd(r29+#0)=r17:16; memd(r29+#8)=r19:18 }','{ memd(r29+#16)=r21:20; memd(r29+#24)=r23:22 }']+o[4:]+['{ r7=##0xF0F0F0F0 }']+['{ r%d=##0x%08X }'%(16+k,0x01010101<<k) for k in range(8)]
    o+=['{ %s=vmem(r28++#1) }'%C[u] for u in used]+['{ %s }'%'; '.join(at[c]) for c in range(ov) if c in at]+['.p2align 5','1:']
    for c in range(ov,ov+II): p=at.get(c,[])+(at.get(c-II,[]) if c>=II else []); o.append('{ %s }%s'%('; '.join(p) or 'nop',':endloop0' if c==ov+II-1 else ''))
    return o+['{ r28=add(r28,#%d) }'%(128*len(M)),'{ vmem(r28+#0)=v2 }']+(['{ r17:16=memd(r29+#0); r19:18=memd(r29+#8) }','{ r21:20=memd(r29+#16); r23:22=memd(r29+#24) }','{ dealloc_return }'] if 'b752' in name else ['{ jumpr r31 }'])+['.size %s,.-%s'%(sym,sym)]
if __name__=='__main__':
    name=sys.argv[1]; lo,hi,secs=int(sys.argv[2]),int(sys.argv[3]),float(sys.argv[4]); g=globals()[name](); J=int(os.environ.get('JOBS','3')); q=lambda f:sum(f(n) for n in g.n)/8
    print(name,'slots a tile %.1f, pipes %.1f, lookups %.1f, shift class half %.1f'%(q(lambda n:n.slots)+16,q(lambda n:n.pipes)+8,q(lambda n:n.cls[:3]=='lut'),(q(lambda n:(n.cls=='sh')+(n.cls[:3]=='lut')+(n.cls=='luto'))+8)/2))
    with mp.Pool(J) as p: r=p.map(work,[(s,(lo,hi),secs,name) for s in range(J)])
    ok=[x[0] for x in r if x[0]]; print('fewest registers alive',min(x[1] for x in r),'available',r[0][2])
    if ok: b=min(ok,key=lambda b:b[4]); print('best: %d packets a block = %.2f a tile, length %d'%(b[0],b[0]/8,length(g,b[2]))); pickle.dump((b[:4],r[0][3],sched.SPLIT),open(name+os.environ.get('TAG','')+'.pkl','wb'))
