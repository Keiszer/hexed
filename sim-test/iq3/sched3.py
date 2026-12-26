#!/usr/bin/env python3
# sched3.py: sched2.py for three tokens (made from it). Modulo scheduler for one 256-column block of a compact IQ3 kernel. A node = one packet entry (a multiply and its .tmp load are one node).
SPLIT=0
import os,random,sys,time,collections,multiprocessing as mp
SPLIT=int(os.environ.get('SPLIT','0'))
TOK=(('rA','rX'),('rB','rY'),('rC','rZ'))
class N:
    __slots__='txt d u acc cls pipes slots mpy ld rel id tied'.split()
    def __init__(s,txt,d=None,u=(),acc=None,cls='alu',pipes=1,slots=1,mpy=0,ld=0,rel=0): s.txt,s.d,s.u,s.acc,s.cls,s.pipes,s.slots,s.mpy,s.ld,s.rel=txt,d,list(u),acc,cls,pipes,slots,mpy,ld,rel
class G:
    def __init__(g): g.n=[]; g.k=0; g.order=[]
    def v(g): g.k+=1; return 'x%d'%g.k
    def add(g,*a,**k): n=N(*a,**k); n.id=len(g.n); n.rel=g.t; g.n.append(n); return n
    def op(g,txt,u,cls='alu',**k): d=g.v(); g.add(txt,d,u,cls=cls,**k); return d
    def alu(g,o,a,b): return g.op('{d}=%s({0},{1})'%o,[a,b])
    def sh(g,txt,a,*r): return g.op(txt,[a]+list(r),'sh')
    def load(g,p): return g.op('{d}=vmem(%s++#1)'%p,[],'ld',ld=1)
    def mac(g,s,w,p):
        if s is None: d=g.v(); g.add('{d}.w=vrmpy({0}.b,{T}.b); {T}.tmp=vmem(%s++#1)'%p,d,[w],cls='mpy',slots=2,mpy=1,ld=1); return d
        d=g.v(); g.add('{d}.w+=vrmpy({0}.b,{T}.b); {T}.tmp=vmem(%s++#1)'%p,d,[w],acc=s,cls='mpy',slots=2,mpy=1,ld=1); return d
    def lut256(g,l):
        d=g.v(); g.add('{d}.b=vlut32({0}.b,TA.b,#0)',d,[l],cls='lut')
        for k in range(1,8):
            if k<=SPLIT: d=g.alu('vor',d,g.op('{d}.b=vlut32({0}.b,%s.b,#%d)'%('TA' if k<4 else 'TB',k),[l],'lut')); continue
            e=g.v(); g.add('{d}.b|=vlut32({0}.b,%s.b,#%d)'%('TA' if k<4 else 'TB',k),e,[l],acc=d,cls='luto',pipes=2); d=e
        return d
    def scalar(g,txt,after,mpy=0): n=g.add(txt,None,[],cls='sc',pipes=0,mpy=mpy); n.tied=after
    def block_end(g): # pointers skip the other half of the input block
        for a,x in TOK: g.scalar('%s=add(%s,#%d)'%(a,a,8*128),a); g.scalar('%s=add(%s,r8K)'%(x,x),x)
    def dscale(g): # 32 fp16 scales, halves interleaved
        dv=g.op('{d}=vmemu(rD+#0)',[],'lut',pipes=2,ld=1); g.scalar('rD=add(rD,#64)','rD+')
        g.add('P1:P0.qf32=vmpy({0}.hf,{T}.hf); {T}.tmp=vmem(r28+#1)','P0',[dv],cls='mpy',pipes=2,mpy=2,slots=2,ld=1)
        a=g.op('{d}=vand(q3,P0)',['P0']); b=g.op('{d}=vand(q3,P1)',['P0']); return g.alu('vor',a,g.op('{d}=vror({0},r64)',[b],'lut'))
def memc(g,x,k): return g.op('{d}=vand({0},{T}); {T}.tmp=vmem(rM+#%d)'%k,[x],slots=2,ld=1) # a constant that stays in memory: 0 CC, 1 K05, 2 K50. IQ3_S has no registers left for them with three tokens
def fold(g,l,h,hi): # the extra bits flip visible label bits: b8 bits 0 and 4, b9 bits 2 and 6
    m=memc(g,h,2 if hi else 1); n=g.sh('{d}.uw=vlsr({0}.uw,r4N)' if hi else '{d}.w=vasl({0}.w,r4N)',m); return g.alu('vxor',g.alu('vxor',l,m),n)
def rot(g,x,mem): # rotate by 28; IQ3_S has no register left for the count
    return g.op('{d}.uw=vrotr({0}.uw,{T}.uw); {T}.tmp=vmem(r28+#5)',[x],'sh',slots=2,ld=1) if mem else g.sh('{d}.uw=vrotr({0}.uw,{1}.uw)',x,'C28')
def g751(): return g750(True)
def g750(S3=False):
    from s751 import SLOT
    SL=SLOT if S3 else [0,1,2,3]
    g=G(); g.seq=collections.defaultdict(list); g.t=0
    S=g.load('rS'); D=g.load_d=None
    fs=[None]*3
    for t in range(8):
        g.t=t
        if S3 and t%2==0: h=g.load('rW')
        elif S3: h=g.sh('{d}.uw=vlsr({0}.uw,rL1)',h)
        l0,l1,s=g.load('rW'),g.load('rW'),g.load('rW'); ch=[None]*3
        W=[]
        for l in (l0,l1): a=g.lut256(l); l=fold(g,l,h,l is l1) if S3 else l; x=memc(g,g.alu('vxor',a,l),0) if S3 else g.alu('vand',g.alu('vxor',a,l),'CC'); W+=[g.alu('vxor',l,x),g.alu('vxor',a,x)]
        SS=[s,g.sh('{d}.uw=vlsr({0}.uw,r2N)',s),g.sh('{d}.w=vasl({0}.w,r2N)',s),rot(g,s,S3)]
        for j in (0,1):
            m=[None]*4
            for q in (0,1):
                w,sg=W[2*j+q],SS[2*j+q]
                lo=g.alu('vxor',w,g.alu('vand',sg,'K10')); hi=g.sh('{d}.ub=vlsr({0}.ub,r3N)',g.alu('vxor',w,g.alu('vand',sg,'K08')))
                m[SL[q]]=g.op('{d}.b=vlut32({0}.b,MT.b,rL%d):nomatch'%q,[lo],'lut'); m[SL[2+q]]=g.op('{d}.b=vlut32({0}.b,MT.b,rL%d):nomatch'%(2+q),[hi],'lut')
            for y in m:
                for k in (0,1,2): ch[k]=g.mac(ch[k],y,TOK[k][0])
        n=S if t==0 else rot(g,S,S3) if t==7 else g.sh('{d}.uw=vlsr({0}.uw,r%dN)'%(4*t),S)
        n=g.op('{d}=vand({0},{T}); {T}.tmp=vmem(r28+#4)',[n],slots=2,ld=1)
        for k in (0,1,2):
            d=g.v(); g.add('{d}.w+=vmpyie({d}.w,{0}.h)',d,[n],acc=ch[k],cls='mpy',pipes=2,mpy=2)
            f=g.op('{d}.sf={0}.w',[d],'sh'); c=g.v(); g.add('{d}.qf32=vmpy({0}.sf,{T}.sf); {T}.tmp=vmem(%s++#1)'%TOK[k][1],c,[f],cls='mpy',pipes=2,slots=2,mpy=2,ld=1)
            fs[k]=c if fs[k] is None else g.op('{d}.qf32=vadd({0}.qf32,{1}.qf32)',[fs[k],c],'sh')
    g.t=7
    g.block_end()
    ds=g.dscale()
    for k in (0,1,2):
        b=g.op('{d}.qf32=vmpy({0}.qf32,{1}.qf32)',[fs[k],ds],'mpy',pipes=2,mpy=2)
        # the three sums stay in memory, as single precision: there are no registers left for them, and they are needed once a block
        a=g.op('{d}.qf32=vadd({0}.qf32,{T}.sf); {T}.tmp=vmem(r28+#%d)'%(2,3,6)[k],[b],'sh',slots=2,ld=1); c=g.op('{d}.sf={0}.qf32',[a],'sh'); g.add('vmem(r28+#%d)={0}'%(2,3,6)[k],None,[c],cls='st',pipes=0,ld=1)
    return g
CONST={'TA','TB','MT','CC','K10','K08','C28','M1E','K05','K50'}
def edges(g):
    df={n.d:n for n in g.n if n.d}; P=[[] for _ in g.n]
    for n in g.n:
        for x in n.u:
            if x in df: P[n.id].append((df[x].id,1 if n.cls=='alu' else 2))
        if n.acc: P[n.id].append((df[n.acc].id,1))
    last={} # loads through one pointer keep their order
    for n in g.n:
        for p in ('rW','rA','rX','rB','rY','rC','rZ','rS'):
            if '%s++'%p in n.txt:
                if p in last: P[n.id].append((last[p],1))
                last[p]=n.id
    for n in g.n:
        if n.cls=='sc': P[n.id]+=[(m.id,1) for m in g.n if m is not n and m.cls!='sc' and ('%s+'%n.tied.strip('+')) in m.txt]
    return P
def order_ok(g,T,II): # a pointer's first use in the next block comes after its last change in this one
    for p in ('rW','rA','rX','rB','rY','rC','rZ','rS','rD'):
        t=[T[n.id] for n in g.n if p+'+' in n.txt or 'add(%s,'%p in n.txt]
        if t and min(t)+II<=max(t): return False
    return True
def try_ii(g,P,II,rng,slack,noise):
    n=len(g.n); S=[[] for _ in g.n]; deg=[len(p) for p in P]
    for i,p in enumerate(P):
        for a,l in p: S[a].append((i,l))
    h=[0]*n
    for i in range(n-1,-1,-1): h[i]=max([h[j]+l for j,l in S[i]]+[0])
    step=II/8.; rel=[max(0,int(g.n[i].rel*step-slack)) for i in range(n)]; est=rel[:]
    dl=[g.n[i].rel*step+64-h[i]+rng.uniform(0,noise) for i in range(n)]
    R=[[0,0,0,0,0,0,0] for _ in range(II)] # slots, pipes, perm, shift, luto, mpy, ld
    T=[-1]*n; ready=[i for i in range(n) if deg[i]==0]; c=0; left=n
    while left:
        if c>2*II-2: return None
        r=R[c%II]
        for i in sorted((i for i in ready if est[i]<=c),key=lambda i:dl[i]):
            m=g.n[i]; perm=m.cls in('lut','luto'); sh=m.cls=='sh'; lo=m.cls=='luto'
            if r[0]+m.slots>4 or r[1]+m.pipes>4 or r[2]+perm>1 or r[3]+sh+perm+lo>2 or r[5]+m.mpy>2 or r[6]+m.ld>1: continue
            r[0]+=m.slots; r[1]+=m.pipes; r[2]+=perm; r[3]+=sh+perm+lo; r[4]+=lo; r[5]+=m.mpy; r[6]+=m.ld
            T[i]=c; ready.remove(i); left-=1
            for j,l in S[i]:
                est[j]=max(est[j],c+l); deg[j]-=1
                if deg[j]==0: ready.append(j)
        c+=1
    return T
def live(g,T,II):
    rep={}; 
    for n in g.n:
        if n.d: rep[n.d]=rep[n.acc] if n.acc else n.d
    a={}
    for n in g.n:
        if n.d and not n.acc: a[n.d]=[T[n.id],T[n.id]]
    for n in g.n:
        for x in n.u+([n.acc] if n.acc else []):
            if x in rep: a[rep[x]][1]=max(a[rep[x]][1],T[n.id])
    use=[0]*II
    for k,(s,e) in a.items():
        if e-s>=II: return rep,a,99
        for c in range(s,e): use[c%II]+=1
    return rep,a,max(use)
def color(a,II,regs,rng):
    # circular arcs: cut where the fewest are alive, those first, then by start
    use=[0]*II
    for s,e in a.values():
        for c in range(s,e): use[c%II]+=1
    cut=min(range(II),key=lambda c:use[c]); busy={r:set() for r in regs}; out={}
    if 'P0' in a: 
        s,e=a['P0']; out['P0']=regs[0]; o={c%II for c in range(s,max(e,s+1))}; busy[regs[0]]|=o; busy[regs[1]]|=o
    items=sorted((k for k in a if k!='P0'),key=lambda k:((0,) if any(c%II==cut for c in range(*a[k])) else (1,(a[k][0]-cut)%II)))
    for k in items:
        o={c%II for c in range(*a[k])}; f=[r for r in regs if not busy[r]&o]
        if not f: return None
        r=min(f,key=lambda r:min(((a[k][0]-c)%II for c in busy[r]),default=II)) if rng.random()<.9 else rng.choice(f)
        busy[r]|=o; out[k]=r
    return out
def work(q):
    seed,IIs,secs,name=q; g=globals()[name](); P=edges(g); rng=random.Random(seed); t0=time.time(); best=None; near=99; nregs=32-len(CONST&set(sum([n.u for n in g.n],[]))|{'x'})
    import re
    used=set(re.findall(r'\b(%s)\b'%'|'.join(CONST),' '.join(n.txt for n in g.n)))|(CONST&{x for n in g.n for x in n.u}); regs=['v%d'%i for i in range(32-len(used)-1)] # one register is kept for .tmp loads
    top=max(IIs)
    while time.time()-t0<secs:
        II=rng.randint(min(IIs),top); T=try_ii(g,P,II,rng,rng.choice((2,6,10,16,24)),rng.choice((0,2,5,10,20)))
        if not T or not order_ok(g,T,II): continue
        cost=II+max(0,max(T)+1-II)/12. # the lead-in is paid once per strip, here of 12 blocks
        if best and cost>=best[4]: continue
        rep,a,mx=live(g,T,II)
        if mx<=len(regs):
            for _ in range(6):
                col=color(a,II,regs,rng)
                if col: best=(II,mx,T,col,cost); top=int(cost); break
            if top<min(IIs): break
        near=min(near,mx)
    return best,near,len(regs),sorted(used)
if __name__=='__main__':
    name=sys.argv[1]; lo,hi=int(sys.argv[2]),int(sys.argv[3]); secs=float(sys.argv[4]); g=globals()[name]()
    print(name,'entries',len(g.n),'slots/tile %.1f pipes/tile %.1f lookups %d'%(sum(n.slots for n in g.n)/8,sum(n.pipes for n in g.n)/8,sum(n.cls[:3]=='lut' for n in g.n)))
    with mp.Pool(int(os.environ.get('JOBS','6'))) as p: r=p.map(work,[(s,(lo,hi),secs,name) for s in range(int(os.environ.get('JOBS','6')))])
    ok=[x[0] for x in r if x[0]]; print('fewest registers alive seen',min(x[1] for x in r),'available',r[0][2])
    if ok:
        b=min(ok,key=lambda b:b[4]); print('best: %d packets per block = %.2f per tile, %d alive, length %d'%(b[0],b[0]/8,b[1],max(b[2])+1))
        import pickle; pickle.dump((b[:4],r[0][3]),open(name+'x3.pkl','wb'))
