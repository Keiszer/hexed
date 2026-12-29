#!/usr/bin/env python3
"""scheds.py NAME TOKENS LO HI SECONDS: sched2.py for one to four tokens whose inputs come from scalar registers (sc3_iq3_scalar.inc). NAME: g750 (kernel 761) or g751 (762). Writes NAME sTOKENS.pkl.
The table of magnitudes gives weight + 64, so vrmpy(Vu.ub, Rt.b) can take it; a tile's sum starts from -64 times the sum of its inputs, which waits in memory.
Pointers: rN the copied input bytes, token k at k * NEAR; rA..rD' (one a token) the token's scales of the block, its starts 8 vectors before. SPLIT, JOBS as in sched.py; MEMC: constants that come from memory."""
import os,random,re,sys,time,collections,pickle,multiprocessing as mp
import sched2
from sched2 import N,G,live,color
SPLIT=int(os.environ.get('SPLIT','2')); sched2.SPLIT=SPLIT; NEAR=2048
MEMC=[x for x in os.environ.get('MEMC','').split(',') if x]; MEMO={'ONE':0,'M1E':1,'C28':2,'K05':3,'K50':4,'CC':5,'K10':6,'K08':7} # their places behind the constants in registers; the results come after these eight
CONST={'TA','TB','MT','CC','K10','K08','C28','K05','K50','ACC0','ACC1','ACC2','ACC3'}
PAIRS=['r21:20','r23:22','r25:24','r27:26']; PT=['rA0','rA1','rA2','rA3']
def con(g,x,c):
    if c in MEMC: return g.op('{d}=vand({0},{T}); {T}.tmp=vmem(r28+#%s)'%c,[x],slots=2,ld=1)
    return g.alu('vand',x,c)
def rot(g,x):
    if 'C28' in MEMC: return g.op('{d}.uw=vrotr({0}.uw,{T}.uw); {T}.tmp=vmem(r28+#C28)',[x],'sh',slots=2,ld=1)
    return g.sh('{d}.uw=vrotr({0}.uw,{1}.uw)',x,'C28')
def fold(g,l,h,hi): m=con(g,h,'K50' if hi else 'K05'); n=g.sh('{d}.uw=vlsr({0}.uw,r4N)' if hi else '{d}.w=vasl({0}.w,r4N)',m); return g.alu('vxor',g.alu('vxor',l,m),n)
def graph(S3,K):
    from s751 import SLOT
    SL=SLOT if S3 else [0,1,2,3]; g=G(); g.seq=collections.defaultdict(list); g.t=0; S=g.load('rS'); fs=[None]*K
    for t in range(8):
        g.t=t
        if S3 and t%2==0: h=g.load('rW')
        elif S3: h=g.sh('{d}.uw=vlsr({0}.uw,rL1)',h)
        l0,l1,s=g.load('rW'),g.load('rW'),g.load('rW'); W=[]
        for l in (l0,l1): a=g.lut256(l); l=fold(g,l,h,l is l1) if S3 else l; x=con(g,g.alu('vxor',a,l),'CC'); W+=[g.alu('vxor',l,x),g.alu('vxor',a,x)]
        SS=[s,g.sh('{d}.uw=vlsr({0}.uw,r2N)',s),g.sh('{d}.w=vasl({0}.w,r2N)',s),rot(g,s)]; m=[None]*8
        for j in (0,1):
            for q in (0,1):
                w,sg=W[2*j+q],SS[2*j+q]; lo=g.alu('vxor',w,con(g,sg,'K10')); hi=g.sh('{d}.ub=vlsr({0}.ub,r3N)',g.alu('vxor',w,con(g,sg,'K08')))
                m[4*j+SL[q]]=g.op('{d}.b=vlut32({0}.b,MT.b,rL%d):nomatch'%q,[lo],'lut'); m[4*j+SL[2+q]]=g.op('{d}.b=vlut32({0}.b,MT.b,rL%d):nomatch'%(2+q),[hi],'lut')
        ch=[]
        for k in range(K):
            v=g.op('{d}=vmem(%s+#%d)'%(PT[k],t-8),[],'ld',ld=1)
            for i in range(4):
                p='s%d_%d_%d'%(k,t,i); g.add('{d}=memd(rN+#%d)'%(k*NEAR+32*t+8*i),p,[],cls='sld',pipes=0)
                for e in (0,1): d=g.v(); g.add('{d}.w+=vrmpy({0}.ub,{1%s}.b)'%'LH'[e],d,[m[2*i+e],p],acc=v,cls='mpy',mpy=1); v=d
            ch.append(v)
        n=S if t==0 else rot(g,S) if t==7 else g.sh('{d}.uw=vlsr({0}.uw,r%dN)'%(4*t),S)
        n=g.op('{d}=vand({0},{T}); {T}.tmp=vmem(r28+#M1E)',[n],slots=2,ld=1)
        for k in range(K):
            d=g.v(); g.add('{d}.w+=vmpyie({d}.w,{0}.h)',d,[n],acc=ch[k],cls='mpy',pipes=2,mpy=2)
            f=g.op('{d}.sf={0}.w',[d],'sh'); c=g.v(); g.add('{d}.qf32=vmpy({0}.sf,{T}.sf); {T}.tmp=vmem(%s+#%d)'%(PT[k],t),c,[f],cls='mpy',pipes=2,slots=2,mpy=2,ld=1)
            fs[k]=c if fs[k] is None else g.op('{d}.qf32=vadd({0}.qf32,{1}.qf32)',[fs[k],c],'sh')
    g.t=7
    for p,s in [(PT[k],'rST') for k in range(K)]+[('rN','#256')]: g.scalar('%s=add(%s,%s)'%(p,p,s),p)
    dv=g.op('{d}=vmemu(rD+#0)',[],'lut',pipes=2,ld=1); g.scalar('rD=add(rD,#64)','rD')
    g.add('P1:P0.qf32=vmpy({0}.hf,{T}.hf); {T}.tmp=vmem(r28+#ONE)','P0',[dv],cls='mpy',pipes=2,mpy=2,slots=2,ld=1)
    a=g.op('{d}=vand(q3,P0)',['P0']); b=g.op('{d}=vand(q3,P1)',['P0']); ds=g.alu('vor',a,g.op('{d}=vror({0},r64)',[b],'lut'))
    for k in range(K): b=g.op('{d}.qf32=vmpy({0}.qf32,{1}.qf32)',[fs[k],ds],'mpy',pipes=2,mpy=2); g.add('ACC%d.qf32=vadd(ACC%d.qf32,{0}.qf32)'%(k,k),None,[b],cls='sh')
    return g
POINT=['rW','rS','rD','rN']+PT
uses=lambda n,p: re.search(r'\(%s(\+|,)'%p,n.txt) is not None
def edges(g):
    df={n.d:n for n in g.n if n.d}; P=[[] for _ in g.n]
    for n in g.n:
        for x in n.u:
            if x in df: P[n.id].append((df[x].id,2 if df[x].cls=='sld' else 1 if n.cls=='alu' else 2))
        if n.acc: P[n.id].append((df[n.acc].id,1))
    last={}
    for n in g.n:
        for p in ('rW','rS'):
            if p+'++' in n.txt:
                if p in last: P[n.id].append((last[p],1))
                last[p]=n.id
    for n in g.n:
        if n.cls=='sc': P[n.id]+=[(m.id,0) for m in g.n if m is not n and m.cls!='sc' and uses(m,n.tied)] # the same packet still reads the old address
    return P
def order_ok(g,T,II):
    for p in POINT:
        t=[T[n.id] for n in g.n if uses(n,p)]
        if t and min(t)+II<=max(t): return False
    return True
def try_ii(g,P,II,rng,slack,noise):
    n=len(g.n); S=[[] for _ in g.n]; deg=[len(p) for p in P]
    for i,p in enumerate(P):
        for a,l in p: S[a].append((i,l))
    h=[0]*n
    for i in range(n-1,-1,-1): h[i]=max([h[j]+l for j,l in S[i]]+[0])
    step=II/8.; rel=[max(0,int(g.n[i].rel*step-slack)) for i in range(n)]; est=rel[:]
    dl=[g.n[i].rel*step+64-h[i]+rng.uniform(0,noise)+(4 if g.n[i].cls=='sld' or g.n[i].cls=='ld' and '-' in g.n[i].txt else 0) for i in range(n)]
    R=[[0]*8 for _ in range(II)] # slots, pipes, perm, shift, mpy, vector loads, memory, scalar pairs begun
    T=[-1]*n; ready=[i for i in range(n) if deg[i]==0]; c=0; left=n
    need={}; prev=None; pairs=0; left_of={} # a scalar pair is loaded when the weights for its first product are under way and the pair before it in the sum is loaded
    for i in range(n):
        if g.n[i].cls!='sld': continue
        q=S[i][0][0]; need[i]=[a for a,_ in P[q] if g.n[a].cls not in('sld','mpy')]+([prev[0]] if prev and prev[1]==g.n[i].d.rsplit('_',1)[0] else []); prev=(i,g.n[i].d.rsplit('_',1)[0]); left_of[i]=2
    while left:
        if c>2*II-2: return None
        r=R[c%II]
        for i in sorted((i for i in ready if est[i]<=c),key=lambda i:dl[i]):
            m=g.n[i]; perm=m.cls in('lut','luto'); sh=m.cls=='sh'; lo=m.cls=='luto'
            mem=2 if 'vmemu' in m.txt else m.ld+(m.cls in('sld','sc')) # an unaligned load leaves no room for another, nor for a pointer's change
            if r[0]+m.slots>4 or r[1]+m.pipes>4 or r[2]+perm>1 or r[3]+sh+perm+lo>2 or r[4]+m.mpy>2 or r[5]+m.ld>1 or r[6]+mem>2: continue
            if m.cls=='sld' and (pairs>=len(PAIRS) or any(T[a]<0 for a in need[i])): continue
            r[0]+=m.slots; r[1]+=m.pipes; r[2]+=perm; r[3]+=sh+perm+lo; r[4]+=m.mpy; r[5]+=m.ld; r[6]+=mem
            T[i]=c; ready.remove(i); left-=1; pairs+=m.cls=='sld'
            for a,_ in P[i]:
                if a in left_of and m.cls=='mpy': left_of[a]-=1; pairs-=left_of[a]==0
            for j,l in S[i]:
                est[j]=max(est[j],c+l); deg[j]-=1
                if deg[j]==0: ready.append(j)
        c+=1
    return T
def split(a): return {k:v for k,v in a.items() if k[0]!='s'},{k:v for k,v in a.items() if k[0]=='s'}
def alive(g,T,II):
    rep,a,_=live(g,T,II); v,s=split(a); out=[]
    for x in (v,s):
        use=[0]*II; bad=0
        for b,e in x.values():
            bad|=e-b>=II
            for c in range(b,e): use[c%II]+=1
        out.append(99 if bad else max(use))
    return rep,v,s,out[0],out[1]
def work(q):
    seed,lo,hi,secs,name,K=q; g=graph(name=='g751',K); P=edges(g); rng=random.Random(seed); t0=time.time(); best=None; near=99; tries=[0,0,0]
    used=set(re.findall(r'\b(%s)\b'%'|'.join(CONST),' '.join(re.sub(r'r28\+#\w+','',n.txt) for n in g.n)))|(CONST&{x for n in g.n for x in n.u}); regs=['v%d'%i for i in range(32-len(used)-1)]; top=hi
    while time.time()-t0<secs:
        II=rng.randint(lo,top); T=try_ii(g,P,II,rng,rng.choice((0,2,4,6,10,16,24)),rng.choice((0,2,5,10,20))); tries[0]+=1
        if not T or not order_ok(g,T,II): continue
        tries[1]+=1; cost=II+max(0,max(T)+1-II)/8. # the lead-in is paid once a strip of 8 blocks
        if best and cost>=best[5]: continue
        rep,v,s,mx,ms=alive(g,T,II)
        if ms<=len(PAIRS) and mx<=len(regs):
            for _ in range(8):
                col=color(v,II,regs,rng); cs=color(s,II,PAIRS,rng)
                if col and cs: best=(II,mx,T,col,cs,cost); top=int(cost); break
            if top<lo: break
        near=min(near,mx)
    return best,near,len(regs),sorted(used),tries
if __name__=='__main__':
    name,K=sys.argv[1],int(sys.argv[2]); lo,hi=int(sys.argv[3]),int(sys.argv[4]); secs=float(sys.argv[5]); g=graph(name=='g751',K); J=int(os.environ.get('JOBS','4'))
    print(name,K,'entries',len(g.n),'packets a tile at least: slots %.1f pipes %.1f perm+shift %.1f'%(sum(n.slots for n in g.n)/32,sum(n.pipes for n in g.n)/32,sum({'lut':1,'luto':2,'sh':1}.get(n.cls,0) for n in g.n)/16))
    with mp.Pool(J) as p: r=p.map(work,[(s,lo,hi,secs,name,K) for s in range(J)])
    ok=[x[0] for x in r if x[0]]; print('fewest registers alive seen',min(x[1] for x in r),'available',r[0][2],'tries, whole, ',[sum(x[4][i] for x in r) for i in (0,1)])
    if ok: b=min(ok,key=lambda b:b[5]); print('best: %d packets a block = %.2f a tile, %d alive, length %d'%(b[0],b[0]/8,b[1],max(b[2])+1)); pickle.dump((b[:5],r[0][3],SPLIT,MEMC),open('%ss%d.pkl'%(name,K),'wb'))
