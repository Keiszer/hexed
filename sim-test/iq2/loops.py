#!/usr/bin/env python3
"""loops.py NAME LO HI SECONDS: the modulo scheduler of ../iq3/sched.py for the IQ2 loops of one 256-weight block. Writes NAME.pkl. LO, HI: packets a block to try.
NAME: g765 (IQ2_XXS, 70 bytes), g768 (IQ2_XXS, 66), g766 (IQ2_XS, 74), g767 (IQ2_S, 82), g769 (IQ2_S, 90); with x2 at the end: two inputs. JOBS = processes (2), SPLIT = table steps with a separate OR (0), SEED = first seed.
The sums follow the plain kernels (747, 763, 764) rounding for rounding, so the results have the same bits."""
import os,sys,re,pickle,collections,random,multiprocessing as mp
H=os.path.dirname(os.path.abspath(__file__)); os.environ.setdefault('SPLIT','0')
import importlib.util as iu
def _load(n,f):
    s=iu.spec_from_file_location(n,H+'/../iq3/'+f); m=iu.module_from_spec(s); sys.modules[n]=m; s.loader.exec_module(m); return m
sys.path.append(H+'/../iq3'); S=_load('iq3sched','sched.py'); G=S.G
class _Own: # search time in the process's own seconds, so that a pause does not count
    import time as _t; time=staticmethod(_t.process_time)
S.time=_Own
S.CONST.clear(); S.CONST.update({'M0F','TA','TB','T0','T1','T2','T3','T4','T5','T6','T7','MT','M33','K55','K80','M1E','ACC','ACD'})
PTR=('rW','rA','rX','rB','rY','rS','rD','rE'); TOK=(('rA','rX','ACC'),('rB','rY','ACD'))
def edges(g): # sched.py's, for all pointers here
    df={n.d:n for n in g.n if n.d}; P=[[] for _ in g.n]; last={}
    for n in g.n:
        for x in n.u:
            if x in df: P[n.id].append((df[x].id,1 if n.cls=='alu' else 2))
        if n.acc: P[n.id].append((df[n.acc].id,1))
        for p in PTR:
            if '%s++'%p in n.txt:
                if p in last: P[n.id].append((last[p],1))
                last[p]=n.id
    for n in g.n:
        if n.cls=='sc' and n.id not in getattr(g,'step',()): P[n.id]+=[(m.id,1) for m in g.n if m is not n and m.cls!='sc' and ('%s+'%n.tied.strip('+')) in m.txt]
    last={}
    for i in getattr(g,'step',()): # after the tile's loads (the last one may share its packet), before the next tile's
        p=g.n[i].txt[:2]
        for m in g.n[last.get(p,0):i]:
            if m.cls!='sc' and '(%s+#'%p in m.txt:
                P[i].append((m.id,0))
                if p in last: P[m.id].append((last[p],1))
        if p in last: P[i].append((last[p],1))
        last[p]=i
    return pred_edges(g,P)
def pred_edges(g,P):
    for a,b in getattr(g,'seq2',()): P[b].append((a,1))
    use={}
    for q,p,c in getattr(g,'q',()): # a predicate: two packets from the product to its use; the next product into it comes after the last use
        P[c].append((p,2)); use.setdefault(q,{}).setdefault(p,[]).append(c)
    for u in use.values():
        ps=sorted(u)
        for a,b in zip(ps,ps[1:]): P[b]+=[(c,1) for c in u[a]]
    return P
def pred_ok(g,T,II):
    use={}
    for q,p,c in getattr(g,'q',()): use.setdefault(q,[]).append((p,c))
    return all(T[min(u)[0]]+II>max(T[c] for _,c in u) for u in use.values())
def order_ok(g,T,II):
    for p in PTR:
        t=[T[n.id] for n in g.n if p+'+' in n.txt or 'add(%s,'%p in n.txt]
        if t and min(t)+II<=max(t): return False
    for a in ('ACC','ACD'): # the sum: read once and written once a block, the new value before the next block's read, and never in the lead-in
        t=[T[n.id] for n in g.n if a in n.txt]
        if t and (max(t)-min(t)>II-2 or min(t)<max(T)+1-II): return False
    return pred_ok(g,T,II)
S.edges,S.order_ok=edges,order_ok
def dscale(g):
    """the 32 fp16 scales as sf. Both halves go to sf BEFORE the logic: a qf32 value has bits in its register that and, or and ror lose (v79, v81), and then the last bits differ from 747"""
    dv=g.op('{d}=vmemu(rD+#0)',[],'lut',pipes=2,ld=1); g.scalar('rD=add(rD,#64)','rD+')
    g.add('P1:P0.qf32=vmpy({0}.hf,{T}.hf); {T}.tmp=vmem(r28+#1)','P0',[dv],cls='mpy',pipes=2,mpy=2,slots=2,ld=1)
    a=g.op('{d}.sf=P0.qf32',['P0'],'sh'); b=g.op('{d}.sf=P1.qf32',['P0'],'sh'); a=g.op('{d}=vand(q3,{0})',[a]); b=g.op('{d}=vand(q3,{0})',[b]); return g.alu('vor',a,g.op('{d}=vror({0},r64)',[b],'lut'))
def mac_at(g,s,w,p,i): # input vector i of the tile; the pointer moves once a tile
    d=g.v(); g.add('{d}.w%s=vrmpy({0}.b,{T}.b); {T}.tmp=vmem(%s+#%d)'%('' if s is None else '+',p,i),d,[w],acc=s,cls='mpy',slots=2,mpy=1,ld=1); return d
def end(g,fs,tok):
    g.t=7
    for a,x,_ in tok:
        if not getattr(g,'step',None): g.scalar('%s=add(%s,#%d)'%(a,a,8*128),a)
        g.scalar('%s=add(%s,r8K)'%(x,x),x)
    ds=dscale(g)
    for f,(_,_,A) in zip(fs,tok):
        f=f[0] if f[1]=='sf' else g.op('{d}.sf={0}.qf32',[f[0]],'sh'); b=g.op('{d}.sf={0}.qf32',[g.op('{d}.qf32=vmpy({0}.sf,{1}.sf)',[f,ds],'mpy',pipes=2,mpy=2)],'sh')
        a=g.op('{d}.qf32=vadd(%s.sf,{0}.sf)'%A,[b],'sh'); g.add('%s.sf={0}.qf32'%A,None,[a],cls='sh')
def nib(g,SV,t): # nibble t of the row's word, times two
    n=g.op('{d}.w=vadd({0}.w,{0}.w)',[SV]) if t==0 else g.sh('{d}.uw=vlsr({0}.uw,r%dN)'%(4*t-1),SV)
    return mask(g,n,'M1E')
def scaled(g,ch,n): d=g.v(); g.add('{d}.w+=vmpyie({d}.w,{0}.h)',d,[n],acc=ch,cls='mpy',pipes=2,mpy=2); return d
def product(g,i,x): f=g.op('{d}.sf={0}.w',[i],'sh'); c=g.v(); g.add('{d}.qf32=vmpy({0}.sf,{T}.sf); {T}.tmp=vmem(%s++#1)'%x,c,[f],cls='mpy',pipes=2,slots=2,mpy=2,ld=1); return c
# where the plain kernels round, read from their compiled code (products that go to sf before they are added; sums that go to sf afterwards). A qf32 value keeps more bits in its register, so this decides the last bit.
ROUND={'747':({1,2,3,4},{0}),'763':({4},{2,3}),'764':({2,3},{2})}
def summed(g,fs,c,t,like): # fs: (register, type)
    P,Q=ROUND[like]; ty='qf32'
    if t in P: c=g.op('{d}.sf={0}.qf32',[c],'sh'); ty='sf'
    if fs is None:
        if 0 not in Q: c=g.op('{d}.qf32=vadd({0}.qf32,{1}.sf)',[c,g.op('{d}=vxor(MT,MT)',[])],'sh') # they start from zero
    else:
        a,b=(fs[0],fs[1]),(c,ty)
        if a[1]=='sf' and b[1]=='qf32': a,b=b,a
        c=g.op('{d}.qf32=vadd({0}.%s,{1}.%s)'%(a[1],b[1]),[a[0],b[0]],'sh')
    return (g.op('{d}.sf={0}.qf32',[c],'sh'),'sf') if t in Q else (c,'qf32')
INMEM={'M1E':4,'M33':5,'K55':6,'K80':7} # for the dense formats these masks come from memory with the instruction (behind the results, r28+#n): their loops need the registers
def mask(g,x,k): return g.op('{d}=vand({0},{T}); {T}.tmp=vmem(r28+#%d)'%INMEM[k],[x],slots=2,ld=1) if getattr(g,'inmem',False) else g.alu('vand',x,k)
def index(g,l,s,tb,s7=None): # four index bytes (tables.py); s7: what differs in s for the last one
    u0=g.alu('vxor',g.alu('vxor',l,mask(g,tb,'M33')),mask(g,s,'K55')); u1=g.alu('vxor',u0,s); v0=g.alu('vxor',u0,tb); v1=g.alu('vxor',v0,s); return u0,u1,v0,v1 if s7 is None else g.alu('vxor',v1,s7)
def eighth(g,l,s,tb): # tables2.py: what makes of a foreign bit 7 of s the eighth sign, by the parity of the signs
    p=g.alu('vxor',g.alu('vxor',s,l),tb)
    for r in ('r4N','r2N','r1N'): p=g.alu('vxor',p,g.sh('{d}.h=vasl({0}.h,%s)'%r,p)) # bit 7: parity of the byte; what comes over from the byte below never gets there
    return mask(g,p,'K80')
def weights(g,ws):
    for k,w in enumerate(ws):
        yield g.op('{d}.b=vlut32({0}.b,MT.b,rL%d):nomatch'%k,[w],'lut')
        yield g.op('{d}.b=vlut32({0}.b,MT.b,rL%d):nomatch'%k,[g.sh('{d}.ub=vlsr({0}.ub,r4N)',w)],'lut')
def g768(tok=TOK[:1]): return xxs(tok,True)
def g765(tok=TOK[:1]): return xxs(tok,False)
def xxs(tok,S66): # S66: the scale's four bits are bit 7 of the four sign bytes, byte i bit i, and the eighth sign comes from the others
    g=G(); g.t=0; SV=None if S66 else g.load('rS'); fs=[None]*len(tok)
    for t in range(8):
        g.t=t; l=g.load('rW'); s=g.load('rW'); ch=[None]*len(tok); tb=g.lut256(l); ws=index(g,l,s,tb,eighth(g,l,s,tb) if S66 else None)
        for w in weights(g,ws):
            for k,x in enumerate(tok): ch[k]=g.mac(ch[k],w,x[0])
        n=g.sh('{d}.uw=vlsr({0}.uw,r6N)',g.op('{d}.w=vrmpy({0}.ub,rS4.b)',[mask(g,s,'K80')],'mpy',mpy=1)) if S66 else nib(g,SV,t)
        for k,x in enumerate(tok): fs[k]=summed(g,fs[k],product(g,scaled(g,ch[k],n),x[1]),t,'747')
    end(g,fs,tok); return g
def g765x2(): return g765(TOK)
def g768x2(): return g768(TOK)
def lookup(g,l,ta,tb): # 256 entries, by name of the two table registers
    k0=len(g.n); d=g.lut256(l)
    for n in g.n[k0:]: n.txt=n.txt.replace('TA.b',ta+'.b').replace('TB.b',tb+'.b')
    c=[n.id for n in g.n[k0:] if n.cls[:3]=='lut'] # one chain of lookups after the other: there is one lookup a packet anyway, and unfinished chains keep registers
    if getattr(g,'chain',None) is not None: g.seq2.append((g.chain,c[0]))
    g.chain=c[-1]
    return d
def pick(g,q,mask,src,a,b): # bytes of a where src has the mask's bit, else b; one predicate register, used by one tile after the other
    p=g.add('q%d=vand({0},%s)'%(q,mask),None,[src],cls='mpy',mpy=1)
    def take(x,y): n=g.op('{d}=vmux(q%d,{0},{1})'%q,[x,y]); g.q.append((q,p.id,len(g.n)-1)); return n
    return take(a,b),take
def g766(tok=TOK[:1]): return halves(tok,False)
def g767(tok=TOK[:1]): return halves(tok,True)
def dense_weights(g,t,S10): # the weights of a tile, eight vectors
    if S10=='four': return four_weights(g,t)
    if S10: g.ex=g.load('rW') if t%4==0 else g.sh('{d}.ub=vlsr({0}.ub,r2N)',g.ex)
    l=g.load('rW'); s=g.load('rW'); s7=None
    if S10:
        a,take=pick(g,0,'rQ1',g.ex,lookup(g,l,'T2','T3'),lookup(g,l,'T0','T1')); b=take(lookup(g,l,'T6','T7'),lookup(g,l,'T4','T5')); tb,_=pick(g,1,'rQ2',g.ex,b,a)
    else:
        tb,_=pick(g,0,'rQ80',s,lookup(g,l,'T2','T3'),lookup(g,l,'T0','T1')); s7=eighth(g,l,s,tb)
    return weights(g,index(g,l,s,tb,s7))
def g769(tok=TOK[:1]): return halves(tok,'four')
def g769x2(): return g769(TOK)
def four_weights(g,t): # labels of 8 + 4 bits: the size bits are T[l] ^ D[m]; the nibbles m of two tiles share a vector
    if t%2==0: g.ex=g.load('rW'); m=g.ex # the lookup sees five bits: the fifth is masked out
    else: m=g.sh('{d}.ub=vlsr({0}.ub,r4N)',g.ex)
    if t%2==0: m=g.alu('vand',m,'M0F')
    l=g.load('rW'); s=g.load('rW'); tb=g.alu('vxor',lookup(g,l,'T0','T1'),g.op('{d}.b=vlut32({0}.b,T2.b,#0)',[m],'lut'))
    return weights(g,index(g,l,s,tb))
def halves(tok,S10):
    """IQ2_XS (766: 9-bit labels, 7 signs; the last label bit is bit 7 of s, the eighth sign the parity of the others) and IQ2_S (767: 10-bit labels, 8 signs; two label bits apart). Two scales a tile, so the sums of its halves stay apart"""
    g=G(); g.t=0; g.q=[]; g.step=[]; g.seq2=[]; g.inmem=True; S0,S1=g.load('rS'),g.load('rS'); fs=[None]*len(tok)
    for t in range(8):
        g.t=t
        w=list(dense_weights(g,t,S10)); ch=[[None]*2 for _ in tok]
        for q in range(4): # both nibbles of an index byte at once: weights q and q + 4 of every group, groups in the order 0 2 1 3
            for h in (0,1):
                c=g.op('{d}.b=vshuff%s({1}.b,{0}.b)'%'eo'[h],[w[2*q],w[2*q+1]])
                for k,x in enumerate(tok): ch[k][h]=mac_at(g,ch[k][h],c,x[0],4*h+q)
        for x in tok: g.step.append(len(g.n)); g.add('%s=add(%s,#%d)'%(x[0],x[0],1024 if t<7 else 2048),None,[],cls='sc',pipes=0) # the last one skips the other half of the block's inputs
        n=[nib(g,S0,t),nib(g,S1,t)]
        for k,x in enumerate(tok): fs[k]=summed(g,fs[k],product(g,g.op('{d}.w=vadd({0}.w,{1}.w)',[scaled(g,ch[k][0],n[0]),scaled(g,ch[k][1],n[1])]),x[1]),t,'764' if S10 else '763')
    end(g,fs,tok); return g
def g766x2(): return g766(TOK)
def g767x2(): return g767(TOK)
for _n in ('g765','g765x2','g768','g768x2','g766','g766x2','g767','g767x2','g769','g769x2'): setattr(S,_n,globals()[_n])
def settle(g,P,T,II,rng,sweeps=12):
    """Moves single steps within the range their neighbours leave them, whenever the values together live shorter: the list scheduler starts everything as early as it can, which costs registers"""
    n=len(g.n); df={m.d:m.id for m in g.n if m.d}; suc=[[] for _ in g.n]; rep={}; own=[None]*n; use={}
    for i,p in enumerate(P):
        for a,l in p: suc[a].append((i,l))
    for m in g.n:
        if m.d: rep[m.d]=rep[m.acc] if m.acc else m.d
    for m in g.n:
        if m.d and not m.acc: own[m.id]=m.d; use[m.d]=[m.id]
    touch=[set() for _ in g.n]
    for m in g.n:
        for x in m.u+([m.acc] if m.acc else []):
            if x in rep: use[rep[x]].append(m.id); touch[m.id].add(rep[x])
        if own[m.id]: touch[m.id].add(m.d)
    def res(m): perm=m.cls in('lut','luto'); lo=m.cls=='luto'; return m.slots,m.pipes,int(perm),(m.cls=='sh')+perm+lo,m.mpy,m.ld
    Q=[res(m) for m in g.n]; cap=(4,4,1,2,2,1); R=[[0]*6 for _ in range(II)]
    for i in range(n):
        for k in range(6): R[T[i]%II][k]+=Q[i][k]
    live=lambda i:sum(max(T[j] for j in use[v])-T[use[v][0]] for v in touch[i])
    key=[any(x in m.txt for x in ('rW','rA','rX','rB','rY','rS','rD','ACC','ACD','q0','q1')) for m in g.n]; ids=list(range(n)); top=max(T)
    for _ in range(sweeps):
        rng.shuffle(ids); moved=0
        for i in ids:
            lo=max([T[a]+l for a,l in P[i]]+[0]); hi=min([T[j]-l for j,l in suc[i]]+[top]); t0=T[i]
            if lo>=hi: continue
            for k in range(6): R[t0%II][k]-=Q[i][k]
            best=(live(i),0,t0); q=Q[i]
            for t in range(lo,min(hi,lo+II-1)+1):
                if t==t0: continue
                r=R[t%II]
                if any(q[k] and r[k]+q[k]>cap[k] for k in range(6)): continue
                T[i]=t; c=(live(i),rng.random(),t)
                if c<best or c[0]==best[0] and rng.random()<.3:
                    if not key[i] or order_ok(g,T,II): best=c
            T[i]=best[2]; moved+=T[i]!=t0
            for k in range(6): R[T[i]%II][k]+=q[k]
        if not moved: break
    return T
def work(q):
    seed,IIs,secs,name=q; g=getattr(S,name)(); P=edges(g); rng=random.Random(seed); clock=S.time.time; t0=clock(); best=None; near=99
    used=set(re.findall(r'\b(%s)\b'%'|'.join(S.CONST),' '.join(n.txt for n in g.n)))|(S.CONST&{x for n in g.n for x in n.u}); regs=['v%d'%i for i in range(32-len(used)-1)]; top=max(IIs); lost=0
    while clock()-t0<secs and top>=min(IIs):
        II=rng.randint(min(IIs),top) if best is None or rng.random()<.3 else rng.randint(max(min(IIs),top-4),top); T=S.try_ii(g,P,II,rng,rng.choice((2,6,10,16,24)),rng.choice((0,2,5,10,20)))
        if not T or not order_ok(g,T,II): lost+=1; continue
        cost=II+max(0,max(T)+1-II)/12.
        if best and cost>=best[4]: continue
        for _ in range(3):
            rep,a,mx=S.live(g,T,II); near=min(near,mx); col=None
            if mx<=len(regs):
                for _ in range(8):
                    col=S.color(a,II,regs,rng)
                    if col: break
            if col: best=(II,mx,T,col,cost); top=int(cost); break
            settle(g,P,T,II,rng)
    return best,near,len(regs),sorted(used)
if __name__=='__main__':
    name=sys.argv[1]; lo,hi=int(sys.argv[2]),int(sys.argv[3]); secs=float(sys.argv[4]); g=getattr(S,name)(); J=int(os.environ.get('JOBS','2')); sd=int(os.environ.get('SEED','0'))
    c=collections.Counter(n.cls for n in g.n); perm=c['lut']+c['luto']; print(name,'entries',len(g.n),'slots/tile %.1f pipes/tile %.1f permutes/tile %.2f permutes+shifts/tile %.2f loads/tile %.2f'%(sum(n.slots for n in g.n)/8,sum(n.pipes for n in g.n)/8,perm/8,(perm+c['sh']+c['luto'])/8,sum(n.ld for n in g.n)/8),flush=True)
    with mp.get_context('fork').Pool(J) as p: r=p.map(work,[(sd+i,(lo,hi),secs,name) for i in range(J)])
    ok=[x[0] for x in r if x[0]]; print('fewest registers alive seen',min(x[1] for x in r),'available',r[0][2])
    if ok:
        b=min(ok,key=lambda b:b[4]); F=H+'/'+name+os.environ.get('TAG','')+'.pkl'; old=pickle.load(open(F,'rb')) if os.path.exists(F) else None
        if old and old[0][0]+max(0,max(old[0][2])+1-old[0][0])/12.<=b[4]: print('kept the earlier schedule of %d packets'%old[0][0]); sys.exit(0) # delete the file after a change of the graph
        print('best: %d packets per block = %.2f per tile, %d alive, length %d'%(b[0],b[0]/8,b[1],max(b[2])+1)); pickle.dump((b[:4],r[0][3],S.SPLIT),open(H+'/'+name+os.environ.get('TAG','')+'.pkl','wb'))
