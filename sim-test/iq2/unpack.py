#!/usr/bin/env python3
"""unpack.py NAME LO HI SECONDS: the loop that unpacks a strip to signed bytes for prompt batches (sc3_fmt_bytes.inc), scheduled with ../iq3/schedb.py; b765. Writes NAME.pkl. Only the inputs' order 1.
Blocks are counted in a register, not by a hardware loop."""
import os,sys,re,pickle,multiprocessing as mp
sys.path.insert(0,os.path.dirname(os.path.abspath(__file__))); import loops as L
sys.modules['sched']=L.S; B=L._load('schedb','schedb.py'); B.CONST.update({'M33','K55','K80','T0','T1','T2','T3','T4','T5','T6','T7','M0F'}); G=L.G; B.time=L._Own
def b765(): return xxs(False)
def b768(): return xxs(True)
def xxs(S66):
    g=G(); g.t=0; g.st=[]
    for t in range(8):
        g.t=t; f=g.op('{d}=vmem(rM++m0)',[],'ld',ld=1); l,s=g.load('rW'),g.load('rW'); tb=g.lut256(l); w=list(L.weights(g,L.index(g,l,s,tb,L.eighth(g,l,s,tb) if S66 else None))); c=[None]*8
        for q in range(4): c[q]=g.op('{d}.b=vshuffe({1}.b,{0}.b)',[w[q],w[q+4]]); c[q+4]=g.op('{d}.b=vshuffo({1}.b,{0}.b)',[w[q],w[q+4]])
        B.tile_end(g,t,[B.mw(g,t,k,c[k],f) for k in range(8)])
    return g
def dense(S10):
    g=G(); g.t=0; g.st=[]; g.q=[]; g.seq2=[]
    for t in range(8):
        g.t=t; f1=g.op('{d}=vmem(rM++m0)',[],'ld',ld=1); f0=g.op('{d}=vmem(rN++m0)',[],'ld',ld=1); w=list(L.dense_weights(g,t,S10)); c=[None]*8
        for q in range(4): c[q]=g.op('{d}.b=vshuffe({1}.b,{0}.b)',[w[2*q],w[2*q+1]]); c[q+4]=g.op('{d}.b=vshuffo({1}.b,{0}.b)',[w[2*q],w[2*q+1]])
        B.tile_end(g,t,[B.mw(g,t,k,c[k],(f0,f1)[k>>2]) for k in range(8)]) # f0 lies where output 3 goes, f1 where 7 goes: each is read before
    return g
def b766(): return dense(False)
def b767(): return dense(True)
def b769(): return dense('four')
_edges,_order=B.edges,B.order_ok
def edges(g):
    P=_edges(g); return L.pred_edges(g,P)
B.edges=edges; B.order_ok=lambda g,T,II:_order(g,T,II) and L.pred_ok(g,T,II)
B.b765,B.b766,B.b767,B.b768,B.b769=b765,b766,b767,b768,b769
def emit(name,sym):
    b,u,s=pickle.load(open(L.H+'/'+name+'.pkl','rb')); L.S.SPLIT=s; o=B.emit(name,sym,b,u); n=0
    if name in('b766','b767','b769'):
        i=next(i for i,l in enumerate(o) if l.startswith('{ r8=r0;')); o.insert(i+1,'{ r14=add(r1,#384) }'); i=o.index('{ r2=#2; r3=#3; r4=#4 }'); o[i+1:i+1]=['{ r13=##0x80808080 }'] if name=='b766' else ['{ r13=##0x01010101 }','{ r6=##0x02020202 }'] if name=='b767' else []
    for i,l in enumerate(o):
        if 'loop0(1f,r2)' in l: o[i]=l.replace('loop0(1f,r2)','r15=r2'); n+=1
        for a,x in (('rQ80','r13'),('rQ1','r13'),('rQ2','r6'),('r1N','r1')): o[i]=re.sub(r'\b%s\b'%a,x,o[i])
        if l.endswith(':endloop0'): o[i]=l[:-len(':endloop0')]; o.insert(i+1,'{ r15=add(r15,#-1); p0=cmp.gtu(r15,#1); if (p0.new) jump:t 1b }'); n+=1; break
    assert n==2 and not any('endloop' in l for l in o); k=o.index('.p2align 5'); o[k]='.p2align 12\\n.space 32'; return b[0],u,o
if __name__=='__main__':
    name=sys.argv[1]; lo,hi,secs=int(sys.argv[2]),int(sys.argv[3]),float(sys.argv[4]); J=int(os.environ.get('JOBS','2'))
    with mp.get_context('fork').Pool(J) as p: r=p.map(B.work,[(s,(lo,hi),secs,name) for s in range(J)])
    ok=[x[0] for x in r if x[0]]; print(name,'fewest registers alive',min(x[1] for x in r),'available',r[0][2])
    if ok: b=min(ok,key=lambda b:b[4]); print('best: %d packets a block = %.2f a tile, length %d'%(b[0],b[0]/8,B.length(getattr(B,name)(),b[2]))); pickle.dump((b[:4],r[0][3],L.S.SPLIT),open(L.H+'/'+name+'.pkl','wb'))
