#!/usr/bin/env python3
"""emu2.py [NEW [OLD]] (769 767): the generated loops of two kernels of one format, run packet by packet in numpy on the same random blocks; one input, two inputs, signed bytes. The results must have the same bits.
A packet reads the registers as they were before it (.tmp and .new excepted). IEEE values are rounded to 32 bits, qf32 values keep 53. OLD is the control: it has run on the NPU. Then one changed bit in every part of a strip, which must show.
Not a simulator: no stalls, no check of what a packet may hold (the assembler does that). Needs gcc for the host's packer, SDK as in ../chip/env.sh; or PACKLIB, that packer made on another machine with --lib FILE."""
import sys,os,re,ctypes,subprocess,tempfile
H=os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0,H); 
if sys.argv[1:2]!=['--lib']: import numpy as np,tables as t,tables2 as t2,tables3 as t3,emit,unpack
D=H+'/../../candidate/engine/sc2/'
def host():
    if os.environ.get('PACKLIB'): return ctypes.CDLL(os.environ['PACKLIB']) # made elsewhere: --lib FILE
    d=sys.argv[2]+'.d' if sys.argv[1:2]==['--lib'] else tempfile.mkdtemp(); os.makedirs(d,exist_ok=True); sdk=os.environ['SDK']; G=os.path.dirname(sdk)+'/src-b12977/ggml'; open(d+'/p.c','w').write('#define main loader_main\n#include "sc3_quasar_main.c"\n#undef main\nvoid pack1(int m,const uint8_t*q,uint64_t k,uint8_t*s,uint64_t nb,uint64_t b,uint32_t j){iq2_pack((uint32_t)m,q,k,s,nb,b,j);}\nvoid row1(int ty,const uint8_t*q,float*y,int64_t n){ggml_row((uint32_t)ty,q,y,n);}\n')
    subprocess.run(['gcc','-O1','-w','-shared','-fPIC','-I',G+'/include','-I',G+'/src','-I',D,'-o',d+'/p.so',d+'/p.c',D+'sc3_repack.c',D+'sc2_loader.c',H+'/../../m2/ggml_stubs.c',G+'/src/ggml-quants.c','-lm','-lpthread'],check=True)
    if sys.argv[1:2]==['--lib']: os.replace(d+'/p.so',sys.argv[2]); return
    L=ctypes.CDLL(d+'/p.so'); subprocess.run(['rm','-rf',d]); return L
if sys.argv[1:2]==['--lib']: host(); sys.exit(0)
U8=np.uint8; b=lambda v:np.ascontiguousarray(v).view(U8).copy()
def code(f,n):
    s=open(D+'sc3_session_dsp/'+f).read(); i=s.index('"%s:\\n"'%n); o=[]; lab=0
    for l in re.findall(r'"(.*?)\\n"',s[i:s.index('.size %s'%n,i)]):
        if l=='1:': lab=len(o)
        if l[0]=='{': o.append([x.strip() for x in l.strip('{} ').split(';') if x.strip()])
    return o,lab
def num(x,R): x=x.lstrip('#'); return R[int(x[1:])] if x[0]=='r' else int(x,0)
def one(s):
    for i,(p,_) in enumerate(OPS):
        m=p.fullmatch(s)
        if m: return i,m.groups()
    raise SystemExit('unknown instruction: '+s)
class M: pass
def sf(m,k): return m.V[k].view(np.float32).astype(float) if k not in m.tmp else m.tmp[k].view(np.float32).astype(float)
def fl(m,k,ty): return m.qf[k] if ty=='qf32' else sf(m,k)
def r32(x): return b(np.asarray(x).astype(np.float32))
def g(m,k): k=int(k); return m.tmp[k] if k in m.tmp else m.V[k]
def o_lut(m,d,acc,i,tb,r,nm):
    i=g(m,i).astype(int); T=g(m,tb).reshape(64,2); r=num(r,m.R)&7; od=r>>1&1; x=T[(i&31)|(r&1)<<5,od] if nm else np.where((i>>5)==r,T[(i&31)|(r&1)<<5,od],0); m.W[int(d)]=(m.V[int(d)]|x if acc else x).astype(U8)
def o_log(m,d,o,x,y): x,y=g(m,x),g(m,y); m.W[int(d)]={'and':x&y,'or':x|y,'xor':x^y}[o]
def o_rm(m,d,acc,x,y): v=(g(m,x).view(np.int8).astype(np.int32)*g(m,y).view(np.int8)).reshape(32,4).sum(1).astype(np.int32); m.W[int(d)]=b(m.V[int(d)].view(np.int32)+v if acc else v)
def o_sh(m,d,ty,x,_,r): a=g(m,x).view({'ub':U8,'uw':np.uint32}[ty]); m.W[int(d)]=b(a>>a.dtype.type(m.R[int(r)]&(7 if ty=='ub' else 31)))
def o_shuf(m,d,o,x,y): x,y=g(m,x),g(m,y); r=np.empty(128,U8); k=o=='o'; r[0::2]=y[k::2]; r[1::2]=x[k::2]; m.W[int(d)]=r
def o_bh(m,hi,lo,x,y): p=g(m,x).view(np.int8).astype(np.int16)*g(m,y).view(np.int8); m.W[int(lo)]=b(p[0::2]); m.W[int(hi)]=b(p[1::2])
def o_asr(m,d,x,y,r):
    n=m.R[int(r)]&7; z=np.empty(128,np.int8); q=lambda v:np.clip((g(m,v).view(np.int16).astype(np.int32)+((1<<n)>>1))>>n,-128,127); z[0::2]=q(y); z[1::2]=q(x); m.W[int(d)]=b(z)
def o_ld(m,d,tmp,un,a,post,off,mr):
    a=int(a); at=m.R[a]+(0 if post else int(off or 0)*128); assert un or at%128==0; x=m.mem[at:at+128].copy(); assert len(x)==128
    if tmp: m.tmp[int(d)]=x
    else: m.W[int(d)]=x
    if post: m.WR[a]=m.R[a]+(m.m0 if mr else int(off)*128)
def o_hf(m,hi,lo,x,y): p=g(m,x).view(np.float16).astype(float)*g(m,y).view(np.float16); m.F[int(lo)]=p[0::2].copy(); m.F[int(hi)]=p[1::2].copy()
def o_qf(m,d,o,x,tx,y,ty): x,y=fl(m,int(x),tx),fl(m,int(y),ty); m.F[int(d)]=x*y if o=='mpy' else x+y
def o_mux(m,d,q,x,y): m.W[int(d)]=np.where(m.Q[int(q)],g(m,x),g(m,y)).astype(U8)
def setr(m,d,v): m.WR[int(d)]=v
def o_st(m,a,off,v,new): m.S.append((m.R[int(a)]+128*int(off),int(v),bool(new)))
OPS=[(re.compile(p),f) for p,f in (
 (r'v(\d+)(\.tmp)?=vmem(u?)\(r(\d+)(\+\+)?\+?(?:#(\d+)|(m0))\)',o_ld),(r'v(\d+)\.b(\|?)=vlut32\(v(\d+)\.b,v(\d+)\.b,(#\d|r\d+)\)(:nomatch)?',o_lut),
 (r'v(\d+)=vand\(q3,v(\d+)\)',lambda m,d,x:m.W.__setitem__(int(d),np.where(m.Q[3],g(m,x),0).astype(U8))),(r'v(\d+)=v(and|or|xor)\(v(\d+),v(\d+)\)',o_log),
 (r'v(\d+)\.w(\+?)=vrmpy\(v(\d+)\.b,v(\d+)\.b\)',o_rm),(r'v(\d+)\.(ub|uw)=vlsr\(v(\d+)\.(ub|uw),r(\d+)\)',o_sh),(r'v(\d+)\.b=vshuff(e|o)\(v(\d+)\.b,v(\d+)\.b\)',o_shuf),
 (r'v(\d+):(\d+)\.h=vmpy\(v(\d+)\.b,v(\d+)\.b\)',o_bh),(r'v(\d+)\.b=vasr\(v(\d+)\.h,v(\d+)\.h,r(\d+)\):rnd:sat',o_asr),(r'v(\d+):(\d+)\.qf32=vmpy\(v(\d+)\.hf,v(\d+)\.hf\)',o_hf),
 (r'v(\d+)\.qf32=v(mpy|add)\(v(\d+)\.(\w+),v(\d+)\.(\w+)\)',o_qf),(r'v(\d+)\.sf=v(\d+)\.qf32',lambda m,d,x:m.W.__setitem__(int(d),r32(m.qf[int(x)]))),
 (r'v(\d+)\.sf=v(\d+)\.w',lambda m,d,x:m.W.__setitem__(int(d),r32(g(m,x).view(np.int32)))),(r'v(\d+)\.w=vadd\(v(\d+)\.w,v(\d+)\.w\)',lambda m,d,x,y:m.W.__setitem__(int(d),b(g(m,x).view(np.int32)+g(m,y).view(np.int32)))),
 (r'v(\d+)\.w\+=vmpyie\(v(\d+)\.w,v(\d+)\.h\)',lambda m,d,x,y:m.W.__setitem__(int(d),b(m.V[int(d)].view(np.int32)+g(m,x).view(np.int32)*g(m,y).view(np.int16)[0::2]))),
 (r'v(\d+)=vror\(v(\d+),r(\d+)\)',lambda m,d,x,r:m.W.__setitem__(int(d),np.roll(g(m,x),-(m.R[int(r)]&127)))),(r'v(\d+)=vmux\(q(\d),v(\d+),v(\d+)\)',o_mux),
 (r'q(\d)=vand\(v(\d+),r(\d+)\)',lambda m,q,x,r:m.WQ.__setitem__(int(q),(g(m,x)&np.tile(np.array([m.R[int(r)]&0xffffffff],np.uint32).view(U8),32))!=0)),(r'q3=vsetq\(r(\d+)\)',lambda m,r:m.WQ.__setitem__(3,np.arange(128)<m.R[int(r)])),
 (r'vmem\(r(\d+)\+#(\d+)\)=v(\d+)(\.new)?',o_st),(r'r(\d+)=add\(r(\d+),((?:##?-?\w+)|r\d+)\)',lambda m,d,x,y:setr(m,d,m.R[int(x)]+num(y,m.R))),
 (r'r(\d+)=(##?-?\w+|r\d+)',lambda m,d,x:setr(m,d,num(x,m.R))),(r'r(\d+)=memw\(r(\d+)\+#(\d+)\)',lambda m,d,x,o:setr(m,d,int(m.mem[m.R[int(x)]+int(o):][:4].view(np.int32)[0]))),
 (r'm0=r(\d+)',lambda m,x:setattr(m,'m0n',m.R[int(x)])),(r'p0=cmp\.gtu\(r(\d+),#(\d+)\)',lambda m,x,n:setattr(m,'p',m.R[int(x)]>int(n))),(r'if \(p0\.new\) jump:t 1b',lambda m:setattr(m,'jump',1)),
 (r'allocframe\(#\d+\)|dealloc_return|jumpr r31|nop|memd\(.*?\)=r\d+:\d+|r\d+:\d+=memd\(.*?\)',lambda m:None))]
def run(prog,mem,args):
    pk,lab=prog; pk=[sorted((one(s) for s in p),key=lambda x:x[0]!=0) for p in pk]; m=M(); m.mem=mem; m.R=[0]*32; m.R[:len(args)]=args; m.V=[np.zeros(128,U8) for _ in range(32)]; m.qf={}; m.Q={}; m.m0=0; pc=0; n=0
    while pc<len(pk):
        m.W,m.WR,m.F,m.WQ,m.S,m.tmp,m.jump,m.p,m.m0n={},{},{},{},[],{},0,0,None
        for i,a in pk[pc]: OPS[i][1](m,*a)
        for at,v,new in m.S: assert at%128==0; m.mem[at:at+128]=m.W[v] if new else r32(m.qf[v]) if v in m.qf else m.V[v]
        for k,x in m.W.items(): m.V[k]=x; m.qf.pop(k,None)
        for k,x in m.F.items(): m.qf[k]=x; m.V[k]=np.full(128,0xEE,U8) # its bits must not be used
        m.Q.update(m.WQ)
        for k,x in m.WR.items(): m.R[k]=x
        if m.m0n is not None: m.m0=m.m0n
        n+=1; pc=lab if m.jump and m.p else pc+1
    return n
K={766:(t2.xs,296,74),767:(t2.s,328,82),769:(t3.K,360,82)}
def const(m,u):
    k=K[m][0]; seg=np.array(k.seg,U8); f=dict(MT=np.array(k.mt,np.int8).view(U8),M33=0x33,K55=0x55,K80=0x80,K01=1,M0F=0x0F,M1E=np.tile(np.array([0x1E],np.uint32).view(U8),32)); f.update({'T%d'%i:seg[128*i:128*i+128] for i in range(len(seg)//128)})
    return [np.full(128,f[x],U8) if isinstance(f[x],int) else f[x] for x in u]
def go(L,m,kind,q,nb,A,X,flip=None):
    tb,bb=K[m][1:]; z=nb*8*tb; s=np.zeros(z,U8)
    for j in range(32):
        for k in range(nb): L.pack1(m,q.ctypes.data_as(ctypes.c_void_p),ctypes.c_uint64(j*nb+k),s.ctypes.data_as(ctypes.c_void_p),ctypes.c_uint64(nb),ctypes.c_uint64(k),ctypes.c_uint32(j))
    if flip: s[flip[0]]^=1<<flip[1]
    wv={766:16,767:18,769:20}[m]; pad=lambda v:np.concatenate([v,np.zeros(-len(v)%4096+4096,U8)])
    if kind=='bytes':
        u=unpack.emit('b%d'%m,'x')[1]; c=np.concatenate(const(m,u)+[np.zeros(256,U8)]); o=X.copy(); P=[pad(s),pad(o),pad(c)]; at=np.cumsum([0]+[len(p) for p in P]); mem=np.concatenate(P+[np.zeros(65536,U8)]); n=run(code('sc3_iq2_bytes.inc','sc3_ib_%d'%m),mem,[0,int(at[1]),nb,int(at[2]),6]); return np.concatenate([mem[at[1]:at[1]+len(o)],mem[at[2]+128*len(u):][:128]]),n
    x2=kind=='two'; name='g%d'%m+('x2' if x2 else ''); u=emit.used(name); k=len(u); c=np.zeros((k+9,128),U8); c[:k]=const(m,u); c[k]=np.full(64,0x3C00,np.uint16).view(U8); c[k+3:k+7]=const(m,('M1E','M33','K55','K80')); n0=len(A)//2
    c[k+7]=np.full(32,n0,np.int32).view(U8); P=[pad(s),pad(A),c.reshape(-1)]; at=np.cumsum([0]+[len(p) for p in P]); mem=np.concatenate(P+[np.zeros(65536,U8)]); n=run(code('sc3_iq2_loops2.inc' if x2 else 'sc3_iq2_loops.inc','sc3_iq2_%d'%m+('x2' if x2 else '')),mem,[0,nb*wv*128,nb*(wv+2)*128,int(at[1]),nb,int(at[2])]); o=int(at[2])+128*(k+1); return mem[o:o+128*(1+x2)].copy(),n
def truth(L,ty,bb,q,nb,A): # the sum over ggml's own weights, with the input's place in A for every column; and the sum of the sizes
    y=np.zeros((32,nb*256),np.float32); P=ctypes.c_void_p
    for j in range(32): L.row1(ty,q[j*nb*bb:].ctypes.data_as(P),y[j].ctypes.data_as(P),ctypes.c_int64(nb*256))
    c=np.arange(nb*256); B,T,G,k=c//256,c%256//32,c%32//8,c%8; a=A.reshape(-1,72,128); o=np.zeros(32); m=np.zeros(32)
    for j in range(32): x=a[B,8*T+4*(G//2)+k%4,4*j+2*(G%2)+k//4].view(np.int8)*a[B,64+T].view(np.float32)[:,j].astype(float)*y[j]*8; o[j]=x.sum(); m[j]=abs(x).sum()
    return o,m
def main():
    new,old=[int(x) for x in (sys.argv[1:]+['769','767'][len(sys.argv)-1:])[:2]]; L=host(); r=np.random.default_rng(3); bad=0; bb=K[new][2]
    for nb in (1,2,5,8):
        q=r.integers(0,256,32*nb*bb,U8).reshape(-1,bb).copy(); q[:,:2]=(0x1400+r.integers(0,900,len(q))).astype(np.uint16).reshape(-1,1).view(U8); q=q.reshape(-1); A=r.integers(0,256,2*nb*72*128,U8).reshape(2*nb,72,128); A[:,:64]=np.clip(A[:,:64].view(np.int8),-127,127).view(U8); A[:,64:]=r.uniform(.3,3,(2*nb,8,32)).astype(np.float32).view(U8).reshape(2*nb,8,128); A=A.reshape(-1)
        X=np.zeros((nb*8,16,128),U8); X[:,(3,7)]=r.integers(20,127,(nb*8,2,128)).astype(U8); X=X.reshape(-1)
        for kind in ('one','two','bytes'):
            a,na=go(L,old,kind,q,nb,A,X); c,nc=go(L,new,kind,q,nb,A,X); same=np.array_equal(a,c); bad+=not same; v=a.view(np.float32) if kind!='bytes' else a[:-128]
            print('%d blocks, %-5s: %d and %d %s; %d and %d packets; values from %.3g to %.3g'%(nb,kind,old,new,'the same bits' if same else 'DIFFERENT',na,nc,v.min(),v.max())); bad+=len(set(v.tolist()))<8
            if kind=='one': o,mm=truth(L,{74:17,82:22}[bb],bb,q,nb,A); e=float((abs(c.view(np.float32)-o)/mm).max()); bad+=e>1e-6; print('   against ggml\'s weights: worst error %.1e of the sum of all sizes'%e)
            if nb==2:
                w=2*{766:16,767:18,769:20}[new]*128
                for what,at,bit in (('shared label bits',0,1),('label',131,1),('sign',260,3))+((('scale',w+3,5),('float',w+513,2)) if kind!='bytes' else ()): # the bytes get their factors from outside
                    c2=go(L,new,kind,q,nb,A,X,(at,bit))[0]; hit=not np.array_equal(a,c2); bad+=not hit; print('   one bit changed, %s: %s'%(what,'shows' if hit else 'NOT SEEN'))
    print('FAIL' if bad else 'PASS'); return bad
if __name__=='__main__': sys.exit(main()!=0)
