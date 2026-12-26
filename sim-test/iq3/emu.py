#!/usr/bin/env python3
# emu.py FILE.s STRIP.bin...: runs a generated loop on real packed data in numpy; helper functions for the checks below
import re,numpy as np
def b(v): return v.view(np.uint8)
def run(path,mem,args,consts_at,stop=None,trace=None):
    # mem: one flat uint8 array; args: r0..r5 as offsets into it
    R={i:0 for i in range(32)}; 
    for i,a in enumerate(args): R[i]=a
    V={i:np.zeros(128,np.uint8) for i in range(32)}; Q={}
    L=[l.strip() for l in open(path)]; L=[l for l in L if l and not l.startswith(('.','/*'))]
    pk=[]; lab={}
    for l in L:
        if l.endswith(':') and not l.startswith('{'): lab[l[:-1]]=len(pk); continue
        end=':endloop0' in l; body=l[l.index('{')+1:l.rindex('}')]; pk.append(([x.strip() for x in body.split(';') if x.strip()],end))
    pc=0; lc=0; ls=0
    def num(x): 
        x=x.strip(); return int(x.lstrip('#'),0) if x[0]=='#' else R[int(x[1:])]
    qf={} # float formats are kept as float64 beside the register
    def f32(k): return qf[k] if k in qf else V[k].view(np.float32).astype(np.float64)
    while pc<len(pk):
        ins,end=pk[pc]; W=[]; WR=[]; WF=[]; tmp={}
        for s in ins: # loads first: .tmp is seen inside the packet
            m=re.match(r'v(\d+)(\.tmp)?=vmemu?\(r(\d+)(\+\+#1|\+#\d)\)',s)
            if m:
                a=R[int(m[3])]+(0 if m[4]=='++#1' else 128*int(m[4][2:])); x=mem[a:a+128].copy(); 
                if m[2]: tmp[int(m[1])]=x
                else: W.append((int(m[1]),x))
                if m[4]=='++#1': WR.append((int(m[3]),a+128))
        g=lambda k: tmp.get(int(k),V[int(k)])
        for s in ins:
            if 'vmem' in s and s.startswith('v') and '=vmem' in s: continue
            m=re.match(r'vmem\(r(\d+)\+#0\)=v(\d+)',s)
            if m: k=int(m[2]); mem[R[int(m[1])]:R[int(m[1])]+128]=(qf[k].astype(np.float32).view(np.uint8) if k in qf else V[k]); continue
            m=re.match(r'v(\d+)\.b(\|?)=vlut32\(v(\d+)\.b,v(\d+)\.b,(#\d|r\d+)\)(:nomatch)?$',s)
            if m:
                i=g(m[3]).astype(int); t=g(m[4]).reshape(64,2); r=num(m[5]); mv=r&7; od=(r>>1)&1
                x=t[((i&31)|mv<<5)%64,od] if m[6] else np.where((i>>5)==mv,t[i%64,od],0); x=x.astype(np.uint8)
                W.append((int(m[1]),(V[int(m[1])]|x) if m[2] else x)); continue
            m=re.match(r'v(\d+)=v(and|or|xor)\(v(\d+),v(\d+)\)',s)
            if m:
                a,c=g(m[3]),g(m[4]); W.append((int(m[1]),{'and':a&c,'or':a|c,'xor':a^c}[m[2]]))
                if m[2]=='or' and int(m[3]) in qf and int(m[4]) in qf: WF.append((int(m[1]),qf[int(m[3])]+qf[int(m[4])]))
                continue
            m=re.match(r'v(\d+)=vand\(q3,v(\d+)\)',s)
            if m:
                k=int(m[2]); x=np.where(Q[3],V[k],0).astype(np.uint8); W.append((int(m[1]),x)); 
                if k in qf: WF.append((int(m[1]),np.where(Q[3][::4],qf[k],0)))
                continue
            m=re.match(r'v(\d+)\.w(\+?)=vrmpy\(v(\d+)\.b,v(\d+)\.b\)',s)
            if m:
                x=(g(m[3]).view(np.int8).astype(np.int32)*g(m[4]).view(np.int8)).reshape(32,4).sum(1).astype(np.int32)
                W.append((int(m[1]),b((V[int(m[1])].view(np.int32)+x) if m[2] else x))); continue
            m=re.match(r'v(\d+)\.(ub|uw|w)=v(lsr|asl)\(v(\d+)\.\w+,r(\d+)\)',s)
            if m:
                n=R[int(m[5])]; ty=np.uint8 if m[2]=='ub' else np.uint32; n&=7 if m[2]=='ub' else 31; a=g(m[4]).view(ty); W.append((int(m[1]),b((a>>ty(n)) if m[3]=='lsr' else (a<<ty(n))).copy())); continue
            m=re.match(r'v(\d+)\.uw=vrotr\(v(\d+)\.uw,v(\d+)\.uw\)',s)
            if m: a=g(m[2]).view(np.uint32); n=g(m[3]).view(np.uint32)&31; W.append((int(m[1]),b((a>>n)|(a<<((32-n)&31))).copy())); continue
            m=re.match(r'v(\d+)\.w\+=vmpyie\(v(\d+)\.w,v(\d+)\.h\)',s)
            if m: W.append((int(m[1]),b(V[int(m[1])].view(np.int32)+g(m[2]).view(np.int32)*g(m[3]).view(np.int16)[::2]).copy())); continue
            m=re.match(r'v(\d+)=vror\(v(\d+),r(\d+)\)',s)
            if m:
                k=int(m[2]); n=R[int(m[3])]; W.append((int(m[1]),np.roll(V[k],-n)))
                if k in qf: WF.append((int(m[1]),np.roll(qf[k],-n//4)))
                continue
            m=re.match(r'v(\d+)\.sf=v(\d+)\.w',s)
            if m: W.append((int(m[1]),b(g(m[2]).view(np.int32).astype(np.float32)).copy())); continue
            m=re.match(r'v(\d+):(\d+)\.qf32=vmpy\(v(\d+)\.hf,v(\d+)\.hf\)',s)
            if m:
                p=g(m[3]).view(np.float16).astype(float)*g(m[4]).view(np.float16); WF+=[(int(m[2]),p[::2]),(int(m[1]),p[1::2])]; W+=[(int(m[2]),V[0]*0),(int(m[1]),V[0]*0)]; continue
            m=re.match(r'v(\d+)\.qf32=v(mpy|add)\(v(\d+)\.(\w+),v(\d+)\.(\w+)\)',s)
            if m:
                z=[tmp[int(k)].view(np.float32).astype(float) if int(k) in tmp else (f32(int(k)) if t=='qf32' else V[int(k)].view(np.float32).astype(float)) for k,t in ((m[3],m[4]),(m[5],m[6]))]
                WF.append((int(m[1]),z[0]*z[1] if m[2]=='mpy' else z[0]+z[1])); W.append((int(m[1]),V[0]*0)); continue
            m=re.match(r'v(\d+)\.sf=v(\d+)\.qf32',s)
            if m: W.append((int(m[1]),b(f32(int(m[2])).astype(np.float32)).copy())); continue
            m=re.match(r'r(\d+)=add\(r(\d+),(.*)\)',s)
            if m: WR.append((int(m[1]),R[int(m[2])]+num(m[3].replace('##','#')))); continue
            m=re.match(r'r(\d+)=(#+-?\d+|r\d+)$',s)
            if m: WR.append((int(m[1]),num(m[2].replace('##','#')))); continue
            m=re.match(r'q3=vsetq\(r(\d+)\)',s)
            if m: Q[3]=np.arange(128)<R[int(m[1])]; continue
            m=re.match(r'loop0\(1f,r(\d+)\)',s)
            if m: lc=R[int(m[1])]; continue
            if s in('nop','jumpr r31'): continue
            raise SystemExit('unknown: '+s)
        for k,x in W: V[k]=x; qf.pop(k,None)
        for k,x in WF:
            qf[k]=x
        for k,x in WR: R[k]=x
        if trace: trace(pc,ins,V,qf)
        pc+=1
        if end and lc>1: lc-=1; pc=lab['1']
    return V
