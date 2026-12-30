"""code_spans.py LIB.dis [CMakeCache.txt]: does every function named behind a piece in sc3_pp_code.inc lie whole in the pieces of its step? Finished library, hexagon-llvm-objdump -d. Then two faults that must be seen: a piece ten lines too short, a piece in the wrong place.
With the cache of the build only the lists that are in it: none without SC3_PP_SMALL, no one_ lists (single tokens) without SC3_QK_SWITCH, too."""
import os,re,sys
sys.argv=[sys.argv[0]]+sys.argv[1:]; H=os.path.dirname(os.path.abspath(__file__)); src=open(H+'/../../candidate/engine/sc2/sc3_session_dsp/sc3_pp_code.inc').read()
old=len(sys.argv)>2 and re.search(r'^DSP_VERSION:\w+=v(\d+)$',open(sys.argv[2]).read(),re.M); old=bool(old) and int(old[1])<81
anymodel=len(sys.argv)<3 or re.search(r'^SC3_STEPS:\w+=(1|ON|TRUE|YES)$',open(sys.argv[2]).read(),re.M); src,al=re.subn(r'SC3_ALL\((\d+), (\d+)\)',lambda m:m[1 if anymodel else 2],src); assert al and not re.search(r'SC3_ALL\(\d',src) # with the steps of any model or without
src,by=re.subn(r'SC3_BY\((\d+), (\d+)\)',lambda m:m[1+old],src); assert by and not re.search(r'SC3_BY\(\d',src) # the places of the library's chip; without a cache v81's
at={}; k=None
for l in open(sys.argv[1],errors='replace'):
    m=re.match(r'([0-9a-f]+) <(\w+)>:',l)
    if m: k=m[2]; at.setdefault(k,[]).append([int(m[1],16),0]); continue
    m=re.match(r'\s+([0-9a-f]+):\s*(.*)',l)
    if m and k and re.search(r'jumpr|dealloc_return|jump ',m[2]): at[k][-1][1]=int(m[1],16)+4
def steps(change=lambda s,i,p:p):
    out={}
    for name,body in re.findall(r'^\s+(?:static const struct sc3_code\s+)?(\w+)\[\] = (\{.*?\})(?:,|;)(?: /\*[^\n]*)?\n(?=\s+\w+\[\]|#undef)',src,re.M|re.S):
        p=[(f,int(a),int(n)) for f,a,n in re.findall(r'AT\((\w+)\), (\d+), (\d+)',body)]; w=[x for c in re.findall(r'/\*(.*?)\*/',body+src[src.index(body)+len(body):].split('\n')[0]) for x in c.split()]; out[name]=([change(name,i,q) for i,q in enumerate(p)],sorted(set(w)))
    return out
def check(S,say):
    bad=0
    for name,(p,w) in S.items():
        R=[]
        for f,a,n in p: b=at[f][0][0]//128*128+a*128; R.append((b,b+n*128)); assert n<256
        R.sort(); M=[]
        for a,b in R:
            if M and a<=M[-1][1]: M[-1][1]=max(b,M[-1][1])
            else: M.append([a,b])
        for f in w:
            if f not in at and f.endswith('4') and f[:-1] in at: f=f[:-1] # few_in4 is few_in in a library without SC3_STEPS_MULTI (BOTH in sc3_pp_gdn.c)
            if f not in at: bad+=1; say and print(name,f,'NOT IN THE LIBRARY'); continue
            ok=any(any(a<=x and y<=b for a,b in M) for x,y in at[f]); bad+=not ok
            if say and not ok: print(name,f,'%x to %x'%tuple(at[f][0]),'is NOT COVERED')
        if say: print('%s: %d pieces, %.1f KB, %d functions'%(name,len(p),sum(n for _,_,n in p)/8,len(w)))
    return bad
have=lambda s:True
if len(sys.argv)>2:
    C=dict(re.findall(r'^(SC3_\w+):\w+=(.*)$',open(sys.argv[2]).read(),re.M)); assert 'SC3_PP_SMALL' in C and 'SC3_QK_SWITCH' in C,'not the cache of a library'; on=lambda o:C.get(o,'').upper() in ('1','ON','TRUE','YES')
    if not on('SC3_PP_SMALL') or on('SC3_PP_SMALL_FIXED'): assert 'sc3_chain_run' in at,'not a disassembly of a library'; print('SPANS PASS: no lists in this build'); sys.exit(0)
    have=lambda s:on('SC3_QK_SWITCH') or not s.startswith('one_')
S=steps(); assert len(S) in (4,8) and all(p and w for p,w in S.values()),S
every=steps; steps=lambda *c:{s:v for s,v in every(*c).items() if have(s)}; S=steps(); b=check(S,True)
f1=check(steps(lambda s,i,p:(p[0],p[1],p[2]-60) if s=='ex' and i==1 else p),False); f2=check(steps(lambda s,i,p:('sc3_pph_reset',p[1]+90,p[2]) if s=='mix' else p),False)
print('faults seen:',int(f1>b)+int(f2>b),'of 2'); print('SPANS','FAIL' if b or f1<=b or f2<=b else 'PASS'); sys.exit(bool(b or f1<=b or f2<=b))
