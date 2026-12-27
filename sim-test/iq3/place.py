#!/usr/bin/env python3
# place.py [--check LIB.dis]: last step after gen.py, gen2.py and genb.py, for sc3_iq3_loops.inc, sc3_iq3_loops2.inc and sc3_ib_loops.inc. Running it twice changes nothing.
# WHY: on the X2 Elite's DSP the end of a long, dense hardware loop is not always carried out right (2026-12-25): sc3_iq3_762 sometimes ran on behind its return or went on one page too far, 7 crashes in
# 29,000 generated tokens, when it spanned two 4 KB pages and its last packet began on a 128-byte line; a loop in sc3_pp_hc.c did the same that morning. Moved or kept inside one page it ran clean.
#  1. the loops of single and double tokens count in a register and jump: no hardware loop;
#  2. every loop has a fixed place in a page, so that other code cannot move it.
import re,sys
D=__file__.rsplit('/sim-test/',1)[0]+'/candidate/engine/sc2/sc3_session_dsp/'
def soft(b,n):
    if 'loop0(1f,r4)' not in b: return b
    two=n.endswith('x2'); c='r18' if two else 'r16'
    def one(x,y):
        nonlocal b
        assert b.count(x)==1,(n,x,b.count(x)); b=b.replace(x,y)
    if two: one('"{ allocframe(#8) }\\n"','"{ allocframe(#16) }\\n"\n    "{ memd(r29+#8)=r19:18 }\\n"'); one('"{ r17:16=memd(r29+#0) }\\n"','"{ r17:16=memd(r29+#0); r19:18=memd(r29+#8) }\\n"')
    else: one('"%s:\\n"'%n,'"%s:\\n"\n    "{ allocframe(#8) }\\n"\n    "{ memd(r29+#0)=r17:16 }\\n"'%n); one('"{ jumpr r31 }\\n"','"{ r17:16=memd(r29+#0) }\\n"\n    "{ dealloc_return }\\n"')
    one('loop0(1f,r4)',c+'=r4'); one(' }:endloop0\\n"',' }\\n"\n    "{ %s=add(%s,#-1); p0=cmp.gtu(%s,#1); if (p0.new) jump:t 1b }\\n"'%(c,c,c)) # blocks left, this one included
    return b
def run():
    for f in ('sc3_iq3_loops.inc','sc3_iq3_loops2.inc','sc3_ib_loops.inc'):
        s=open(D+f).read(); k=0
        for m in list(re.finditer(r'"\.type (sc3_i\w+),@function\\n"',s)):
            n=m[1]; i=s.index('"%s:\\n"'%n); j=s.index('.size %s,'%n); i0=s.index(m[0]); b=s[i0:j]
            t=b if 'sc3_ib' in n else soft(b,n); t=t.replace('"%s:\\n"'%n,'"%s:\\n"'%n)
            t=re.sub(r'(@function\\n"\n    )"\.p2align 5\\n"',r'\1".p2align 12\\n.space 32\\n" /* place.py */',t,count=1); k+=t!=b; s=s.replace(b,t,1)
        open(D+f,'w').write(s); print(f,k,'functions changed')
def check(dis):
    at={}; k=st=None; bad=0
    for l in open(dis):
        m=re.match(r'([0-9a-f]+) <(\w+)>:',l)
        if m: k=m[2]; at.setdefault(k,[int(m[1],16),None,None]); continue
        m=re.match(r'\s*([0-9a-f]+):\s*(.*)',l)
        if not m or not re.match(r'sc3_i(q[23]|b)_\d',k or ''): continue
        if m[2].startswith('{'): st=int(m[1],16)
        x=re.search(r'loop0\(0x([0-9a-f]+)',l)
        if x: at[k][1]=int(x[1],16)
        if ':endloop0' in l: at[k][2]=st
    for k,(a,s,e) in sorted(at.items()):
        if not re.match(r'sc3_i(q[23]|b)_\d',k): continue
        w=a%4096!=32 or (e is not None and (s>>12!=e>>12 or e%128==0)); bad+=w
        print('%-14s at %x, %s%s'%(k,a,'counts in a register' if e is None else 'hardware loop %x to %x, last packet at line offset %d'%(s,e,e%128),'   WRONG PLACE' if w else ''))
    print('PLACES','FAIL' if bad else 'PASS'); return bad
if len(sys.argv)>2: sys.exit(1 if check(sys.argv[2]) else 0)
run()
