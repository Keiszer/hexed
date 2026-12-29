#!/usr/bin/env python3
"""accorder.py FILE...: packets and accumulator-order stalls of the scheduled vector loops (label 1: to its jump) in a .inc file.
Hexagon v79 HVX manual (80-N2040-61, "Avoiding accumulator stalls"): an instruction with three vector sources that accumulates (vrmpy, vlut32 |=, vmpyie with a vector) stalls unless the packet
directly before it wrote its accumulator. early: a multiply, shift or table input written by the packet directly before."""
import re,sys
def loops(t):
    name,L,on=None,[],False
    for l in t.split('\n'):
        m=re.match(r'\s*"(.*)"\s*\)?;?\s*$',l)
        if not m: continue
        x=m[1].replace('\\n','').strip(); f=re.match(r'\.type (\w+),@function',x)
        if f: name,on=f[1],False
        elif re.match(r'\d+:$',x): L,on=[],True
        elif on and x.startswith('{'):
            L.append(x)
            if re.search(r'jump\S* *\d+b|endloop0',x): on=False; yield name,L
def ins(p): return [i.strip() for i in p.strip('{} ').replace('}:endloop0','').split(';') if i.strip()]
def dest(i):
    m=re.match(r'v(\d+)(?::(\d+))?(?:\.\w+)? *[|+&^]?=',i)
    if not m or '.tmp' in i.split('=')[0]: return set()
    return {int(m[1]),int(m[2])} if m[2] else {int(m[1])}
def look(P):
    D=[set().union(*[dest(i) for i in ins(p)]) if ins(p) else set() for p in P]; bad=[0]*3; tot=[0]*3; early=0; stalled=set()
    for k,p in enumerate(P):
        for i in ins(p):
            m=re.match(r'v(\d+)\.\w+ *([|+])= *(vlut32|vrmpy|vmpyie)\((.*)\)',i)
            src=[int(x) for x in re.findall(r'v(\d+)',i.split('=',1)[1])] if '=' in i else []
            if m and len(src)>=2:
                c=('vlut32','vrmpy','vmpyie').index(m[3]); tot[c]+=1
                if int(m[1]) not in D[k-1]: bad[c]+=1; stalled.add(k)
            if re.search(r'vlut32|vrmpy|vmpy|vasl|vlsr|vror',i) and any(s in D[k-1] for s in src if s!=24): early+=1
    return tot,bad,len(stalled),early
if __name__=='__main__':
    print('%-22s %8s   %-18s %-18s %10s %6s'%('loop','packets','three-source: all','out of order','in packets','early'))
    for f in sys.argv[1:]:
        for n,P in loops(open(f).read()):
            t,b,s,e=look(P); print('%-22s %8d   %-18s %-18s %10d %6d'%(n,len(P),t,b,s,e))
