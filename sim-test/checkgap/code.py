"""code.py LIB.dis [SOURCE]: are the lengths in sc3_qk_code (sc3_quasar_kern.c) those of the finished library (hexagon-llvm-objdump -d --no-show-raw-insn)? Too short leaves code cold, too long loads neighbours.
Each number may be up to two lines above the real length, none may be below. --selftest: a table with one number too small and one much too large must fail."""
import re,sys
def sizes(dis):
    at={}; k=None
    for l in open(dis,errors='replace'):
        m=re.match(r'([0-9a-f]+) <(\w+)>:',l)
        if m: k=m[2]; at.setdefault(k,[int(m[1],16),0]); continue
        m=re.match(r'\s+([0-9a-f]+):\s*(.*)',l)
        if m and k and re.search(r'jumpr|dealloc_return',m[2]): at[k][1]=int(m[1],16)+4 # its last return
    return at
def check(at,table):
    bad=0
    for f,n in table:
        if f not in at or not at[f][1]: print(f,'NOT IN THE LIBRARY'); bad+=1; continue
        a,e=at[f]; real=(e-1)//128-a//128+1; w=not real<=n<=real+2; bad+=w; print('%-14s %2d lines, asked for %2d%s'%(f,real,n,'   WRONG' if w else ''))
    return bad
v=[x for x in sys.argv[1:] if x!='--selftest']; src=open(v[1] if len(v)>1 else __file__.rsplit('/',3)[0]+'/candidate/engine/sc2/sc3_session_dsp/sc3_quasar_kern.c').read(); at=sizes(v[0])
T=[(f,int(n)) for f,n in re.findall(r'CODE\((\w+), (\d+)u\)',src)]; assert len(T)>=10,'table not found'
if '--selftest' in sys.argv: a=check(at,[(T[0][0],T[0][1]-1)]+T[1:]); b=check(at,T[:-1]+[(T[-1][0],T[-1][1]+9)]); print('SELFTEST','PASS' if a>check(at,T) and b>check(at,T) else 'FAIL'); sys.exit(0)
b=check(at,T); print('CODE','FAIL' if b else 'PASS'); sys.exit(b>0)
