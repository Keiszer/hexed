"""samecode.py A.dis B.dis FUNCTION...: the functions must have the same instructions, apart from constants and addresses."""
import re,sys
def fns(p):
    d={};n=None
    for l in open(p):
        m=re.match(r'^[0-9a-f]+ <([^>]+)>:',l)
        if m: n=m[1]; d[n]=[]
        elif n and l.strip():
            s=re.sub(r'^\s*[0-9a-f]+:.*?\t[0-9a-f]{8}','',l.rstrip()); d[n].append(re.sub(r'#*-?0x[0-9a-f]+|#+-?\d+|<[^>]*>','N',s))
    return d
a,b=fns(sys.argv[1]),fns(sys.argv[2]); bad=0
for f in sys.argv[3:]:
    ok=f in a and a[f] and a[f]==b.get(f); bad+=not ok; print(f, 'same code, %d instructions'%len(a[f]) if ok else 'DIFFERS %s %s'%(len(a.get(f,[])),len(b.get(f,[]))))
sys.exit(bad>0)
