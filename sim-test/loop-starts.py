"""loop-starts.py LIB.dis [FUNCTION...]: where a function has to begin so that none of its long vector loops ends in a bad place (sim-test/loops.py). Without names: every function with a BAD or LINE loop"""
import re,sys
s=open(__file__.replace('loop-starts','loops')).read(); s=re.sub(r"\nif __name__.*$",'\n',s,flags=re.S); s=re.sub(r'\nsys\.exit\(.*$','\n',s,flags=re.S); ns={}; exec(compile(s,'loops','exec'),ns)
D=sys.argv[1]; st=[]
for l in open(D,errors='replace'):
    m=re.match(r'([0-9a-f]+) <([^>]+)>:',l)
    if m: st.append((int(m[1],16),m[2]))
R=[x for x in ns['loops'](open(D,errors='replace')) if x[1] and x[5]>0 and x[3]-x[1]>=128]
def score(own,b,o): k=[ns['kind'](x[1]-b+o,x[2]-b+o,x[3]-b+o) for x in own]; return k.count('BAD')*100+k.count('LINE')*10+k.count('NEAR')
if sys.argv[2:]==['--128']: # which functions would have a bad place if all of them began on 128-byte lines; and how many are in danger from any shift of 32 bytes
    risk=0
    for i,(b,n) in enumerate(st):
        e=st[i+1][0] if i+1<len(st) else 1<<40; own=[x for x in R if b<=x[1]<e]
        if not own: continue
        risk+=max(score(own,b,o) for o in range(0,4096,32))>=10; w=max(score(own,b,o) for o in range(0,4096,128))
        if w>=10: print(n,'long loops',len(own),'worst',w,'| good shifts of the code inside a line:',[k for k in range(0,128,4) if max(score(own,b,o+k) for o in range(0,4096,128))<10][:8])
    print('functions a shift can harm:',risk); sys.exit()
for i,(b,n) in enumerate(st):
    e=st[i+1][0] if i+1<len(st) else 1<<40; own=[x for x in R if b<=x[1]<e]
    if not own or (n not in sys.argv[2:] if sys.argv[2:] else score(own,b,b%4096)<10): continue
    res=sorted((score(own,b,o),o) for o in range(0,4096,32)); print(n,hex(b),'at',b%4096,'size',e-b,'long loops',len(own),'now',score(own,b,b%4096),'| best',res[:5],'| at 0:',score(own,b,0),'| at 128 k worst',max(score(own,b,o) for o in range(0,4096,128)))
