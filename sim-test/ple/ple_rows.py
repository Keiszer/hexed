"""Independent row numbers from the model card's formula in exact integers: windows on stdin, table header constants from argv[1]."""
import struct,sys
S={0:1,1:1,2:2,3:2,4:4,5:4,6:4,7:1,10:8,11:8,12:8}; U={0:'B',1:'b',2:'H',3:'h',4:'I',5:'i',6:'f',7:'?',10:'Q',11:'q',12:'d'}
f=open(sys.argv[1],'rb'); f.read(8); nt,nk=struct.unpack('<QQ',f.read(16)); st=lambda:f.read(struct.unpack('<Q',f.read(8))[0]).decode('utf8','replace')
def val(t):
    if t==8: return st()
    if t==9:
        e,n=struct.unpack('<IQ',f.read(12)); return [val(e) for _ in range(n)]
    return struct.unpack('<'+U[t],f.read(S[t]))[0]
K={}
for _ in range(nk): k=st(); K[k.split('.ple.')[-1]]=val(struct.unpack('<I',f.read(4))[0])
m,off,mod,eos=K['layer_multipliers'],K['head_offsets'],K['head_vocab_sizes'],K['eos_token_id']
for l in sys.stdin:
    t=[int(x) for x in l.split()]; c=[t[0]]; cut=False
    for p in t[1:]: cut=cut or p<0 or p==eos; c.append(eos if cut else p)
    out=[]
    for n in (2,3):
        x=0
        for j in range(n): x^=(c[j]*m[j])%2**64
        out+=[x%mod[(n-2)*8+g]+off[(n-2)*8+g] for g in range(8)]
    print(*out)
