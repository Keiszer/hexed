"""Engram inputs of a token list, without sc3_ple_host: rows by ple_rows.py, values straight from the BF16 table. usage: TABLE IDS OUT"""
import subprocess,struct,sys,os
t,ids,o=sys.argv[1],[int(x) for x in sys.argv[2].split(',')],sys.argv[3]; w=''.join('%d %d %d\n'%tuple(ids[i-k] if i>=k else -1 for k in range(3)) for i in range(len(ids)))
rows=subprocess.run([sys.executable,'-B',os.path.dirname(os.path.abspath(__file__))+'/../../../sim-test/ple/ple_rows.py',t],input=w,capture_output=True,text=True,check=True).stdout.split('\n')[:-1]
f=open(t,'rb'); f.seek(0,2); size=f.tell(); n=160003584; base=size-n*256; f.seek(0)
h=f.read(1<<20); k=h.index(b'per_layer_token_embd.weight')+27; nd,a,b,ty,off=struct.unpack('<IQQIQ',h[k:k+32]); assert (nd,a,b,ty,off)==(2,128,n,30,0); base=(k+32+31)//32*32; assert base+n*256<=size
with open(o,'wb') as g:
    for r in rows:
        for x in r.split(): f.seek(base+int(x)*256); v=f.read(256); g.write(b''.join(b'\0\0'+v[i:i+2] for i in range(0,256,2)))
