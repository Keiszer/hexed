import sys, numpy as np, struct
Z=sys.argv[1]; d=np.load(Z+'/basic.npz'); raw=np.fromfile(Z+'/basic.out','u1').reshape(-1,256+8192)
def acts(a,lay): # [kt][2048] raw -> [64][32 kt]
    kt=len(a); t=a.reshape(kt,16,128)
    if lay=='q32': x=t.reshape(kt,64,32)                       # vector g: 4 rows of 32 bytes
    elif lay=='mix': x=t.reshape(kt,16,32,4).transpose(0,1,3,2).reshape(kt,64,32) # row in the lowest bits
    elif lay=='pair': x=t.reshape(kt,16,2,32,2).transpose(0,1,2,4,3).reshape(kt,64,32)
    return x.transpose(1,0,2).reshape(64,-1).astype('i8')
def wg(w,n,order): # raw -> [32 n][32 kt]
    kt=len(w); w=w.reshape(kt,n,1024) if order=='tile' else w.reshape(kt,8,n,128).transpose(0,2,1,3).reshape(kt,n,1024)
    x=w.reshape(kt,n,8,32,4).transpose(1,3,0,2,4).reshape(32*n,-1); return x.astype('i8')
def outs(o,lay): 
    t=o.reshape(16,128)
    return {'q32':t.reshape(64,32),'mix':t.reshape(16,32,4).transpose(0,2,1).reshape(64,32),'pair':t.reshape(16,2,32,2).transpose(0,1,3,2).reshape(64,32)}[lay].astype('i8')
for i,n in enumerate(d['names']):
    a,w,b=d[n+'.a'],d[n+'.w'],d[n+'.b']; o=raw[i,256:].reshape(4,2048); deep=2 if 'deep' in n else 1; p={'ub_cm_4':5,'ub_cm_64':8,'ub_cm_deep_8':6,'ub_sm_8':6}[str(n)]; best=[]
    for la in ('q32','mix','pair'):
        for ow in (('tile',) if deep==1 else ('tile','vec')):
            acc=acts(a,la)@wg(w,deep,ow).T
            for lo in ('q32','mix','pair'):
                for c in range(deep):
                    want=np.clip((acc[:,32*c:32*c+32]+(32768<<p))>>p,0,65535)
                    for k in range(2):
                        got=outs(o[2*k],lo)*256+outs(o[2*k+1],lo); best.append((np.mean(got==want),np.abs(got-want).max(),la,ow,lo,f'half {c}',f'stores {2*k},{2*k+1}'))
    best.sort(key=lambda x:-x[0]); print(n,'written',[(x!=0xEE).mean().round(2) for x in o]); [print('   equal %.4f, worst %d'%x[:2],*x[2:]) for x in best[:2*deep]]
