import sys, itertools, numpy as np
Z=sys.argv[1]; d=np.load(Z+'/uh.npz'); raw=np.fromfile(Z+'/uh.out','u1').reshape(-1,8448); names=[str(x) for x in d['names']]
def acts(a): kt=len(a); return a.reshape(kt,64,32).transpose(1,0,2).reshape(64,-1).astype('i8')
def wg(w): kt=len(w); return w.reshape(kt,8,32,4).transpose(2,0,1,3).reshape(32,-1).astype('i8')
A=acts(d['uh_sm_e8_s0.a']); acc=A@wg(d['uh_sm_e8_s0.w']).T # [64][32]
print('acc range',acc.min(),acc.max())
for n in names:
    i=names.index(n); o=raw[i,256:].reshape(4,2048); u=o[0].view('<u2').astype('i8'); print(f'{n:14} tile0: written {(o[0]!=0xEE).mean():.2f}, min {u.min()} max {u.max()}, at 0 {np.mean(u==0):.2f}, at 65535 {np.mean(u==65535):.2f}; tile1 written {(o[1]!=0xEE).mean():.2f}')
def line(x,y):
    mx,my=x.mean(),y.mean(); a=x-mx; b=y-my; sxy=(a*b).sum(); sx=(a*a).sum(); k=sxy/sx; return abs(sxy)/((sx*(b*b).sum())**.5+1e-30),k,my-k*mx
def fit(n):
    i=names.index(n); u=raw[i,256:2304].view('<u2').astype('f8'); ok=(u>0)&(u<65535); best=[]
    P={'r,r+1':(acc[0::2],acc[1::2]),'r,r+32':(acc[:32],acc[32:]),'r,r+2 in 4':(acc.reshape(16,4,32)[:,:2].reshape(32,32),acc.reshape(16,4,32)[:,2:].reshape(32,32))}
    for pn,(x,y) in P.items():
        for cn,c in (('lo+256hi',x+256*y),('256lo+hi',256*x+y),('sum',x+y),('first',x),('second',y)):
            c=c.reshape(32,32).astype('f8')
            L={'rows':c.ravel(),'hf tile':c.reshape(16,2,32).transpose(0,2,1).ravel(),'halves':c.reshape(2,16,32).transpose(1,2,0).ravel()}
            for ln,v in L.items():
                if ok.sum()>50: best.append((*line(v[ok],u[ok])[:1],pn,cn,ln,line(v[ok],u[ok])[1:]))
    best.sort(key=lambda x:-x[0]); print(n,int(ok.sum()),'usable'); [print('   corr %.6f'%b[0],*b[1:4],'slope 2^%.3f offset %.1f'%(np.log2(abs(b[4][0])),b[4][1])) for b in best[:2]]
for n in names:
    if n.endswith('s0') or n.endswith('ib'): fit(n)
