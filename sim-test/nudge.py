"""nudge.py: how far do the reference's own results move when its input moves by EPS? Sets the fair limit for whole-model errors.
usage: nudge.py REF FIRST N START|- HEADREF EPS WORK  (needs resume/quasar_ref, resume/head_ref)"""
import subprocess,sys,os,numpy as np
ref,first,n,start,href,eps,w=sys.argv[1:8]; eps=float(eps); n=int(n); Q=os.environ['Q']; R=8192+2048+4+2048+8192; os.makedirs(w,exist_ok=True)
a=np.fromfile(ref,np.float32,offset=16).reshape(-1,2*n,R); T=len(a); g=np.random.default_rng(1).standard_normal((T,8192)).astype(np.float32)
r=a[:,0,:8192]; r=r+g*eps*np.sqrt((r**2).mean(1,keepdims=True)).astype(np.float32)
with open(w+'/start.bin','wb') as f:
    np.array([0,1,T,0],np.uint32).tofile(f); z=np.zeros((T,2,R),np.float32); z[:,1,-8192:]=r; z.tofile(f)
subprocess.run(['resume/quasar_ref',Q,first,str(n),str(T),w+'/r.bin'],check=True,stdout=subprocess.DEVNULL,env={**os.environ,'START':w+'/start.bin'})
subprocess.run(['resume/head_ref',Q,w+'/r.bin',w+'/h.bin'],check=True,stdout=subprocess.DEVNULL)
V=248320; h0=np.fromfile(href,np.float32,offset=16).reshape(T,2048+V)[:,2048:]; h1=np.fromfile(w+'/h.bin',np.float32,offset=16).reshape(T,2048+V)[:,2048:]
e=np.sqrt(((h1-h0)**2).sum(1)/(h0**2).sum(1)); print(f'eps {eps:.0e}: scores move', ' '.join(f'{x:.0e}' for x in e),'| top token same',int((h0.argmax(1)==h1.argmax(1)).sum()),'of',T)
