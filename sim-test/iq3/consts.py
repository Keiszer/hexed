import numpy as np
LAY={'g750':(24,1),'g751':(28,1)}; SCALE={'g750':.25,'g751':1.}
def make(name,tab):
    B=lambda x:np.full(128,x,np.uint8); W=lambda x:np.full(32,x,np.uint32).view(np.uint8)
    if name=='g750':
        f=tab('pk_750_f').astype(int); mt=np.zeros(128,np.int8)
        for p in range(4):
            for i in range(32): code,neg=(i&15,i>>4) if p<2 else (i>>1,i&1); m=f[64*p+2*code]; mt[2*(32*(p&1)+i)+(p>>1)]=-m if neg else m
        t=tab('pk_750_t'); return np.stack([W(28),B(0xCC),B(8),B(16),W(0x1E),mt.view(np.uint8),t[:128],t[128:]])
    if name=='g751':
        import s751; t=np.array(s751.seg,np.uint8); return np.stack([W(28),B(0xCC),B(5),B(8),B(16),B(0x50),W(0x1E),s751.mt.astype(np.int8).view(np.uint8),t[:128],t[128:]])
