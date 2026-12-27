#!/usr/bin/env python3
"""tables.py: the labels of kernel 765 (IQ2_XXS, 70 bytes per 256 weights) and a check of every grid entry with every sign pattern through the loop's own index arithmetic.
Per 8 weights two stored bytes, l (label) and s; g = table[l]. Seven logic steps give four index bytes for eight weights (747 needs 24 steps, a study of 2026-12-23 16):
  u0 = l ^ (g & 0x33) ^ (s & 0x55), u1 = u0 ^ s, v0 = u0 ^ g, v1 = v0 ^ s
With G = l ^ g every nibble then holds, for one weight: a bit of l, a bit of G and the sign (s is stored as signs ^ G, so the sign arrives bare), and one bit the lookup ignores.
G = 1: magnitude 8; else l's bit picks 25 or 43. A weight of 8 leaves its bit of l free, which is what lets 256 grid entries find 256 different labels (a matching)."""
import re,sys,os
sys.setrecursionlimit(20000)
H=os.path.dirname(os.path.abspath(__file__)); E=H+'/../../candidate/engine/sc2/'
MAG=(8,25,43)
#          window of the index byte: weights 0..7 = low nibble of u0, high of u0, u1, u1, v0, v0, v1, v1; places of (bit of l, bit of G, sign) within the nibble
WIN=((3,1,0),(2,0,1),(1,3,2),(0,2,3))
RAW=[WIN[k>>1][0]+4*(k&1) for k in range(8)]; GB=[WIN[k>>1][1]+4*(k&1) for k in range(8)]; SB=[WIN[k>>1][2]+4*(k&1) for k in range(8)]
def grid(name,n):
    t=open(os.environ['GGML_SRC']+'/src/ggml-quants.c').read()
    for m in re.finditer(r'kgrid_%s\[(\d+)\] = \{([^}]*)\}'%name,t):
        v=[int(y) for y in re.findall(r'\d+',m[2])]
        if len(v)==n: return [tuple((x>>2*k)&3 for k in range(8)) for x in v]
def match(g):
    adj=[]
    for e in g:
        base=sum(1<<RAW[k] for k in range(8) if e[k]==2); fr=[RAW[k] for k in range(8) if e[k]==0]
        adj.append([base|sum(1<<fr[i] for i in range(len(fr)) if s>>i&1) for s in range(1<<len(fr))])
    own={}
    def aug(u,seen):
        for v in adj[u]:
            if v in seen: continue
            seen.add(v)
            if v not in own or aug(own[v],seen): own[v]=u; return True
        return False
    assert all(aug(u,set()) for u in sorted(range(len(g)),key=lambda u:len(adj[u])))
    lab=[0]*len(g)
    for v,u in own.items(): lab[u]=v
    return lab
def small(e): return sum(1<<GB[k] for k in range(8) if e[k]==0) # G
g8=grid('2bit_256',256); label=match(g8); tab=[0]*256
for e,l in enumerate(label): tab[l]=l^small(g8[e])
def mags(win): return [(-1 if i>>win[2]&1 else 1)*(8 if i>>win[1]&1 else 43 if i>>win[0]&1 else 25) for i in range(32)]
def inter(t): # four 32-entry tables as vlut32 wants them in one vector
    mt=[0]*128
    for p in range(4):
        for i in range(32): mt[2*(32*(p&1)+i)+(p>>1)]=t[p][i]
    return mt
mt=inter([mags(w) for w in WIN]); pos=lambda e:(e&128)+(e&63)*2+(e>>6&1); seg=[0]*256
for i,v in enumerate(tab): seg[pos(i)]=v
def words(l,g,s): u0=l^(g&0x33)^(s&0x55); u1=u0^s; v0=u0^g; return u0,u1,v0,v0^s
def check():
    assert sorted(label)==list(range(256)); n=0
    for e in range(256):
        l=label[e]; G=small(g8[e])
        for neg in range(256):
            s=G^sum((neg>>k&1)<<SB[k] for k in range(8)); w=words(l,tab[l],s)
            for k in range(8):
                i=(w[k>>1]>>4*(k&1))&31; p=k>>1; got=mt[2*(32*(p&1)+i)+(p>>1)]; assert got==MAG[g8[e][k]]*(-1 if neg>>k&1 else 1),(e,neg,k); n+=1
    return n
if __name__=='__main__': print(check(),'weights decode exactly')
