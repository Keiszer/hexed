#!/usr/bin/env python3
"""tables2.py: labels of kernels 766 (IQ2_XS, 74 bytes per 256 weights: 9-bit labels) and 767 (IQ2_S, 82: 10-bit labels), with the index bytes of tables.py: a table for every value of the bits above the eighth.
766 has 7 bits left for 8 signs. The file's signs have an even number of minus signs, so the eighth is the parity of the others.
Stored: s = signs ^ G in bits 0 to 6, the ninth label bit x in bit 7. y = s ^ l ^ g is the bare signs with x ^ G7 in bit 7, its parity sign7 ^ x ^ G7: XORed onto bit 7 of s it leaves sign7 ^ G7, as if stored. 767 stores 8 signs."""
import os,sys; sys.path.insert(0,os.path.dirname(os.path.abspath(__file__)))
import tables as t
# weight p of a group of 8: nibble p >> 2 of index byte p & 3 (765: nibble p & 1 of byte p >> 1), so that weights p and p + 4 come together
BYTE=[p&3 for p in range(8)]; HI=[p>>2 for p in range(8)]; RAW,GB,SB=[[t.WIN[BYTE[p]][i]+4*HI[p] for p in range(8)] for i in range(3)]
class K:
    def __init__(k,name,n,sets,wild):
        k.g=t.grid(name,n); k.wild=wild; k.lo,k.hi=[v for v in range(3) if v!=wild]; k.lab=k.match(sets); k.sets=sets; k.tab=[[0]*256 for _ in range(sets)]
        for e,l in enumerate(k.lab): k.tab[l>>8][l&255]=(l&255)^k.G(e)
        k.mt=t.inter([[(-1 if i>>w[2]&1 else 1)*t.MAG[wild if i>>w[1]&1 else k.hi if i>>w[0]&1 else k.lo] for i in range(32)] for w in t.WIN])
        k.seg=[0]*(256*sets)
        for s in range(sets):
            for i,v in enumerate(k.tab[s]): k.seg[256*s+t.pos(i)]=v
    def G(k,e): return sum(1<<GB[p] for p in range(8) if k.g[e][p]==k.wild)
    def match(k,sets): # every label byte is given to `sets` entries
        adj=[]
        for e in k.g:
            base=sum(1<<RAW[p] for p in range(8) if e[p]==k.hi); fr=[RAW[p] for p in range(8) if e[p]==k.wild]; adj.append([base|sum(1<<fr[i] for i in range(len(fr)) if s>>i&1) for s in range(1<<len(fr))])
        own={}
        def aug(u,seen):
            for v in adj[u]:
                if v in seen: continue
                seen.add(v); o=own.setdefault(v,[])
                if len(o)<sets: o.append(u); return True
                for i,w in enumerate(o):
                    if aug(w,seen): o[i]=u; return True
            return False
        for u in sorted(range(len(k.g)),key=lambda u:len(adj[u])):
            if not aug(u,set()): raise ValueError('no labelling')
        lab=[0]*len(k.g)
        for v,us in own.items():
            for i,u in enumerate(us): lab[u]=v|i<<8
        return lab
    def check(k,parity):
        assert sorted(k.lab)==list(range(256*k.sets)); n=0
        for e in range(len(k.g)):
            l,x=k.lab[e]&255,k.lab[e]>>8; G=k.G(e); pass
            for neg in range(256):
                if parity and bin(neg).count('1')&1: continue
                s=G^sum((neg>>p&1)<<SB[p] for p in range(8)); g=k.tab[x][l]
                if parity: z=s&127|x<<7; w=t.words(l,g,z); w=w[:3]+(w[3]^(bin(z^l^g).count('1')&1)<<7,)
                else: w=t.words(l,g,s)
                for p in range(8): i=(w[BYTE[p]]>>4*HI[p])&31; h=BYTE[p]; assert k.mt[2*(32*(h&1)+i)+(h>>1)]==t.MAG[k.g[e][p]]*(-1 if neg>>p&1 else 1),(e,neg,p); n+=1
        return n
xs=K('2bit_512',512,2,0); s=K('2bit_1024',1024,4,0)
if __name__=='__main__': print('IQ2_XS',xs.check(True),'IQ2_S',s.check(False),'weights decode exactly')
