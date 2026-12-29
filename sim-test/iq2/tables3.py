#!/usr/bin/env python3
"""tables3.py: labels for IQ2_S at 90 bytes per 256 weights (planned kernel 769), 17 lookups a tile instead of 767's 40; every grid entry with every sign pattern checked.
Per 8 weights 20 stored bits: l (8), m (4), s (8). G = the weights of size 8 = T[l] ^ D[m]; for the others l's bit picks 25 or 43. A weight of size 8 leaves its bit of l free, which is the freedom that lets one table T and 16 masks D reach all 1,024 entries.
labels.c found T and D by annealing (14 s). With 3 bits (86 bytes) 14 to 16 entries stayed without a label, with 4 or 16 sets of masks chosen by l too (4 runs of 130 s).
The loop then takes g = (l ^ T[l]) ^ D[m] and goes on as 767 (tables2.py has the order of the weights)."""
import os,sys; sys.path.insert(0,os.path.dirname(os.path.abspath(__file__)))
import tables as t,tables2 as t2
T=[78,212,34,152,71,196,35,22,65,76,13,73,33,186,179,9,113,204,229,94,69,76,253,106,69,50,25,196,213,91,113,87,252,254,124,98,200,179,224,176,25,218,217,208,226,90,23,131,35,242,101,121,181,241,251,245,211,216,91,57,187,119,224,126,3,70,217,84,5,32,84,64,234,151,181,53,21,172,80,40,81,32,21,167,25,61,116,29,82,192,57,120,28,132,65,6,208,1,179,42,142,132,47,111,227,1,108,43,31,123,154,88,161,111,24,54,81,153,30,210,237,92,58,207,204,20,81,241,225,155,11,115,150,205,217,176,161,218,81,30,127,92,72,120,214,6,127,134,84,203,198,30,7,200,154,30,140,93,33,210,41,127,79,116,37,165,233,177,121,9,117,123,102,116,230,17,73,122,184,11,215,249,15,238,126,254,255,120,207,255,245,152,129,191,162,158,239,74,13,92,173,188,199,45,83,136,187,223,205,27,49,18,223,102,173,65,153,228,119,249,90,146,165,81,145,124,61,63,161,130,240,230,86,203,15,10,178,140,9,113,147,90,183,153,119,203,64,73,27,177,100,199,63,188,255,215]
D=[0,65,105,221,80,83,215,246,125,202,99,207,75,149,225,250]
put=lambda x,w:sum(1<<w[p] for p in range(8) if x>>p&1) # bit p = weight p, to the places of tables2.py
def labels(): # grid entry -> (l, m), both in the loop's order; g table, masks
    tab=[0]*256
    for l in range(256): tab[put(l,t2.RAW)]=put(l,t2.RAW)^put(T[l],t2.GB)
    own=[]
    for e in t2.s.g:
        G=sum(1<<p for p in range(8) if e[p]==0); H=sum(1<<p for p in range(8) if e[p]==2)
        own.append(next((put(l,t2.RAW),m) for l in range(256) if l&~G&255==H for m in range(16) if T[l]^D[m]==G))
    return own,tab,[put(x,t2.GB) for x in D]
class K: # as tables2.K, for gen.py: the g table and the masks as vlut32 wants them (three vectors), the table of weights, labels with m above the label byte
    own,tab,dm=labels(); mt=t2.s.mt; lab=[l|m<<8 for l,m in own]; seg=[0]*384
for _i,_v in enumerate(K.tab): K.seg[t.pos(_i)]=_v
for _i,_v in enumerate(K.dm): K.seg[256+t.pos(_i)]=_v
def check():
    own,tab,dm=labels(); assert len(set(own))==1024; n=0
    for e,(l,m) in enumerate(own):
        g=tab[l]^dm[m]; G=t2.s.G(e); assert l^g==G
        for neg in range(256):
            w=t.words(l,g,G^sum((neg>>p&1)<<t2.SB[p] for p in range(8)))
            for p in range(8): i=(w[t2.BYTE[p]]>>4*t2.HI[p])&31; h=t2.BYTE[p]; assert t2.s.mt[2*(32*(h&1)+i)+(h>>1)]==t.MAG[t2.s.g[e][p]]*(-1 if neg>>p&1 else 1),(e,neg,p); n+=1
    return n
if __name__=='__main__': print('IQ2_S at 90 bytes:',check(),'weights decode exactly')
