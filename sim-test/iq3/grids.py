import os, sys; sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), '../..')); from hexed_env import need
import re,random,itertools,collections,time,sys
S=need('GGML_SRC')+'/src/ggml-quants.c'
t=open(S).read()
def arr(name,n,which=0):
    m=[x for x in re.finditer(r'kgrid_%s\[(\d+)\] = \{([^}]*)\}'%name,t)]
    for x in m:
        v=[int(y) for y in re.findall(r'\d+',x[2])]
        if len(v)==n: yield v
def g2(v): return [tuple((x>>2*k)&3 for k in range(8)) for x in v]
def g3(v): return [tuple((x>>3*k)&7 for k in range(4)) for x in v]
xxs2=g2(next(arr('2bit_256',256))); xs2=g2(next(arr('2bit_512',512)))
i3x=g3(next(arr('256',256))); i3s=g3(next(arr('512',512)))
if __name__=='__main__':
    for n,g in (('IQ2_XXS',xxs2),('IQ2_XS',xs2),('IQ3_XXS',i3x),('IQ3_S',i3s)):
        print(n,len(set(g)),'levels per position',[sorted(collections.Counter(e[k] for e in g).items()) for k in range(2)],'sum parity',collections.Counter(sum(e)&1 for e in g))
    # IQ2_XXS: 16 code bits = 8 visible label bits + 8 table bits. One visible bit per position: one level is free (both values), the others force 0 / 1
    def match(g,wild):
        adj=[]
        for e in g:
            base=0; free=[]
            for k in range(8):
                o=[l for l in range(3) if l!=wild[k]]
                if e[k]==wild[k]: free.append(k)
                elif e[k]==o[1]: base|=1<<k
            adj.append([base|sum(1<<free[i] for i in range(len(free)) if s>>i&1) for s in range(1<<len(free))])
        own={}; sys.setrecursionlimit(5000)
        def aug(u,seen):
            for v in adj[u]:
                if v in seen: continue
                seen.add(v)
                if v not in own or aug(own[v],seen): own[v]=u; return True
            return False
        return sum(aug(u,set()) for u in sorted(range(len(g)),key=lambda u:len(adj[u])))
    t0=time.time(); best=(0,None); random.seed(1)
    tries=[(0,)*8,(1,)*8,(2,)*8]
    while time.time()-t0<40:
        w=tries.pop(0) if tries else tuple(random.choice((0,0,1,2)) for _ in range(8)) if random.random()<.4 or not best[1] else tuple(x if random.random()<.8 else random.randrange(3) for x in best[1])
        n=match(xxs2,w)
        if n>best[0]: best=(n,w); print('IQ2_XXS one-table labelling: matched',n,'of 256 with free levels',w,flush=True)
        if n==256: break
    # IQ3_S natural codes: index byte with 2 visible bits, 8 table bits, and e extra stored bits. Entries sharing everything but the extra bits may share an index
    best={}
    bits=range(12); code=[sum(e[k]<<3*k for k in range(4)) for e in i3s]
    for e in (1,2,3):
        r=[]
        for sel in itertools.combinations(bits,e):
            m=sum(1<<b for b in sel); groups=set(c&~m for c in code)
            for vis in itertools.combinations([b for b in bits if b not in sel],2) if len(groups)<=256 else [None]:
                if vis is None: r.append((len(groups),999,sel,None)); continue
                r.append((len(groups),max(collections.Counter((c>>vis[0]&1,c>>vis[1]&1) for c in groups).values()),sel,vis))
        print('IQ3_S plain codes,',e,'extra bits: fewest groups, largest class (needs <=256, <=64):',sorted(r)[:2],'best class',min(x[1] for x in r))
