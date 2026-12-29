import sys,collections
d=collections.defaultdict(dict)
for l in open(sys.argv[1]):
    if l[0]=='W': v=l.split(); d[int(v[2]),int(v[3])][int(v[1])]=[float(x) for x in v[4:]]
    else: print(l.strip())
n=sys.argv[2].split(',')
for D in sorted({k[0] for k in d}):
    print(f'\nas {D*9568:,} tokens, layers {len(d[D,0])}: a token | new pools | tiles scored | tokens a block | score less | again, of 1,000 | top level too full, of 1,000')
    T=float(sys.argv[3])/1e3; m=lambda w: [sum(v[i] for v in d[D,w].values())/len(d[D,w]) for i in range(6)]; b=m(0)
    for w in range(len(n)):
        if (D,w) in d: a=m(w); print(f'{n[w]:22s} {a[0]:7.1f} {100*(a[0]/b[0]-1):+5.1f}% {a[1]:7.2f} {100*(a[1]/b[1]-1):+5.1f}% {a[2]:6.1f}  {100*a[3]:.3f}% {a[4]/T:.2f} {a[5]/T:.2f}')
