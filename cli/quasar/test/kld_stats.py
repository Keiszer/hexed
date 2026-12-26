"""Mean KLD per version and paired differences; standard errors over blocks of 16 tokens. usage: kld_stats.py NAMES < kld_tokens output; NAMES like today,today2/new,new2 averages runs of one version."""
import sys,math
groups=[g.split(',') for g in sys.argv[1].split('/')]; R=[[float(x) for x in l.split()] for l in sys.stdin]; cols=[c for g in groups for c in g]; assert len(cols)==len(R[0]); v={}
def se(x): b=[sum(x[i:i+16])/len(x[i:i+16]) for i in range(0,len(x)-8,16)]; m=sum(b)/len(b); return math.sqrt(sum((y-m)**2 for y in b)/(len(b)-1)/len(b))
for g in groups: v[g[0]]=[sum(r[cols.index(c)] for c in g)/len(g) for r in R]; x=v[g[0]]; print('%-8s runs %d KLD mean %.4f +- %.4f median %.4f | each run %s'%(g[0],len(g),sum(x)/len(x),se(x),sorted(x)[len(x)//2],' '.join('%.4f'%(sum(r[cols.index(c)] for r in R)/len(R)) for c in g)))
b=v[groups[0][0]]
for g in groups[1:]: d=[p-q for p,q in zip(v[g[0]],b)]; print('%-8s minus %s: %+.4f +- %.4f'%(g[0],groups[0][0],sum(d)/len(d),se(d)))
