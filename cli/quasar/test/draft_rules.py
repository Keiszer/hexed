"""draft_rules.py DIR [DRAFTER...]: which rule for the length of a draft is best on this machine, from logs of full drafts (QUASAR_DFLASH_LOG with QUASAR_DFLASH_MOST=7, QUASAR_DFLASH_FIRST=.001,
QUASAR_DFLASH_LIMIT=.0001, QUASAR_DRAFT_AGAIN=0; files DRAFTER-TEXT.txt). A step's log says how many of seven stayed, so every shorter draft of it is known, too. Every text is judged with a table made from the others."""
import glob,os,re,sys
CHECK=[41.5,53.5,59.9,64.5,70.7,78.6,85.6,90.4]; DRAFT=7.5; PICK=[.3,.6,.9,1.2,1.5,1.8,2.1,2.4] # ms on the 8 Elite, 2026-12-28, by drafted tokens
EDGE=[.3,.4,.5,.6,.7,.9,.999]; OLD=[.16,.30,.34,.46,.49,.54,.65,.94]
def load(f):
    o=[]
    for l in open(f):
        a,b=l.split('|')[:2]; a=a.split()
        if 'q' not in b: continue
        q=[float(x) for x in b.split()[1:]]; k=int(a[1])
        if k==7: o.append((int(a[2]),q))
    return o
bin_=lambda q: sum(q>=e for e in EDGE)
def table(steps):
    h=[1.*c*8 for c in OLD]; n=[8.]*8
    for kept,q in steps:
        for i in range(min(kept+1,7)): b=bin_(q[i]); n[b]+=1; h[b]+=i<kept
    return [x/y for x,y in zip(h,n)]
def run(steps,t,first,limit,most,save=0.):
    tok=ms=0.
    for kept,q in steps:
        f=1.; k=0
        while k<most:
            f*=t[bin_(q[k])]
            if f<(limit if k else first): break
            k+=1
        tok+=min(kept,k)+1; ms+=CHECK[k]+DRAFT-save+PICK[k]
    return tok,ms
d=sys.argv[1]; names=sys.argv[2:] or sorted({re.sub(r'-[a-z]+\.txt$','',os.path.basename(f)) for f in glob.glob(d+'/*.txt')}); grid=[(a/100,b/100,m) for a in range(10,56,5) for b in range(10,41,3) for m in (4,5,6,7)]
for w in names:
    S={os.path.basename(f)[len(w)+1:-4]:load(f) for f in sorted(glob.glob(f'{d}/{w}-*.txt'))}; al=[s for v in S.values() for s in v]
    if not al: continue
    print(f'{w}: {len(al)} drafts of 7, kept {sum(s[0] for s in al)/len(al):.3f}, first place kept {sum(s[0]>0 for s in al)/len(al):.3f}; by text '+' '.join(f'{k} {sum(s[0] for s in v)/len(v):.2f}' for k,v in S.items()))
    def mean(rule,own,save=0.): return sum(1000*a/b for a,b in (run(v,table([s for k2,v2 in S.items() if k2!=k for s in v2]) if own else OLD,*rule,save) for k,v in S.items()))/len(S)
    best=max(grid,key=lambda r: mean(r,1)); print('  rules as they are %.2f tokens/s; own table %.2f; best on all %s %.2f; with 3 ms less for the draft %.2f'%(mean((.4,.25,5),0),mean((.4,.25,5),1),best,mean(best,1),mean(best,1,3.)))
    got=0
    for k in S: # chosen without the text it is judged on
        r=max(grid,key=lambda r: sum(1000*a/b for a,b in (run(S[j],table([s for k2 in S if k2 not in(j,k) for s in S[k2]]),*r) for j in S if j!=k))); a,b=run(S[k],table([s for k2 in S if k2!=k for s in S[k2]]),*r); got+=1000*a/b
    print('  chosen without the judged text: %.2f; table '%(got/len(S))+' '.join('%.2f'%x for x in table(al)))
