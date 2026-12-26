"""prof.py PA.json DISASSEMBLY N: where the cycles of one function go in the simulator, and its N dearest packets with their stalls.
PA.json: hexagon-sim --timing --packet_analyze PA.json; DISASSEMBLY: hexagon-llvm-objdump -d --no-show-raw-insn, cut to the function."""
import json,re,sys,collections
d=json.load(open(sys.argv[1])); dis=open(sys.argv[2]).read().split('\n'); n=int(sys.argv[3])
C=d['core_packet_profile']
P=[]; cur=None
for l in dis:
    m=re.match(r'\s*([0-9a-f]+):\s*(.*)',l)
    if not m: continue
    t=m[2]
    if t.startswith('{'): cur=[int(m[1],16)]; P.append(cur)
    cur.append(t.strip('{} \t'))
tot=0; rows=[]; why=collections.Counter()
for p in P:
    k='0x%08x'%p[0]; e=C.get(k,{}); 
    if not e: continue
    c=e.get('commits',0); s=e.get('stalls',{}); st=s.get('TOTAL_STALLS',0); tot+=c+st; rows.append((p[0],c,st,s,p[1:]))
    for a,b in s.items():
        if a!='TOTAL_STALLS': why[a]+=b
print('packets run',sum(r[1] for r in rows),'stall cycles',sum(r[2] for r in rows),'sum',tot)
for a,b in why.most_common(12): print('  %-36s %d'%(a,b))
if n:
    print('dearest packets'); 
    for r in sorted(rows,key=lambda r:-(r[1]+r[2]))[:n]: print('%x runs %d stalls %d (%.1f each) %s | %s'%(r[0],r[1],r[2],r[2]/max(1,r[1]),' '.join('%s:%d'%(a.replace('_PVIEW_CYCLES',''),b) for a,b in sorted(r[3].items(),key=lambda z:-z[1])[1:3]),'; '.join(r[4])[:150]))
