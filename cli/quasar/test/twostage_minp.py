"""twostage_minp.py BUILD OUT FILE.ts: hexed-engine on the CPU stand-in with 4 + 1 real layers (BUILD as for serve_check.py, but TEST_DEFS without HS_FAULTS): with min-p alone the output layer in two stages chooses the same tokens
as the whole matrix, rows whose limit lies too low go the whole way, and a missing strip (MOCK_BUG=82) shows. With so few layers the scores lie close together, hence the large min-p. About 5 GB, three starts one after the other, 6 to 8 minutes; without MISS=0 the last one is the planted fault"""
import os,re,struct,sys
B,O,F=sys.argv[1:4]; sys.argv=[sys.argv[0],B,O,'none']; sys.path.insert(0,os.path.dirname(os.path.abspath(__file__))); import serve_check as C
def go(name,**env):
    log=f'{C.O}/{name}.two'; os.path.exists(log) and os.unlink(log); e=C.Engine(name,env={'QUASAR_TWO_STAGE_LOG':log,'MOCK_TWO':'1',**env}); t,d=e.ready(); C.check(f'{name}: ready',t==C.READY,t,d); out=[]
    if t!=C.READY: return out,''
    for minp,temp,seed in ((.5,1.,1),(.7,1.5,2),(.6,2.,3),(1e-12,1.,4)):
        e.id+=1; e.send(C.GEN,e.id,struct.pack('IIII5diiQ',0,len(C.A),2,0,temp,1.,minp,1.,0.,0,64,seed)+struct.pack(f'{len(C.A)}I',*C.A)); x=[]
        while True:
            t,i,d=e.get()
            if t is None or t==C.DONE: break
            if t==C.TOKENS: x+=struct.unpack(f'{len(d)//4}I',d)
        out.append(x)
    e.end(); return out,open(log).read() if os.path.exists(log) else ''
a,_=go('whole'); b,l=go('two',QUASAR_TWO_STAGE=F,QUASAR_TWO_STAGE_KEEP='1'); m=re.search(r'STAGES: (\d+) rows, (\d+) more',l); C.check('answers were given',len(a)==4 and all(len(x)==2 for x in a),a); C.check('the same tokens',a==b,a,b); C.check('most rows in two stages, those with the far limit not',m and int(m[1])>=4 and int(m[2])>=2,l)
if os.environ.get('MISS')!='0': c,l=go('miss',QUASAR_TWO_STAGE=F,MOCK_BUG='82'); C.check('a missing strip changes tokens',c and a!=c,a,c)
print('FAIL minp' if C.bad else 'PASS minp'); sys.exit(C.bad!=0)
