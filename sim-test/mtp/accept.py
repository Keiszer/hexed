"""accept.py LLAMA_BUILD OUT MODEL.gguf KIND MOST [HEAD.gguf]: how many drafted tokens a model keeps, on the processor alone. KIND: draft-mtp (the draft layer in the model file, or in HEAD), draft-dspark, draft-dflash2 ...; MOST: tokens a draft.
llama-server runs without any device (bwrap: no /dev/fastrpc*, no graphics), CORES (6-9). TOKENS an answer (160), TEMP (the model's own). Prints how often the 1st, 2nd ... guess stays, and tokens a step"""
import http.client,json,os,re,signal,subprocess,sys,time
B,O,M,KIND,MOST,*HEAD=sys.argv[1:]; os.makedirs(O,exist_ok=True); L=f'{O}/server.log'; PORT=8951; cores=os.environ.get('CORES','6-9'); a,b=map(int,cores.split('-'))
ASK={'code':'Write a Python class for a thread-safe LRU cache with time-based expiry, with docstrings and tests.','story':'Tell me a short story about a lighthouse keeper who finds a message in a bottle.','facts':'Explain how a heat pump works and when it is more efficient than gas heating. Use a table.','korean':'등대지기에 관한 짧은 이야기를 한국어로 써 주세요.'}
c=['bwrap','--ro-bind','/','/','--dev','/dev','--proc','/proc','--bind',O,O,'--die-with-parent','env','LD_LIBRARY_PATH='+B+'/lib','taskset','-c',cores,'nice',B+'/bin/llama-server','-m',M,'--device','none','-ngl','0','-c','4096','-np','1','-t',str(b-a+1),'-tb',str(b-a+1),'--host','127.0.0.1','--port',str(PORT),'--jinja','--spec-type',KIND,'--spec-draft-n-max',MOST,'--spec-draft-p-min','0','-lv','4',*(['-md',HEAD[0]] if HEAD else [])]
p=subprocess.Popen(c,stdout=open(L,'w'),stderr=subprocess.STDOUT,stdin=subprocess.DEVNULL); t0=time.time()
def end(x): p.send_signal(signal.SIGTERM); p.wait(30); sys.exit(x)
while True:
    if p.poll() is not None or time.time()-t0>240: print('NOT READY',open(L,errors='replace').read()[-1500:]); p.poll() is None and p.kill(); sys.exit(1)
    try:
        h=http.client.HTTPConnection('127.0.0.1',PORT,timeout=5); h.request('GET','/health')
        if h.getresponse().status==200: break
    except OSError: pass
    time.sleep(1)
print(f'ready after {time.time()-t0:.0f} s',flush=True); at=0; all_=None
for n,q in ASK.items():
    h=http.client.HTTPConnection('127.0.0.1',PORT,timeout=900); t=time.time(); h.request('POST','/v1/chat/completions',json.dumps({'messages':[{'role':'user','content':q}],'max_tokens':int(os.environ.get('TOKENS',160)),'seed':3,**({'temperature':float(os.environ['TEMP'])} if 'TEMP' in os.environ else {})}),{'Content-Type':'application/json'}); r=json.loads(h.getresponse().read()); s=open(L,errors='replace').read(); new=s[at:]; at=len(s)
    m=re.findall(r'draft acceptance = [\d.]+ \( *(\d+) accepted / *(\d+) generated\), mean len = +([\d.]+)',new); print(f"{n}: {r['usage']['completion_tokens']} tokens, {time.time()-t:.0f} s; "+(f"{m[-1][0]} of {m[-1][1]} guesses stayed, {m[-1][2]} tokens a step" if m else 'NO DRAFTS') if 'usage' in r else str(r)[:300],flush=True)
    z=re.findall(r'#gen drafts = +(\d+).*#acc rate/pos = \(([^)]*)\)',new); all_=z[-1] if z else all_
if all_:
    r=[float(x) for x in all_[1].split(',')]; print(f'{all_[0]} steps in all; all guesses up to this one stay:',' '.join(f'{i+1}: {x*100:.1f} %' for i,x in enumerate(r))+'; tokens a step with so many:',' '.join(f'{1+sum(r[:i+1]):.2f}' for i in range(len(r))))
end(0)
