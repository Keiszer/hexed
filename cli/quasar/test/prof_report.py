"""prof_report.py PROF(counters) PLAIN(no counters) DATA CLOCK_MHZ: time, bytes and waiting per operation, averaged over the tokens after the first 8.
Memory limit: 127 GB/s, the best 8-thread transfer-only rate measured in this project. Bytes come from the counters; weights read through the cache (not by transfers) are added from the packed lists."""
import struct,sys
S=['mix','engram','GDN','indexer','attention','combine','MoE router','MoE shared','MoE experts gate+up','MoE SwiGLU','MoE down','MoE rest','output layer']; PEAK=127e9; mhz=float(sys.argv[4])
def rd(p):
    b=open(p,'rb').read(); m,n,L,K,P,F,_,_=struct.unpack('<8I',b[:32]); assert m==0x464F5250 and P>=13 and F==6; w=L*K+P*F; at=32; R=[]
    for t in range(n):
        for k in (0,1): u,=struct.unpack('<d',b[at:at+8]); at+=8; R.append((t,k,u,struct.unpack('<%dI'%w,b[at:at+4*w]))); at+=4*w
    assert at==len(b); return n,L*K,R
def table(p):
    n,o,R=rd(p); keep=[r for r in R if r[0]>=8]; T=n-8; c=[[sum(r[3][o+6*s+f] for r in keep)/T for f in range(6)] for s in range(13)]; tot=sum(r[2] for r in keep)/T
    lay=[[sum(r[3][8*l+k] for r in keep if r[1]==h)/T/19.2 for k in range(8)] for h in (0,1) for l in range(20)]; return tot,c,lay
def main():
    tot,c,lay=table(sys.argv[1]); ptot,_,play=table(sys.argv[2]); cyc=mhz
    print('DSP time per token: %.1f us with counters, %.1f us without (%+.2f%%)'%(tot,ptot,100*(tot/ptot-1)))
    # from the packed lists: multiplications per token and operation, and the matrices that are read through the cache instead of by transfers
    mac=[0]*13; hc=0; own={'attn_qkv_gate':2,'ssm_out':2,'ssm_beta_alpha':2,'attn_q':4,'attn_k':4,'attn_v':4,'attn_output':4,'indexer.q_proj':3,'indexer.k_proj':3,'ffn_gate_inp':6,'ffn_gate_shexp':7,'ffn_up_shexp':7,'ffn_down_shexp':10,'ffn_gate_exps':8,'ffn_up_exps':8,'ffn_down_exps':10,'ple_key':1,'ple_value':1,'output':12}
    for d in ('b0-19','b20-39','head'):
        for l in open(sys.argv[3]+'/'+d+'/manifest.tsv').read().split('\n')[1:]:
            f=l.split('\t')
            if len(f)<8: continue
            n=f[0].split('.',2)[2] if f[0].startswith('blk.') else f[0]
            n=n[:-7] if n.endswith('.weight') else n; K,R,N=int(f[3]),int(f[4]),int(f[5])
            if 'hc_' in n and R>1: mac[12 if n.startswith('output') else 0]+=K*R
            elif n in own:
                mac[own[n]]+=K*R*(8 if N>1 else 1)
                if f[2]=='raw': c[own[n]][3]+=int(f[7]); hc+=int(f[7])
    if c[6][0]==0 and c[7][0]==0 and c[8][0]>0: # SC3_QWEN4_MOE_OPT: the whole block is one phase
        S[8]='MoE block (one phase)'
        for k in (6,7,9,10): mac[8]+=mac[k]; mac[k]=0
    MP=7*128*mhz*1e6 # the measured vector peak: 7 workers, one 128-byte multiply per cycle each
    print('%-22s %8s %6s | %8s %6s %6s | %8s %6s | %6s %6s %6s'%('operation','us','share','MB moved','GB/s','of 127','M mult','of max','busy','wait','idle')); sm=[0]*6; seen=0
    for s,n in enumerate(S):
        tk,busy,wait,by,mw,mby=c[s]; us=tk/19.2; seen+=us
        if us<.05: continue
        b=by+mby; th=7*us*cyc; print('%-22s %8.1f %5.1f%% | %8.2f %6.1f %5.0f%% | %8.1f %5.0f%% | %5.0f%% %5.0f%% %5.0f%%'%(n,us,100*us/tot,b/1e6,b/us/1e3,100*b/us/1e3/127,mac[s]/1e6,100*mac[s]/(us*1e-6*MP),100*(busy-wait)/th,100*wait/th,100*(1-busy/th)))
        for i,x in enumerate((us,busy,wait,b,th,0)): sm[i]+=x
    print('%-22s %8.1f %5.1f%% | %8.2f %6.1f %5.0f%% | %8.1f %5.0f%% | %5.0f%% %5.0f%% %5.0f%%'%('all listed',sm[0],100*sm[0]/tot,sm[3]/1e6,sm[3]/sm[0]/1e3,100*sm[3]/sm[0]/1e3/127,sum(mac)/1e6,100*sum(mac)/(sm[0]*1e-6*MP),100*(sm[1]-sm[2])/sm[4],100*sm[2]/sm[4],100*(1-sm[1]/sm[4])))
    print('outside the list (start, end, hand-over): %.1f us'%(tot-seen))
    print('M mult: weight multiplications, against 7 workers with one 128-byte multiply per cycle. busy, wait (for transfers), idle: share of the 7 worker threads\' time; busy includes unpacking, cache misses and short waits for other threads.'); print('MB moved: transfers in both directions, plus %.1f MB of weights read through the cache (indexer and GDN beta/alpha). Attention cache reads are not counted.'%(hc/1e6))
if __name__=='__main__': main()
