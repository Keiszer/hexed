# judge.py [FAULT]: the acceptance rule of he_draft.h on the processor: tokens it lets through have the target's probabilities. Exact chi-square over random p and q; FAULT 1..4 plants an error
import re,subprocess,sys,os,tempfile
R=os.path.dirname(os.path.abspath(__file__))+'/../../cli/quasar/'; s=open(R+'he_draft.h').read(); F=int(sys.argv[1]) if len(sys.argv)>1 else 0
def fn(name):
    i=s.index(name); i=s.rfind('\n',0,i)+1; j=s.index('\n}\n',i)+3 if s[i:s.index('\n',i)].rstrip()[-1]!='}' else s.index('\n',i)+1; return s[i:j]
code=''.join(fn(x) for x in ('static uint32_t dr_dist(','static double dr_u(','static uint32_t dr_draw(','static float dr_of(','static int dr_judge('))
def r(a,b):
    global code; assert code.count(a)==1,a; code=code.replace(a,b)
if F==1: r('dr_u() * b < a','dr_u() < a')
if F==2: r('const float r = p[j].p - dr_of(q, nq, p[j].id);','const float r = p[j].p;')
if F==3: r('dr_u() * b < a','a > 0')
if F==4: r('if (g >= he.top_p * sum) break;','')
C=r'''#include <math.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
typedef struct { uint32_t id; float p; } dr_cand; static struct { double temp, top_p; } he; static struct { uint32_t topk; } dr;
static uint64_t S=88172645463325252ull; static uint64_t he_rand(void){ S^=S<<13; S^=S>>7; S^=S<<17; return S*0x2545F4914F6CDD1Dull; }
'''+code+r'''
int main(void){ enum{NV=256,N=1000000}; int bad=0; double worst=0; long kept=0,all=0;
 for(int c=0;c<24;c++){ float l[NV]; he.temp=c%3==2?.7:1; he.top_p=c%4==3?1:.95; dr.topk=c%5==4?8:20; const double sp=c%2?6:2.5;
  for(int i=0;i<NV;i++) l[i]=(float)(sp*sqrt(-2*log(dr_u()+1e-300))*cos(6.283185307*dr_u()));
  /* the wanted probabilities, by another way: ranks by counting */
  double w[NV],sum=0; for(int i=0;i<NV;i++){ int rk=0; for(int j=0;j<NV;j++) rk+=l[j]>l[i]; w[i]=rk<(int)dr.topk?exp(l[i]/he.temp):0; sum+=w[i]; }
  double t[NV],ts=0; for(int i=0;i<NV;i++){ double above=0; for(int j=0;j<NV;j++) if(w[j]>w[i]) above+=w[j]; t[i]=w[i]>0&&above<he.top_p*sum?w[i]:0; ts+=t[i]; }
  dr_cand p0[64],p[64],q[16]; const uint32_t m=dr_dist(l,NV,p0); uint32_t nq=16; double qs=0;
  for(uint32_t i=0;i<nq;i++){ q[i].id=i<10&&i<m?p0[(i*3u+c)%m].id:(uint32_t)(dr_u()*NV); for(uint32_t j=0;j<i;j++) if(q[j].id==q[i].id){ q[i].id=(q[i].id+1)%NV; j=(uint32_t)-1; } q[i].p=(float)exp((c%2?3:1)*dr_u()); qs+=q[i].p; } for(uint32_t i=0;i<nq;i++) q[i].p/=(float)qs;
  long h[NV]={0}; for(int k=0;k<N;k++){ memcpy(p,p0,sizeof p); const uint32_t x=dr_draw(q,nq); uint32_t to; kept+=dr_judge(p,m,q,nq,x,&to); all++; h[to]++; }
  double x2=0; int df=-1; for(int i=0;i<NV;i++){ const double e=t[i]/ts*N; if(e==0){ if(h[i]) x2+=1e9; continue; } df++; x2+=(h[i]-e)*(h[i]-e)/e; }
  const double z=df>0?(x2-df)/sqrt(2.0*df):x2; if(z>worst) worst=z; if(z>4.5) bad++; }
 printf("%s: 24 pairs, a million draws each, largest deviation %.1f sigma, %d beyond 4.5; %.0f%% kept\n",bad?"FAIL":"PASS",worst,bad,100.*kept/all); return bad!=0; }
'''
d=tempfile.mkdtemp(); open(d+'/j.c','w').write(C); subprocess.run(['gcc','-O2','-Wall','-o',d+'/j',d+'/j.c','-lm'],check=True); p=subprocess.run([d+'/j'],capture_output=True,text=True); print('fault %d'%F if F else 'rule',p.stdout.strip()); sys.exit(p.returncode)
