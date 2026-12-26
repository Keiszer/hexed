/* Relabel table entries so ONE 8-segment byte table (2 bits per position) plus raw label bits determine every magnitude.
   label = 8 table-input bits (+1 high bit for S). Position p sees its 2 table bits, the raw bits in mask[p] and the high bit.
   Feasible iff, for each position and raw-bit pattern, the cells use at most 4 distinct values (S: value pairs over the high bit). cost 0 = feasible. */
#include <stdio.h>
#include <stdint.h>
#include <stdlib.h>
#include <string.h>
#include <math.h>
#include <time.h>
static int E[2][512][4]; static const int VX[8]={4,12,20,28,36,44,52,62};
static uint64_t rs; static inline uint32_t rnd(void){ rs^=rs<<13; rs^=rs>>7; rs^=rs<<17; return rs>>20; }
static inline int top4(const uint8_t*c,int n){ int a=0,b=0,d=0,e=0; for(int i=0;i<n;i++){ int x=c[i]; if(x>e){ if(x>a){e=d;d=b;b=a;a=x;} else if(x>b){e=d;d=b;b=x;} else if(x>d){e=d;d=x;} else e=x; } } return a+b+d+e; }
int main(int c,char**v){ FILE*f=fopen(v[1],"r"); char k; int a[4],n[2]={0,0}; while(fscanf(f," %c %d %d %d %d",&k,a,a+1,a+2,a+3)==5){ int s=k=='S'; for(int j=0;j<4;j++){ int x=0; if(s) x=(a[j]-1)/2; else while(VX[x]!=a[j]) x++; E[s][n[s]][j]=x; } n[s]++; }
 int s=v[2][0]=='S', r=atoi(v[3]); rs=atoi(v[4])*7919+12345; double lim=atof(v[5]); int N=s?512:256, nv=s?64:8;
 int mask[2][4]={{0x03,0x0c,0x30,0xc0},{0x07,0x38,0xc1,0x1a}}; int*mk=mask[r-2]; int grp[4][256];
 for(int p=0;p<4;p++) for(int l=0;l<256;l++){ int g=0,q=0; for(int b=0;b<8;b++) if(mk[p]>>b&1) g|=(l>>b&1)<<q++; grp[p][l]=g; }
 static uint8_t cnt[4][8][64]; int lab[512]; for(int i=0;i<N;i++) lab[i]=i; for(int i=N-1;i>0;i--){ int j=rnd()%(i+1),t=lab[i]; lab[i]=lab[j]; lab[j]=t; }
#define KEY(p,cell) (s?E[1][lab[cell]][p]*8+E[1][lab[cell|256]][p]:E[0][lab[cell]][p])
 int gs=256>>r, good[4][8], tot=0; for(int p=0;p<4;p++) for(int l=0;l<256;l++) cnt[p][grp[p][l]][KEY(p,l)]++; for(int p=0;p<4;p++) for(int g=0;g<1<<r;g++) tot+=gs-(good[p][g]=top4(cnt[p][g],nv));
 int best=tot; double T0=1.2,T1=0.12,T=T0; clock_t t0=clock(); long it=0; int restarts=0; double span=lim/2;
 while(tot>0){ if((++it&4095)==0){ double el=(double)(clock()-t0)/CLOCKS_PER_SEC; if(el>lim) break; double ph=fmod(el,span)/span; T=T0*pow(T1/T0,ph); }
   int x=rnd()%N,y=rnd()%N; if(x==y) continue; int cx=x&255,cy=y&255; int cells[2]={cx,cy}, nc=cx==cy?1:2;
   for(int i=0;i<nc;i++) for(int p=0;p<4;p++) cnt[p][grp[p][cells[i]]][KEY(p,cells[i])]--;
   int t=lab[x]; lab[x]=lab[y]; lab[y]=t; for(int i=0;i<nc;i++) for(int p=0;p<4;p++) cnt[p][grp[p][cells[i]]][KEY(p,cells[i])]++;
   int d=0,ng[2][4]; for(int p=0;p<4;p++){ int g0=grp[p][cx],g1=grp[p][cy]; ng[0][p]=top4(cnt[p][g0],nv); d-=ng[0][p]-good[p][g0]; if(g1!=g0){ ng[1][p]=top4(cnt[p][g1],nv); d-=ng[1][p]-good[p][g1]; } }
   if(d<=0||rnd()%1000000<1e6*exp(-d/T)){ tot+=d; for(int p=0;p<4;p++){ good[p][grp[p][cx]]=ng[0][p]; if(grp[p][cy]!=grp[p][cx]) good[p][grp[p][cy]]=ng[1][p]; } if(tot<best) best=tot; }
   else { for(int i=0;i<nc;i++) for(int p=0;p<4;p++) cnt[p][grp[p][cells[i]]][KEY(p,cells[i])]--; t=lab[x]; lab[x]=lab[y]; lab[y]=t; for(int i=0;i<nc;i++) for(int p=0;p<4;p++) cnt[p][grp[p][cells[i]]][KEY(p,cells[i])]++; } }
 printf("%s raw=%d seed=%s: best cost %d of %d, %ld moves, %.1f s\n",v[2],r,v[4],best,1024,it,(double)(clock()-t0)/CLOCKS_PER_SEC);
 if(tot==0){ char nm[300]; snprintf(nm,300,"%s.%s%d.lab",v[1],v[2],r); FILE*o=fopen(nm,"w"); for(int i=0;i<N;i++) fprintf(o,"%d\n",lab[i]); fclose(o); } }
