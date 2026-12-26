/* IQ3_S: 256 table cells, each reaching up to 4 entries through 2 raw high bits. Position p's magnitude = V[p][colour][t][high bits it sees],
   t = 2 table bits, colour = raw cell bits (or, mode F, a second small table shared by 2 cells). Minimise entries left uncovered. */
#include <stdio.h>
#include <stdint.h>
#include <stdlib.h>
#include <string.h>
#include <math.h>
#include <time.h>
static uint64_t rs; static inline uint32_t rnd(void){ rs^=rs<<13; rs^=rs>>7; rs^=rs<<17; return rs>>20; }
static int idx[4096],EE[512][4]; static uint8_t V[4][8][4][4], T[256][4], col[4][256]; static int cov[512],unc; static int nh;
static inline int ent(int c,int b){ int k=0; for(int p=0;p<4;p++) k=k*8+V[p][col[p][c]][T[c][p]][b]; return idx[k]; }
static inline void add(int c){ for(int b=0;b<nh;b++){ int e=ent(c,b); if(e>=0&&cov[e]++==0) unc--; } }
static inline void sub(int c){ for(int b=0;b<nh;b++){ int e=ent(c,b); if(e>=0&&--cov[e]==0) unc++; } }
int main(int c,char**v){ FILE*f=fopen(v[1],"r"); char k; int a[4],n=0; memset(idx,-1,sizeof idx); while(fscanf(f," %c %d %d %d %d",&k,a,a+1,a+2,a+3)==5) if(k=='S'){ int q=0; for(int j=0;j<4;j++) q=q*8+(EE[n][j]=(a[j]-1)/2); idx[q]=n++; }
 const char*vis=v[2]; int fr=vis[4]=='F'; nh=2; for(int p=0;p<4;p++) if(vis[p]>='2') nh=4; rs=atoi(v[3])*7919+4242; double lim=atof(v[4]);
 int vm[4],nk[4],at=0; for(int p=0;p<4;p++){ vm[p]=vis[p]-'0'; int r=3-__builtin_popcount(vm[p]); nk[p]=1<<r; int bit[3]; for(int i=0;i<r;i++) bit[i]=at++%8; for(int l=0;l<256;l++){ int g=0; for(int i=0;i<r;i++) g|=(l>>bit[i]&1)<<i; col[p][l]=g; } }
 for(int p=0;p<4;p++) for(int g=0;g<8;g++) for(int t=0;t<4;t++) for(int b=0;b<4;b++) V[p][g][t][b]=(b&vm[p])==b?rnd()&7:V[p][g][t][b&vm[p]];
 unc=n; for(int l=0;l<256;l++){ for(int p=0;p<4;p++) T[l][p]=rnd()&3; add(l); }
 int best=unc; static uint8_t bV[4][8][4][4],bT[256][4],bc[4][256]; clock_t t0=clock(); double Tm=1; long it=0;
 while(unc>0){ if((++it&1023)==0){ double el=(double)(clock()-t0)/CLOCKS_PER_SEC; if(el>lim) break; Tm=0.9*pow(0.12/0.9,el/lim); }
  int u0=unc, m=rnd()%100;
  if(m<90){ /* aim one cell at a random (mostly uncovered) entry */ int e=rnd()&511; for(int q=0;q<6&&cov[e];q++) e=rnd()&511; int l=rnd()&255,b=rnd()%nh; uint8_t o[4]; memcpy(o,T[l],4); int nt[4],ok=1; for(int p=0;p<4&&ok;p++){ int s=rnd()&3,z; ok=0; for(int i=0;i<4;i++){ z=(s+i)&3; if(V[p][col[p][l]][z][b]==EE[e][p]){ nt[p]=z; ok=1; break; } } } if(!ok) continue;
    sub(l); for(int p=0;p<4;p++) T[l][p]=nt[p]; add(l); int d=unc-u0; if(d>0&&rnd()%1000000>1e6*exp(-d/Tm)){ sub(l); memcpy(T[l],o,4); add(l); } }
  else if(m<98||!fr){ if(rnd()%4) continue; int p=rnd()&3,g=rnd()%nk[p],t=rnd()&3,b=rnd()&3&vm[p],nv=rnd()&7,ov=V[p][g][t][b]; if(nv==ov) continue; int L[256],q=0; for(int l=0;l<256;l++) if(col[p][l]==g&&T[l][p]==t) L[q++]=l;
    for(int i=0;i<q;i++) sub(L[i]); for(int x=0;x<4;x++) if((x&vm[p])==b) V[p][g][t][x]=nv; for(int i=0;i<q;i++) add(L[i]); int d=unc-u0; if(d>0&&rnd()%1000000>1e6*exp(-d/Tm)){ for(int i=0;i<q;i++) sub(L[i]); for(int x=0;x<4;x++) if((x&vm[p])==b) V[p][g][t][x]=ov; for(int i=0;i<q;i++) add(L[i]); } }
  else { int l=rnd()&254,p=rnd()&3; uint8_t oc=col[p][l],a0=T[l][p],a1=T[l+1][p]; sub(l);sub(l+1); col[p][l]=col[p][l+1]=rnd()&3; T[l][p]=rnd()&3; T[l+1][p]=rnd()&3; add(l);add(l+1); int d=unc-u0; if(d>0&&rnd()%1000000>1e6*exp(-d/Tm)){ sub(l);sub(l+1); col[p][l]=col[p][l+1]=oc; T[l][p]=a0;T[l+1][p]=a1; add(l);add(l+1);} }
  if(unc<best) best=unc; }
 printf("S %s seed %s: %d of 512 entries left uncovered (best), %ldM moves, %.0f s\n",vis,v[3],best,it>>20,(double)(clock()-t0)/CLOCKS_PER_SEC);
 if(!unc){ char nm[300]; snprintf(nm,300,"%s.S%s.map",v[1],vis); FILE*o=fopen(nm,"w"); for(int p=0;p<4;p++){ for(int g=0;g<8;g++) for(int t=0;t<4;t++) for(int b=0;b<4;b++) fprintf(o,"%d ",V[p][g][t][b]); fprintf(o,"\n"); for(int l=0;l<256;l++) fprintf(o,"%d ",col[p][l]*4+T[l][p]); fprintf(o,"\n"); } fclose(o); } }
