/* labels.c GRID MBITS LBITS SECONDS SEED [two]: labels for IQ2_S, see tables3.py (found with "4 0 25 1"). GRID: a line for each of the 1,024 entries, two masks with bit p = weight p: weights of size 8, weights of size 43 (from tables.grid("2bit_1024",1024)). G(x) = weights of size 8, H(x) = of size 43. Wanted: l (8 visible bits: H where G is 0, free where G is 1), m (MBITS), T1[256], D[2^LBITS][2^MBITS] with
 * G(x) = T1[l] ^ D[l's low LBITS bits][m] for some (l, m) of every entry. Annealing over T1, now and then a change in D */
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <math.h>
#include <time.h>
/* two = 1: a second small table: D[a] = E[l bits 0 1][m] ^ F[l bits 2 3][m], so 10 lookups; LBITS is 4 then */
static int G[1024],H[1024],id[256][256]; static int T1[256],D[16][16],cnt[1024],M,C,un; static unsigned long long s; static int E[4][16],F_[4][16],two;
static unsigned rnd(unsigned n){ s^=s<<13; s^=s>>7; s^=s<<17; return (unsigned)((s>>20)%n); }
static double u01(void){ return (rnd(1u<<30)+.5)/(1u<<30); }
static inline void put(int l,int d){ const int *q=D[l&(C-1)]; for(int m=0;m<M;m++){ int x=id[l][T1[l]^q[m]]; if(x>=0){ if(d>0){ if(!cnt[x]++) un--; } else if(!--cnt[x]) un++; } } }
int main(int c,char**v){ FILE*f=fopen(v[1],"r"); for(int i=0;i<1024;i++) if(fscanf(f,"%d %d",G+i,H+i)!=2) return 2; M=1<<atoi(v[2]); C=1<<atoi(v[3]); double sec=atof(v[4]); s=88172645463325252ull+atoi(v[5])*1234567ull; for(int i=0;i<50;i++) rnd(2);
 memset(id,-1,sizeof id); double tot=0; for(int l=0;l<256;l++) for(int x=0;x<1024;x++) if((l&~G[x]&255)==H[x]) { id[l][G[x]]=x; tot++; }
 for(int a=0;a<C;a++){ D[a][0]=0; for(int m=1;m<M;m++) D[a][m]=1+rnd(255); } un=1024; for(int l=0;l<256;l++){ T1[l]=rnd(256); put(l,1); }
 clock_t t0=clock(); int best=1024; two=c>6; if(two){ for(int l=0;l<256;l++) put(l,-1); for(int a=0;a<4;a++) for(int m=0;m<M;m++){ E[a][m]=m?D[a][m]:0; F_[a][m]=m&&a?(int)rnd(256):0; } for(int a=0;a<16;a++) for(int m=0;m<M;m++) D[a][m]=E[a&3][m]^F_[a>>2][m]; for(int l=0;l<256;l++) put(l,1); } double T=3; long it=0; double R=0;
 while(best){ if(!(it++&1023)){ double t=(double)(clock()-t0)/CLOCKS_PER_SEC/sec; if(t>1) break; T=2.5*pow(.06,t); R=t; }
  if(two&&rnd(400)==0&&R<.7){ int w=rnd(2),a=rnd(4),m=1+rnd(M-1),*p=w?&F_[a][m]:&E[a][m],o=*p,n=rnd(3)?o^(1<<rnd(8)):(int)rnd(256),b=un;
#define IN(l) ((w?(l)>>2&3:(l)&3)==a)
    for(int l=0;l<256;l++) if(IN(l)) put(l,-1); for(int q=0;q<16;q++) if((w?q>>2:q&3)==a) D[q][m]^=o^n; *p=n; for(int l=0;l<256;l++) if(IN(l)) put(l,1);
    if(un>b&&u01()>=exp((b-un)/T)){ for(int l=0;l<256;l++) if(IN(l)) put(l,-1); for(int q=0;q<16;q++) if((w?q>>2:q&3)==a) D[q][m]^=o^n; *p=o; for(int l=0;l<256;l++) if(IN(l)) put(l,1); } }
  else if(!two&&rnd(400)==0&&R<.7){ int a=rnd(C),m=1+rnd(M-1),o=D[a][m],b=un; for(int l=a;l<256;l+=C) put(l,-1); D[a][m]=rnd(3)?o^(1<<rnd(8)):(int)rnd(256); for(int l=a;l<256;l+=C) put(l,1);
    if(un>b&&u01()>=exp((b-un)/T)){ for(int l=a;l<256;l+=C) put(l,-1); D[a][m]=o; for(int l=a;l<256;l+=C) put(l,1); } }
  else { int x=rnd(1024); while(cnt[x]) x=rnd(1024); int l=(H[x]|(rnd(256)&G[x])),o=T1[l],b=un; put(l,-1); T1[l]=G[x]^D[l&(C-1)][rnd(M)]; put(l,1); if(un>b&&u01()>=exp((b-un)/T)){ put(l,-1); T1[l]=o; put(l,1); } }
  if(un<best){ best=un; } }
 fprintf(stderr,"m %s bits, %d sets of masks, seed %s: %d of 1024 without a label (%.1f patterns fit a visible byte on average), %.0f s\n",v[2],C,v[5],best,tot/256,(double)(clock()-t0)/CLOCKS_PER_SEC);
 if(!un){ printf("T1"); for(int i=0;i<256;i++) printf(" %d",T1[i]); printf("\nD"); for(int a=0;a<C;a++) for(int m=0;m<M;m++) printf(" %d",D[a][m]); printf("\n"); } return un?1:0; }
